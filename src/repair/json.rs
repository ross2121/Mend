use serde_json::Value;

pub fn parse_lenient(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(Value::Object(Default::default()));
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return Some(unwrap_encoded(value));
    }
    let body = strip_fences(trimmed);
    if let Ok(value) = serde_json::from_str::<Value>(body) {
        return Some(unwrap_encoded(value));
    }
    let start = body.find(['{', '['])?;
    let normalized = normalize(&body[start..]);
    serde_json::from_str::<Value>(&normalized).ok().map(unwrap_encoded)
}

fn unwrap_encoded(value: Value) -> Value {
    if let Value::String(s) = &value {
        let inner = s.trim();
        if inner.starts_with('{') || inner.starts_with('[') {
            if let Some(decoded) = parse_lenient(inner) {
                return decoded;
            }
        }
    }
    value
}

fn strip_fences(s: &str) -> &str {
    let Some(rest) = s.strip_prefix("```") else {
        return s;
    };
    let rest = match rest.find('\n') {
        Some(i) => &rest[i + 1..],
        None => rest,
    };
    match rest.rfind("```") {
        Some(i) => rest[..i].trim(),
        None => rest.trim(),
    }
}

fn normalize(src: &str) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len() + 16);
    let mut stack: Vec<char> = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        match c {
            '{' | '[' => {
                stack.push(if c == '{' { '}' } else { ']' });
                out.push(c);
                i += 1;
            }
            '}' | ']' => {
                trim_trailing_separator(&mut out);
                if stack.last() == Some(&c) {
                    stack.pop();
                    out.push(c);
                }
                i += 1;
                if stack.is_empty() {
                    break;
                }
            }
            '"' | '\'' => {
                let (s, next, closed) = read_string(&chars, i);
                out.push_str(&s);
                i = next;
                if !closed {
                    break;
                }
            }
            ',' | ':' => {
                out.push(c);
                i += 1;
            }
            c if c.is_whitespace() || c == ';' => {
                i += 1;
            }
            c if c == '-' || c.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '-' | '+' | '.')) {
                    i += 1;
                }
                let token: String = chars[start..i].iter().collect();
                if token.parse::<f64>().is_ok() {
                    out.push_str(&token);
                } else {
                    out.push_str(&serde_json::to_string(&token).unwrap_or_default());
                }
            }
            _ => {
                let start = i;
                while i < chars.len() && !matches!(chars[i], ',' | ':' | '}' | ']' | '{' | '[' | '"') && !chars[i].is_whitespace() {
                    i += 1;
                }
                let token: String = chars[start..i].iter().collect();
                if token.is_empty() {
                    i += 1;
                    continue;
                }
                out.push_str(&bare_word(&token));
            }
        }
    }

    trim_trailing_separator(&mut out);
    if out.ends_with(':') {
        out.push_str("null");
    }
    while let Some(close) = stack.pop() {
        trim_trailing_separator(&mut out);
        out.push(close);
    }
    out
}

fn bare_word(token: &str) -> String {
    match token {
        "true" | "True" | "TRUE" => "true".into(),
        "false" | "False" | "FALSE" => "false".into(),
        "null" | "None" | "NULL" | "nil" | "undefined" => "null".into(),
        _ => serde_json::to_string(token).unwrap_or_default(),
    }
}

fn read_string(chars: &[char], start: usize) -> (String, usize, bool) {
    let quote = chars[start];
    let mut buf = String::new();
    let mut i = start + 1;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() {
            let n = chars[i + 1];
            match n {
                '\'' => buf.push('\''),
                '"' => buf.push('"'),
                '\\' => buf.push('\\'),
                'n' => buf.push('\n'),
                't' => buf.push('\t'),
                'r' => buf.push('\r'),
                'b' => buf.push('\u{8}'),
                'f' => buf.push('\u{c}'),
                '/' => buf.push('/'),
                'u' if i + 5 < chars.len() => {
                    let hex: String = chars[i + 2..i + 6].iter().collect();
                    match u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32) {
                        Some(ch) => {
                            buf.push(ch);
                            i += 6;
                            continue;
                        }
                        None => buf.push('u'),
                    }
                }
                other => {
                    buf.push('\\');
                    buf.push(other);
                }
            }
            i += 2;
            continue;
        }
        if c == quote {
            return (serde_json::to_string(&buf).unwrap_or_default(), i + 1, true);
        }
        buf.push(c);
        i += 1;
    }
    (serde_json::to_string(&buf).unwrap_or_default(), i, false)
}

fn trim_trailing_separator(out: &mut String) {
    while out.ends_with(',') {
        out.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::parse_lenient;
    use serde_json::json;

    #[test]
    fn valid_json_passes_through() {
        assert_eq!(parse_lenient(r#"{"path":"a.rs"}"#), Some(json!({"path":"a.rs"})));
    }

    #[test]
    fn empty_arguments_become_empty_object() {
        assert_eq!(parse_lenient("  "), Some(json!({})));
    }

    #[test]
    fn trailing_commas() {
        assert_eq!(parse_lenient(r#"{"a":1,"b":[1,2,],}"#), Some(json!({"a":1,"b":[1,2]})));
    }

    #[test]
    fn single_quotes_and_python_literals() {
        assert_eq!(
            parse_lenient(r#"{'path': 'it\'s.rs', 'force': True, 'x': None}"#),
            Some(json!({"path":"it's.rs","force":true,"x":null}))
        );
    }

    #[test]
    fn unquoted_keys() {
        assert_eq!(parse_lenient(r#"{path: "a.rs", limit: 10}"#), Some(json!({"path":"a.rs","limit":10})));
    }

    #[test]
    fn code_fence_and_prose() {
        let raw = "```json\n{\"cmd\": \"ls -la\"}\n```";
        assert_eq!(parse_lenient(raw), Some(json!({"cmd":"ls -la"})));
        assert_eq!(parse_lenient("Sure! {\"cmd\": \"ls\"} hope that helps"), Some(json!({"cmd":"ls"})));
    }

    #[test]
    fn truncated_object_is_closed() {
        assert_eq!(parse_lenient(r#"{"a": {"b": [1, 2"#), Some(json!({"a":{"b":[1,2]}})));
        assert_eq!(parse_lenient(r#"{"content": "hello wor"#), Some(json!({"content":"hello wor"})));
        assert_eq!(parse_lenient(r#"{"a": 1, "b":"#), Some(json!({"a":1,"b":null})));
    }

    #[test]
    fn literal_newlines_inside_strings() {
        assert_eq!(
            parse_lenient("{\"content\": \"line1\nline2\"}"),
            Some(json!({"content":"line1\nline2"}))
        );
    }

    #[test]
    fn double_encoded_arguments() {
        assert_eq!(parse_lenient(r#""{\"path\": \"a.rs\"}""#), Some(json!({"path":"a.rs"})));
    }

    #[test]
    fn garbage_returns_none() {
        assert_eq!(parse_lenient("no json here"), None);
    }
}
