use serde_json::{Map, Value};

use super::json::parse_lenient;
use super::schema::{ToolSet, coerce_text};

#[derive(Debug, Clone, PartialEq)]
pub struct RawCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug)]
pub struct Extraction {
    pub calls: Vec<RawCall>,
    pub content: String,
    pub format: &'static str,
}

const KIMI_SECTION: &str = "<|tool_calls_section_begin|>";
const KIMI_CALL: &str = "<|tool_call_begin|>";
const KIMI_ARGS: &str = "<|tool_call_argument_begin|>";
const KIMI_END: &str = "<|tool_call_end|>";
const DS_CALLS: &str = "<｜tool▁calls▁begin｜>";
const DS_CALL: &str = "<｜tool▁call▁begin｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";
const DS_END: &str = "<｜tool▁call▁end｜>";
const TOOL_CALL: &str = "<tool_call>";
const TOOL_CALL_END: &str = "</tool_call>";
const FUNC: &str = "<function=";
const FUNC_END: &str = "</function>";
const PARAM: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";
const ARG_KEY: &str = "<arg_key>";
const ARG_KEY_END: &str = "</arg_key>";
const ARG_VALUE: &str = "<arg_value>";
const ARG_VALUE_END: &str = "</arg_value>";
const MISTRAL: &str = "[TOOL_CALLS]";
const MISTRAL_ARGS: &str = "[ARGS]";

pub fn extract(content: &str, tools: &ToolSet) -> Option<Extraction> {
    if tools.is_empty() {
        return None;
    }
    let found = if content.contains(KIMI_CALL) {
        Some(kimi(content))
    } else if content.contains(DS_CALL) {
        Some(deepseek(content))
    } else if content.contains(TOOL_CALL) {
        Some(tagged(content, tools))
    } else if content.contains(FUNC) {
        Some(bare_functions(content, tools))
    } else if content.contains(MISTRAL) {
        Some(mistral(content))
    } else {
        plain_json(content, tools)
    };
    found.filter(|e| !e.calls.is_empty())
}

fn between<'a>(s: &'a str, end: &str) -> (&'a str, &'a str) {
    match s.find(end) {
        Some(i) => (&s[..i], &s[i + end.len()..]),
        None => (s, ""),
    }
}

fn kimi(content: &str) -> Extraction {
    let cut = content.find(KIMI_SECTION).or_else(|| content.find(KIMI_CALL)).unwrap_or(0);
    let mut calls = Vec::new();
    for seg in content[cut..].split(KIMI_CALL).skip(1) {
        let (body, _) = between(seg, KIMI_END);
        let (id, args) = between(body, KIMI_ARGS);
        let name = id.trim().strip_prefix("functions.").unwrap_or(id.trim());
        let name = name.rsplit_once(':').map(|(n, _)| n).unwrap_or(name);
        calls.push(RawCall {
            name: name.trim().to_string(),
            arguments: Value::String(args.trim().to_string()),
        });
    }
    Extraction { calls, content: content[..cut].trim().to_string(), format: "kimi" }
}

fn deepseek(content: &str) -> Extraction {
    let cut = content.find(DS_CALLS).or_else(|| content.find(DS_CALL)).unwrap_or(0);
    let mut calls = Vec::new();
    for seg in content[cut..].split(DS_CALL).skip(1) {
        let (body, _) = between(seg, DS_END);
        let Some((left, right)) = body.split_once(DS_SEP) else { continue };
        let (name, args) = if left.trim() == "function" {
            match right.split_once('\n') {
                Some((n, a)) => (n, a),
                None => (right, ""),
            }
        } else {
            (left, right)
        };
        calls.push(RawCall {
            name: name.trim().to_string(),
            arguments: Value::String(args.trim().to_string()),
        });
    }
    Extraction { calls, content: content[..cut].trim().to_string(), format: "deepseek" }
}

fn tagged(content: &str, tools: &ToolSet) -> Extraction {
    let cut = content.find(TOOL_CALL).unwrap_or(0);
    let mut calls = Vec::new();
    let mut format = "hermes";
    let mut rest = &content[cut..];
    let mut trailing = String::new();
    while let Some(start) = rest.find(TOOL_CALL) {
        let after = &rest[start + TOOL_CALL.len()..];
        let (inner, next) = between(after, TOOL_CALL_END);
        if inner.contains(FUNC) {
            format = "qwen3_xml";
            calls.extend(xml_functions(inner, tools));
        } else if inner.contains(ARG_KEY) {
            format = "glm";
            calls.extend(glm(inner, tools));
        } else if let Some(call) = json_call(inner) {
            calls.push(call);
        }
        rest = next;
        if !rest.contains(TOOL_CALL) {
            trailing = rest.trim().to_string();
        }
    }
    let mut remaining = content[..cut].trim().to_string();
    if !trailing.is_empty() {
        if !remaining.is_empty() {
            remaining.push('\n');
        }
        remaining.push_str(&trailing);
    }
    Extraction { calls, content: remaining, format }
}

fn bare_functions(content: &str, tools: &ToolSet) -> Extraction {
    let cut = content.find(FUNC).unwrap_or(0);
    Extraction {
        calls: xml_functions(&content[cut..], tools),
        content: content[..cut].trim().to_string(),
        format: "qwen3_xml",
    }
}

fn xml_functions(s: &str, tools: &ToolSet) -> Vec<RawCall> {
    let mut calls = Vec::new();
    for seg in s.split(FUNC).skip(1) {
        let (body, _) = between(seg, FUNC_END);
        let Some((name, params)) = body.split_once('>') else { continue };
        let name = name.trim();
        let mut args = Map::new();
        for p in params.split(PARAM).skip(1) {
            let Some((key, value)) = p.split_once('>') else { continue };
            let (value, _) = between(value, PARAM_END);
            let key = key.trim();
            let ty = tools.property_type(name, key);
            args.insert(key.to_string(), coerce_text(value, ty.as_deref()));
        }
        calls.push(RawCall { name: name.to_string(), arguments: Value::Object(args) });
    }
    calls
}

fn glm(inner: &str, tools: &ToolSet) -> Vec<RawCall> {
    let (name, rest) = match inner.find(ARG_KEY) {
        Some(i) => (inner[..i].trim(), &inner[i..]),
        None => (inner.trim(), ""),
    };
    let mut args = Map::new();
    for seg in rest.split(ARG_KEY).skip(1) {
        let (key, after) = between(seg, ARG_KEY_END);
        let value = match after.find(ARG_VALUE) {
            Some(i) => between(&after[i + ARG_VALUE.len()..], ARG_VALUE_END).0,
            None => "",
        };
        let key = key.trim();
        let ty = tools.property_type(name, key);
        args.insert(key.to_string(), coerce_text(value, ty.as_deref()));
    }
    vec![RawCall { name: name.to_string(), arguments: Value::Object(args) }]
}

fn json_call(s: &str) -> Option<RawCall> {
    let v = parse_lenient(s)?;
    call_from_value(&v)
}

fn call_from_value(v: &Value) -> Option<RawCall> {
    let obj = v.as_object()?;
    let obj = obj.get("function").and_then(Value::as_object).unwrap_or(obj);
    let name = obj.get("name")?.as_str()?.to_string();
    let arguments = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .or_else(|| obj.get("args"))
        .or_else(|| obj.get("input"))
        .cloned()
        .unwrap_or(Value::Null);
    Some(RawCall { name, arguments })
}

fn mistral(content: &str) -> Extraction {
    let cut = content.find(MISTRAL).unwrap_or(0);
    let mut calls = Vec::new();
    for seg in content[cut..].split(MISTRAL).skip(1) {
        let seg = seg.trim();
        if seg.starts_with('[') {
            if let Some(Value::Array(items)) = parse_lenient(seg) {
                calls.extend(items.iter().filter_map(call_from_value));
            }
        } else if let Some((name, args)) = seg.split_once(MISTRAL_ARGS) {
            calls.push(RawCall {
                name: name.trim().to_string(),
                arguments: Value::String(args.trim().to_string()),
            });
        }
    }
    Extraction { calls, content: content[..cut].trim().to_string(), format: "mistral" }
}

fn plain_json(content: &str, tools: &ToolSet) -> Option<Extraction> {
    let start = content.find(['{', '['])?;
    let prefix = &content[..start];
    let prefix = prefix.trim_end().strip_suffix("```json").or_else(|| prefix.trim_end().strip_suffix("```")).unwrap_or(prefix);
    let value = parse_lenient(&content[start..])?;
    let items = match &value {
        Value::Array(a) => a.clone(),
        v => vec![v.clone()],
    };
    let calls: Vec<RawCall> = items.iter().filter_map(call_from_value).collect();
    if calls.is_empty() || calls.iter().any(|c| tools.resolve(&c.name).is_none()) {
        return None;
    }
    Some(Extraction { calls, content: prefix.trim().to_string(), format: "json" })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> ToolSet {
        ToolSet::from_openai(Some(&json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["location"]
            }}},
            {"type": "function", "function": {"name": "bash", "parameters": {
                "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]
            }}}
        ])))
    }

    fn one(content: &str) -> (RawCall, String, &'static str) {
        let e = extract(content, &tools()).expect("extraction");
        assert_eq!(e.calls.len(), 1, "{:?}", e.calls);
        (e.calls[0].clone(), e.content, e.format)
    }

    #[test]
    fn hermes() {
        let (c, rest, f) = one("Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>");
        assert_eq!((c.name.as_str(), f, rest.as_str()), ("get_weather", "hermes", "Let me check."));
        assert_eq!(c.arguments, json!({"location": "Paris"}));
    }

    #[test]
    fn hermes_unclosed_and_multiple() {
        let e = extract(
            "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}</tool_call>\n<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"pwd\"",
            &tools(),
        )
        .unwrap();
        assert_eq!(e.calls.len(), 2);
        assert_eq!(e.calls[1].arguments, json!({"command": "pwd"}));
    }

    #[test]
    fn qwen3_xml_with_types() {
        let (c, _, f) = one("<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(f, "qwen3_xml");
        assert_eq!(c.arguments, json!({"location": "Paris", "days": 3}));
    }

    #[test]
    fn qwen3_xml_without_wrapper() {
        let (c, rest, _) = one("Running it.\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>");
        assert_eq!(rest, "Running it.");
        assert_eq!(c.arguments, json!({"command": "ls -la"}));
    }

    #[test]
    fn glm() {
        let (c, _, f) = one("<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n</tool_call>");
        assert_eq!(f, "glm");
        assert_eq!(c.name, "get_weather");
        assert_eq!(c.arguments, json!({"location": "Paris", "days": 2}));
    }

    #[test]
    fn kimi() {
        let (c, rest, f) = one("ok <|tool_calls_section_begin|><|tool_call_begin|>functions.bash:0<|tool_call_argument_begin|>{\"command\": \"ls\"}<|tool_call_end|><|tool_calls_section_end|>");
        assert_eq!((c.name.as_str(), f, rest.as_str()), ("bash", "kimi", "ok"));
        assert_eq!(c.arguments, json!("{\"command\": \"ls\"}"));
    }

    #[test]
    fn deepseek_v3_and_v31() {
        let (c, _, _) = one("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"location\": \"Paris\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>");
        assert_eq!(c.name, "get_weather");
        assert_eq!(parse_lenient(c.arguments.as_str().unwrap()), Some(json!({"location": "Paris"})));
        let (c, _, _) = one("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>bash<｜tool▁sep｜>{\"command\": \"ls\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>");
        assert_eq!(c.name, "bash");
    }

    #[test]
    fn mistral_both_forms() {
        let (c, _, _) = one("[TOOL_CALLS]bash[ARGS]{\"command\": \"ls\"}");
        assert_eq!(c.name, "bash");
        let (c, _, _) = one("[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}]");
        assert_eq!(c.arguments, json!({"location": "Paris"}));
    }

    #[test]
    fn plain_json_only_for_known_tools() {
        let (c, rest, f) = one("I'll run:\n```json\n{\"name\": \"bash\", \"parameters\": {\"command\": \"ls\"}}\n```");
        assert_eq!((c.name.as_str(), f, rest.as_str()), ("bash", "json", "I'll run:"));
        assert!(extract("{\"name\": \"Bob\", \"age\": 3}", &tools()).is_none());
        assert!(extract("Here is the config: {\"a\": 1}", &tools()).is_none());
    }

    #[test]
    fn plain_json_with_stray_semicolon() {
        let (c, _, f) = one("{\"name\":\"bash\",\"parameters\":{\"command\":\"ls\",\"env\":[{\"k\":\"v\"}]};}");
        assert_eq!((c.name.as_str(), f), ("bash", "json"));
        assert_eq!(c.arguments, json!({"command": "ls", "env": [{"k": "v"}]}));
    }

    #[test]
    fn no_tools_no_extraction() {
        assert!(extract("<tool_call>{\"name\":\"bash\"}</tool_call>", &ToolSet::default()).is_none());
    }
}
