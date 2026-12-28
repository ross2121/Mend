use serde_json::{Map, Value};

use super::json::parse_lenient;

#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Default)]
pub struct ToolSet {
    pub tools: Vec<ToolDef>,
}

impl ToolSet {
    pub fn from_openai(tools: Option<&Value>) -> Self {
        let tools = tools
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|t| {
                        let f = t.get("function").unwrap_or(t);
                        let name = f.get("name")?.as_str()?.to_string();
                        let parameters = f
                            .get("parameters")
                            .or_else(|| f.get("input_schema"))
                            .cloned()
                            .unwrap_or(Value::Null);
                        Some(ToolDef { name, parameters })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Self { tools }
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn names(&self) -> Vec<&str> {
        self.tools.iter().map(|t| t.name.as_str()).collect()
    }

    pub fn resolve(&self, raw: &str) -> Option<&ToolDef> {
        let raw = raw.trim();
        if let Some(t) = self.tools.iter().find(|t| t.name == raw) {
            return Some(t);
        }
        let wanted = canonical(raw);
        self.tools.iter().find(|t| canonical(&t.name) == wanted)
    }

    pub fn property_type(&self, tool: &str, param: &str) -> Option<String> {
        let def = self.resolve(tool)?;
        let ty = def.parameters.get("properties")?.get(param)?.get("type")?;
        match ty {
            Value::String(s) => Some(s.clone()),
            Value::Array(a) => a.iter().filter_map(Value::as_str).find(|s| *s != "null").map(String::from),
            _ => None,
        }
    }
}

const ALIASES: &[&[&str]] = &[
    &["path", "file", "filepath", "filename", "fp", "f", "pathname", "targetfile"],
    &["content", "contents", "text", "body", "data", "filecontent", "filetext"],
    &["command", "cmd", "shell", "script"],
    &["pattern", "regex", "query", "search"],
];

fn synonyms(a: &str, b: &str) -> bool {
    let (a, b) = (canonical(a), canonical(b));
    ALIASES.iter().any(|group| group.contains(&a.as_str()) && group.contains(&b.as_str()))
}

fn canonical(name: &str) -> String {
    let name = name.trim();
    let name = name.strip_prefix("functions.").unwrap_or(name);
    let name = name.split(':').next().unwrap_or(name);
    name.chars()
        .filter(|c| !matches!(c, '_' | '-' | ' ' | '.'))
        .flat_map(char::to_lowercase)
        .collect()
}

pub fn coerce_text(raw: &str, ty: Option<&str>) -> Value {
    let text = raw.strip_prefix('\n').unwrap_or(raw);
    let text = text.strip_suffix('\n').unwrap_or(text);
    match ty {
        Some("string") | None => {
            if ty.is_none() {
                if let Ok(v) = serde_json::from_str::<Value>(text.trim()) {
                    if !v.is_string() {
                        return v;
                    }
                }
            }
            Value::String(text.to_string())
        }
        Some(_) => {
            let candidate = Value::String(text.to_string());
            coerce_value(candidate, ty)
        }
    }
}

fn coerce_value(value: Value, ty: Option<&str>) -> Value {
    match (ty, value) {
        (Some("integer"), Value::String(s)) => s
            .trim()
            .parse::<i64>()
            .map(Value::from)
            .or_else(|_| s.trim().parse::<f64>().map(|f| Value::from(f as i64)))
            .unwrap_or(Value::String(s)),
        (Some("number"), Value::String(s)) => s
            .trim()
            .parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number)
            .unwrap_or(Value::String(s)),
        (Some("boolean"), Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "yes" | "1" => Value::Bool(true),
            "false" | "no" | "0" => Value::Bool(false),
            _ => Value::String(s),
        },
        (Some("object" | "array"), Value::String(s)) => parse_lenient(&s).unwrap_or(Value::String(s)),
        (Some("string"), v @ (Value::Number(_) | Value::Bool(_))) => Value::String(v.to_string()),
        (Some("string"), v @ (Value::Object(_) | Value::Array(_))) => Value::String(v.to_string()),
        (Some("array"), v) if !v.is_array() && !v.is_null() => Value::Array(vec![v]),
        (_, v) => v,
    }
}

#[derive(Debug)]
pub struct Checked {
    pub name: String,
    pub arguments: Value,
    pub fixes: Vec<&'static str>,
}

pub fn check_call(tools: &ToolSet, raw_name: &str, raw_args: Value) -> Result<Checked, String> {
    let mut fixes = Vec::new();
    let def = tools.resolve(raw_name).ok_or_else(|| {
        format!(
            "Unknown tool `{}`. Available tools: {}.",
            raw_name.trim(),
            tools.names().join(", ")
        )
    })?;
    if def.name != raw_name {
        fixes.push("tool_name");
    }

    let mut args = match raw_args {
        Value::Object(m) => m,
        Value::String(s) if s.trim().is_empty() => {
            fixes.push("arguments_missing");
            Map::new()
        }
        Value::String(s) => match serde_json::from_str::<Value>(&s) {
            Ok(Value::Object(m)) => m,
            _ => match parse_lenient(&s) {
                Some(Value::Object(m)) => {
                    fixes.push("arguments_json");
                    m
                }
                _ => return Err(format!("Arguments for `{}` are not a JSON object.", def.name)),
            },
        },
        Value::Null => {
            fixes.push("arguments_missing");
            Map::new()
        }
        _ => return Err(format!("Arguments for `{}` must be a JSON object.", def.name)),
    };

    let props = def.parameters.get("properties").and_then(Value::as_object);
    if let Some(props) = props {
        let keys: Vec<String> = args.keys().cloned().collect();
        for key in keys {
            if !props.contains_key(&key) {
                if let Some(real) = props.keys().find(|p| canonical(p) == canonical(&key)) {
                    let v = args.remove(&key).unwrap_or(Value::Null);
                    args.insert(real.clone(), v);
                    fixes.push("argument_name");
                } else if let Some(real) = props.keys().find(|p| !args.contains_key(*p) && synonyms(p, &key)) {
                    let v = args.remove(&key).unwrap_or(Value::Null);
                    args.insert(real.clone(), v);
                    fixes.push("argument_alias");
                }
            }
        }
        for (key, prop) in props {
            let ty = prop.get("type").and_then(|t| match t {
                Value::String(s) => Some(s.as_str()),
                Value::Array(a) => a.iter().filter_map(Value::as_str).find(|s| *s != "null"),
                _ => None,
            });
            if let Some(v) = args.remove(key) {
                let before = v.clone();
                let after = coerce_value(v, ty);
                if after != before {
                    fixes.push("argument_type");
                }
                args.insert(key.clone(), after);
            }
        }
    }

    let missing: Vec<&str> = def
        .parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|r| {
            r.iter()
                .filter_map(Value::as_str)
                .filter(|k| !args.contains_key(*k))
                .collect()
        })
        .unwrap_or_default();
    if !missing.is_empty() {
        return Err(format!(
            "Tool `{}` is missing required argument(s): {}.",
            def.name,
            missing.join(", ")
        ));
    }

    Ok(Checked {
        name: def.name.clone(),
        arguments: Value::Object(args),
        fixes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> ToolSet {
        ToolSet::from_openai(Some(&json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}, "follow": {"type": "boolean"}},
                "required": ["path"]
            }}},
            {"type": "function", "function": {"name": "bash", "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "env": {"type": "object"}},
                "required": ["command"]
            }}}
        ])))
    }

    #[test]
    fn resolves_fuzzy_names() {
        let t = tools();
        assert_eq!(t.resolve("ReadFile").unwrap().name, "read_file");
        assert_eq!(t.resolve("functions.bash:0").unwrap().name, "bash");
        assert!(t.resolve("write_file").is_none());
    }

    #[test]
    fn coerces_types_and_names() {
        let c = check_call(&tools(), "read-file", json!({"Path": "a.rs", "limit": "20", "follow": "true"})).unwrap();
        assert_eq!(c.name, "read_file");
        assert_eq!(c.arguments, json!({"path": "a.rs", "limit": 20, "follow": true}));
        assert!(c.fixes.contains(&"tool_name"));
        assert!(c.fixes.contains(&"argument_name"));
        assert!(c.fixes.contains(&"argument_type"));
    }

    #[test]
    fn maps_common_argument_synonyms() {
        let c = check_call(&tools(), "read_file", json!({"file": "a.rs"})).unwrap();
        assert_eq!(c.arguments, json!({"path": "a.rs"}));
        assert!(c.fixes.contains(&"argument_alias"));
        let c = check_call(&tools(), "read_file", json!({"f": "a.rs"})).unwrap();
        assert_eq!(c.arguments, json!({"path": "a.rs"}));
        let c = check_call(&tools(), "bash", json!({"cmd": "ls"})).unwrap();
        assert_eq!(c.arguments, json!({"command": "ls"}));
    }

    #[test]
    fn synonyms_never_overwrite_present_arguments() {
        let c = check_call(&tools(), "read_file", json!({"path": "a.rs", "file": "b.rs"})).unwrap();
        assert_eq!(c.arguments["path"], json!("a.rs"));
    }

    #[test]
    fn string_arguments_are_parsed() {
        let c = check_call(&tools(), "bash", json!("{'command': 'ls', 'env': {}}")).unwrap();
        assert_eq!(c.arguments, json!({"command": "ls", "env": {}}));
        assert!(c.fixes.contains(&"arguments_json"));
    }

    #[test]
    fn valid_string_arguments_need_no_fix() {
        let c = check_call(&tools(), "bash", json!("{\"command\": \"ls\"}")).unwrap();
        assert_eq!(c.arguments, json!({"command": "ls"}));
        assert!(c.fixes.is_empty());
    }

    #[test]
    fn reports_unknown_tool_and_missing_args() {
        assert!(check_call(&tools(), "write_file", json!({})).unwrap_err().contains("Available tools: read_file, bash"));
        assert!(check_call(&tools(), "bash", json!({})).unwrap_err().contains("missing required argument(s): command"));
    }

    #[test]
    fn coerce_text_strips_xml_newlines() {
        assert_eq!(coerce_text("\nls -la\n", Some("string")), json!("ls -la"));
        assert_eq!(coerce_text("\n42\n", Some("integer")), json!(42));
        assert_eq!(coerce_text("{\"a\":1}", None), json!({"a": 1}));
    }
}
