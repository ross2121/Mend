pub mod extract;
pub mod json;
pub mod schema;

use serde::Serialize;
use serde_json::{Value, json};

use schema::{ToolSet, check_call};

#[derive(Debug, Default, Clone, Serialize)]
pub struct Report {
    pub format: Option<&'static str>,
    pub fixes: Vec<&'static str>,
    pub errors: Vec<String>,
    pub rejected: Vec<String>,
}

impl Report {
    pub fn touched(&self) -> bool {
        self.format.is_some() || !self.fixes.is_empty()
    }
}

pub fn repair_choice(choice: &mut Value, tools: &ToolSet, seq: &mut u32) -> Report {
    let mut report = Report::default();
    if tools.is_empty() {
        return report;
    }
    let Some(message) = choice.get_mut("message").and_then(Value::as_object_mut) else {
        return report;
    };

    let existing = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .cloned();

    let mut repaired = Vec::new();
    if let Some(calls) = existing {
        for call in calls {
            let name = call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default();
            let args = call.pointer("/function/arguments").cloned().unwrap_or(Value::Null);
            let id = call.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from);
            let seen = shape(name, &args);
            match check_call(tools, name, args) {
                Ok(c) => {
                    report.fixes.extend(c.fixes);
                    let id = id.unwrap_or_else(|| {
                        report.fixes.push("tool_call_id");
                        next_id(seq)
                    });
                    repaired.push(tool_call(id, &c.name, &c.arguments));
                }
                Err(e) => {
                    report.errors.push(e);
                    report.rejected.push(seen);
                }
            }
        }
    } else {
        let content = message.get("content").and_then(Value::as_str).unwrap_or_default().to_string();
        let Some(extraction) = extract::extract(&content, tools) else {
            return report;
        };
        report.format = Some(extraction.format);
        for raw in extraction.calls {
            let seen = shape(&raw.name, &raw.arguments);
            match check_call(tools, &raw.name, raw.arguments) {
                Ok(c) => {
                    report.fixes.extend(c.fixes);
                    repaired.push(tool_call(next_id(seq), &c.name, &c.arguments));
                }
                Err(e) => {
                    report.errors.push(e);
                    report.rejected.push(seen);
                }
            }
        }
        if report.errors.is_empty() {
            message.insert(
                "content".into(),
                if extraction.content.is_empty() { Value::Null } else { Value::String(extraction.content) },
            );
        }
    }

    if report.errors.is_empty() && !repaired.is_empty() {
        message.insert("tool_calls".into(), Value::Array(repaired));
        if let Some(obj) = choice.as_object_mut() {
            obj.insert("finish_reason".into(), Value::String("tool_calls".into()));
        }
    }
    report.fixes.sort_unstable();
    report.fixes.dedup();
    report
}

fn shape(name: &str, args: &Value) -> String {
    let parsed = match args {
        Value::String(s) => json::parse_lenient(s),
        v => Some(v.clone()),
    };
    let keys = match parsed {
        Some(Value::Object(m)) => m.keys().cloned().collect::<Vec<_>>().join(","),
        Some(Value::Null) | None => String::new(),
        Some(_) => "?".into(),
    };
    format!("{}({})", name.trim(), keys)
}

fn next_id(seq: &mut u32) -> String {
    *seq += 1;
    format!("call_mend_{}", seq)
}

fn tool_call(id: String, name: &str, arguments: &Value) -> Value {
    json!({
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": arguments.to_string()}
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> ToolSet {
        ToolSet::from_openai(Some(&json!([
            {"type": "function", "function": {"name": "bash", "parameters": {
                "type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["command"]
            }}}
        ])))
    }

    #[test]
    fn repairs_native_tool_call_arguments() {
        let mut choice = json!({"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": null, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": "{'command': 'ls', 'timeout': '5',}"}}
        ]}});
        let r = repair_choice(&mut choice, &tools(), &mut 0);
        assert!(r.errors.is_empty());
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(choice["message"]["tool_calls"][0]["function"]["arguments"], r#"{"command":"ls","timeout":5}"#);
    }

    #[test]
    fn converts_embedded_calls() {
        let mut choice = json!({"index": 0, "finish_reason": "stop", "message": {"role": "assistant",
            "content": "Listing.\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"}});
        let mut seq = 0;
        let r = repair_choice(&mut choice, &tools(), &mut seq);
        assert_eq!(r.format, Some("qwen3_xml"));
        assert_eq!(choice["message"]["content"], "Listing.");
        assert_eq!(choice["message"]["tool_calls"][0]["id"], "call_mend_1");
        assert_eq!(choice["finish_reason"], "tool_calls");
    }

    #[test]
    fn reports_errors_without_mutating() {
        let mut choice = json!({"index": 0, "message": {"role": "assistant", "content": "<tool_call>{\"name\": \"rm\", \"arguments\": {}}</tool_call>"}});
        let before = choice.clone();
        let r = repair_choice(&mut choice, &tools(), &mut 0);
        assert_eq!(r.errors.len(), 1);
        assert_eq!(r.rejected, vec!["rm()"]);
        assert_eq!(choice, before);
    }

    #[test]
    fn rejected_calls_keep_argument_names_only() {
        let mut choice = json!({"index": 0, "message": {"role": "assistant", "content": null, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"line\": \"rm -rf secret\", \"cwd\": \"/home\"}"}}
        ]}});
        let r = repair_choice(&mut choice, &tools(), &mut 0);
        assert_eq!(r.rejected, vec!["bash(cwd,line)"]);
    }

    #[test]
    fn plain_answers_untouched() {
        let mut choice = json!({"index": 0, "message": {"role": "assistant", "content": "The answer is 4."}});
        let r = repair_choice(&mut choice, &tools(), &mut 0);
        assert!(!r.touched() && r.errors.is_empty());
    }
}
