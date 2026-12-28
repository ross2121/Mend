use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::proxy::{Failure, Shared, override_model, run};
use crate::repair::json::parse_lenient;
use crate::repair::schema::ToolSet;

pub async fn messages(State(state): State<Shared>, headers: HeaderMap, Json(body): Json<Value>) -> Response {
    let model = body.get("model").and_then(Value::as_str).unwrap_or_default().to_string();
    let wants_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut request = to_openai(&body);
    override_model(&state.cfg, &mut request);
    let tools = ToolSet::from_openai(request.get("tools"));
    match run(&state, &headers, &request, &tools).await {
        Ok(resp) => {
            let message = from_openai(&resp, &model);
            if wants_stream {
                (
                    [(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")],
                    synthesize(&message),
                )
                    .into_response()
            } else {
                Json(message).into_response()
            }
        }
        Err(Failure { status, body }) => (status, Json(error_body(status, &body))).into_response(),
    }
}

pub async fn count_tokens(Json(body): Json<Value>) -> Response {
    let mut chars = 0;
    for key in ["system", "messages", "tools"] {
        if let Some(v) = body.get(key) {
            chars += v.to_string().len();
        }
    }
    Json(json!({"input_tokens": chars.div_ceil(4)})).into_response()
}

fn error_body(status: StatusCode, upstream: &str) -> Value {
    let message = serde_json::from_str::<Value>(upstream)
        .ok()
        .and_then(|v| {
            v.pointer("/error/message")
                .or_else(|| v.get("error"))
                .or_else(|| v.get("message"))
                .and_then(Value::as_str)
                .map(String::from)
        })
        .unwrap_or_else(|| upstream.to_string());
    let kind = match status.as_u16() {
        400 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        _ => "api_error",
    };
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

pub fn to_openai(req: &Value) -> Value {
    let mut messages = Vec::new();
    let system = match req.get("system") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => text_of(blocks),
        _ => String::new(),
    };
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    for m in req.get("messages").and_then(Value::as_array).into_iter().flatten() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        match m.get("content") {
            Some(Value::String(s)) => messages.push(json!({"role": role, "content": s})),
            Some(Value::Array(blocks)) if role == "assistant" => assistant_message(blocks, &mut messages),
            Some(Value::Array(blocks)) => user_messages(blocks, &mut messages),
            _ => {}
        }
    }

    let mut out = Map::new();
    out.insert("model".into(), req.get("model").cloned().unwrap_or(Value::Null));
    out.insert("messages".into(), Value::Array(messages));
    out.insert("stream".into(), Value::Bool(false));
    for (from, to) in [("max_tokens", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p"), ("stop_sequences", "stop")] {
        if let Some(v) = req.get(from).filter(|v| !v.is_null()) {
            out.insert(to.into(), v.clone());
        }
    }
    let tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let schema = t.get("input_schema")?;
            Some(json!({"type": "function", "function": {
                "name": t.get("name")?,
                "description": t.get("description").cloned().unwrap_or(json!("")),
                "parameters": schema,
            }}))
        })
        .collect();
    if !tools.is_empty() {
        out.insert("tools".into(), Value::Array(tools));
        if let Some(choice) = req.get("tool_choice").and_then(tool_choice) {
            out.insert("tool_choice".into(), choice);
        }
    }
    Value::Object(out)
}

fn tool_choice(choice: &Value) -> Option<Value> {
    match choice.get("type").and_then(Value::as_str)? {
        "auto" => Some(json!("auto")),
        "any" => Some(json!("required")),
        "none" => Some(json!("none")),
        "tool" => Some(json!({"type": "function", "function": {"name": choice.get("name")?}})),
        _ => None,
    }
}

fn text_of(blocks: &[Value]) -> String {
    blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|b| b.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n")
}

fn assistant_message(blocks: &[Value], out: &mut Vec<Value>) {
    let text = text_of(blocks);
    let calls: Vec<Value> = blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
        .map(|b| {
            json!({
                "id": b.get("id"),
                "type": "function",
                "function": {
                    "name": b.get("name"),
                    "arguments": b.get("input").cloned().unwrap_or(json!({})).to_string(),
                }
            })
        })
        .collect();
    let mut msg = json!({"role": "assistant", "content": if text.is_empty() && !calls.is_empty() { Value::Null } else { json!(text) }});
    if !calls.is_empty() {
        msg["tool_calls"] = Value::Array(calls);
    }
    out.push(msg);
}

fn user_messages(blocks: &[Value], out: &mut Vec<Value>) {
    let mut parts = Vec::new();
    for b in blocks {
        match b.get("type").and_then(Value::as_str) {
            Some("tool_result") => {
                let mut content = match b.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(inner)) => text_of(inner),
                    _ => String::new(),
                };
                if b.get("is_error").and_then(Value::as_bool).unwrap_or(false) {
                    content = format!("Error: {content}");
                }
                out.push(json!({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": content}));
            }
            Some("text") => {
                if let Some(t) = b.get("text").and_then(Value::as_str) {
                    parts.push(json!({"type": "text", "text": t}));
                }
            }
            Some("image") => {
                let source = b.get("source").cloned().unwrap_or(Value::Null);
                let url = match source.get("type").and_then(Value::as_str) {
                    Some("base64") => format!(
                        "data:{};base64,{}",
                        source.get("media_type").and_then(Value::as_str).unwrap_or("image/png"),
                        source.get("data").and_then(Value::as_str).unwrap_or_default()
                    ),
                    _ => source.get("url").and_then(Value::as_str).unwrap_or_default().to_string(),
                };
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            _ => {}
        }
    }
    if parts.is_empty() {
        return;
    }
    if parts.iter().all(|p| p["type"] == "text") {
        let text = parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n");
        out.push(json!({"role": "user", "content": text}));
    } else {
        out.push(json!({"role": "user", "content": parts}));
    }
}

pub fn from_openai(resp: &Value, model: &str) -> Value {
    let choice = resp.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let mut content = Vec::new();
    let thinking = ["reasoning_content", "reasoning"]
        .iter()
        .find_map(|k| message.get(*k).and_then(Value::as_str).filter(|t| !t.trim().is_empty()));
    if let Some(t) = thinking {
        content.push(json!({"type": "thinking", "thinking": t, "signature": ""}));
    }
    if let Some(text) = message.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
        content.push(json!({"type": "text", "text": text}));
    }
    for call in message.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
        let args = call.pointer("/function/arguments");
        let input = match args {
            Some(Value::String(s)) => parse_lenient(s).filter(Value::is_object).unwrap_or(json!({})),
            Some(v @ Value::Object(_)) => v.clone(),
            _ => json!({}),
        };
        content.push(json!({
            "type": "tool_use",
            "id": call.get("id").cloned().unwrap_or(json!("toolu_mend")),
            "name": call.pointer("/function/name"),
            "input": input,
        }));
    }
    let has_tools = content.iter().any(|b| b["type"] == "tool_use");
    let stop_reason = match choice.get("finish_reason").and_then(Value::as_str) {
        _ if has_tools => "tool_use",
        Some("length") => "max_tokens",
        _ => "end_turn",
    };
    let id = resp.get("id").and_then(Value::as_str).unwrap_or("mend");
    json!({
        "id": format!("msg_{id}"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": {
            "input_tokens": resp.pointer("/usage/prompt_tokens").cloned().unwrap_or(json!(0)),
            "output_tokens": resp.pointer("/usage/completion_tokens").cloned().unwrap_or(json!(0)),
        }
    })
}

pub fn synthesize(message: &Value) -> String {
    let mut out = String::new();
    let mut emit = |event: &str, data: Value| {
        out.push_str("event: ");
        out.push_str(event);
        out.push_str("\ndata: ");
        out.push_str(&data.to_string());
        out.push_str("\n\n");
    };

    let mut start = message.clone();
    start["content"] = json!([]);
    start["stop_reason"] = Value::Null;
    start["usage"]["output_tokens"] = json!(0);
    emit("message_start", json!({"type": "message_start", "message": start}));

    for (i, block) in message.get("content").and_then(Value::as_array).into_iter().flatten().enumerate() {
        match block.get("type").and_then(Value::as_str) {
            Some("thinking") => {
                emit("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": {
                    "type": "thinking", "thinking": "", "signature": ""
                }}));
                emit("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {
                    "type": "thinking_delta", "thinking": block.get("thinking").cloned().unwrap_or(json!(""))
                }}));
            }
            Some("tool_use") => {
                emit("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": {
                    "type": "tool_use", "id": block.get("id"), "name": block.get("name"), "input": {}
                }}));
                emit("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {
                    "type": "input_json_delta", "partial_json": block.get("input").cloned().unwrap_or(json!({})).to_string()
                }}));
            }
            _ => {
                emit("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}));
                emit("content_block_delta", json!({"type": "content_block_delta", "index": i, "delta": {
                    "type": "text_delta", "text": block.get("text").cloned().unwrap_or(json!(""))
                }}));
            }
        }
        emit("content_block_stop", json!({"type": "content_block_stop", "index": i}));
    }

    emit("message_delta", json!({
        "type": "message_delta",
        "delta": {"stop_reason": message.get("stop_reason"), "stop_sequence": null},
        "usage": {"output_tokens": message.pointer("/usage/output_tokens").cloned().unwrap_or(json!(0))}
    }));
    emit("message_stop", json!({"type": "message_stop"}));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_request_with_tools_and_results() {
        let req = json!({
            "model": "claude-x", "max_tokens": 100, "stream": true,
            "system": [{"type": "text", "text": "be brief"}],
            "tools": [
                {"name": "Read", "description": "read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}},
                {"type": "web_search_20250305", "name": "web_search"}
            ],
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "open a.rs"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"path": "a.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "fn main() {}"}]},
                    {"type": "text", "text": "now explain"}
                ]}
            ]
        });
        let out = to_openai(&req);
        let msgs = out["messages"].as_array().unwrap();
        assert_eq!(msgs[0], json!({"role": "system", "content": "be brief"}));
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["arguments"], r#"{"path":"a.rs"}"#);
        assert_eq!(msgs[3], json!({"role": "tool", "tool_call_id": "toolu_1", "content": "fn main() {}"}));
        assert_eq!(msgs[4], json!({"role": "user", "content": "now explain"}));
        assert_eq!(out["tools"].as_array().unwrap().len(), 1);
        assert_eq!(out["tool_choice"], "required");
        assert_eq!(out["stream"], false);
    }

    #[test]
    fn converts_response_to_message() {
        let resp = json!({"id": "c1", "usage": {"prompt_tokens": 10, "completion_tokens": 4}, "choices": [{
            "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": "On it.", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "Read", "arguments": "{\"path\":\"a.rs\"}"}}
            ]}
        }]});
        let m = from_openai(&resp, "claude-x");
        assert_eq!(m["model"], "claude-x");
        let thought = json!({"choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning": "hmm"}}]});
        assert_eq!(from_openai(&thought, "x")["content"], json!([{"type": "thinking", "thinking": "hmm", "signature": ""}]));
        assert_eq!(m["stop_reason"], "tool_use");
        assert_eq!(m["content"][0], json!({"type": "text", "text": "On it."}));
        assert_eq!(m["content"][1]["input"], json!({"path": "a.rs"}));
        assert_eq!(m["usage"], json!({"input_tokens": 10, "output_tokens": 4}));
    }

    #[test]
    fn streams_anthropic_events_in_order() {
        let m = json!({"id": "msg_1", "type": "message", "role": "assistant", "model": "x", "stop_reason": "tool_use",
            "content": [{"type": "text", "text": "Hi"}, {"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "a"}}],
            "usage": {"input_tokens": 3, "output_tokens": 2}});
        let s = synthesize(&m);
        let events: Vec<&str> = s.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
        assert_eq!(events, [
            "message_start", "content_block_start", "content_block_delta", "content_block_stop",
            "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"
        ]);
        assert!(s.contains(r#""partial_json":"{\"path\":\"a\"}""#));
        assert!(s.contains(r#""stop_reason":null"#));
    }

    #[test]
    fn wraps_upstream_errors() {
        let e = error_body(StatusCode::NOT_FOUND, r#"{"error":{"message":"model not found"}}"#);
        assert_eq!(e, json!({"type": "error", "error": {"type": "not_found_error", "message": "model not found"}}));
    }
}
