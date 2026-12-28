use std::convert::Infallible;
use std::time::Instant;

use axum::body::Body;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use futures::StreamExt;
use futures::channel::mpsc::{UnboundedSender, unbounded};
use serde_json::{Map, Value, json};

use crate::proxy::{Failure, Shared, Trace, feedback, record, repair_response, resume, upstream_request};
use crate::repair::json::parse_lenient;
use crate::repair::schema::ToolSet;

const MARKERS: &[&str] = &[
    "<tool_call>",
    "<function=",
    "[TOOL_CALLS]",
    "<|tool_calls_section_begin|>",
    "<|tool_call_begin|>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "```json",
    "{\"name\"",
    "{ \"name\"",
];

pub enum Ev {
    Reasoning(String, String),
    Text(String),
    Done { text: String, calls: Vec<Value>, finish: String, usage: Option<Value> },
}

pub trait Encoder: Send + 'static {
    fn start(&mut self) -> String;
    fn event(&mut self, ev: Ev) -> String;
}

pub async fn respond<E: Encoder>(state: Shared, headers: HeaderMap, body: Value, tools: ToolSet, mut enc: E) -> Result<Response, Failure> {
    let started = Instant::now();
    let mut request = body.clone();
    if let Some(obj) = request.as_object_mut() {
        obj.insert("stream".into(), Value::Bool(true));
        obj.insert("stream_options".into(), json!({"include_usage": true}));
    }
    let resp = upstream_request(&state, &headers, "/chat/completions")
        .json(&request)
        .send()
        .await
        .map_err(|e| Failure { status: StatusCode::BAD_GATEWAY, body: json!({"error": {"message": format!("upstream unreachable: {e}")}}).to_string() })?;
    if !resp.status().is_success() {
        let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
        return Err(Failure { status, body: resp.text().await.unwrap_or_default() });
    }

    let (tx, rx) = unbounded::<Result<Bytes, Infallible>>();
    let _ = tx.unbounded_send(Ok(Bytes::from(enc.start())));
    tokio::spawn(async move {
        let mut out = Sink { tx, enc };
        let mut acc = Acc::default();
        let mut pending: Vec<u8> = Vec::new();
        let mut bytes = resp.bytes_stream();
        'read: while let Some(Ok(chunk)) = bytes.next().await {
            pending.extend_from_slice(&chunk);
            while let Some(pos) = pending.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = pending.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                let Some(data) = line.trim().strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'read;
                }
                if let Ok(v) = serde_json::from_str::<Value>(data) {
                    acc.feed(&v, &mut out);
                }
            }
        }
        finish(&state, &headers, &body, &tools, acc, out, started).await;
    });

    Ok((
        [(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")],
        Body::from_stream(rx),
    )
        .into_response())
}

struct Sink<E: Encoder> {
    tx: UnboundedSender<Result<Bytes, Infallible>>,
    enc: E,
}

impl<E: Encoder> Sink<E> {
    fn send(&mut self, ev: Ev) {
        let s = self.enc.event(ev);
        if !s.is_empty() {
            let _ = self.tx.unbounded_send(Ok(Bytes::from(s)));
        }
    }
}

#[derive(Default)]
struct Acc {
    id: Option<Value>,
    model: Option<Value>,
    content: String,
    sent: usize,
    held: bool,
    reasoning: String,
    reasoning_key: Option<String>,
    calls: Vec<(String, String, String)>,
    finish: Option<String>,
    usage: Option<Value>,
}

impl Acc {
    fn feed<E: Encoder>(&mut self, v: &Value, out: &mut Sink<E>) {
        if self.id.is_none() {
            self.id = v.get("id").cloned();
            self.model = v.get("model").cloned();
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            self.usage = Some(u.clone());
        }
        let Some(choice) = v.pointer("/choices/0") else { return };
        if let Some(f) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish = Some(f.to_string());
        }
        let Some(delta) = choice.get("delta") else { return };
        for key in ["reasoning_content", "reasoning"] {
            if let Some(r) = delta.get(key).and_then(Value::as_str).filter(|r| !r.is_empty()) {
                self.reasoning.push_str(r);
                let key = self.reasoning_key.get_or_insert_with(|| key.to_string()).clone();
                out.send(Ev::Reasoning(key, r.to_string()));
            }
        }
        if let Some(t) = delta.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
            self.content.push_str(t);
            self.release(out);
        }
        for tc in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            let i = tc.get("index").and_then(Value::as_u64).map(|i| i as usize).unwrap_or(self.calls.len());
            while self.calls.len() <= i {
                self.calls.push(Default::default());
            }
            let c = &mut self.calls[i];
            if let Some(id) = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                c.0 = id.to_string();
            }
            if let Some(n) = tc.pointer("/function/name").and_then(Value::as_str) {
                c.1.push_str(n);
            }
            match tc.pointer("/function/arguments") {
                Some(Value::String(a)) => c.2.push_str(a),
                Some(v @ Value::Object(_)) => c.2.push_str(&v.to_string()),
                _ => {}
            }
        }
    }

    fn release<E: Encoder>(&mut self, out: &mut Sink<E>) {
        if self.held {
            return;
        }
        let (end, held) = safe_end(&self.content);
        self.held = held;
        if end > self.sent {
            out.send(Ev::Text(self.content[self.sent..end].to_string()));
            self.sent = end;
        }
    }

    fn response(&self) -> Value {
        let mut message = Map::new();
        message.insert("role".into(), json!("assistant"));
        message.insert("content".into(), if self.content.is_empty() { Value::Null } else { json!(self.content) });
        if let Some(k) = &self.reasoning_key {
            message.insert(k.clone(), json!(self.reasoning));
        }
        if !self.calls.is_empty() {
            let calls: Vec<Value> = self
                .calls
                .iter()
                .map(|(id, name, args)| json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}}))
                .collect();
            message.insert("tool_calls".into(), Value::Array(calls));
        }
        json!({
            "id": self.id,
            "model": self.model,
            "choices": [{"index": 0, "message": message, "finish_reason": self.finish.clone().unwrap_or_else(|| "stop".into())}],
            "usage": self.usage,
        })
    }
}

fn safe_end(s: &str) -> (usize, bool) {
    let lead = s.len() - s.trim_start().len();
    let t = &s[lead..];
    if t.starts_with('{') || t.starts_with('[') {
        return (0, true);
    }
    if let Some(i) = MARKERS.iter().filter_map(|m| s.find(m)).min() {
        return (i, true);
    }
    let mut keep = 0;
    for m in MARKERS {
        for k in (1..m.len()).rev() {
            if m.is_char_boundary(k) && s.ends_with(&m[..k]) {
                keep = keep.max(k);
                break;
            }
        }
    }
    (s.len() - keep, false)
}

async fn finish<E: Encoder>(
    state: &Shared,
    headers: &HeaderMap,
    body: &Value,
    tools: &ToolSet,
    acc: Acc,
    mut out: Sink<E>,
    started: Instant,
) {
    let raw = acc.response();
    let mut fixed = raw.clone();
    let report = repair_response(&mut fixed, tools);
    let final_body = if report.errors.is_empty() {
        let model = body.get("model").and_then(Value::as_str).unwrap_or_default().to_string();
        let trace = Trace { served_by: model.clone(), model, attempts: 1, fallback: false, started };
        record(state, headers, tools, trace, &report, None).await;
        fixed
    } else {
        let mut retry = body.clone();
        if let Some(msgs) = retry.get_mut("messages").and_then(Value::as_array_mut) {
            msgs.extend(feedback(&raw, &report.errors));
        }
        resume(state, headers, &retry, tools, Some(report), started).await.unwrap_or(raw)
    };
    out.send(done(&final_body, &acc.content[..acc.sent]));
}

fn done(resp: &Value, sent: &str) -> Ev {
    let choice = resp.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let full = message.get("content").and_then(Value::as_str).unwrap_or_default();
    let prefix = sent.trim_end();
    let text = if prefix.is_empty() {
        full
    } else if let Some(rest) = full.strip_prefix(prefix) {
        rest
    } else if full.contains(prefix) {
        ""
    } else {
        full
    }
    .to_string();
    let calls = message.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
    let finish = choice.get("finish_reason").and_then(Value::as_str).unwrap_or("stop").to_string();
    Ev::Done { text, calls, finish, usage: resp.get("usage").filter(|u| !u.is_null()).cloned() }
}

fn sse_data(v: &Value) -> String {
    format!("data: {v}\n\n")
}

pub struct OpenAi {
    pub model: Value,
    pub include_usage: bool,
    pub created: u64,
}

impl OpenAi {
    fn chunk(&self, delta: Value, finish: Value) -> String {
        sse_data(&json!({
            "id": "chatcmpl-mend",
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}],
        }))
    }
}

impl Encoder for OpenAi {
    fn start(&mut self) -> String {
        self.chunk(json!({"role": "assistant", "content": ""}), Value::Null)
    }

    fn event(&mut self, ev: Ev) -> String {
        match ev {
            Ev::Reasoning(key, r) => {
                let mut delta = Map::new();
                delta.insert(key, json!(r));
                self.chunk(Value::Object(delta), Value::Null)
            }
            Ev::Text(t) => self.chunk(json!({"content": t}), Value::Null),
            Ev::Done { text, calls, finish, usage } => {
                let mut s = String::new();
                if !text.is_empty() {
                    s.push_str(&self.chunk(json!({"content": text}), Value::Null));
                }
                for (i, call) in calls.iter().enumerate() {
                    s.push_str(&self.chunk(
                        json!({"tool_calls": [{
                            "index": i,
                            "id": call.get("id"),
                            "type": "function",
                            "function": {"name": call.pointer("/function/name"), "arguments": call.pointer("/function/arguments")},
                        }]}),
                        Value::Null,
                    ));
                }
                s.push_str(&self.chunk(json!({}), json!(finish)));
                if let Some(u) = usage.filter(|_| self.include_usage) {
                    s.push_str(&sse_data(&json!({
                        "id": "chatcmpl-mend", "object": "chat.completion.chunk", "created": self.created,
                        "model": self.model, "choices": [], "usage": u,
                    })));
                }
                s.push_str("data: [DONE]\n\n");
                s
            }
        }
    }
}

pub struct Anthropic {
    pub model: String,
    pub id: String,
    blocks: usize,
    open: Option<&'static str>,
}

impl Anthropic {
    pub fn new(model: String) -> Self {
        Self { model, id: format!("msg_mend_{}", crate::telemetry::now()), blocks: 0, open: None }
    }

    fn event(name: &str, data: Value) -> String {
        format!("event: {name}\ndata: {data}\n\n")
    }

    fn close(&mut self) -> String {
        match self.open.take() {
            Some(_) => Self::event("content_block_stop", json!({"type": "content_block_stop", "index": self.blocks - 1})),
            None => String::new(),
        }
    }

    fn open_block(&mut self, kind: &'static str, block: Value) -> String {
        let mut s = self.close();
        s.push_str(&Self::event("content_block_start", json!({"type": "content_block_start", "index": self.blocks, "content_block": block})));
        self.blocks += 1;
        self.open = Some(kind);
        s
    }

    fn delta(&self, delta: Value) -> String {
        Self::event("content_block_delta", json!({"type": "content_block_delta", "index": self.blocks - 1, "delta": delta}))
    }
}

impl Encoder for Anthropic {
    fn start(&mut self) -> String {
        Self::event("message_start", json!({"type": "message_start", "message": {
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 0, "output_tokens": 0},
        }}))
    }

    fn event(&mut self, ev: Ev) -> String {
        match ev {
            Ev::Reasoning(_, r) => {
                let mut s = String::new();
                if self.open != Some("thinking") {
                    s.push_str(&self.open_block("thinking", json!({"type": "thinking", "thinking": "", "signature": ""})));
                }
                s.push_str(&self.delta(json!({"type": "thinking_delta", "thinking": r})));
                s
            }
            Ev::Text(t) => {
                let mut s = String::new();
                if self.open != Some("text") {
                    s.push_str(&self.open_block("text", json!({"type": "text", "text": ""})));
                }
                s.push_str(&self.delta(json!({"type": "text_delta", "text": t})));
                s
            }
            Ev::Done { text, calls, finish, usage } => {
                let mut s = String::new();
                if !text.is_empty() {
                    if self.open != Some("text") {
                        s.push_str(&self.open_block("text", json!({"type": "text", "text": ""})));
                    }
                    s.push_str(&self.delta(json!({"type": "text_delta", "text": text})));
                }
                for call in &calls {
                    let input = match call.pointer("/function/arguments") {
                        Some(Value::String(a)) => parse_lenient(a).filter(Value::is_object).unwrap_or(json!({})),
                        _ => json!({}),
                    };
                    s.push_str(&self.open_block("tool_use", json!({
                        "type": "tool_use", "id": call.get("id"), "name": call.pointer("/function/name"), "input": {}
                    })));
                    s.push_str(&self.delta(json!({"type": "input_json_delta", "partial_json": input.to_string()})));
                }
                s.push_str(&self.close());
                let stop = if !calls.is_empty() {
                    "tool_use"
                } else if finish == "length" {
                    "max_tokens"
                } else {
                    "end_turn"
                };
                let usage = usage.unwrap_or(Value::Null);
                s.push_str(&Self::event("message_delta", json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": stop, "stop_sequence": null},
                    "usage": {
                        "input_tokens": usage.get("prompt_tokens").cloned().unwrap_or(json!(0)),
                        "output_tokens": usage.get("completion_tokens").cloned().unwrap_or(json!(0)),
                    },
                })));
                s.push_str(&Self::event("message_stop", json!({"type": "message_stop"})));
                s
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_text_streams_but_tool_markers_are_held() {
        assert_eq!(safe_end("Hello there"), (11, false));
        assert_eq!(safe_end("Let me check.\n<tool_call>{\"na"), (14, true));
        assert_eq!(safe_end("Let me check.\n<tool"), (14, false));
        assert_eq!(safe_end("  {\"name\": \"bash\""), (0, true));
        assert_eq!(safe_end("Run:\n```js"), (5, false));
    }

    #[test]
    fn done_sends_only_unsent_text() {
        let resp = json!({"choices": [{"finish_reason": "tool_calls", "message": {"content": "Let me check.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        ]}}]});
        match done(&resp, "Let me check.\n") {
            Ev::Done { text, calls, finish, .. } => {
                assert_eq!(text, "");
                assert_eq!(calls.len(), 1);
                assert_eq!(finish, "tool_calls");
            }
            _ => panic!(),
        }
        match done(&resp, "") {
            Ev::Done { text, .. } => assert_eq!(text, "Let me check."),
            _ => panic!(),
        }
    }

    #[test]
    fn anthropic_encoder_orders_blocks() {
        let mut enc = Anthropic::new("m".into());
        let mut s = enc.start();
        s.push_str(&enc.event(Ev::Reasoning("reasoning".into(), "hmm".into())));
        s.push_str(&enc.event(Ev::Text("Hi".into())));
        s.push_str(&enc.event(Ev::Done {
            text: String::new(),
            calls: vec![json!({"id": "c1", "function": {"name": "Read", "arguments": "{\"path\":\"a\"}"}})],
            finish: "tool_calls".into(),
            usage: Some(json!({"prompt_tokens": 5, "completion_tokens": 2})),
        }));
        let events: Vec<&str> = s.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
        assert_eq!(events, [
            "message_start",
            "content_block_start", "content_block_delta",
            "content_block_stop", "content_block_start", "content_block_delta",
            "content_block_stop", "content_block_start", "content_block_delta",
            "content_block_stop", "message_delta", "message_stop",
        ]);
        assert!(s.contains(r#""stop_reason":"tool_use""#));
        assert!(s.contains(r#""index":2"#));
    }

    #[test]
    fn openai_encoder_ends_with_done() {
        let mut enc = OpenAi { model: json!("m"), include_usage: true, created: 1 };
        let s = enc.event(Ev::Done { text: "ok".into(), calls: vec![], finish: "stop".into(), usage: Some(json!({"total_tokens": 1})) });
        assert!(s.contains(r#""content":"ok""#));
        assert!(s.contains(r#""usage":{"total_tokens":1}"#));
        assert!(s.ends_with("data: [DONE]\n\n"));
    }
}
