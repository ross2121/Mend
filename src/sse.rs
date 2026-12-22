use serde_json::{Map, Value, json};

pub fn synthesize(response: &Value, include_usage: bool) -> String {
    let id = response.get("id").cloned().unwrap_or(json!("chatcmpl-mend"));
    let created = response.get("created").cloned().unwrap_or(json!(0));
    let model = response.get("model").cloned().unwrap_or(Value::Null);
    let chunk = |choices: Value| {
        json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": choices,
        })
    };

    let mut out = String::new();
    let mut emit = |v: Value| {
        out.push_str("data: ");
        out.push_str(&v.to_string());
        out.push_str("\n\n");
    };

    for choice in response.get("choices").and_then(Value::as_array).into_iter().flatten() {
        let index = choice.get("index").cloned().unwrap_or(json!(0));
        let message = choice.get("message").cloned().unwrap_or(Value::Null);

        let mut first = Map::new();
        first.insert("role".into(), json!("assistant"));
        for key in ["reasoning_content", "reasoning"] {
            if let Some(r) = message.get(key).filter(|r| r.as_str().is_some_and(|s| !s.is_empty())) {
                first.insert(key.into(), r.clone());
            }
        }
        if let Some(c) = message.get("content").filter(|c| c.as_str().is_some_and(|s| !s.is_empty())) {
            first.insert("content".into(), c.clone());
        } else {
            first.insert("content".into(), json!(""));
        }
        emit(chunk(json!([{"index": index, "delta": first, "logprobs": null, "finish_reason": null}])));

        for (i, call) in message.get("tool_calls").and_then(Value::as_array).into_iter().flatten().enumerate() {
            let delta = json!({"tool_calls": [{
                "index": i,
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": call.pointer("/function/name"),
                    "arguments": call.pointer("/function/arguments"),
                }
            }]});
            emit(chunk(json!([{"index": index, "delta": delta, "logprobs": null, "finish_reason": null}])));
        }

        let finish = choice.get("finish_reason").cloned().unwrap_or(json!("stop"));
        emit(chunk(json!([{"index": index, "delta": {}, "logprobs": null, "finish_reason": finish}])));
    }

    if include_usage {
        if let Some(usage) = response.get("usage") {
            let mut last = chunk(json!([]));
            last["usage"] = usage.clone();
            emit(last);
        }
    }
    out.push_str("data: [DONE]\n\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_tool_calls_then_done() {
        let resp = json!({"id": "x", "created": 1, "model": "m", "usage": {"total_tokens": 3}, "choices": [{
            "index": 0, "finish_reason": "tool_calls",
            "message": {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}
            ]}
        }]});
        let s = synthesize(&resp, true);
        let events: Vec<Value> = s
            .split("\n\n")
            .filter_map(|e| e.strip_prefix("data: "))
            .filter(|e| *e != "[DONE]")
            .map(|e| serde_json::from_str(e).unwrap())
            .collect();
        assert_eq!(events.len(), 4);
        assert_eq!(events[1]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(events[1]["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
        assert_eq!(events[2]["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(events[3]["usage"]["total_tokens"], 3);
        assert!(s.ends_with("data: [DONE]\n\n"));
    }
}
