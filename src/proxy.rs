use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::config::Config;
use crate::repair::schema::ToolSet;
use crate::repair::{Report, repair_choice};
use crate::stream;
use crate::telemetry::{self, Event};

pub struct AppState {
    pub cfg: Config,
    pub client: reqwest::Client,
}

pub type Shared = Arc<AppState>;

fn auth(state: &AppState, headers: &HeaderMap) -> Option<String> {
    match &state.cfg.api_key {
        Some(k) => Some(format!("Bearer {k}")),
        None => headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .map(String::from)
            .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(|k| format!("Bearer {k}"))),
    }
}

pub fn upstream_request(state: &AppState, headers: &HeaderMap, path: &str) -> reqwest::RequestBuilder {
    let mut req = state.client.post(format!("{}{}", state.cfg.upstream, path));
    if let Some(a) = auth(state, headers) {
        req = req.header(header::AUTHORIZATION, a);
    }
    req
}

fn error(status: StatusCode, message: String) -> Response {
    (status, Json(json!({"error": {"message": message, "type": "mend_error"}}))).into_response()
}

async fn passthrough(state: &AppState, headers: &HeaderMap, body: &Value) -> Response {
    let resp = match upstream_request(state, headers, "/chat/completions").json(body).send().await {
        Ok(r) => r,
        Err(e) => return error(StatusCode::BAD_GATEWAY, format!("upstream unreachable: {e}")),
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = resp.headers().get(header::CONTENT_TYPE).cloned();
    let mut out = Response::new(Body::from_stream(resp.bytes_stream()));
    *out.status_mut() = status;
    if let Some(ct) = content_type.and_then(|c| HeaderValue::from_bytes(c.as_bytes()).ok()) {
        out.headers_mut().insert(header::CONTENT_TYPE, ct);
    }
    out
}

enum Upstream {
    Ok(Value),
    Failed(StatusCode, String),
}

async fn complete(state: &AppState, headers: &HeaderMap, body: &Value) -> Upstream {
    let resp = match upstream_request(state, headers, "/chat/completions").json(body).send().await {
        Ok(r) => r,
        Err(e) => return Upstream::Failed(StatusCode::BAD_GATEWAY, format!("upstream unreachable: {e}")),
    };
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Upstream::Failed(StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY), text);
    }
    match serde_json::from_str(&text) {
        Ok(v) => Upstream::Ok(v),
        Err(e) => Upstream::Failed(StatusCode::BAD_GATEWAY, format!("upstream returned invalid JSON: {e}")),
    }
}

pub fn repair_response(resp: &mut Value, tools: &ToolSet) -> Report {
    let mut merged = Report::default();
    let mut seq = 0;
    for choice in resp.get_mut("choices").and_then(Value::as_array_mut).into_iter().flatten() {
        let r = repair_choice(choice, tools, &mut seq);
        merged.format = merged.format.or(r.format);
        merged.fixes.extend(r.fixes);
        merged.errors.extend(r.errors);
        merged.rejected.extend(r.rejected);
    }
    merged.fixes.sort_unstable();
    merged.fixes.dedup();
    merged
}

pub fn feedback(resp: &Value, errors: &[String]) -> [Value; 2] {
    let message = resp.pointer("/choices/0/message").cloned().unwrap_or(Value::Null);
    let mut said = message.get("content").and_then(Value::as_str).unwrap_or_default().to_string();
    if let Some(calls) = message.get("tool_calls").filter(|c| c.as_array().is_some_and(|a| !a.is_empty())) {
        if !said.is_empty() {
            said.push('\n');
        }
        said.push_str(&calls.to_string());
    }
    [
        json!({"role": "assistant", "content": said}),
        json!({"role": "user", "content": format!(
            "Your previous tool call could not be executed: {} Reply again with a valid tool call that uses an exact tool name and JSON arguments matching its schema.",
            errors.join(" ")
        )}),
    ]
}

pub async fn chat(State(state): State<Shared>, headers: HeaderMap, Json(mut body): Json<Value>) -> Response {
    override_model(&state.cfg, &mut body);
    let tools = ToolSet::from_openai(body.get("tools"));
    if tools.is_empty() {
        return passthrough(&state, &headers, &body).await;
    }
    let wants_stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let result = if wants_stream {
        let enc = stream::OpenAi {
            model: body.get("model").cloned().unwrap_or(Value::Null),
            include_usage: body.pointer("/stream_options/include_usage").and_then(Value::as_bool).unwrap_or(false),
            created: telemetry::now(),
        };
        stream::respond(state.clone(), headers, body, tools, enc).await
    } else {
        run(&state, &headers, &body, &tools).await.map(|v| Json(v).into_response())
    };
    result.unwrap_or_else(|Failure { status, body }| (status, [(header::CONTENT_TYPE, "application/json")], body).into_response())
}

pub fn override_model(cfg: &Config, body: &mut Value) {
    if let (Some(m), Some(obj)) = (&cfg.model, body.as_object_mut()) {
        obj.insert("model".into(), Value::String(m.clone()));
    }
}

pub struct Failure {
    pub status: StatusCode,
    pub body: String,
}

pub async fn run(state: &AppState, headers: &HeaderMap, body: &Value, tools: &ToolSet) -> Result<Value, Failure> {
    resume(state, headers, body, tools, None, Instant::now()).await
}

pub async fn resume(
    state: &AppState,
    headers: &HeaderMap,
    body: &Value,
    tools: &ToolSet,
    prior: Option<Report>,
    started: Instant,
) -> Result<Value, Failure> {
    let model = body.get("model").and_then(Value::as_str).unwrap_or_default().to_string();

    let mut request = body.clone();
    if let Some(obj) = request.as_object_mut() {
        obj.insert("stream".into(), Value::Bool(false));
        obj.remove("stream_options");
    }

    let mut attempts = u32::from(prior.is_some());
    let mut first_report: Option<Report> = prior;
    let mut last: Option<(Value, Value, Report)> = None;
    let mut fallback = false;
    let mut served_by = model.clone();

    while attempts <= state.cfg.retries {
        attempts += 1;
        let raw = match complete(state, headers, &request).await {
            Upstream::Ok(v) => v,
            Upstream::Failed(status, text) if attempts == 1 => {
                return Err(Failure { status, body: text });
            }
            Upstream::Failed(..) => break,
        };
        let mut fixed = raw.clone();
        let report = repair_response(&mut fixed, tools);
        let done = report.errors.is_empty();
        if done {
            last = Some((raw, fixed, report));
            break;
        }
        if let Some(msgs) = request.get_mut("messages").and_then(Value::as_array_mut) {
            msgs.extend(feedback(&raw, &report.errors));
        }
        if first_report.is_none() {
            first_report = Some(report.clone());
        }
        last = Some((raw, fixed, report));
    }

    let failed = last.as_ref().is_none_or(|(_, _, r)| !r.errors.is_empty());
    if failed {
        if let Some(fb) = state.cfg.fallback_model.clone() {
            let mut req = body.clone();
            if let Some(obj) = req.as_object_mut() {
                obj.insert("model".into(), Value::String(fb.clone()));
                obj.insert("stream".into(), Value::Bool(false));
                obj.remove("stream_options");
            }
            if let Upstream::Ok(raw) = complete(state, headers, &req).await {
                let mut fixed = raw.clone();
                let report = repair_response(&mut fixed, tools);
                fallback = true;
                served_by = fb;
                last = Some((raw, fixed, report));
            }
        }
    }

    let Some((raw, fixed, report)) = last else {
        return Err(Failure {
            status: StatusCode::BAD_GATEWAY,
            body: json!({"error": {"message": "upstream failed after retries", "type": "mend_error"}}).to_string(),
        });
    };
    let ok = report.errors.is_empty();
    let trace = Trace { model, served_by, attempts, fallback, started };
    record(state, headers, tools, trace, &report, first_report).await;
    Ok(if ok { fixed } else { raw })
}

pub struct Trace {
    pub model: String,
    pub served_by: String,
    pub attempts: u32,
    pub fallback: bool,
    pub started: Instant,
}

pub async fn record(
    state: &AppState,
    headers: &HeaderMap,
    tools: &ToolSet,
    trace: Trace,
    report: &Report,
    first_report: Option<Report>,
) {
    let Trace { model, served_by, attempts, fallback, started } = trace;
    let ok = report.errors.is_empty();
    let outcome = match (ok, attempts > 1 || fallback, report.touched() || first_report.is_some()) {
        (false, _, _) => "failed",
        (true, true, _) => "recovered",
        (true, false, true) => "repaired",
        (true, false, false) => "clean",
    };
    let (errors, rejected) = first_report
        .map(|r| (r.errors, r.rejected))
        .unwrap_or_else(|| (report.errors.clone(), report.rejected.clone()));
    tracing::info!(model, outcome, attempts, fallback, format = ?report.format, fixes = ?report.fixes, "chat");
    telemetry::record(
        state.cfg.log_path.as_deref(),
        &Event {
            ts: telemetry::now(),
            model,
            served_by,
            harness: headers.get(header::USER_AGENT).and_then(|v| v.to_str().ok()).map(String::from),
            tools: tools.tools.len(),
            attempts,
            fallback,
            format: report.format,
            fixes: report.fixes.clone(),
            errors,
            rejected,
            outcome,
            latency_ms: started.elapsed().as_millis() as u64,
        },
    )
    .await;
}

pub async fn models(State(state): State<Shared>, headers: HeaderMap) -> Response {
    let mut req = state.client.get(format!("{}/models", state.cfg.upstream));
    if let Some(a) = auth(&state, &headers) {
        req = req.header(header::AUTHORIZATION, a);
    }
    match req.send().await {
        Ok(r) => {
            let status = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            (status, [(header::CONTENT_TYPE, "application/json")], r.text().await.unwrap_or_default()).into_response()
        }
        Err(e) => error(StatusCode::BAD_GATEWAY, format!("upstream unreachable: {e}")),
    }
}
