use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::io::AsyncWriteExt;

#[derive(Debug, Serialize)]
pub struct Event {
    pub ts: u64,
    pub model: String,
    pub served_by: String,
    pub harness: Option<String>,
    pub tools: usize,
    pub attempts: u32,
    pub fallback: bool,
    pub format: Option<&'static str>,
    pub fixes: Vec<&'static str>,
    pub errors: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub rejected: Vec<String>,
    pub outcome: &'static str,
    pub latency_ms: u64,
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub async fn record(path: Option<&str>, event: &Event) {
    let Some(path) = path else { return };
    let Ok(mut line) = serde_json::to_string(event) else { return };
    line.push('\n');
    let file = tokio::fs::OpenOptions::new().create(true).append(true).open(path).await;
    match file {
        Ok(mut f) => {
            if let Err(e) = f.write_all(line.as_bytes()).await {
                tracing::warn!("telemetry write failed: {e}");
            }
        }
        Err(e) => tracing::warn!("telemetry open failed: {e}"),
    }
}
