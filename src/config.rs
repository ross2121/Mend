use std::env;

#[derive(Debug, Clone)]
pub struct Config {
    pub port: u16,
    pub upstream: String,
    pub api_key: Option<String>,
    pub fallback_model: Option<String>,
    pub model: Option<String>,
    pub retries: u32,
    pub log_path: Option<String>,
}

impl Config {
    pub fn from_env() -> Self {
        let upstream = env::var("MEND_UPSTREAM").unwrap_or_else(|_| "http://localhost:11434/v1".into());
        Self {
            port: env::var("MEND_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(4141),
            upstream: upstream.trim_end_matches('/').to_string(),
            api_key: env::var("MEND_API_KEY").ok().filter(|k| !k.is_empty()),
            fallback_model: env::var("MEND_FALLBACK_MODEL").ok().filter(|m| !m.is_empty()),
            model: env::var("MEND_MODEL").ok().filter(|m| !m.is_empty()),
            retries: env::var("MEND_RETRIES").ok().and_then(|r| r.parse().ok()).unwrap_or(1),
            log_path: match env::var("MEND_LOG") {
                Ok(p) if p.is_empty() || p == "off" => None,
                Ok(p) => Some(p),
                Err(_) => Some("mend-events.jsonl".into()),
            },
        }
    }
}
