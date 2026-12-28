mod anthropic;
mod config;
mod proxy;
mod repair;
mod stream;
mod telemetry;

use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use tracing_subscriber::EnvFilter;

use config::Config;
use proxy::AppState;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let cfg = Config::from_env();
    let addr = format!("127.0.0.1:{}", cfg.port);
    tracing::info!(upstream = %cfg.upstream, fallback = ?cfg.fallback_model, retries = cfg.retries, "mend listening on http://{addr}/v1");

    let state = Arc::new(AppState { cfg, client: reqwest::Client::new() });
    let app = Router::new()
        .route("/v1/chat/completions", post(proxy::chat))
        .route("/chat/completions", post(proxy::chat))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route("/v1/models", get(proxy::models))
        .route("/models", get(proxy::models))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
