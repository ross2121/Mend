# mend

A small Rust proxy that makes open-weight models reliable inside coding agents.

Open models (Qwen, GLM, Kimi, DeepSeek, Mistral, gpt-oss) often break tool calls: malformed JSON arguments, calls written as text or XML in the reply instead of as structured `tool_calls`, wrong tool names, or strings where the schema wants numbers. Agent harnesses then stall or loop. `mend` sits between the harness and the model server, repairs what it can, asks the model to retry when it cannot, and falls back to a stronger model as a last resort.

```
pi / OpenCode / Codex / Cline ──► mend :4141 ──► Ollama · vLLM · OpenRouter · Together · Groq …
```

## What it fixes

| Problem | What mend does |
|---|---|
| Broken argument JSON (trailing commas, single quotes, `True`/`None`, unquoted keys, truncation, code fences, double-encoded strings) | Parses leniently and re-serializes |
| Tool calls embedded in the reply text | Extracts them into real `tool_calls` for Hermes/Qwen2.5 `<tool_call>{json}</tool_call>`, Qwen3 XML `<function=…><parameter=…>`, GLM `<arg_key>/<arg_value>`, Kimi K2 `<\|tool_call_begin\|>`, DeepSeek `<｜tool▁call▁begin｜>`, Mistral `[TOOL_CALLS]`, and bare JSON `{"name", "arguments"}` |
| Wrong tool or argument names (`ReadFile`, `read-file`, `Path`) | Matches them to the declared names |
| Wrong argument types (`"20"` for an integer, `"true"` for a boolean) | Coerces using the tool's JSON schema |
| Unknown tool or missing required arguments | Sends the model a precise error and retries (`MEND_RETRIES`) |
| Still failing | Re-runs the request on `MEND_FALLBACK_MODEL` |

Requests without `tools` are streamed straight through untouched.

## Run

```bash
cargo build --release
MEND_UPSTREAM=http://localhost:11434/v1 ./target/release/mend
```

| Variable | Default | Meaning |
|---|---|---|
| `MEND_UPSTREAM` | `http://localhost:11434/v1` | Any OpenAI-compatible base URL |
| `MEND_API_KEY` | unset | Upstream key; if unset, the client's `Authorization` header is forwarded |
| `MEND_PORT` | `4141` | Listen port (binds 127.0.0.1) |
| `MEND_RETRIES` | `1` | Corrective retries before falling back |
| `MEND_FALLBACK_MODEL` | unset | Model on the same upstream used when retries fail |
| `MEND_LOG` | `mend-events.jsonl` | Per-request event log; `off` to disable |

OpenRouter example:

```bash
MEND_UPSTREAM=https://openrouter.ai/api/v1 \
MEND_API_KEY=$OPENROUTER_API_KEY \
MEND_FALLBACK_MODEL=anthropic/claude-sonnet-5.5 \
./target/release/mend
```

## Use with pi

Add a provider to `~/.pi/agent/models.json`, then pick it with `/model`:

```json
{
  "providers": {
    "mend": {
      "baseUrl": "http://localhost:4141/v1",
      "api": "openai-completions",
      "apiKey": "mend",
      "models": [{ "id": "qwen3-coder:30b" }]
    }
  }
}
```

Any harness that accepts a custom OpenAI-compatible base URL works the same way.

## Event log

Every tool-enabled request appends one line to the event log:

```json
{"model":"qwen3-coder","served_by":"qwen3-coder","harness":"pi/0.83.0","tools":7,"attempts":2,"fallback":false,"format":"qwen3_xml","fixes":["argument_type"],"errors":["Unknown tool `delete_everything`. Available tools: bash."],"outcome":"recovered","latency_ms":2140}
```

`outcome` is `clean`, `repaired`, `recovered` (needed a retry or fallback) or `failed`. These logs are the raw material for a public model × harness reliability leaderboard.

## Limits

- When the request has tools, mend asks the upstream for a complete response and then replays it as SSE. Text streams in one burst instead of token by token. True incremental repair is next.
- OpenAI Chat Completions only for now; Anthropic Messages (for Claude Code) is next.
