# mend

A small Rust proxy that makes open-weight models reliable inside coding agents.

Open models (Qwen, GLM, Kimi, DeepSeek, Mistral, gpt-oss) often break tool calls: malformed JSON arguments, calls written as text or XML in the reply instead of as structured `tool_calls`, wrong tool names, or strings where the schema wants numbers. Agent harnesses then stall or loop. `mend` sits between the harness and the model server, repairs what it can, asks the model to retry when it cannot, and falls back to a stronger model as a last resort.

```
Claude Code / pi / OpenCode / Codex / Cline ──► mend :4141 ──► Ollama · vLLM · OpenRouter · Together · Groq …
```

mend speaks both the OpenAI Chat Completions API (`/v1/chat/completions`) and the Anthropic Messages API (`/v1/messages`), so Claude Code can run on any open model behind an OpenAI-compatible server.

## What it fixes

| Problem | What mend does |
|---|---|
| Broken argument JSON (trailing commas, single quotes, `True`/`None`, unquoted keys, truncation, code fences, double-encoded strings) | Parses leniently and re-serializes |
| Tool calls embedded in the reply text | Extracts them into real `tool_calls` for Hermes/Qwen2.5 `<tool_call>{json}</tool_call>`, Qwen3 XML `<function=…><parameter=…>`, GLM `<arg_key>/<arg_value>`, Kimi K2 `<\|tool_call_begin\|>`, DeepSeek `<｜tool▁call▁begin｜>`, Mistral `[TOOL_CALLS]`, and bare JSON `{"name", "arguments"}` |
| Wrong tool or argument names (`ReadFile`, `read-file`, `Path`) | Matches them to the declared names |
| Common argument synonyms (`file`/`fp` for `path`, `text`/`body` for `content`, `cmd` for `command`) | Renames them when the real argument is missing |
| Wrong argument types (`"20"` for an integer, `"true"` for a boolean) | Coerces using the tool's JSON schema |
| Unknown tool or missing required arguments | Sends the model a precise error and retries (`MEND_RETRIES`) |
| Still failing | Re-runs the request on `MEND_FALLBACK_MODEL` |

Requests without `tools` on the OpenAI endpoint are streamed straight through untouched. With tools, text and reasoning still stream token by token; mend only holds back output that looks like the start of a tool call, then repairs the calls once the turn ends.

## Install

```bash
cargo install --git https://github.com/ross2121/Mend
mend
```

or build from source:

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
| `MEND_MODEL` | unset | Replace the model in every request (needed for Claude Code, which asks for `claude-*` models) |
| `MEND_LOG` | `mend-events.jsonl` | Per-request event log; `off` to disable |

OpenRouter example:

```bash
MEND_UPSTREAM=https://openrouter.ai/api/v1 \
MEND_API_KEY=$OPENROUTER_API_KEY \
MEND_FALLBACK_MODEL=anthropic/claude-sonnet-5.5 \
./target/release/mend
```

## Use with Claude Code

```bash
MEND_MODEL=qwen3:8b mend
```

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:4141 ANTHROPIC_AUTH_TOKEN=local claude
```

Claude Code's system prompt is long, so give local models a large context window (for Ollama: a Modelfile with `PARAMETER num_ctx 32768`). Thinking from reasoning models is shown as thinking blocks.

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

`outcome` is `clean`, `repaired`, `recovered` (needed a retry or fallback) or `failed`. When a call is rejected, `rejected` lists the tool and the argument names the model used (for example `read(fp)`), never the values, so logs can be shared without leaking code. These logs are the raw material for a public model × harness reliability leaderboard.

## Limits

- Tool calls are repaired when the turn ends, so a tool call's arguments arrive in one piece rather than streaming.
- Thinking blocks sent back to Claude Code carry no signature; mend drops them from later requests.
- Retries and fallback for a streamed turn run without streaming.
- `/v1/messages/count_tokens` returns an estimate (characters / 4).
