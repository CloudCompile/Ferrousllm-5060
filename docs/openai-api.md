# Local OpenAI-compatible API

`serve` exposes the engine over HTTP on `127.0.0.1:8080` (override with `--port`/`--host`).

```
lumiserve-llm serve --model C:\Users\you\.ferrousllm\models\<model>.gguf --ctx 32768 --port 8080
```

Endpoints:

- `GET  /v1/models` (alias `/models`)
- `POST /v1/chat/completions` (alias `/chat/completions`), streaming SSE and non-streaming
- `POST /v1/completions` (alias `/completions`)

Point any OpenAI client at `http://127.0.0.1:8080/v1` with any non-empty API key. Example:

```
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is 2+2?"}],"max_tokens":64}'
```

Chat requests go through the model's chat template, so the instruct behaviour (and
the thinking block) is used. Plain `run` / the launcher's Run box sends the raw prompt
text unless you add `--chat`, which is why short completions there can wander — for
agent use always go through `/v1/chat/completions`.

Tool calling: the server parses `tools`/`tool_calls` from the response
(`grammar::parse_tool_calls`) and supports `response_format` JSON schemas, which is
what the agentic workflows need.

Supported model paths for `serve`: `qwen4exp`, `nemochonk`, the generic engine, and
`qwen35` (Qwen3.5 / Qwen3.8 dense, including the default 9B build).
