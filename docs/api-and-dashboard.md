# API Reference, Clients & Live Dashboard

When started with `--serve 0.0.0.0:8080`, Ferrence serves an OpenAI-compatible HTTP/SSE API alongside its built-in web dashboard on the same port.

---

## 1. Endpoints Overview

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Live Web Dashboard (telemetry, tok/s graphs, hot/cold expert heatmap, model switcher) |
| `GET` | `/health` or `/v1/health` | Health check (`200 OK` when ready) |
| `GET` | `/v1/models` | List configured models, load status (`loaded`/`loading`/`unloaded`), context length, and vision flag |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (streaming SSE & non-streaming, tool calling, thinking tags, base64 images) |
| `POST` | `/v1/completions` | Legacy raw text completions |
| `GET` | `/api/metrics` | Full live JSON telemetry snapshot (decode/prefill tok/s, DFlash2 stats, hybrid hot-hit %, prefix cache, recent requests) |
| `POST` | `/api/models/load` | Hot-load or swap a model from `models.json` (`{"model": "qwen4-35b-a3b", "wait": true}`) |
| `POST` | `/api/models/unload` | Unload the active model and free GPU VRAM |
| `POST` | `/api/tune` | Live runtime tuning without restarting (DFlash2 `verify_m`, `adapt_gamma`, `no_rebalance`, `c2_batch`) |

> **Auto-swap on request:** If a `/v1/chat/completions` request names a different model from `models.json`, Ferrence automatically unloads the current model and loads the requested one before answering.

---

## 2. Example Requests

### Standard streaming chat
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "stream": true,
    "temperature": 0.4,
    "max_tokens": 512,
    "messages": [
      {"role": "system", "content": "You are a concise Rust engineer."},
      {"role": "user", "content": "Explain Pin<Box<T>> in 3 bullet points."}
    ]
  }'
```

### Disabling Thinking Mode (`<think>...</think>`)
Pass `chat_template_kwargs.enable_thinking: false` for fast non-thinking answers (or `reasoning_effort` for thinking control):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "temperature": 0.0,
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": false},
    "messages": [{"role": "user", "content": "Write a Python one-liner to flatten a 2D list."}]
  }'
```

### Multimodal vision request (base64 data URI)
```bash
IMG_B64=$(base64 -w0 screenshot.png)
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"qwen4-35b-a3b\",
    \"max_tokens\": 256,
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMG_B64}\"}},
        {\"type\": \"text\", \"text\": \"What error is shown in this screenshot?\"}
      ]
    }]
  }"
```

*(Note: For security, Ferrence decodes `data:image/...;base64,...` data URIs and rejects remote `http://`/`https://` image URLs.)*

### Switching models & live tuning

On native Linux gfx1151, setting [`FERRENCE_PREFETCH_PLE=1`](cli-and-tuning.md) before launch warms the embedding table during each model load, including automatic swaps. Allow for that work when measuring time to readiness. The per-layer rollback fallback (`FERRENCE_NO_BATCHED_RECOVERY=1`) also takes effect at model load. The optional `FERRENCE_COPY_M16=1` widens eligible prompt copies in the automatic DFlash2 verifier. These environment variables leave the API unchanged.

```bash
# Hot-swap to another catalog model and block until ready
curl -X POST http://127.0.0.1:8080/api/models/load \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen4-35b-a3b", "wait": true}'

# Live-tune DFlash2 or toggle C2 batching without restarting
curl -X POST http://127.0.0.1:8080/api/tune \
  -H "Content-Type: application/json" \
  -d '{"verify_m": "auto", "adapt_gamma": 1.30, "c2_batch": true}'
```

---

## 3. Connecting Coding Agents (OpenCode, Pi, etc.)

Point any OpenAI-compatible client at:
- **Base URL:** `http://<server-ip>:8080/v1`
- **API Key:** any non-empty placeholder string (e.g. `local`)
- **Model ID:** any `id` or `alias` from `GET /v1/models` (e.g. `qwen4-35b-a3b`)

### Speed tip for coding agents
Many agent presets default to `temperature: 1.0`. Because DFlash2 speculative decoding predicts tokens much more accurately at lower sampling randomness, setting **`temperature: 0.3–0.6`** for coding sessions often improves real-world tok/s by **+20–40%** while keeping tool calling more reliable.
