# API Reference, Clients & Live Dashboard

For the [standalone TP2 server](../tp2/README.md#diagnostics), `GET /api/metrics` includes `dflash.copy_commits` and `dflash.copy_draft_hits`. Divide their changes over the same interval to get tokens per copy round. Subtract them from `total_commits` and `total_rounds` respectively to calculate the neural average. Skip a ratio when the corresponding round count is zero.

When started with `--serve 0.0.0.0:8080`, Ferrence serves an OpenAI-compatible HTTP/SSE API alongside its built-in web dashboard on the same port.

## Using the monitor

Open `/` on the server or bookmark a view such as `/#experts`, `/#dflash`, `/#requests`, `/#hardware` or `/#logs`. The root server can load and unload catalog models. The standalone TP2 server displays its configured model.

- **Requests** shows the active request, queue, recent completions, token volume and cache totals. The rate charts use the last 60 one-second server samples. Hover or use the arrow keys to inspect a sample. A prefill spike records the highest rate reported in that sampling interval.
- **DFlash2** shows committed tokens per verify round, including the target token. The top card labels the active request or the session. The tab badge is always the session average. The scatterplot pairs request-level yield and decode speed for completed requests with both measurements among the latest 20. Use the arrow keys to step through them, newest first. Prompt and sampling differences can affect both numbers.
- **Experts** shows the TP2 router’s sampled selections. Each cell is an expert ID in one layer. Both GPUs compute half the width of each routed expert. The color shows how recently that expert was selected. The smaller Requests preview takes the maximum heat in each group of neighboring experts. Select a 64-ID range to zoom in. Touch, hover or use the arrow keys to inspect cells.
- **Hardware** counts detected adapters, including standby GPUs. DFlash2 and Experts list only devices with a confirmed execution role. If several cards report the same role, the monitor leaves their individual expert counts blank. The root single-GPU HIP server reports placement without routing samples.
- **Pause** freezes dashboard updates. Inference continues. The Live button in Logs freezes only that list. The browser stops polling when the page is hidden.

### TP2 expert activity

`GET /api/metrics` can include `expert_map` with `layers`, `experts_per_layer`, `top_k`, `samples` and a row-major byte array `heat`. Read the byte at `layer * experts_per_layer + expert_id`. A sampled hit starts at 255. Heat halves every 350 ms and goes to zero after 2.8 seconds. Zero can also mean the expert has never been sampled.

The sampler runs at most once every 50 ms during decode. It reads the committed input row of a speculative round, or each active row in a sampled ordinary batch. Prefill and speculative guesses are excluded. `samples` counts decoded rows sampled since startup. The map shows recency, so a zero cell can still have participated between samples.

The root hybrid engine reports relative activity in 16 groups per layer. Its colors show the placement of one representative expert per group. The monitor labels older TP2 activity pulses as an illustration when measured data is unavailable.

### Browser checks

Both binaries embed the dashboard at build time. Rebuild after editing the web files. No browser package or external font service is required at runtime.

The optional regression test uses synthetic metrics in headless Chrome. It intercepts all requests, including model actions. Run from the repository root with Node.js 20 or newer and Chrome installed. Set `CHROME` to a custom executable path if needed.

```bash
test_dir="$(mktemp -d)"
npm install --prefix "$test_dir" --ignore-scripts --no-save playwright-core@1.65.2
NODE_PATH="$test_dir/node_modules" node scripts/test_dashboard.cjs --timings
```

Omit `--timings` for the shorter functional checks. The timing run measures animation callbacks, displayed value changes and frame intervals with the Requests and Experts tabs open at desktop and mobile widths. Metrics arrive about every 250 ms during activity and every 600 ms at idle. The browser interpolates between samples using `requestAnimationFrame` and honors reduced-motion preferences. Actual frame rate depends on the client and display. Rounded values can stay unchanged for several frames.

---

## 1. Endpoints Overview

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Live monitor with decode and prefill history, DFlash2 yield, expert activity, hardware and logs |
| `GET` | `/health` or `/v1/health` | Health check (`200 OK` when ready) |
| `GET` | `/v1/models` | List configured models, load status (`loaded`/`loading`/`unloaded`), context length, and vision flag |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions (streaming SSE & non-streaming, tool calling, thinking tags, base64 images) |
| `POST` | `/v1/completions` | Legacy raw text completions |
| `GET` | `/api/metrics` | Full live JSON telemetry snapshot (decode/prefill tok/s, DFlash2 stats, hybrid hot-hit %, prefix cache, recent requests) |
| `POST` | `/api/models/load` | Root server only. Hot-load or swap a model from `models.json` (`{"model": "qwen4-35b-a3b", "wait": true}`) |
| `POST` | `/api/models/unload` | Root server only. Unload the active model and free GPU VRAM |
| `POST` | `/api/tune` | Root server only. Live runtime tuning without restarting (DFlash2 `verify_m`, `adapt_gamma`, `no_rebalance`, `c2_batch`) |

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
