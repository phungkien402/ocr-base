# ARCHITECTURE

Deep-dive kiến trúc OCR HealthCare stack.

## Overview

```
                                Internet / LAN
                                     │
                    ┌────────────────┼───────────────┐
                    ▼                                ▼
             OCR extract API                 Chat API (CDSS/RAG)
             POST /v1/extract                POST /v1/chat/completions
                    │                                │
                    │                                │  (Bearer auth)
                    │                                ▼
                    │                    ┌────────────────────────┐
                    │                    │  Auth proxy :7006      │
                    │                    │  ─ Bearer token check  │
                    │                    │  ─ Route theo model    │
                    │                    │  ─ Merge consecutive   │
                    │                    │    user messages       │
                    │                    │  ─ SSE stream forward  │
                    │                    │  ─ Structured log      │
                    │                    └───┬────────────────┬───┘
                    ▼                        │                │
        ┌─────────────────────┐              │                │
        │ ocr-server :7002    │              │                │
        │ FastAPI + slowapi   │              │                │
        │ ─ X-API-Key auth    │              │                │
        │ ─ Rate limit        │              │                │
        │ ─ Structured JSON   │              │                │
        │   log rotating      │              │                │
        └──────────┬──────────┘              │                │
                   │                         │                │
      ┌────────────┴─────────────┐           │                │
      │                          │           │                │
      ▼                          ▼           │                │
┌───────────┐         ┌────────────────┐     │                │
│  YOLO     │         │ VLM fallback   │     ▼                ▼
│  2-stage  │         │ (VLM_ENDPOINT) │  ┌───────┐   ┌───────────┐
│  fast     │         │                │  │ Qwen  │   │ MedGemma  │
│  path     │         │                │  │ :8080 │   │ :8001     │
│           │         │                │  │       │   │           │
│ ~0.25s    │────────►│  ~3s           │  │ 3B    │   │ 4B FP8    │
│ BP only   │         │  Any image     │  │ AWQ   │   │ Gemma3    │
└───────────┘         └────────────────┘  └───┬───┘   └─────┬─────┘
                                              │             │
                                              └──── GPU ────┘
                                                (RTX 5080 / A100 / ...)
```

## Data flow — Extract vital signs

```
1. Client POST /v1/extract multipart file
   │
   ├─ FastAPI auth: X-API-Key = OCR_API_KEY ?
   ├─ FastAPI rate limit: 60/min IP
   │
2. Preprocessor: resize + jpeg encode
   │
3. YOLO 2-stage:
   │  ├─ Stage 1: detect SYS / DIA / PUL regions
   │  ├─ Stage 2: detect digit 0-9 trong từng region crop
   │  └─ Sort digit theo X coord → assemble number
   │
   ├─ Nếu YOLO confident (đủ SYS+DIA+PUL): return NOW
   │     mach = PUL, huyet_ap.tam_thu = SYS, huyet_ap.tam_truong = DIA
   │
   └─ Nếu incomplete: fallback VLM
       │
4. VLM call (httpx async with retry + circuit breaker):
   │  POST VLM_ENDPOINT
   │  body: {"model": VLM_MODEL, "messages": [image + prompt], ...}
   │  timeout: VLM_TIMEOUT_SECONDS
   │
5. Parser 3-tier:
   │  ├─ Try JSON parse
   │  ├─ Try key:value label match (regex)
   │  └─ Fallback pure regex number extract
   │
6. Validator: range check
   │  mach in [30, 220], huyet_ap.tam_thu in [60, 250], ...
   │  Out-of-range → null (không crash, không guess)
   │
7. Storage:
   │  ├─ Save image → OCR_server/data/ocr_storage/YYYY/MM/DD/{uuid}.jpg
   │  └─ Save metadata → same dir /{uuid}.json
   │
8. Emit structured log line to logs/ocr.jsonl
   │  ├─ request_id, elapsed_ms, engine (yolo/vlm)
   │  ├─ client_ip, user_agent, api_key_hash (sha8)
   │  ├─ image_bytes, image_sha8, content_type
   │  └─ fields_count, fields_detected (names only, no values)
   │
9. Response 200 JSON to client
```

## Data flow — Chat completion (CDSS / RAG)

```
1. Client POST /v1/chat/completions (via public URL / LAN)
   │
2. Auth proxy :7006
   │  ├─ Bearer token check: Authorization: Bearer <VLLM_PROXY_KEY>
   │  ├─ Parse body JSON
   │  ├─ Optional: rewrite `model` if client IP in MODEL_REWRITE_IPS
   │  ├─ Merge consecutive user messages (Gemma template requires alternate)
   │  ├─ Optional: inject VN system prompt (if INJECT_VN_SYSTEM=1)
   │  │
   │  └─ Determine upstream from body.model:
   │       ├─ "Qwen/Qwen2.5-VL-3B-Instruct" → VLLM_QWEN_URL
   │       ├─ "google/medgemma-1.5-4b-it"   → VLLM_MEDGEMMA_URL
   │       └─ default → VLLM_QWEN_URL
   │
3. If body.stream == true:
   │  ├─ httpx.AsyncClient stream to upstream
   │  ├─ StreamingResponse forwards SSE chunks
   │  └─ X-Accel-Buffering: no header
   │
   Else (buffered):
   │  ├─ httpx.request to upstream
   │  ├─ Wait for full response
   │  └─ Return with cleaned headers (strip content-encoding, length)
   │
4. Log line to vllm_proxy.log JSON:
      { event: proxy, model, upstream, status, elapsed_ms,
        client_ip, req_bytes, chunks (if stream),
        rewritten, merged_users, ... }
```

## Components

### OCR server (FastAPI)

- `web_app.py` — HTTP routes, auth, rate limit, storage handler
- `ocr_vitals/main.py` — Pipeline orchestrator (YOLO → VLM)
- `ocr_vitals/ocr_engine.py` — VLM HTTP client wrapper
- `ocr_vitals/vlm_client.py` — Retry logic + circuit breaker
- `ocr_vitals/preprocessor.py` — Image resize/format
- `ocr_vitals/parser.py` — 3-tier parser (JSON, label, regex)
- `ocr_vitals/validator.py` — Range validation
- `ocr_vitals/storage.py` — Persistence (image + metadata JSON)
- `ocr_vitals/obs.py` — Timings + structured JSON logger

### YOLO 2-stage BP detector

- `bp_detector/predict.py`
- Model files: `bp_stage1.pt` (region SYS/DIA/PUL) + `bp_stage2.pt` (digit 0-9)
- Cache: `_MODEL_CACHE` dict — load model 1 lần, dùng lại cho mọi request

### Auth proxy

- `tools/vllm_auth_proxy.py`
- Bearer auth
- Model routing
- SSE streaming pass-through (client_lifecycle bên ngoài generator)
- CDSS workarounds (rewrite model, merge users)

### vLLM (chạy độc lập host)

- Docker `vllm/vllm-openai:latest`
- OpenAI-compatible API
- Quantization: FP8 (native trên sm_89+), AWQ int4 (sm_80+)
- CUDA graph mode (default) hoặc `--enforce-eager` khi VRAM tight

## VRAM allocation strategy

Với 1 GPU 16GB share cho 2 model + OCR YOLO:

```
Total VRAM: 16 GB
├── OCR YOLO (2-stage cache): ~500 MB
├── Qwen 2.5-VL 3B AWQ  (util 0.40): ~6.5 GB
│     ├─ Weights: ~3 GB (int4)
│     ├─ KV cache: ~2 GB (max-len 4096)
│     └─ Activations + overhead: ~1.5 GB
│
├── MedGemma 1.5 4B FP8 (util 0.55): ~9 GB
│     ├─ Weights: ~4 GB (fp8)
│     ├─ KV cache: ~3.5 GB (max-len 8192)
│     └─ Activations + overhead: ~1.5 GB
│
└── Buffer: ~0.5 GB
```

Nếu HSBA dài (30K+ tokens) cho CDSS → cần tắt Qwen tạm để dồn VRAM MedGemma max-len 65K.

## Failure modes + recovery

| Failure | Detection | Recovery |
|---|---|---|
| vLLM crash | `/health` proxy → status not 200 | Docker restart policy `unless-stopped` |
| Circuit breaker OPEN | 5 consecutive VLM fails | Auto retry sau 60s (HALF_OPEN → CLOSED) |
| OCR container OOM | `docker inspect` state = OOMKilled | Reduce concurrent requests |
| NVIDIA driver mismatch | `nvidia-smi` error | Reboot server + `apt-mark hold` |
| Storage disk full | write fail → 500 response | Cron cleanup old files theo retention BV |
| Rate limit hit | 429 response | Client backoff exponential |

## Extension points

**Thêm model mới:**
1. Run vLLM container với model đó (port riêng)
2. Update `.vllm_proxy.env`: thêm URL cho model
3. Update `MODEL_ROUTES` dict trong `vllm_auth_proxy.py`
4. Restart proxy

**Thêm modality (e.g. document OCR):**
1. Model support image input (`--limit-mm-per-prompt '{"image": 1}'`)
2. Client gửi image trong messages field theo OpenAI format

**Multi-BV multi-tenant:**
- Hiện tại single key. Muốn multi-tenant:
- Option A: chạy multiple ocr-server instance, mỗi BV 1 key
- Option B: refactor auth để hỗ trợ nhiều key (`OCR_API_KEYS` list)

## References

- vLLM docs: https://docs.vllm.ai/
- Qwen2.5-VL: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- MedGemma: https://huggingface.co/google/medgemma-1.5-4b-it
- FastAPI: https://fastapi.tiangolo.com/
- YOLO Ultralytics: https://docs.ultralytics.com/
