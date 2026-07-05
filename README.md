# OCR HealthCare — Vital Signs Extraction API

> Trích xuất **7 chỉ số sinh tồn** (mạch, nhiệt độ, huyết áp, nhịp thở, cân nặng, chiều cao, SpO2) từ ảnh chụp thiết bị y tế hoặc sổ tay bằng pipeline hybrid **YOLO 2-stage + vLLM (Qwen / MedGemma)**.
>
> Đây là **base template** dùng bởi [`ehc-installer`](https://github.com/phungkien402/installer-vllm). Deploy production: xem `QUICKSTART.md`.

---

## Tính năng

- **Hybrid pipeline** — YOLO fast path cho BP monitor (~0.25s), fallback vLLM cho ảnh khác (~3s).
- **Production-ready** — API key auth, rate limit, retry + circuit breaker, structured JSON log.
- **Env-driven config** — mọi setting qua environment variables, không hardcode.
- **Streaming support** — auth proxy trước vLLM hỗ trợ SSE stream cho chat/completions.
- **Multi-model routing** — 1 URL public route đến nhiều model theo field `model` trong request body.
- **Storage tự động** — ảnh + metadata JSON theo `YYYY/MM/DD/{uuid}` phục vụ audit + fine-tune.

## Architecture

```
Client (HIS / mobile / CDSS)
        │
        ├── Extract vitals: POST /v1/extract → OCR server :8502
        │                                          │
        │                                          ├─ YOLO 2-stage BP detector
        │                                          │      (skip VLM nếu confident)
        │                                          │
        │                                          └─ VLM fallback → vLLM :8080/:8001
        │
        └── Chat completion: POST /v1/chat/completions → Auth proxy :7006
                                                              │
                                                              ├─ Bearer token check
                                                              ├─ Route theo field "model"
                                                              ├─ Stream SSE pass-through
                                                              │
                                                              ├→ vLLM Qwen :8080
                                                              └→ vLLM MedGemma :8001
```

Chi tiết: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Stack

| Component | Tech |
|---|---|
| API server | FastAPI + uvicorn + slowapi |
| VLM serving | vLLM (Qwen2.5-VL-3B, MedGemma-1.5-4B, ...) |
| YOLO | Ultralytics YOLO11 2-stage (region + digit) |
| Auth proxy | FastAPI + httpx pass-through streaming |
| Container | Docker Compose + NVIDIA Container Toolkit |
| Storage | Filesystem `YYYY/MM/DD/{uuid}.{jpg,json}` + rotating JSON log |

## Quick start

**Automated (via installer):**

```bash
curl -fsSL https://raw.githubusercontent.com/phungkien402/installer-vllm/main/install.sh | bash
ehc                 # Launch TUI wizard
```

**Manual (clone + configure):**

```bash
git clone https://github.com/phungkien402/ocr-base.git ~/OCR_base
cd ~/OCR_base

# YOLO weights (không có trong repo)
# Download bp_stage1.pt + bp_stage2.pt từ release page, copy vào bp_detector/

# Config
cp .env.example .env
cp OCR_server/.env.example OCR_server/.env
nano OCR_server/.env    # điền OCR_API_KEY, VLM_ENDPOINT

# Build + start
OCR_UID=$(id -u) OCR_GID=$(id -g) docker compose build
docker compose up -d

# Verify
curl -s http://localhost:${OCR_PORT:-7002}/health | jq
```

Full guide: [`QUICKSTART.md`](QUICKSTART.md).

## Directory layout

```
ocr-base/
├── OCR_server/                       FastAPI app
│   ├── web_app.py                    Auth + rate limit + storage
│   ├── ocr_vitals/
│   │   ├── main.py                   Pipeline orchestrator
│   │   ├── ocr_engine.py             VLM client wrapper
│   │   ├── vlm_client.py             Retry + circuit breaker
│   │   ├── preprocessor.py           Image resize
│   │   ├── parser.py                 3-tier parser
│   │   ├── validator.py              Range validation
│   │   ├── storage.py                Persistence
│   │   ├── obs.py                    Timings + JSON logger
│   │   └── config.py                 Field metadata
│   ├── static/                       /demo, /test HTML
│   ├── tests/                        Unit tests
│   └── .env.example
├── bp_detector/                      YOLO 2-stage inference
│   ├── predict.py                    Model cache + inference
│   └── requirements.txt
├── tools/                            Helper scripts
│   ├── vllm_auth_proxy.py            Auth + routing + streaming proxy
│   ├── compress_hsba.py              CDSS HSBA compression
│   ├── warmup_vllm.sh                Triton kernel warmup
│   └── tap_proxy.py                  Debug tap
├── docker/
│   ├── Dockerfile.monitor
│   └── monitor.sh
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── README.md                         This file
├── QUICKSTART.md                     Deployment guide
├── ARCHITECTURE.md                   Deep-dive diagrams
└── PERFORMANCE_TUNING.md             Latency + throughput tips
```

## API endpoints

### `POST /v1/extract`

Extract 7 vital signs from image.

```bash
curl -X POST http://localhost:7002/v1/extract \
  -H "X-API-Key: <OCR_API_KEY>" \
  -F "file=@blood_pressure_photo.jpg"
```

Response:
```json
{
  "request_id": "uuid-v4",
  "mach": 70,
  "nhiet_do": 36.5,
  "huyet_ap": {"tam_thu": 120, "tam_truong": 80},
  "nhip_tho": 16,
  "can_nang": 67,
  "chieu_cao": 170,
  "spo2": 98
}
```

Mọi field có thể `null`. Client BẮT BUỘC cho user xác nhận trước khi lưu.

### Other endpoints

- `GET /health` — status + circuit breaker state (public)
- `GET /demo` — demo UI (nếu bật static)
- `POST /process` — legacy debug endpoint

### Auth proxy (chat/completions)

Deploy separately with `tools/vllm_auth_proxy.py` (thường chạy port 7006):

```bash
curl -X POST http://localhost:7006/v1/chat/completions \
  -H "Authorization: Bearer <VLLM_PROXY_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"model":"google/medgemma-1.5-4b-it","messages":[...],"stream":true}'
```

## Configuration

Toàn bộ config qua environment variables. Không hardcode gì trong code.

**Key vars (`OCR_server/.env`):**
- `OCR_API_KEY` — 64-hex Bearer token cho `/v1/extract`
- `VLM_ENDPOINT` — URL vLLM chat completions
- `VLM_MODEL` — model name gửi trong body vLLM request
- `STORAGE_PATH` — nơi lưu ảnh + metadata

**Top-level `.env`:**
- `OCR_PORT` — host port expose (default 7002)
- `OCR_GPU` — GPU device id (default "0")
- `OCR_UID` / `OCR_GID` — user match host storage owner

Xem `.env.example` cho danh sách đầy đủ.

## Performance

| Path | p50 | Throughput |
|---|---|---|
| YOLO fast path (BP monitor) | ~0.25s | ~30 req/s |
| VLM fallback (ảnh khác) | ~3s | ~1 req/s per GPU |
| CDSS chat (MedGemma 4B FP8) | ~5s | ~50 tok/s |

Chi tiết + tuning: [`PERFORMANCE_TUNING.md`](PERFORMANCE_TUNING.md).

## Known limitations

1. **Single-key auth per API** — chưa multi-tenant. Muốn multi-BV → deploy nhiều instance.
2. **Storage no retention** — disk sẽ đầy dần, cần cron cleanup thủ công.
3. **Wrist BP monitor chưa train** — YOLO 2-stage chỉ tối ưu arm monitor.
4. **VLM VN handwriting** — accuracy giảm với chữ viết tay khó.
5. **Single GPU** — throughput cap. Muốn scale → thêm GPU + tensor parallelism.

## License

Xem `LICENSE` file (nếu có). Repository là base template — mỗi BV/tổ chức triển khai độc lập, tự quản dữ liệu.

## Contributing

- Bug/feature: mở issue trên GitHub
- Deployment: dùng `ehc-installer` để tránh manual mistake
- Custom fine-tune YOLO: bp_detector không public weights, tự train với data thật
