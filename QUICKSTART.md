# QUICKSTART

Deploy OCR HealthCare stack + vLLM trong ~15 phút.

## Yêu cầu phần cứng

| | Tối thiểu | Khuyến nghị |
|---|---|---|
| OS | Ubuntu 22.04 / 24.04 | Ubuntu 24.04 |
| CPU | 4 cores | 8+ cores |
| RAM | 16 GB | 32 GB |
| Disk | 60 GB free | 200 GB SSD |
| GPU | NVIDIA ≥ 12 GB VRAM | RTX 5080 16GB / A100 40GB |
| Driver | ≥ 555 (CUDA 12.4+) | latest stable |
| Network | 100 Mbps outbound | 1 Gbps |

RTX 50xx (Blackwell) cần Docker image `pytorch:2.7.0-cuda12.8-cudnn9` trở lên.

---

## Option A — Automated (installer TUI)

```bash
curl -fsSL https://raw.githubusercontent.com/phungkien402/installer-vllm/main/install.sh | bash

# Launch TUI wizard
ehc
```

Installer sẽ:
1. Detect GPU + install missing deps (Docker, NVIDIA toolkit, Tailscale)
2. Optimize vLLM args theo VRAM + prompt user chọn model từ HF
3. Clone repo `ocr-base` + generate compose + auto keys
4. Start ocr-server + auth proxy
5. (Optional) Setup Tailscale Funnel

Xem [`installer-vllm`](https://github.com/phungkien402/installer-vllm) chi tiết.

---

## Option B — Manual step-by-step

### 1. Install system deps

```bash
# Docker CE
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker

# NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update -qq
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Block auto-upgrade driver (đề phòng driver/library mismatch)
sudo apt-mark hold nvidia-driver-* nvidia-utils-* libnvidia-*

# Verify
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

### 2. Clone repo

```bash
git clone https://github.com/phungkien402/ocr-base.git ~/ocr-base
cd ~/ocr-base
```

### 3. YOLO weights

```bash
mkdir -p bp_detector

# Copy từ nguồn khác (không có trong repo public)
# scp <source>:bp_stage1.pt bp_detector/
# scp <source>:bp_stage2.pt bp_detector/

# Verify
ls -lh bp_detector/*.pt
# Expect: bp_stage1.pt ~5MB, bp_stage2.pt ~5MB
```

### 4. Config env

```bash
# Top-level (docker compose)
cp .env.example .env
nano .env

# OCR app
cp OCR_server/.env.example OCR_server/.env
nano OCR_server/.env
```

**Điền `OCR_server/.env`:**

```bash
# Generate API key
OCR_API_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")

# Endpoint vLLM (host.docker.internal = host của container)
VLM_ENDPOINT=http://host.docker.internal:8080/v1/chat/completions
VLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
```

### 5. Start vLLM (trên host, không trong compose)

vLLM chạy độc lập cho phép tự do quantize, GPU util, model selection.

**Qwen (cho OCR fallback + general):**

```bash
docker run -d --name vllm-qwen --gpus all --restart unless-stopped \
  -p 8080:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --ipc=host \
  vllm/vllm-openai:latest \
  --model Qwen/Qwen2.5-VL-3B-Instruct-AWQ \
  --served-model-name Qwen/Qwen2.5-VL-3B-Instruct \
  --quantization awq_marlin \
  --dtype half \
  --gpu-memory-utilization 0.40 \
  --max-model-len 4096 \
  --enforce-eager \
  --limit-mm-per-prompt '{"image": 1}'
```

**MedGemma (cho CDSS y khoa) — nếu có HF token + accept license:**

```bash
# HF token trong ~/.hf_env
echo "HF_TOKEN=hf_xxxxxxxxxxxx" > ~/.hf_env
chmod 600 ~/.hf_env

docker run -d --name vllm-medgemma --gpus all --restart unless-stopped \
  -p 8001:8000 \
  --env-file ~/.hf_env \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --ipc=host \
  vllm/vllm-openai:latest \
  --model google/medgemma-1.5-4b-it \
  --dtype bfloat16 \
  --quantization fp8 \
  --gpu-memory-utilization 0.55 \
  --max-model-len 8192 \
  --enforce-eager
```

Đợi ~60-90s cho vLLM load model.

### 6. Start OCR stack

```bash
cd ~/ocr-base

OCR_UID=$(id -u) OCR_GID=$(id -g) docker compose build
docker compose up -d

# Verify
docker compose ps
curl -s http://localhost:7002/health | jq
```

### 7. (Optional) Start auth proxy

Nếu cần expose chat/completions ra ngoài với auth + routing:

```bash
# Generate proxy key
VLLM_PROXY_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
cat > .vllm_proxy.env <<EOF
VLLM_PROXY_KEY=$VLLM_PROXY_KEY
VLLM_QWEN_URL=http://localhost:8080
VLLM_MEDGEMMA_URL=http://localhost:8001
VLLM_PROXY_PORT=7006
EOF
chmod 600 .vllm_proxy.env

# Cài deps
pip install fastapi uvicorn httpx --break-system-packages

# Chạy background
nohup env $(cat .vllm_proxy.env | xargs) \
  python3 tools/vllm_auth_proxy.py > vllm_proxy.log 2>&1 &

# Verify
curl -s http://localhost:7006/health | jq
```

### 8. Smoke test

```bash
KEY=$(grep OCR_API_KEY OCR_server/.env | cut -d= -f2)

# OCR extract
curl -s -X POST -H "X-API-Key: $KEY" \
  -F "file=@path/to/bp_monitor.jpg" \
  http://localhost:7002/v1/extract | jq

# Chat qua proxy
PROXY_KEY=$(grep VLLM_PROXY_KEY .vllm_proxy.env | cut -d= -f2)
curl -s -X POST http://localhost:7006/v1/chat/completions \
  -H "Authorization: Bearer $PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"google/medgemma-1.5-4b-it","messages":[{"role":"user","content":"Hi"}],"max_tokens":50}' \
  | jq -r '.choices[0].message.content'
```

### 9. Warmup (giảm latency request đầu)

```bash
bash tools/warmup_vllm.sh

# Auto-run sau reboot
(crontab -l 2>/dev/null; \
 echo "@reboot sleep 180 && bash ~/ocr-base/tools/warmup_vllm.sh > /tmp/warmup.log 2>&1") | crontab -
```

---

## Expose ra internet

3 option:

### A. Tailscale Funnel (đơn giản, cần Tailscale account)

```bash
sudo tailscale up --hostname=my-server
sudo tailscale funnel --bg 7002
sudo tailscale funnel --bg --https=8443 7006

# Verify
sudo tailscale funnel status
```

URL sẽ dạng `https://my-server.<tailnet>.ts.net`.

⚠️ Tailscale Funnel **buffer SSE** — không stream đúng nghĩa.

### B. NAT public IP (cần CNTT setup)

Yêu cầu CNTT NAT `public_ip:port → 192.168.x.x:port`. HTTP cleartext, mobile app iOS/Android chặn.

### C. Cloudflare Tunnel (support stream + HTTPS)

Cần domain riêng (~$10/năm). Xem docs Cloudflare.

---

## Update / Redeploy

```bash
cd ~/ocr-base
git pull
docker compose build --no-cache
docker compose up -d --force-recreate
```

Bảo trì thường xuyên:
- Cleanup log rotation tự động (LOG_FILE_BACKUP_COUNT=5)
- Cleanup `OCR_server/data/ocr_storage/` cũ theo retention BV quyết định
- Monitor VRAM: `nvidia-smi`
- Restart vLLM định kỳ nếu KV cache fragmented

---

## Troubleshooting

| Triệu chứng | Nguyên nhân | Fix |
|---|---|---|
| `nvidia-container-cli: driver/library version mismatch` | apt auto-upgrade NVIDIA | `sudo reboot` + `apt-mark hold` |
| YOLO `no kernel image for sm_120` | PyTorch base cũ | Build Docker với `pytorch:2.7.0-cuda12.8-cudnn9-runtime` |
| vLLM OOM khi load | GPU không đủ VRAM | Giảm `gpu-memory-utilization` hoặc `max-model-len`, quantize FP8/AWQ |
| CDSS gửi HSBA dài → 400 | Vượt max-model-len | Tăng max-model-len hoặc compress HSBA (xem `tools/compress_hsba.py`) |
| Stream treo qua Tailscale Funnel | Funnel buffer SSE | Dùng direct LAN hoặc Cloudflare Tunnel |
| First request 60s+ latency | Triton JIT compile | Chạy `tools/warmup_vllm.sh` |
