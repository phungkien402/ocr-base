# tools/

Helper scripts vận hành stack.

## Files

| Script | Chức năng |
|---|---|
| `vllm_auth_proxy.py` | Auth Bearer + route model + merge CDSS bug + streaming pass-through. Đặt trước 2 vLLM raw. |
| `compress_hsba.py` | Nén HSBA của CDSS từ 30K+ tokens → 5-8K tokens (group lab values, meds). |
| `warmup_vllm.sh` | Warmup Triton kernels sau khi vLLM start, giảm latency request đầu tiên. |
| `tap_proxy.py` | Debug tap: log full request/response body — dùng khi debug client wire format. |

## Auth proxy

```bash
# ENV bắt buộc
export VLLM_PROXY_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")

# ENV tùy chọn
export VLLM_QWEN_URL=http://localhost:8080
export VLLM_MEDGEMMA_URL=http://localhost:8001
export VLLM_PROXY_PORT=7006

# Chạy
python3 vllm_auth_proxy.py

# Hoặc background với env file
nohup env $(cat .vllm_proxy.env | xargs) python3 vllm_auth_proxy.py > vllm_proxy.log 2>&1 &
```

Client gọi:
```bash
curl -X POST "http://localhost:7006/v1/chat/completions" \
  -H "Authorization: Bearer $VLLM_PROXY_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"google/medgemma-1.5-4b-it","messages":[...]}'
```

Body field `model` route đến upstream tương ứng.

## Warmup

```bash
# Default endpoints
bash warmup_vllm.sh

# Custom
URL_QWEN=http://192.168.1.100:8080 URL_MED=http://192.168.1.100:8001 \
  bash warmup_vllm.sh
```

## Compress HSBA (dùng cho dev CDSS tham khảo)

```bash
python3 compress_hsba.py hsba_full.txt > hsba_compressed.txt

# So sánh
python3 -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('google/medgemma-1.5-4b-it', token='$HF_TOKEN')
print('Full:', len(tok.encode(open('hsba_full.txt').read())))
print('Compressed:', len(tok.encode(open('hsba_compressed.txt').read())))
"
```
