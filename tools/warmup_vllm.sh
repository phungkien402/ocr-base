#!/bin/bash
# Warmup vLLM Triton kernels bằng cách gửi loạt request nhiều shape khác nhau.
# Chạy sau khi vLLM container "Application startup complete".
#
# Env override:
#   URL_QWEN=http://localhost:8080  (Qwen endpoint)
#   URL_MED=http://localhost:8001   (MedGemma endpoint)
#   QWEN_MODEL_NAME=Qwen/Qwen2.5-VL-3B-Instruct
#   MED_MODEL_NAME=google/medgemma-1.5-4b-it
#
# Usage:
#   bash warmup_vllm.sh
#   URL_QWEN=http://192.168.1.100:8080 bash warmup_vllm.sh
#
# Add to crontab @reboot:
#   (crontab -l 2>/dev/null; echo "@reboot sleep 180 && bash /path/to/warmup_vllm.sh > /tmp/warmup.log 2>&1") | crontab -

set -e

URL_QWEN="${URL_QWEN:-http://localhost:8080}"
URL_MED="${URL_MED:-http://localhost:8001}"
QWEN_MODEL_NAME="${QWEN_MODEL_NAME:-Qwen/Qwen2.5-VL-3B-Instruct}"
MED_MODEL_NAME="${MED_MODEL_NAME:-google/medgemma-1.5-4b-it}"

warmup() {
    local url=$1 model=$2 chars=$3 max_tok=$4
    local prompt=$(yes "Bệnh nhân tiền sử HA cao, tiểu đường. " | tr -d '\n' | head -c "$chars")
    local body=$(jq -nc --arg model "$model" --arg p "$prompt" --argjson tok "$max_tok" \
      '{model:$model, messages:[{role:"user",content:$p}], max_tokens:$tok}')
    printf "  %-45s @ %5d chars / %4d tokens... " "$model" "$chars" "$max_tok"
    local start=$(date +%s)
    if curl -s --max-time 180 "$url/v1/chat/completions" \
      -H "Content-Type: application/json" -d "$body" > /dev/null 2>&1; then
        echo "$(($(date +%s) - start))s"
    else
        echo "SKIP (endpoint không phản hồi)"
    fi
}

check_endpoint() {
    local url=$1 name=$2
    if curl -s --max-time 3 "$url/v1/models" > /dev/null 2>&1; then
        echo "✓ $name ($url) alive"
        return 0
    else
        echo "✗ $name ($url) not responding, skip"
        return 1
    fi
}

echo "=== Endpoint check ==="
check_endpoint "$URL_QWEN" "Qwen" && HAVE_QWEN=1 || HAVE_QWEN=0
check_endpoint "$URL_MED" "MedGemma" && HAVE_MED=1 || HAVE_MED=0
echo

if [ "$HAVE_QWEN" = "1" ]; then
    echo "=== Warming Qwen ==="
    warmup "$URL_QWEN" "$QWEN_MODEL_NAME"   50    50
    warmup "$URL_QWEN" "$QWEN_MODEL_NAME"  500   200
    warmup "$URL_QWEN" "$QWEN_MODEL_NAME" 2000   500
    warmup "$URL_QWEN" "$QWEN_MODEL_NAME" 5000   800
    echo
fi

if [ "$HAVE_MED" = "1" ]; then
    echo "=== Warming MedGemma ==="
    warmup "$URL_MED" "$MED_MODEL_NAME"   50    50
    warmup "$URL_MED" "$MED_MODEL_NAME"  500   200
    warmup "$URL_MED" "$MED_MODEL_NAME" 2000   500
    warmup "$URL_MED" "$MED_MODEL_NAME" 5000   800
    warmup "$URL_MED" "$MED_MODEL_NAME" 8000  1000
    echo
fi

echo "=== Done ==="
if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
fi
