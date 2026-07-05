# PERFORMANCE_TUNING

Tối ưu latency + throughput cho stack.

---

## Baseline (RTX 5080 16GB, Blackwell sm_120)

| Model | Setup | Gen tokens/s | Prompt process |
|---|---|---|---|
| Qwen 2.5-VL 3B AWQ + eager | max-len 4096 | ~80 | ~250 tok/s |
| MedGemma 1.5 4B FP8 + eager | max-len 8192 | ~56 | ~250 tok/s |
| MedGemma 1.5 4B BF16 (no eager, full VRAM) | max-len 32768 | ~85 | ~350 tok/s |

## Vấn đề: Request đầu tiên chậm 60+ giây

**Nguyên nhân:** Triton JIT compile kernel cho shape input/output mới. Mỗi HSBA size khác nhau → JIT lại.

**Fix:** warmup script.

```bash
# Warmup từ ~5 shape phổ biến (small → xlarge)
bash tools/warmup_vllm.sh

# Auto-run sau reboot
(crontab -l 2>/dev/null; \
 echo "@reboot sleep 180 && bash /path/to/tools/warmup_vllm.sh > /tmp/warmup.log 2>&1") \
 | crontab -
```

Sau warmup, request tiếp cùng shape → chỉ tốn compute thật (~10-15s cho response 500 tokens).

---

## `--enforce-eager` trade-off

| | Eager mode | CUDA graph mode (default) |
|---|---|---|
| Startup | Nhanh (~30s) | Chậm (~90s, compile graph) |
| Latency/request | Chậm 30-50% | Nhanh hơn |
| VRAM | Ít hơn ~500MB-1GB | Tốn thêm |
| JIT trên shape mới | Vẫn có (spike) | Ít hơn |

**Khi nào bật eager:**
- VRAM tight (≤ 1GB buffer)
- Nhiều model song song
- Cần load nhanh sau crash

**Khi nào tắt (default):**
- VRAM dư dả (≥ 2GB buffer)
- Production throughput critical
- Single model / 1 GPU riêng

---

## Prefix caching

Nếu client gửi cùng system prompt / HSBA nhiều lần → cache prefix để skip recompute:

```bash
# Thêm flag vào docker run vLLM
--enable-prefix-caching
```

Multi-turn CDSS với HSBA cố định → speedup 30-50% từ lần 2+.

⚠️ Cần thêm ~1GB VRAM cho cache pool.

---

## Speculative decoding

Dùng model nhỏ đoán trước 5-10 tokens, model lớn verify batch:

```bash
--speculative-model "Qwen/Qwen2.5-0.5B-Instruct"
--num-speculative-tokens 5
```

Speedup 1.5-2x cho generation. Cần thêm VRAM cho draft model (~1-2GB).

---

## Streaming (perceived latency)

**Server** vLLM support sẵn qua flag `"stream": true` trong body.

**Auth proxy** cần code pass-through SSE (đã có trong `tools/vllm_auth_proxy.py`).

**Client** cần parse Server-Sent Events:

```javascript
const response = await fetch(url, {method:'POST', headers, body});
const reader = response.body.getReader();
while (true) {
  const {value, done} = await reader.read();
  if (done) break;
  const text = new TextDecoder().decode(value);
  // Parse SSE: "data: {...json...}\n\n"
}
```

Perceived latency: user thấy chữ ngay sau 0.5s thay vì đợi 10s.

⚠️ Tailscale Funnel buffer SSE → streaming không work qua public Funnel URL. Direct LAN OK.

---

## Compress prompt (giảm token gửi model)

Nếu client (CDSS) gửi prompt cực dài (30K+ tokens), consider compress:

- Group timestamp lab values → trend "v1→v2→v3"
- Bỏ field rỗng (`ACID/BASE: . ()`)
- Group thuốc theo tên, hợp nhất timestamps
- Xem `tools/compress_hsba.py` sample

Kết quả: 33K → 5-8K tokens (giảm 80%).

---

## VRAM budget calculator

Cho GPU X GB, N model:

```
buffer = 1 GB
available = X - buffer

per_model_share = available / N

for each model:
  weights = params_B * (bytes_per_param)   # 2 for BF16, 1 for FP8, 0.5 for AWQ
  activations = 0.5-1 GB
  kv_cache = max_len * kv_bytes_per_token   # ~100KB for 3-4B models

  total = weights + activations + kv_cache
  util = total / X                          # gpu_memory_utilization arg
```

Ví dụ 16GB GPU, Qwen 3B AWQ + MedGemma 4B FP8:

| Model | Weights | KV (max-len 8K) | Activations | Total | util |
|---|---|---|---|---|---|
| Qwen AWQ | 3GB | ~1.5GB | 1GB | 5.5GB | 0.35 |
| MedGemma FP8 | 4GB | ~3GB | 1GB | 8GB | 0.50 |
| **Sum** | | | | **13.5GB** | |

Buffer: 2.5GB → thoải mái cho spike + CUDA context.

---

## Multi-GPU strategies

**Tensor parallelism** (chia model qua nhiều GPU, cùng 1 model):
```bash
--tensor-parallel-size 2
```

**Pipeline parallelism** (nhiều model tuần tự):
```bash
--pipeline-parallel-size 2
```

**Data parallelism** (chạy nhiều instance model, load balancer):
- Run nhiều vLLM container mỗi GPU
- nginx / haproxy round-robin

---

## Monitor throughput

```bash
# vLLM /metrics endpoint (Prometheus format)
curl -s http://localhost:8080/metrics | grep -E "^vllm:(prompt|generation|num_requests)"
```

Metrics quan trọng:
- `vllm:prompt_tokens_total`
- `vllm:generation_tokens_total`
- `vllm:num_requests_running`
- `vllm:num_requests_waiting`
- `vllm:gpu_cache_usage_perc`

---

## Cache Huggingface models

Đặt `HF_HOME` shared cho tất cả containers:

```bash
docker run ... -v ~/.cache/huggingface:/root/.cache/huggingface ...
```

Model download 1 lần, mọi container reuse.

---

## Recommended production stack (10+ BV)

- **Hardware**: 2x RTX 5080 hoặc 1x A100 40GB mỗi BV
- **Auto-restart**: `--restart unless-stopped` cho tất cả container
- **Health monitor**: `docker/monitor.sh` + Telegram alert
- **Backup**: cron rsync storage + logs to offsite (S3, R2)
- **Update**: staged rollout — deploy 1 BV, verify, rồi rollout còn lại

## References

- vLLM optimization: https://docs.vllm.ai/en/latest/performance/optimization.html
- Triton kernels: https://triton-lang.org/
- Prefix caching: https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html
