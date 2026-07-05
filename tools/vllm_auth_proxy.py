"""Auth + router proxy cho 2 vLLM model.

Listen :7006 (config VLLM_PROXY_PORT), check Bearer token, route theo field
`model` trong body JSON. Hỗ trợ SSE streaming pass-through.

Env:
  VLLM_PROXY_KEY       bắt buộc — Bearer token check
  VLLM_QWEN_URL        default http://localhost:8080
  VLLM_MEDGEMMA_URL    default http://localhost:8001
  VLLM_PROXY_PORT      default 7006
  MODEL_REWRITE_IPS    optional — comma list of IPs rewrite model → target
  MODEL_REWRITE_TARGET optional — target model name (default MedGemma)
  INJECT_VN_SYSTEM     "1" để bật auto-inject VN system prompt (default off)
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime

import httpx
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import Response, StreamingResponse

# ---------- Config ----------
QWEN_URL = os.environ.get("VLLM_QWEN_URL", "http://localhost:8080")
MEDGEMMA_URL = os.environ.get("VLLM_MEDGEMMA_URL", "http://localhost:8001")
LISTEN_PORT = int(os.environ.get("VLLM_PROXY_PORT", "7006"))
API_KEY = os.environ.get("VLLM_PROXY_KEY", "")

MODEL_REWRITE_IPS = set(
    ip.strip() for ip in os.environ.get("MODEL_REWRITE_IPS", "").split(",")
    if ip.strip()
)
MODEL_REWRITE_TARGET = os.environ.get(
    "MODEL_REWRITE_TARGET", "google/medgemma-1.5-4b-it"
)
INJECT_VN_SYSTEM = os.environ.get("INJECT_VN_SYSTEM", "0") == "1"

if not API_KEY:
    print("ERROR: set VLLM_PROXY_KEY env var", file=sys.stderr)
    sys.exit(1)

# Map model → upstream
MODEL_ROUTES = {
    "qwen/qwen2.5-vl-3b-instruct": QWEN_URL,
    "google/medgemma-1.5-4b-it":   MEDGEMMA_URL,
}
DEFAULT_URL = QWEN_URL

VN_SYSTEM = (
    "Bạn là trợ lý y khoa Việt Nam. QUY TẮC: "
    "(1) CHỈ tiếng Việt. (2) Không thể hiện quá trình suy nghĩ, đi thẳng câu trả lời. "
    "(3) Không thay thế tư vấn bác sĩ."
)

# Headers không forward (per RFC / để avoid conflict)
HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailers", "transfer-encoding", "upgrade"}
STRIP_FROM_REQUEST = HOP_BY_HOP | {"host", "content-length", "authorization"}
STRIP_FROM_RESPONSE = HOP_BY_HOP | {"content-length", "content-encoding"}

app = FastAPI()


# ---------- Helpers ----------

def _log(obj: dict) -> None:
    obj["ts"] = datetime.now().isoformat(timespec="milliseconds")
    print(json.dumps(obj, ensure_ascii=False), flush=True)


def _debug(msg: str) -> None:
    print(f"[proxy] {msg}", file=sys.stderr, flush=True)


def _check_auth(request: Request) -> None:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(401, "Missing Bearer token")
    token = auth.split(" ", 1)[1].strip()
    if token != API_KEY:
        raise HTTPException(401, "Invalid API key")


def _pick_upstream(model: str) -> str:
    return MODEL_ROUTES.get((model or "").lower(), DEFAULT_URL)


def _transform_body(body: bytes, client_ip: str) -> tuple[bytes, dict]:
    """Áp dụng các workaround:
      1. Rewrite model theo IP CDSS
      2. Merge consecutive user messages
      3. Optional inject VN system prompt cho MedGemma

    Return (new_body, meta) — meta chứa flags + model detected.
    """
    meta = {
        "model": "",
        "is_stream": False,
        "rewritten": False,
        "merged_users": False,
        "vn_injected": False,
    }
    if not body:
        return body, meta

    try:
        data = json.loads(body)
    except Exception:
        return body, meta

    changed = False

    # 1. Rewrite model
    if client_ip in MODEL_REWRITE_IPS and data.get("model"):
        data["model"] = MODEL_REWRITE_TARGET
        meta["rewritten"] = True
        changed = True

    model_name = (data.get("model") or "").strip()
    meta["model"] = model_name
    meta["is_stream"] = bool(data.get("stream"))

    # 2. Inject VN system prompt cho MedGemma (nếu bật)
    if INJECT_VN_SYSTEM and model_name.lower().startswith("google/medgemma"):
        msgs = data.get("messages") or []
        has_system = any(
            isinstance(m, dict) and m.get("role") == "system" for m in msgs
        )
        if not has_system:
            data["messages"] = [{"role": "system", "content": VN_SYSTEM}] + msgs
            meta["vn_injected"] = True
            changed = True

    # 3. Merge consecutive user messages
    msgs = data.get("messages") or []
    if isinstance(msgs, list) and len(msgs) > 1:
        merged: list = []
        for m in msgs:
            if (merged and isinstance(m, dict) and
                    m.get("role") == "user" and
                    merged[-1].get("role") == "user"):
                prev = merged[-1].get("content")
                cur = m.get("content")
                if isinstance(prev, str) and isinstance(cur, str):
                    merged[-1]["content"] = prev + "\n\n" + cur
                    meta["merged_users"] = True
                    continue
            merged.append(m)
        if meta["merged_users"]:
            data["messages"] = merged
            changed = True

    if changed:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    return body, meta


def _fwd_request_headers(request: Request) -> dict:
    """Copy request headers cho upstream, loại bỏ hop-by-hop + auth."""
    out = {}
    for k, v in request.headers.items():
        if k.lower() in STRIP_FROM_REQUEST:
            continue
        out[k] = v
    return out


def _clean_response_headers(headers) -> dict:
    """Loại bỏ headers gây conflict khi trả về client."""
    return {k: v for k, v in headers.items()
            if k.lower() not in STRIP_FROM_RESPONSE}


# ---------- Routes ----------

@app.get("/health")
async def health():
    out = {"status": "ok", "routes": {}}
    async with httpx.AsyncClient(timeout=3) as c:
        for name, url in (("qwen", QWEN_URL), ("medgemma", MEDGEMMA_URL)):
            try:
                r = await c.get(f"{url}/health")
                out["routes"][name] = {"url": url, "status": r.status_code}
            except Exception as e:
                out["routes"][name] = {"url": url, "error": repr(e)}
    return out


@app.get("/v1/models")
async def models():
    merged = {"object": "list", "data": []}
    async with httpx.AsyncClient(timeout=5) as c:
        for url in (QWEN_URL, MEDGEMMA_URL):
            try:
                r = await c.get(f"{url}/v1/models")
                if r.status_code == 200:
                    merged["data"].extend(r.json().get("data", []))
            except Exception:
                pass
    return merged


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
)
async def catch_all(path: str, request: Request):
    _check_auth(request)

    body = await request.body()
    client_ip = request.client.host if request.client else ""
    body, meta = _transform_body(body, client_ip)

    upstream = _pick_upstream(meta["model"])
    fwd_headers = _fwd_request_headers(request)
    # Bảo đảm content-type json cho POST
    if body and "content-type" not in {k.lower() for k in fwd_headers}:
        fwd_headers["content-type"] = "application/json"

    t0 = time.monotonic()

    if meta["is_stream"]:
        return await _stream_proxy(
            request, upstream, path, fwd_headers, body, meta, client_ip, t0,
        )
    return await _buffered_proxy(
        request, upstream, path, fwd_headers, body, meta, client_ip, t0,
    )


# ---------- Buffered proxy ----------

async def _buffered_proxy(request, upstream, path, fwd_headers, body, meta, client_ip, t0):
    try:
        async with httpx.AsyncClient(timeout=300) as c:
            r = await c.request(
                request.method,
                f"{upstream}/{path}",
                headers=fwd_headers,
                content=body,
                params=request.query_params,
            )
    except Exception as e:
        _log({"event": "error", "model": meta["model"], "upstream": upstream,
              "error": repr(e), "elapsed_ms": int((time.monotonic() - t0) * 1000)})
        raise HTTPException(502, f"Upstream error: {e}")

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    _log({
        "event": "proxy", "method": request.method, "path": "/" + path,
        "model": meta["model"], "upstream": upstream, "status": r.status_code,
        "elapsed_ms": elapsed_ms, "client_ip": client_ip,
        "req_bytes": len(body), "resp_bytes": len(r.content),
        "stream": False,
        **{k: v for k, v in meta.items() if k not in ("model", "is_stream")},
    })

    return Response(
        content=r.content,
        status_code=r.status_code,
        headers=_clean_response_headers(r.headers),
    )


# ---------- Streaming proxy ----------

async def _stream_proxy(request, upstream, path, fwd_headers, body, meta, client_ip, t0):
    """Stream SSE pass-through — không buffer."""
    _debug(f"stream START → {upstream}/{path} model={meta['model']}")

    # Client lifecycle scoped to generator to prevent httpx.stream closing early.
    client = httpx.AsyncClient(timeout=None)
    try:
        stream_ctx = client.stream(
            request.method,
            f"{upstream}/{path}",
            headers=fwd_headers,
            content=body,
            params=request.query_params,
        )
        r = await stream_ctx.__aenter__()
    except Exception as e:
        await client.aclose()
        _log({"event": "error", "model": meta["model"], "upstream": upstream,
              "error": repr(e), "elapsed_ms": int((time.monotonic() - t0) * 1000)})
        raise HTTPException(502, f"Upstream stream error: {e}")

    status_code = r.status_code
    _debug(f"stream response status={status_code}")

    async def sse_generator():
        chunk_count = 0
        try:
            async for chunk in r.aiter_bytes():
                if chunk:
                    chunk_count += 1
                    yield chunk
        finally:
            try:
                await stream_ctx.__aexit__(None, None, None)
            except Exception:
                pass
            await client.aclose()
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            _log({
                "event": "proxy", "method": request.method, "path": "/" + path,
                "model": meta["model"], "upstream": upstream, "status": status_code,
                "elapsed_ms": elapsed_ms, "client_ip": client_ip,
                "req_bytes": len(body), "chunks": chunk_count,
                "stream": True,
                **{k: v for k, v in meta.items() if k not in ("model", "is_stream")},
            })
            _debug(f"stream END chunks={chunk_count} elapsed={elapsed_ms}ms")

    # Response headers từ upstream, strip encoding/length + thêm no-cache
    resp_headers = _clean_response_headers(r.headers)
    resp_headers.setdefault("cache-control", "no-cache")
    resp_headers["x-accel-buffering"] = "no"

    return StreamingResponse(
        sse_generator(),
        status_code=status_code,
        media_type=r.headers.get("content-type", "text/event-stream"),
        headers=resp_headers,
    )


# ---------- Main ----------

if __name__ == "__main__":
    print(f"[vllm-router] listen :{LISTEN_PORT}", file=sys.stderr)
    print(f"  qwen     → {QWEN_URL}", file=sys.stderr)
    print(f"  medgemma → {MEDGEMMA_URL}", file=sys.stderr)
    print(f"  vn_inject → {INJECT_VN_SYSTEM}", file=sys.stderr)
    print(f"  rewrite_ips → {sorted(MODEL_REWRITE_IPS) if MODEL_REWRITE_IPS else 'none'}",
          file=sys.stderr)
    uvicorn.run(app, host="0.0.0.0", port=LISTEN_PORT, log_level="warning")
