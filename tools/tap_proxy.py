"""HTTP tap proxy — log mọi request HIS gửi tới, rồi forward sang OCR thật.

Use case:
  - Đặt proxy trên port 8503 (tách khỏi ocr-server 8502).
  - Bảo HIS đổi URL trong form → http://192.168.16.77:8503
  - Mọi request HIS gọi sẽ log full headers + body summary.
  - Proxy forward sang ocr-server thật ở localhost:8502 → app vẫn work.
  - Đọc log để biết HIS gửi gì: path, token header, file size, response.

Run:
  pip install fastapi uvicorn httpx --break-system-packages
  python3 tap_proxy.py
  # Hoặc background:
  nohup python3 tap_proxy.py > tap.log 2>&1 &
"""
import json
import sys
import time
from datetime import datetime

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response

UPSTREAM = "http://localhost:8502"      # OCR server thật
LISTEN_PORT = 8503                       # Port tap nghe
MAX_BODY_LOG = 2048                      # Log tối đa N bytes body

app = FastAPI()


def _log(obj: dict) -> None:
    obj["ts"] = datetime.now().isoformat(timespec="milliseconds")
    print(json.dumps(obj, ensure_ascii=False), flush=True)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def tap(path: str, request: Request):
    body = await request.body()
    t0 = time.monotonic()

    _log({
        "event": "request",
        "method": request.method,
        "path": "/" + path,
        "query": dict(request.query_params),
        "client_ip": request.client.host if request.client else None,
        "client_port": request.client.port if request.client else None,
        "headers": {k.lower(): v for k, v in request.headers.items()},
        "body_bytes": len(body),
        "body_preview": body[:MAX_BODY_LOG].decode("utf-8", errors="replace") if body else "",
    })

    # Forward đến OCR thật
    try:
        async with httpx.AsyncClient(timeout=120) as c:
            upstream_resp = await c.request(
                request.method,
                f"{UPSTREAM}/{path}",
                headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
                content=body,
                params=request.query_params,
            )
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        _log({
            "event": "response",
            "status": upstream_resp.status_code,
            "elapsed_ms": elapsed_ms,
            "resp_bytes": len(upstream_resp.content),
            "resp_preview": upstream_resp.content[:MAX_BODY_LOG].decode("utf-8", errors="replace"),
        })

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers={k: v for k, v in upstream_resp.headers.items()
                     if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")},
        )
    except Exception as e:
        _log({"event": "error", "error": repr(e), "elapsed_ms": int((time.monotonic() - t0) * 1000)})
        return Response(content=f"tap_proxy upstream error: {e}", status_code=502)


if __name__ == "__main__":
    print(f"[tap] listen :{LISTEN_PORT} -> forward {UPSTREAM}", file=sys.stderr)
    uvicorn.run(app, host="0.0.0.0", port=LISTEN_PORT, log_level="warning")
