"""Student-hosted API (port 8000). The agent starts automatically with the app.

Run: uvicorn nvda.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import dataclasses
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .config import load_settings

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

STATE: dict = {"agent": None, "settings": None, "error": None, "connection": None}
_CONNECT_LOCK = threading.Lock()
UI_HTML = Path(__file__).with_name("ui.html")
log = logging.getLogger("nvda.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        s = load_settings()           # replay without credentials fails loudly here
        STATE["settings"] = s
        agent = Agent(s)
        STATE["agent"] = agent
        if s.replay:
            STATE["connection"] = {"market_api_url": s.market_api_url, "session_id": s.session_id}
        agent.load_model()
        if s.agent_enabled:
            agent.start()
        else:
            agent.status["state"] = "AGENT_DISABLED (serving replica)"
    except Exception as e:
        logging.getLogger("nvda.api").error("startup failed: %s", e)
        STATE["error"] = str(e)
        raise
    yield
    if STATE["agent"]:
        STATE["agent"].stop()


app = FastAPI(title="NVDA market intelligence (22i-0939)", lifespan=lifespan)


@app.get("/health")
def health():
    s = STATE["settings"]
    return {"status": "ok", "roll_no": s.roll_no if s else None}


@app.get("/ready")
def ready():
    a = STATE["agent"]
    if a is not None and a.model is None:
        a.load_model()                 # picks up a model trained by the agent thread
    ok = a is not None and a.model is not None
    body = {"ready": ok, "model_version": a.model_meta["model_version"] if ok else None}
    return JSONResponse(body, status_code=200 if ok else 503)


@app.get("/prediction/latest")
def latest():
    a = STATE["agent"]
    if a is None or a.latest_prediction is None:
        return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"}, 404)
    return a.latest_prediction


@app.get("/agent/status")
def agent_status():
    a = STATE["agent"]
    keys = ("roll_no", "last_event_id", "state", "last_action", "model_version",
            "drift_detected", "last_receipt_id")
    if a is None:
        return {k: None for k in keys}
    return {**{k: a.status.get(k) for k in keys},
            "mode": a.status.get("mode"), "retraining": a.status.get("retraining"),
            "session_phase": a.status.get("session_phase")}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)


# ---- operator UI: connect the running agent to a market server ------------------
def _err(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse({"error_code": code, "message": message}, status_code=status)


@app.get("/", response_class=HTMLResponse)
def ui():
    return HTMLResponse(UI_HTML.read_text(encoding="utf-8"))


@app.post("/connect")
async def connect(request: Request):
    """Switch the running agent to replay against a market server.

    The server is probed first (reachable, token accepted, session id matches), so a
    typo never tears down a working agent. The token is held in memory only: it is
    never echoed, logged, or written to state/evidence.
    """
    if os.environ.get("UI_CONNECT_ENABLED", "true").lower() == "false":
        return _err("DISABLED", "connecting from the UI is disabled on this deployment", 403)
    try:
        body = await request.json()
    except Exception:
        return _err("BAD_REQUEST", "body must be JSON", 400)
    if not isinstance(body, dict):
        return _err("BAD_REQUEST", "body must be a JSON object", 400)
    url = str(body.get("market_api_url") or "").strip().rstrip("/")
    session_id = str(body.get("session_id") or "").strip()
    base = STATE["settings"]
    # Only the URL is required: a blank token falls back to the configured MARKET_API_TOKEN,
    # and a blank session id is taken from the server's own /v1/session response.
    token = str(body.get("market_api_token") or "").strip() or (base.market_api_token if base else "") or ""
    if not url.startswith(("http://", "https://")):
        return _err("BAD_URL", "URL must start with http:// or https://", 422)
    if url.endswith("/v1"):
        return _err("BAD_URL", "give the base URL without /v1", 422)

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        r = httpx.get(f"{url}/v1/session", headers=headers, timeout=8.0)
    except httpx.HTTPError as e:
        return _err("UNREACHABLE", f"cannot reach {url} ({type(e).__name__})", 502)
    if r.status_code in (401, 403):
        msg = "the market server rejected the token" if token else \
              "the market server requires a bearer token: enter it in the token field"
        return _err("TOKEN_REJECTED" if token else "TOKEN_REQUIRED", msg, 401)
    if r.status_code != 200:
        return _err("UPSTREAM_ERROR", f"market server answered HTTP {r.status_code}", 502)
    try:
        sess = r.json()
    except ValueError:
        return _err("UPSTREAM_ERROR", "market server did not return JSON", 502)
    if not isinstance(sess, dict):
        return _err("UPSTREAM_ERROR", "unexpected /v1/session response", 502)
    server_sid = sess.get("session_id")
    if session_id and server_sid not in (None, session_id):
        return _err("SESSION_MISMATCH",
                    f"server is running session {server_sid!r}, not {session_id!r}", 409)
    session_id = session_id or (str(server_sid) if server_sid else "")
    if not session_id:
        return _err("SESSION_UNKNOWN", "server did not report a session id: enter it manually", 422)

    if not _CONNECT_LOCK.acquire(blocking=False):
        return _err("BUSY", "a connection change is already in progress", 409)
    try:
        old = STATE["agent"]
        new_s = dataclasses.replace(base, data_mode="replay", market_api_url=url,
                                    market_api_token=token, session_id=session_id)
        if old is not None:
            old.stop(join_timeout=20)   # finish the in-flight event first: no double submit
        agent = Agent(new_s)            # same state store: accepted events stay idempotent
        agent.load_model()
        agent.start()
        STATE.update(agent=agent, settings=new_s,
                     connection={"market_api_url": url, "session_id": session_id})
        log.info("agent switched to replay: %s session=%s", url, session_id)
    finally:
        _CONNECT_LOCK.release()
    return {"connected": True, "phase": sess.get("phase"), "session_id": session_id}


@app.get("/ui/recent")
def ui_recent(limit: int = 30):
    a = STATE["agent"]
    rows, counts = [], {"accepted": 0, "abstained": 0, "failed": 0}
    if a is not None:
        sid = STATE["settings"].session_id if STATE["settings"] else None
        subs = [s for s in a.store.submissions() if sid is None or s["payload"].get("session_id") == sid]
        for s in subs:
            counts["accepted"] += s["status"] == "ACCEPTED"
            counts["failed"] += s["status"] == "FAILED"
            counts["abstained"] += s["payload"].get("status") == "ABSTAINED"
        for s in reversed(subs[-max(1, min(limit, 200)):]):
            rec = s["receipt"] or {}
            rows.append({**s["payload"], "receipt": rec.get("receipt_id"), "submission_status": s["status"]})
    latest = a.latest_prediction if a is not None else None
    return {"connection": STATE["connection"], "counts": counts, "latest": latest, "rows": rows}
