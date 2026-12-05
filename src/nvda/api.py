"""Student-hosted API (port 8000). The agent starts automatically with the app.

Run: uvicorn nvda.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .config import load_settings

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

STATE: dict = {"agent": None, "settings": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        s = load_settings()           # replay without credentials fails loudly here
        STATE["settings"] = s
        agent = Agent(s)
        STATE["agent"] = agent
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
