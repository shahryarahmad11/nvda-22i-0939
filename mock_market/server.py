"""Student-built mock of the instructor market API (contract v1 + v2).

Development/testing only; never used in graded replay. Replays the dev CSV:
the first WARMUP rows are visible in WAITING, then each OPEN event releases
one more bar. Scenarios (env MOCK_SCENARIO, comma-separated):
  malformed  - event 3's latest bar has negative volume (then repaired next event)
  vol_shift  - from event 6 on, returns are scaled x3 (valid volatility shift)
  flaky      - first POST of each prediction gets 503 + Retry-After
  mismatch   - first /v1/bars of event 2 reports a stale event_id
Admin: POST /admin/advance (release next event), /admin/close, /admin/finish.
AUTO_ADVANCE_SECONDS>0 advances automatically (OPEN -> CLOSED -> next OPEN).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import threading
import time

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

CSV = os.environ.get("MOCK_CSV", "data/nvda.csv")
TOKEN = os.environ.get("MOCK_TOKEN", "dev-token")
SESSION = os.environ.get("MOCK_SESSION_ID", "demo-01")
WARMUP = int(os.environ.get("MOCK_WARMUP", "1200"))
EVENTS = int(os.environ.get("MOCK_EVENTS", "40"))
WINDOW = int(os.environ.get("MOCK_EVENT_SECONDS", "90"))
AUTO = float(os.environ.get("AUTO_ADVANCE_SECONDS", "0"))
SCEN = set(filter(None, os.environ.get("MOCK_SCENARIO", "").split(",")))

app = FastAPI(title="mock instructor market API")
_lock = threading.RLock()


def _load() -> pd.DataFrame:
    df = pd.read_csv(CSV, dtype={"date": str})
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    if "vol_shift" in SCEN:      # amplify returns after the warm-up + 5 events
        k = WARMUP + 5
        c = df["close"].to_numpy(float)
        r = np.diff(np.log(c)); r[k:] *= 3.0
        newc = c[0] * np.exp(np.r_[0, np.cumsum(r)])
        s = newc / c
        for col in ("open", "high", "low", "close"):
            df[col] = df[col] * s
        df["volume"] = (df["volume"] * np.where(np.arange(len(df)) >= k, 3, 1)).astype("int64")
    return df


DF = _load()
S = {"phase": "WAITING", "n_event": 0, "deadline": None, "preds": {}, "evidence": {},
     "flaky_seen": set(), "mismatch_done": False}


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _iso(t: dt.datetime | None) -> str | None:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ") if t else None


def _visible() -> int:
    return WARMUP + S["n_event"]


def _event_id() -> str | None:
    return f"evt-{S['n_event']:04d}" if S["phase"] in ("OPEN", "CLOSED") and S["n_event"] else None


def _auth(authorization: str | None):
    if authorization != f"Bearer {TOKEN}":
        return JSONResponse({"error_code": "UNAUTHORIZED", "message": "bad token"}, 401)
    return None


def _tick():
    if S["phase"] == "OPEN" and S["deadline"] and _now() > S["deadline"]:
        S["phase"] = "CLOSED"


@app.get("/v1/session")
def session(authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    with _lock:
        _tick()
        n = _visible()
        live = S["phase"] in ("OPEN", "CLOSED")
        return {"session_id": SESSION, "symbol": "NVDA", "mode": "REPLAY", "phase": S["phase"],
                "as_of": DF["date"].iloc[n - 1] if S["n_event"] else None,
                "next_session": DF["date"].iloc[n] if live and n < len(DF) else None,
                "event_id": _event_id(), "deadline_utc": _iso(S["deadline"]) if live else None,
                "poll_seconds": 1, "evidence_deadline_utc": None}


@app.get("/v1/bars")
def bars(limit: int = 750, authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    with _lock:
        n = _visible()
        w = DF.iloc[max(0, n - limit):n].copy()
        rows = json.loads(w.to_json(orient="records"))
        eid = _event_id()
        if "malformed" in SCEN and S["n_event"] == 3 and rows:
            rows[-1]["volume"] = -5
        if "mismatch" in SCEN and S["n_event"] == 2 and not S["mismatch_done"]:
            S["mismatch_done"] = True
            eid = "evt-0001"
        return {"session_id": SESSION, "event_id": eid,
                "as_of": DF["date"].iloc[n - 1] if S["n_event"] else None, "bars": rows}


@app.post("/v1/predictions")
async def predictions(req: Request, authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    raw = await req.body()
    try:
        p = json.loads(raw)
    except ValueError:
        return JSONResponse({"error_code": "INVALID", "message": "not json"}, 422)
    with _lock:
        _tick()
        key = (p.get("session_id"), p.get("roll_no"), p.get("event_id"))
        canon = json.dumps(p, sort_keys=True)
        if key in S["preds"]:
            old, receipt = S["preds"][key]
            return JSONResponse(receipt, 200) if old == canon else \
                JSONResponse({"error_code": "CONFLICT", "message": "different payload"}, 409)
        if "flaky" in SCEN and key not in S["flaky_seen"]:
            S["flaky_seen"].add(key)
            return JSONResponse({"error_code": "UNAVAILABLE", "message": "try again"}, 503,
                                headers={"Retry-After": "1"})
        if S["phase"] != "OPEN" or p.get("event_id") != _event_id():
            return JSONResponse({"error_code": "STALE", "message": "event not open"}, 409)
        if p.get("status") == "PREDICTED" and not (0 <= (p.get("probability_up") or -1) <= 1):
            return JSONResponse({"error_code": "INVALID", "message": "probability"}, 422)
        receipt = {"receipt_id": hashlib.md5(canon.encode()).hexdigest(),
                   "accepted_at": _iso(_now()), "status": "ACCEPTED"}
        S["preds"][key] = (canon, receipt)
        return JSONResponse(receipt, 201)


@app.post("/v1/agent-events")
async def agent_events(req: Request, authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    raw = await req.body()
    if len(raw) > 64 * 1024:
        return JSONResponse({"error_code": "TOO_LARGE", "message": "64 KiB max"}, 413)
    p = json.loads(raw)
    need = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
            "action", "outcome", "model_version", "details"}
    if need - set(p) or not isinstance(p.get("details"), dict):
        return JSONResponse({"error_code": "INVALID", "message": f"missing {need - set(p)}"}, 422)
    with _lock:
        key = (p["session_id"], p["roll_no"], p["evidence_id"])
        canon = json.dumps(p, sort_keys=True)
        if key in S["evidence"]:
            old, receipt = S["evidence"][key]
            return JSONResponse(receipt, 200) if old == canon else \
                JSONResponse({"error_code": "CONFLICT", "message": "evidence_id reused"}, 409)
        receipt = {"receipt_id": hashlib.md5(canon.encode()).hexdigest(),
                   "accepted_at": _iso(_now()), "status": "ACCEPTED"}
        S["evidence"][key] = (canon, receipt)
        return JSONResponse(receipt, 201)


# ---------------------------------------------------------------- admin
@app.post("/admin/advance")
def advance():
    with _lock:
        if S["n_event"] >= EVENTS or _visible() >= len(DF) - 1:
            S["phase"], S["deadline"] = "FINISHED", None
            S["n_event"] = min(S["n_event"] + 1, len(DF) - WARMUP)
        else:
            S["n_event"] += 1
            S["phase"] = "OPEN"
            S["deadline"] = _now() + dt.timedelta(seconds=WINDOW)
        return {"phase": S["phase"], "event_id": _event_id(), "visible": _visible()}


@app.post("/admin/close")
def close():
    with _lock:
        S["phase"] = "CLOSED"
        return {"phase": "CLOSED"}


@app.post("/admin/finish")
def finish():
    with _lock:
        S["phase"], S["deadline"] = "FINISHED", None
        return {"phase": "FINISHED"}


@app.get("/admin/state")
def state():
    with _lock:
        return {"phase": S["phase"], "n_event": S["n_event"], "accepted_predictions": len(S["preds"]),
                "accepted_evidence": len(S["evidence"]), "scenarios": sorted(SCEN)}


def _auto():
    while True:
        time.sleep(AUTO)
        with _lock:
            if S["phase"] == "FINISHED":
                return
        advance()


if AUTO > 0:
    threading.Thread(target=_auto, daemon=True).start()
