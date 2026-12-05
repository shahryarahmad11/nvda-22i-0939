"""End-to-end replay rehearsal against the contract mock over real HTTP.

Starts mock_market on a local port with injected scenarios, runs the real
agent in replay mode, releases events one by one, and exports the resulting
traces/receipts. Development evidence only; never touches the central API.

    .venv/bin/python scripts/e2e_mock.py --out evidence/mock_e2e
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="evidence/mock_e2e")
    ap.add_argument("--events", type=int, default=30)
    ap.add_argument("--scenario", default="vol_shift,malformed,flaky,mismatch")
    ap.add_argument("--port", type=int, default=9011)
    a = ap.parse_args()

    work = Path(tempfile.mkdtemp(prefix="nvda-e2e-"))
    env = {**os.environ, "MOCK_CSV": str(ROOT / "data/nvda.csv"), "MOCK_TOKEN": "dev-token",
           "MOCK_SESSION_ID": "demo-01", "MOCK_WARMUP": "1200", "MOCK_EVENTS": str(a.events),
           "MOCK_SCENARIO": a.scenario, "MOCK_EVENT_SECONDS": "90", "PYTHONPATH": str(ROOT)}
    mock = subprocess.Popen([sys.executable, "-m", "uvicorn", "mock_market.server:app",
                             "--port", str(a.port), "--log-level", "warning"], cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(50):
            try:
                httpx.get(f"{base}/admin/state", timeout=1); break
            except httpx.HTTPError:
                time.sleep(0.3)

        os.environ.update({"MLFLOW_TRACKING_URI": f"file:{work / 'mlruns'}",
                           "EVIDENCE_PATH": str(work / "evidence")})
        from nvda.agent import Agent
        from nvda.config import load_settings
        s = load_settings({"ROLL_NO": "22I-0939", "DATA_MODE": "replay", "MARKET_API_URL": base,
                           "MARKET_API_TOKEN": "dev-token", "SESSION_ID": "demo-01", "POLL_SECONDS": "1",
                           "EVIDENCE_PATH": str(work / "evidence"), "STATE_PATH": str(work / "state"),
                           "MODELS_PATH": str(work / "models")})
        agent = Agent(s)
        agent.poll_once()                                     # WAITING: bootstrap model
        print("bootstrap model:", agent.status["model_version"])
        for i in range(a.events + 1):
            st = httpx.post(f"{base}/admin/advance").json()
            if st["phase"] == "FINISHED":
                agent.poll_once()
                break
            for _ in range(10):                                # poll until accepted
                agent.poll_once()
                if agent.store.submission("demo-01", st["event_id"]):
                    sub = agent.store.submission("demo-01", st["event_id"])
                    if sub["status"] == "ACCEPTED":
                        break
            while agent.status.get("retraining"):              # let background retrain land
                time.sleep(0.5)
            p = agent.latest_prediction
            print(f"{st['event_id']} {p['as_of']} {p['status']:9s} p={p['probability_up']} "
                  f"drift={p['drift_detected']} model={p['model_version']} reason={p['reason_code']}")
        # drain evidence queue once (normally a background thread)
        agent._stop.clear()
        for _ in range(200):
            if not agent.store.pending_evidence(1):
                break
            for evid, text in agent.store.pending_evidence():
                r = agent.client.submit_evidence(text, None)
                agent.store.mark_evidence(evid, "ACCEPTED" if r.ok else "FAILED", r.body, r.http_status, r.error)
                with open(work / "evidence" / "agent_receipts.jsonl", "a") as f:
                    f.write(json.dumps({"payload": json.loads(text), "http_status": r.http_status,
                                        "receipt": r.body if r.ok else None,
                                        "timestamp_utc": None, "error": r.error}) + "\n")
        state = httpx.get(f"{base}/admin/state").json()
        print("mock state:", state)

        out = ROOT / a.out
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(work / "evidence", out, ignore=shutil.ignore_patterns("model_manifest.json"))
        hist = [json.loads(l) for l in (work / "models" / "history.jsonl").read_text().splitlines()]
        (out / "model_history.json").write_text(json.dumps(hist, indent=2))
        (out / "mock_state.json").write_text(json.dumps(state, indent=2))
        actions: dict[str, int] = {}
        for l in (out / "agent_events.jsonl").read_text().splitlines():
            e = json.loads(l); k = f"{e['action']}:{e['outcome']}"; actions[k] = actions.get(k, 0) + 1
        (out / "summary.json").write_text(json.dumps({"scenario": a.scenario, "events": a.events,
                                                      "actions": actions, "mock": state,
                                                      "registry": [(h["action"], h.get("new_version") or h.get("candidate"))
                                                                   for h in hist]}, indent=2))
        print(json.dumps(actions, indent=1))
    finally:
        mock.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
