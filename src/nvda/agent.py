"""Autonomous operational agent: a policy-driven state machine over real tools.

Per OPEN event:
  FETCH -> VALIDATE -> DRIFT_CHECK -> PREDICT|ABSTAIN -> SUBMIT
  and, on a *new* actionable drift/bias alert (edge-triggered), in a
  background thread so polling/predicting never stops:
  RETRAIN_REQUESTED -> TRAIN -> QUALITY_CHECK -> PROMOTE|REJECT

Every action is appended to evidence/agent_events.jsonl and (replay only)
queued for POST /v1/agent-events by a separate uploader thread.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import metrics as M
from .client import MarketClient, parse_utc
from .config import Settings
from .data import (canonical_sha256, df_to_bars, load_dev_csv, merge_history,
                   validate_bars)
from .drift import CURRENT_WINDOW, check_drift
from .features import MIN_HISTORY, build_features
from .registry import GATE_MIN_TRAIN_ROWS, Registry
from .store import Store

log = logging.getLogger("nvda.agent")
SCHEMA_VERSION = "1.0"
SYMBOL = "NVDA"


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None):
        self.s = settings
        self.ev_dir = Path(settings.evidence_path)
        (self.ev_dir / "raw").mkdir(parents=True, exist_ok=True)
        self.store = Store(settings.state_path)
        self.registry = Registry(settings.models_path)
        self.client = client
        if settings.replay and client is None:
            self.client = MarketClient(settings.market_api_url, settings.market_api_token)
        self._model_lock = threading.RLock()
        self._retrain_lock = threading.Lock()
        self._stop = threading.Event()
        self.model, self.model_meta = None, None
        self.status: dict[str, Any] = {
            "roll_no": settings.roll_no, "mode": settings.data_mode, "last_event_id": None,
            "state": "STARTING", "last_action": None, "model_version": None,
            "drift_detected": bool(self.store.get("drift_active", False)),
            "last_receipt_id": None, "retraining": False, "session_phase": None}
        self.latest_prediction: dict[str, Any] | None = self.store.get("latest_prediction")
        self._evidence_seq = int(self.store.get("evidence_seq", 0))

    # ------------------------------------------------------------------ utils
    def _session_id(self) -> str:
        return self.s.session_id or "offline"

    def record(self, action: str, outcome: str, event_id: str | None = None,
               details: dict[str, Any] | None = None, central: bool = True) -> None:
        """Append a local trace line and (replay) queue a central evidence record."""
        mv = self.model_meta["model_version"] if self.model_meta else None
        line = {"timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": self._session_id(),
                "event_id": event_id, "action": action, "outcome": outcome,
                "model_version": mv, "details": details or {}}
        with open(self.ev_dir / "agent_events.jsonl", "a") as f:
            f.write(json.dumps(line, default=str) + "\n")
        self.status["last_action"] = action
        log.info("%s %s %s", action, outcome, event_id or "")
        if self.s.replay and central:
            self._evidence_seq += 1
            self.store.set("evidence_seq", self._evidence_seq)
            ev = {"schema_version": SCHEMA_VERSION, "roll_no": self.s.roll_no,
                  "session_id": self.s.session_id, "event_id": event_id,
                  "evidence_id": f"{(event_id or 'session')}-{action.lower()}-{self._evidence_seq}"[:128],
                  "timestamp_utc": line["timestamp_utc"], "action": action, "outcome": outcome,
                  "model_version": mv, "details": json.loads(json.dumps(details or {}, default=str))}
            if len(json.dumps(ev)) > 60_000:
                ev["details"] = {"truncated": True, "summary": str(details)[:2000]}
            self.store.enqueue_evidence(ev, line["timestamp_utc"])
            M.EVIDENCE_PENDING.set(len(self.store.pending_evidence(1000)))

    # ------------------------------------------------------------- model mgmt
    def load_model(self) -> bool:
        with self._model_lock:
            try:
                model, meta = self.registry.load()
            except Exception as e:  # corrupted artifact -> try rollback
                self.record("ERROR", "MODEL_LOAD_FAILED", details={"error": str(e)}, central=False)
                prev = self.registry.rollback()
                model, meta = self.registry.load(prev) if prev else (None, None)
            if model is None:
                return False
            if not self.model_meta or meta["model_version"] != self.model_meta["model_version"]:
                M.MODEL_INFO.clear()
                M.MODEL_INFO.labels(version=meta["model_version"]).set(1)
                M.MODEL_TRAINED_THROUGH.set(dt.datetime.fromisoformat(meta["trained_through"]).timestamp())
            self.model, self.model_meta = model, meta
            self.status["model_version"] = meta["model_version"]
            return True

    def ensure_model(self, bars: pd.DataFrame, trigger: str = "bootstrap") -> None:
        if self.load_model():
            return
        from .train import train
        res = train(bars, self.s.models_path, trigger=trigger)
        self._record_training(res, event_id=None, trigger_id=None)
        self.load_model()

    def ensure_model_not_ahead(self, hist: pd.DataFrame, as_of: str | None,
                               event_id: str | None) -> None:
        """Real-life guard: a stored model trained on dates after the session's
        as_of would leak the future. Retrain on visible history only."""
        if not self.model_meta or not as_of or self.model_meta["trained_through"] <= as_of:
            return
        visible = hist[hist["date"] <= as_of].reset_index(drop=True)
        self.record("RETRAIN_REQUESTED", "MODEL_AHEAD_OF_DATA", event_id,
                    {"model_version": self.model_meta["model_version"],
                     "trained_through": self.model_meta["trained_through"], "as_of": as_of,
                     "visible_rows": len(visible)})
        if len(visible) < GATE_MIN_TRAIN_ROWS + 60:
            return                       # decide() abstains MODEL_UNAVAILABLE until enough data
        from .train import train
        res = train(visible, self.s.models_path, trigger="model_ahead_of_data",
                    data_version=f"history@{as_of}", ignore_incumbent=True)
        self._record_training(res, event_id, {"trigger": ["model_ahead_of_data"]})
        self.load_model()

    # ---------------------------------------------------------------- history
    def ingest_snapshot(self, bars_raw: list[Any], event_id: str | None, as_of: str | None):
        """Archive raw snapshot, validate, merge into valid history."""
        name = f"{event_id or 'warmup'}_{as_of or 'na'}.json"
        raw_path = self.ev_dir / "raw" / name
        if not raw_path.exists():   # preserve the original received snapshot
            raw_path.write_text(json.dumps(bars_raw, default=str))
        data_sha = canonical_sha256(bars_raw)
        rep = validate_bars(bars_raw)
        if rep.n_invalid:
            M.VALIDATION_FAILURES.inc(rep.n_invalid)
            for r in rep.invalid:
                for e in r["errors"]:
                    M.VALIDATION_FAILURES_BY_REASON.labels(reason=e.split(":")[0]).inc()
        covered = [b.get("date") for b in bars_raw if isinstance(b, dict) and isinstance(b.get("date"), str)]
        hist = merge_history(self.store.load_history(), rep.valid, covered)
        self.store.replace_history(hist)
        return rep, hist, data_sha, str(raw_path)

    def matured(self, hist: pd.DataFrame) -> pd.DataFrame:
        """Outcomes of our accepted PREDICTED submissions whose target bar is now valid."""
        close = dict(zip(hist["date"], hist["close"]))
        rows = []
        for s in self.store.submissions():
            p = s["payload"]
            if s["status"] != "ACCEPTED" or p["status"] != "PREDICTED":
                continue
            if p["as_of"] in close and p["target_date"] in close:
                rows.append({"as_of": p["as_of"], "probability_up": p["probability_up"],
                             "y": int(close[p["target_date"]] > close[p["as_of"]])})
        return pd.DataFrame(rows, columns=["as_of", "probability_up", "y"])

    # ------------------------------------------------------------------ drift
    def drift_check(self, hist: pd.DataFrame, event_id: str | None) -> dict[str, Any]:
        ref = self.model_meta["reference"]
        mat = self.matured(hist)
        feats = build_features(hist)
        cur = feats.tail(CURRENT_WINDOW)            # most recent sessions
        served = [s["payload"]["probability_up"] for s in self.store.submissions()
                  if s["payload"]["status"] == "PREDICTED"]
        rep = check_drift(pd.DataFrame(ref["features"]), cur,
                          reference_up_rate=ref["up_rate"], matured=mat,
                          reference_brier=ref["brier"],
                          reference_probs=np.array(ref["probs"]),
                          served_probs=np.array(served) if served else None)
        d = rep.to_dict()
        if d["statistic"] is not None:
            M.DRIFT_PSI_MAX.set(d["statistic"])
        if rep.domain_auc is not None:
            M.DRIFT_DOMAIN_AUC.set(rep.domain_auc)
        if "brier" in rep.performance:
            M.ROLLING_BRIER.set(rep.performance["brier"])
        was = bool(self.store.get("drift_active", False))
        now = rep.actionable
        self.store.set("drift_active", now)
        self.status["drift_detected"] = now
        M.DRIFT.set(int(now))
        new_alert = now and not was
        outcome = "DETECTED" if now else ("NOT_EVALUATED" if not rep.evaluated else "NONE")
        self.record("DRIFT_CHECK", outcome, event_id,
                    {**{k: d[k] for k in ("statistic", "features", "domain_auc", "label", "performance",
                                          "prediction", "window", "reasons", "thresholds", "actionable")},
                     "new_alert": new_alert, "reference": f"training window of {self.model_meta['model_version']}"})
        if new_alert:
            self.store.set("retrain_pending", {"trigger": d["reasons"], "event_id": event_id,
                                               "evidence_seq": self._evidence_seq})
        return d

    # --------------------------------------------------------------- retrain
    def maybe_retrain(self, hist: pd.DataFrame, event_id: str | None, block: bool = False) -> None:
        pending = self.store.get("retrain_pending")
        if not pending or self._retrain_lock.locked():
            return
        labelled = max(len(hist) - MIN_HISTORY, 0)
        if labelled < GATE_MIN_TRAIN_ROWS + 60:
            self.record("RETRAIN_REQUESTED", "BLOCKED", event_id,
                        {"trigger": pending, "labelled_rows": labelled,
                         "required": GATE_MIN_TRAIN_ROWS + 60, "will_retry": True})
            return
        self.record("RETRAIN_REQUESTED", "STARTED", event_id,
                    {"trigger": pending, "data_rows": len(hist),
                     "label_cutoff": hist["date"].iloc[-1] if len(hist) else None})
        t = threading.Thread(target=self._retrain, args=(hist.copy(), event_id, pending), daemon=True)
        t.start()
        if block:
            t.join()

    def _retrain(self, hist: pd.DataFrame, event_id: str | None, pending: dict) -> None:
        from .train import train
        with self._retrain_lock:
            self.status["retraining"] = True
            try:
                self.record("TRAIN", "STARTED", event_id, {"rows": len(hist), "trigger": pending})
                res = train(hist, self.s.models_path, trigger=",".join(pending.get("trigger", [])),
                            data_version=f"history@{hist['date'].iloc[-1]}")
                self._record_training(res, event_id, pending)
                self.store.set("retrain_pending", None)
                self.load_model()
            except Exception as e:
                M.RETRAINS.labels(outcome="failed").inc()
                self.record("TRAIN", "FAILED", event_id, {"error": str(e), "trace": traceback.format_exc()[-1500:],
                                                          "will_retry": True})
            finally:
                self.status["retraining"] = False

    def _record_training(self, res: dict[str, Any], event_id, trigger_id) -> None:
        meta, gate = res["meta"], res["gate"]
        self.record("TRAIN", "COMPLETED", event_id,
                    {"candidate": res["version"], "family": meta["family"], "blend_w": meta["blend_w"],
                     "trained_through": meta["trained_through"], "data_sha256": meta["data_sha256"],
                     "data_version": meta["data_version"], "oof_metrics": meta["metrics"],
                     "baseline_brier": meta["baseline_brier"], "mlflow_run_id": meta.get("mlflow_run_id"),
                     "trigger": trigger_id})
        self.record("QUALITY_CHECK", "PASS" if gate["passed"] else "FAIL", event_id,
                    {"candidate": res["version"], "checks": gate["checks"], "criteria": gate["criteria"],
                     "candidate_brier": meta["metrics"]["brier"], "baseline_brier": meta["baseline_brier"],
                     "incumbent": gate.get("incumbent_cmp"), "comparison": gate["incumbent_comparison"]})
        if res["status"] == "PROMOTED":
            M.RETRAINS.labels(outcome="promoted").inc()
            old = meta.get("previous_version")
            self.record("PROMOTE", "SERVING", event_id,
                        {"old_version": old, "new_version": res["version"],
                         "new_sha256": meta["model_sha256"], "serving_pointer": res["serving"]})
        else:
            M.RETRAINS.labels(outcome="rejected").inc()
            self.record("REJECT", "INCUMBENT_KEPT", event_id,
                        {"candidate": res["version"], "failed_checks": [k for k, v in gate["checks"].items() if not v],
                         "serving": res["serving"]})

    # -------------------------------------------------------------- decision
    def decide(self, session: dict[str, Any], rep, hist: pd.DataFrame, data_sha: str | None,
               drift: dict[str, Any] | None) -> dict[str, Any]:
        as_of, event_id = session["as_of"], session["event_id"]
        base = {"schema_version": SCHEMA_VERSION, "roll_no": self.s.roll_no,
                "session_id": session["session_id"], "event_id": event_id, "symbol": SYMBOL,
                "as_of": as_of, "target_date": session["next_session"],
                "drift_detected": bool(self.status["drift_detected"])}
        mm = self.model_meta or {}
        model_fields = {"model_version": mm.get("model_version"), "model_sha256": mm.get("model_sha256"),
                        "trained_through": mm.get("trained_through"), "data_sha256": data_sha}

        def abstain(code: str, why: dict) -> dict[str, Any]:
            self.record("ABSTAIN", code, event_id, why)
            return {**base, "status": "ABSTAINED", "direction": None, "probability_up": None,
                    **model_fields, "data_sha256": data_sha, "reason_code": code}

        if not rep.latest_is_valid(as_of):
            bad = [r for r in rep.invalid if r["date"] == as_of]
            return abstain("INVALID_DATA", {"as_of": as_of, "invalid": bad or "as_of bar missing"})
        if data_sha is None:
            return abstain("INVALID_DATA", {"reason": "snapshot not serializable"})
        if self.model is None:
            return abstain("MODEL_UNAVAILABLE", {"reason": "no loadable model"})
        visible = hist[hist["date"] <= as_of].reset_index(drop=True)
        if len(visible) < MIN_HISTORY + 1:
            return abstain("INSUFFICIENT_DATA", {"valid_rows": len(visible), "required": MIN_HISTORY + 1})
        with self._model_lock:
            p, info = self.model.predict_proba(visible)
        if p is None:
            return abstain(info.get("reason", "INSUFFICIENT_DATA"), info)
        if mm.get("trained_through") and mm["trained_through"] > as_of:
            return abstain("MODEL_UNAVAILABLE", {"reason": "model trained past as_of"})
        self.record("PREDICT", "OK", event_id, {"probability_up": p, **info, "valid_rows": len(visible)})
        return {**base, "status": "PREDICTED", "direction": "UP" if p > 0.5 else "DOWN",
                "probability_up": round(float(p), 6), **model_fields, "reason_code": "OK"}

    # ---------------------------------------------------------------- submit
    def submit(self, payload: dict[str, Any], deadline: str | None) -> dict[str, Any] | None:
        sid, eid = payload["session_id"], payload["event_id"]
        text = self.store.save_pending(payload, utcnow())   # persist BEFORE sending
        res = self.client.submit_prediction(text, parse_utc(deadline))
        rec = {"payload": json.loads(text), "http_status": res.http_status, "receipt": res.body if res.ok else None,
               "timestamp_utc": utcnow(), "error": res.error, "kind": "prediction"}
        with open(self.ev_dir / "prediction_receipts.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if res.ok:
            self.store.mark_submission(sid, eid, "ACCEPTED", utcnow(), res.body, res.http_status)
            M.PREDICTIONS.labels(status=payload["status"]).inc()
            self.status["last_receipt_id"] = res.body.get("receipt_id")
            self.record("SUBMIT", "ACCEPTED", eid, {"http_status": res.http_status, "receipt": res.body,
                                                    "attempts": res.attempts, "status": payload["status"]})
            return res.body
        M.SUBMISSION_FAILURES.inc()
        terminal = res.http_status in (401, 403, 409, 422)
        self.store.mark_submission(sid, eid, "FAILED" if terminal else "PENDING", utcnow(),
                                   None, res.http_status, res.error)
        self.record("SUBMIT", "FAILED", eid, {"http_status": res.http_status, "error": res.error,
                                              "attempts": res.attempts, "terminal": terminal})
        return None

    # ----------------------------------------------------------- event loop
    def process_event(self, session: dict[str, Any]) -> str:
        t0 = time.perf_counter()
        sid, eid = session["session_id"], session["event_id"]
        prior = self.store.submission(sid, eid)
        if prior and prior["status"] == "ACCEPTED":
            return "already_accepted"
        if prior and prior["status"] == "PENDING":
            # crash/timeout recovery: resend the identical stored envelope
            res = self.client.submit_prediction(prior["payload_text"], parse_utc(session.get("deadline_utc")))
            if res.ok:
                self.store.mark_submission(sid, eid, "ACCEPTED", utcnow(), res.body, res.http_status)
                M.PREDICTIONS.labels(status=prior["payload"]["status"]).inc()
                self.record("SUBMIT", "ACCEPTED_ON_RETRY", eid, {"http_status": res.http_status, "receipt": res.body})
                return "recovered"
            return "retry_failed"
        if prior and prior["status"] == "FAILED":
            return "terminal_failure"

        snap = self.client.bars(self.s.bars_limit)
        if (snap.get("session_id"), snap.get("event_id"), snap.get("as_of")) != (sid, eid, session["as_of"]):
            self.record("FETCH", "EVENT_MISMATCH", eid, {"session": [sid, eid, session["as_of"]],
                                                         "bars": [snap.get("session_id"), snap.get("event_id"),
                                                                  snap.get("as_of")]})
            return "mismatch"
        bars_raw = snap.get("bars") or []
        rep, hist, data_sha, raw_path = self.ingest_snapshot(bars_raw, eid, session["as_of"])
        self.record("FETCH", "OK", eid, {"rows": len(bars_raw), "as_of": session["as_of"],
                                         "data_sha256": data_sha, "raw_snapshot": raw_path})
        self.record("VALIDATE", "PASS" if rep.ok else "FAIL", eid, rep.summary())

        self.ensure_model_not_ahead(hist, session["as_of"], eid)
        drift = None
        if self.model_meta is not None:
            try:
                drift = self.drift_check(hist[hist["date"] <= session["as_of"]], eid)
            except Exception as e:
                self.record("ERROR", "DRIFT_CHECK_FAILED", eid, {"error": str(e)})

        payload = self.decide(session, rep, hist, data_sha, drift)
        receipt = self.submit(payload, session.get("deadline_utc"))
        self.latest_prediction = payload
        self.store.set("latest_prediction", payload)
        if payload["probability_up"] is not None:
            M.LAST_PROBABILITY.set(payload["probability_up"])
        M.LATENCY.observe(time.perf_counter() - t0)
        outcome = "accepted" if receipt else "failed"
        M.EVENTS_PROCESSED.labels(outcome=outcome).inc()
        self.status["last_event_id"] = eid
        # retraining after the on-time submission; runs in background
        self.maybe_retrain(hist[hist["date"] <= session["as_of"]], eid)
        return outcome

    def poll_once(self) -> float:
        """One listener iteration; returns seconds to wait before the next poll."""
        poll = self.s.poll_seconds
        M.AGENT_UP.set(1)
        try:
            sess = self.client.session()
            poll = float(sess.get("poll_seconds") or self.s.poll_seconds)
            phase = sess.get("phase")
            self.status["session_phase"] = phase
            if sess.get("session_id") != self.s.session_id:
                self.record("ERROR", "SESSION_MISMATCH", None,
                            {"expected": self.s.session_id, "got": sess.get("session_id")}, central=False)
            elif phase == "WAITING":
                self.status["state"] = "WAITING"
                if not self.store.get(f"warmup_done:{sess.get('session_id')}"):
                    self.load_model()
                    snap = self.client.bars(self.s.bars_limit)
                    _, hist, _, _ = self.ingest_snapshot(snap.get("bars") or [], None, snap.get("as_of"))
                    self.ensure_model(hist)
                    last = hist["date"].iloc[-1] if len(hist) else None
                    self.ensure_model_not_ahead(hist, last, None)
                    self.store.set(f"warmup_done:{sess.get('session_id')}", True)
            elif phase == "OPEN" and sess.get("event_id"):
                self.status["state"] = "PROCESSING"
                if self.model is None:
                    self.load_model()
                self.process_event(sess)
                self.status["state"] = "LISTENING"
            elif phase == "CLOSED":
                self.status["state"] = "WAITING_NEXT_EVENT"
                eid = sess.get("event_id")
                prior = self.store.submission(sess["session_id"], eid) if eid else None
                if prior and prior["status"] == "PENDING":
                    # our POST may have been accepted before a timeout: an identical
                    # retry returns the original receipt (never a new decision)
                    res = self.client.submit_prediction(prior["payload_text"], None)
                    if res.ok:
                        self.store.mark_submission(sess["session_id"], eid, "ACCEPTED", utcnow(),
                                                   res.body, res.http_status)
                        M.PREDICTIONS.labels(status=prior["payload"]["status"]).inc()
                        self.record("SUBMIT", "RECEIPT_RECOVERED_AFTER_CLOSE", eid,
                                    {"http_status": res.http_status, "receipt": res.body})
                    elif res.http_status in (409, 422):
                        self.store.mark_submission(sess["session_id"], eid, "FAILED", utcnow(),
                                                   None, res.http_status, res.error)
                        self.record("SUBMIT", "MISSED_AFTER_CLOSE", eid,
                                    {"http_status": res.http_status, "error": res.error})
            elif phase == "FINISHED":
                if self.status["state"] != "FINISHED":
                    snap = self.client.bars(self.s.bars_limit)
                    _, hist, _, _ = self.ingest_snapshot(snap.get("bars") or [], "final", sess.get("as_of"))
                    mat = self.matured(hist)
                    self.record("DRIFT_CHECK", "FINAL_SETTLEMENT", None,
                                {"matured": len(mat),
                                 "brier": float(np.mean((mat.probability_up - mat.y) ** 2)) if len(mat) else None})
                    self.status["state"] = "FINISHED"
                poll = max(poll, 15)
            # retry a blocked/failed retrain once enough labels exist
            if phase in ("OPEN", "CLOSED") and self.store.get("retrain_pending"):
                self.maybe_retrain(self.store.load_history(), self.status["last_event_id"])
        except Exception as e:
            self.status["state"] = "ERROR_BACKOFF"
            self.record("ERROR", "LOOP_EXCEPTION", self.status["last_event_id"],
                        {"error": f"{type(e).__name__}: {e}"}, central=False)
        return poll

    def run_replay(self) -> None:
        self.status["state"] = "LISTENING"
        while not self._stop.is_set():
            self._stop.wait(self.poll_once())

    def run_evidence_uploader(self) -> None:
        """Separate thread: delivers queued evidence until stopped (never blocks predictions)."""
        while not self._stop.is_set():
            try:
                for evid, text in self.store.pending_evidence():
                    res = self.client.submit_evidence(text, None)
                    status = "ACCEPTED" if res.ok else ("FAILED" if res.http_status in (401, 403, 409, 413, 422) else "PENDING")
                    self.store.mark_evidence(evid, status, res.body, res.http_status, res.error)
                    with open(self.ev_dir / "agent_receipts.jsonl", "a") as f:
                        f.write(json.dumps({"payload": json.loads(text), "http_status": res.http_status,
                                            "receipt": res.body if res.ok else None,
                                            "timestamp_utc": utcnow(), "error": res.error}) + "\n")
                    if not res.ok:
                        M.EVIDENCE_FAILURES.inc()
                        if status == "PENDING":
                            break
                M.EVIDENCE_PENDING.set(len(self.store.pending_evidence(1000)))
            except Exception as e:
                log.warning("evidence uploader: %s", e)
            self._stop.wait(2)

    def run_offline(self) -> None:
        """Offline: CSV only, never contacts the instructor API. Bootstraps the
        model and computes a local (unsubmitted) prediction for the last bar."""
        self.status["state"] = "OFFLINE_BOOTSTRAP"
        raw = df_to_bars(load_dev_csv(self.s.dataset_path))
        last = raw[-1]["date"] if raw else None
        rep, hist, data_sha, _ = self.ingest_snapshot(raw, "offline", last)
        self.record("FETCH", "OK", None, {"source": self.s.dataset_path, "rows": len(raw), "data_sha256": data_sha})
        self.record("VALIDATE", "PASS" if rep.ok else "FAIL", None, rep.summary())
        self.ensure_model(hist)
        if self.model_meta:
            self.drift_check(hist, None)
            sess = {"session_id": "offline", "event_id": f"offline-{last}", "as_of": last,
                    "next_session": None}
            self.latest_prediction = self.decide(sess, rep, hist, data_sha, None)
            self.store.set("latest_prediction", self.latest_prediction)
            self.status["last_event_id"] = sess["event_id"]
        self.status["state"] = "OFFLINE_IDLE"
        while not self._stop.is_set():
            M.AGENT_UP.set(1)
            self._stop.wait(30)

    def start(self) -> list[threading.Thread]:
        def guarded(fn):
            def run():
                try:
                    fn()
                except Exception as e:   # never die silently: trace it and expose it
                    self.status["state"] = "ERROR"
                    self.record("ERROR", "AGENT_CRASHED", self.status.get("last_event_id"),
                                {"error": f"{type(e).__name__}: {e}",
                                 "trace": traceback.format_exc()[-1500:]}, central=False)
                    log.exception("agent thread crashed")
            return run
        threads = []
        if self.s.replay:
            threads.append(threading.Thread(target=guarded(self.run_replay), name="agent", daemon=True))
            threads.append(threading.Thread(target=guarded(self.run_evidence_uploader), name="evidence", daemon=True))
        else:
            threads.append(threading.Thread(target=guarded(self.run_offline), name="agent", daemon=True))
        for t in threads:
            t.start()
        self._threads = threads
        return threads

    def stop(self, join_timeout: float = 0.0) -> None:
        self._stop.set()
        for t in getattr(self, "_threads", []):
            t.join(join_timeout)
