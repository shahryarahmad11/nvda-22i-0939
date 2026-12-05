"""HTTP client for the instructor market API (v1 + v2 agent-events).

Transient failures (network, 429, 503) are retried within the deadline,
honouring Retry-After. 401/403/409/422 are terminal: logged, never blindly
retried. Retries always send the *identical* stored bytes.
"""
from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass
from typing import Any

import httpx

TRANSIENT = {429, 500, 502, 503, 504}
TERMINAL = {400, 401, 403, 404, 409, 413, 422}


@dataclass
class PostResult:
    ok: bool
    http_status: int | None
    body: dict[str, Any] | None
    error: str | None
    attempts: int


def parse_utc(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0,
                 http: httpx.Client | None = None):
        self.base = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=timeout)
        if token:
            self._http.headers["Authorization"] = f"Bearer {token}"

    def close(self) -> None:
        self._http.close()

    def _get(self, path: str, **params) -> dict[str, Any]:
        """GET with a short retry on 429/5xx (honours Retry-After, capped)."""
        for attempt in range(3):
            r = self._http.get(f"{self.base}{path}", params=params or None)
            if r.status_code in TRANSIENT and attempt < 2:
                time.sleep(min(float(r.headers.get("Retry-After", 0) or 1), 10))
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return r.json()

    def session(self) -> dict[str, Any]:
        return self._get("/v1/session")

    def bars(self, limit: int) -> dict[str, Any]:
        return self._get("/v1/bars", limit=limit)

    def _post(self, path: str, body_text: str, deadline: dt.datetime | None,
              max_attempts: int = 8) -> PostResult:
        attempt, last_err, last_status = 0, None, None
        while attempt < max_attempts:
            attempt += 1
            try:
                r = self._http.post(f"{self.base}{path}", content=body_text.encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
                last_status = r.status_code
                if r.status_code in (200, 201):
                    return PostResult(True, r.status_code, r.json(), None, attempt)
                try:
                    body = r.json()
                except ValueError:
                    body = {"message": r.text[:300]}
                if r.status_code in TERMINAL:
                    return PostResult(False, r.status_code, body,
                                      f"{body.get('error_code', r.status_code)}: {body.get('message', '')}", attempt)
                last_err = f"HTTP {r.status_code}"
                wait = float(r.headers.get("Retry-After", 0) or 0) or min(2 ** attempt * 0.5, 8)
            except httpx.HTTPError as e:
                last_err, wait = f"{type(e).__name__}: {e}", min(2 ** attempt * 0.5, 8)
            now = dt.datetime.now(dt.timezone.utc)
            if deadline is not None and now + dt.timedelta(seconds=wait) >= deadline:
                break
            time.sleep(wait)
        return PostResult(False, last_status, None, last_err or "retries exhausted", attempt)

    def submit_prediction(self, body_text: str, deadline: dt.datetime | None) -> PostResult:
        return self._post("/v1/predictions", body_text, deadline)

    def submit_evidence(self, body_text: str, deadline: dt.datetime | None) -> PostResult:
        return self._post("/v1/agent-events", body_text, deadline, max_attempts=3)
