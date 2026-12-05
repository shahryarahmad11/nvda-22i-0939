"""Runtime configuration from environment variables (12-factor).

Only connection/runtime settings live here. Decision criteria (drift
thresholds, promotion gate) are frozen constants in drift.py / registry.py
and cannot be overridden at runtime.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: str
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: str
    state_path: str
    models_path: str
    agent_enabled: bool

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"


def load_settings(env: dict[str, str] | None = None) -> Settings:
    e = os.environ if env is None else env
    mode = e.get("DATA_MODE", "offline").strip().lower()
    if mode not in ("offline", "replay"):
        raise ConfigError(f"DATA_MODE must be offline or replay, got {mode!r}")
    roll = e.get("ROLL_NO", "").strip()
    if not roll:
        raise ConfigError("ROLL_NO is required")
    try:
        poll = float(e.get("POLL_SECONDS", "5"))
        limit = int(e.get("BARS_LIMIT", "750"))
    except ValueError as exc:
        raise ConfigError(f"bad numeric setting: {exc}") from exc
    if poll <= 0:
        raise ConfigError("POLL_SECONDS must be positive")
    if not 1 <= limit <= 1500:
        raise ConfigError("BARS_LIMIT must be in 1..1500")
    s = Settings(
        roll_no=roll, data_mode=mode,
        dataset_path=e.get("DATASET_PATH", "data/nvda.csv"),
        market_api_url=e.get("MARKET_API_URL", "").strip().rstrip("/"),
        market_api_token=e.get("MARKET_API_TOKEN", "").strip(),
        session_id=e.get("SESSION_ID", "").strip(),
        poll_seconds=poll, bars_limit=limit,
        evidence_path=e.get("EVIDENCE_PATH", "evidence"),
        state_path=e.get("STATE_PATH", "state"),
        models_path=e.get("MODELS_PATH", "models"),
        agent_enabled=e.get("AGENT_ENABLED", "true").lower() in ("1", "true", "yes"),
    )
    if s.replay:
        missing = [k for k, v in (("MARKET_API_URL", s.market_api_url),
                                  ("MARKET_API_TOKEN", s.market_api_token),
                                  ("SESSION_ID", s.session_id)) if not v]
        if missing:
            raise ConfigError(f"replay mode requires {', '.join(missing)}")
        if s.market_api_url.endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL without /v1")
    return s
