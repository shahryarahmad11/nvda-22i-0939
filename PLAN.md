# PLAN — NVDA Market Intelligence (roll 22i-0939)

Initial plan, committed before any implementation code. Later changes are
appended in **§8 Plan evolution** rather than rewriting history.

## 1. Goal

A self-operating service that, at the close of each NVDA trading session *t*,
estimates `P(close[t+1] > close[t])`. It submits that estimate automatically
to the instructor API during replay, and it monitors, retrains and promotes
its own model without any manual steps.

## 2. Working method

- Small, incremental commits, one per milestone. This file is the first one.
- `prompts.jsonl` records each AI-assisted request: what was asked, what was
  done, whether it was accepted, and how it was verified.
- `DECISIONS.md` records each choice with its alternatives, risks and the
  debugging done along the way.
- Nothing counts as done until it has run: a test, `docker compose up`, a curl
  against the local mock, or a CI run.
- No instructor API calls during development. A local mock server implements
  the v1/v2 contract instead.

## 3. Architecture

```
compose.yaml
├── app           FastAPI :8000 + agent loop (background thread), DATA_MODE=offline|replay
├── mlflow        tracking server, backend + artifacts on a named volume
├── prometheus    scrapes app:8000/metrics, evaluates alert rules
├── alertmanager  routes alerts to Slack (SLACK_WEBHOOK_URL from .env)
├── grafana       provisioned datasource + operational dashboard
└── mock-market   (profile "dev") our implementation of the instructor API for testing
```

Named volumes:
- `evidence`: raw snapshots, `agent_events.jsonl`, `agent_receipts.jsonl` and prediction receipts.
- `state`: SQLite store of pending and accepted payloads, so a restart never changes an accepted decision.
- `models`: versioned artifacts plus the `current` pointer.
- `mlflow`: tracking data and artifacts.

Code layout: `src/nvda/` contains `data`, `features`, `train`, `registry`,
`drift`, `agent`, `client`, `api`, `metrics` and `config`. Tests live in
`tests/`, and the mock server in `mock_market/`.

## 4. ML design

- **Data:** keep only the NVDA rows of the development CSV, normalized to
  `date,open,high,low,close,volume`. Validation checks:
  - dates are unique, ascending and valid ISO dates;
  - every value is finite;
  - prices are positive;
  - `low <= open, close <= high`;
  - volume is a non-negative integer.

  Invalid rows are rejected and never imputed.
- **Label:** `y[t] = 1` if `close[t+1] > close[t]`, otherwise 0 (a tie counts
  as 0). The last row has no label and is never used for training.
- **Features:** computed only from bars up to and including day *t*:
  - log returns over 1, 2, 5, 10 and 20 days;
  - realized volatility over 5 and 20 days;
  - the day's range and the candle body, each relative to the close;
  - volume divided by its 20-day mean;
  - the distance of the close from its 20-day moving average.
- **Candidates:**
  - the fixed causal baseline: the UP rate over the last 60 labels, clipped to [0.05, 0.95];
  - logistic regression (scaled);
  - gradient boosting (shallow).
- **Evaluation:** expanding-window walk-forward with a 1-day gap between train
  and test. Brier score is the primary metric, because replay skill is scored
  as Brier against the baseline. We also report accuracy, balanced accuracy,
  log loss and coverage.
- **Shrinkage:** the final probability blends the model output with the
  baseline rate. The blend weight is chosen on walk-forward folds, which
  guards against doing worse than the baseline on what is a near-coin-flip
  target.

## 5. Lifecycle and agent policy

- **Promotion gate**, fixed in code. A candidate is promoted only if all of these hold:
  - its walk-forward Brier is at most the incumbent's plus ε;
  - its Brier is at most the baseline's;
  - all its probabilities are finite and within [0, 1];
  - it was trained on at least `N_min` labeled rows.

  Otherwise it is rejected and the incumbent keeps serving. The previous model
  is kept for rollback.
- **Drift:**
  - *Data drift:* PSI and a KS test on recent returns, volatility and volume
    ratio, compared against the training window.
  - *Performance drift:* rolling Brier on matured labels compared with the
    baseline, once at least `k` outcomes are available.
  - Malformed rows count as data-quality failures, not as drift.
- **Retraining:** every new actionable alert triggers a retrain, with a
  cooldown so one alert doesn't retrain repeatedly. If there isn't enough
  labeled data, the attempt is recorded as BLOCKED and retried automatically.
- **Agent:** a policy-driven state machine that calls real tools:
  `FETCH → VALIDATE → DRIFT_CHECK → [RETRAIN_REQUESTED → TRAIN → QUALITY_CHECK → PROMOTE|REJECT] → PREDICT|ABSTAIN → SUBMIT`.
  - Every step is written to `agent_events.jsonl`. In replay mode it is also
    posted to `/v1/agent-events` through a separate retry queue, so evidence
    never delays a prediction.
  - The payload is persisted before it is sent. A retry resends the identical
    payload. 409, 401, 403 and 422 responses are logged and not retried
    blindly. 429 and 503 are retried within the deadline, honoring Retry-After.
  - **Fallback:** if the model can't be used, the agent submits the baseline
    probability as PREDICTED with a reason code. It abstains only when the
    data is invalid (INVALID_DATA) or there isn't enough history
    (INSUFFICIENT_DATA).

## 6. DevOps, monitoring and Kubernetes

- **DVC:**
  - Snapshot v1 is the development data up to an earlier cutoff.
  - Snapshot v2 is the full development data.
  - Hashes are recorded, and the remote is a local or packaged cache that the
    evaluator can reach.
- **MLflow:** every training run logs its params, metrics, data hash and
  version, and the model artifact. The model manifest records the deployed
  run and the promotion record.
- **FastAPI:** the endpoints are `/health`, `/ready`, `/prediction/latest`,
  `/metrics` and `/agent/status`, plus the required `nvda_*` metrics.
- **CI (GitHub Actions):** runs pytest and the Docker build on every push. On
  `main`, it also pushes a versioned image (`sha` + `latest`) to GHCR using
  `GITHUB_TOKEN`. No secrets are stored in the source.
- **Monitoring:**
  - Grafana dashboard panels: data quality, drift, submissions, latency and
    model lifecycle.
  - Alert rules on validation failures and on drift. Alertmanager sends them
    to Slack, and a redacted screenshot is kept as evidence.
- **Kubernetes (bonus):**
  - Manifests in `k8s/`: a Deployment with liveness (`/health`) and readiness
    (`/ready`) probes, a Service, a ConfigMap and a Secret.
  - Run on a local Kubernetes cluster (kind; see Plan evolution).
  - Show scaling with `kubectl scale` or an HPA. Only one replica runs the
    agent (leader flag), so scaling never causes duplicate submissions.

## 7. Milestones (in delivery order)

1. Plan, repository hygiene (`.gitignore`, `.env.example`), project skeleton.
2. Data ingestion and validation, leakage-safe features and labels, DVC snapshots v1/v2, data and leakage tests.
3. Walk-forward training, MLflow tracking, versioned registry and manifest, promotion gate and fallback, `make train`.
4. Agent, replay client, durable store, evidence queue, contract mock, drift detection and automatic retraining.
5. FastAPI endpoints and Prometheus metrics.
6. Compose stack: Prometheus rules, Alertmanager to Slack, Grafana dashboard.
7. GitHub Actions: tests, image build, GHCR publish.
8. Kubernetes (local cluster): manifests, probes, scaling.
9. End-to-end verification against the mock (promote and reject paths), documentation, `submission.json`.

If time runs short, the order of priority is:
1. correct autonomous submissions;
2. Compose;
3. tests and CI;
4. Kubernetes;
5. dashboard polish.

The individualized exercise is handled whenever it is issued and written up in
`challenge.md`.

## 8. Plan evolution

- **Kubernetes moved into scope.** The bonus deployment first targeted
  minikube. It was switched to **kind**, which runs the same Kubernetes API
  and needs no download, because minikube's binary and base images (~0.8 GB)
  could not be fetched over the available network in time. The manifests are
  cluster-agnostic.
- **Drift window and thresholds revised after a historical backtest.**
  - The current window is now the latest 20 visible sessions instead of 60
    post-cutoff sessions, so short replays are still evaluated.
  - PSI uses sample-size-aware bins and a sample-size-aware alert threshold.
  - The domain-classifier alert moved to AUC > 0.85.
  - A slow volume feature was added for drift monitoring only.
  - Rationale and measured alert and detection rates are in DECISIONS.md.
