<div align="center">

# 📈 NVDA Market Intelligence

**A self-operating MLOps service that estimates whether NVIDIA (NVDA) will close higher on the next trading session. It submits the estimate automatically, monitors itself, and retrains when the market drifts.**

`CS-4085 MLOps · Open Lab` · Shahryar Ahmad · Roll **22I-0939** · Section B

[![ci](https://github.com/shahryarahmad11/nvda-22i-0939/actions/workflows/ci.yml/badge.svg)](https://github.com/shahryarahmad11/nvda-22i-0939/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-v1%20%7C%20v2-13ADC7?logo=dvc&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-metrics-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-dashboard-F46800?logo=grafana&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-kind-326CE5?logo=kubernetes&logoColor=white)

[Access](#access-for-the-evaluator) · [Start](#start) · [Test](#test) · [Train](#train) · [Architecture](#architecture) · [ML design](#ml-design) · [Drift](#drift-bias--automatic-retraining) · [API](#api) · [Monitoring](#monitoring--alerting) · [Kubernetes](#kubernetes-bonus) · [Evidence](#evidence-map) · [Limitations](#limitations)

</div>

---

## Access for the evaluator

| What | Where |
|---|---|
| Repository | https://github.com/shahryarahmad11/nvda-22i-0939 |
| CI runs | https://github.com/shahryarahmad11/nvda-22i-0939/actions |
| Container image (GHCR) | `ghcr.io/shahryarahmad11/nvda-22i-0939`, tagged `latest` and with the commit SHA ([packages](https://github.com/shahryarahmad11?tab=packages&repo_name=nvda-22i-0939)) |
| Slack alerts | Workspace `nvda-22i-0939`, channel `#nvda-alerts` (the instructor has been added to the workspace) |
| **Deployment (Docker Compose on the student machine)** | App and dashboard http://localhost:8000 (the **Connect to market server** window: paste the market URL) · MLflow http://localhost:5000 · Prometheus http://localhost:9090 · Alertmanager http://localhost:9093 · Grafana http://localhost:3000 |
| Kubernetes (kind, bonus) | http://localhost:30800 (NodePort) |
| Submission metadata | [`submission.json`](submission.json) |

The deployment is Docker Compose, as the brief specifies. In replay mode the agent only makes outbound HTTPS calls to the market server, so no inbound access to the laptop is required.

---

## What it does

> At the close of each session *t*, the service estimates
> **P(close[t+1] > close[t] | data up to t)** and submits a probability, not a price, to the instructor's API before the deadline. No one needs to run a notebook.

| Capability | How |
|---|---|
| **Runs unattended** | It polls the market API, checks each event's identity, decides, submits, and stores receipts that survive restarts |
| **Rejects bad data** | It checks the contract rules and screens for duplicate dates and unit changes. It never imputes, and it abstains with `INVALID_DATA` when the latest bar is unsafe |
| **Measured skill** | Walk-forward Brier score is **0.2486 against 0.2507** for the scoring baseline, measured on future data only (737 days) |
| **Detects drift** | PSI and KS per feature, a domain classifier, label-shift and performance-shift tests, all calibrated on 5 years of history |
| **Retrains itself** | A new alert starts retraining, then the quality gate decides to **promote** or **reject**. Rollback and fallback are built in |
| **Observable** | Prometheus metrics, a 14-panel Grafana dashboard, and Alertmanager sending to **Slack** |

---

## Start

```bash
git clone https://github.com/shahryarahmad11/nvda-22i-0939.git && cd nvda-22i-0939
cp .env.example .env            # add ROLL_NO and SLACK_WEBHOOK_URL (private, gitignored)
pip install dvc && dvc pull     # restores data/nvda.csv from the packaged DVC remote
docker compose up --build -d    # app + mlflow + prometheus + alertmanager + grafana
```

| Service | URL |
|---|---|
| Student API | http://localhost:8000/health · `/ready` · `/agent/status` · `/prediction/latest` · `/metrics` |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 (targets and alerts) |
| Alertmanager | http://localhost:9093 |
| Grafana | http://localhost:3000, dashboard **NVDA → Operations** |

<details>
<summary><b>Switch to replay mode (live session)</b></summary>

Changing configuration is enough; no code changes are needed. Put the instructor-supplied values in `.env`:

```dotenv
DATA_MODE=replay
MARKET_API_URL=https://<instructor-host>      # base URL without /v1
MARKET_API_TOKEN=<private token>
SESSION_ID=<session id>
```

```bash
docker compose up -d
docker compose logs -f app      # FETCH → VALIDATE → DRIFT_CHECK → PREDICT → SUBMIT
```

The listener starts automatically. If replay mode is missing any credential, startup fails with a clear error.
</details>

<details>
<summary><b>Rehearse the replay locally against the contract mock</b></summary>

`mock_market/` is our own implementation of the v1/v2 contract. It's for development only and isn't used in graded replay.

```bash
# in .env: DATA_MODE=replay  MARKET_API_URL=http://mock-market:9000  MARKET_API_TOKEN=dev-token  SESSION_ID=demo-01
MOCK_SCENARIO=vol_shift,malformed,flaky AUTO_ADVANCE_SECONDS=20 docker compose --profile dev up -d
```

| Scenario | What it injects |
|---|---|
| `malformed` | Event 3's latest bar has negative volume, then it's repaired in the next snapshot |
| `vol_shift` | Returns ×3 and volume ×3 from event 6 onward, a valid regime shift |
| `flaky` | The first prediction POST gets `503` with `Retry-After` |
| `mismatch` | `/v1/bars` reports a stale `event_id` once |
</details>

<details>
<summary><b>Local development without Docker</b></summary>

```bash
uv venv --python 3.11 .venv && uv pip install -p .venv -r requirements-dev.txt
make test                 # 76 tests
make train                # walk-forward → MLflow → gate → promote/reject
make train-reject         # shows the rejection path: incumbent keeps serving
.venv/bin/python scripts/drift_backtest.py   # historical drift calibration
```
</details>

---

## Test

```bash
make test      # 76 tests
```

| Required area | Test file |
|---|---|
| Data quality | `tests/test_data_validation.py`: contract rules, duplicates, unit change, canonical hash, authoritative merge |
| Date/label leakage | `tests/test_leakage.py` |
| Prediction contract | `tests/test_agent.py::test_full_event_contract_and_idempotence` |
| Duplicates / idempotence | Restart safety, identical resend, `409` on a conflicting payload |
| Promotion / fallback | `tests/test_promotion.py`: promote, reject keeps incumbent, rollback, tamper detection |
| Drift | `tests/test_drift.py`: the lecture's PSI example, injected shifts, correlation flip, label and performance shift |

---

## Train

```bash
make train                              # host: walk-forward eval -> MLflow run -> quality gate -> promote
make train-reject                       # demo of the rejection path: the incumbent keeps serving
docker compose exec app make train      # same thing inside the deployment (uses the visible data)
```

Every run is logged to MLflow (experiment `nvda-direction`) with:
- parameters, metrics and the data hash/DVC version;
- the model artifact and the gate decision.

The promoted model is written to `evidence/model_manifest.json`. In replay mode, retraining is started automatically by drift alerts, so nobody has to run `make train`.

---

## Architecture

```mermaid
flowchart LR
    subgraph Instructor["Instructor API (replay only)"]
        S["GET /v1/session"]
        B["GET /v1/bars"]
        P["POST /v1/predictions"]
        E["POST /v1/agent-events"]
    end

    subgraph App["app container"]
        AG["Agent loop<br/>(poll → decide → submit)"]
        UP["Evidence uploader<br/>(durable queue)"]
        API["FastAPI :8000"]
        ST[("SQLite state<br/>payloads + receipts")]
        REG[("Model registry<br/>nvda-vN + current.json")]
    end

    S & B --> AG
    AG -->|exact stored envelope| P
    AG --> ST
    AG --> REG
    AG --> UP --> E
    API --> AG

    AG -.->|runs, params, artifacts| ML["MLflow"]
    PR["Prometheus"] -->|scrape /metrics| API
    PR --> AM["Alertmanager"] --> SL["Slack #nvda-alerts"]
    PR --> GF["Grafana"]
```

Persistent named volumes hold **evidence** (raw snapshots, traces, receipts), **state**, **models**, **mlflow**, **prometheus**, **alertmanager** and **grafana**, so `docker compose down` deletes nothing.

### The agent's decision cycle

```mermaid
stateDiagram-v2
    [*] --> WAITING: bootstrap model from warm-up bars
    WAITING --> OPEN: new event_id
    OPEN --> FETCH
    FETCH --> FETCH: event mismatch → re-poll
    FETCH --> VALIDATE: archive raw snapshot
    VALIDATE --> DRIFT_CHECK
    DRIFT_CHECK --> PREDICT: latest bar valid
    VALIDATE --> ABSTAIN: INVALID_DATA
    PREDICT --> SUBMIT
    ABSTAIN --> SUBMIT
    SUBMIT --> RETRAIN: new actionable alert
    SUBMIT --> CLOSED
    RETRAIN --> QUALITY_CHECK: background thread
    QUALITY_CHECK --> PROMOTE: all gate checks pass
    QUALITY_CHECK --> REJECT: incumbent keeps serving
    CLOSED --> OPEN: next event
    CLOSED --> FINISHED
    FINISHED --> [*]: settle matured labels, flush evidence
```

Every action is written to `evidence/agent_events.jsonl` with its measured values and thresholds. In replay mode it is also delivered to `/v1/agent-events`, and receipts are saved in `agent_receipts.jsonl`.

---

## ML design

<table>
<tr><td width="50%" valign="top">

**Label**

`y[t] = 1` if `close[t+1] > close[t]`, otherwise `0`. A tie counts as DOWN, and the last row has no label.

**Features (trailing windows only)**
- log returns over 1, 2, 5, 10 and 20 days
- realised volatility over 5 and 20 days
- the day's range and candle body, relative to the close
- volume ÷ its 20-day mean
- distance from the 20-day moving average

</td><td width="50%" valign="top">

**Evaluation**

Expanding **walk-forward**: the first fold trains on 500 rows, each later fold tests the next 60, with a 1-row gap. That gives 13 folds and 737 out-of-fold days.

**Candidates**

The instructor's 60-label baseline, logistic regression, and gradient boosting. Each is **blended with the baseline**, and the blend weight is chosen by out-of-fold Brier score.

</td></tr>
</table>

| Model `nvda-v1` | Brier ↓ | Accuracy | Balanced acc. | Log-loss |
|---|---:|---:|---:|---:|
| Baseline (60-label UP rate) | 0.2507 | | | |
| **LogReg, w = 0.5 (served)** | **0.2486** | 0.547 | 0.497 | 0.6905 |

<details>
<summary><b>How leakage is prevented (and tested)</b></summary>

- Features at *t* are identical whether computed on `bars[:t+1]` or on the full series.
- Multiplying every future price by 3 leaves all past features unchanged.
- `trained_through` (the last date used, labels included) never exceeds `as_of`.
- The last visible row is never used for training.

See `tests/test_leakage.py`.
</details>

### Promotion gate (fixed in code)

| Check | Rule |
|---|---|
| Valid output | Every probability is finite and within [0, 1] |
| Enough data | At least 500 training rows |
| Beats baseline | Out-of-fold Brier ≤ the baseline's |
| Not worse than incumbent | ≤ incumbent Brier + 0.002, measured on rows the incumbent **never saw** |

A failing candidate is stored as `REJECTED` and **never serves**. The current-model pointer is replaced atomically, and each model's SHA-256 is checked on load. A corrupt model triggers automatic **rollback**.

---

## Drift, bias & automatic retraining

The design follows the course monitoring cycle: **data quality first**, then reference vs current, statistical test, drift score, alert policy.

| Drift type | Detector | Triggers retrain? |
|---|---|:---:|
| Data drift P(X) | PSI (sample-size-aware threshold) **and** KS, p < 0.05/4 | |
| Multivariate | Domain classifier, ROC-AUC > 0.85 | |
| Label shift P(Y) | Chi-square on matured labels (at least 30) | |
| Performance shift | Rolling Brier > reference + 0.02 (at least 20 outcomes) | |
| Prediction shift P(Ŷ) | PSI of served probabilities | monitor only |
| Malformed data | Validation, **not** drift | → `INVALID_DATA` |

> **Calibrated on history, not guessed.** `scripts/drift_backtest.py` replays the detector over 2015–2018.
>
> The first version raised a false alarm **32.6%** of the time. The cause was the lecture's warning that PSI is "sensitive to bins and zero frequencies".
>
> After two measured fixes:
> - injected shifts (returns ×2.5, volume ×3) are caught within **15 sessions**;
> - the remaining alerts fall mostly in the **real 2015–16 regime change**.
>
> The full story is in [DECISIONS.md §5](DECISIONS.md#5-drift-and-bias-detection-driftpy).

How retraining is triggered:
- **Edge-triggered:** only a *new* alert starts a retrain.
- **Non-blocking:** retraining runs in the background after the on-time submission.
- **Self-healing:** when there isn't enough labelled data, the attempt is recorded as `BLOCKED` and retried automatically.

---

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"status":"ok","roll_no":"22I-0939"}` |
| `GET /ready` | `200 {"ready":true,"model_version":"nvda-v1"}`, or `503` until a model is loaded |
| `GET /prediction/latest` | The last attempted prediction envelope (`404` before the first) |
| `GET /agent/status` | `roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id` |
| `GET /metrics` | Prometheus exposition |
| `GET /` | Operator dashboard with the **Connect to market server** window |
| `POST /connect` | Switch the running agent to replay against a market server (probed first) |
| `GET /ui/recent` | Recent decisions and receipts for the dashboard |

### Hosting

The brief specifies Docker Compose deployment. Hosted platforms were considered but not used (see DECISIONS §7).

The Dockerfile's default stage (`render`) is still ready for any container host:
- it bakes in the md5-verified DVC snapshot;
- it binds to `$PORT`;
- it boots in offline mode.

### Connect from the browser

Open `http://<host>:8000/`, click **Connect to market server**, and enter:
- the market API base URL, without `/v1`;
- the session ID;
- the bearer token.

What the app does with them:
1. Before touching the running agent, it checks the server:
   - the server is reachable;
   - the token is accepted;
   - the server's session ID matches the one entered.
2. Only after those checks pass does it finish the in-flight event and restart the agent in replay mode, on the same state store. Accepted events are never re-decided.
3. A wrong URL or token returns an error and leaves the current agent running.

Only connection settings change; source code and thresholds stay frozen, as the brief requires. The token stays in memory: it is never echoed, logged or saved. To turn the window off on a deployment, set `UI_CONNECT_ENABLED=false`.

<details>
<summary><b>Reaching the app from another machine (WSL2 host)</b></summary>

Compose publishes port 8000 on the WSL VM. To make it reachable on the LAN, run this in an admin PowerShell on Windows:

```powershell
netsh interface portproxy add v4tov4 listenport=8000 listenaddress=0.0.0.0 connectport=8000 connectaddress=$(wsl hostname -I).Trim().Split()[0]
New-NetFirewallRule -DisplayName nvda-8000 -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow
```

Then open `http://<windows-lan-ip>:8000/`. The market URL you enter must be reachable from inside the container: a LAN IP or hostname works, `localhost` does not.
</details>

<details>
<summary><b>Example submission envelope</b></summary>

```json
{
  "schema_version": "1.0", "roll_no": "22I-0939", "session_id": "demo-01",
  "event_id": "evt-0007", "symbol": "NVDA", "as_of": "2018-01-30",
  "target_date": "2018-01-31", "status": "PREDICTED", "direction": "UP",
  "probability_up": 0.541, "model_version": "nvda-v1",
  "model_sha256": "<sha256 of model.joblib>", "trained_through": "2018-01-29",
  "data_sha256": "<canonical snapshot sha256>", "drift_detected": false,
  "reason_code": "OK"
}
```

The envelope is **saved before it's sent**, and retries resend the identical bytes:
- `429` and `503` are retried, honouring `Retry-After`.
- `401`, `403`, `409` and `422` are terminal and never retried blindly.
</details>

<details>
<summary><b>Agent state values</b></summary>

| `state` | Meaning |
|---|---|
| `STARTING` | Process booting |
| `WAITING` | Session in warm-up; model loaded or bootstrapped |
| `LISTENING` / `PROCESSING` | Polling / handling an OPEN event |
| `WAITING_NEXT_EVENT` | Event CLOSED |
| `FINISHED` | Final settlement done; evidence still flushing |
| `OFFLINE_IDLE` | Offline mode; never contacts the central API |
| `ERROR_BACKOFF` | Transient error; next poll retries |
</details>

---

## Monitoring & alerting

| Metric | Type |
|---|---|
| `nvda_predictions_total{status}` | counter |
| `nvda_data_validation_failures_total` | counter (also broken down by reason) |
| `nvda_drift_detected` | gauge 0/1 |
| `nvda_model_retrains_total{outcome}` | counter: promoted / rejected / failed |
| `nvda_prediction_latency_seconds` | histogram |
| `nvda_submission_failures_total` | counter |
| Extras | `nvda_drift_psi_max`, `nvda_drift_domain_auc`, `nvda_rolling_brier`, `nvda_model_info{version}`, `nvda_evidence_pending` |

**Alert rules**, routed to **Slack `#nvda-alerts`**:
- `NvdaDriftDetected`
- `NvdaDataQualityFailures`
- `NvdaSubmissionFailures`
- `NvdaModelRetrainRejected`
- `NvdaAppDown`
- `NvdaAgentDown`

Alerts are routed by severity (critical, warning or info) using the course Alertmanager pattern. Recording rules in `monitoring/prometheus/recording_rules.yml` pre-compute the prediction rate, the submission failure ratio and p95 latency.

The webhook lives only in `.env` and is injected into Alertmanager's config inside the container at start.

---

## Kubernetes (bonus)

```bash
kind create cluster --config k8s/kind-config.yaml
kind load docker-image ghcr.io/shahryarahmad11/nvda-22i-0939:local --name nvda
kubectl apply -f k8s/nvda.yaml
kubectl -n nvda create configmap nvda-csv --from-file=nvda.csv=data/nvda.csv
kubectl -n nvda scale deploy/nvda-api --replicas=3 && kubectl -n nvda get pods,svc,hpa
```

The cluster runs two deployments:
- **`nvda-agent`:** exactly one replica (Recreate strategy), so scaling can never cause duplicate submissions.
- **`nvda-api`:** stateless serving replicas that scale through an HPA (1–4 replicas), behind the NodePort service on 30800.

Probes:
- a startup probe, for slow boots on a loaded node;
- readiness on `/ready`;
- liveness on `/health`.

---

## Evidence map

| What | Where |
|---|---|
| Initial plan and how it evolved | [`PLAN.md`](PLAN.md) (first commit) |
| Decisions, risks, debugging | [`DECISIONS.md`](DECISIONS.md) |
| Data versions | Tags `data-v1` (≤ 2016-12-30, 982 rows) and `data-v2` (1,259 rows) · `data/nvda.csv.dvc` · `dvc-remote/` |
| Model manifest | `evidence/model_manifest.json` |
| Drift calibration | `evidence/drift_backtest.txt` |
| Agent traces and receipts | `evidence/mock_e2e/` (end-to-end replay rehearsal) and `evidence/compose_demo/` (deployed stack: drift, automatic retrain and promote, stale and mismatch handling). Each has `agent_events.jsonl`, `prediction_receipts.jsonl`, `agent_receipts.jsonl` and `raw/`. Live runs write to the `evidence` volume |
| Screenshots (Slack, Grafana, MLflow, CI, k8s) | `evidence/screenshots/` |
| AI interaction log | [`prompts.jsonl`](prompts.jsonl) |
| Individual exercise | [`challenge.md`](challenge.md) |

### Repository layout (required files from the brief)

```
README.md                 start, test, train, architecture, limitations
PLAN.md                   initial plan (first commit) and its evolution
DECISIONS.md              alternatives, risks, debugging, policy rationale
compose.yaml              app, mlflow, prometheus, alertmanager, grafana (+ dev mock-market)
.env.example              configuration keys, no real credentials
Dockerfile                stages: app, mlflow, mock, render (PaaS-ready default)
.github/workflows/ci.yml  tests -> image build -> GHCR publish -> container smoke test
.dvc/ data/nvda.csv.dvc   DVC snapshots data-v1 / data-v2 (packaged remote: dvc-remote/)
src/nvda/ tests/          service code and 76 tests
challenge.md              individualized exercise and evidence
monitoring/               Prometheus rules, Alertmanager (Slack), Grafana dashboard
evidence/                 model manifest, drift backtest, mock replay traces, screenshots
prompts.jsonl             AI interaction log
submission.json           identity and artifact locations
k8s/                      Kubernetes manifests (bonus)
```

---

## Limitations

> This is a **simulated research service**, not investment advice or an order-execution product.

- **Small edge:** the skill over the baseline is about 0.8% in Brier score, and balanced accuracy is about chance. The value is a calibrated, auditable probability, not a reliable directional signal. **Returns are not guaranteed.**
- **Uncertainty:** probabilities cluster near the base rate by design. A forecast of 0.54 means "slightly more likely up", not "up".
- **Data availability:** the service depends entirely on the instructor's feed. Invalid latest bars produce abstentions, never invented data.
- **Drift lag:** with a 20-session window, a regime shift is detected after up to about 15 sessions. Retraining also needs enough labelled data.
- **Unit-change screen:** a genuine one-day move larger than ×3 would be rejected as bad data.
- **Single agent:** one replica submits, so no duplicates are possible. It recovers on restart from persisted state.

<div align="center">

Made for CS-4085 MLOps · 22I-0939

</div>
