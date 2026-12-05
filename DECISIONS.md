# DECISIONS — NVDA Market Intelligence (22i-0939)

Each entry records a choice, the alternatives considered, the evidence behind it,
and the risks that remain. All thresholds named here are frozen constants in the
source (`src/nvda/drift.py`, `src/nvda/registry.py`, `src/nvda/model.py`,
`src/nvda/data.py`). Runtime configuration cannot change them.

---

## 1. Data ingestion and validation

| Decision | Alternatives | Rationale |
|---|---|---|
| Keep only `NVDA` rows of the multi-ticker CSV and drop `Name` | Pre-filtered file by hand | One reproducible code path (`scripts/prepare_data.py`). The 1,259 rows run from 2013-02-08 to 2018-02-07. |
| Reject invalid bars; never impute or repair | Forward-fill or interpolate | The brief requires "reject unsafe data rather than fabricate". Imputed prices would also make drift and labels unreliable. |
| Reject **all** copies of a duplicated date | Keep the first or last copy | Neither copy is known to be authoritative, so choosing one would be arbitrary. |
| **Suspected unit change**: reject a bar whose close moves more than ×3 against the last accepted bar, or whose volume moves more than ×50 | No check (treat it as drift) | The lectures say a unit change is a data-quality issue, not drift. Over NVDA's history the largest daily close ratio is 0.91–1.30 and the largest volume ratio is 0.24–4.2, so these factors only catch scale errors. Each bar is compared with the last *accepted* bar, so one corrupt bar doesn't also condemn its neighbour. |
| The latest snapshot is authoritative for every date it covers. Older valid history is kept separately. Raw snapshots are archived untouched. | Append-only history | The contract allows repairs of earlier bars. A date whose new snapshot row is invalid is dropped rather than silently keeping the old value. |
| `data_sha256` uses the contract's reference serialisation of the *received* bars | Hash of the cleaned frame | Required by the contract (`tests/test_data_validation.py::test_canonical_hash_matches_contract_reference`). |

**DVC.** Two snapshots, tagged `data-v1` (data up to 2016-12-30, 982 rows) and
`data-v2` (the full CSV, 1,259 rows). The remote is `dvc-remote/`, packaged in the
repository so `dvc pull` works without credentials.

## 2. Features, labels and leakage

- **Label:** `y[t] = 1` if `close[t+1] > close[t]`, otherwise 0 (a tie is 0). The last row has no label.
- **Features:** 11 trailing-window features:
  - log returns over 1, 2, 5, 10 and 20 days;
  - realised volatility over 5 and 20 days;
  - the day's range and candle body, relative to the close;
  - volume relative to its 20-day mean;
  - the distance of the close from its 20-day moving average.

  There is no centring, backfill or future data.
- **Leakage tests:**
  - Features at *t* are identical whether they're computed on `bars[:t+1]` or on the full series.
  - Shocking all future rows ×3 changes no past feature.
  - The training cutoff (the last date used, labels included) never exceeds `as_of`.

## 3. Model selection and evaluation

- **Evaluation:** expanding walk-forward.
  - The first fold trains on 500 rows; each later fold tests the next 60 rows.
  - A one-row gap separates train and test, because the last training label uses the next close.
  - This produces 737 out-of-fold predictions across 13 folds.
- **Candidates:**
  - the scoring baseline: the UP rate over the last 60 labels, clipped to [0.05, 0.95];
  - L2 logistic regression (C = 0.1);
  - shallow gradient boosting (depth 2).

  Each model is blended with the baseline as `w·model + (1−w)·baseline`, with `w` ∈ {0, .25, .5, .75, 1} chosen by out-of-fold **Brier** score.
- **Why Brier:** replay skill is scored as `1 − Brier_model / Brier_baseline`.
  Shrinking toward the base rate guards calibration on a target that is close to
  a coin flip.
- **Result for `nvda-v1`:**
  - Logistic regression with w = 0.5 won.
  - Out-of-fold Brier is **0.2486 against 0.2507** for the baseline, about 0.8% skill.
  - Accuracy is 0.547 and balanced accuracy is 0.497.
- **Honest reading:** the skill is small and comes mainly from calibration around
  NVDA's upward drift, not from discriminating up days from down days. This is
  documented as a commercial limitation in the README.

## 4. Promotion gate, fallback and rollback (`registry.py`)

A candidate is promoted **only if every check passes**:
1. All sampled out-of-fold probabilities are finite and within [0, 1].
2. It was trained on at least 500 rows.
3. Its out-of-fold Brier is at most the baseline's.
4. It is not worse than the incumbent by more than 0.002 Brier, measured on rows
   **after the incumbent's training cutoff**, because the incumbent never saw
   them. This needs at least 20 such rows. With fewer, the recorded out-of-fold
   scores are compared instead, and the gate record says so.

A failing candidate is stored with status `REJECTED` and never becomes current.
The serving pointer (`current.json`) is replaced atomically. Each model's
SHA-256 is verified on load. If the current artifact is corrupt, the agent rolls
back to the previously promoted version. Both outcomes are covered by tests
(`tests/test_promotion.py`), and `make train-reject` shows the rejection path.

## 5. Drift and bias detection (`drift.py`)

The design follows the course monitoring cycle: data-quality checks first, then
reference vs current distribution, statistical comparison, a drift score, and an
alert policy.

| Drift type (lecture taxonomy) | Method | Alert |
|---|---|---|
| Data drift / covariate shift P(X) | PSI and two-sample KS for `ret_1`, `range_rel`, `body_rel`, `volume_ratio_120` | PSI above its threshold **and** KS p < 0.05/4 (Bonferroni) |
| Multivariate drift | Domain classifier (logistic regression, 5-fold cross-validated ROC-AUC, reference = 0 vs current = 1) | AUC > 0.85 |
| Label shift P(Y) | Chi-square of UP/DOWN counts on matured outcomes against the training UP rate | p < 0.05, at least 30 labels |
| Performance shift R_t(f) > R_0(f) (proxy for concept drift) | Rolling Brier on the last 40 matured predictions | Brier > reference out-of-fold Brier + 0.02, at least 20 outcomes |
| Prediction shift P(Ŷ) | PSI of served probabilities against reference out-of-fold probabilities | Monitored only. It needs no labels, so it never triggers retraining by itself. |

- **Reference:** the serving model's training window. This is a fixed reference
  that is refreshed whenever a model is promoted. It excludes the latest 20 rows.
- **Current window:** the latest 20 valid sessions, about a trading month. A
  shorter window would be too noisy; a longer one would delay detection.

**Calibration on history.** The lecture advice is "when in doubt, look at
historical data drift". `scripts/drift_backtest.py` produces
`evidence/drift_backtest.txt`. The design changed three times because of what it
measured:

| Version | Change | Alert rate on 2015–2018 (every 5 sessions) | Problem |
|---|---|---|---|
| v1 | 10 bins, ε floor, PSI > 0.25, domain AUC > 0.75 | 32.6% (median max-PSI 2.17) | Empty bins with 20 rows: the lecture's "PSI is sensitive to bins and zero frequencies" |
| v2 | Bins capped at n/5, +0.5 count smoothing, PSI threshold = max(0.25, χ²₀.₉₉(k−1)·(1/n + 1/N)) ≈ 0.58 at n = 20 | 24.2% | Domain AUC > 0.75 alone produced 14% of the alarms; a ×3 volume shift was never detected, because `volume_ratio_20` normalises it away |
| v3 (final) | Drift-only `volume_ratio_120`; domain AUC > 0.85 | 28.8% | Accepted. Most alerts fall in the genuine 2015–16 volatility and volume regime change. Retraining is edge-triggered and gated, so repeated alerts are cheap. |

Detection delay of the final version on injected shifts:
- returns ×2.5: detected within 15 sessions;
- volume ×3: detected within 15 sessions;
- a −2% per day trend: detected within 20 sessions.

**Retraining policy.**
- Retraining is triggered by every **new** actionable alert, meaning a change
  from not-drifting to drifting. A persistent alert doesn't retrain on every
  event. After a promotion the reference resets, so continued drift counts as a
  new alert.
- Retraining runs in a background thread *after* the on-time submission, so
  polling and predicting never stop.
- If there are fewer than 560 labelled rows, the attempt is recorded as
  `RETRAIN_REQUESTED/BLOCKED` and retried on later polls.
- `drift_detected` in the payload reflects the current alert state.

## 6. Agent and submission reliability

- **State:** a SQLite store on a persistent volume. The exact JSON envelope is
  saved before it is sent. On restart, a `PENDING` envelope is resent byte for
  byte, and an `ACCEPTED` event is never decided again.
- **Event identity:** `session_id`, `event_id` and `as_of` from `/v1/bars` must
  match the session. A mismatch is logged and the agent polls again.
- **Retries:**
  - Network errors, 429 and 503 are retried until the deadline, honouring `Retry-After`.
  - 401, 403, 409 and 422 are terminal: logged, never retried blindly.
- **Abstention codes:**
  - `INVALID_DATA` when the latest bar is invalid;
  - `INSUFFICIENT_DATA` when the history is too short;
  - `MODEL_UNAVAILABLE` when no model can be loaded.

  Ordinary uncertainty never causes an abstention, because an abstention is
  scored as Brier 1.
- **Evidence:**
  - Every action is written to `agent_events.jsonl`.
  - In replay mode, a separate uploader thread drains a durable queue to
    `/v1/agent-events`, and receipts go to `agent_receipts.jsonl`. Evidence
    delivery never delays a prediction.
- **Offline mode** never constructs an API client. This is tested.
- **Edge cases from real operation:**
  - **Model newer than the session's data.** For example, a model trained on full history meets an earlier replay window. The agent logs `MODEL_AHEAD_OF_DATA` and retrains on the visible bars only, so no future data leaks in.
  - **Envelope still pending after the event closed.** The identical bytes are resent so the receipt can be recovered (`RECEIPT_RECOVERED_AFTER_CLOSE`). A 409 or 422 marks the submission `FAILED` and logs it as missed.
  - **GET requests retry on 429/5xx**, honouring `Retry-After`.
  - **Warm-up is scoped to the session ID.**
  - **A crashed thread is never silent.** It sets `state=ERROR`, records `AGENT_CRASHED` with the trace, and `NvdaAgentDown` alerts.
  - **Connection changes from the UI** are probed before the switch, and the in-flight event finishes first, so an event is never submitted twice.

## 7. Deployment

- **Compose:** one command starts the app (FastAPI and agent), MLflow (SQLite
  backend with proxied artifacts), Prometheus, Alertmanager and Grafana.
  `mock-market` runs only under the `dev` profile.
- **Volumes:** evidence, state, models, MLflow, Prometheus, Alertmanager and
  Grafana data are named volumes, so they survive `docker compose down`.
- **Slack webhook:** lives only in `.env`. It is injected into Alertmanager's
  config inside the container at start, and no committed file contains it.
- **CI:** tests and a training smoke run, then an image build and a container
  readiness smoke test. On `main` and `v*` tags the image is pushed to GHCR,
  tagged with the commit SHA and `latest`, using `GITHUB_TOKEN`.
- **Kubernetes (kind, instead of minikube):** the network measured about
  7 MB/min, which is too slow to fetch minikube's binary and base images in the
  lab window. kind's node image was already present locally. Both run upstream
  Kubernetes, and `k8s/nvda.yaml` is unchanged between them.
  - `nvda-agent` has one replica with the `Recreate` strategy, so only one
    process ever submits.
  - `nvda-api` has stateless serving replicas (`AGENT_ENABLED=false`) behind an
    HPA (1–4 replicas).
  - Liveness probes use `/health` and readiness probes use `/ready`.

- **Hosting:** Docker Compose on the student machine, as the brief specifies. Replay only needs outbound HTTPS, so no inbound access is required.

  A hosted PaaS (Render) was evaluated and not adopted:
  - the free tier sleeps when idle, and a sleeping agent misses event deadlines;
  - its disk is ephemeral, which breaks the persisted payloads and receipts the idempotence guarantees depend on;
  - Blueprint deployment needs a paid plan.

  The Dockerfile's default `render` stage stays deployable to any container host. It bakes in the md5-verified DVC snapshot `data-v2` and binds to `$PORT`.
- **Operator connect window:** the instructor asked for the deployed app to accept the market server URL from the browser. `POST /connect` requires only the URL:
  - the session ID is read from `/v1/session`;
  - the token falls back to the configured `MARKET_API_TOKEN`;
  - the server is probed before the running agent is switched.

  This changes connection configuration only, which the brief's freeze rule permits.
- **Kubernetes probes:** a startup probe (up to 3 minutes) was added after liveness probes killed pods that were slow to import libraries on a loaded node. Probe timeouts were raised to 5 s.

## 8. Risks and limitations

- The predictive edge is small (§3). The replay score may land near the baseline.
- With a 20-row window, drift detection lags a shift by up to about 15 sessions.
- If the instructor introduces a large *legitimate* jump of more than ×3 in one
  day, the unit-change screen would reject it as bad data.
- A single agent replica is a deliberate single point of failure. On restart it
  resumes from persisted state.

## 9. Debugging log (AI-assisted work, verified)

| Issue | Root cause | Fix and verification |
|---|---|---|
| The lecture's PSI example (0.55) was computed as 0.416 | The AI's test passed categorical data into the quantile-binned numeric PSI, and the bin edges collapsed | Added `psi_from_proportions` for categorical data. The test now matches the lecture value. |
| The `data-v1` tag held no data pointer, and the source wasn't committed | The AI's `git add` listed `data/.gitignore`, which DVC didn't create (the root `.gitignore` already covers it), so the whole `git add` aborted | Re-recorded v1 (md5 `fff034de…`) and v2 (md5 `42b76342…`) and moved the tags. Checked with `git show data-v1:data/nvda.csv.dvc`. |
| Drift false-alarm rate of 33% | See §5 | Measured with the backtest and fixed in two iterations |
| The "×3 volatility" test failed on `ret_1` | With 20 rows and 4 bins, a symmetric widening only gives PSI ≈ 0.49, below the 0.58 threshold. `range_rel` caught it instead. | The test now asserts that the shift is detected, not which feature caught it |
| The Slack webhook was pasted into `.env.example` | Operator error, caught before commit | Moved to the gitignored `.env` and verified with `git log -p` (no matches) |
