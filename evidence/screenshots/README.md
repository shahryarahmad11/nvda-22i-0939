# Screenshot evidence checklist

Save every screenshot as PNG in this folder, `evidence/screenshots/`, with the exact
filename below. Before saving, **redact** any webhook URL, token or
password (blur or black box). Text logs are saved by command into `evidence/`
instead of being screenshotted.

| # | When (milestone) | What to capture | Filename |
|---|---|---|---|
| 1 | After the DVC snapshots | Terminal: `git tag`, `git log --oneline -5` and `.venv/bin/dvc status` | `01_dvc_snapshots.png` |
| 2 | After `make train` (MLflow) | MLflow UI at http://localhost:5000, experiment run list showing the initial and later runs with metrics | `02_mlflow_runs.png` |
| 3 | Same | One MLflow run page showing params, metrics, the `data_sha256` tag and the model artifact | `03_mlflow_run_detail.png` |
| 4 | After the Compose stack is up | Terminal: `docker compose ps`, with every service `running`/`healthy` | `04_compose_ps.png` |
| 5 | Same | Browser or terminal: `curl localhost:8000/health`, `/ready`, `/agent/status` | `05_api_endpoints.png` |
| 6 | Same | Prometheus at http://localhost:9090/targets, with the `app` target **UP** | `06_prometheus_targets.png` |
| 7 | During the alert demo | Prometheus at http://localhost:9090/alerts, with the drift or data-quality alert **FIRING** | `07_prometheus_alert_firing.png` |
| 8 | Same | Alertmanager at http://localhost:9093, showing the active alert | `08_alertmanager.png` |
| 9 | Same | **Slack #nvda-alerts**, showing the alert message delivered (hide the workspace URL if visible) | `09_slack_alert.png` |
| 10 | Same | Grafana at http://localhost:3000, the NVDA dashboard with data quality, drift, submissions, latency and model lifecycle panels | `10_grafana_dashboard.png` |
| 11 | After the mock end-to-end run | Terminal: the agent log tail showing DRIFT_CHECK → RETRAIN_REQUESTED → TRAIN → QUALITY_CHECK → PROMOTE/REJECT → SUBMIT | `11_agent_lifecycle_log.png` |
| 12 | After the first push with CI | GitHub → Actions: the green run (tests and build jobs) | `12_github_actions_green.png` |
| 13 | Same | GitHub → Packages: the GHCR image with version tags | `13_ghcr_image.png` |
| 14 | Kubernetes | Terminal: `kubectl get pods,svc` with pods `Running` and `1/1` ready (probes passing) | `14_k8s_pods_ready.png` |
| 15 | Kubernetes scaling | Terminal: `kubectl scale ... --replicas=3` then `kubectl get pods`, showing 3 running | `15_k8s_scaled.png` |
| 16 | Final | GitHub repo page, showing the final commit SHA | `16_final_commit.png` |

Taking them on Windows: press **Win + Shift + S**, select the area, then paste
into Paint and save. The repo folder in Explorer is
`\\wsl.localhost\Ubuntu\home\shery\nvda-22i-0939\evidence\screenshots\`.
