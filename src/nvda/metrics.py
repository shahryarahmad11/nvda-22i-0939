"""Prometheus metrics (required names + operational extras)."""
from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Invalid bars observed")
DRIFT = Gauge("nvda_drift_detected", "1 if an actionable drift/bias alert is active")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration (excl. polling)",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submissions")

# extras
DRIFT_PSI_MAX = Gauge("nvda_drift_psi_max", "Max feature PSI vs reference")
DRIFT_DOMAIN_AUC = Gauge("nvda_drift_domain_auc", "Domain-classifier ROC-AUC")
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Brier on matured predictions (window)")
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)", ["version"])
MODEL_TRAINED_THROUGH = Gauge("nvda_model_trained_through_timestamp", "Training cutoff (unix s)")
EVIDENCE_FAILURES = Counter("nvda_evidence_failures_total", "Failed evidence uploads")
EVIDENCE_PENDING = Gauge("nvda_evidence_pending", "Evidence records awaiting upload")
EVENTS_PROCESSED = Counter("nvda_events_processed_total", "OPEN events processed", ["outcome"])
LAST_PROBABILITY = Gauge("nvda_last_probability_up", "Last served probability_up")
AGENT_UP = Gauge("nvda_agent_up", "1 when the agent loop is alive")
VALIDATION_FAILURES_BY_REASON = Counter("nvda_data_validation_reason_total", "Invalid bars by reason",
                                        ["reason"])

for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=s)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=o)
DRIFT.set(0)
