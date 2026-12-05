# Compose deployment demo trace (exported from the `evidence` volume)

This trace comes from the deployed Compose stack. The agent was switched to replay through the
**Connect to market server** window and run against the contract mock, using the scenarios
`vol_shift,malformed` and later `malformed` under a new session id. Each event was open for only
15 s, on a heavily loaded host.

What it shows:

| What happened | Recorded as | Count |
|---|---|---|
| Model trained past the session's data was retrained on visible bars only | `RETRAIN_REQUESTED/MODEL_AHEAD_OF_DATA` | 1 |
| Actionable drift started automatic retraining, passed the quality gate and was promoted | `DRIFT_CHECK/DETECTED`, then `TRAIN`, `QUALITY_CHECK/PASS`, `PROMOTE/SERVING` | 4 trainings passed the gate and were promoted, ending at nvda-v4 |
| Predictions accepted by the server | `SUBMIT/ACCEPTED` | 16 |
| Submissions that arrived after the 15 s window closed (terminal 409 STALE, recorded and never resent) | `SUBMIT/FAILED` | 4 |
| Mock restarted: connection refused (8) and one read timeout under load (1); agent backed off and recovered without intervention | `ERROR/LOOP_EXCEPTION` | 9 |
| Mock now serving a different session id: agent refused to submit to it | `ERROR/SESSION_MISMATCH` | logged on every poll |

The last row is a known limitation. A session mismatch is logged on every poll, which makes the
trace noisy. It is not deduplicated.

Exact counts were taken from `agent_events.jsonl` at export.
