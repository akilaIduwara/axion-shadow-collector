# AXION forward shadow collector (research, paper only)

Hourly paper evaluation of two frozen Binance USD-M Futures research models (logistic and ridge), as pre-registered in `forward/spec6.json`
(sha256 in `forward/spec6.sha256`). Every frozen file is checked against that specification before each run.

- It sends no messages, places no orders, holds no API keys and activates nothing. Every record says `actionable: false`.
- It reads only public Binance market data (GET requests to six public endpoints).
- The models have shown **no proven edge**; scores are ranks, not probabilities (`PROBABILITY_NOT_VERIFIED`). Nothing here is investment advice.
- Two populations are kept apart: the model's own selections (the study's primary population, judged by the frozen rule) and the decisions of
  the NO_TRADE engine (descriptive only). BLOCKED, NO_TRADE, CONFLICTED and similar decisions never count as confirmations.

Evidence: branch `evidence`, append-only and hash-chained (`evidence.jsonl`), plus `status.json`, `runs.jsonl` (one line per invocation) and
`monitor.json` (MISSED, FAILED, DELAYED, DUPLICATE). Source: see `MANIFEST.json`.

## State
**Study ACTIVE since 2026-12-25 06:00 UTC** (ACTIVATION record on the `evidence` branch; minimum end 2027-03-25, maximum end 2027-06-23).
The collector runs hourly on a dedicated VM in a non-restricted region (GitHub-hosted runners get HTTP 451 from Binance), from this commit's
code, and appends to the `evidence` branch with a deploy key limited to this repository. `.github/workflows/collect.yml` stays disabled.
`watchdog.yml` runs every 6 hours (read-only) and fails, which emails the owner, when no OK run happened for more than 3 hours.

## Activation (owner only, once)
1. `python -m forward.live --store evidence/evidence.jsonl --activate --approved-by <owner>` in a checkout of the `evidence` branch, commit, push.
2. Uncomment the `schedule:` lines of both workflows and push to `main`.

## Disable (any time; the evidence is never rewritten)
- Actions > the workflow > "Disable workflow", or `gh workflow disable collect.yml -R <owner>/axion-shadow-collector`; or comment the schedule out again.
- Missed hours are counted (more than 25% makes the study INCONCLUSIVE); a restart under a changed specification needs a new spec version and activation.
