"""Entry point of the LIVE forward collector (Phase 6). NOT scheduled anywhere: it runs only after the owner approves the deployment plan in
docs/PHASE6_FORWARD_PROTOCOL.md and an ACTIVATION record is written with `--activate` (once).

usage:
  python -m forward.live --store PATH --cache DIR              one hourly run: collect the last closed hour, then reconcile finished outcomes
  python -m forward.live --store PATH --activate --approved-by NAME   write the ACTIVATION record (start = next full UTC hour)

The emergency stop is read through a read-only callable when one is configured (AXION_SWITCH_URL, a read-only endpoint); without it the state is
unknown and every research decision is BLOCKED (fail closed). Model selections are still recorded, because the primary population of the frozen
study is the model's own selection. Nothing here sends a message or places an order."""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from forward import collector as co, store as st, outcomes as oc, binance      # noqa: E402

H = 3600000


def emergency_stop():
    url = os.environ.get("AXION_SWITCH_URL")
    if not url: return {"unknown": True, "why": "no read-only emergency-stop endpoint configured"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=10) as r: x = json.loads(r.read().decode())
        return {"on": bool(x.get("on"))} if isinstance(x, dict) and "on" in x else {"unknown": True}
    except Exception:
        return {"unknown": True}


def main(argv=None):
    a = argparse.ArgumentParser(); a.add_argument("--store", required=True); a.add_argument("--cache", default="forward-cache")
    a.add_argument("--activate", action="store_true"); a.add_argument("--approved-by", default=None); args = a.parse_args(argv)
    spec, sha = co.load_spec(); S = st.Store(args.store); now = int(time.time() * 1000)
    if args.activate:
        if S.activation("LIVE"): sys.exit("already activated")
        if not args.approved_by: sys.exit("--approved-by is required: activation needs the owner's approval")
        r = S.append("ACTIVATION", dict(mode="LIVE", start_ms=(now // H + 1) * H, spec_sha256=sha, approved_by=args.approved_by, created_ms=now)); print(json.dumps(r)); return
    src = binance.BinanceSource(args.cache)
    run = co.run(now, src, S, spec, sha, mode="LIVE", emergency_stop=emergency_stop())
    log = dict(started_ms=now, bar_close_ms=now // H * H - H, delay_min=round((now - now // H * H) / 60000, 2), result=run.get("type"), status=run.get("status"),
               github_run_id=os.environ.get("GITHUB_RUN_ID"), github_event=os.environ.get("GITHUB_EVENT_NAME"), github_attempt=os.environ.get("GITHUB_RUN_ATTEMPT"))
    with open(Path(args.store).with_name("runs.jsonl"), "a", encoding="utf-8", newline="\n") as f: f.write(json.dumps(log, sort_keys=True) + "\n")   # monitoring log, not evidence
    try:
        rec = oc.reconcile(int(time.time() * 1000), src, S, "LIVE")
    except Exception as e:                                            # outcomes wait for the next run; the hour's records are already written
        rec = dict(error=f"{type(e).__name__}: {e}")
    try:
        from forward import report
        Path(args.store).with_name("status.json").write_text(json.dumps(report.status(S, spec, int(time.time() * 1000), "LIVE"), indent=1, default=str), encoding="utf-8")
    except Exception as e:
        rec["status_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps(dict(run={k: run.get(k) for k in ("type", "status", "error", "candidates", "predictions_written", "seconds")}, outcomes=rec, requests=src.requests, errors=src.errors[-5:])))
    if run.get("status") == "FAILED": sys.exit(1)                     # a failed run turns the job red: the owner gets GitHub's failure email


if __name__ == "__main__":
    main()
