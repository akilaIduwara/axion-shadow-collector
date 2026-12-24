"""Run monitoring for the hourly shadow collector: MISSED, FAILED, DELAYED and DUPLICATE runs (Phase 6). Read-only on the evidence.

forward.live appends one line per invocation to runs.jsonl next to the evidence store (a monitoring log, not evidence): when it started, how many
minutes after the hour it started (delay), what the collector did (RUN, MISSED or DUPLICATE) and the GitHub run id. health() combines it with
the evidence store:
  MISSED     hours since the start with no OK run (MISSED record, FAILED run or no record at all, e.g. a schedule that stopped)
  FAILED     RUN records with status FAILED
  DELAYED    invocations that started more than delayed_min after the hour (over 50 min the hour is MISSED by the frozen rule)
  DUPLICATE  invocations for an hour that already had a run (a second schedule fire or a manual run); the collector writes nothing for them
level: NOT_ACTIVE before activation, OK, WARN or ALERT. `python -m forward.monitor --store PATH --fail-on ALERT` exits 1 on that level so the
GitHub job turns red and GitHub emails the owner. Nothing here changes the evidence."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from forward import store as st                      # noqa: E402

H = 3600000; LEVELS = ("NOT_ACTIVE", "OK", "WARN", "ALERT")
LIMITS = dict(window_hours=24, delayed_min=20, warn_missed=2, alert_missed=6, alert_no_ok_hours=3, alert_failed=3)


def read_runs(path):
    p = Path(path)
    if not p.exists(): return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try: out.append(json.loads(line))
        except ValueError: out.append(dict(unreadable=True))
    return out


def health(store, runs, now, limits=LIMITS):
    act = store.activation("LIVE")
    if not act: return dict(level="NOT_ACTIVE", now_ms=now, alerts=[], note="no ACTIVATION record: the study has not started")
    w0 = max(act["start_ms"], now // H * H - (limits["window_hours"] - 1) * H)
    recs = [r for r in store.records if r.get("mode") == "LIVE"]
    ok_hours = {r["bar_close_ms"] for r in recs if r["type"] == "RUN" and r["status"] == "OK"}
    failed = [r for r in recs if r["type"] == "RUN" and r["status"] == "FAILED" and r["bar_close_ms"] >= w0]
    missed_rec = {r["bar_close_ms"] for r in recs if r["type"] == "MISSED"}
    hours = list(range(w0, now // H * H + 1, H)) if now >= act["start_ms"] else []
    due = [h for h in hours if h < now // H * H or now - h > 50 * 60000]            # the current hour is not yet missed while its run may still come
    missing = [h for h in due if h not in ok_hours]
    inv = [x for x in runs if x.get("started_ms", 0) >= w0]
    delayed = [x for x in inv if x.get("delay_min", 0) > limits["delayed_min"]]
    dup = [x for x in inv if x.get("result") == "DUPLICATE"]
    last_ok = max(ok_hours, default=None); no_ok_h = round((now - last_ok) / H, 2) if last_ok else round((now - act["start_ms"]) / H, 2)
    alerts = []
    if len(missing) >= limits["alert_missed"]: alerts.append(("ALERT", f"{len(missing)} hours without an OK run in the last {limits['window_hours']} h"))
    elif len(missing) >= limits["warn_missed"]: alerts.append(("WARN", f"{len(missing)} hours without an OK run in the last {limits['window_hours']} h"))
    if now >= act["start_ms"] + limits["alert_no_ok_hours"] * H and no_ok_h > limits["alert_no_ok_hours"]: alerts.append(("ALERT", f"no OK run for {no_ok_h} h"))
    if len(failed) >= limits["alert_failed"]: alerts.append(("ALERT", f"{len(failed)} FAILED runs in the window"))
    elif failed: alerts.append(("WARN", f"{len(failed)} FAILED run(s) in the window: {failed[-1].get('error', '')[:200]}"))
    if delayed: alerts.append(("WARN", f"{len(delayed)} run(s) started more than {limits['delayed_min']} min after the hour"))
    if dup: alerts.append(("WARN", f"{len(dup)} DUPLICATE invocation(s) (nothing was written for them)"))
    if any(x.get("unreadable") for x in runs): alerts.append(("WARN", "unreadable line in runs.jsonl"))
    ok_store, problems = store.verify()
    if not ok_store: alerts.append(("ALERT", "evidence hash chain broken: " + "; ".join(problems[:3])))
    level = max((a for a, _ in alerts), key=LEVELS.index, default="OK")
    return dict(level=level, now_ms=now, window_start_ms=w0, alerts=[dict(level=a, message=m) for a, m in alerts],
                counts=dict(due_hours=len(due), ok_hours=len(due) - len(missing), missed=len(missing), missed_records=len(missed_rec & set(due)),
                            failed=len(failed), delayed=len(delayed), duplicate=len(dup), invocations=len(inv)),
                last_ok_bar_close_ms=last_ok, hours_since_last_ok=no_ok_h, limits=limits)


def main(argv=None):
    import time
    a = argparse.ArgumentParser(); a.add_argument("--store", required=True); a.add_argument("--fail-on", default="ALERT", choices=LEVELS[1:]); args = a.parse_args(argv)
    S = st.Store(args.store); h = health(S, read_runs(Path(args.store).with_name("runs.jsonl")), int(time.time() * 1000))
    Path(args.store).with_name("monitor.json").write_text(json.dumps(h, indent=1), encoding="utf-8"); print(json.dumps(h))
    if h["level"] != "NOT_ACTIVE" and LEVELS.index(h["level"]) >= LEVELS.index(args.fail_on): sys.exit(1)


if __name__ == "__main__":
    main()
