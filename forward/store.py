"""Append-only forward evidence store (Phase 6). One JSON record per line, hash-chained: each record carries the hash of the one before it, so an
edited, removed or reordered line is detected by verify(). Predictions are never rewritten: an outcome is a separate later record, and a fix is a
CORRECTION record that names what it corrects and why.

Record types: ACTIVATION, RUN, MISSED, PREDICTION, OUTCOME, CORRECTION.
Rules enforced on append (and checked again by verify):
- one PREDICTION per observation_id (idempotent: a repeat is refused, not duplicated)
- one RUN per (mode, bar) (a second run of the same hour does nothing)
- an OUTCOME needs an existing PREDICTION, is created after it, and its entry bar opens after the prediction time
- a second OUTCOME for one observation is refused; only a CORRECTION may change it
- LIVE predictions are prospective only when recorded within the freshness window; REHEARSAL and BACKFILL records never count as forward evidence

A RemoteSink (e.g. the Supabase table in forward/supabase_schema.sql) can mirror the store: failed sends wait in an outbox and are retried later;
the local append always happens first, so a database outage never loses or reorders a prediction."""
import hashlib, json, os, time
from pathlib import Path

TYPES = ("ACTIVATION", "RUN", "MISSED", "PREDICTION", "OUTCOME", "CORRECTION")
MODES = ("LIVE", "REHEARSAL", "BACKFILL")
PREDICTION_FIELDS = ("observation_id", "prediction_ms", "market_ms", "symbol", "market_type", "model_id", "model_version", "feature_version",
                     "feature_snapshot_hash", "model_score", "selected", "decision", "risk_flags", "data_freshness_min", "market_regime", "confirmation_evidence",
                     "invalidation_evidence", "estimated_costs", "outcome_status", "collector_version", "dataset_version", "mode", "prospective", "candidate_id",
                     "direction")
OUTCOME_FIELDS = ("observation_id", "outcome_ms", "status", "entry_open_ms")
H = 3600000


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class StoreError(ValueError):
    pass


class Store:
    def __init__(self, path, sink=None, clock=None):
        self.path = Path(path); self.sink = sink; self.clock = clock or (lambda: int(time.time() * 1000)); self._load()

    def _load(self):
        self.records = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip(): self.records.append(json.loads(line))
        self._index()

    def _index(self):
        self.pred = {}; self.out = {}; self.runs = set(); self.missed = set(); self.corrections = {}
        for r in self.records: self._note(r)

    def _note(self, r):
        t = r["type"]
        if t == "PREDICTION": self.pred[r["observation_id"]] = r
        elif t == "OUTCOME": self.out[r["observation_id"]] = r
        elif t == "RUN": self.runs.add((r["mode"], r["bar_close_ms"]))
        elif t == "MISSED": self.missed.add((r["mode"], r["bar_close_ms"]))
        elif t == "CORRECTION": self.corrections.setdefault(r["target"], []).append(r)

    # ------------------------------------------------------------------ writing
    def append(self, rtype, body):
        if rtype not in TYPES: raise StoreError(f"unknown record type {rtype}")
        rec = dict(body, type=rtype, created_ms=int(body.get("created_ms", self.clock())))
        self._check(rec)
        prev = self.records[-1]["hash"] if self.records else "GENESIS"
        rec.update(seq=len(self.records), prev_hash=prev); rec["hash"] = _hash({k: v for k, v in rec.items() if k != "hash"})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, sort_keys=True, default=str) + "\n"); f.flush(); os.fsync(f.fileno())
        self.records.append(rec); self._note(rec)
        if self.sink: self.sink.send(rec)
        return rec

    def _check(self, r):
        t = r["type"]
        if r.get("mode") not in MODES: raise StoreError(f"mode {r.get('mode')!r}")
        if t == "PREDICTION":
            miss = [k for k in PREDICTION_FIELDS if k not in r]
            if miss: raise StoreError(f"prediction missing {miss}")
            if r["observation_id"] in self.pred: raise StoreError(f"duplicate observation {r['observation_id']}")
            if r["market_ms"] > r["prediction_ms"]: raise StoreError("prediction made before its bar closed")
            if r["outcome_status"] != "PENDING": raise StoreError("a new prediction cannot carry an outcome")
            if r["prospective"] and r["mode"] != "LIVE": raise StoreError("only LIVE predictions can be prospective")
        elif t == "OUTCOME":
            miss = [k for k in OUTCOME_FIELDS if k not in r]
            if miss: raise StoreError(f"outcome missing {miss}")
            p = self.pred.get(r["observation_id"])
            if p is None: raise StoreError("outcome without a prediction")
            if r["observation_id"] in self.out: raise StoreError("outcome already recorded: use a CORRECTION")
            if r["created_ms"] <= p["prediction_ms"] or r["outcome_ms"] <= p["prediction_ms"]: raise StoreError("outcome not after the prediction")
            if r["entry_open_ms"] is not None and r["entry_open_ms"] <= p["prediction_ms"]: raise StoreError("entry bar opened before the prediction was recorded")
        elif t == "RUN":
            if (r["mode"], r["bar_close_ms"]) in self.runs: raise StoreError("this hour already has a run")
        elif t == "MISSED":
            if (r["mode"], r["bar_close_ms"]) in self.runs | self.missed: raise StoreError("this hour already has a run or a missed record")
        elif t == "CORRECTION":
            if not r.get("reason") or "target" not in r: raise StoreError("a correction needs a target and a reason")
            if r["target"] not in self.pred and r["target"] not in self.out and not any(x["hash"] == r["target"] for x in self.records):
                raise StoreError("correction target not found")

    # ------------------------------------------------------------------ reading
    def verify(self):
        """(ok, problems): hash chain, order, uniqueness and prediction-before-outcome over the whole file."""
        probs, prev, seen, preds = [], "GENESIS", set(), {}
        for k, r in enumerate(self.records):
            if r.get("seq") != k: probs.append(f"line {k}: sequence {r.get('seq')}")
            if r.get("prev_hash") != prev: probs.append(f"line {k}: chain broken")
            if _hash({x: v for x, v in r.items() if x != "hash"}) != r.get("hash"): probs.append(f"line {k}: content changed")
            prev = r.get("hash")
            if r["type"] == "PREDICTION":
                if r["observation_id"] in preds: probs.append(f"line {k}: duplicate prediction")
                preds[r["observation_id"]] = r
            if r["type"] == "OUTCOME":
                p = preds.get(r["observation_id"])
                if p is None: probs.append(f"line {k}: outcome before or without its prediction")
                elif r["outcome_ms"] <= p["prediction_ms"]: probs.append(f"line {k}: outcome not after prediction")
                if r["observation_id"] in seen: probs.append(f"line {k}: second outcome")
                seen.add(r["observation_id"])
        return not probs, probs

    def last_bar(self, mode):
        bars = [b for m, b in self.runs | self.missed if m == mode]
        return max(bars) if bars else None

    def activation(self, mode):
        a = [r for r in self.records if r["type"] == "ACTIVATION" and r["mode"] == mode]
        return a[-1] if a else None

    def outcome(self, oid):
        """The current outcome of an observation: the original, or the latest CORRECTION of it."""
        o = self.out.get(oid)
        if o is None: return None
        fixes = self.corrections.get(oid, []) + self.corrections.get(o["hash"], [])
        return dict(o, **fixes[-1]["replacement"], corrected_by=fixes[-1]["hash"]) if fixes else o


class RemoteSink:
    """Mirrors records to a remote append-only table. send_fn(record) -> True when stored. Failures go to an outbox file and are retried in order."""
    def __init__(self, send_fn, outbox, retries=3, wait=lambda k: time.sleep(min(30, 2 ** k))):
        self.send_fn, self.outbox, self.retries, self.wait = send_fn, Path(outbox), retries, wait; self.failures = 0

    def _try(self, rec):
        for k in range(self.retries):
            try:
                if self.send_fn(rec): return True
            except Exception:
                pass
            self.wait(k)
        return False

    def pending(self):
        return [json.loads(x) for x in self.outbox.read_text(encoding="utf-8").splitlines() if x.strip()] if self.outbox.exists() else []

    def send(self, rec):
        blocked = bool(self.pending()) and not self.flush()          # keep the order: older records first
        if not blocked and self._try(rec): return True
        self.failures += 1; self.outbox.parent.mkdir(parents=True, exist_ok=True)
        with open(self.outbox, "a", encoding="utf-8", newline="\n") as f: f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        return False

    def flush(self):
        waiting = self.pending(); done = 0
        for rec in waiting:
            if not self._try(rec): break
            done += 1
        rest = waiting[done:]
        if waiting: self.outbox.write_text("".join(json.dumps(r, sort_keys=True, default=str) + "\n" for r in rest), encoding="utf-8")
        return not rest


class Lock:
    """One collector at a time: a lock file created exclusively; a stale lock (older than `stale_s`) is taken over and reported."""
    def __init__(self, path, stale_s=1800):
        self.path, self.stale_s, self.took_over = Path(path), stale_s, False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.time() - self.path.stat().st_mtime < self.stale_s: raise StoreError("another collector run holds the lock")
            self.path.unlink(); self.took_over = True; fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode()); os.close(fd); return self

    def __exit__(self, *a):
        try: self.path.unlink()
        except FileNotFoundError: pass
