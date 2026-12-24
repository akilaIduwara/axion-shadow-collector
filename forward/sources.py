"""Market-data sources for the forward collector (Phase 6). A source answers only with bars that had CLOSED by its clock (`now`); asking for
anything later raises, so a rehearsal can never read the future it is about to be scored on.

CubeSource replays the development matrices already on this machine (research/data, no download) for rehearsals. Its records are REHEARSAL
evidence: research-exposed data, never forward evidence. The live source is forward/binance.py."""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; D = ROOT / "data"; H = 3600000


class FutureDataError(RuntimeError):
    pass


class CubeSource:
    name = "cube-replay"

    def __init__(self, now_ms=None):
        meta = json.load(open(D / "futures.json")); self.start, self.T = meta["start"], meta["hours"]; self.names = meta["names"]
        self.q = {f: np.load(D / f"futures_{f}.npy", mmap_mode="r") for f in ("o", "h", "l", "c", "qv")}
        sm = json.load(open(D / "spot.json")); self.sstart = sm["start"]; self.snames = {x: i for i, x in enumerate(sm["names"])}
        self.sc = np.load(D / "spot_c.npy", mmap_mode="r")
        f = pd.read_parquet(D / "funding.parquet"); self.fund = {k: (g.t.to_numpy(), g.fund.to_numpy()) for k, g in f.sort_values("t").groupby("s")}
        self.now = now_ms; self.requests = 0
        self.last_open = self.start + (self.T - 1) * H

    def _closed_until(self):
        if self.now is None: raise FutureDataError("source clock not set")
        return (self.now // H) * H - H                    # open time of the last bar closed by `now`

    def _col(self, open_ms):
        return int((open_ms - self.start) // H)

    def server_time_ms(self):
        return self.now

    def market(self, end_open_ms, hours):
        """Whole-market matrices (names x hours) of the `hours` bars ending with the bar that opened at end_open_ms."""
        if end_open_ms > self._closed_until(): raise FutureDataError("asked for a bar that has not closed yet")
        b = self._col(end_open_ms) + 1; a = max(0, b - hours); self.requests += 1
        if b > self.T: raise FutureDataError("beyond the replay data")
        return dict(names=list(self.names), t=self.start + np.arange(a, b) * H, **{f: np.asarray(self.q[f][:, a:b], "float64") for f in self.q})

    def bars(self, symbol, start_open_ms, end_open_ms):
        end_open_ms = min(end_open_ms, self._closed_until(), self.last_open)
        k = self.names.index(symbol); a, b = max(0, self._col(start_open_ms)), self._col(end_open_ms) + 1; self.requests += 1
        return dict(t=self.start + np.arange(a, b) * H, **{f: np.asarray(self.q[f][k, a:b], "float64") for f in self.q})

    def trading(self, symbols):
        """Symbols with a price in the last closed bar (a stand-in for the exchange's TRADING status)."""
        col = self._col(self._closed_until()); return {s for s in symbols if s in self.names and np.isfinite(self.q["c"][self.names.index(s), col])}

    def funding(self, symbol, start_ms, end_ms):
        if end_ms > self.now: end_ms = self.now
        ft, fr = self.fund.get(symbol, (np.array([]), np.array([])))
        m = (ft > start_ms) & (ft <= end_ms); return ft[m], fr[m]

    def spot_close(self, symbol, t):
        base, mult = symbol[:-4], 1
        for p, m_ in (("1000000", 1e6), ("1000", 1e3)):
            if base.startswith(p) and base[len(p):] + "USDT" in self.snames: base, mult = base[len(p):], m_; break
        j = self.snames.get(base + "USDT")
        if j is None: return None
        if t[-1] > self._closed_until(): raise FutureDataError("spot bar not closed")
        cols = ((np.asarray(t) - self.sstart) // H).astype(int); ok = (cols >= 0) & (cols < self.sc.shape[1]); out = np.full(len(t), np.nan)
        out[ok] = np.asarray(self.sc[j, cols[ok]], "float64") * mult; return out

    def spread(self, symbols):
        return None                                                     # no order-book history: unknown, never assumed
