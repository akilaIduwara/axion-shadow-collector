"""Live public market data for the forward collector (Phase 6), Binance USD-M Futures and Spot public endpoints only: GET requests to a fixed
list of read-only paths, no API key, no signed request, no order endpoint (tested). Not run anywhere until the owner approves the collector.

Reliability: IPv4 only (this machine's IPv6 route to Binance is unreliable), retries with backoff on network errors and 5xx, waits on 429 using
Retry-After, stops at once on 418 (IP ban), throttles by the X-MBX-USED-WEIGHT-1M header. A rolling cache of the whole market's hourly bars
(about 1000 hours) is kept on disk and topped up each run, so a normal run needs about one small request per contract."""
import json, socket, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
import numpy as np

H = 3600000
FAPI, SPOT = "https://fapi.binance.com", "https://api.binance.com"
ALLOWED = {"/fapi/v1/klines", "/fapi/v1/exchangeInfo", "/fapi/v1/time", "/fapi/v1/fundingRate", "/fapi/v1/ticker/bookTicker", "/api/v3/klines"}
WEIGHT_PAUSE = 1800                                                     # of 2400 per minute


def _ipv4_only():
    orig = socket.getaddrinfo
    def v4(host, port, family=0, *a, **k): return orig(host, port, socket.AF_INET, *a, **k)
    socket.getaddrinfo = v4


class BanError(RuntimeError):
    pass


class BinanceSource:
    name = "binance-public"

    def __init__(self, cache_dir, hours=1000, clock=None, opener=None, sleep=time.sleep, retries=5):
        _ipv4_only(); self.cache = Path(cache_dir); self.hours = hours; self.clock = clock or (lambda: int(time.time() * 1000))
        self.open = opener or (lambda req: urllib.request.urlopen(req, timeout=20)); self.sleep = sleep; self.retries = retries
        self.requests = 0; self.weight = 0; self.errors = []; self._info = None; self.workers = 8

    @property
    def now(self): return self.clock()

    def get(self, base, path, **params):
        if path not in ALLOWED: raise PermissionError(f"{path} is not an allowed read-only endpoint")
        url = base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        for k in range(self.retries):
            try:
                with self.open(urllib.request.Request(url, headers={"User-Agent": "research-collector"}, method="GET")) as r:
                    self.requests += 1; w = r.headers.get("X-MBX-USED-WEIGHT-1M") if hasattr(r, "headers") else None
                    if w and int(w) > WEIGHT_PAUSE: self.sleep(60 - (self.clock() // 1000) % 60 + 1)
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                if e.code == 418: raise BanError("Binance answered 418 (IP banned): stop and wait") from e
                if e.code == 429: self.sleep(int(e.headers.get("Retry-After", "60"))); continue
                if 400 <= e.code < 500: raise
                self.errors.append(f"{path} {e.code}")
            except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError) as e:
                self.errors.append(f"{path} {type(e).__name__}")
            self.sleep(min(60, 2 ** k))
        raise ConnectionError(f"{path}: no answer after {self.retries} tries")

    def server_time_ms(self):
        return int(self.get(FAPI, "/fapi/v1/time")["serverTime"])

    def exchange(self):
        if self._info is None: self._info = self.get(FAPI, "/fapi/v1/exchangeInfo")
        return self._info

    def perpetuals(self):
        return sorted(s["symbol"] for s in self.exchange()["symbols"] if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING")

    def trading(self, symbols):
        return set(symbols) & set(self.perpetuals())

    def _klines(self, base, path, symbol, start_open, end_open):
        rows = []; s = start_open
        while s <= end_open:
            n = int(min(1000, (end_open - s) // H + 1))
            got = self.get(base, path, symbol=symbol, interval="1h", startTime=int(s), endTime=int(end_open + H - 1), limit=n)
            if not got: break
            rows += got; s = int(got[-1][0]) + H
            if len(got) < n: break
        closed_by = (self.clock() // H) * H
        return [r for r in rows if int(r[0]) + H <= closed_by]          # only bars closed by now

    def bars(self, symbol, start_open_ms, end_open_ms, base=FAPI, path="/fapi/v1/klines"):
        rows = self._klines(base, path, symbol, start_open_ms, end_open_ms)
        a = np.array([[float(x) for x in (r[0], r[1], r[2], r[3], r[4], r[7])] for r in rows]) if rows else np.zeros((0, 6))
        return dict(t=a[:, 0].astype("int64"), o=a[:, 1], h=a[:, 2], l=a[:, 3], c=a[:, 4], qv=a[:, 5])

    def market(self, end_open_ms, hours):
        """Whole-market matrix from the rolling cache, topped up to end_open_ms. Contracts that stopped trading stay with NaN for new hours."""
        if end_open_ms + H > (self.clock() // H) * H: raise ValueError("asked for a bar that has not closed yet")
        f = self.cache / "market.npz"; t = end_open_ms - (hours - 1) * H + np.arange(hours) * H
        old = dict(np.load(f, allow_pickle=False)) if f.exists() else None
        names = sorted(set(self.perpetuals()) | (set(old["names"].tolist()) if old is not None else set()))
        M = {k: np.full((len(names), hours), np.nan) for k in ("o", "h", "l", "c", "qv")}
        have = {}
        if old is not None:
            ot = old["t"]; idx = {n: i for i, n in enumerate(old["names"].tolist())}; cols = np.searchsorted(ot, t); ok = (cols < len(ot)) & (ot[np.minimum(cols, len(ot) - 1)] == t)
            for r, n in enumerate(names):
                if n in idx:
                    for k in M: M[k][r, ok] = old[k][idx[n], cols[ok]]
                    fin = np.nonzero(np.isfinite(M["c"][r]))[0]; have[n] = t[fin[-1]] if len(fin) else None
        live = set(self.perpetuals()); todo = []
        for r, n in enumerate(names):
            start = (have.get(n) or t[0] - H) + H
            if n in live and start <= end_open_ms: todo.append((r, n, max(start, t[0])))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=self.workers) as pool:          # about 500 small requests: parallel, well under the weight limit
            got = list(pool.map(lambda x: (x[0], self.bars(x[1], x[2], end_open_ms)), todo))
        for r, b in got:
            cols = ((b["t"] - t[0]) // H).astype(int); ok = (cols >= 0) & (cols < hours)
            for k in M: M[k][r, cols[ok]] = b[k][ok]
        self.cache.mkdir(parents=True, exist_ok=True); tmp = self.cache / "market.tmp.npz"
        np.savez_compressed(tmp, names=np.array(names), t=t, **M); tmp.replace(f)     # lossless; prices stay float64
        return dict(names=names, t=t, **M)

    def funding(self, symbol, start_ms, end_ms):
        got = self.get(FAPI, "/fapi/v1/fundingRate", symbol=symbol, startTime=int(start_ms) + 1, endTime=int(min(end_ms, self.clock())), limit=1000)
        t = np.array([int(x["fundingTime"]) for x in got], "int64"); r = np.array([float(x["fundingRate"]) for x in got]); return t, r

    def spot_close(self, symbol, t):
        base, mult = symbol[:-4], 1
        for p, m_ in (("1000000", 1e6), ("1000", 1e3)):
            if base.startswith(p): base, mult = base[len(p):], m_; break
        try:
            b = self.bars(base + "USDT", int(t[0]), int(t[-1]), base=SPOT, path="/api/v3/klines")
        except urllib.error.HTTPError:
            return None                                                 # no Spot pair
        if not len(b["t"]): return None
        out = np.full(len(t), np.nan); cols = ((b["t"] - t[0]) // H).astype(int); ok = (cols >= 0) & (cols < len(t)); out[cols[ok]] = b["c"][ok] * mult; return out

    def spread(self, symbols):
        book = {x["symbol"]: x for x in self.get(FAPI, "/fapi/v1/ticker/bookTicker")}; out = {}
        for s in symbols:
            b = book.get(s)
            if b and float(b["bidPrice"]) > 0: out[s] = (float(b["askPrice"]) - float(b["bidPrice"])) / ((float(b["askPrice"]) + float(b["bidPrice"])) / 2)
        return out
