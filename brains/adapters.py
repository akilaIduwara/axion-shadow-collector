"""Futures-only data availability for the standalone shadow collector. The development repository's adapters (Spot, Alpha and the local
data loaders) are not part of this public bundle; the collector reads live data through forward.binance and uses only this table."""

AVAILABILITY = {
    "Futures": dict(ohlcv=("AVAILABLE", "research/data/futures_*.npy, hourly last prices, 2023-07 onwards"), funding=("PARTIAL", "funding.parquet, settled rates 2023-07 onwards"),
                    spot_price=("PARTIAL", "the Spot matrix, for contracts that also trade on Spot"), mark_price=("UNAVAILABLE", "not stored; last price used and flagged"),
                    index_price=("UNAVAILABLE", "not stored"), open_interest=("UNAVAILABLE", "Binance metrics archive not downloaded (needs approval, docs/PHASE3_DATA.md)"),
                    liquidations=("UNAVAILABLE", "no free history"), long_short=("UNAVAILABLE", "metrics archive not downloaded"),
                    margin_tiers=("UNAVAILABLE", "exchange leverage brackets not stored; a flat maintenance margin is assumed and flagged"), orderbook=("UNAVAILABLE", "no free history")),
}
CUBE = dict(Futures="futures")
