"""Every technique of the owner's Final All-in-One Master Command (Part 3) and the Phase 2 command, 25 December 2026, as data.
One line per technique: (name, subcategory, required data, research rule in research/method_rules.py that already implements it or None).
Nothing here says that a technique works. Statuses are derived in registry.py from what really exists: a detector, tests, data, results."""

# required data codes -> what is on this machine (Phase 3 report: docs/PHASE3_DATA.md)
DATA = {
    "ohlcv": ("AVAILABLE", "hourly OHLCV, Spot and Futures 2020-01 to 2026-11, Alpha 2025-04 on, delisted coins included (research/data, checked against the live API)"),
    "taker": ("AVAILABLE", "taker buy volume inside the same klines"),
    "sessions": ("AVAILABLE", "OHLCV plus the UTC clock"),
    "multi": ("AVAILABLE", "OHLCV of many coins at the same hour (breadth, BTC, dispersion)"),
    "funding": ("PARTIAL", "funding payments of Futures since 2023-07 only (research/data/funding.parquet)"),
    "oi": ("BLOCKED", "open interest history: Binance metrics archive exists, not downloaded (needs approval)"),
    "longshort": ("BLOCKED", "long/short ratios: Binance metrics archive, not downloaded"),
    "liquidations": ("BLOCKED", "no free history of liquidations"),
    "orderbook": ("BLOCKED", "no free order-book history; the live system sees snapshots only"),
    "trades": ("BLOCKED", "trade-by-trade history not downloaded (large)"),
    "onchain": ("BLOCKED", "no on-chain source connected"),
    "news": ("PARTIAL", "Binance notices since 2020 (research/data/announcements.json) and a news wire history; other outlets live only"),
    "macro": ("PARTIAL", "release calendars (BLS, BEA, FOMC) read live; no tested history of surprises"),
    "fundamental": ("BLOCKED", "no fundamental data source"),
}
MARKETS = ("Spot", "Futures", "Alpha")

C = {}
C["SMC"] = [
    ("Market structure", "structure", "ohlcv", None), ("Internal market structure", "structure", "ohlcv", None), ("External market structure", "structure", "ohlcv", None),
    ("Higher highs", "structure", "ohlcv", None), ("Higher lows", "structure", "ohlcv", None), ("Lower highs", "structure", "ohlcv", None), ("Lower lows", "structure", "ohlcv", None),
    ("Break of Structure (BOS)", "structure", "ohlcv", "Break of structure (BOS)"), ("Change of Character (CHoCH)", "structure", "ohlcv", "Change of character (CHoCH)"),
    ("Market Structure Shift (MSS)", "structure", "ohlcv", "Market structure shift with displacement"), ("Bullish order blocks", "blocks", "ohlcv", "Order block, first return"),
    ("Bearish order blocks", "blocks", "ohlcv", "Order block, first return"), ("Breaker blocks", "blocks", "ohlcv", "Breaker block"), ("Mitigation blocks", "blocks", "ohlcv", None),
    ("Rejection blocks", "blocks", "ohlcv", None), ("Fair Value Gaps (FVG)", "imbalance", "ohlcv", "Fair value gap, first return"), ("Inverse Fair Value Gaps", "imbalance", "ohlcv", "Inversion fair value gap"),
    ("Balanced Price Ranges (BPR)", "imbalance", "ohlcv", None), ("Imbalances", "imbalance", "ohlcv", None), ("Liquidity pools", "liquidity", "ohlcv", None),
    ("Buy-side liquidity", "liquidity", "ohlcv", None), ("Sell-side liquidity", "liquidity", "ohlcv", None), ("Equal highs", "liquidity", "ohlcv", "Equal lows swept (EQL / EQH)"),
    ("Equal lows", "liquidity", "ohlcv", "Equal lows swept (EQL / EQH)"), ("Liquidity sweeps", "liquidity", "ohlcv", "Liquidity sweep / stop hunt"), ("Liquidity grabs", "liquidity", "ohlcv", "Liquidity sweep / stop hunt"),
    ("Stop-hunt hypotheses", "liquidity", "ohlcv", "Liquidity sweep / stop hunt"), ("Inducement", "liquidity", "ohlcv", None), ("Displacement", "momentum", "ohlcv", None),
    ("Premium zones", "zones", "ohlcv", "Premium and discount"), ("Discount zones", "zones", "ohlcv", "Premium and discount"), ("Equilibrium", "zones", "ohlcv", None),
    ("Supply zones", "zones", "ohlcv", "Supply and demand zone, fresh"), ("Demand zones", "zones", "ohlcv", "Supply and demand zone, fresh"), ("Multi-timeframe structure", "structure", "ohlcv", None),
    ("Swing-point identification", "structure", "ohlcv", None), ("Structure-based invalidation", "risk", "ohlcv", None), ("Liquidity-based targets", "risk", "ohlcv", None),
    ("Failed structural breakouts", "structure", "ohlcv", None), ("Institutional order-flow hypotheses", "hypothesis", "trades", None)]
C["ICT"] = [
    ("ICT market structure", "structure", "ohlcv", "Break of structure (BOS)"), ("ICT Market Structure Shift", "structure", "ohlcv", "Market structure shift with displacement"),
    ("Liquidity raids", "liquidity", "ohlcv", "Liquidity sweep / stop hunt"), ("Judas Swing", "sessions", "sessions", "London sweep of the Asian range (Judas swing)"),
    ("Power of Three", "sessions", "sessions", "Power of three (back above the day's open)"), ("Accumulation-Manipulation-Distribution (AMD)", "sessions", "sessions", "Power of three (back above the day's open)"),
    ("Optimal Trade Entry (OTE)", "entries", "ohlcv", "Optimal trade entry (62 to 79%)"), ("Fibonacci retracement zones", "entries", "ohlcv", "Fibonacci 61.8%"),
    ("ICT Kill Zones", "sessions", "sessions", "Kill zone displacement"), ("Asian session range", "sessions", "sessions", "London breakout of the Asian range"),
    ("London session behavior", "sessions", "sessions", "London breakout of the Asian range"), ("New York session behavior", "sessions", "sessions", "New York reversal"),
    ("Previous day high", "levels", "sessions", "Breakout of the day before"), ("Previous day low", "levels", "sessions", "Low of the day before swept"), ("Previous week high", "levels", "sessions", None),
    ("Previous week low", "levels", "sessions", None), ("Daily bias", "bias", "sessions", None), ("Weekly bias", "bias", "sessions", None),
    ("Consequent encroachment", "imbalance", "ohlcv", "Consequent encroachment (middle of the gap)"), ("Opening gaps", "gaps", "sessions", None), ("New Day Opening Gap (NDOG)", "gaps", "sessions", None),
    ("New Week Opening Gap (NWOG)", "gaps", "sessions", None), ("Silver Bullet", "sessions", "sessions", "Silver bullet hour (gap at 10 to 11 New York)"), ("Turtle Soup", "liquidity", "ohlcv", "Turtle soup (failed 20-bar breakdown)"),
    ("SMT divergence", "intermarket", "multi", "SMT divergence with Bitcoin"), ("Time-and-price alignment", "sessions", "sessions", None), ("Liquidity delivery models", "hypothesis", "ohlcv", None),
    ("Fair Value Gap entries", "entries", "ohlcv", "Fair value gap, first return"), ("Breaker entries", "entries", "ohlcv", "Breaker block"), ("Order-block entries", "entries", "ohlcv", "Order block, first return"),
    ("Session liquidity sweeps", "sessions", "sessions", "London sweep of the Asian range (Judas swing)"), ("Premium/discount arrays", "zones", "ohlcv", "Premium and discount"), ("Dealing ranges", "zones", "ohlcv", None),
    ("Displacement confirmation", "momentum", "ohlcv", "Kill zone displacement"), ("ICT-style reversal models", "models", "ohlcv", "ICT 2022 model (sweep, shift, gap)"), ("ICT-style continuation models", "models", "ohlcv", "ICT unicorn (breaker and gap)")]
C["Price action"] = [
    ("Support and resistance", "levels", "ohlcv", "Support / resistance, third touch"), ("Dynamic support and resistance", "levels", "ohlcv", "Pullback to the average in a trend"), ("Trendlines", "lines", "ohlcv", "Trendline bounce"),
    ("Channels", "lines", "ohlcv", "Channel, lower edge"), ("Breakouts", "breakouts", "ohlcv", "Breakout of 20 bars (Donchian, turtle)"), ("Breakout retests", "breakouts", "ohlcv", "Breakout and retest"),
    ("False breakouts", "breakouts", "ohlcv", "Turtle soup (failed 20-bar breakdown)"), ("Pullbacks", "trend", "ohlcv", "Pullback to the average in a trend"), ("Reversals", "trend", "ohlcv", None),
    ("Continuation patterns", "patterns", "ohlcv", "Bull / bear flag, pennant"), ("Double tops", "patterns", "ohlcv", "Double bottom / top"), ("Double bottoms", "patterns", "ohlcv", "Double bottom / top"),
    ("Triple tops", "patterns", "ohlcv", "Triple bottom / top"), ("Triple bottoms", "patterns", "ohlcv", "Triple bottom / top"), ("Head and shoulders", "patterns", "ohlcv", "Head and shoulders"),
    ("Inverse head and shoulders", "patterns", "ohlcv", "Head and shoulders"), ("Ascending triangles", "patterns", "ohlcv", "Ascending / descending triangle"), ("Descending triangles", "patterns", "ohlcv", "Ascending / descending triangle"),
    ("Symmetrical triangles", "patterns", "ohlcv", "Symmetrical triangle"), ("Flags", "patterns", "ohlcv", "Bull / bear flag, pennant"), ("Pennants", "patterns", "ohlcv", "Bull / bear flag, pennant"),
    ("Rising wedges", "patterns", "ohlcv", "Wedge"), ("Falling wedges", "patterns", "ohlcv", "Wedge"), ("Rectangles", "patterns", "ohlcv", "Rectangle"), ("Cup and handle", "patterns", "ohlcv", "Cup and handle"),
    ("Candlestick patterns", "candles", "ohlcv", "Engulfing"), ("Engulfing candles", "candles", "ohlcv", "Engulfing"), ("Pin bars", "candles", "ohlcv", "Pin bar"), ("Doji", "candles", "ohlcv", "Doji"),
    ("Hammer", "candles", "ohlcv", "Hammer / hanging man"), ("Shooting star", "candles", "ohlcv", "Inverted hammer / shooting star"), ("Morning star", "candles", "ohlcv", "Morning / evening star"),
    ("Evening star", "candles", "ohlcv", "Morning / evening star"), ("Inside bars", "candles", "ohlcv", "Inside bar / mother bar"), ("Outside bars", "candles", "ohlcv", "Outside bar"),
    ("Multi-candle confirmation", "candles", "ohlcv", "Three inside"), ("Price compression", "volatility", "ohlcv", "NR7"), ("Volatility expansion", "volatility", "ohlcv", "ATR breakout"),
    ("Failed breakdowns", "breakouts", "ohlcv", "Turtle soup (failed 20-bar breakdown)"), ("Failed breakouts (upside)", "breakouts", "ohlcv", "Turtle soup (failed 20-bar breakdown)")]
C["Indicators"] = [
    ("SMA", "averages", "ohlcv", "Golden / death cross (50, 200)"), ("EMA", "averages", "ohlcv", "Average crossover (12, 26)"), ("WMA", "averages", "ohlcv", None), ("HMA", "averages", "ohlcv", None),
    ("VWAP", "volume", "ohlcv", "VWAP cross"), ("Anchored VWAP", "volume", "ohlcv", "Anchored VWAP bounce"), ("RSI", "oscillators", "ohlcv", "RSI back above 30"), ("Stochastic RSI", "oscillators", "ohlcv", "Stochastic RSI"),
    ("MACD", "averages", "ohlcv", "MACD signal cross"), ("ADX", "trend", "ohlcv", "ADX above 25, rising trend"), ("DMI", "trend", "ohlcv", "DMI cross"), ("ATR", "volatility", "ohlcv", "ATR breakout"),
    ("Bollinger Bands", "volatility", "ohlcv", "Bollinger: back inside"), ("Keltner Channels", "volatility", "ohlcv", "Keltner breakout"), ("Donchian Channels", "breakouts", "ohlcv", "Breakout of 20 bars (Donchian, turtle)"),
    ("Ichimoku Cloud", "trend", "ohlcv", "Ichimoku cloud breakout"), ("Supertrend", "trend", "ohlcv", "Supertrend"), ("Parabolic SAR", "trend", "ohlcv", "Parabolic SAR"), ("CCI", "oscillators", "ohlcv", "CCI"),
    ("Williams %R", "oscillators", "ohlcv", "Williams %R"), ("Rate of Change", "momentum", "ohlcv", "Rate of change"), ("Momentum", "momentum", "ohlcv", "Time series momentum (30)"), ("OBV", "volume", "ohlcv", "On balance volume breakout"),
    ("MFI", "volume", "ohlcv", "Money flow index"), ("Chaikin Money Flow", "volume", "ohlcv", "Chaikin money flow"), ("Accumulation/Distribution", "volume", "ohlcv", "Accumulation / distribution line"),
    ("Volume Profile", "volume", "ohlcv", "Volume profile: back into the value area"), ("Point of Control", "volume", "ohlcv", "Volume profile: point of control"), ("Value Area High", "volume", "ohlcv", "Volume profile: back into the value area"),
    ("Value Area Low", "volume", "ohlcv", "Volume profile: back into the value area"), ("Fibonacci retracements", "levels", "ohlcv", "Fibonacci 61.8%"), ("Fibonacci extensions", "levels", "ohlcv", "Fibonacci extension 161.8%"),
    ("Pivot points", "levels", "sessions", "Pivot points S1"), ("Relative strength", "relative", "multi", "Relative strength against Bitcoin"), ("Relative volume", "volume", "ohlcv", "Momentum ignition / unusual volume"),
    ("Market breadth", "breadth", "multi", None), ("Volatility indicators", "volatility", "ohlcv", None), ("Trend-strength indicators", "trend", "ohlcv", "ADX above 25, rising trend")]
C["Wyckoff"] = [
    ("Wyckoff accumulation", "phases", "ohlcv", "Wyckoff spring / upthrust"), ("Wyckoff distribution", "phases", "ohlcv", "Wyckoff spring / upthrust"), ("Reaccumulation", "phases", "ohlcv", None), ("Redistribution", "phases", "ohlcv", None),
    ("Springs", "events", "ohlcv", "Wyckoff spring / upthrust"), ("Upthrusts", "events", "ohlcv", "Wyckoff spring / upthrust"), ("Selling climax", "events", "ohlcv", "Wyckoff selling climax and secondary test"),
    ("Buying climax", "events", "ohlcv", None), ("Sign of Strength (SOS)", "events", "ohlcv", "Wyckoff sign of strength"), ("Sign of Weakness (SOW)", "events", "ohlcv", "Wyckoff sign of strength"),
    ("Last Point of Support (LPS)", "events", "ohlcv", None), ("Last Point of Supply (LPSY)", "events", "ohlcv", None), ("Automatic Rally (AR)", "events", "ohlcv", None),
    ("Secondary Test (ST)", "events", "ohlcv", "Wyckoff selling climax and secondary test"), ("Trading Range", "phases", "ohlcv", "Rectangle"), ("Wyckoff phases A-E", "phases", "ohlcv", None),
    ("Volume-spread relationships (VSA)", "volume", "ohlcv", "Stopping volume (VSA)"), ("Composite operator hypotheses", "hypothesis", "trades", None)]
C["Elliott and harmonics"] = [
    ("Elliott Wave impulse", "elliott", "ohlcv", "Elliott: start of wave 3"), ("Corrective waves", "elliott", "ohlcv", "Elliott: end of an ABC correction"), ("ABC corrections", "elliott", "ohlcv", "Elliott: end of an ABC correction"),
    ("Wave extensions", "elliott", "ohlcv", "Elliott: wave 5"), ("Wave alternation", "elliott", "ohlcv", None), ("Fibonacci wave relationships", "elliott", "ohlcv", "Fibonacci extension 161.8%"),
    ("Gartley", "harmonics", "ohlcv", "Gartley"), ("Bat", "harmonics", "ohlcv", "Bat"), ("Butterfly", "harmonics", "ohlcv", "Butterfly"), ("Crab", "harmonics", "ohlcv", "Crab"), ("Deep Crab", "harmonics", "ohlcv", "Deep crab"),
    ("Cypher", "harmonics", "ohlcv", "Cypher"), ("Shark", "harmonics", "ohlcv", "Shark"), ("AB=CD", "harmonics", "ohlcv", "AB=CD"), ("Harmonic completion zones", "harmonics", "ohlcv", "Gartley")]
C["Volume and order flow"] = [
    ("Volume spikes", "volume", "ohlcv", "Momentum ignition / unusual volume"), ("Volume exhaustion", "volume", "ohlcv", "Wyckoff effort without result"), ("Relative volume (flow)", "volume", "ohlcv", "Momentum ignition / unusual volume"),
    ("Volume Delta", "delta", "taker", "Taker delta"), ("Cumulative Volume Delta", "delta", "taker", "CVD breakout"), ("Bid/ask imbalance", "book", "orderbook", None), ("Order book imbalance", "book", "orderbook", None),
    ("Market depth", "book", "orderbook", None), ("Bid/ask spread", "book", "orderbook", None), ("Aggressive buying", "delta", "taker", "Taker delta"), ("Aggressive selling", "delta", "taker", "Taker delta"),
    ("Trade-flow imbalance", "trades", "trades", None), ("Absorption hypotheses", "delta", "taker", "Absorption"), ("Liquidity walls", "book", "orderbook", None), ("Spoofing-risk indicators", "book", "orderbook", None),
    ("Slippage", "execution", "orderbook", None), ("Market impact", "execution", "orderbook", None), ("Order book resilience", "book", "orderbook", None), ("Liquidity gaps", "book", "orderbook", None),
    ("Liquidity vacuums", "book", "orderbook", None), ("Volume-price divergence", "volume", "ohlcv", "On balance volume breakout"), ("VWAP deviation", "volume", "ohlcv", "VWAP bands, back inside"),
    ("Order-flow divergence", "delta", "taker", "Delta (CVD) divergence")]
C["Derivatives"] = [
    ("Open interest", "oi", "oi", None), ("Open interest changes", "oi", "oi", None), ("Funding rates", "funding", "funding", None), ("Funding extremes", "funding", "funding", None),
    ("Perpetual basis", "basis", "ohlcv", None), ("Futures premium", "basis", "ohlcv", None), ("Futures discount", "basis", "ohlcv", None), ("Long/short ratios", "positioning", "longshort", None),
    ("Liquidation clusters", "liquidations", "liquidations", None), ("Liquidation cascades", "liquidations", "liquidations", None), ("Leverage crowding", "positioning", "oi", None), ("Margin pressure", "positioning", "oi", None),
    ("Short squeezes", "squeezes", "funding", None), ("Long squeezes", "squeezes", "funding", None), ("Basis divergence", "basis", "ohlcv", None), ("Futures/Spot divergence", "basis", "ohlcv", None),
    ("Liquidation distance", "risk", "ohlcv", None), ("Contract liquidity", "liquidity", "ohlcv", None), ("Mark price", "prices", "ohlcv", None), ("Index price", "prices", "ohlcv", None),
    ("Maintenance margin", "risk", "ohlcv", None), ("Leverage risk", "risk", "ohlcv", None), ("Funding-adjusted expectancy", "risk", "funding", None)]
C["Market-wide"] = [
    ("BTC trend", "leaders", "multi", None), ("ETH trend", "leaders", "multi", None), ("BTC dominance", "dominance", "multi", None), ("Stablecoin dominance", "dominance", "multi", None),
    ("Altcoin breadth", "breadth", "multi", None), ("Sector rotation", "rotation", "multi", None), ("Market correlation", "correlation", "multi", None), ("Market dispersion", "correlation", "multi", None),
    ("Volatility regimes", "regimes", "multi", None), ("Risk-on/risk-off", "regimes", "multi", None), ("Crash recovery", "regimes", "multi", None), ("Momentum continuation", "regimes", "multi", None),
    ("Market-wide panic", "regimes", "multi", None), ("Liquidity contraction", "liquidity", "multi", None), ("Relative strength (market)", "relative", "multi", "Relative strength against Bitcoin"),
    ("Cross-market confirmation", "intermarket", "multi", "SMT divergence with Bitcoin"), ("Market leadership", "leaders", "multi", "Bitcoin leads"), ("Market participation", "breadth", "multi", None), ("Breadth thrusts", "breadth", "multi", None)]
C["Quantitative"] = [
    ("Time-series momentum", "momentum", "ohlcv", "Time series momentum (90)"), ("Cross-sectional momentum", "momentum", "multi", None), ("Mean reversion", "reversion", "ohlcv", "Z-score below -3"),
    ("Statistical arbitrage", "relative", "multi", "Pairs / residual against Bitcoin"), ("Pairs trading", "relative", "multi", "Pairs / residual against Bitcoin"), ("Cointegration", "relative", "multi", None),
    ("Volatility breakout", "volatility", "ohlcv", "Volatility breakout (Larry Williams)"), ("Volatility compression", "volatility", "ohlcv", "Bollinger squeeze breakout"), ("Trend following", "trend", "ohlcv", "Breakout of 55 bars (turtle 2)"),
    ("Regime switching", "regimes", "multi", None), ("Relative value", "relative", "multi", None), ("Cross-asset correlation", "correlation", "multi", None), ("Seasonality", "calendar", "sessions", None),
    ("Event studies", "events", "news", None), ("Anomaly detection", "anomalies", "ohlcv", None), ("Conditional return distributions", "statistics", "ohlcv", None), ("Probability calibration", "statistics", "ohlcv", None),
    ("Risk-adjusted expectancy", "statistics", "ohlcv", None), ("Portfolio optimization", "portfolio", "multi", None)]
C["On-chain"] = [
    ("Exchange inflows", "flows", "onchain", None), ("Exchange outflows", "flows", "onchain", None), ("Whale transactions", "flows", "onchain", None), ("Active addresses", "activity", "onchain", None),
    ("Transaction volume", "activity", "onchain", None), ("Stablecoin flows", "flows", "onchain", None), ("Token unlocks", "supply", "onchain", None), ("Supply concentration", "supply", "onchain", None),
    ("Holder distribution", "supply", "onchain", None), ("Network activity", "activity", "onchain", None), ("Exchange reserves", "flows", "onchain", None), ("Large wallet concentration", "supply", "onchain", None),
    ("Token supply changes", "supply", "onchain", None)]
C["News, fundamental and macro"] = [
    ("Binance listings", "exchange", "news", None), ("Binance delistings", "exchange", "news", None), ("Regulatory announcements", "regulation", "news", None), ("Exchange incidents", "incidents", "news", None),
    ("Security breaches", "incidents", "news", None), ("Exploits", "incidents", "news", None), ("Token unlock schedules", "supply", "news", None), ("Protocol upgrades", "projects", "news", None),
    ("ETF developments", "macro", "news", None), ("Interest rate decisions", "macro", "macro", None), ("CPI", "macro", "macro", None), ("PPI", "macro", "macro", None), ("Employment data", "macro", "macro", None),
    ("Central bank communications", "macro", "macro", None), ("Market liquidity events", "macro", "macro", None), ("Project announcements", "projects", "news", None), ("Verified social sentiment", "sentiment", "news", None),
    ("News credibility", "quality", "news", None), ("News novelty", "quality", "news", None), ("Event timing", "quality", "news", None), ("Rumor detection", "quality", "news", None),
    ("Duplicate story detection", "quality", "news", None), ("Price reaction to news", "reaction", "news", None), ("News sentiment divergence", "sentiment", "news", None), ("Fundamental analysis", "fundamental", "fundamental", None)]
