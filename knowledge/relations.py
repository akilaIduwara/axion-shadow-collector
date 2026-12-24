"""Confirmation relationship graph. Every edge is a HYPOTHESIS until a test measures it; no edge carries a weight, and related signals are never
counted as independent proof. Kinds: shares (built from the same information), overlaps (strongly correlated by construction), complements
(different information that may add up), conflicts (usually point different ways)."""
EDGES = [
    ("SMC-008", "SMC-009", "shares", "BOS and CHoCH both close beyond the last confirmed swing; only the trend before differs"),
    ("SMC-009", "SMC-010", "shares", "MSS is a CHoCH with a displacement candle"),
    ("SMC-010", "SMC-029", "shares", "MSS requires displacement"),
    ("SMC-016", "SMC-029", "overlaps", "a three-candle gap usually comes from a displacement candle"),
    ("SMC-025", "SMC-009", "complements", "a sweep of liquidity followed by a change of character is the usual reversal story"),
    ("SMC-023", "SMC-025", "complements", "equal highs/lows are where sweeps are expected"),
    ("SMC-036", "SMC-001", "shares", "structure labels are made of swing points"),
    ("SMC-001", "SMC-008", "shares", "BOS uses the structure labels"),
    ("IND-007", "IND-008", "overlaps", "Stochastic RSI is computed from RSI"),
    ("IND-002", "IND-009", "overlaps", "MACD is the difference of two EMAs"),
    ("IND-012", "IND-037", "shares", "the volatility regime is ranked ATR"),
    ("IND-013", "IND-014", "overlaps", "Bollinger and Keltner both measure distance from an average in volatility units"),
    ("IND-005", "IND-006", "shares", "anchored and rolling VWAP use the same volume-weighted price"),
    ("IND-035", "VOF-001", "shares", "relative volume and volume spikes are the same measurement"),
    ("VOF-004", "VOF-005", "shares", "CVD is the running sum of volume delta"),
    ("ICT-001", "SMC-001", "shares", "ICT market structure is the SMC structure"),
    ("ICT-024", "SMC-025", "shares", "Turtle Soup is a failed breakout below a range low, i.e. a sweep"),
    ("ICT-007", "IND-031", "shares", "OTE is a Fibonacci retracement zone (62 to 79%)"),
    ("MKT-013", "MKT-011", "complements", "market-wide panic and crash recovery: the live crash rule"),
    ("DER-003", "DER-013", "complements", "funding extremes and squeezes"),
    ("NFM-002", "DER-009", "complements", "delistings and liquidation cascades (no liquidation history)"),
    ("IND-016", "IND-002", "overlaps", "Ichimoku lines are moving midpoints, like averages"),
    ("PA-005", "IND-015", "shares", "a breakout of N bars is a Donchian channel break"),
    ("SMC-025", "PA-007", "shares", "a sweep that closes back inside is a false breakout"),
    ("IND-007", "IND-019", "overlaps", "RSI and CCI are both bounded momentum oscillators"),
]
KINDS = ("shares", "overlaps", "complements", "conflicts")


def graph():
    return [dict(a=a, b=b, kind=k, why=w, status="HYPOTHESIS", measured=None) for a, b, k, w in EDGES]
