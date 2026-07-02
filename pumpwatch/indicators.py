"""Pure-numpy technical indicators.  All functions operate on plain Python lists
or numpy arrays and return plain Python scalars (float | None)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .exchanges.base import Kline, OrderBook


# ─── primitives ──────────────────────────────────────────────────────────────

def _closes(klines: list[Kline]) -> np.ndarray:
    return np.array([k.close for k in klines], dtype=float)

def _highs(klines: list[Kline]) -> np.ndarray:
    return np.array([k.high for k in klines], dtype=float)

def _lows(klines: list[Kline]) -> np.ndarray:
    return np.array([k.low for k in klines], dtype=float)

def _opens(klines: list[Kline]) -> np.ndarray:
    return np.array([k.open for k in klines], dtype=float)

def _quote_vols(klines: list[Kline]) -> np.ndarray:
    return np.array([k.quote_volume for k in klines], dtype=float)

def _taker_buy_quotes(klines: list[Kline]) -> np.ndarray:
    return np.array([k.taker_buy_quote for k in klines], dtype=float)


# ─── EMA ─────────────────────────────────────────────────────────────────────

def ema(values: Sequence[float], period: int) -> np.ndarray:
    """Exponential moving average.  Returns array same length as input."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    k   = 2.0 / (period + 1)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = arr[i] * k + out[i - 1] * (1 - k)
    return out


# ─── RSI ─────────────────────────────────────────────────────────────────────

def rsi(values: Sequence[float], period: int = 14) -> float | None:
    """Wilder RSI.  Returns the latest value or None if not enough data."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < period + 1:
        return None
    deltas = np.diff(arr)
    gains  = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_g  = gains[:period].mean()
    avg_l  = losses[:period].mean()
    for i in range(period, len(deltas)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
    if avg_l == 0:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


# ─── Volume z-score ───────────────────────────────────────────────────────────

def volume_zscore(klines: list[Kline], lookback: int = 48) -> float | None:
    """Z-score of the most recent candle's quote volume vs prior `lookback`."""
    vols = _quote_vols(klines)
    if len(vols) < lookback + 1:
        return None
    baseline = vols[-(lookback + 1):-1]
    current  = vols[-1]
    mu  = baseline.mean()
    std = baseline.std(ddof=1)
    if std == 0:
        # perfectly flat baseline — fall back to ratio so a real spike is visible
        return float(current / mu - 1.0) * 10.0 if mu > 0 else 0.0
    return float((current - mu) / std)


# ─── Price velocity ───────────────────────────────────────────────────────────

def price_change_pct(klines: list[Kline], bars_back: int) -> float | None:
    """% change of the last close vs `bars_back` candles ago."""
    closes = _closes(klines)
    if len(closes) <= bars_back:
        return None
    old = closes[-(bars_back + 1)]
    new = closes[-1]
    if old == 0:
        return None
    return float((new - old) / old * 100.0)


# ─── EMA overextension ────────────────────────────────────────────────────────

def ema_extension_pct(klines: list[Kline], period: int = 20) -> float | None:
    """How far (%) current close is above the EMA."""
    closes = _closes(klines)
    if len(closes) < period:
        return None
    e = ema(closes, period)
    if e[-1] == 0:
        return None
    return float((closes[-1] - e[-1]) / e[-1] * 100.0)


# ─── Taker buy ratio ─────────────────────────────────────────────────────────

def taker_buy_ratio(klines: list[Kline], lookback: int = 6) -> float | None:
    """Fraction of quote volume driven by taker buys over last `lookback` candles."""
    if len(klines) < lookback:
        return None
    recent = klines[-lookback:]
    total  = sum(k.quote_volume for k in recent)
    buys   = sum(k.taker_buy_quote for k in recent)
    if total == 0:
        return None
    return float(buys / total)


# ─── Upper wick ratio ────────────────────────────────────────────────────────

def upper_wick_ratio(klines: list[Kline], lookback: int = 3) -> float | None:
    """Average (upper wick / full candle range) over last `lookback` candles.
    High values (> 0.5) indicate rejection / shooting star patterns."""
    if len(klines) < lookback:
        return None
    ratios = []
    for k in klines[-lookback:]:
        rng = k.high - k.low
        if rng == 0:
            continue
        upper = k.high - max(k.open, k.close)
        ratios.append(upper / rng)
    if not ratios:
        return None
    return float(np.mean(ratios))


# ─── Volume fade ─────────────────────────────────────────────────────────────

def volume_fade(klines: list[Kline], window: int = 3) -> float | None:
    """Ratio of last `window` candles avg volume to previous `window` candles avg.
    < 1.0 means volume is shrinking (fade); meaningful only when price is still high."""
    vols = _quote_vols(klines)
    if len(vols) < window * 2:
        return None
    recent = vols[-window:].mean()
    prev   = vols[-(window * 2):-window].mean()
    if prev == 0:
        return None
    return float(recent / prev)


# ─── Pump magnitude (1h change approximated from klines) ─────────────────────

def pump_magnitude_pct(klines_5m: list[Kline]) -> float | None:
    """Approximate pump leg magnitude: max high in last 12 candles (1h) vs low
    in the 12 candles before that."""
    if len(klines_5m) < 24:
        return None
    highs = _highs(klines_5m)
    lows  = _lows(klines_5m)
    base  = lows[-24:-12].min()
    peak  = highs[-12:].max()
    if base == 0:
        return None
    return float((peak - base) / base * 100.0)


# ─── Distance from pump high ─────────────────────────────────────────────────

def distance_from_high_pct(klines_5m: list[Kline], lookback: int = 12) -> float | None:
    """How far (%) current close is below the recent pump high."""
    if len(klines_5m) < lookback:
        return None
    highs  = _highs(klines_5m)
    peak   = highs[-lookback:].max()
    cur    = klines_5m[-1].close
    if peak == 0:
        return None
    return float((peak - cur) / peak * 100.0)


# ─── Funding rate (futures only) ─────────────────────────────────────────────

def funding_rate_pct(funding_rate: float | None) -> float:
    """Return funding rate as %, or 0 if unavailable."""
    if funding_rate is None:
        return 0.0
    return float(funding_rate * 100.0)


# ─── OI change ───────────────────────────────────────────────────────────────

def oi_change_pct(oi: float | None, oi_prev: float | None) -> float:
    """% change in open interest.  Positive = crowded longs building."""
    if oi is None or oi_prev is None or oi_prev == 0:
        return 0.0
    return float((oi - oi_prev) / oi_prev * 100.0)


# ─── Order book imbalance (spot only) ────────────────────────────────────────

def book_imbalance(ob: OrderBook | None, depth: int = 10) -> float | None:
    """Bid liquidity / ask liquidity in top `depth` levels.
    > 1 → more bids (bullish pressure); < 1 → stacked asks (ceiling)."""
    if ob is None:
        return None
    bid_vol = sum(p * q for p, q in ob.bids[:depth])
    ask_vol = sum(p * q for p, q in ob.asks[:depth])
    if ask_vol == 0:
        return None
    return float(bid_vol / ask_vol)
