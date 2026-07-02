"""Synthetic kline builders for tests."""

from __future__ import annotations

import math
from pumpwatch.exchanges.base import Kline, OrderBook


def make_klines(
    prices:  list[float],
    volumes: list[float] | None = None,
    taker_buy_frac: float = 0.5,
) -> list[Kline]:
    """Build minimal Kline objects from a price list."""
    if volumes is None:
        volumes = [1_000_000.0] * len(prices)
    klines = []
    for i, (p, v) in enumerate(zip(prices, volumes)):
        wicks = p * 0.005  # small wick
        klines.append(Kline(
            open_time       = i * 300_000,
            open            = p,
            high            = p + wicks,
            low             = p - wicks,
            close           = p,
            volume          = v / p,
            quote_volume    = float(v),
            taker_buy_base  = (v / p) * taker_buy_frac,
            taker_buy_quote = v * taker_buy_frac,
        ))
    return klines


def flat_klines(base: float = 100.0, n: int = 60, vol: float = 1_000_000.0) -> list[Kline]:
    return make_klines([base] * n, [vol] * n)


def pump_klines(base: float = 100.0, n: int = 60, gain_pct: float = 20.0,
                pump_start: int = 48, vol_spike: float = 5.0) -> list[Kline]:
    """Prices flat until pump_start, then linearly pumped. Volume spikes."""
    prices  = [base] * n
    volumes = [1_000_000.0] * n
    peak    = base * (1 + gain_pct / 100)
    for i in range(pump_start, n):
        frac     = (i - pump_start) / max(1, n - pump_start)
        prices[i]  = base + frac * (peak - base)
        volumes[i] = 1_000_000.0 * vol_spike
    return make_klines(prices, volumes)


def reversal_klines(base: float = 100.0, n: int = 60,
                    pump_pct: float = 20.0, retrace_pct: float = 60.0) -> list[Kline]:
    """Pump to peak at midpoint, then retrace most of the way."""
    mid   = n // 2
    peak  = base * (1 + pump_pct / 100)
    floor = peak - (peak - base) * retrace_pct / 100
    prices, vols = [], []
    for i in range(n):
        if i < mid:
            frac = i / mid
            prices.append(base + frac * (peak - base))
            vols.append(5_000_000.0)
        else:
            frac = (i - mid) / (n - mid)
            prices.append(peak - frac * (peak - floor))
            vols.append(2_000_000.0)
    return make_klines(prices, vols, taker_buy_frac=0.3)


def rejection_klines(base: float = 100.0, n: int = 60) -> list[Kline]:
    """Candles with large upper wicks (shooting stars)."""
    klines = flat_klines(base, n)
    # Replace last 5 with shooting stars
    for i in range(n - 5, n):
        k = klines[i]
        klines[i] = Kline(
            open_time=k.open_time, open=base, high=base * 1.04,
            low=base * 0.999, close=base * 1.001,
            volume=k.volume, quote_volume=k.quote_volume,
            taker_buy_base=k.taker_buy_base, taker_buy_quote=k.taker_buy_quote,
        )
    return klines


def orderbook_stacked_asks(base: float = 100.0) -> OrderBook:
    bids = [(base - i * 0.1, 1.0) for i in range(10)]
    asks = [(base + i * 0.1, 50.0) for i in range(10)]  # thick asks
    return OrderBook(bids=bids, asks=asks)


def orderbook_thin_asks(base: float = 100.0) -> OrderBook:
    bids = [(base - i * 0.1, 10.0) for i in range(10)]
    asks = [(base + i * 0.1, 0.1) for i in range(10)]   # thin asks
    return OrderBook(bids=bids, asks=asks)
