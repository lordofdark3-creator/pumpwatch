"""Pump scoring and dump-probability estimation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from . import indicators as ind
from .exchanges.base import Kline, FundingInfo, OpenInterest, OrderBook

Phase = Literal["EARLY", "CLIMAX", "REVERSING"]


@dataclass
class Features:
    # velocities (%)
    vel_5m:   float | None = None
    vel_15m:  float | None = None
    vel_1h:   float | None = None
    vel_4h:   float | None = None
    # volume
    vol_zscore:   float | None = None
    volume_fade:  float | None = None
    # momentum / overextension
    rsi_5m:       float | None = None
    rsi_15m:      float | None = None
    extension_pct: float | None = None
    # structure
    taker_buy:    float | None = None   # 0-1
    wick_ratio:   float | None = None   # 0-1
    pump_mag:     float | None = None   # %
    dist_from_high: float | None = None # % below pump high
    # futures extras
    funding_rate: float = 0.0           # % (already scaled)
    oi_change:    float = 0.0           # %
    # spot extras
    book_imbalance: float | None = None


@dataclass
class Signal:
    symbol:          str
    price:           float
    market:          str            # "spot" | "futures"
    features:        Features = field(default_factory=Features)
    pump_score:      float = 0.0    # 0-100
    dump_probability: float = 0.0   # 0-100
    phase:           Phase = "EARLY"
    notes:           list[str] = field(default_factory=list)


# ─── Feature extraction ───────────────────────────────────────────────────────

def extract_features(
    klines_5m:  list[Kline],
    klines_15m: list[Kline],
    cfg:        dict,
    funding:    FundingInfo | None = None,
    oi_hist:    list[OpenInterest] | None = None,
    order_book: OrderBook | None = None,
) -> Features:
    ic = cfg.get("indicators", {})
    rsi_p   = ic.get("rsi_period", 14)
    ema_p   = ic.get("ema_period", 20)
    vz_back = ic.get("volume_zscore_lookback", 48)
    tb_back = ic.get("taker_buy_lookback", 6)
    wk_back = ic.get("wick_lookback", 3)
    vf_win  = ic.get("volume_fade_window", 3)

    c5  = [k.close for k in klines_5m]
    c15 = [k.close for k in klines_15m]

    # velocities — 5m=1 bar, 15m=1 bar, 1h=12 5m-bars, 4h=48 5m-bars
    vel_5m  = ind.price_change_pct(klines_5m,  bars_back=1)
    vel_15m = ind.price_change_pct(klines_15m, bars_back=1)
    vel_1h  = ind.price_change_pct(klines_5m,  bars_back=12)
    vel_4h  = ind.price_change_pct(klines_5m,  bars_back=48)

    vol_z   = ind.volume_zscore(klines_5m, lookback=vz_back)
    vfade   = ind.volume_fade(klines_5m, window=vf_win)

    r5      = ind.rsi(c5,  rsi_p)
    r15     = ind.rsi(c15, rsi_p)
    ext     = ind.ema_extension_pct(klines_15m, period=ema_p)
    tbr     = ind.taker_buy_ratio(klines_5m, lookback=tb_back)
    wkr     = ind.upper_wick_ratio(klines_5m, lookback=wk_back)
    pmag    = ind.pump_magnitude_pct(klines_5m)
    dfh     = ind.distance_from_high_pct(klines_5m, lookback=12)

    fr, oic = 0.0, 0.0
    if funding:
        fr = ind.funding_rate_pct(funding.funding_rate)
    if oi_hist:
        oic = ind.oi_change_pct(oi_hist[0].oi, oi_hist[0].oi_prev)

    bi = ind.book_imbalance(order_book) if order_book else None

    return Features(
        vel_5m=vel_5m, vel_15m=vel_15m, vel_1h=vel_1h, vel_4h=vel_4h,
        vol_zscore=vol_z, volume_fade=vfade,
        rsi_5m=r5, rsi_15m=r15,
        extension_pct=ext,
        taker_buy=tbr, wick_ratio=wkr,
        pump_mag=pmag, dist_from_high=dfh,
        funding_rate=fr, oi_change=oic,
        book_imbalance=bi,
    )


# ─── Pump score ───────────────────────────────────────────────────────────────

def compute_pump_score(f: Features, cfg: dict) -> float:
    """Velocity + volume anomaly + overbought → 0-100."""
    pc = cfg.get("pump_score", {})

    def w(key: str, default: float) -> float:
        return float(pc.get(key, default))

    def contrib(val: float | None, scale: float, weight: float) -> float:
        if val is None:
            return 0.0
        return weight * min(1.0, max(0.0, val / scale))

    score = 0.0
    score += contrib(f.vel_5m,      w("vel_5m_scale",  2.0),  w("vel_5m_weight",  15))
    score += contrib(f.vel_15m,     w("vel_15m_scale", 5.0),  w("vel_15m_weight", 20))
    score += contrib(f.vel_1h,      w("vel_1h_scale",  10.0), w("vel_1h_weight",  25))
    score += contrib(f.vel_4h,      w("vel_4h_scale",  20.0), w("vel_4h_weight",  20))
    score += contrib(f.vol_zscore,  w("vol_zscore_scale", 4.0), w("vol_zscore_weight", 20))

    return round(min(100.0, max(0.0, score)), 1)


# ─── Logistic helpers ─────────────────────────────────────────────────────────

def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


# ─── Dump probability ────────────────────────────────────────────────────────

def compute_dump_probability(
    f: Features, pump_score: float, cfg: dict
) -> tuple[float, Phase, list[str]]:
    """Return (dump_probability 0-100, phase, notes)."""
    dc = cfg.get("dump_probability", {})

    def w(key: str, default: float) -> float:
        return float(dc.get(key, default))

    notes: list[str] = []

    # ── RSI overbought contribution ──────────────────────────────────────────
    rsi_5_contrib  = 0.0
    rsi_15_contrib = 0.0
    if f.rsi_5m is not None and f.rsi_5m > 70:
        rsi_5_contrib = w("w_rsi_5m", 0.04) * (f.rsi_5m - 70) / 30.0
    if f.rsi_15m is not None and f.rsi_15m > 70:
        rsi_15_contrib = w("w_rsi_15m", 0.03) * (f.rsi_15m - 70) / 30.0
        if f.rsi_15m > 80:
            notes.append("blow-off RSI")

    # ── EMA overextension ────────────────────────────────────────────────────
    ext_contrib = 0.0
    if f.extension_pct is not None and f.extension_pct > 0:
        ext_contrib = w("w_extension", 0.05) * min(1.0, f.extension_pct / 15.0)
        if f.extension_pct > 8:
            notes.append("overextended vs EMA")

    # ── Rejection wicks ──────────────────────────────────────────────────────
    wick_contrib = 0.0
    if f.wick_ratio is not None and f.wick_ratio > 0.35:
        wick_contrib = w("w_wick_ratio", 0.10) * min(1.0, (f.wick_ratio - 0.35) / 0.40)
        notes.append("rejection wick")

    # ── Volume fade ──────────────────────────────────────────────────────────
    fade_contrib = 0.0
    if f.volume_fade is not None and f.volume_fade < 0.8:
        fade_contrib = w("w_volume_fade", 0.08) * (1.0 - f.volume_fade)
        notes.append("volume fading")

    # ── Weak taker buy (sellers taking control) ───────────────────────────────
    tbuy_contrib = 0.0
    if f.taker_buy is not None and f.taker_buy < 0.45:
        tbuy_contrib = w("w_taker_buy_weak", 0.09) * (0.45 - f.taker_buy) / 0.45

    # ── Positive funding (crowded longs) ─────────────────────────────────────
    fund_contrib = 0.0
    if f.funding_rate > 0.05:
        fund_contrib = w("w_funding", 0.06) * min(1.0, f.funding_rate / 0.3)
        notes.append("crowded longs")

    # ── Pump magnitude ───────────────────────────────────────────────────────
    mag_contrib = 0.0
    if f.pump_mag is not None and f.pump_mag > 5:
        mag_contrib = w("w_pump_magnitude", 0.03) * min(1.0, f.pump_mag / 30.0)

    # ── OI spike ─────────────────────────────────────────────────────────────
    oi_contrib = 0.0
    if f.oi_change > 3:
        oi_contrib = w("w_oi_spike", 0.05) * min(1.0, f.oi_change / 20.0)
        notes.append("OI spike")

    # ── Book imbalance (spot) ─────────────────────────────────────────────────
    book_contrib = 0.0
    if f.book_imbalance is not None and f.book_imbalance < 0.7:
        book_contrib = w("w_book_imbalance", 0.04) * (1.0 - f.book_imbalance)
        notes.append("stacked asks")

    # ── Logistic combination ─────────────────────────────────────────────────
    linear = (
        w("bias", -4.5)
        + rsi_5_contrib  * 10
        + rsi_15_contrib * 10
        + ext_contrib    * 10
        + wick_contrib   * 10
        + fade_contrib   * 10
        + tbuy_contrib   * 10
        + fund_contrib   * 10
        + mag_contrib    * 10
        + oi_contrib     * 10
        + book_contrib   * 10
    )
    raw_prob = _sigmoid(linear)

    # ── Phase detection ───────────────────────────────────────────────────────
    reversing_thresh = w("reversing_retrace_pct", 3.0)
    climax_rsi       = w("climax_rsi_threshold", 75.0)
    climax_ext       = w("climax_extension_threshold", 8.0)
    early_penalty    = w("early_penalty", 0.6)

    rsi_climax = (f.rsi_5m or 0) > climax_rsi or (f.rsi_15m or 0) > climax_rsi
    ext_climax = (f.extension_pct or 0) > climax_ext

    if f.dist_from_high is not None and f.dist_from_high >= reversing_thresh:
        phase: Phase = "REVERSING"
    elif rsi_climax and ext_climax:
        phase = "CLIMAX"
    else:
        phase = "EARLY"

    # penalise when still in early buying frenzy
    if phase == "EARLY":
        raw_prob *= early_penalty
        # strong buyers further suppress estimate
        if f.taker_buy is not None and f.taker_buy > 0.60:
            raw_prob *= 0.7

    dump_prob = round(raw_prob * 100.0, 1)
    return dump_prob, phase, notes
