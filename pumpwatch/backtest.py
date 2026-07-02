"""Backtesting and calibration subcommands.

backtest   — replay historical klines, detect pump signals, measure outcomes.
calibrate  — fit logistic weights on backtest results, write to config.yaml.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .exchanges.base import Exchange, Kline
from .scoring import extract_features, compute_pump_score, compute_dump_probability, Signal

log = logging.getLogger(__name__)

# ─── Kline fetching helpers ───────────────────────────────────────────────────

def _epoch_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def fetch_historical_klines(
    exchange: Exchange,
    symbol:   str,
    interval: str,
    start:    datetime,
    end:      datetime,
    batch:    int = 1000,
) -> list[Kline]:
    """Paginate through historical klines in [start, end)."""
    all_klines: list[Kline] = []
    cursor = _epoch_ms(start)
    end_ms = _epoch_ms(end)

    while cursor < end_ms:
        time.sleep(0.2)
        try:
            chunk = exchange.get_klines_range(symbol, interval, cursor, end_ms, limit=batch)
        except AttributeError:
            # Fall back to generic get_klines if get_klines_range not implemented
            log.warning("Exchange does not support get_klines_range; skipping %s", symbol)
            break
        if not chunk:
            break
        all_klines.extend(chunk)
        cursor = chunk[-1].open_time + 1
        if len(chunk) < batch:
            break

    return all_klines


# ─── Pump detection on a slice ────────────────────────────────────────────────

@dataclass
class BacktestSignal:
    symbol:          str
    ts:              datetime
    pump_score:      float
    dump_probability: float
    phase:           str
    features:        Any
    # outcome fields — filled in after forward-window analysis
    retrace_1h:  float | None = None  # max retrace % of pump leg in 1h
    retrace_4h:  float | None = None
    retrace_12h: float | None = None
    outcome:     bool | None = None   # True if retraced ≥ target %


def detect_pumps_in_history(
    klines_5m:  list[Kline],
    klines_15m: list[Kline],
    cfg:        dict,
    symbol:     str,
    min_pump_score: float = 50.0,
) -> list[BacktestSignal]:
    """Slide a window over historical klines, emit signals where pump_score high."""
    ic      = cfg.get("klines", {})
    limit   = int(ic.get("limit", 60))
    signals = []

    # We need at least `limit` bars for 5m and 15m windows
    # Map 15m bars: each 15m bar ≈ 3 5m bars
    for i in range(limit, len(klines_5m)):
        slice_5m  = klines_5m[max(0, i - limit): i]
        # approximate 15m slice from position
        j15_end   = max(0, i // 3)
        slice_15m = klines_15m[max(0, j15_end - limit): j15_end]
        if not slice_5m or not slice_15m:
            continue
        try:
            feats      = extract_features(slice_5m, slice_15m, cfg)
            ps         = compute_pump_score(feats, cfg)
            dp, phase, _ = compute_dump_probability(feats, ps, cfg)
        except Exception:
            continue
        if ps < min_pump_score:
            continue
        ts = datetime.fromtimestamp(klines_5m[i - 1].open_time / 1000, tz=timezone.utc)
        signals.append(BacktestSignal(
            symbol=symbol, ts=ts,
            pump_score=ps, dump_probability=dp, phase=phase, features=feats,
        ))

    return signals


def compute_outcomes(
    signals:       list[BacktestSignal],
    klines_5m:    list[Kline],
    cfg:          dict,
) -> None:
    """Fill in retrace_Nh and outcome for each signal (in-place)."""
    bt_cfg      = cfg.get("backtest", {})
    target_pct  = float(bt_cfg.get("retrace_target_pct", 50.0))
    forward_hs  = bt_cfg.get("forward_windows_h", [1, 4, 12])
    bars_per_h  = 12  # 5m × 12 = 1h

    ts_to_idx: dict[int, int] = {
        k.open_time: idx for idx, k in enumerate(klines_5m)
    }

    for sig in signals:
        sig_ms = _epoch_ms(sig.ts)
        # find closest bar
        base_idx = None
        for idx, k in enumerate(klines_5m):
            if k.open_time >= sig_ms:
                base_idx = idx
                break
        if base_idx is None:
            continue

        # pump high over preceding 12 bars
        pump_slice = klines_5m[max(0, base_idx - 12): base_idx]
        if not pump_slice:
            continue
        pump_high = max(k.high for k in pump_slice)
        pump_low  = min(k.low  for k in pump_slice)
        pump_leg  = pump_high - pump_low
        if pump_leg <= 0:
            continue

        for h in forward_hs:
            fwd_end = base_idx + h * bars_per_h
            fwd_slice = klines_5m[base_idx: fwd_end]
            if not fwd_slice:
                continue
            min_close = min(k.close for k in fwd_slice)
            retrace_pct = (pump_high - min_close) / pump_leg * 100.0
            setattr(sig, f"retrace_{h}h", round(retrace_pct, 2))

        primary_retrace = getattr(sig, f"retrace_{forward_hs[0]}h", None)
        if primary_retrace is not None:
            sig.outcome = primary_retrace >= target_pct


# ─── Precision report ────────────────────────────────────────────────────────

def precision_report(signals: list[BacktestSignal], cfg: dict) -> str:
    bt_cfg  = cfg.get("backtest", {})
    bwidth  = int(bt_cfg.get("bucket_width", 10))
    lines   = ["Dump Probability Precision Report", "=" * 40]

    buckets: dict[tuple[int, int], list[bool]] = {}
    for sig in signals:
        if sig.outcome is None:
            continue
        lo = int(sig.dump_probability // bwidth) * bwidth
        hi = lo + bwidth
        buckets.setdefault((lo, hi), []).append(sig.outcome)

    for (lo, hi) in sorted(buckets.keys()):
        outcomes = buckets[(lo, hi)]
        prec     = sum(outcomes) / len(outcomes) * 100
        lines.append(f"  {lo:3d}–{hi:3d}%  →  precision {prec:5.1f}%  (n={len(outcomes)})")

    total   = [s for s in signals if s.outcome is not None]
    correct = [s for s in total if s.outcome]
    overall = len(correct) / len(total) * 100 if total else 0.0
    lines.append("─" * 40)
    lines.append(f"Overall : {overall:.1f}% ({len(correct)}/{len(total)} retraced target)")
    return "\n".join(lines)


# ─── Calibration ─────────────────────────────────────────────────────────────

def calibrate_weights(signals: list[BacktestSignal], cfg_path: str | Path) -> None:
    """Fit logistic regression on backtest features, update config.yaml."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        raise RuntimeError("scikit-learn required: pip install pumpwatch[calibrate]")

    valid = [s for s in signals if s.outcome is not None]
    if len(valid) < 20:
        raise ValueError(f"Need ≥20 labelled signals for calibration; got {len(valid)}")

    feature_names = [
        "rsi_5m", "rsi_15m", "extension_pct", "wick_ratio",
        "volume_fade", "taker_buy", "funding_rate", "pump_mag",
        "oi_change", "book_imbalance",
    ]

    def _feat_vec(f) -> list[float]:
        return [
            (f.rsi_5m or 50) - 70,
            (f.rsi_15m or 50) - 70,
            f.extension_pct or 0,
            f.wick_ratio or 0,
            1.0 - (f.volume_fade or 1.0),
            0.45 - (f.taker_buy or 0.5),
            f.funding_rate,
            (f.pump_mag or 0) / 10.0,
            f.oi_change,
            0.7 - (f.book_imbalance or 0.7),
        ]

    X = np.array([_feat_vec(s.features) for s in valid])
    y = np.array([int(s.outcome) for s in valid])

    scaler = StandardScaler()
    Xs     = scaler.fit_transform(X)
    model  = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(Xs, y)

    coefs  = model.coef_[0]
    bias   = float(model.intercept_[0])
    # scale coefs back to approximate per-unit weights in sigmoid space
    means  = scaler.mean_
    stds   = scaler.scale_
    raw_w  = coefs / stds  # unnormalized coef per original unit

    cfg_path = Path(cfg_path)
    with cfg_path.open() as fh:
        cfg = yaml.safe_load(fh)

    dp = cfg.setdefault("dump_probability", {})
    key_map = {
        0: "w_rsi_5m",
        1: "w_rsi_15m",
        2: "w_extension",
        3: "w_wick_ratio",
        4: "w_volume_fade",
        5: "w_taker_buy_weak",
        6: "w_funding",
        7: "w_pump_magnitude",
        8: "w_oi_spike",
        9: "w_book_imbalance",
    }
    for i, key in key_map.items():
        # convert to scale used in scoring (0–0.1 range reasonable)
        dp[key] = round(float(abs(raw_w[i])) * 0.01, 6)
    dp["bias"] = round(bias, 4)

    with cfg_path.open("w") as fh:
        yaml.dump(cfg, fh, default_flow_style=False, sort_keys=False)

    log.info("Calibrated weights written to %s (bias=%.3f)", cfg_path, bias)
    print(f"Calibration complete. Weights saved to {cfg_path}")
    for i, name in key_map.items():
        print(f"  {name}: {dp[name]:.6f}")
    print(f"  bias: {dp['bias']:.4f}")
