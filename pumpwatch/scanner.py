"""Main scan pipeline: prefilter → per-symbol analysis → score."""

from __future__ import annotations

import logging
from typing import Generator

from .exchanges.base import Exchange, Ticker
from .scoring import Signal, Features, extract_features, compute_pump_score, compute_dump_probability

log = logging.getLogger(__name__)


def prefilter(tickers: list[Ticker], cfg: dict) -> list[Ticker]:
    """Stage 1 — single-call filter returning top candidates."""
    pf = cfg.get("prefilter", {})
    min_vol = float(pf.get("min_quote_volume", 2_000_000))
    min_chg = float(pf.get("min_change_pct", 5.0))
    top_n   = int(pf.get("top_n", 25))

    candidates = [
        t for t in tickers
        if t.quote_volume >= min_vol and t.price_change_pct >= min_chg
    ]
    candidates.sort(key=lambda t: t.price_change_pct, reverse=True)
    return candidates[:top_n]


def analyse_symbol(
    exchange: Exchange,
    ticker:   Ticker,
    cfg:      dict,
) -> Signal | None:
    """Stage 2+3 — fetch klines, extract features, score one symbol."""
    kl_cfg    = cfg.get("klines", {})
    fast_int  = kl_cfg.get("fast_interval", "5m")
    slow_int  = kl_cfg.get("slow_interval", "15m")
    limit     = int(kl_cfg.get("limit", 60))

    try:
        klines_5m = exchange.get_klines(ticker.symbol, fast_int, limit)
        if not klines_5m:
            log.debug("No 5m klines for %s", ticker.symbol)
            return None
        klines_15m = exchange.get_klines(ticker.symbol, slow_int, limit)
        if not klines_15m:
            log.debug("No 15m klines for %s", ticker.symbol)
            return None
    except Exception as exc:
        log.warning("Kline fetch failed for %s: %s", ticker.symbol, exc)
        return None

    # optional extras — never crash on failures
    funding    = None
    oi_hist    = []
    order_book = None

    if exchange.is_futures:
        try:
            funding = exchange.get_funding(ticker.symbol)
        except Exception as exc:
            log.debug("Funding fetch failed for %s: %s", ticker.symbol, exc)
        try:
            oi_hist = exchange.get_open_interest_hist(
                ticker.symbol,
                period=cfg.get("indicators", {}).get("oi_period", "5m"),
                limit=2,
            )
        except Exception as exc:
            log.debug("OI fetch failed for %s: %s", ticker.symbol, exc)
    else:
        try:
            order_book = exchange.get_order_book(ticker.symbol)
        except Exception as exc:
            log.debug("Order book fetch failed for %s: %s", ticker.symbol, exc)

    try:
        features = extract_features(
            klines_5m, klines_15m, cfg,
            funding=funding, oi_hist=oi_hist, order_book=order_book,
        )
        pump_score                    = compute_pump_score(features, cfg)
        dump_prob, phase, notes       = compute_dump_probability(features, pump_score, cfg)
    except Exception as exc:
        log.warning("Scoring failed for %s: %s", ticker.symbol, exc)
        return None

    market = "futures" if exchange.is_futures else "spot"
    return Signal(
        symbol           = ticker.symbol,
        price            = ticker.last_price,
        market           = market,
        features         = features,
        pump_score       = pump_score,
        dump_probability = dump_prob,
        phase            = phase,
        notes            = notes,
    )


def run_scan(exchange: Exchange, cfg: dict) -> list[Signal]:
    """Full scan: returns list of Signals sorted by dump_probability desc."""
    log.info("Fetching tickers from %s …", exchange.name)
    try:
        tickers = exchange.get_tickers()
    except Exception as exc:
        log.error("Ticker fetch failed: %s", exc)
        return []

    candidates = prefilter(tickers, cfg)
    log.info("Prefilter → %d candidates", len(candidates))

    signals: list[Signal] = []
    for ticker in candidates:
        sig = analyse_symbol(exchange, ticker, cfg)
        if sig is not None:
            signals.append(sig)

    signals.sort(key=lambda s: s.dump_probability, reverse=True)
    return signals


def scan_stream(
    exchange: Exchange, cfg: dict, interval_s: float
) -> Generator[list[Signal], None, None]:
    """Yield a new scan result every `interval_s` seconds (for --loop mode)."""
    import time
    while True:
        yield run_scan(exchange, cfg)
        time.sleep(interval_s)
