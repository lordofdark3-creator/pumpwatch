"""Binance REST exchange adapter (spot and futures)."""

import time
import logging
from typing import Optional

import requests

from .base import Exchange, Kline, Ticker, FundingInfo, OpenInterest, OrderBook

log = logging.getLogger(__name__)

_LEVERAGED = {"UP", "DOWN", "BULL", "BEAR"}

SPOT_BASE    = "https://api.binance.com"
FUTURES_BASE = "https://fapi.binance.com"


def _is_leveraged(symbol: str) -> bool:
    for tag in _LEVERAGED:
        if tag in symbol:
            return True
    return False


class _BinanceBase(Exchange):
    def __init__(self, backoff: float = 10.0, per_call_sleep: float = 0.15):
        self._backoff = backoff
        self._sleep   = per_call_sleep
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "pumpwatch/0.1"})

    # ── internal helpers ────────────────────────────────────────────────────

    def _get(self, url: str, params: dict | None = None, retries: int = 3) -> dict | list:
        for attempt in range(retries):
            try:
                r = self._session.get(url, params=params, timeout=10)
                if r.status_code == 429:
                    log.warning("Rate-limited; sleeping %ss", self._backoff)
                    time.sleep(self._backoff)
                    continue
                r.raise_for_status()
                return r.json()
            except requests.RequestException as exc:
                log.warning("Request error (%s/%s): %s", attempt + 1, retries, exc)
                if attempt < retries - 1:
                    time.sleep(1)
        return []

    @staticmethod
    def _parse_kline(raw: list) -> Kline:
        return Kline(
            open_time       = int(raw[0]),
            open            = float(raw[1]),
            high            = float(raw[2]),
            low             = float(raw[3]),
            close           = float(raw[4]),
            volume          = float(raw[5]),
            quote_volume    = float(raw[7]),
            taker_buy_base  = float(raw[9]),
            taker_buy_quote = float(raw[10]),
        )


class BinanceSpot(_BinanceBase):
    name       = "binance_spot"
    is_futures = False

    def get_tickers(self) -> list[Ticker]:
        data = self._get(f"{SPOT_BASE}/api/v3/ticker/24hr")
        if not isinstance(data, list):
            return []
        out = []
        for t in data:
            sym = t.get("symbol", "")
            if not sym.endswith("USDT") or _is_leveraged(sym):
                continue
            try:
                out.append(Ticker(
                    symbol           = sym,
                    price_change_pct = float(t["priceChangePercent"]),
                    last_price       = float(t["lastPrice"]),
                    quote_volume     = float(t["quoteVolume"]),
                ))
            except (KeyError, ValueError):
                continue
        return out

    def get_klines(self, symbol: str, interval: str, limit: int = 60) -> list[Kline]:
        time.sleep(self._sleep)
        data = self._get(
            f"{SPOT_BASE}/api/v3/klines",
            {"symbol": symbol, "interval": interval, "limit": limit},
        )
        if not isinstance(data, list):
            return []
        return [self._parse_kline(r) for r in data]

    def get_order_book(self, symbol: str, limit: int = 20) -> Optional[OrderBook]:
        time.sleep(self._sleep)
        data = self._get(f"{SPOT_BASE}/api/v3/depth", {"symbol": symbol, "limit": limit})
        if not isinstance(data, dict):
            return None
        try:
            bids = [(float(p), float(q)) for p, q in data.get("bids", [])]
            asks = [(float(p), float(q)) for p, q in data.get("asks", [])]
            return OrderBook(bids=bids, asks=asks)
        except (ValueError, TypeError):
            return None

    def get_klines_range(self, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000) -> list[Kline]:
        time.sleep(self._sleep)
        data = self._get(
            f"{SPOT_BASE}/api/v3/klines",
            {"symbol": symbol, "interval": interval, "startTime": start_ms, "endTime": end_ms, "limit": limit},
        )
        if not isinstance(data, list):
            return []
        return [self._parse_kline(r) for r in data]


class BinanceFutures(_BinanceBase):
    name       = "binance_futures"
    is_futures = True

    def get_tickers(self) -> list[Ticker]:
        data = self._get(f"{FUTURES_BASE}/fapi/v1/ticker/24hr")
        if not isinstance(data, list):
            return []
        out = []
        for t in data:
            sym = t.get("symbol", "")
            if not sym.endswith("USDT") or _is_leveraged(sym):
                continue
            try:
                out.append(Ticker(
                    symbol           = sym,
                    price_change_pct = float(t["priceChangePercent"]),
                    last_price       = float(t["lastPrice"]),
                    quote_volume     = float(t["quoteVolume"]),
                ))
            except (KeyError, ValueError):
                continue
        return out

    def get_klines(self, symbol: str, interval: str, limit: int = 60) -> list[Kline]:
        time.sleep(self._sleep)
        data = self._get(
            f"{FUTURES_BASE}/fapi/v1/klines",
            {"symbol": symbol, "interval": interval, "limit": limit},
        )
        if not isinstance(data, list):
            return []
        return [self._parse_kline(r) for r in data]

    def get_funding(self, symbol: str) -> Optional[FundingInfo]:
        time.sleep(self._sleep)
        data = self._get(f"{FUTURES_BASE}/fapi/v1/premiumIndex", {"symbol": symbol})
        if isinstance(data, list):
            data = data[0] if data else {}
        if not isinstance(data, dict):
            return None
        try:
            return FundingInfo(
                symbol       = symbol,
                funding_rate = float(data.get("lastFundingRate", 0)),
                mark_price   = float(data.get("markPrice", 0)),
            )
        except (KeyError, ValueError):
            return None

    def get_klines_range(self, symbol: str, interval: str, start_ms: int, end_ms: int, limit: int = 1000) -> list[Kline]:
        time.sleep(self._sleep)
        data = self._get(
            f"{FUTURES_BASE}/fapi/v1/klines",
            {"symbol": symbol, "interval": interval, "startTime": start_ms, "endTime": end_ms, "limit": limit},
        )
        if not isinstance(data, list):
            return []
        return [self._parse_kline(r) for r in data]

    def get_open_interest_hist(
        self, symbol: str, period: str = "5m", limit: int = 2
    ) -> list[OpenInterest]:
        time.sleep(self._sleep)
        data = self._get(
            f"{FUTURES_BASE}/futures/data/openInterestHist",
            {"symbol": symbol, "period": period, "limit": limit},
        )
        if not isinstance(data, list) or len(data) < 2:
            return []
        try:
            latest = float(data[-1]["sumOpenInterestValue"])
            prev   = float(data[-2]["sumOpenInterestValue"])
            return [
                OpenInterest(symbol=symbol, oi=latest, oi_prev=prev),
            ]
        except (KeyError, ValueError, IndexError):
            return []


def make_exchange(market: str, cfg: dict) -> Exchange:
    """Factory — returns the right adapter.  market = 'spot' | 'futures'."""
    rl  = cfg.get("rate_limit", {})
    kw  = {
        "backoff":       rl.get("backoff_seconds", 10),
        "per_call_sleep": rl.get("per_symbol_sleep_ms", 150) / 1000.0,
    }
    if market == "futures":
        return BinanceFutures(**kw)
    return BinanceSpot(**kw)
