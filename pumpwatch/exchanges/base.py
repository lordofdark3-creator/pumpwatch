from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Kline:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float
    taker_buy_base: float
    taker_buy_quote: float


@dataclass
class Ticker:
    symbol: str
    price_change_pct: float  # 24h %
    last_price: float
    quote_volume: float      # 24h quote volume


@dataclass
class FundingInfo:
    symbol: str
    funding_rate: float
    mark_price: float


@dataclass
class OpenInterest:
    symbol: str
    oi: float
    oi_prev: float           # previous period for delta calc


@dataclass
class OrderBook:
    bids: list[tuple[float, float]]  # [(price, qty), ...]
    asks: list[tuple[float, float]]


class Exchange(ABC):
    name: str = "base"
    is_futures: bool = False

    @abstractmethod
    def get_tickers(self) -> list[Ticker]:
        """Single call returning all USDT tickers."""

    @abstractmethod
    def get_klines(self, symbol: str, interval: str, limit: int) -> list[Kline]:
        """Return up to `limit` klines for symbol/interval."""

    def get_funding(self, symbol: str) -> Optional[FundingInfo]:
        return None

    def get_open_interest_hist(self, symbol: str, period: str = "5m", limit: int = 2) -> list[OpenInterest]:
        return []

    def get_order_book(self, symbol: str, limit: int = 20) -> Optional[OrderBook]:
        return None

    def get_klines_range(
        self,
        symbol:   str,
        interval: str,
        start_ms: int,
        end_ms:   int,
        limit:    int = 1000,
    ) -> list[Kline]:
        """Return klines in [start_ms, end_ms).  Implement for backtesting."""
        raise NotImplementedError
