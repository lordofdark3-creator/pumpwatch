"""Unit tests for pumpwatch.indicators."""

import math
import pytest
from pumpwatch import indicators as ind
from tests.fixtures import flat_klines, pump_klines, reversal_klines, rejection_klines, make_klines


# ─── RSI ─────────────────────────────────────────────────────────────────────

class TestRSI:
    def test_returns_none_when_not_enough_data(self):
        assert ind.rsi([1, 2, 3], period=14) is None

    def test_flat_series_returns_none_or_extreme(self):
        prices = [100.0] * 20
        r = ind.rsi(prices)
        # all gains=0 losses=0 → undefined; implementation returns 100 (no losses)
        assert r is not None

    def test_pure_up_trend(self):
        prices = list(range(1, 30))
        r = ind.rsi(prices)
        assert r is not None and r > 90

    def test_pure_down_trend(self):
        prices = list(range(30, 1, -1))
        r = ind.rsi(prices)
        assert r is not None and r < 10

    def test_bounces_near_50_for_alternating(self):
        import itertools
        prices = list(itertools.chain.from_iterable([[100, 101]] * 20))
        r = ind.rsi(prices)
        assert r is not None and 40 < r < 65


# ─── EMA ─────────────────────────────────────────────────────────────────────

class TestEMA:
    def test_single_value(self):
        e = ind.ema([42.0], period=5)
        assert e[0] == pytest.approx(42.0)

    def test_converges_to_constant(self):
        prices = [100.0] * 50
        e = ind.ema(prices, period=10)
        assert e[-1] == pytest.approx(100.0, abs=1e-6)

    def test_rising_ema_lags_price(self):
        prices = list(range(1, 51))
        e = ind.ema(prices, period=10)
        # EMA lags → last EMA < last price
        assert e[-1] < prices[-1]


# ─── Volume z-score ───────────────────────────────────────────────────────────

class TestVolumeZScore:
    def test_none_when_insufficient(self):
        klines = flat_klines(n=10)
        assert ind.volume_zscore(klines, lookback=48) is None

    def test_zero_for_flat_volume(self):
        klines = flat_klines(n=60, vol=1_000_000.0)
        z = ind.volume_zscore(klines, lookback=48)
        assert z == pytest.approx(0.0, abs=1e-3)

    def test_high_zscore_for_spike(self):
        klines  = flat_klines(n=60, vol=1_000_000.0)
        # replace last candle with 10x volume
        last = klines[-1]
        from pumpwatch.exchanges.base import Kline
        klines[-1] = Kline(
            open_time=last.open_time, open=last.open, high=last.high,
            low=last.low, close=last.close, volume=last.volume,
            quote_volume=10_000_000.0,
            taker_buy_base=last.taker_buy_base, taker_buy_quote=last.taker_buy_quote,
        )
        z = ind.volume_zscore(klines, lookback=48)
        assert z is not None and z > 5


# ─── Price velocity ───────────────────────────────────────────────────────────

class TestPriceChangePct:
    def test_none_when_insufficient(self):
        klines = flat_klines(n=5)
        assert ind.price_change_pct(klines, bars_back=10) is None

    def test_correct_pct(self):
        klines = make_klines([100.0] * 10 + [110.0])
        pct = ind.price_change_pct(klines, bars_back=10)
        assert pct == pytest.approx(10.0, rel=1e-3)

    def test_zero_for_flat(self):
        klines = flat_klines()
        assert ind.price_change_pct(klines, bars_back=5) == pytest.approx(0.0, abs=1e-6)


# ─── EMA extension ───────────────────────────────────────────────────────────

class TestEMAExtension:
    def test_near_zero_for_flat(self):
        klines = flat_klines(n=60)
        ext = ind.ema_extension_pct(klines, period=20)
        assert ext is not None and abs(ext) < 0.01

    def test_positive_for_pumped(self):
        klines = pump_klines(n=60, gain_pct=15.0)
        ext = ind.ema_extension_pct(klines, period=20)
        assert ext is not None and ext > 5.0


# ─── Taker buy ratio ─────────────────────────────────────────────────────────

class TestTakerBuyRatio:
    def test_default_half(self):
        klines = flat_klines(n=20)
        tbr = ind.taker_buy_ratio(klines, lookback=6)
        assert tbr == pytest.approx(0.5, abs=0.01)

    def test_seller_dominated(self):
        klines = make_klines([100.0] * 20, taker_buy_frac=0.2)
        tbr = ind.taker_buy_ratio(klines, lookback=6)
        assert tbr is not None and tbr < 0.3

    def test_none_when_insufficient(self):
        klines = flat_klines(n=3)
        assert ind.taker_buy_ratio(klines, lookback=6) is None


# ─── Upper wick ratio ────────────────────────────────────────────────────────

class TestUpperWickRatio:
    def test_low_for_flat_candles(self):
        klines = flat_klines(n=10)
        wkr = ind.upper_wick_ratio(klines, lookback=3)
        assert wkr is not None and wkr < 0.6

    def test_high_for_rejection_candles(self):
        klines = rejection_klines(n=10)
        wkr = ind.upper_wick_ratio(klines, lookback=5)
        assert wkr is not None and wkr > 0.5


# ─── Volume fade ─────────────────────────────────────────────────────────────

class TestVolumeFade:
    def test_one_for_flat_volume(self):
        klines = flat_klines(n=20)
        vf = ind.volume_fade(klines, window=3)
        assert vf == pytest.approx(1.0, rel=1e-3)

    def test_below_one_when_fading(self):
        # volumes declining
        vols   = [5_000_000.0] * 6 + [500_000.0] * 3 + [100_000.0] * 3
        klines = make_klines([100.0] * len(vols), vols)
        vf = ind.volume_fade(klines, window=3)
        assert vf is not None and vf < 0.5

    def test_none_when_insufficient(self):
        klines = flat_klines(n=4)
        assert ind.volume_fade(klines, window=3) is None


# ─── Pump magnitude ───────────────────────────────────────────────────────────

class TestPumpMagnitude:
    def test_none_when_insufficient(self):
        klines = flat_klines(n=10)
        assert ind.pump_magnitude_pct(klines) is None

    def test_detects_20pct_pump(self):
        klines = pump_klines(base=100.0, n=60, gain_pct=20.0)
        mag = ind.pump_magnitude_pct(klines)
        assert mag is not None and mag > 10.0


# ─── Distance from high ───────────────────────────────────────────────────────

class TestDistanceFromHigh:
    def test_zero_at_peak(self):
        klines = pump_klines(n=60, gain_pct=20.0)
        # last price is still at pump high
        dfh = ind.distance_from_high_pct(klines, lookback=12)
        assert dfh is not None and dfh < 5.0

    def test_nonzero_after_retrace(self):
        klines = reversal_klines(n=60, pump_pct=20.0, retrace_pct=70.0)
        dfh = ind.distance_from_high_pct(klines, lookback=12)
        assert dfh is not None and dfh > 5.0


# ─── Book imbalance ───────────────────────────────────────────────────────────

class TestBookImbalance:
    def test_none_for_no_book(self):
        assert ind.book_imbalance(None) is None

    def test_thin_asks_gives_low_ratio(self):
        from tests.fixtures import orderbook_stacked_asks, orderbook_thin_asks
        ob_stacked = orderbook_stacked_asks()
        ob_thin    = orderbook_thin_asks()
        bi_stacked = ind.book_imbalance(ob_stacked)
        bi_thin    = ind.book_imbalance(ob_thin)
        assert bi_stacked < bi_thin      # stacked asks → low bid/ask ratio

    def test_stacked_asks_below_1(self):
        from tests.fixtures import orderbook_stacked_asks
        bi = ind.book_imbalance(orderbook_stacked_asks())
        assert bi is not None and bi < 1.0
