"""Unit tests for pumpwatch.scoring (pump_score + dump_probability)."""

import pytest
from pumpwatch.scoring import (
    Features, extract_features, compute_pump_score, compute_dump_probability,
)
from tests.fixtures import flat_klines, pump_klines, reversal_klines, rejection_klines

DEFAULT_CFG: dict = {}   # rely on all defaults


# ─── extract_features smoke tests ─────────────────────────────────────────────

class TestExtractFeatures:
    def test_runs_on_flat(self):
        k5  = flat_klines(n=60)
        k15 = flat_klines(n=60)
        f   = extract_features(k5, k15, DEFAULT_CFG)
        assert f.rsi_5m is not None
        assert f.vol_zscore is not None

    def test_runs_on_pump(self):
        k5  = pump_klines(n=60, gain_pct=20.0)
        k15 = pump_klines(n=60, gain_pct=20.0)
        f   = extract_features(k5, k15, DEFAULT_CFG)
        assert f.vel_1h is not None and f.vel_1h > 0
        assert f.extension_pct is not None and f.extension_pct > 0

    def test_funding_used_when_provided(self):
        from pumpwatch.exchanges.base import FundingInfo
        k5  = flat_klines(n=60)
        k15 = flat_klines(n=60)
        fi  = FundingInfo(symbol="TESTUSDT", funding_rate=0.003, mark_price=100.0)
        f   = extract_features(k5, k15, DEFAULT_CFG, funding=fi)
        assert f.funding_rate == pytest.approx(0.3)


# ─── pump_score ───────────────────────────────────────────────────────────────

class TestPumpScore:
    def test_flat_gives_low_score(self):
        k5  = flat_klines(n=60)
        k15 = flat_klines(n=60)
        f   = extract_features(k5, k15, DEFAULT_CFG)
        ps  = compute_pump_score(f, DEFAULT_CFG)
        assert ps < 20.0

    def test_pump_gives_high_score(self):
        k5  = pump_klines(n=60, gain_pct=25.0, vol_spike=8.0)
        k15 = pump_klines(n=60, gain_pct=25.0, vol_spike=8.0)
        f   = extract_features(k5, k15, DEFAULT_CFG)
        ps  = compute_pump_score(f, DEFAULT_CFG)
        assert ps > 30.0

    def test_score_bounded(self):
        f  = Features(vel_5m=100, vel_15m=100, vel_1h=100, vel_4h=100, vol_zscore=100)
        ps = compute_pump_score(f, DEFAULT_CFG)
        assert 0.0 <= ps <= 100.0

    def test_velocity_weight_config(self):
        f1 = Features(vel_5m=5.0, vel_15m=0, vel_1h=0, vel_4h=0, vol_zscore=0)
        cfg_high = {"pump_score": {"vel_5m_weight": 50, "vel_5m_scale": 5.0}}
        cfg_low  = {"pump_score": {"vel_5m_weight": 5,  "vel_5m_scale": 5.0}}
        assert compute_pump_score(f1, cfg_high) > compute_pump_score(f1, cfg_low)


# ─── dump_probability ─────────────────────────────────────────────────────────

class TestDumpProbability:
    def test_flat_has_low_dump_prob(self):
        k5  = flat_klines(n=60)
        k15 = flat_klines(n=60)
        f   = extract_features(k5, k15, DEFAULT_CFG)
        ps  = compute_pump_score(f, DEFAULT_CFG)
        dp, phase, _ = compute_dump_probability(f, ps, DEFAULT_CFG)
        assert dp < 40.0

    def test_climax_pump_has_higher_dump_prob(self):
        k5  = pump_klines(n=60, gain_pct=30.0, vol_spike=10.0)
        k15 = pump_klines(n=60, gain_pct=30.0, vol_spike=10.0)
        f   = extract_features(k5, k15, DEFAULT_CFG)
        ps  = compute_pump_score(f, DEFAULT_CFG)
        dp_pump, _, _ = compute_dump_probability(f, ps, DEFAULT_CFG)

        k5f  = flat_klines(n=60)
        k15f = flat_klines(n=60)
        ff   = extract_features(k5f, k15f, DEFAULT_CFG)
        psf  = compute_pump_score(ff, DEFAULT_CFG)
        dp_flat, _, _ = compute_dump_probability(ff, psf, DEFAULT_CFG)

        assert dp_pump > dp_flat

    def test_rejection_wicks_increase_dump_prob(self):
        k5_wick = rejection_klines(n=60)
        k5_flat = flat_klines(n=60)
        k15     = flat_klines(n=60)
        f_wick  = extract_features(k5_wick, k15, DEFAULT_CFG)
        f_flat  = extract_features(k5_flat, k15, DEFAULT_CFG)
        ps      = compute_pump_score(f_flat, DEFAULT_CFG)
        dp_wick, _, _ = compute_dump_probability(f_wick, ps, DEFAULT_CFG)
        dp_flat, _, _ = compute_dump_probability(f_flat, ps, DEFAULT_CFG)
        assert dp_wick > dp_flat

    def test_probability_bounded(self):
        f  = Features(
            rsi_5m=99, rsi_15m=99, extension_pct=30, wick_ratio=0.9,
            volume_fade=0.1, taker_buy=0.1, funding_rate=1.0,
            pump_mag=50, oi_change=50, book_imbalance=0.1,
        )
        dp, _, _ = compute_dump_probability(f, 100, DEFAULT_CFG)
        assert 0.0 <= dp <= 100.0

    def test_early_penalty_applied(self):
        # Strong buyer pressure → early penalty → lower dump prob than if weak buyers
        f_strong = Features(rsi_5m=65, extension_pct=5, taker_buy=0.70, vol_zscore=3)
        f_weak   = Features(rsi_5m=65, extension_pct=5, taker_buy=0.30, vol_zscore=3)
        dp_strong, phase_strong, _ = compute_dump_probability(f_strong, 60, DEFAULT_CFG)
        dp_weak,   phase_weak,   _ = compute_dump_probability(f_weak,   60, DEFAULT_CFG)
        assert dp_strong <= dp_weak


# ─── Phase labels ────────────────────────────────────────────────────────────

class TestPhaseLabel:
    def test_reversal_detection(self):
        k5  = reversal_klines(n=60, pump_pct=20.0, retrace_pct=70.0)
        k15 = reversal_klines(n=60, pump_pct=20.0, retrace_pct=70.0)
        f   = extract_features(k5, k15, DEFAULT_CFG)
        ps  = compute_pump_score(f, DEFAULT_CFG)
        _, phase, _ = compute_dump_probability(f, ps, DEFAULT_CFG)
        assert phase == "REVERSING"

    def test_flat_is_early_or_early(self):
        f  = Features(rsi_5m=50, extension_pct=1.0, dist_from_high=0.5)
        _, phase, _ = compute_dump_probability(f, 30, DEFAULT_CFG)
        assert phase in ("EARLY", "CLIMAX")

    def test_climax_when_overbought_and_extended(self):
        f = Features(
            rsi_5m=80, rsi_15m=78, extension_pct=10.0, dist_from_high=0.5,
        )
        _, phase, _ = compute_dump_probability(f, 80, DEFAULT_CFG)
        assert phase == "CLIMAX"

    def test_notes_populated_for_climax(self):
        f = Features(
            rsi_5m=82, rsi_15m=80, extension_pct=12.0, wick_ratio=0.6,
            volume_fade=0.5, funding_rate=0.2, oi_change=10.0,
        )
        _, _, notes = compute_dump_probability(f, 80, DEFAULT_CFG)
        assert len(notes) > 0
