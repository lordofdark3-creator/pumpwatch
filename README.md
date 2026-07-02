# PumpWatch

Real-time crypto pump-and-dump detector for Binance (spot & futures).  
Detects abnormal price velocity + volume anomalies, classifies the pump phase, and outputs a heuristic **dump probability** so you can fade (short) the pump.

> **DISCLAIMER**  
> Dump probabilities are statistical estimates computed from heuristic signals.  
> They are **not** financial advice and carry no guarantee of accuracy.  
> **Shorting a pump carries significant short-squeeze risk** — price can continue much higher before reversing.  
> Use this tool at your own risk. Past signal precision does not predict future results.  
> Never risk more than you can afford to lose.

---

## Setup

**Requirements:** Python 3.10+, pip

```bash
# Clone / copy the project
cd pumpwatch

# Install core deps (no API key needed)
pip install -e .

# Install with calibration support (scikit-learn)
pip install -e ".[all]"
```

Optional — Telegram alerts:

```bash
export TELEGRAM_BOT_TOKEN="your-bot-token"
export TELEGRAM_CHAT_ID="your-chat-id"
```

---

## Usage

### One-shot scan (futures, rich table)

```bash
pumpwatch scan
```

### Spot markets

```bash
pumpwatch scan --market spot
```

### Continuous loop (rescan every 60 s, show only new/changed signals)

```bash
pumpwatch scan --loop 60
```

### JSON output (pipe-friendly)

```bash
pumpwatch scan --json | jq '.[] | select(.dump_probability > 60)'
```

### Filter by minimum dump probability

```bash
pumpwatch scan --min-dump 65
```

### Telegram alerts for high-probability signals

```bash
pumpwatch scan --loop 60 --telegram
```

### Skip writing to signals.db

```bash
pumpwatch scan --no-db
```

### Verbose logging

```bash
pumpwatch --verbose scan
```

### Custom config

```bash
pumpwatch --config /path/to/my-config.yaml scan
```

---

## Backtesting

Replay historical klines over a date range and measure real outcomes:

```bash
pumpwatch backtest \
  --symbol BTCUSDT \
  --market futures \
  --start 2024-01-01 \
  --end   2024-06-01 \
  --min-pump 50
```

Output — precision report bucketed by dump-probability score:

```
Dump Probability Precision Report
========================================
   0– 10%  →  precision  12.5%  (n=24)
  10– 20%  →  precision  18.3%  (n=41)
  ...
  70– 80%  →  precision  68.2%  (n=22)
  80– 90%  →  precision  74.1%  (n=12)
────────────────────────────────────────
Overall : 41.8% (n=173 retraced target)
```

Signals are also saved to `signals.db`.

---

## Calibration

Fit logistic regression weights on backtested data and write them to `config.yaml`:

```bash
pumpwatch calibrate \
  --symbol BTCUSDT \
  --market futures \
  --start 2024-01-01 \
  --end   2024-06-01
```

After calibration, `config.yaml` → `dump_probability.*` weights are replaced with data-fitted values.  
Re-run `pumpwatch scan` to use the new weights immediately.

---

## Output columns

| Column    | Description |
|-----------|-------------|
| Symbol    | Trading pair (e.g. BTCUSDT) |
| Mkt       | `spo` = spot, `fut` = futures |
| Price     | Last traded price |
| 5m%       | Price change over the last 5 minutes |
| 1h%       | Price change over the last 1 hour (12 × 5m bars) |
| 24h%      | 24-hour price change from ticker |
| VZ        | Volume z-score: how many σ above the 48-candle baseline |
| RSI5      | RSI(14) on 5-minute bars |
| RSI15     | RSI(14) on 15-minute bars |
| Ext%      | % distance above the 20-EMA on 15m (overextension) |
| BuyR      | Taker-buy ratio over last 6 candles (>0.5 = buyers in control) |
| Fund%     | Funding rate % (futures only; positive = crowded longs) |
| Phase     | EARLY / CLIMAX / REVERSING (see below) |
| Pump      | Pump score 0–100 |
| DumpP%    | Estimated dump probability 0–100% |
| Notes     | Qualitative signal tags |

### Phase labels

| Phase      | Meaning |
|------------|---------|
| **EARLY**  | Pump score high, exhaustion signals low — still running, risky to short |
| **CLIMAX** | RSI overbought + EMA overextended — exhaustion appearing |
| **REVERSING** | Price has already fallen ≥3% from the pump high |

### Notes tags

| Tag | Meaning |
|-----|---------|
| `blow-off RSI`        | RSI 15m > 80 — extreme overbought |
| `overextended vs EMA` | Close > 20-EMA by > 8% on 15m |
| `rejection wick`      | Average upper-wick/range ratio > 0.35 — price being sold at highs |
| `volume fading`       | Recent 3-candle avg volume < 80% of prior 3 while price elevated |
| `crowded longs`       | Funding rate > 0.05% — market long-heavy, potential squeeze if wrong |
| `stacked asks`        | Order book bid/ask ratio < 0.7 — thick resistance above |
| `OI spike`            | Open interest grew > 3% — speculative positioning building |

---

## Feature & score descriptions

### Pump score (0–100)

Weighted sum of normalised velocity and volume components:

```
pump_score = f(vel_5m) × w₁ + f(vel_15m) × w₂ + f(vel_1h) × w₃ + f(vel_4h) × w₄ + f(vol_z) × w₅
```

Each term is clamped to [0, 1] and scaled by a configurable `*_scale` value (e.g. `vel_1h_scale: 10.0` means +10% in 1h maps to max contribution). Weights sum to 100.

### Dump probability (0–100%)

Logistic function over exhaustion features:

```
logit = bias + Σ wᵢ × exhaustion_featureᵢ
dump_prob = sigmoid(logit) × 100
```

Exhaustion features contributing positively:
- RSI 5m / 15m above 70 (blow-off)
- EMA overextension (distance from 20-EMA)
- Upper wick ratio (rejection)
- Volume fade while price still elevated
- Weak taker-buy ratio (<0.45 — sellers taking over)
- Positive funding rate (crowded longs)
- Pump magnitude (how far the leg travelled)
- OI spike (futures speculation)
- Stacked asks vs thin bids (spot order book)

**Penalty when buyers are still in control (EARLY phase):** multiplies by `early_penalty` (default 0.6).

---

## Configuration (`config.yaml`)

All thresholds, weights, and API parameters are in `config.yaml` — edit freely:

```yaml
prefilter:
  min_quote_volume: 2_000_000   # USD 24h floor
  min_change_pct: 5.0           # only consider +5% or more movers
  top_n: 25                     # candidates per scan

alerts:
  dump_prob_threshold: 70       # alert threshold %
  dedup_hours: 1                # suppress repeat alerts
```

---

## Project structure

```
pumpwatch/
├── pumpwatch/
│   ├── __init__.py
│   ├── exchanges/
│   │   ├── base.py        # Abstract Exchange, dataclasses
│   │   └── binance.py     # BinanceSpot + BinanceFutures
│   ├── indicators.py      # Pure-numpy indicator functions
│   ├── scoring.py         # Feature extraction, pump_score, dump_probability
│   ├── scanner.py         # Prefilter → per-symbol → score pipeline
│   ├── storage.py         # SQLite signals.db
│   ├── alerts.py          # Telegram dispatch + dedup
│   ├── backtest.py        # Historical replay + calibration
│   └── cli.py             # Click CLI (scan / backtest / calibrate)
├── tests/
│   ├── fixtures.py        # Synthetic kline builders
│   ├── test_indicators.py # 31 unit tests for every indicator
│   └── test_scoring.py    # 16 unit tests for scoring + phases
├── config.yaml
└── pyproject.toml
```

## Adding a new exchange

Subclass `pumpwatch.exchanges.base.Exchange`, implement `get_tickers` and `get_klines`, and optionally override `get_funding`, `get_open_interest_hist`, `get_order_book`, `get_klines_range`.  
Then wire it into `cli.py`'s `make_exchange` call.

## Running tests

```bash
pip install pytest
python -m pytest tests/ -v
```
