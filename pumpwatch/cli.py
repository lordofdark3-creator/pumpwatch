"""CLI entry-point: pumpwatch scan / backtest / calibrate."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import click
import yaml
from rich.console import Console
from rich.table import Table
from rich import box

from .exchanges.binance import make_exchange
from .scanner import run_scan, scan_stream
from .scoring import Signal
from .storage import SignalDB
from .alerts import AlertManager

log = logging.getLogger("pumpwatch")
console = Console()


# ─── Shared options ───────────────────────────────────────────────────────────

def _load_cfg(cfg_path: str) -> dict:
    p = Path(cfg_path)
    if not p.exists():
        # try relative to this file's parent-parent (package root)
        p = Path(__file__).parent.parent / "config.yaml"
    if not p.exists():
        return {}
    with p.open() as fh:
        return yaml.safe_load(fh) or {}


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s", level=level)


# ─── Rich table renderer ──────────────────────────────────────────────────────

_PHASE_STYLE = {
    "EARLY":     "yellow",
    "CLIMAX":    "bold red",
    "REVERSING": "bold green",
}


def _fmt(val: float | None, digits: int = 1, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def build_table(signals: list[Signal], title: str = "PumpWatch Signals") -> Table:
    tbl = Table(
        title=title,
        box=box.SIMPLE_HEAVY,
        show_lines=False,
        header_style="bold cyan",
    )
    tbl.add_column("Symbol",    style="bold white", no_wrap=True)
    tbl.add_column("Mkt",       style="dim")
    tbl.add_column("Price",     justify="right")
    tbl.add_column("5m%",       justify="right")
    tbl.add_column("1h%",       justify="right")
    tbl.add_column("24h%",      justify="right")
    tbl.add_column("VZ",        justify="right")
    tbl.add_column("RSI5",      justify="right")
    tbl.add_column("RSI15",     justify="right")
    tbl.add_column("Ext%",      justify="right")
    tbl.add_column("BuyR",      justify="right")
    tbl.add_column("Fund%",     justify="right")
    tbl.add_column("Phase",     justify="center")
    tbl.add_column("Pump",      justify="right")
    tbl.add_column("DumpP%",    justify="right")
    tbl.add_column("Notes",     style="dim", max_width=30)

    for sig in signals:
        f     = sig.features
        phase = sig.phase
        style = _PHASE_STYLE.get(phase, "")
        dump_style = "bold red" if sig.dump_probability >= 70 else (
            "yellow" if sig.dump_probability >= 50 else "white"
        )
        tbl.add_row(
            sig.symbol,
            sig.market[:3],
            f"{sig.price:.6g}",
            _fmt(f.vel_5m,  1, "%"),
            _fmt(f.vel_1h,  1, "%"),
            "—",                         # 24h % not stored in features (from ticker)
            _fmt(f.vol_zscore, 1),
            _fmt(f.rsi_5m,  0),
            _fmt(f.rsi_15m, 0),
            _fmt(f.extension_pct, 1, "%"),
            _fmt(f.taker_buy, 2),
            _fmt(f.funding_rate, 3),
            f"[{style}]{phase}[/{style}]",
            f"{sig.pump_score:.0f}",
            f"[{dump_style}]{sig.dump_probability:.0f}%[/{dump_style}]",
            ", ".join(sig.notes) or "—",
            style=style if phase == "REVERSING" else "",
        )
    return tbl


def _signals_to_json(signals: list[Signal]) -> list[dict]:
    out = []
    for sig in signals:
        f = sig.features
        out.append({
            "symbol": sig.symbol, "market": sig.market, "price": sig.price,
            "phase": sig.phase, "pump_score": sig.pump_score,
            "dump_probability": sig.dump_probability,
            "notes": sig.notes,
            "features": {
                "vel_5m": f.vel_5m, "vel_15m": f.vel_15m,
                "vel_1h": f.vel_1h, "vel_4h": f.vel_4h,
                "vol_zscore": f.vol_zscore, "volume_fade": f.volume_fade,
                "rsi_5m": f.rsi_5m, "rsi_15m": f.rsi_15m,
                "extension_pct": f.extension_pct,
                "taker_buy": f.taker_buy, "wick_ratio": f.wick_ratio,
                "pump_mag": f.pump_mag, "dist_from_high": f.dist_from_high,
                "funding_rate": f.funding_rate, "oi_change": f.oi_change,
                "book_imbalance": f.book_imbalance,
            },
        })
    return out


# ─── Main group ───────────────────────────────────────────────────────────────

@click.group()
@click.option("--config", default="config.yaml", show_default=True, help="Path to config.yaml")
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging")
@click.pass_context
def main(ctx: click.Context, config: str, verbose: bool) -> None:
    """PumpWatch — crypto pump-and-dump detector."""
    ctx.ensure_object(dict)
    _setup_logging(verbose)
    ctx.obj["cfg"]     = _load_cfg(config)
    ctx.obj["cfg_path"] = config


# ─── scan command ─────────────────────────────────────────────────────────────

@main.command()
@click.option("--market", default="futures", show_default=True,
              type=click.Choice(["spot", "futures"]))
@click.option("--loop", "loop_s", default=0, type=int,
              help="Rescan every N seconds (0 = one-shot)")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of table")
@click.option("--min-dump", default=0.0, type=float, help="Only show if dump_prob >= this")
@click.option("--telegram", is_flag=True, help="Send Telegram alerts for high-prob signals")
@click.option("--no-db", is_flag=True, help="Skip saving to signals.db")
@click.pass_context
def scan(
    ctx: click.Context,
    market:    str,
    loop_s:    int,
    as_json:   bool,
    min_dump:  float,
    telegram:  bool,
    no_db:     bool,
) -> None:
    """Scan markets for pump-and-dump setups."""
    cfg      = ctx.obj["cfg"]
    exchange = make_exchange(market, cfg)
    al_cfg   = cfg.get("alerts", {})
    alerter  = AlertManager(
        threshold   = float(al_cfg.get("dump_prob_threshold", 70)),
        dedup_hours = float(al_cfg.get("dedup_hours", 1)),
        telegram    = telegram,
    )

    db = None
    if not no_db:
        db_path = cfg.get("storage", {}).get("db_path", "signals.db")
        db = SignalDB(db_path)

    prev_syms: set[str] = set()

    def _render(signals: list[Signal], is_delta: bool) -> None:
        filtered = [s for s in signals if s.dump_probability >= min_dump]
        if is_delta:
            new_syms = {s.symbol for s in filtered}
            filtered = [s for s in filtered if s.symbol not in prev_syms]
            prev_syms.update(new_syms)
        if not filtered:
            if not as_json:
                console.print("[dim]No new signals.[/dim]")
            return
        if as_json:
            click.echo(json.dumps(_signals_to_json(filtered), indent=2))
        else:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            console.print(build_table(filtered, title=f"PumpWatch @ {ts}"))
        alerter.process(filtered)
        if db:
            db.save_many(filtered)

    if loop_s > 0:
        for signals in scan_stream(exchange, cfg, loop_s):
            _render(signals, is_delta=True)
    else:
        signals = run_scan(exchange, cfg)
        _render(signals, is_delta=False)

    if db:
        db.close()


# ─── backtest command ─────────────────────────────────────────────────────────

@main.command()
@click.option("--symbol",   required=True, help="e.g. BTCUSDT")
@click.option("--market",   default="futures", type=click.Choice(["spot", "futures"]))
@click.option("--start",    required=True, help="Start date YYYY-MM-DD")
@click.option("--end",      required=True, help="End date   YYYY-MM-DD")
@click.option("--min-pump", default=50.0,  type=float, help="Min pump_score to emit signal")
@click.pass_context
def backtest(
    ctx: click.Context,
    symbol:    str,
    market:    str,
    start:     str,
    end:       str,
    min_pump:  float,
) -> None:
    """Replay history and report dump-probability precision."""
    from .backtest import (
        fetch_historical_klines, detect_pumps_in_history,
        compute_outcomes, precision_report,
    )
    cfg      = ctx.obj["cfg"]
    exchange = make_exchange(market, cfg)

    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt   = datetime.strptime(end,   "%Y-%m-%d").replace(tzinfo=timezone.utc)

    console.print(f"[cyan]Fetching 5m klines for {symbol} …[/cyan]")
    klines_5m  = fetch_historical_klines(exchange, symbol, "5m",  start_dt, end_dt)
    console.print(f"[cyan]Fetching 15m klines for {symbol} …[/cyan]")
    klines_15m = fetch_historical_klines(exchange, symbol, "15m", start_dt, end_dt)

    if not klines_5m:
        console.print("[red]No klines fetched. Check symbol and date range.[/red]")
        sys.exit(1)

    console.print(f"[green]Got {len(klines_5m)} x5m, {len(klines_15m)} x15m bars[/green]")
    sigs = detect_pumps_in_history(klines_5m, klines_15m, cfg, symbol, min_pump)
    console.print(f"Detected {len(sigs)} pump signals")

    compute_outcomes(sigs, klines_5m, cfg)
    report = precision_report(sigs, cfg)
    console.print(report)

    # save to DB
    db_path = cfg.get("storage", {}).get("db_path", "signals.db")
    db = SignalDB(db_path)
    for s in sigs:
        from .scoring import Signal as Sig, Features
        pseudo = Sig(
            symbol=s.symbol, price=0, market=market,
            features=s.features,
            pump_score=s.pump_score, dump_probability=s.dump_probability,
            phase=s.phase,
        )
        db.save(pseudo, ts=s.ts)
    db.close()
    console.print(f"[dim]{len(sigs)} signals saved to {db_path}[/dim]")


# ─── calibrate command ────────────────────────────────────────────────────────

@main.command()
@click.option("--symbol",   required=True, help="e.g. BTCUSDT")
@click.option("--market",   default="futures", type=click.Choice(["spot", "futures"]))
@click.option("--start",    required=True, help="Start date YYYY-MM-DD")
@click.option("--end",      required=True, help="End date   YYYY-MM-DD")
@click.option("--min-pump", default=50.0,  type=float)
@click.pass_context
def calibrate(
    ctx: click.Context,
    symbol:   str,
    market:   str,
    start:    str,
    end:      str,
    min_pump: float,
) -> None:
    """Fit logistic weights and write back to config.yaml."""
    from .backtest import (
        fetch_historical_klines, detect_pumps_in_history,
        compute_outcomes, calibrate_weights,
    )
    cfg      = ctx.obj["cfg"]
    cfg_path = ctx.obj["cfg_path"]
    exchange = make_exchange(market, cfg)

    start_dt = datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt   = datetime.strptime(end,   "%Y-%m-%d").replace(tzinfo=timezone.utc)

    console.print(f"[cyan]Fetching klines for calibration ({symbol}) …[/cyan]")
    klines_5m  = fetch_historical_klines(exchange, symbol, "5m",  start_dt, end_dt)
    klines_15m = fetch_historical_klines(exchange, symbol, "15m", start_dt, end_dt)
    sigs = detect_pumps_in_history(klines_5m, klines_15m, cfg, symbol, min_pump)
    compute_outcomes(sigs, klines_5m, cfg)

    try:
        calibrate_weights(sigs, cfg_path)
    except (ValueError, RuntimeError) as exc:
        console.print(f"[red]Calibration failed: {exc}[/red]")
        sys.exit(1)
