"""SQLite persistence for scan signals."""

from __future__ import annotations

import sqlite3
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from .scoring import Signal

log = logging.getLogger(__name__)

DDL = """
CREATE TABLE IF NOT EXISTS signals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT    NOT NULL,
    symbol          TEXT    NOT NULL,
    market          TEXT    NOT NULL,
    price           REAL,
    vel_5m          REAL,
    vel_15m         REAL,
    vel_1h          REAL,
    vel_4h          REAL,
    vol_zscore      REAL,
    volume_fade     REAL,
    rsi_5m          REAL,
    rsi_15m         REAL,
    extension_pct   REAL,
    taker_buy       REAL,
    wick_ratio      REAL,
    pump_mag        REAL,
    dist_from_high  REAL,
    funding_rate    REAL,
    oi_change       REAL,
    book_imbalance  REAL,
    pump_score      REAL,
    dump_probability REAL,
    phase           TEXT,
    notes           TEXT
);
CREATE INDEX IF NOT EXISTS idx_signals_ts     ON signals(ts);
CREATE INDEX IF NOT EXISTS idx_signals_symbol ON signals(symbol);
"""


class SignalDB:
    def __init__(self, db_path: str | Path):
        self._path = str(db_path)
        self._con  = sqlite3.connect(self._path, check_same_thread=False)
        self._con.executescript(DDL)
        self._con.commit()

    def save(self, sig: Signal, ts: datetime | None = None) -> None:
        if ts is None:
            ts = datetime.now(timezone.utc)
        f = sig.features
        self._con.execute(
            """
            INSERT INTO signals
              (ts, symbol, market, price,
               vel_5m, vel_15m, vel_1h, vel_4h,
               vol_zscore, volume_fade,
               rsi_5m, rsi_15m, extension_pct,
               taker_buy, wick_ratio, pump_mag, dist_from_high,
               funding_rate, oi_change, book_imbalance,
               pump_score, dump_probability, phase, notes)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                ts.isoformat(),
                sig.symbol, sig.market, sig.price,
                f.vel_5m, f.vel_15m, f.vel_1h, f.vel_4h,
                f.vol_zscore, f.volume_fade,
                f.rsi_5m, f.rsi_15m, f.extension_pct,
                f.taker_buy, f.wick_ratio, f.pump_mag, f.dist_from_high,
                f.funding_rate, f.oi_change, f.book_imbalance,
                sig.pump_score, sig.dump_probability,
                sig.phase, json.dumps(sig.notes),
            ),
        )
        self._con.commit()

    def save_many(self, signals: list[Signal], ts: datetime | None = None) -> None:
        for sig in signals:
            try:
                self.save(sig, ts)
            except Exception as exc:
                log.warning("DB save failed for %s: %s", sig.symbol, exc)

    def fetch_signals(
        self,
        symbol:  str | None = None,
        since:   str | None = None,  # ISO timestamp
        limit:   int = 500,
    ) -> list[dict]:
        clauses, params = [], []
        if symbol:
            clauses.append("symbol = ?")
            params.append(symbol)
        if since:
            clauses.append("ts >= ?")
            params.append(since)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(limit)
        cur = self._con.execute(
            f"SELECT * FROM signals {where} ORDER BY ts DESC LIMIT ?", params
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        self._con.close()
