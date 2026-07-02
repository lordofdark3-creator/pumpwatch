"""Alert dispatch (Telegram) with per-symbol deduplication."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

import requests

from .scoring import Signal

log = logging.getLogger(__name__)


class AlertManager:
    def __init__(
        self,
        threshold:   float = 70.0,
        dedup_hours: float = 1.0,
        telegram:    bool  = False,
    ):
        self._threshold   = threshold
        self._dedup_secs  = dedup_hours * 3600
        self._telegram    = telegram
        self._last_alerted: dict[str, float] = {}  # symbol → epoch

        self._bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self._chat_id   = os.environ.get("TELEGRAM_CHAT_ID", "")

        if telegram and (not self._bot_token or not self._chat_id):
            log.warning(
                "Telegram enabled but TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set"
            )

    def _should_alert(self, sym: str) -> bool:
        now  = time.monotonic()
        last = self._last_alerted.get(sym, 0)
        return (now - last) >= self._dedup_secs

    def process(self, signals: list[Signal]) -> list[Signal]:
        """Filter eligible signals, fire alerts, return those that were alerted."""
        alerted = []
        for sig in signals:
            if sig.dump_probability < self._threshold:
                continue
            if not self._should_alert(sig.symbol):
                continue
            self._last_alerted[sig.symbol] = time.monotonic()
            self._dispatch(sig)
            alerted.append(sig)
        return alerted

    def _dispatch(self, sig: Signal) -> None:
        msg = self._format(sig)
        log.info("ALERT: %s", msg)
        if self._telegram:
            self._send_telegram(msg)

    @staticmethod
    def _format(sig: Signal) -> str:
        f    = sig.features
        ts   = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        rsi  = f"{f.rsi_5m:.0f}" if f.rsi_5m is not None else "n/a"
        ext  = f"{f.extension_pct:.1f}%" if f.extension_pct is not None else "n/a"
        note = ", ".join(sig.notes) if sig.notes else "—"
        return (
            f"🚨 PUMPWATCH ALERT [{ts}]\n"
            f"Symbol   : {sig.symbol} ({sig.market})\n"
            f"Price    : {sig.price:.6g}\n"
            f"Phase    : {sig.phase}\n"
            f"Pump score : {sig.pump_score:.0f}/100\n"
            f"Dump prob  : {sig.dump_probability:.0f}%\n"
            f"RSI 5m   : {rsi}\n"
            f"Extension: {ext}\n"
            f"Notes    : {note}\n"
            "⚠️ Not financial advice — shorting pumps carries short-squeeze risk."
        )

    def _send_telegram(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        try:
            r = requests.post(
                url,
                json={"chat_id": self._chat_id, "text": text},
                timeout=10,
            )
            if not r.ok:
                log.warning("Telegram send failed: %s %s", r.status_code, r.text[:200])
        except requests.RequestException as exc:
            log.warning("Telegram request error: %s", exc)
