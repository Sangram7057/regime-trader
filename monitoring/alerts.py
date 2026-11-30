"""Alerts for critical events — console, log file, email, and webhook.

Triggers: regime change, circuit breaker, large P&L, data feed down, API lost,
HMM retrained, flicker exceeded. Delivery goes to the console and ``alerts.log``
always, and to email / webhook when configured. Each event *type* is rate-limited
to at most one alert per 15 minutes (configurable).
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from enum import Enum
from typing import Optional

from .logger import get_logger

logger = get_logger("regime_trader.alerts")


class AlertLevel(Enum):
    """Severity levels for alerts."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertType(Enum):
    """Event categories (each is independently rate-limited)."""

    REGIME_CHANGE = "regime_change"
    CIRCUIT_BREAKER = "circuit_breaker"
    LARGE_PNL = "large_pnl"
    DATA_FEED_DOWN = "data_feed_down"
    API_LOST = "api_lost"
    HMM_RETRAINED = "hmm_retrained"
    FLICKER_EXCEEDED = "flicker_exceeded"


class AlertManager:
    """Sends rate-limited alerts across console, log, email, and webhook."""

    def __init__(self, config: Optional[dict] = None, credentials: Optional[dict] = None,
                 clock=time.time) -> None:
        """Initialize the alert manager.

        Args:
            config: Parsed ``monitoring`` settings (``alert_rate_limit_minutes``).
            credentials: Optional dict with ``smtp`` / ``webhook`` sections.
            clock: Injectable time source (tests pass a fake).
        """
        self.config = config or {}
        self.credentials = credentials or {}
        self._now = clock
        self.rate_limit_seconds = float(self.config.get("alert_rate_limit_minutes", 15)) * 60.0
        self._last_sent: dict[str, float] = {}

    # ===================================================================== #
    # Core dispatch
    # ===================================================================== #
    def send(self, subject: str, message: str, level: AlertLevel = AlertLevel.INFO,
             event_type: Optional[AlertType] = None) -> bool:
        """Dispatch an alert across all channels, honoring the rate limit.

        Returns:
            True if the alert was dispatched, False if suppressed by rate limiting.
        """
        key = event_type.value if event_type else subject
        if self._is_rate_limited(key):
            logger.debug("alert '%s' suppressed (rate-limited)", key)
            return False
        self._last_sent[key] = self._now()

        # Always: console + alerts.log.
        self._console(subject, message, level)
        logger.log(self._log_level(level), "ALERT %s | %s", subject, message,
                   extra={"context": {"alert_type": key, "level": level.value}})
        # Optional channels (best-effort).
        self.send_email(subject, message)
        self.send_webhook({"subject": subject, "message": message, "level": level.value, "type": key})
        return True

    # ===================================================================== #
    # Trigger helpers (one per event type)
    # ===================================================================== #
    def regime_change(self, symbol: str, old: str, new: str, probability: float) -> bool:
        return self.send(
            f"Regime change: {symbol} {old} -> {new}",
            f"{symbol} regime changed {old} -> {new} (p={probability:.0%})",
            AlertLevel.WARNING, AlertType.REGIME_CHANGE,
        )

    def circuit_breaker(self, breaker: str, drawdown: float, equity: float) -> bool:
        return self.send(
            f"CIRCUIT BREAKER: {breaker}",
            f"{breaker} fired at dd={drawdown:.2%}, equity=${equity:,.2f}",
            AlertLevel.CRITICAL, AlertType.CIRCUIT_BREAKER,
        )

    def large_pnl(self, pnl: float, pct: float) -> bool:
        return self.send(
            f"Large P&L move: {pct:+.2%}",
            f"Portfolio moved ${pnl:,.2f} ({pct:+.2%}).",
            AlertLevel.WARNING, AlertType.LARGE_PNL,
        )

    def data_feed_down(self, detail: str = "") -> bool:
        return self.send("Data feed down", f"Market data feed interrupted. {detail}".strip(),
                         AlertLevel.CRITICAL, AlertType.DATA_FEED_DOWN)

    def api_lost(self, detail: str = "") -> bool:
        return self.send("Broker API connection lost", f"MetaQuotes API unreachable. {detail}".strip(),
                         AlertLevel.CRITICAL, AlertType.API_LOST)

    def hmm_retrained(self, symbol: str, n_regimes: int, bic: float) -> bool:
        return self.send(f"HMM retrained: {symbol}", f"{symbol} retrained (n={n_regimes}, BIC={bic:.1f}).",
                         AlertLevel.INFO, AlertType.HMM_RETRAINED)

    def flicker_exceeded(self, symbol: str, rate: int, threshold: int) -> bool:
        return self.send(f"Flicker exceeded: {symbol}",
                         f"{symbol} regime flicker {rate}/window > {threshold}: uncertainty mode.",
                         AlertLevel.WARNING, AlertType.FLICKER_EXCEEDED)

    # ===================================================================== #
    # Channels
    # ===================================================================== #
    @staticmethod
    def _console(subject: str, message: str, level: AlertLevel) -> None:
        line = f"[ALERT/{level.value.upper()}] {subject} - {message}"
        try:
            print(line)
        except UnicodeEncodeError:  # non-UTF console
            print(line.encode("ascii", "replace").decode("ascii"))

    def send_email(self, subject: str, message: str) -> bool:
        """Send an alert via SMTP if credentials are configured (best-effort)."""
        smtp = (self.credentials or {}).get("smtp")
        if not smtp or not smtp.get("host"):
            return False
        try:
            import smtplib
            from email.mime.text import MIMEText

            msg = MIMEText(message)
            msg["Subject"] = f"[regime-trader] {subject}"
            msg["From"] = smtp.get("from_addr", smtp.get("username", ""))
            msg["To"] = smtp.get("to_addr", "")
            with smtplib.SMTP(smtp["host"], int(smtp.get("port", 587)), timeout=10) as server:
                server.starttls()
                if smtp.get("username"):
                    server.login(smtp["username"], smtp.get("password", ""))
                server.sendmail(msg["From"], [msg["To"]], msg.as_string())
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("email alert failed: %s", exc)
            return False

    def send_webhook(self, payload: dict) -> bool:
        """POST an alert to a webhook if configured (best-effort)."""
        webhook = (self.credentials or {}).get("webhook")
        url = webhook.get("url") if webhook else None
        if not url:
            return False
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)  # noqa: S310 - configured URL
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("webhook alert failed: %s", exc)
            return False

    # ===================================================================== #
    # Rate limiting
    # ===================================================================== #
    def _is_rate_limited(self, key: str) -> bool:
        last = self._last_sent.get(key)
        return last is not None and (self._now() - last) < self.rate_limit_seconds

    @staticmethod
    def _log_level(level: AlertLevel) -> int:
        return {"info": logging.INFO, "warning": logging.WARNING, "critical": logging.CRITICAL}[level.value]
