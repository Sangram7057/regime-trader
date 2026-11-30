"""Structured JSON logging with rotating per-category files.

Configures four rotating log files (10 MB each, ~30 rotations retained):
    * ``main.log``   — everything (catch-all),
    * ``trades.log`` — order/fill events,
    * ``alerts.log`` — dispatched alerts,
    * ``regime.log`` — regime detections/changes.

Every JSON entry carries a shared runtime context — timestamp, regime,
probability, equity, positions, daily_pnl — set by the trading loop via
:func:`set_log_context`, so any log line reflects the state at the time.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Optional

__all__ = ["configure_logging", "get_logger", "set_log_context", "clear_log_context", "StructuredLogger"]

MAX_BYTES = 10 * 1024 * 1024   # 10 MB per file
BACKUP_COUNT = 30              # keep ~30 rotations (retention)

# Shared runtime context merged into every JSON record.
_CONTEXT: dict[str, Any] = {}
# Standard LogRecord attributes we never serialize as "extra" fields.
_STD_ATTRS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()) | {"message", "asctime"}


def set_log_context(**fields: Any) -> None:
    """Update the shared context injected into every subsequent log entry."""
    _CONTEXT.update({k: v for k, v in fields.items() if v is not None})


def clear_log_context() -> None:
    """Clear the shared log context."""
    _CONTEXT.clear()


class JsonFormatter(logging.Formatter):
    """Format records as single-line JSON with merged context + extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Shared runtime context (regime/probability/equity/positions/daily_pnl).
        for key in ("regime", "probability", "equity", "positions", "daily_pnl"):
            if key in _CONTEXT:
                payload[key] = _CONTEXT[key]
        # Any other shared context.
        for k, v in _CONTEXT.items():
            payload.setdefault(k, v)
        # Per-record structured fields passed via extra={"context": {...}}.
        ctx = getattr(record, "context", None)
        if isinstance(ctx, dict):
            payload.update(ctx)
        # Any other ad-hoc extras.
        for k, v in record.__dict__.items():
            if k not in _STD_ATTRS and k != "context":
                payload.setdefault(k, v)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class _ConsoleFormatter(logging.Formatter):
    """Human-readable console formatter (JSON goes to files)."""

    def __init__(self) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")


def _rotating_handler(path: Path, level: int = logging.INFO) -> RotatingFileHandler:
    handler = RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    handler.setLevel(level)
    return handler


def configure_logging(config: Optional[dict] = None, log_dir: Optional[Path] = None,
                      console: bool = True, level: int = logging.INFO) -> dict[str, logging.Logger]:
    """Configure the four rotating JSON loggers plus an optional console.

    Layout:
        ``regime_trader``          -> main.log (+ console)   [catch-all]
        ``regime_trader.trades``   -> trades.log (+ propagate to main)
        ``regime_trader.alerts``   -> alerts.log (+ propagate to main)
        ``regime_trader.regime``   -> regime.log (+ propagate to main)

    Returns:
        Mapping of ``{"main"|"trades"|"alerts"|"regime": Logger}``.
    """
    log_dir = Path(log_dir or (config or {}).get("log_dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger("regime_trader")
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(_rotating_handler(log_dir / "main.log", level))
    if console:
        ch = logging.StreamHandler()
        ch.setFormatter(_ConsoleFormatter())
        ch.setLevel(level)
        root.addHandler(ch)

    loggers = {"main": root}
    for name, filename in (("trades", "trades.log"), ("alerts", "alerts.log"), ("regime", "regime.log")):
        lg = logging.getLogger(f"regime_trader.{name}")
        lg.setLevel(level)
        lg.handlers.clear()
        lg.addHandler(_rotating_handler(log_dir / filename, level))
        lg.propagate = True  # also lands in main.log via the root logger
        loggers[name] = lg
    root.info("Logging configured (dir=%s)", log_dir)
    return loggers


def get_logger(name: str, config: Optional[dict] = None) -> logging.Logger:
    """Return a logger under the ``regime_trader`` namespace."""
    if not name.startswith("regime_trader"):
        name = f"regime_trader.{name}"
    return logging.getLogger(name)


class StructuredLogger:
    """Convenience wrapper emitting structured records to the right file."""

    def __init__(self, name: str = "regime_trader", config: Optional[dict] = None) -> None:
        self.config = config or {}
        self.main = get_logger(name)
        self.trades = get_logger("regime_trader.trades")
        self.regime = get_logger("regime_trader.regime")
        self.alerts = get_logger("regime_trader.alerts")

    def log_event(self, event: str, level: str = "info", **fields: Any) -> None:
        """Emit a structured event to the main log."""
        self.main.log(logging.getLevelName(level.upper()), event, extra={"context": fields})

    def log_trade(self, message: str, **fields: Any) -> None:
        """Emit a structured trade record to trades.log."""
        self.trades.info(message, extra={"context": fields})

    def log_regime(self, message: str, **fields: Any) -> None:
        """Emit a structured regime record to regime.log."""
        self.regime.info(message, extra={"context": fields})

    def log_alert(self, message: str, level: str = "warning", **fields: Any) -> None:
        """Emit a structured alert record to alerts.log."""
        self.alerts.log(logging.getLevelName(level.upper()), message, extra={"context": fields})
