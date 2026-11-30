"""Broker client — MetaQuotes SDK wrapper.

Design:
    * Credentials are loaded from ``.env`` (``METAQUOTES_*``) via python-dotenv —
      NEVER hardcoded. ``.env`` is gitignored.
    * Paper (demo) is the default endpoint; live requires an explicit typed
      confirmation phrase.
    * The concrete SDK is injected (``sdk=``) or lazily imported, so this module
      imports cleanly and is unit-testable with a fake backend. Every network
      call goes through :meth:`_call`, which health-checks and auto-reconnects
      with exponential backoff.

The SDK/transport is expected to expose (dict in/out, defensively parsed):
    login(username, password, server) -> truthy session
    ping() -> bool
    account() -> dict
    positions() -> list[dict]
    orders_history(start, end) -> list[dict]
    clock() -> dict
    is_market_open(symbol) -> bool
    place_order(dict) / cancel_order(id) / close_position(symbol) / modify_order(dict)
    historical_bars(symbol, timeframe, start, end) -> list[dict] | DataFrame
    subscribe(channels, symbols, handler) -> subscription handle
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

logger = logging.getLogger("regime_trader.broker")

PAPER_URL = "https://trade.metaquotes.net/terminal?mode=demo"
LIVE_URL = "https://trade.metaquotes.net/terminal"
LIVE_CONFIRM_PHRASE = "YES I UNDERSTAND THE RISKS"

__all__ = [
    "BrokerError", "BrokerConnectionError", "BrokerAuthError", "LiveConfirmationError",
    "AccountInfo", "BrokerPosition", "Clock",
    "BrokerClient", "MetaQuotesClient",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class BrokerError(Exception):
    """Base class for broker errors."""


class BrokerConnectionError(BrokerError):
    """Raised on connectivity/transport failures (triggers reconnect)."""


class BrokerAuthError(BrokerError):
    """Raised when authentication fails (does NOT retry)."""


class LiveConfirmationError(BrokerError):
    """Raised when live trading is requested but not explicitly confirmed."""


# --------------------------------------------------------------------------- #
# Data models
# --------------------------------------------------------------------------- #
@dataclass
class AccountInfo:
    """Broker account snapshot."""

    account_id: str
    balance: float
    equity: float
    margin_used: float
    margin_free: float
    margin_level: float          # equity / margin_used (fraction; 5.0 == 500%)
    currency: str
    buying_power: float
    leverage: float
    is_paper: bool


@dataclass
class BrokerPosition:
    """An open position as reported by the broker."""

    symbol: str
    side: str                    # "LONG" / "SHORT"
    volume: float                # lots
    entry_price: float
    current_price: float
    unrealized_pnl: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    ticket: Optional[str] = None
    opened_at: Optional[Any] = None


@dataclass
class Clock:
    """Market clock snapshot."""

    timestamp: Any
    is_open: bool
    next_open: Optional[Any] = None
    next_close: Optional[Any] = None


# --------------------------------------------------------------------------- #
# Client
# --------------------------------------------------------------------------- #
class BrokerClient:
    """Connection + account wrapper around the MetaQuotes SDK."""

    def __init__(
        self,
        config: dict,
        credentials: Optional[dict] = None,
        sdk: Optional[Any] = None,
        auto_confirm_live: bool = False,
        max_reconnect_attempts: int = 6,
        backoff_base: float = 1.0,
        backoff_factor: float = 2.0,
        backoff_max: float = 30.0,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the client.

        Args:
            config: Parsed ``broker`` settings (``paper_trading``, ``symbols``, ...).
            credentials: Optional pre-loaded credentials; otherwise read from env.
            sdk: Concrete SDK/transport. If None, one is lazily imported on connect.
            auto_confirm_live: Skip the interactive live-trading prompt (for
                automation/tests only — use with extreme care).
            max_reconnect_attempts: Reconnect attempts before giving up.
            backoff_base/backoff_factor/backoff_max: Exponential backoff schedule.
            sleeper: Injectable sleep function (tests pass a no-op).
        """
        self.config = config or {}
        self.paper_trading: bool = bool(self.config.get("paper_trading", True))
        self.base_url = PAPER_URL if self.paper_trading else LIVE_URL
        self.symbols: list[str] = list(self.config.get("symbols", []))

        self.credentials = credentials or self._load_credentials()
        self._sdk = sdk
        self._session: Optional[Any] = None
        self._connected = False

        self.auto_confirm_live = auto_confirm_live
        self.max_reconnect_attempts = int(max_reconnect_attempts)
        self.backoff_base = float(backoff_base)
        self.backoff_factor = float(backoff_factor)
        self.backoff_max = float(backoff_max)
        self._sleep = sleeper

    # ===================================================================== #
    # Credentials
    # ===================================================================== #
    @staticmethod
    def _load_credentials() -> dict:
        """Load MetaQuotes credentials from ``.env`` / environment (never hardcoded)."""
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except Exception:  # noqa: BLE001 - dotenv optional
            pass
        return {
            "username": os.getenv("METAQUOTES_USERNAME"),
            "password": os.getenv("METAQUOTES_PASSWORD"),
            "server": os.getenv("METAQUOTES_SERVER"),
            "paper": os.getenv("METAQUOTES_PAPER", "true").lower() == "true",
        }

    # ===================================================================== #
    # Connection lifecycle
    # ===================================================================== #
    def connect(self) -> "BrokerClient":
        """Confirm (if live), acquire the SDK, authenticate, and health-check.

        Uses exponential backoff on transient connection failures.

        Raises:
            LiveConfirmationError: live mode requested without confirmation.
            BrokerAuthError: credentials rejected.
            BrokerConnectionError: could not connect after all retries.
        """
        if not self.paper_trading:
            self._confirm_live()

        if self._sdk is None:
            self._sdk = self._import_sdk()

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_reconnect_attempts):
            try:
                self._authenticate()
                if not self.health_check():
                    raise BrokerConnectionError("health check failed after login")
                self._connected = True
                logger.info(
                    "Connected to MetaQuotes (%s) as %s",
                    "PAPER" if self.paper_trading else "LIVE", self.credentials.get("username"),
                )
                return self
            except BrokerAuthError:
                raise  # never retry auth failures
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                delay = min(self.backoff_base * (self.backoff_factor ** attempt), self.backoff_max)
                logger.warning(
                    "Connect attempt %d/%d failed: %s — retrying in %.1fs",
                    attempt + 1, self.max_reconnect_attempts, exc, delay,
                )
                self._sleep(delay)
        raise BrokerConnectionError(f"Failed to connect after {self.max_reconnect_attempts} attempts: {last_exc}")

    def disconnect(self) -> None:
        """Close the broker session."""
        try:
            if self._sdk is not None and hasattr(self._sdk, "logout"):
                self._sdk.logout()
        finally:
            self._connected = False
            self._session = None

    def is_connected(self) -> bool:
        """Whether an authenticated session is currently active."""
        return self._connected

    def health_check(self) -> bool:
        """Ping the broker; True if responsive."""
        try:
            if hasattr(self._sdk, "ping"):
                return bool(self._sdk.ping())
            # Fall back to a cheap account read.
            return self._sdk.account() is not None
        except Exception as exc:  # noqa: BLE001
            logger.debug("health_check failed: %s", exc)
            return False

    def _authenticate(self) -> None:
        if self._sdk is None:
            raise BrokerConnectionError("no SDK/transport configured")
        creds = self.credentials
        if not creds.get("username") or not creds.get("password"):
            raise BrokerAuthError("missing METAQUOTES_USERNAME / METAQUOTES_PASSWORD in environment")
        try:
            self._session = self._sdk.login(creds["username"], creds["password"], creds.get("server"))
        except Exception as exc:  # noqa: BLE001
            # Treat explicit auth rejections as non-retryable.
            if "auth" in str(exc).lower() or "login" in str(exc).lower() or "credential" in str(exc).lower():
                raise BrokerAuthError(str(exc)) from exc
            raise BrokerConnectionError(str(exc)) from exc
        if not self._session:
            raise BrokerAuthError("login returned no session (bad credentials?)")

    def _confirm_live(self) -> None:
        """Require an explicit typed confirmation before enabling live trading."""
        if self.auto_confirm_live or os.getenv("REGIME_TRADER_CONFIRM_LIVE") == LIVE_CONFIRM_PHRASE:
            logger.warning("LIVE trading auto-confirmed via flag/env.")
            return
        if not sys.stdin or not sys.stdin.isatty():
            raise LiveConfirmationError(
                "LIVE trading requires interactive confirmation, but no TTY is attached. "
                f"Set REGIME_TRADER_CONFIRM_LIVE='{LIVE_CONFIRM_PHRASE}' to proceed unattended."
            )
        try:
            answer = input(f"LIVE TRADING MODE. Type '{LIVE_CONFIRM_PHRASE}' to confirm: ").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise LiveConfirmationError(
                "LIVE trading confirmation could not be read (no interactive input). "
                f"Set REGIME_TRADER_CONFIRM_LIVE='{LIVE_CONFIRM_PHRASE}' to proceed unattended."
            ) from exc
        if answer != LIVE_CONFIRM_PHRASE:
            raise LiveConfirmationError("Live trading not confirmed; aborting.")

    @staticmethod
    def _import_sdk() -> Any:
        """Lazily import the MetaQuotes SDK; raise a clear error if unavailable."""
        try:
            import metaquotes  # type: ignore

            return metaquotes.Client()  # pragma: no cover - depends on real SDK
        except Exception as exc:  # noqa: BLE001
            raise BrokerConnectionError(
                "MetaQuotes SDK not available. Install 'metaquotes-py'/'metaquotes-trade-api' or "
                "inject a transport via BrokerClient(sdk=...)."
            ) from exc

    # ===================================================================== #
    # Auto-reconnect wrapper
    # ===================================================================== #
    def _call(self, fn: Callable[[], Any], *, retries: Optional[int] = None) -> Any:
        """Execute an SDK call, reconnecting with backoff on connection errors."""
        attempts = self.max_reconnect_attempts if retries is None else retries
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                return fn()
            except BrokerAuthError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                self._connected = False
                delay = min(self.backoff_base * (self.backoff_factor ** attempt), self.backoff_max)
                logger.warning("SDK call failed (%s); reconnecting in %.1fs", exc, delay)
                self._sleep(delay)
                try:
                    self._authenticate()
                    self._connected = True
                except BrokerAuthError:
                    raise
                except Exception:  # noqa: BLE001
                    continue
        raise BrokerConnectionError(f"SDK call failed after {attempts} attempts: {last_exc}")

    # ===================================================================== #
    # Account / market queries
    # ===================================================================== #
    def get_account(self) -> AccountInfo:
        """Fetch the current account snapshot."""
        raw = self._call(lambda: self._sdk.account())
        return self._parse_account(raw)

    def account_info(self) -> AccountInfo:
        """Alias for :meth:`get_account` (back-compat)."""
        return self.get_account()

    def get_positions(self) -> list[BrokerPosition]:
        """List all open positions."""
        raw = self._call(lambda: self._sdk.positions()) or []
        return [self._parse_position(p) for p in raw]

    def get_order_history(self, start: Any = None, end: Any = None) -> list[dict]:
        """Return historical orders between ``start`` and ``end``."""
        return self._call(lambda: self._sdk.orders_history(start, end)) or []

    def get_clock(self) -> Clock:
        """Return the market clock snapshot."""
        raw = self._call(lambda: self._sdk.clock()) or {}
        return Clock(
            timestamp=raw.get("timestamp"),
            is_open=bool(raw.get("is_open", False)),
            next_open=raw.get("next_open"),
            next_close=raw.get("next_close"),
        )

    def is_market_open(self, symbol: Optional[str] = None) -> bool:
        """Whether the market (optionally for ``symbol``) is currently open."""
        if hasattr(self._sdk, "is_market_open"):
            return bool(self._call(lambda: self._sdk.is_market_open(symbol)))
        return self.get_clock().is_open

    def get_available_margin(self) -> float:
        """Free margin available for new positions."""
        return self.get_account().margin_free

    def symbol_info(self, symbol: str) -> dict:
        """Contract specification/metadata for a symbol."""
        return self._call(lambda: self._sdk.symbol_info(symbol)) if hasattr(self._sdk, "symbol_info") else {}

    def raw_sdk(self) -> Any:
        """Escape hatch: the underlying SDK/transport (used by executor/tracker)."""
        return self._sdk

    # ===================================================================== #
    # Parsing helpers (defensive dict -> dataclass)
    # ===================================================================== #
    @staticmethod
    def _parse_account(raw: dict) -> AccountInfo:
        raw = raw or {}
        equity = float(raw.get("equity", raw.get("balance", 0.0)))
        margin_used = float(raw.get("margin", raw.get("margin_used", 0.0)))
        margin_free = float(raw.get("margin_free", raw.get("free_margin", equity - margin_used)))
        margin_level = float(raw.get("margin_level", (equity / margin_used) if margin_used else 999.0))
        return AccountInfo(
            account_id=str(raw.get("login", raw.get("account_id", "unknown"))),
            balance=float(raw.get("balance", equity)),
            equity=equity,
            margin_used=margin_used,
            margin_free=margin_free,
            margin_level=margin_level,
            currency=str(raw.get("currency", "USD")),
            buying_power=float(raw.get("buying_power", margin_free)),
            leverage=float(raw.get("leverage", 1.0)),
            is_paper=bool(raw.get("is_paper", raw.get("demo", True))),
        )

    @staticmethod
    def _parse_position(raw: dict) -> BrokerPosition:
        raw = raw or {}
        vol = float(raw.get("volume", raw.get("lots", 0.0)))
        side = raw.get("side")
        if side is None:
            side = "LONG" if raw.get("type", 0) in (0, "buy", "BUY", "long") else "SHORT"
        return BrokerPosition(
            symbol=str(raw.get("symbol")),
            side=str(side).upper(),
            volume=vol,
            entry_price=float(raw.get("price_open", raw.get("entry_price", 0.0))),
            current_price=float(raw.get("price_current", raw.get("current_price", 0.0))),
            unrealized_pnl=float(raw.get("profit", raw.get("unrealized_pnl", 0.0))),
            stop_loss=raw.get("sl", raw.get("stop_loss")),
            take_profit=raw.get("tp", raw.get("take_profit")),
            ticket=str(raw.get("ticket")) if raw.get("ticket") is not None else None,
            opened_at=raw.get("time", raw.get("opened_at")),
        )


# Back-compat alias (the class name used across the codebase).
MetaQuotesClient = BrokerClient
