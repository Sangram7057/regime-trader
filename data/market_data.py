"""Market data: real-time and historical fetching with graceful gap handling.

Provides historical OHLCV bars for training/backtests and real-time bar/quote
streams for live trading, normalizing broker responses into pandas structures.
Market gaps (weekends, holidays, halts) are handled gracefully — never fabricated
— and flagged so downstream code can reason about them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from broker.metaquotes_client import BrokerClient

logger = logging.getLogger("regime_trader.data")

# Map human timeframes to the SDK's resolution tokens.
TIMEFRAME_MAP = {
    "1Min": "M1", "5Min": "M5", "15Min": "M15", "30Min": "M30",
    "1Hour": "H1", "4Hour": "H4", "1Day": "D1", "1Week": "W1",
}
# Expected pandas frequency per timeframe (for gap detection).
FREQ_MAP = {"1Day": "B", "1Week": "W-FRI", "1Hour": "H", "4Hour": "4H", "1Min": "T"}


@dataclass
class Quote:
    """A bid/ask quote snapshot."""

    symbol: str
    bid: float
    ask: float
    timestamp: Any

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @property
    def mid(self) -> float:
        return (self.ask + self.bid) / 2.0

    @property
    def spread_pct(self) -> float:
        return self.spread / self.mid if self.mid else 0.0


@dataclass
class Snapshot:
    """Latest bar + quote for a symbol."""

    symbol: str
    latest_bar: Optional[pd.Series]
    latest_quote: Optional[Quote]


class MarketData:
    """Fetches historical and real-time market data via the broker SDK."""

    def __init__(self, client: BrokerClient, config: Optional[dict] = None) -> None:
        """Initialize with a broker client and ``broker`` config.

        Args:
            client: Connected broker client.
            config: Parsed ``broker`` settings (``symbols``, ``timeframe``).
        """
        self.client = client
        self.sdk = client.raw_sdk()
        self.config = config or {}
        self.default_timeframe: str = str(self.config.get("timeframe", "1Day"))
        self._bar_subs: list[Any] = []
        self._quote_subs: list[Any] = []

    # ===================================================================== #
    # Historical
    # ===================================================================== #
    def get_historical_bars(
        self, symbol: str, timeframe: Optional[str] = None,
        start: Optional[Any] = None, end: Optional[Any] = None,
        handle_gaps: bool = True,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV bars as a DataFrame indexed by timestamp.

        Args:
            symbol: Instrument.
            timeframe: Bar resolution; defaults to the configured timeframe.
            start / end: Inclusive date bounds.
            handle_gaps: If True, sort/dedupe and flag session gaps.

        Returns:
            OHLCV frame (columns: open, high, low, close, volume) + a ``gap`` flag.
        """
        tf = timeframe or self.default_timeframe
        raw = self.client._call(lambda: self.sdk.historical_bars(symbol, TIMEFRAME_MAP.get(tf, tf), start, end))
        df = self._to_frame(raw)
        if handle_gaps and not df.empty:
            df = self._handle_gaps(df, tf)
        return df

    def history(self, symbol: str, timeframe: Optional[str] = None, start=None, end=None, bars=None) -> pd.DataFrame:
        """Back-compat alias for :meth:`get_historical_bars`."""
        df = self.get_historical_bars(symbol, timeframe, start, end)
        return df.tail(bars) if bars else df

    # ===================================================================== #
    # Real-time subscriptions
    # ===================================================================== #
    def subscribe_bars(
        self, symbols: list[str], timeframe: Optional[str], callback: Callable[[str, pd.Series], None]
    ) -> None:
        """Subscribe to real-time bar updates via WebSocket."""
        tf = timeframe or self.default_timeframe

        def handler(msg: dict) -> None:
            try:
                callback(msg.get("symbol"), self._bar_series(msg))
            except Exception as exc:  # noqa: BLE001
                logger.error("bar callback failed: %s", exc)

        sub = self.sdk.subscribe(["bars"], {"symbols": symbols, "timeframe": TIMEFRAME_MAP.get(tf, tf)}, handler)
        self._bar_subs.append(sub)
        logger.info("Subscribed to bars for %s (%s)", symbols, tf)

    def subscribe_quotes(self, symbols: list[str], callback: Callable[[Quote], None]) -> None:
        """Subscribe to real-time quotes (for spread checks) via WebSocket."""

        def handler(msg: dict) -> None:
            try:
                callback(self._quote(msg))
            except Exception as exc:  # noqa: BLE001
                logger.error("quote callback failed: %s", exc)

        sub = self.sdk.subscribe(["quotes"], {"symbols": symbols}, handler)
        self._quote_subs.append(sub)
        logger.info("Subscribed to quotes for %s", symbols)

    def unsubscribe_all(self) -> None:
        """Close all bar/quote subscriptions."""
        for sub in self._bar_subs + self._quote_subs:
            if hasattr(sub, "close"):
                sub.close()
        self._bar_subs.clear()
        self._quote_subs.clear()

    # ===================================================================== #
    # Latest snapshots
    # ===================================================================== #
    def get_latest_bar(self, symbol: str, timeframe: Optional[str] = None) -> Optional[pd.Series]:
        """Return the most recent completed bar for a symbol."""
        df = self.get_historical_bars(symbol, timeframe, handle_gaps=False)
        return None if df.empty else df.iloc[-1]

    def get_latest_quote(self, symbol: str) -> Optional[Quote]:
        """Return the latest bid/ask quote for a symbol."""
        raw = self.client._call(lambda: self.sdk.latest_quote(symbol)) if hasattr(self.sdk, "latest_quote") else None
        return self._quote(raw) if raw else None

    def latest_price(self, symbol: str) -> Optional[float]:
        """Latest mid price (or close) for a symbol."""
        q = self.get_latest_quote(symbol)
        if q is not None:
            return q.mid
        bar = self.get_latest_bar(symbol)
        return float(bar["close"]) if bar is not None else None

    def get_snapshot(self, symbol: str, timeframe: Optional[str] = None) -> Snapshot:
        """Return the latest bar + quote for a symbol."""
        return Snapshot(symbol, self.get_latest_bar(symbol, timeframe), self.get_latest_quote(symbol))

    # ===================================================================== #
    # Parsing & gap handling
    # ===================================================================== #
    @staticmethod
    def _to_frame(raw: Any) -> pd.DataFrame:
        """Normalize SDK bar payloads (list[dict] or DataFrame) to OHLCV."""
        if raw is None:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        if isinstance(raw, pd.DataFrame):
            df = raw.copy()
        else:
            df = pd.DataFrame(list(raw))
        if df.empty:
            return df
        df.columns = [c.lower() for c in df.columns]
        # Establish a datetime index.
        for tcol in ("timestamp", "time", "date", "datetime"):
            if tcol in df.columns:
                df[tcol] = pd.to_datetime(df[tcol], utc=False, errors="coerce")
                df = df.set_index(tcol)
                break
        df.index = pd.DatetimeIndex(df.index)
        keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
        return df[keep].sort_index()

    @staticmethod
    def _handle_gaps(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Sort/dedupe and flag session gaps without fabricating bars.

        Weekends/holidays/halts leave real gaps in the index; we do NOT synthesize
        rows (that would inject fake prices). Instead we drop duplicate timestamps
        and add a boolean ``gap`` column marking bars preceded by a larger-than-
        expected time delta, so feature/HMM code can treat them explicitly.
        """
        df = df[~df.index.duplicated(keep="last")].sort_index()
        deltas = df.index.to_series().diff()
        median = deltas.median()
        if pd.isna(median) or median == pd.Timedelta(0):
            df["gap"] = False
        else:
            # A gap is a delta more than ~1.5x the typical spacing (skips weekends/holidays).
            df["gap"] = deltas > (median * 1.5)
        n_gaps = int(df["gap"].sum())
        if n_gaps:
            logger.debug("%s: %d session gaps flagged (weekends/holidays/halts)", timeframe, n_gaps)
        return df

    @staticmethod
    def _bar_series(msg: dict) -> pd.Series:
        ts = msg.get("timestamp", msg.get("time"))
        return pd.Series(
            {k: float(msg.get(k)) for k in ("open", "high", "low", "close", "volume") if k in msg},
            name=pd.Timestamp(ts) if ts is not None else None,
        )

    @staticmethod
    def _quote(msg: dict) -> Quote:
        return Quote(
            symbol=msg.get("symbol"),
            bid=float(msg.get("bid", 0.0)),
            ask=float(msg.get("ask", 0.0)),
            timestamp=msg.get("timestamp", msg.get("time")),
        )
