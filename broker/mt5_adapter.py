"""MetaTrader5 transport adapter for :class:`~broker.metaquotes_client.BrokerClient`.

The official ``MetaTrader5`` package talks to a locally-installed MT5 terminal via
IPC. This adapter wraps it in the small dict-in/dict-out interface that
``BrokerClient`` expects, so ``BrokerClient(sdk=MT5Adapter())`` drives real
(demo or live) trades through the whole regime-trader pipeline.

Notes:
    * MT5 has no push/WebSocket API — real-time updates are obtained by polling
      (``historical_bars`` tail, ``positions``). ``subscribe`` is therefore a
      no-op handle; the main loop polls for new completed bars.
    * "LIMIT" orders are executed as marketable DEALs with a deviation cap
      (matching the ±0.1% intent); MT5 pending BUY_LIMIT/SELL_LIMIT semantics do
      not map to a marketable limit, and DEAL+deviation is the realistic path.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger("regime_trader.mt5")

try:
    import MetaTrader5 as mt5  # type: ignore

    _HAVE_MT5 = True
except Exception:  # noqa: BLE001
    mt5 = None  # type: ignore
    _HAVE_MT5 = False


class MT5Adapter:
    """Adapts the ``MetaTrader5`` package to the BrokerClient SDK interface."""

    def __init__(self, terminal_path: Optional[str] = None, deviation: int = 30) -> None:
        if not _HAVE_MT5:
            raise ImportError("MetaTrader5 package is not installed (pip install MetaTrader5).")
        self.terminal_path = terminal_path
        self.deviation = int(deviation)
        self._tf_map = {
            "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1, "W1": mt5.TIMEFRAME_W1,
        }

    # ------------------------------------------------------------------ #
    # Connection
    # ------------------------------------------------------------------ #
    def login(self, username: str, password: str, server: Optional[str] = None) -> Any:
        initialized = mt5.initialize(path=self.terminal_path) if self.terminal_path else mt5.initialize()
        if not initialized:
            raise ConnectionError(f"mt5.initialize failed: {mt5.last_error()}")
        ok = mt5.login(int(username), password=password, server=server or "MetaQuotes-Demo")
        if not ok:
            raise ConnectionError(f"login failed: {mt5.last_error()}")
        info = mt5.account_info()
        return info._asdict() if info else None

    def logout(self) -> None:
        mt5.shutdown()

    def ping(self) -> bool:
        ti = mt5.terminal_info()
        return bool(ti and ti.connected)

    # ------------------------------------------------------------------ #
    # Account / positions
    # ------------------------------------------------------------------ #
    def account(self) -> dict:
        a = mt5.account_info()
        if a is None:
            raise ConnectionError(f"account_info failed: {mt5.last_error()}")
        d = a._asdict()
        return {
            "login": d["login"],
            "balance": d["balance"],
            "equity": d["equity"],
            "margin": d["margin"],                 # used margin
            "margin_free": d["margin_free"],
            "currency": d["currency"],
            "leverage": d["leverage"],
            "buying_power": d["margin_free"],
            "is_paper": d["trade_mode"] in (0, 1),  # 0=DEMO, 1=CONTEST
            # margin_level left unset so BrokerClient computes equity/margin fraction
        }

    def positions(self) -> list[dict]:
        pos = mt5.positions_get() or []
        return [
            {
                "symbol": p.symbol, "type": p.type, "volume": p.volume,
                "price_open": p.price_open, "price_current": p.price_current,
                "profit": p.profit, "sl": p.sl or None, "tp": p.tp or None,
                "ticket": p.ticket, "time": p.time,
            }
            for p in pos
        ]

    def orders_history(self, start: Any = None, end: Any = None) -> list[dict]:
        import datetime as _dt

        start = start or _dt.datetime(2000, 1, 1)
        end = end or _dt.datetime.now()
        deals = mt5.history_deals_get(start, end) or []
        return [d._asdict() for d in deals]

    # ------------------------------------------------------------------ #
    # Market info
    # ------------------------------------------------------------------ #
    def clock(self) -> dict:
        import datetime as _dt

        ti = mt5.terminal_info()
        return {"timestamp": _dt.datetime.now(), "is_open": bool(ti and ti.trade_allowed)}

    def is_market_open(self, symbol: Optional[str] = None) -> bool:
        if symbol is None:
            ti = mt5.terminal_info()
            return bool(ti and ti.trade_allowed)
        info = mt5.symbol_info(symbol)
        if info is None:
            return False
        # FULL trading mode + a recent tick implies an open session.
        tick = mt5.symbol_info_tick(symbol)
        return bool(info.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL and tick and tick.time)

    def symbol_info(self, symbol: str) -> dict:
        info = mt5.symbol_info(symbol)
        if info is None:
            return {}
        if not info.visible:
            mt5.symbol_select(symbol, True)
            info = mt5.symbol_info(symbol)
        return info._asdict()

    def latest_quote(self, symbol: str) -> Optional[dict]:
        t = mt5.symbol_info_tick(symbol)
        if t is None:
            return None
        return {"symbol": symbol, "bid": t.bid, "ask": t.ask, "timestamp": t.time}

    def historical_bars(self, symbol: str, timeframe: str, start: Any = None, end: Any = None, count: int = 2500) -> list[dict]:
        import pandas as pd

        tf = self._tf_map.get(timeframe, mt5.TIMEFRAME_D1)
        if not mt5.symbol_info(symbol):
            return []
        mt5.symbol_select(symbol, True)
        if start is not None and end is not None:
            rates = mt5.copy_rates_range(symbol, tf, pd.Timestamp(start).to_pydatetime(), pd.Timestamp(end).to_pydatetime())
        else:
            rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
        if rates is None:
            return []
        return [
            {
                "time": pd.Timestamp(r["time"], unit="s"),
                "open": r["open"], "high": r["high"], "low": r["low"],
                "close": r["close"], "volume": r["tick_volume"],
            }
            for r in rates
        ]

    # ------------------------------------------------------------------ #
    # Orders
    # ------------------------------------------------------------------ #
    def place_order(self, payload: dict) -> dict:
        symbol = payload["symbol"]
        is_buy = payload["side"] == "buy"
        volume = float(payload["volume"])
        info = mt5.symbol_info(symbol)
        if info is None:
            return {"order_id": None, "status": "rejected", "message": "unknown symbol"}
        if not info.visible:
            mt5.symbol_select(symbol, True)
        tick = mt5.symbol_info_tick(symbol)
        price = tick.ask if is_buy else tick.bid
        request = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": volume,
            "type": mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL,
            "price": price, "deviation": self.deviation, "magic": 20240811,
            "comment": payload.get("comment", "regime-trader"), "type_time": mt5.ORDER_TIME_GTC,
        }
        if payload.get("stop_loss") is not None:
            request["sl"] = float(payload["stop_loss"])
        if payload.get("take_profit") is not None:
            request["tp"] = float(payload["take_profit"])

        result = None
        for fmode in self._filling_modes(info):
            request["type_filling"] = fmode
            result = mt5.order_send(request)
            if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
                break
        if result is None:
            return {"order_id": None, "status": "rejected", "message": str(mt5.last_error())}
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            return {"order_id": result.order, "status": "filled",
                    "filled_price": result.price, "filled_volume": result.volume}
        return {"order_id": None, "status": "rejected", "message": f"{result.retcode}: {result.comment}"}

    def _filling_modes(self, info) -> list:
        """Return the broker's supported filling modes first (FOK=1, IOC=2 bitmask)."""
        fm = getattr(info, "filling_mode", 0)
        modes = []
        if fm & 2:
            modes.append(mt5.ORDER_FILLING_IOC)
        if fm & 1:
            modes.append(mt5.ORDER_FILLING_FOK)
        if not modes:  # fall back to trying all
            modes = [mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_FOK]
        modes.append(mt5.ORDER_FILLING_RETURN)
        return modes

    def order_status(self, order_id: Any) -> dict:
        # DEAL fills are immediate; if it appears among positions it is filled.
        for p in mt5.positions_get() or []:
            if p.ticket == order_id or p.identifier == order_id:
                return {"status": "filled", "filled_price": p.price_open, "filled_volume": p.volume}
        return {"status": "pending"}

    def cancel_order(self, order_id: Any) -> bool:
        result = mt5.order_send({"action": mt5.TRADE_ACTION_REMOVE, "order": int(order_id)})
        return bool(result and result.retcode == mt5.TRADE_RETCODE_DONE)

    def modify_order(self, payload: dict) -> bool:
        symbol = payload["symbol"]
        for p in mt5.positions_get(symbol=symbol) or []:
            req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": symbol, "position": p.ticket,
                   "sl": float(payload["stop_loss"]) if payload.get("stop_loss") is not None else p.sl,
                   "tp": float(payload["take_profit"]) if payload.get("take_profit") is not None else p.tp}
            result = mt5.order_send(req)
            if not (result and result.retcode == mt5.TRADE_RETCODE_DONE):
                return False
        return True

    def close_position(self, symbol: str, volume: Optional[float] = None) -> bool:
        ok = True
        for p in mt5.positions_get(symbol=symbol) or []:
            tick = mt5.symbol_info_tick(symbol)
            is_buy = p.type == 0
            req = {
                "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol,
                "volume": float(volume) if volume else p.volume,
                "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
                "position": p.ticket, "price": tick.bid if is_buy else tick.ask,
                "deviation": self.deviation, "magic": 20240811, "comment": "regime-trader close",
                "type_time": mt5.ORDER_TIME_GTC,
            }
            result = None
            for fmode in self._filling_modes(mt5.symbol_info(symbol)):
                req["type_filling"] = fmode
                result = mt5.order_send(req)
                if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
                    break
            ok = ok and bool(result and result.retcode == mt5.TRADE_RETCODE_DONE)
        return ok

    # ------------------------------------------------------------------ #
    # Streaming (polling — MT5 has no push API)
    # ------------------------------------------------------------------ #
    def subscribe(self, channels: list[str], params: Any, handler: Callable) -> Any:
        logger.info("MT5 has no push API; the main loop polls for new bars. (channels=%s)", channels)
        return type("NullSub", (), {"close": lambda self: None})()
