"""Read-only live monitor — feeds the dashboard without trading.

Polls the MetaQuotes/MT5 account every ``interval`` seconds and rewrites
``dashboard_state.json`` (equity, floating P&L, open positions, drawdown) so the
rich/Streamlit dashboards show live data. It **never places, modifies, or closes
orders** — safe to run alongside a paused trader.

Run:
    python -m monitoring.live_monitor            # 10s interval (default)
    python -m monitoring.live_monitor --interval 5
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import MetaTrader5 as mt5  # type: ignore

import main as app
from core.risk_manager import CONTRACT_SIZES, DEFAULT_FX_CONTRACT

logger = logging.getLogger("regime_trader.monitor")

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = ROOT / "dashboard_state.json"
SNAPSHOT_FILE = ROOT / "state_snapshot.json"

# --------------------------------------------------------------------------- #
# Prometheus metrics (optional) — scraped by Prometheus, visualized in Grafana.
# --------------------------------------------------------------------------- #
try:
    from prometheus_client import Gauge, start_http_server

    _HAVE_PROM = True
    M_EQUITY = Gauge("regime_equity", "Account equity")
    M_BALANCE = Gauge("regime_balance", "Account balance")
    M_FLOATING = Gauge("regime_floating_pnl", "Floating (unrealized) P&L")
    M_ALLOC = Gauge("regime_gross_allocation", "Gross notional / equity")
    M_POSITIONS = Gauge("regime_open_positions", "Open position count")
    M_DAILY_DD = Gauge("regime_daily_drawdown", "Daily drawdown fraction")
    M_PEAK_DD = Gauge("regime_peak_drawdown", "Drawdown from peak fraction")
    M_MARGIN = Gauge("regime_margin_used", "Used margin")
    M_API_UP = Gauge("regime_api_up", "Broker API connected (1/0)")
    M_SYM_PNL = Gauge("regime_symbol_pnl", "Per-symbol floating P&L", ["symbol"])
    M_SYM_LOTS = Gauge("regime_symbol_lots", "Per-symbol total lots", ["symbol"])
except Exception:  # noqa: BLE001
    _HAVE_PROM = False


def _export_metrics(snap: dict, account, positions) -> None:
    """Publish the current snapshot to Prometheus gauges."""
    if not _HAVE_PROM:
        return
    M_EQUITY.set(account.equity)
    M_BALANCE.set(account.balance)
    M_FLOATING.set(snap["daily_pnl"])
    M_ALLOC.set(snap["allocation"])
    M_POSITIONS.set(len(positions))
    M_DAILY_DD.set(snap["daily_dd"])
    M_PEAK_DD.set(snap["peak_dd"])
    M_MARGIN.set(account.margin)
    M_API_UP.set(1 if snap["api_ok"] else 0)
    by_sym: dict[str, list] = {}
    for p in positions:
        by_sym.setdefault(p.symbol, [0.0, 0.0])
        by_sym[p.symbol][0] += p.profit
        by_sym[p.symbol][1] += p.volume
    for sym, (pnl, lots) in by_sym.items():
        M_SYM_PNL.labels(symbol=sym).set(pnl)
        M_SYM_LOTS.labels(symbol=sym).set(lots)


def _connect() -> dict:
    creds = app.load_credentials()
    if not mt5.initialize():
        raise ConnectionError(f"mt5.initialize failed: {mt5.last_error()}")
    if not mt5.login(int(creds["username"]), password=creds["password"], server=creds["server"]):
        raise ConnectionError(f"login failed: {mt5.last_error()}")
    return creds


def _last_regime() -> str:
    if SNAPSHOT_FILE.exists():
        try:
            return json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8")).get("last_regime", {}).get("XAUUSD", "?")
        except Exception:  # noqa: BLE001
            return "?"
    return "?"


def build_snapshot(peak_equity: float, config: dict) -> tuple[dict, float]:
    """Build a dashboard snapshot from the live account; return (snapshot, peak)."""
    a = mt5.account_info()
    positions = mt5.positions_get() or []
    risk = config.get("risk", {})

    plist, gross = [], 0.0
    for p in positions:
        tick = mt5.symbol_info_tick(p.symbol)
        cur = (tick.bid if p.type == 0 else tick.ask) if tick else p.price_current
        pnl_pct = (cur / p.price_open - 1.0) if p.type == 0 else (p.price_open / cur - 1.0)
        gross += p.volume * CONTRACT_SIZES.get(p.symbol, DEFAULT_FX_CONTRACT) * cur
        hold = str(datetime.now(timezone.utc) - datetime.fromtimestamp(p.time, timezone.utc)).split(".")[0]
        plist.append({"symbol": p.symbol, "side": "LONG" if p.type == 0 else "SHORT",
                      "pnl_usd": round(p.profit, 2), "pnl_pct": round(pnl_pct, 4),
                      "stop": p.sl or 0.0, "holding": hold})

    peak = max(peak_equity, a.equity)
    floating = a.equity - a.balance
    snap = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "regime": _last_regime(), "regime_probability": 0.0, "stability_bars": 0,
        "flicker_rate": 0, "flicker_window": config.get("hmm", {}).get("flicker_window", 20),
        "equity": a.equity, "daily_pnl": round(floating, 2),
        "daily_pnl_pct": floating / a.balance if a.balance else 0.0,
        "allocation": round(gross / a.equity, 4) if a.equity else 0.0, "leverage": 1.25,
        "positions": plist, "recent_signals": [],
        "daily_dd": max(0.0, (a.balance - a.equity) / a.balance) if a.balance else 0.0,
        "daily_dd_limit": risk.get("daily_dd_halt", 0.03),
        "peak_dd": max(0.0, (peak - a.equity) / peak) if peak else 0.0,
        "peak_dd_limit": risk.get("max_dd_from_peak", 0.10),
        "data_ok": True, "api_ok": bool(mt5.terminal_info() and mt5.terminal_info().connected),
        "api_latency_ms": 0.0, "model_age_days": 0.0, "paper": a.trade_mode == 0,
    }
    return snap, peak


def run(interval: float = 10.0, metrics_port: int = 9108) -> int:
    """Poll the broker and rewrite the dashboard snapshot every ``interval`` seconds.

    Also serves Prometheus metrics on ``metrics_port`` (0 to disable) for Grafana.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = app.load_config()
    _connect()
    if _HAVE_PROM and metrics_port:
        start_http_server(metrics_port)
        logger.info("Prometheus metrics on :%d/metrics", metrics_port)
    logger.info("Live monitor started (read-only, interval=%.0fs). Writing %s", interval, STATE_FILE.name)
    peak = 0.0
    try:
        while True:
            try:
                snap, peak = build_snapshot(peak, config)
                STATE_FILE.write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")
                _export_metrics(snap, mt5.account_info(), mt5.positions_get() or [])
                logger.info("equity=%.2f floating=%.2f positions=%d alloc=%.0f%%",
                            snap["equity"], snap["daily_pnl"], len(snap["positions"]), snap["allocation"] * 100)
            except Exception as exc:  # noqa: BLE001 - keep monitoring; try to reconnect
                logger.warning("poll failed (%s); reconnecting...", exc)
                try:
                    _connect()
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(interval)
    except KeyboardInterrupt:
        logger.info("Live monitor stopped.")
    finally:
        mt5.shutdown()
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="live_monitor")
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--metrics-port", type=int, default=9108, help="Prometheus port (0 to disable)")
    args = ap.parse_args()
    raise SystemExit(run(args.interval, args.metrics_port))
