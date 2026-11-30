"""regime-trader — application entry point.

Orchestrates the full system: startup (connect MetaQuotes, load/train HMM, sync
risk + positions, recover state), the bar-close main loop (features → filtered
HMM → strategy → risk veto → execution → trailing stops → circuit breaker →
dashboard), and graceful shutdown (save state, leave stops in place).

CLI:
    python main.py                 # live/paper trading loop
    python main.py --dry-run       # full pipeline, NO orders
    python main.py --train-only    # train HMM(s) and exit
    python main.py --backtest      # walk-forward backtest
    python main.py --stress-test   # stress tests
    python main.py --compare       # backtest + benchmark comparison
    python main.py --dashboard     # show dashboard for a running instance
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config" / "settings.yaml"
MODEL_DIR = ROOT / "models"
STATE_FILE = ROOT / "state_snapshot.json"
DASHBOARD_STATE_FILE = ROOT / "dashboard_state.json"
MODEL_MAX_AGE_DAYS = 7

logger = logging.getLogger("regime_trader.main")


# --------------------------------------------------------------------------- #
# Config / credentials / data
# --------------------------------------------------------------------------- #
def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """Load and parse the YAML settings file."""
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_credentials(env_path: Optional[Path] = None) -> dict:
    """Load MetaQuotes credentials from ``.env`` and the environment."""
    import os

    try:
        from dotenv import load_dotenv

        load_dotenv(env_path or (ROOT / ".env"))
    except Exception:  # noqa: BLE001
        pass
    return {
        "username": os.getenv("METAQUOTES_USERNAME"),
        "password": os.getenv("METAQUOTES_PASSWORD"),
        "server": os.getenv("METAQUOTES_SERVER", "MetaQuotes-Demo"),
        "paper": os.getenv("METAQUOTES_PAPER", "true").lower() == "true",
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(prog="regime-trader")
    p.add_argument("--dry-run", action="store_true", help="run the full pipeline without placing orders")
    p.add_argument("--backtest", action="store_true", help="run the walk-forward backtester")
    p.add_argument("--train-only", action="store_true", help="train the HMM(s) and exit")
    p.add_argument("--stress-test", action="store_true", help="run the stress-test suite (with --backtest)")
    p.add_argument("--compare", action="store_true", help="run benchmark comparison (with --backtest)")
    p.add_argument("--dashboard", action="store_true", help="print the dashboard for a running instance and exit")
    p.add_argument("--symbols", default=None, help="comma-separated symbols (defaults to config)")
    p.add_argument("--start", default=None, help="ISO start date (backtest)")
    p.add_argument("--end", default=None, help="ISO end date (backtest)")
    p.add_argument("--csv", default=None, help="CSV file/dir for backtest data (else MT5/synthetic)")
    p.add_argument("--output", default=str(ROOT / "output"), help="output dir for backtest CSVs")
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="settings.yaml path")
    p.add_argument("--poll-seconds", type=float, default=5.0, help="live loop poll interval")
    p.add_argument("--max-iterations", type=int, default=None, help="stop after N loop iterations (testing)")
    p.add_argument("--verbose", action="store_true", help="debug logging")
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
class RegimeTrader:
    """Top-level orchestrator for live/paper trading and offline modes."""

    def __init__(self, config: dict, credentials: dict, args: argparse.Namespace) -> None:
        self.config = config
        self.credentials = credentials
        self.args = args
        self.symbols: list[str] = (
            [s.strip() for s in args.symbols.split(",") if s.strip()]
            if args.symbols else list(config.get("broker", {}).get("symbols", ["XAUUSD"]))
        )
        self.timeframe: str = config.get("broker", {}).get("timeframe", "1Day")

        self.client = None
        self.market_data = None
        self.executor = None
        self.tracker = None
        self.risk_manager = None
        self.circuit_breaker = None
        self.alerts = None
        self.recent_signals: list[dict] = []

        # Per-symbol regime engines / strategy orchestrators / bookkeeping.
        self.engines: dict = {}
        self.orchestrators: dict = {}
        self.last_regime: dict = {}
        self.last_bar_time: dict = {}
        self.last_train: dict = {}

        self._stop = False
        self._halted = False
        self._start_equity = 0.0
        self._started_at = None

    # ===================================================================== #
    # Broker wiring
    # ===================================================================== #
    def _connect_broker(self):
        """Create and connect the MetaQuotes client via the MT5 adapter."""
        from broker.metaquotes_client import BrokerClient
        from broker.mt5_adapter import MT5Adapter
        from broker.order_executor import OrderExecutor
        from broker.position_tracker import PositionTracker
        from core.risk_manager import CircuitBreaker, RiskManager
        from data.market_data import MarketData
        from monitoring.alerts import AlertManager

        adapter = MT5Adapter()
        self.client = BrokerClient(self.config.get("broker", {}), self.credentials, sdk=adapter)
        self.client.connect()

        self.market_data = MarketData(self.client, self.config.get("broker", {}))
        self.circuit_breaker = CircuitBreaker({**self.config.get("risk", {}),
                                               "halt_lock_file": str(ROOT / "trading_halted.lock")})
        self.risk_manager = RiskManager(self.config.get("risk", {}), self.circuit_breaker)
        self.executor = OrderExecutor(self.client, {"retry_at_market": True, "limit_timeout_s": 15})
        self.tracker = PositionTracker(self.client, circuit_breaker=self.circuit_breaker)
        self.alerts = AlertManager(self.config.get("monitoring", {}),
                                   self.credentials.get("alerts") if isinstance(self.credentials, dict) else None)

    # ===================================================================== #
    # Startup
    # ===================================================================== #
    def startup(self, require_market_open: bool = True) -> None:
        """Full startup sequence (steps 1–8)."""
        logger.info("[1/8] Connecting to MetaQuotes and verifying account...")
        self._connect_broker()
        acct = self.client.get_account()
        self._start_equity = acct.equity
        logger.info("      account=%s equity=%.2f %s paper=%s",
                    acct.account_id, acct.equity, acct.currency, acct.is_paper)

        logger.info("[2/8] Checking market hours...")
        if not self.client.is_market_open():
            # `trade_allowed` is an unreliable proxy (reads False right after an
            # account switch or when Algo Trading is off), so we never hard-exit:
            # stay alive and let the loop idle. New bars are processed when they
            # appear; orders reject harmlessly if a symbol is truly closed.
            logger.warning("      Market reports closed/uncertain — staying online; loop will act when bars arrive.")

        logger.info("[3/8] Loading or training HMM model(s)...")
        self._validate_symbols()
        loaded: list[str] = []
        for symbol in list(self.symbols):
            try:
                self._load_or_train(symbol)
                loaded.append(symbol)
            except Exception as exc:  # noqa: BLE001 - skip a bad symbol, keep the rest
                logger.error("      %s: skipped (%s)", symbol, exc)
        self.symbols = loaded
        if not self.symbols:
            raise SystemExit("No usable symbols after validation/training; nothing to trade.")
        logger.info("      Active symbols: %s", ", ".join(self.symbols))

        logger.info("[4/8] Initializing risk manager from current portfolio...")
        self.tracker.sync()  # [5/8] sync positions
        logger.info("[5/8] Position tracker synced: %d open positions", len(self.tracker.positions))

        logger.info("[6/8] Checking for state snapshot (session recovery)...")
        self._load_state()

        logger.info("[7/8] Starting data feeds...")
        self.tracker.start()  # subscribes (polling handle on MT5)

        self._started_at = datetime.now(timezone.utc)
        self._print_state()
        logger.info("[8/8] System online.")

    def _validate_symbols(self) -> None:
        """Drop symbols the broker does not offer (keeps the loop from crashing)."""
        if self.client is None:
            return
        valid = []
        for s in self.symbols:
            if self.client.symbol_info(s):
                valid.append(s)
            else:
                logger.warning("      %s: not offered by broker; dropping.", s)
        self.symbols = valid

    # ===================================================================== #
    # Model management
    # ===================================================================== #
    def _model_path(self, symbol: str) -> Path:
        return MODEL_DIR / f"hmm_{symbol}_{self.timeframe}.pkl"

    @staticmethod
    def _age_days(path: Path) -> float:
        """Age of a file in days from its modification time."""
        return (time.time() - path.stat().st_mtime) / 86400.0

    def _load_or_train(self, symbol: str) -> None:
        """Load a fresh model, or (re)train if missing / older than 7 days."""
        from core.hmm_engine import HMMEngine
        from core.regime_strategies import StrategyOrchestrator

        path = self._model_path(symbol)
        engine = HMMEngine(self.config.get("hmm", {}))
        stale = (not path.exists()) or self._age_days(path) > MODEL_MAX_AGE_DAYS
        if not stale:
            try:
                engine.load_model(path)
                logger.info("      %s: loaded model (age %.1fd, n=%s)", symbol, self._age_days(path), engine.n_regimes)
            except Exception as exc:  # noqa: BLE001
                logger.warning("      %s: model load failed (%s); retraining.", symbol, exc)
                stale = True
        if stale:
            engine = self._train(symbol)

        self.engines[symbol] = engine
        self.orchestrators[symbol] = StrategyOrchestrator(
            self.config.get("strategy", {}), engine.regime_info,
            min_confidence=self.config.get("hmm", {}).get("min_confidence", 0.55),
        )
        self.last_train[symbol] = datetime.now(timezone.utc)

    def _train(self, symbol: str):
        """Train (and persist) an HMM for a symbol from historical data."""
        from core.hmm_engine import HMMEngine
        from data.feature_engineering import build_features

        logger.info("      %s: training HMM...", symbol)
        bars = self._history(symbol)
        features = build_features(bars, dropna=True)
        engine = HMMEngine(self.config.get("hmm", {})).fit(features)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        engine.save_model(self._model_path(symbol))
        logger.info("      %s: trained n=%s BIC=%.1f on %d bars",
                    symbol, engine.n_regimes,
                    engine.selection_report.selected_bic if engine.selection_report else float("nan"),
                    len(features))
        return engine

    # ===================================================================== #
    # Data access
    # ===================================================================== #
    def _history(self, symbol: str, count: int = 2500) -> pd.DataFrame:
        """Fetch OHLCV: MT5 (if connected) → CSV → synthetic fallback."""
        if self.args.csv:
            from pathlib import Path as _P

            p = _P(self.args.csv)
            p = p / f"{symbol}.csv" if p.is_dir() else p
            df = pd.read_csv(p, parse_dates=True, index_col=0)
            df.columns = [c.lower() for c in df.columns]
            return df
        if self.market_data is not None:
            df = self.market_data.get_historical_bars(symbol, self.timeframe, self.args.start, self.args.end)
            if not df.empty:
                return df.drop(columns=[c for c in ("gap",) if c in df.columns])
            # Connected but no data for this symbol — do NOT fabricate prices for a real symbol.
            logger.warning("No broker history for %s (unavailable/closed); skipping.", symbol)
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        logger.warning("Falling back to SYNTHETIC data for %s (no broker/CSV).", symbol)
        return _synthetic_ohlcv(symbol, self.args.start, self.args.end)

    # ===================================================================== #
    # Main loop
    # ===================================================================== #
    def run_live(self, dry_run: bool = False) -> int:
        """Bar-close-driven main loop (steps 1–11)."""
        self.startup(require_market_open=not dry_run)
        iterations = 0
        logger.info("Entering main loop (%s)...", "DRY-RUN" if dry_run else "LIVE")
        while not self._stop:
            try:
                new_symbols = [s for s in self.symbols if self._has_new_bar(s)]
                processed = bool(new_symbols)
                if processed:
                    # Refresh open positions from the broker (MT5 has no fill push) so
                    # the risk manager sees live concurrency/exposure before sizing.
                    try:
                        self.tracker.sync()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("tracker sync failed: %s", exc)
                    for symbol in new_symbols:
                        self._process_symbol(symbol, dry_run)
                    self._circuit_breaker_check(dry_run)  # step 9
                    self._refresh_dashboard()              # step 10
                    self._maybe_weekly_retrain()           # step 11
                iterations += 1
                if self.args.max_iterations and iterations >= self.args.max_iterations:
                    logger.info("Reached max-iterations=%d; stopping loop.", iterations)
                    break
                if not processed:
                    time.sleep(self.args.poll_seconds)
            except KeyboardInterrupt:
                self._stop = True
            except Exception as exc:  # noqa: BLE001 - keep the loop alive
                self._on_unhandled(exc)
                time.sleep(self.args.poll_seconds)
        return 0

    def _has_new_bar(self, symbol: str) -> bool:
        """Detect a newly-completed bar since the last processed one."""
        bars = self._history(symbol, count=5)
        if bars.empty:
            logger.warning("Data feed returned no bars for %s; pausing signals (stops stay active).", symbol)
            return False
        # Treat the last-but-one bar as the last *completed* bar.
        latest = bars.index[-1]
        prev = self.last_bar_time.get(symbol)
        if prev is None or latest > prev:
            self.last_bar_time[symbol] = latest
            return True
        return False

    def _process_symbol(self, symbol: str, dry_run: bool) -> None:
        """Steps 2–8 for one symbol on a new bar."""
        from core.regime_strategies import Direction
        from data.feature_engineering import build_features

        engine = self.engines[symbol]
        orch = self.orchestrators[symbol]

        # (2) features (causal) + (3) filtered HMM + (4/5) stability & flicker
        bars = self._history(symbol)
        try:
            features = build_features(bars, dropna=True)
            states = engine.classify(features)   # forward filter + 3-bar persistence
            regime = states[-1]
            flickering = engine.is_flickering()
        except Exception as exc:  # noqa: BLE001 - HMM error → hold current regime
            logger.error("HMM error for %s (%s); holding last regime.", symbol, exc)
            regime = self.last_regime.get(symbol)
            if regime is None:
                return
            flickering = False

        # Regime-change / flicker alerts (rate-limited inside AlertManager).
        prev = self.last_regime.get(symbol)
        if self.alerts is not None:
            if prev is not None and prev.label != regime.label:
                self.alerts.regime_change(symbol, prev.label, regime.label, regime.probability)
            if flickering:
                eng = self.engines[symbol]
                self.alerts.flicker_exceeded(symbol, eng.get_regime_flicker_rate(), eng.flicker_threshold)
        self.last_regime[symbol] = regime
        self.tracker.update_regime(symbol, regime.label)

        # (6) target allocation from the vol-ranked strategy
        orch.set_current_allocation(symbol, self._held_alloc(symbol))
        signals = orch.generate_signals([symbol], {symbol: bars}, regime, is_flickering=flickering)

        # Attach annualized vol so risk sizing can vol-normalize (metals vs FX).
        ann_vol = self._ann_vol(bars)
        for sig in signals:
            sig.metadata["ann_vol"] = ann_vol

        # (7) risk validation + execution
        for sig in signals:
            self._validate_and_execute(sig, symbol, bars, dry_run)

    def _ann_vol(self, bars: pd.DataFrame) -> float:
        """Annualized realized volatility from daily closes, clamped to a sane band.

        Clamped to [0.05, 0.35] so a noisy demo feed (e.g. silver spiking to 60%)
        can't produce an absurd vol multiple, while still shrinking metal sizing.
        """
        try:
            close = bars[[c for c in bars.columns if c.lower() == "close"][0]].astype(float)
            rets = np.log(close / close.shift(1)).dropna()
            vol = float(rets.tail(252).std() * np.sqrt(252))
        except Exception:  # noqa: BLE001
            vol = float(self.config.get("risk", {}).get("vol_reference", 0.07))
        if not np.isfinite(vol) or vol <= 0:
            vol = float(self.config.get("risk", {}).get("vol_reference", 0.07))
        return min(max(vol, 0.05), 0.35)

        # (8) trailing stops per regime (tighten-only)
        self._update_trailing_stop(symbol, bars, regime)

    def _validate_and_execute(self, signal, symbol: str, bars: pd.DataFrame, dry_run: bool) -> None:
        state = self.tracker.get_portfolio_state(
            flicker_rate=self.engines[symbol].get_regime_flicker_rate(),
            regime_uncertain=not signal.regime_probability >= self.config.get("hmm", {}).get("min_confidence", 0.55),
        )
        state.current_regime = signal.regime_name
        decision = self.risk_manager.validate_signal(signal, state)

        if not decision.approved:
            logger.info("REJECTED %s: %s", symbol, decision.rejection_reason)
            if decision.close_all and not dry_run:
                self.executor.close_all_positions()
                self._halted = True
            return

        final = decision.modified_signal
        if decision.modifications:
            logger.info("MODIFIED %s: %s", symbol, "; ".join(decision.modifications))

        # --- Daily risk-budget sizing + delta rebalance ----------------------
        # Size so the WHOLE book risks <= daily_risk_budget of equity to its stops,
        # split across active symbols: per-symbol risk = (budget / n) * conviction.
        # notional = risk / stop_distance, so high-vol names (wider stops) get smaller
        # positions for the same risk (risk parity). Regime allocation (0.60 turbulent
        # .. 0.95 calm) scales risk down in bad regimes. Capped at single-position limit;
        # we trade only the DELTA vs what's held (no stacking).
        from core.regime_strategies import Direction

        daily_budget = float(self.config.get("risk", {}).get("daily_risk_budget", 0.02))
        n_active = max(len(self.symbols), 1)
        conviction = float(signal.position_size_pct) / 0.95  # 0.63 turbulent .. 1.00 calm
        # abs() so shorts (stop ABOVE entry) size the same as longs for equal risk.
        stop_dist = max(abs(float(final.entry_price) - float(final.stop_loss)) / float(final.entry_price), 0.005)
        per_symbol_risk = (daily_budget / n_active) * conviction
        max_single = float(self.config.get("risk", {}).get("max_single_position", 0.25))
        target_notional = min(per_symbol_risk / stop_dist, max_single)  # magnitude
        want_long = final.direction is Direction.LONG
        held_signed = self._held_alloc(symbol)  # + long, - short

        # Direction flip: holding the OPPOSITE side -> close it first, then open fresh.
        if held_signed != 0.0 and ((held_signed > 0.0) != want_long):
            logger.info(
                "FLIP %s: closing %s exposure %.1f%% to go %s",
                symbol, "LONG" if held_signed > 0 else "SHORT", abs(held_signed) * 100,
                "LONG" if want_long else "SHORT",
            )
            if not dry_run:
                self.executor.close_position(symbol)
            held_same = 0.0
        else:
            held_same = abs(held_signed)  # same-direction exposure already on

        delta = target_notional - held_same
        rebalance_threshold = float(self.config.get("strategy", {}).get("rebalance_threshold", 0.10))
        band = max(rebalance_threshold * target_notional, 0.005)
        if delta <= band:
            logger.info(
                "SKIP %s: held %.1f%% ~ %s-target %.1f%% (stop %.1f%%, risk/sym %.2f%%, n=%d); delta %.1f%% <= band %.1f%%",
                symbol, held_same * 100, "SHORT" if not want_long else "LONG", target_notional * 100,
                stop_dist * 100, per_symbol_risk * 100, n_active, delta * 100, band * 100,
            )
            return

        # Size the DELTA only (top-up to target), not a fresh full position.
        final = self._attach_volume(final, symbol, notional_frac=delta)
        if final.metadata.get("volume_lots", 0) <= 0:
            logger.info("SKIP %s: computed volume rounds to 0 lots.", symbol)
            return
        self._record_signal(symbol, f"{'SHORT' if not want_long else 'LONG'} {final.position_size_pct:.0%}", final.reasoning[:40])
        if dry_run:
            logger.info("[DRY-RUN] would submit %s %s %.2f lots @~%.2f sl=%.2f (regime=%s)",
                        symbol, "BUY" if want_long else "SELL", final.metadata["volume_lots"],
                        final.entry_price, final.stop_loss, final.regime_name)
            return
        result = self.executor.submit_bracket_order(final, decision)
        logger.info("ORDER %s %s -> %s (trade_id=%s)",
                    symbol, "BUY" if want_long else "SELL", result.status.value, result.trade_id)

    def _record_signal(self, symbol: str, action: str, note: str) -> None:
        self.recent_signals.append({
            "time": datetime.now(timezone.utc).strftime("%H:%M:%S"),
            "symbol": symbol, "action": action, "note": note,
        })
        self.recent_signals = self.recent_signals[-20:]

    def _update_trailing_stop(self, symbol: str, bars: pd.DataFrame, regime) -> None:
        """Tighten the stop toward the regime strategy's stop (never widen)."""
        pos = self.tracker.get_position(symbol)
        if pos is None or self.args.dry_run:
            return
        strat = self.orchestrators[symbol].strategy_for(regime.state_id)
        candidate = strat.generate_signals(symbol, bars, regime)
        if candidate is not None and candidate.stop_loss:
            self.executor.modify_stop(symbol, candidate.stop_loss)

    # ===================================================================== #
    # Loop helpers (steps 9–11)
    # ===================================================================== #
    def _circuit_breaker_check(self, dry_run: bool) -> None:
        state = self.tracker.get_portfolio_state()
        status = self.circuit_breaker.check(state)
        if status.triggers and self.alerts is not None:
            self.alerts.circuit_breaker(status.triggers[0].value, state.drawdown, state.equity)
        if status.close_all and not dry_run and not self._halted:
            logger.warning("CIRCUIT BREAKER %s -> closing all positions.", status.reason)
            self.executor.close_all_positions()
            self._halted = True

    def _refresh_dashboard(self) -> None:
        from monitoring.logger import set_log_context

        t0 = time.time()
        acct = self.client.get_account()
        api_latency_ms = (time.time() - t0) * 1000.0
        state = self.tracker.get_portfolio_state()
        primary = self.symbols[0]
        rs = self.last_regime.get(primary)

        # Update the shared log context so every log line carries live state.
        set_log_context(
            regime=rs.label if rs else None, probability=rs.probability if rs else None,
            equity=acct.equity, positions=len(self.tracker.positions),
            daily_pnl=acct.equity - self.tracker.daily_start_equity,
        )
        self._write_dashboard_state(acct, state, rs, api_latency_ms)

        regimes = " | ".join(f"{s}:{(self.last_regime[s].label if s in self.last_regime else '?')}" for s in self.symbols)
        logger.info("DASH equity=%.2f dd=%.2f%% pos=%d regimes[ %s ]",
                    acct.equity, state.drawdown * 100, len(self.tracker.positions), regimes)

    def _write_dashboard_state(self, acct, state, rs, api_latency_ms: float) -> None:
        """Serialize a DashboardState for the rich/Streamlit UIs."""
        risk = self.config.get("risk", {})
        daily_start = self.tracker.daily_start_equity or acct.equity
        daily_pnl = acct.equity - daily_start
        eng = self.engines.get(self.symbols[0])
        positions = [
            {"symbol": p.symbol, "side": p.side, "pnl_usd": p.unrealized_pnl,
             "pnl_pct": (p.current_price / p.entry_price - 1.0) if p.entry_price else 0.0,
             "stop": p.stop_loss or 0.0, "holding": str(p.holding_period()).split(".")[0]}
            for p in self.tracker.open_positions()
        ]
        snapshot = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "regime": rs.label if rs else "?", "regime_probability": rs.probability if rs else 0.0,
            "stability_bars": rs.consecutive_bars if rs else 0,
            "flicker_rate": eng.get_regime_flicker_rate() if eng else 0,
            "flicker_window": self.config.get("hmm", {}).get("flicker_window", 20),
            "equity": acct.equity, "daily_pnl": daily_pnl,
            "daily_pnl_pct": daily_pnl / daily_start if daily_start else 0.0,
            "allocation": self._held_alloc(self.symbols[0]),
            "leverage": acct.leverage and min(acct.leverage, self.config.get("risk", {}).get("max_leverage", 1.25)) or 1.0,
            "positions": positions, "recent_signals": self.recent_signals[-10:],
            "daily_dd": self.circuit_breaker._loss_fraction(daily_start, acct.equity),
            "daily_dd_limit": risk.get("daily_dd_halt", 0.03),
            "peak_dd": state.drawdown, "peak_dd_limit": risk.get("max_dd_from_peak", 0.10),
            "data_ok": True, "api_ok": self.client.is_connected(), "api_latency_ms": api_latency_ms,
            "model_age_days": self._age_days(self._model_path(self.symbols[0])) if self._model_path(self.symbols[0]).exists() else 0.0,
            "paper": acct.is_paper,
        }
        try:
            DASHBOARD_STATE_FILE.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.debug("dashboard state write failed: %s", exc)

    def _maybe_weekly_retrain(self) -> None:
        now = datetime.now(timezone.utc)
        for symbol in self.symbols:
            last = self.last_train.get(symbol)
            if last is None or (now - last).days >= MODEL_MAX_AGE_DAYS:
                try:
                    engine = self._train(symbol)
                    self.engines[symbol] = engine
                    self.orchestrators[symbol].update_regime_infos(engine.regime_info)
                    self.last_train[symbol] = now
                    if self.alerts is not None:
                        bic = engine.selection_report.selected_bic if engine.selection_report else float("nan")
                        self.alerts.hmm_retrained(symbol, engine.n_regimes, bic)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Weekly retrain failed for %s: %s", symbol, exc)

    # ===================================================================== #
    # Sizing helpers
    # ===================================================================== #
    def _attach_volume(self, signal, symbol: str, notional_frac: Optional[float] = None):
        """Convert a capital/notional fraction of equity into MT5 lots on the signal.

        ``notional_frac`` (the vol-adjusted delta) is used when provided; otherwise
        it falls back to the signal's own ``position_size_pct * leverage``.
        """
        from core.risk_manager import CONTRACT_SIZES, DEFAULT_FX_CONTRACT

        acct = self.client.get_account()
        info = self.client.symbol_info(symbol)
        contract = CONTRACT_SIZES.get(symbol, DEFAULT_FX_CONTRACT)
        price = signal.entry_price or 1.0
        frac = notional_frac if notional_frac is not None else signal.position_size_pct * signal.leverage
        notional = frac * acct.equity
        lots = notional / (contract * price)
        step = float(info.get("volume_step", 0.01)) if info else 0.01
        vmin = float(info.get("volume_min", 0.01)) if info else 0.01
        vmax = float(info.get("volume_max", 100.0)) if info else 100.0
        lots = max(vmin, min(vmax, round(lots / step) * step)) if lots >= vmin / 2 else 0.0
        meta = dict(signal.metadata or {})
        meta["volume_lots"] = round(lots, 2)
        from dataclasses import replace

        return replace(signal, metadata=meta)

    def _held_alloc(self, symbol: str) -> float:
        """Signed held allocation for a symbol = SUM of ALL open tickets / equity.

        Positive = net LONG, negative = net SHORT. Hedging-mode accounts open a
        separate ticket per fill, so summing (not the single tracker entry) is
        required to see true net exposure and avoid stacking. The sign lets the
        sizer detect a direction flip (held long, now want short) and close first.
        """
        from core.risk_manager import CONTRACT_SIZES, DEFAULT_FX_CONTRACT

        acct = self.client.get_account()
        if not acct.equity:
            return 0.0
        total = 0.0
        for p in self.client.get_positions():
            if p.symbol == symbol:
                contract = CONTRACT_SIZES.get(symbol, DEFAULT_FX_CONTRACT)
                sign = -1.0 if str(getattr(p, "side", "LONG")).upper() == "SHORT" else 1.0
                total += sign * p.volume * contract * (p.current_price or p.entry_price)
        return total / acct.equity

    # ===================================================================== #
    # State recovery / snapshot
    # ===================================================================== #
    def _save_state(self) -> None:
        try:
            acct = self.client.get_account() if self.client else None
            state = {
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "symbols": self.symbols,
                "equity": acct.equity if acct else None,
                "peak_equity": self.tracker.peak_equity if self.tracker else None,
                "daily_start_equity": self.tracker.daily_start_equity if self.tracker else None,
                "weekly_start_equity": self.tracker.weekly_start_equity if self.tracker else None,
                "last_bar_time": {s: str(t) for s, t in self.last_bar_time.items()},
                "last_regime": {s: r.label for s, r in self.last_regime.items()},
                "halted": self._halted,
            }
            STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
            logger.info("Saved state snapshot -> %s", STATE_FILE)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to save state snapshot: %s", exc)

    def _load_state(self) -> None:
        if not STATE_FILE.exists():
            logger.info("      No state snapshot found (fresh start).")
            return
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if self.tracker:
                self.tracker.peak_equity = state.get("peak_equity") or self.tracker.peak_equity
                self.tracker.daily_start_equity = state.get("daily_start_equity") or self.tracker.daily_start_equity
                self.tracker.weekly_start_equity = state.get("weekly_start_equity") or self.tracker.weekly_start_equity
            for s, t in (state.get("last_bar_time") or {}).items():
                self.last_bar_time[s] = pd.Timestamp(t)
            self._halted = bool(state.get("halted", False))
            logger.info("      Recovered state from %s (saved %s)", STATE_FILE.name, state.get("saved_at"))
        except Exception as exc:  # noqa: BLE001
            logger.error("      Failed to load state snapshot: %s", exc)

    # ===================================================================== #
    # Reporting / shutdown
    # ===================================================================== #
    def _print_state(self) -> None:
        acct = self.client.get_account()
        print(f"\n{'=' * 64}\n regime-trader ONLINE  ({'PAPER' if acct.is_paper else 'LIVE'})")
        print(f" account={acct.account_id}  equity=${acct.equity:,.2f}  free_margin=${acct.margin_free:,.2f}")
        print(f" symbols={','.join(self.symbols)}  timeframe={self.timeframe}")
        print(f" models: " + ", ".join(f"{s}:n={self.engines[s].n_regimes}" for s in self.symbols))
        print(f" open positions: {len(self.tracker.positions)}  |  halted={self._halted}\n{'=' * 64}")

    def _on_unhandled(self, exc: Exception) -> None:
        logger.error("UNHANDLED loop error: %s\n%s", exc, traceback.format_exc())
        self._save_state()
        try:
            from monitoring.alerts import AlertManager, AlertLevel

            AlertManager(self.config.get("monitoring", {})).send("regime-trader error", str(exc), AlertLevel.CRITICAL)
        except Exception:  # noqa: BLE001 - alerts are best-effort
            logger.debug("alert dispatch skipped (alerts not configured)")

    def shutdown(self) -> None:
        """Graceful shutdown: close feeds, keep positions (stops in place), save state."""
        logger.info("Shutting down...")
        try:
            if self.tracker:
                self.tracker.stop()          # close WebSocket/polling feeds
            if self.market_data:
                self.market_data.unsubscribe_all()
        except Exception as exc:  # noqa: BLE001
            logger.debug("feed shutdown issue: %s", exc)
        # Deliberately DO NOT close positions — their stops remain active.
        if self.client is not None:
            self._save_state()
            self._session_summary()
            self.client.disconnect()

    def _session_summary(self) -> None:
        try:
            acct = self.client.get_account()
            pnl = acct.equity - self._start_equity
            uptime = (datetime.now(timezone.utc) - self._started_at) if self._started_at else "n/a"
            print(f"\n{'=' * 64}\n SESSION SUMMARY")
            print(f" uptime={uptime}  trades={self.tracker.trades_today if self.tracker else 0}")
            print(f" equity: ${self._start_equity:,.2f} -> ${acct.equity:,.2f}  (P&L ${pnl:,.2f})")
            print(f" open positions left in place: {len(self.tracker.positions) if self.tracker else 0}")
            print(f"{'=' * 64}")
        except Exception as exc:  # noqa: BLE001
            logger.debug("summary error: %s", exc)

    # ===================================================================== #
    # Offline modes
    # ===================================================================== #
    def run_backtest(self) -> int:
        """Walk-forward backtest (+ optional benchmarks / stress tests)."""
        from backtest.backtester import Backtester
        from backtest.performance import PerformanceAnalyzer
        from backtest.stress_test import StressTester

        # Connect to MT5 for real history when available (non-fatal if it fails).
        if not self.args.csv:
            try:
                self._connect_broker()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Broker unavailable for history (%s); using CSV/synthetic.", exc)

        bt_cfg = {**self.config.get("backtest", {}),
                  "rebalance_threshold": self.config.get("strategy", {}).get("rebalance_threshold", 0.10)}
        analyzer = PerformanceAnalyzer(bt_cfg)
        for symbol in self.symbols:
            prices = self._history(symbol)
            if prices.empty:
                logger.warning("No data for %s; skipping backtest.", symbol)
                continue
            print(f"\n{'=' * 64}\n Backtesting {symbol} ({prices.index[0].date()} -> {prices.index[-1].date()}, {len(prices)} bars)\n{'=' * 64}")
            bt = Backtester(bt_cfg, self.config.get("hmm", {}), self.config.get("strategy", {}))
            result = bt.run(prices, symbol=symbol)
            benchmark = analyzer.benchmark_comparison(result.prices, result.equity_curve, result.initial_capital) if self.args.compare else None
            analyzer.print_report(result, benchmark)
            analyzer.export_csv(result, Path(self.args.output) / symbol, benchmark)
            if self.args.stress_test:
                StressTester(bt, circuit_breaker_dd=self.config.get("risk", {}).get("max_dd_from_peak", 0.10)) \
                    .print_results(StressTester(bt).run_all(prices, n_sims=50))
        return 0

    def run_train_only(self) -> int:
        """Train (persist) HMM model(s) and exit."""
        if not self.args.csv:
            self._connect_broker()
        for symbol in self.symbols:
            self._train(symbol)
        return 0

    def show_dashboard(self) -> int:
        """Launch the live rich dashboard, polling ``dashboard_state.json``."""
        from monitoring.dashboard import Dashboard, DashboardState
        from monitoring import dashboard as _dash_mod

        state_file = DASHBOARD_STATE_FILE if DASHBOARD_STATE_FILE.exists() else STATE_FILE
        if not state_file.exists():
            print("No running instance / dashboard state found. Start the trader first "
                  "(it writes dashboard_state.json each refresh).")
            return 1

        def snapshot() -> DashboardState:
            try:
                data = json.loads(state_file.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                data = {}
            return DashboardState.from_dict(data)

        dash = Dashboard(snapshot, self.config.get("monitoring", {}))
        if not _dash_mod._HAVE_RICH:
            print(dash.render_text(snapshot()))
            return 0
        print(f"Live dashboard — polling {state_file.name} every {dash.refresh_seconds:.0f}s (Ctrl+C to exit)")
        try:
            dash.run(max_updates=self.args.max_iterations)  # None -> until Ctrl+C
        except KeyboardInterrupt:
            pass
        return 0


# --------------------------------------------------------------------------- #
# Synthetic fallback
# --------------------------------------------------------------------------- #
def _synthetic_ohlcv(symbol: str, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    """Deterministic synthetic OHLCV with alternating vol regimes (fallback only)."""
    idx = pd.date_range(pd.Timestamp(start or "2018-01-01"), pd.Timestamp(end or "2024-12-31"), freq="B")
    n = len(idx)
    rng = np.random.default_rng(abs(hash(symbol)) % (2**31))
    vols = np.where((np.arange(n) // 130) % 2 == 0, 0.006, 0.024)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, vols)))
    return pd.DataFrame(
        {"open": close * (1 + rng.normal(0, 0.001, n)), "high": close * (1 + np.abs(rng.normal(0, 0.003, n))),
         "low": close * (1 - np.abs(rng.normal(0, 0.003, n))), "close": close, "volume": rng.lognormal(10, 0.4, n)},
        index=idx,
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _install_signal_handlers(trader: RegimeTrader) -> None:
    def handler(signum, frame):  # noqa: ARG001
        logger.warning("Received signal %s; requesting graceful shutdown.", signum)
        trader._stop = True

    signal.signal(signal.SIGINT, handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handler)


def main(argv: Optional[list[str]] = None) -> int:
    """Program entry point."""
    args = parse_args(argv)
    config = load_config(Path(args.config))
    try:
        from monitoring.logger import configure_logging

        configure_logging(config.get("monitoring", {}), log_dir=ROOT / "logs",
                          level=logging.DEBUG if args.verbose else logging.INFO)
    except Exception:  # noqa: BLE001 - fall back to basic logging
        logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    trader = RegimeTrader(config, load_credentials(), args)

    # Offline / one-shot modes.
    if args.dashboard:
        return trader.show_dashboard()
    if args.backtest or args.stress_test or args.compare:
        return trader.run_backtest()
    if args.train_only:
        try:
            return trader.run_train_only()
        finally:
            if trader.client:
                trader.client.disconnect()

    # Live / paper (or dry-run) loop.
    _install_signal_handlers(trader)
    try:
        return trader.run_live(dry_run=args.dry_run)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("Fatal startup error: %s\n%s", exc, traceback.format_exc())
        trader._save_state()
        return 1
    finally:
        trader.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
