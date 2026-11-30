"""Terminal live dashboard (rich).

Renders the regime / portfolio / positions / recent-signals / risk / system
panels and refreshes on the configured cadence (default 5s), with color-coded
risk bars. Data is supplied by a ``snapshot_fn`` callable that returns a
:class:`DashboardState` (the trading loop builds these from live state).

Rich is optional: if unavailable, :meth:`render_text` returns a plain layout.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    _HAVE_RICH = True
except Exception:  # noqa: BLE001
    _HAVE_RICH = False


@dataclass
class DashboardState:
    """Snapshot of everything the dashboard renders."""

    regime: str = "?"
    regime_probability: float = 0.0
    stability_bars: int = 0
    flicker_rate: int = 0
    flicker_window: int = 20

    equity: float = 0.0
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
    allocation: float = 0.0
    leverage: float = 1.0

    positions: list[dict] = field(default_factory=list)       # symbol, side, pnl_usd, pnl_pct, stop, holding
    recent_signals: list[dict] = field(default_factory=list)  # time, symbol, action, note

    daily_dd: float = 0.0
    daily_dd_limit: float = 0.03
    peak_dd: float = 0.0
    peak_dd_limit: float = 0.10

    data_ok: bool = True
    api_ok: bool = True
    api_latency_ms: float = 0.0
    model_age_days: float = 0.0
    paper: bool = True
    timestamp: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "DashboardState":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


class Dashboard:
    """Live terminal dashboard built on ``rich``."""

    def __init__(self, snapshot_fn: Optional[Callable[[], DashboardState]] = None,
                 config: Optional[dict] = None) -> None:
        """Initialize.

        Args:
            snapshot_fn: Returns the current :class:`DashboardState` each refresh.
            config: Parsed ``monitoring`` settings (``dashboard_refresh_seconds``).
        """
        self.snapshot_fn = snapshot_fn
        self.config = config or {}
        self.refresh_seconds = float(self.config.get("dashboard_refresh_seconds", 5))
        self._stop = False

    # ===================================================================== #
    # Rendering
    # ===================================================================== #
    def render(self, state: DashboardState):
        """Build the rich renderable (a Group of panels)."""
        if not _HAVE_RICH:
            raise RuntimeError("rich is not installed")
        return Group(
            self._regime_panel(state),
            self._portfolio_panel(state),
            self._positions_panel(state),
            self._signals_panel(state),
            self._risk_panel(state),
            self._system_panel(state),
        )

    def render_text(self, state: DashboardState) -> str:
        """Return a plain/rich-captured text rendering (for logs/tests)."""
        if _HAVE_RICH:
            import io

            console = Console(record=True, width=100, file=io.StringIO())
            console.print(self.render(state))
            return console.export_text()
        return self._plain(state)

    # -- panels ---------------------------------------------------------------
    def _regime_panel(self, s: DashboardState) -> "Panel":
        color = self._regime_color(s.regime)
        body = Text.assemble(
            (f"{s.regime} ", f"bold {color}"), (f"({s.regime_probability:.0%})", color),
            ("   Stability: ", "dim"), (f"{s.stability_bars} bars", "white"),
            ("   Flicker: ", "dim"), (f"{s.flicker_rate}/{s.flicker_window}",
                                      "red" if s.flicker_rate > 4 else "green"),
        )
        return Panel(body, title="REGIME", title_align="left")

    def _portfolio_panel(self, s: DashboardState) -> "Panel":
        pnl_color = "green" if s.daily_pnl >= 0 else "red"
        body = Text.assemble(
            ("Equity: ", "dim"), (f"${s.equity:,.0f}", "bold white"),
            ("    Daily: ", "dim"), (f"{s.daily_pnl:+,.0f} ({s.daily_pnl_pct:+.2%})", pnl_color),
            ("\nAllocation: ", "dim"), (f"{s.allocation:.0%}", "white"),
            ("    Leverage: ", "dim"), (f"{s.leverage:.2f}x", "white"),
        )
        return Panel(body, title="PORTFOLIO", title_align="left")

    def _positions_panel(self, s: DashboardState) -> "Panel":
        table = Table.grid(expand=True)
        for c in ("symbol", "side", "pnl$", "pnl%", "stop", "held"):
            table.add_column(c)
        if not s.positions:
            table.add_row("—", "", "", "", "", "")
        for p in s.positions:
            pnl = p.get("pnl_usd", 0.0)
            color = "green" if pnl >= 0 else "red"
            table.add_row(
                str(p.get("symbol", "?")), str(p.get("side", "")),
                Text(f"${pnl:,.2f}", color), Text(f"{p.get('pnl_pct', 0):+.1%}", color),
                f"${p.get('stop', 0):,.2f}", str(p.get("holding", "")),
            )
        return Panel(table, title="POSITIONS", title_align="left")

    def _signals_panel(self, s: DashboardState) -> "Panel":
        table = Table.grid(expand=True)
        for c in ("time", "symbol", "action", "note"):
            table.add_column(c)
        if not s.recent_signals:
            table.add_row("—", "", "", "")
        for sig in s.recent_signals[-6:]:
            table.add_row(str(sig.get("time", "")), str(sig.get("symbol", "")),
                          str(sig.get("action", "")), str(sig.get("note", "")))
        return Panel(table, title="RECENT SIGNALS", title_align="left")

    def _risk_panel(self, s: DashboardState) -> "Panel":
        body = Text.assemble(
            ("Daily DD: ", "dim"), self._risk_bar(s.daily_dd, s.daily_dd_limit),
            ("    From Peak: ", "dim"), self._risk_bar(s.peak_dd, s.peak_dd_limit),
        )
        return Panel(body, title="RISK STATUS", title_align="left")

    def _system_panel(self, s: DashboardState) -> "Panel":
        body = Text.assemble(
            ("Data: ", "dim"), self._ok(s.data_ok),
            ("   API: ", "dim"), self._ok(s.api_ok), (f" {s.api_latency_ms:.0f}ms", "dim"),
            ("   HMM: ", "dim"), (f"{s.model_age_days:.0f}d ago", "white"),
            ("   ", ""), ("PAPER" if s.paper else "LIVE", "green" if s.paper else "bold red"),
        )
        return Panel(body, title="SYSTEM", title_align="left")

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _regime_color(regime: str) -> str:
        r = (regime or "").upper()
        if any(k in r for k in ("CRASH", "STRONG_BEAR", "BEAR")):
            return "red"
        if any(k in r for k in ("EUPHORIA", "STRONG_BULL", "BULL")):
            return "green"
        return "yellow"

    def _risk_bar(self, value: float, limit: float) -> "Text":
        frac = min(max(value / limit, 0.0), 1.0) if limit else 0.0
        color = "green" if frac < 0.5 else ("yellow" if frac < 0.8 else "red")
        filled = int(round(frac * 10))
        bar = "█" * filled + "░" * (10 - filled)
        mark = "✅" if frac < 0.8 else "⚠"
        return Text.assemble((f"{value:.1%}/{limit:.0%} ", color), (bar, color), (f" {mark}", ""))

    @staticmethod
    def _ok(flag: bool) -> "Text":
        return Text("✅", "green") if flag else Text("❌", "red")

    # ===================================================================== #
    # Live loop
    # ===================================================================== #
    def run(self, snapshot_fn: Optional[Callable[[], DashboardState]] = None, max_updates: Optional[int] = None) -> None:
        """Start the live refresh loop (blocking). ``max_updates`` bounds it for tests."""
        if not _HAVE_RICH:
            raise RuntimeError("rich is not installed; cannot run the live dashboard")
        fn = snapshot_fn or self.snapshot_fn
        if fn is None:
            raise ValueError("Dashboard.run requires a snapshot_fn")
        self._stop = False
        updates = 0
        with Live(self.render(fn()), refresh_per_second=4, screen=False) as live:
            while not self._stop:
                live.update(self.render(fn()))
                updates += 1
                if max_updates and updates >= max_updates:
                    break
                time.sleep(self.refresh_seconds)

    def stop(self) -> None:
        """Stop the live refresh loop."""
        self._stop = True

    # -- plain fallback -------------------------------------------------------
    @staticmethod
    def _plain(s: DashboardState) -> str:
        lines = [
            f"REGIME    {s.regime} ({s.regime_probability:.0%})  stability={s.stability_bars}  flicker={s.flicker_rate}/{s.flicker_window}",
            f"PORTFOLIO equity=${s.equity:,.0f}  daily={s.daily_pnl:+,.0f} ({s.daily_pnl_pct:+.2%})  alloc={s.allocation:.0%}  lev={s.leverage:.2f}x",
            f"POSITIONS {len(s.positions)} open",
        ]
        for p in s.positions:
            lines.append(f"   {p.get('symbol')} {p.get('side')} ${p.get('pnl_usd',0):,.2f} ({p.get('pnl_pct',0):+.1%}) stop ${p.get('stop',0):,.2f} {p.get('holding','')}")
        lines.append(f"RISK      dailyDD={s.daily_dd:.1%}/{s.daily_dd_limit:.0%}  peakDD={s.peak_dd:.1%}/{s.peak_dd_limit:.0%}")
        lines.append(f"SYSTEM    data={'OK' if s.data_ok else 'DOWN'}  api={'OK' if s.api_ok else 'DOWN'} {s.api_latency_ms:.0f}ms  hmm={s.model_age_days:.0f}d  {'PAPER' if s.paper else 'LIVE'}")
        return "\n".join(lines)
