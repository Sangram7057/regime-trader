"""Streamlit web dashboard for regime-trader.

Reads the live ``dashboard_state.json`` written by the trading loop and renders a
browser UI (regime, portfolio, positions, recent signals, color-coded risk bars,
system status). Auto-refreshes on the configured cadence.

Run:
    streamlit run monitoring/streamlit_app.py
Optionally point at a specific state file:
    streamlit run monitoring/streamlit_app.py -- --state /path/dashboard_state.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE = ROOT / "dashboard_state.json"
FALLBACK_STATE = ROOT / "state_snapshot.json"
REFRESH_SECONDS = 10


def _state_path() -> Path:
    if "--state" in sys.argv:
        return Path(sys.argv[sys.argv.index("--state") + 1])
    return DEFAULT_STATE if DEFAULT_STATE.exists() else FALLBACK_STATE


def _load_state() -> dict:
    path = _state_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _regime_color(regime: str) -> str:
    r = (regime or "").upper()
    if any(k in r for k in ("CRASH", "STRONG_BEAR", "BEAR")):
        return "#e74c3c"
    if any(k in r for k in ("EUPHORIA", "STRONG_BULL", "BULL")):
        return "#2ecc71"
    return "#f1c40f"


def _risk_bar(label: str, value: float, limit: float) -> None:
    frac = min(max((value or 0.0) / limit, 0.0), 1.0) if limit else 0.0
    color = "#2ecc71" if frac < 0.5 else ("#f1c40f" if frac < 0.8 else "#e74c3c")
    ok = "✅" if frac < 0.8 else "⚠️"
    st.markdown(f"**{label}** {value:.2%} / {limit:.0%} {ok}")
    st.markdown(
        f"<div style='background:#333;border-radius:4px;height:14px;width:100%'>"
        f"<div style='background:{color};width:{frac*100:.0f}%;height:14px;border-radius:4px'></div></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="regime-trader", page_icon="📈", layout="wide")

    # Auto-refresh (prefer the streamlit-autorefresh component; fall back to meta refresh).
    try:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(interval=REFRESH_SECONDS * 1000, key="refresh")
    except Exception:  # noqa: BLE001
        st.markdown(f"<meta http-equiv='refresh' content='{REFRESH_SECONDS}'>", unsafe_allow_html=True)

    s = _load_state()
    st.title("📈 regime-trader")
    if not s:
        st.warning("No live state found. Start the trader (it writes dashboard_state.json).")
        st.caption(f"Looked for: {DEFAULT_STATE}  or  {FALLBACK_STATE}")
        return

    st.caption(f"Updated: {s.get('timestamp', s.get('saved_at', 'n/a'))}  ·  "
               f"{'PAPER' if s.get('paper', True) else 'LIVE'}")

    # --- REGIME ---
    regime = s.get("regime", "?")
    color = _regime_color(regime)
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"### <span style='color:{color}'>{regime} ({s.get('regime_probability', 0):.0%})</span>",
                unsafe_allow_html=True)
    c2.metric("Stability", f"{s.get('stability_bars', 0)} bars")
    flick = s.get("flicker_rate", 0)
    c3.metric("Flicker", f"{flick}/{s.get('flicker_window', 20)}", delta="high" if flick > 4 else None,
              delta_color="inverse")

    # --- PORTFOLIO ---
    st.subheader("Portfolio")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Equity", f"${s.get('equity', 0):,.0f}")
    p2.metric("Daily P&L", f"${s.get('daily_pnl', 0):,.0f}", f"{s.get('daily_pnl_pct', 0):+.2%}")
    p3.metric("Allocation", f"{s.get('allocation', 0):.0%}")
    p4.metric("Leverage", f"{s.get('leverage', 1.0):.2f}x")

    # --- POSITIONS ---
    st.subheader("Positions")
    positions = s.get("positions", [])
    if positions and isinstance(positions[0], dict):
        st.dataframe(positions, use_container_width=True, hide_index=True)
    else:
        st.caption("No open positions.")

    # --- RECENT SIGNALS ---
    st.subheader("Recent signals")
    signals = s.get("recent_signals", [])
    if signals:
        st.dataframe(signals[-10:], use_container_width=True, hide_index=True)
    else:
        st.caption("No recent signals.")

    # --- RISK ---
    st.subheader("Risk status")
    r1, r2 = st.columns(2)
    with r1:
        _risk_bar("Daily drawdown", s.get("daily_dd", 0.0), s.get("daily_dd_limit", 0.03))
    with r2:
        _risk_bar("From peak", s.get("peak_dd", 0.0), s.get("peak_dd_limit", 0.10))

    # --- SYSTEM ---
    st.subheader("System")
    sy1, sy2, sy3, sy4 = st.columns(4)
    sy1.metric("Data", "✅" if s.get("data_ok", True) else "❌")
    sy2.metric("API", ("✅ " + f"{s.get('api_latency_ms', 0):.0f}ms") if s.get("api_ok", True) else "❌")
    sy3.metric("HMM age", f"{s.get('model_age_days', 0):.0f}d")
    sy4.metric("Mode", "PAPER" if s.get("paper", True) else "LIVE")


if __name__ == "__main__":
    main()
else:
    main()
