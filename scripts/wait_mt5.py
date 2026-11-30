"""Block until the MetaTrader5 terminal is initialized and logged in (or give up).

Used by the auto-start launcher so the bot/monitor only start once MT5 is ready.
Exit 0 when connected, 1 on timeout.
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import MetaTrader5 as mt5  # noqa: E402
import main  # noqa: E402


def main_wait(attempts: int = 40, delay: float = 3.0) -> int:
    creds = main.load_credentials()
    for _ in range(attempts):
        try:
            if mt5.initialize() and mt5.login(
                int(creds["username"]), password=creds["password"], server=creds["server"]
            ):
                mt5.shutdown()
                print("MT5 ready")
                return 0
        except Exception:  # noqa: BLE001
            pass
        time.sleep(delay)
    print("MT5 not ready:", mt5.last_error())
    return 1


if __name__ == "__main__":
    raise SystemExit(main_wait())
