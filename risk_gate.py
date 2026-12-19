"""Pre-trade risk gate, simplified from the one in TradePilot.

Plain rules, no model. An agent can propose an order; this decides the size or refuses it, and gives the reasons.
The full version also covers market hours, sector caps, duplicate proposals, loss streaks and exits checked against the broker.
The limits below are examples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    risk_per_trade: float = 0.005      # share of equity lost if the stop is hit
    max_position: float = 0.10         # share of equity in one position
    max_gross: float = 0.60            # share of equity invested in total
    daily_loss_halt: float = 0.015


@dataclass(frozen=True)
class Book:
    equity: float
    invested: float = 0.0
    pnl_today: float = 0.0
    held: frozenset[str] = frozenset()
    kill_switch: bool = False


def check_entry(symbol: str, price: float, stop: float | None, book: Book, limits: Limits = Limits()) -> dict:
    """Size a long entry, or refuse it. Returns {ok, qty, binding, blocks}."""
    blocks = []
    if book.kill_switch:
        blocks.append("kill switch is on: no new entries")
    if book.pnl_today <= -limits.daily_loss_halt * book.equity:
        blocks.append("daily loss halt")
    if symbol in book.held:
        blocks.append("already held: no averaging down")
    if not (math.isfinite(price) and price > 0):
        blocks.append("invalid price")
    elif stop is None:
        blocks.append("entry needs a stop-loss price")
    elif not (math.isfinite(stop) and 0 <= stop < price):
        blocks.append("stop must be below the price")
    if blocks:
        return {"ok": False, "qty": 0, "binding": None, "blocks": blocks}

    caps = {
        "risk": math.floor(book.equity * limits.risk_per_trade / (price - stop)),
        "position": math.floor(book.equity * limits.max_position / price),
        "gross exposure": math.floor(max(book.equity * limits.max_gross - book.invested, 0) / price),
    }
    binding = min(caps, key=caps.get)
    qty = caps[binding]
    return {"ok": qty > 0, "qty": qty, "binding": binding, "blocks": [] if qty else [f"{binding} cap leaves no room"]}


if __name__ == "__main__":
    book = Book(equity=100_000)
    cases = {
        "wide stop": check_entry("AAA", 500, 450, book),
        "tight stop": check_entry("AAA", 500, 495, book),
        "no stop": check_entry("AAA", 500, None, book),
        "after a bad day": check_entry("AAA", 500, 450, Book(equity=100_000, pnl_today=-2_000)),
        "kill switch": check_entry("AAA", 500, 450, Book(equity=100_000, kill_switch=True)),
    }
    for name, result in cases.items():
        print(f"{name:16} {result}")
    assert cases["wide stop"]["qty"] == 10 and cases["wide stop"]["binding"] == "risk"
    assert cases["tight stop"]["qty"] == 20 and cases["tight stop"]["binding"] == "position"
    assert not any(cases[k]["ok"] for k in ("no stop", "after a bad day", "kill switch"))
    print("checks passed")
