#!/usr/bin/env python3
"""Hourly SOL/USDC paper-trading bot: mean-reversion RSI/Bollinger.

Speaks agent-fun/bars-replay/v1 on stdin/stdout, implemented directly:
the harness sends one `hello`, then one `batch` of hourly bars per step
(orders decided on a batch fill at the next bar's open), then `done`.
We answer every batch with exactly one `reply` echoing its seq.

Strategy (deterministic, stdlib only, no network, no files):
  * For every symbol keep the close history and compute a Bollinger
    z-score (16 bars) and an RSI (10 bars).
  * Buy weakness only: price stretched below its mean (z <= -1.15)
    with RSI oversold (<= 40), or an extreme stretch (z <= -1.9).
    A deep downtrend guard (price far under its 24-bar mean) blocks
    catching a falling knife unless the stretch is extreme. In a
    clear uptrend (price at least 1.5% above its 24-bar mean and 1%
    above its 36-bar mean) a smaller core tranche (at most 6%) is
    also bought on a shallow dip to/below the mean, so exposure is
    not left behind if the window rises instead of falling.
  * Conservative sizing: 6-16% of equity per symbol, scaled by how
    oversold the setup is and inversely by recent volatility, always
    under the 25% weight cap, at most 5 open positions, cash kept back.
    One smaller averaging-down tranche is allowed on a deeper stretch.
  * Exits: reversion to/above the mean (z >= 0.8 or RSI >= 68),
    a trailing exit once a gain is banked (give back 2.5% from the
    peak after +1.5%), a hard stop at -6% from average cost, and a
    time stop so stale positions do not sit through the window.
  * If few trades have happened by bar 40 the entry bar is lowered a
    little, so the minimum-trades guardrail is not missed in a calm
    72-bar final window.
"""

import json
import math
import sys

BOLL_N = 16
RSI_N = 10
TREND_N = 24
MAX_POSITIONS = 5
MAX_SLIPPAGE_BPS = 350


def mean(xs):
    return sum(xs) / len(xs)


def pstdev(xs, mu):
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


def rsi(closes, n=RSI_N):
    """Simple-average RSI over the last n moves; 50 when undecided."""
    if len(closes) < n + 1:
        return 50.0
    gains = 0.0
    losses = 0.0
    for i in range(len(closes) - n, len(closes)):
        d = closes[i] - closes[i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    if losses == 0.0:
        return 100.0 if gains > 0 else 50.0
    rs = (gains / n) / (losses / n)
    return 100.0 - 100.0 / (1.0 + rs)


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.quote_scale = hello["capital"]["quote_scale"]
        self.caps = hello["caps"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.warmup = hello.get("warmup_bars", 0)
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}          # symbol -> last bar dict
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}       # symbol -> (qty, cost_quote_units)
        self.peak = {}            # symbol -> highest close since entry
        self.entered_seq = {}     # symbol -> seq first seen held
        self.last_buy_seq = {}    # symbol -> seq of last buy order
        self.last_sell_seq = {}   # symbol -> seq of last sell order
        self.pending = set()      # symbols with an order awaiting fill
        self.trades = 0           # filled orders seen
        self.counter = 0

    # -- accounting helpers -------------------------------------------------
    def price(self, symbol):
        bar = self.latest.get(symbol)
        if bar is None:
            return None
        return int(bar["c"]) / (10 ** self.symbols[symbol]["price_scale"])

    def position_value(self, symbol):
        """Held quantity valued at the latest close, in quote units."""
        held = self.positions.get(symbol)
        bar = self.latest.get(symbol)
        if not held or bar is None:
            return 0
        s = self.symbols[symbol]
        return (held[0] * int(bar["c"]) * 10 ** self.quote_scale
                // 10 ** (s["qty_scale"] + s["price_scale"]))

    def avg_cost_price(self, symbol):
        held = self.positions.get(symbol)
        if not held or held[0] == 0:
            return None
        s = self.symbols[symbol]
        qty = held[0] / (10 ** s["qty_scale"])
        cost = held[1] / (10 ** self.quote_scale)
        return cost / qty if qty else None

    def next_id(self):
        self.counter += 1
        return "mr%d" % self.counter

    # -- indicators ---------------------------------------------------------
    def indicators(self, symbol):
        closes = self.closes[symbol]
        if len(closes) < 10:
            return None
        window = closes[-BOLL_N:]
        mu = mean(window)
        sd = pstdev(window, mu)
        if mu <= 0 or sd <= 0:
            return None
        z = (closes[-1] - mu) / sd
        trend = mean(closes[-TREND_N:]) if len(closes) >= TREND_N else mu
        long_trend = mean(closes[-36:]) if len(closes) >= 36 else trend
        return {
            "z": z,
            "rsi": rsi(closes),
            "mu": mu,
            "rel_vol": sd / mu,          # Bollinger sigma as a fraction
            "trend_ratio": closes[-1] / trend if trend > 0 else 1.0,
            "long_trend_ratio": closes[-1] / long_trend if long_trend > 0 else 1.0,
            "last": closes[-1],
        }

    # -- one batch ----------------------------------------------------------
    def on_batch(self, batch):
        seq = batch["seq"]
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym not in self.symbols:
                continue
            self.latest[sym] = bar
            self.closes[sym].append(
                int(bar["c"]) / (10 ** self.symbols[sym]["price_scale"]))
        for fill in batch.get("fills", []):
            self.pending.discard(fill["symbol"])
            if fill["status"] == "filled":
                self.trades += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"] if int(p["qty"]) > 0
        }
        for sym in list(self.peak):
            if sym not in self.positions:
                del self.peak[sym]
                self.entered_seq.pop(sym, None)
        for sym in self.positions:
            p = self.price(sym)
            if p is None:
                continue
            if sym not in self.peak:
                self.peak[sym] = p
                self.entered_seq[sym] = seq
            elif p > self.peak[sym]:
                self.peak[sym] = p

        orders = []
        if seq < self.warmup:
            return orders

        ind = {}
        for sym in self.symbols:
            got = self.indicators(sym)
            if got is not None:
                ind[sym] = got

        # ---- exits first: free cash/positions before considering buys ----
        for sym in sorted(self.positions):
            if sym in self.pending or sym not in ind:
                continue
            p = self.price(sym)
            cost = self.avg_cost_price(sym)
            if p is None or cost is None:
                continue
            gain = p / cost - 1.0
            peak = self.peak.get(sym, p)
            held_bars = seq - self.entered_seq.get(sym, seq)
            z, r = ind[sym]["z"], ind[sym]["rsi"]
            sell = (
                z >= 0.8 or r >= 68.0                       # reverted / hot
                or gain <= -0.06                            # hard stop
                or (gain >= 0.015 and p <= peak * 0.975)    # trailing exit
                or (held_bars >= 40 and z >= -0.2)          # time stop
                or held_bars >= 56                          # stale, leave
            )
            if sell:
                orders.append({
                    "side": "sell",
                    "client_id": self.next_id(),
                    "symbol": sym,
                    "qty": str(self.positions[sym][0]),
                    "max_slippage_bps": MAX_SLIPPAGE_BPS,
                })
                self.pending.add(sym)
                self.last_sell_seq[sym] = seq

        # ---- entries: rank oversold candidates, most stretched first ----
        # A calm window still has to clear the minimum-trades guardrail.
        urgent = seq >= 40 and self.trades < 6
        z_bar = -0.75 if urgent else -1.15
        rsi_bar = 46.0 if urgent else 40.0
        room_slots = MAX_POSITIONS - len(self.positions)
        cash_left = self.cash
        candidates = []
        for sym, got in ind.items():
            if sym in self.pending:
                continue
            held = sym in self.positions
            if held:
                # Only one averaging-down tranche, on a deeper stretch,
                # at least 6 bars after the previous buy, weight < 18%.
                weight = self.position_value(sym) / self.equity if self.equity else 0
                if not (got["z"] <= -2.1 and got["rsi"] <= 34.0
                        and seq - self.last_buy_seq.get(sym, -99) >= 6
                        and weight < 0.18):
                    continue
            core = False
            if not held:
                if room_slots <= 0:
                    continue
                stretched = got["z"] <= z_bar and got["rsi"] <= rsi_bar
                extreme = got["z"] <= -1.9 and got["rsi"] <= 45.0
                # Shallow dip inside an uptrend: a smaller core tranche,
                # so a rising window is not watched from cash.
                core = (got["trend_ratio"] >= 1.015
                        and got["long_trend_ratio"] >= 1.01
                        and -0.5 <= got["z"] <= 0.0
                        and 45.0 <= got["rsi"] <= 60.0
                        and seq >= 24)
                if not (stretched or extreme or core):
                    continue
                # Falling-knife guard: far below the 24-bar mean is a
                # downtrend, not a dip, unless the stretch is extreme.
                if got["trend_ratio"] < 0.88 and got["z"] > -2.4:
                    continue
            candidates.append((got["z"], sym, got, held, core))
        candidates.sort(key=lambda c: (c[0], c[1]))

        for _z, sym, got, held, core in candidates:
            if len(orders) >= self.caps["max_orders_per_bar"]:
                break
            if not held and room_slots <= 0:
                continue
            # Conservative sizing: deeper stretch -> a bit more, higher
            # volatility -> less. 6% floor, 16% ceiling of equity; a
            # shallow-dip core tranche is deliberately smaller.
            strength = min(1.0, max(0.0, (-got["z"] - 1.0) / 1.5))
            vol_factor = min(1.15, max(0.55, 0.02 / max(got["rel_vol"], 1e-9)))
            frac = (0.06 + 0.07 * strength) * vol_factor
            if core:
                frac = min(frac, 0.06)
            if held:
                frac = min(frac, 0.05)
            frac = min(frac, 0.16)
            notional = int(self.equity * frac)
            # Stay under the weight cap with headroom for price moves.
            cap_room = int(self.equity * min(
                self.caps["max_weight_bps"] / 10000.0, 0.20)) \
                - self.position_value(sym)
            notional = min(notional, cap_room, int(cash_left * 0.92))
            if notional < max(self.min_notional, 1):
                continue
            orders.append({
                "side": "buy",
                "client_id": self.next_id(),
                "symbol": sym,
                "notional_quote_units": str(notional),
                "max_slippage_bps": MAX_SLIPPAGE_BPS,
            })
            self.pending.add(sym)
            self.last_buy_seq[sym] = seq
            cash_left -= notional
            if not held:
                room_slots -= 1
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            orders = bot.on_batch(msg) if bot is not None else []
            out.write(json.dumps(
                {"type": "reply", "seq": msg["seq"], "orders": orders},
                separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
