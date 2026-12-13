"""Paper-trading bot for the make.fun pump.fun bonding-curve replay (agent-fun/replay/v2).

Strategy: buy the dip on strong curves, pyramid into the rebound, leave fast.

A curve qualifies when it is deep (at least 12 SOL of real reserve, so the
per-reply 1%-of-reserve cap still allows a meaningful order), its price sits
26-48% below its high of the last 1500 slots (a real pullback, not a collapse),
and buyers are already stepping back in: at least five buy trades and non-negative
net SOL flow over the last 45 slots, with the latest trade a buy.

The first buy is 0.225 SOL (capped by the reserve rule). While the rebound
continues -- price at least 2% above the last buy, net flow still positive, and
the position in profit -- the bot adds 0.3 SOL at a time up to 0.9 SOL committed
per coin. Adding into strength is where the edge is: false starts stay small,
confirmed rebounds get size. Total exposure is capped at 5 SOL of the 10 SOL
bankroll and at most four main positions run at once, which keeps drawdown far
below the 50% guardrail.

Every position exits whole on the first of: 8% stop loss, 20% take profit,
trailing stop (armed at +18%, exits 16% below the peak close value), a creator
sell, a stale tape while underwater, or 700 slots held (waived while up 25%+).
Sells go out with wide slippage tolerance -- a rejected exit is worse than a
slightly worse fill -- and a failed or rejected sell is retried next batch.

Guardrail pacing: the run needs round trips of at least 0.01 SOL on at least 20
coins. If filled round trips lag a pace spread over an assumed six-hour window,
tiny probe round trips (buy 0.02 SOL of a liquid curve with positive recent
flow, sell as soon as the buy lands) top the count up to 28 coins. Probes are
cheap insurance and stop once the count is safe.

Deterministic: no clock, no randomness, no I/O, standard library only.
Iteration is over insertion-ordered dicts fed by the batch stream, and every
tie is broken by mint address, so two executions produce identical orders.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = 1_000_000_000

PARAMS = {
    # entry signal
    "flow_window": 45,            # slots of tape for net flow / buy count
    "high_window": 1500,          # slots for the recent high
    "min_rq": 12 * SOL,           # real SOL reserve floor at entry
    "dd_min": 0.26,               # fall from the recent high, fraction
    "dd_max": 0.48,
    "min_net": 0,                 # net SOL flow over the flow window
    "min_buys": 5,                # buy trades over the flow window
    # sizing
    "initial": 225_000_000,       # first buy, lamports (reserve cap applies)
    "add": 300_000_000,           # each pyramid add
    "max_stake": 900_000_000,     # most lamports committed to one coin
    "min_buy": 20_000_000,        # smallest buy worth sending
    "max_exposure": 5 * SOL,
    "max_main": 4,                # main positions at once (one slot for probes)
    "add_step": 0.02,             # add only if price >= last buy * (1 + this)
    "add_min_net": 200_000_000,   # add only while net flow stays above this
    "buy_slip_bps": 2000,
    # exits
    "stop_loss": 0.08,
    "take_profit": 0.20,
    "trail_arm": 0.18,
    "trail": 0.16,
    "max_hold": 700,              # slots
    "hold_if_up": 0.25,           # time limit waived while up at least this
    "stale_slots": 500,           # no trade this long and underwater: leave
    "cooldown": 250,              # slots before the same coin may re-enter
    "max_entries": 2,             # per coin over the run
    # guardrail probes
    "probe_target_coins": 28,
    "probe_sol": 20_000_000,
    "probe_min_rq": 3 * SOL,
    "probe_max_rq": 45 * SOL,
    "window_secs": 21600,         # assumed window length for pacing
}


class Book:
    """Rolling tape for one curve: a short flow window plus a long-window high."""

    __slots__ = ("created", "creator", "last_trade_slot", "ticks", "net",
                 "buys", "highs", "entries", "cool_until")

    def __init__(self, created, creator):
        self.created = created
        self.creator = creator
        self.last_trade_slot = created
        self.ticks = deque()      # (slot, signed_flow, is_buy)
        self.net = 0
        self.buys = 0
        self.highs = deque()      # monotonic (slot, price, rq) over high_window
        self.entries = 0
        self.cool_until = -1

    def add_trade(self, slot, price, rq, flow, is_buy, flow_window, high_window):
        self.last_trade_slot = slot
        self.ticks.append((slot, flow, is_buy))
        self.net += flow
        if is_buy:
            self.buys += 1
        while self.highs and self.highs[-1][1] <= price:
            self.highs.pop()
        self.highs.append((slot, price, rq))
        self.prune(slot, flow_window, high_window)

    def prune(self, slot, flow_window, high_window):
        cutoff = slot - flow_window
        ticks = self.ticks
        while ticks and ticks[0][0] <= cutoff:
            _, flow, is_buy = ticks.popleft()
            self.net -= flow
            if is_buy:
                self.buys -= 1
        long_cutoff = slot - high_window
        while self.highs and self.highs[0][0] <= long_cutoff:
            self.highs.popleft()

    @property
    def last_was_buy(self):
        return bool(self.ticks) and self.ticks[-1][2]


class Position:
    __slots__ = ("entry_slot", "peak_value", "committed", "last_buy_slot",
                 "last_buy_price", "exiting", "probe")

    def __init__(self, slot, price, amount, probe):
        self.entry_slot = slot
        self.peak_value = 0
        self.committed = amount
        self.last_buy_slot = slot
        self.last_buy_price = price
        self.exiting = False
        self.probe = probe


class Strategy:
    def __init__(self, params=None):
        self.p = dict(PARAMS)
        if params:
            self.p.update(params)
        self.books = {}
        self.positions = {}        # mint -> Position (decided, may not have filled)
        self.bought_coins = set()  # mints with a filled buy >= 0.01 SOL
        self.round_trips = set()   # mints bought >= 0.01 SOL and later sold
        self.first_block_time = None
        self.first_slot = None
        self.entry_log = []

    @staticmethod
    def _price(curve):
        if curve is None or curve.virtual_token_reserves <= 0:
            return None
        return curve.virtual_quote_reserves / curve.virtual_token_reserves

    def _close_value(self, state, mint):
        """Estimated lamports from selling the whole position now, fees included."""
        holding = state.positions.get(mint)
        curve = state.curves.get(mint)
        if holding is None or curve is None or holding.token_amount <= 0:
            return 0
        tokens = holding.token_amount
        gross = tokens * curve.virtual_quote_reserves // (
            curve.virtual_token_reserves + tokens)
        if gross > curve.real_quote_reserves:
            gross = curve.real_quote_reserves
        proceeds = gross - gross * 125 // 10000
        return proceeds - state.tx_fee_lamports()

    def _exposure(self, state):
        total = 0
        for mint, pos in self.positions.items():
            holding = state.positions.get(mint)
            total += holding.cost_lamports if holding else pos.committed
        return total

    def on_batch(self, state, batch):
        p = self.p
        slot = batch["slot"]
        if self.first_slot is None:
            self.first_slot = slot
        orders = []
        touched = []               # mints with a trade this batch, in event order
        dev_sell_now = set()

        for fill in batch["fills"]:
            mint = fill["mint"]
            if fill["status"] != "filled":
                pos = self.positions.get(mint)
                if pos is not None and fill["side"] == "sell":
                    pos.exiting = False      # a failed/rejected sell is retried
                elif pos is not None and fill["side"] == "buy" \
                        and mint not in state.positions:
                    self.positions.pop(mint, None)
                continue
            if fill["side"] == "buy":
                if int(fill["quote_lamports"]) >= 10_000_000:
                    self.bought_coins.add(mint)
            elif mint in self.bought_coins:
                self.round_trips.add(mint)

        for event in batch["events"]:
            mint = event["mint"]
            kind = event["event"]
            if self.first_block_time is None and event.get("block_time"):
                self.first_block_time = int(event["block_time"])
            if kind == "CreateEvent":
                if mint not in self.books:
                    self.books[mint] = Book(slot, event.get("creator"))
                continue
            book = self.books.get(mint)
            if book is None:
                book = self.books[mint] = Book(slot, event.get("creator"))
            if kind == "CompleteEvent":
                continue
            curve = state.curves.get(mint)
            price = self._price(curve)
            if price is None:
                continue
            amount = int(event.get("quote_amount") or event.get("sol_amount") or 0)
            is_buy = bool(event.get("is_buy"))
            if not is_buy and book.creator is not None \
                    and event.get("user") == book.creator:
                dev_sell_now.add(mint)
            book.add_trade(slot, price, curve.real_quote_reserves,
                           amount if is_buy else -amount, is_buy,
                           p["flow_window"], p["high_window"])
            touched.append(mint)

        # Drop meta for positions no longer held and with nothing pending.
        pending_mints = {o.order["mint"] for o in state.pending.values()}
        for mint in list(self.positions):
            if mint not in state.positions and mint not in pending_mints:
                book = self.books.get(mint)
                if book is not None:
                    book.cool_until = slot + p["cooldown"]
                del self.positions[mint]

        # A sell that filled only the tokens held when it was decided (an add
        # landed after it) leaves a remainder: allow exiting again.
        pending_sells = {o.order["mint"] for o in state.pending.values()
                         if o.order["side"] == "sell"}
        for mint, pos in self.positions.items():
            if pos.exiting and mint not in pending_sells:
                pos.exiting = False

        free = state.free_cash_lamports()
        tx = state.tx_fee_lamports()
        max_orders = state.hello["caps"]["max_orders_per_batch"]

        # --- exits first: freeing a slot matters more than a new entry ---
        for mint in sorted(self.positions):
            pos = self.positions[mint]
            holding = state.positions.get(mint)
            if holding is None or pos.exiting:
                continue
            if any(o.order["mint"] == mint and o.order["side"] == "sell"
                   for o in state.pending.values()):
                continue
            curve = state.curves.get(mint)
            if curve is not None and curve.complete:
                continue
            value = self._close_value(state, mint)
            cost = holding.cost_lamports
            if value > pos.peak_value:
                pos.peak_value = value
            book = self.books.get(mint)
            reason = (
                pos.probe
                or (cost > 0 and value <= cost * (1 - p["stop_loss"]))
                or (cost > 0 and value >= cost * (1 + p["take_profit"]))
                or (pos.peak_value >= cost * (1 + p["trail_arm"])
                    and value <= pos.peak_value * (1 - p["trail"]))
                or mint in dev_sell_now
                or (slot - pos.entry_slot >= p["max_hold"]
                    and not (cost > 0 and value >= cost * (1 + p["hold_if_up"])))
                or (book is not None
                    and slot - book.last_trade_slot >= p["stale_slots"]
                    and value < cost)
            )
            if reason and len(orders) < max_orders and free >= tx:
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": holding.token_amount,
                               "max_slippage_bps": 10000})
                pos.exiting = True
                free -= tx

        # --- pyramid adds into strength ---
        for mint in sorted(self.positions):
            pos = self.positions[mint]
            if pos.probe or pos.exiting or mint not in state.positions:
                continue
            if slot <= pos.last_buy_slot or pos.committed >= p["max_stake"]:
                continue
            if any(o.order["mint"] == mint for o in state.pending.values()):
                continue
            book = self.books.get(mint)
            curve = state.curves.get(mint)
            price = self._price(curve)
            if book is None or price is None or curve.complete:
                continue
            book.prune(slot, p["flow_window"], p["high_window"])
            if book.net < p["add_min_net"]:
                continue
            if pos.last_buy_price and price < pos.last_buy_price * (1 + p["add_step"]):
                continue
            value = self._close_value(state, mint)
            cost = state.positions[mint].cost_lamports
            if cost > 0 and value < cost:      # only add to a position that is up
                continue
            amount = min(p["add"], p["max_stake"] - pos.committed,
                         state.max_buy_lamports(mint) * 97 // 100)
            if amount < p["min_buy"] or len(orders) >= max_orders:
                continue
            if free < amount + tx or self._exposure(state) + amount > p["max_exposure"]:
                continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": p["buy_slip_bps"]})
            pos.committed += amount
            pos.last_buy_slot = slot
            pos.last_buy_price = price
            free -= amount + tx

        # --- new dip entries, best score first ---
        main_open = sum(1 for pos in self.positions.values() if not pos.probe)
        committed_count = state.committed_position_count()
        max_open = state.hello["caps"]["max_open_positions"]
        candidates = []
        seen = set()
        for mint in touched:
            if mint in seen or mint in self.positions:
                continue
            seen.add(mint)
            book = self.books.get(mint)
            curve = state.curves.get(mint)
            if book is None or curve is None or curve.complete:
                continue
            if book.entries >= p["max_entries"] or slot < book.cool_until:
                continue
            price = self._price(curve)
            if price is None:
                continue
            score = self._dip_score(book, curve, price, slot)
            if score is not None:
                candidates.append((-score, mint, price))
        candidates.sort()
        for _, mint, price in candidates:
            if main_open >= p["max_main"] or committed_count >= max_open:
                break
            if len(orders) >= max_orders:
                break
            amount = min(p["initial"], state.max_buy_lamports(mint) * 97 // 100)
            if amount < p["min_buy"]:
                continue
            if free < amount + tx or self._exposure(state) + amount > p["max_exposure"]:
                continue
            orders.append({"side": "buy", "mint": mint, "quote_lamports": amount,
                           "max_slippage_bps": p["buy_slip_bps"]})
            self.positions[mint] = Position(slot, price, amount, False)
            self.books[mint].entries += 1
            self.entry_log.append((mint, slot, "dip", amount))
            main_open += 1
            committed_count += 1
            free -= amount + tx

        # --- guardrail probes if round trips lag the pace ---
        if self._probe_needed(batch, slot) and committed_count < max_open \
                and len(orders) < max_orders:
            probe = self._pick_probe(state, touched, slot)
            if probe is not None:
                mint, price = probe
                amount = min(p["probe_sol"], state.max_buy_lamports(mint) * 97 // 100)
                if amount >= p["min_buy"] and free >= amount + tx:
                    orders.append({"side": "buy", "mint": mint,
                                   "quote_lamports": amount,
                                   "max_slippage_bps": 3000})
                    self.positions[mint] = Position(slot, price, amount, True)
                    free -= amount + tx

        return orders

    def _dip_score(self, book, curve, price, slot):
        """Score if the curve is a qualifying dip, else None."""
        p = self.p
        rq = curve.real_quote_reserves
        if rq < p["min_rq"]:
            return None
        book.prune(slot, p["flow_window"], p["high_window"])
        if not book.highs:
            return None
        high_slot, high_price, high_rq = book.highs[0]
        if high_rq < p["min_rq"] or slot - high_slot < 30:
            return None
        dd = 1 - price / high_price
        if not (p["dd_min"] <= dd <= p["dd_max"]):
            return None
        if book.net < p["min_net"] or book.buys < p["min_buys"]:
            return None
        if not book.last_was_buy:
            return None
        return dd + book.net / max(rq, 1)

    def _elapsed_secs(self, batch, slot):
        times = [int(e["block_time"]) for e in batch["events"] if e.get("block_time")]
        if times and self.first_block_time:
            return max(0, max(times) - self.first_block_time)
        return max(0, (slot - (self.first_slot or slot)) * 0.4)

    def _probe_needed(self, batch, slot):
        p = self.p
        done = len(self.round_trips | (self.bought_coins & set(self.positions)))
        if done >= p["probe_target_coins"]:
            return False
        elapsed = self._elapsed_secs(batch, slot)
        pace = p["probe_target_coins"] * min(1.0, elapsed / p["window_secs"])
        return done + 1 < pace or elapsed > p["window_secs"] * 0.8

    def _pick_probe(self, state, touched, slot):
        p = self.p
        best = None
        seen = set()
        for mint in touched:
            if mint in seen or mint in self.positions or mint in self.round_trips:
                continue
            seen.add(mint)
            curve = state.curves.get(mint)
            book = self.books.get(mint)
            if curve is None or book is None or curve.complete:
                continue
            rq = curve.real_quote_reserves
            if not (p["probe_min_rq"] <= rq <= p["probe_max_rq"]):
                continue
            book.prune(slot, p["flow_window"], p["high_window"])
            if book.net < 0 or book.buys < 2:
                continue
            price = self._price(curve)
            if price is None:
                continue
            key = (-book.net, mint)
            if best is None or key < best[0]:
                best = (key, mint, price)
        if best is None:
            return None
        return best[1], best[2]


_strategy = Strategy()


def on_batch(state, batch):
    return _strategy.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bot.run(on_batch)
