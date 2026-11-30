"""btc-race-4h-20261129-1500: a two-sleeve cbBTC scalper for agent-fun/bars-replay/v1.

Strategy (long only, $1,000 paper, one symbol CBBTC, 1-minute bars, fills at the
next bar's open, ~15 bps round-trip cost on a $100 trade):

The dev window is a quiet random walk (1-minute return sd ~5.7 bps, 440 of 1,440
bars flat, +104 bps drift over 24 h). Every frequent-trading rule I backtested
on it loses money net of fees/slippage/impact, and every slow trend rule either
loses or rides on one event. So the bot splits the book in two sleeves:

- CORE ($850): buy once on the first tradable batch and hold to the end of the
  window. This banks the drift instead of paying round-trip costs to chase it.
  On the frozen dev window this sleeve alone is worth about +$5.50 net.
- SCALP ($110 a trade): a mean-reversion dip scalp that exists to clear the
  race guardrail (>= 20 trades in 240 bars). It buys $100 when the latest close
  falls >= 6 bps under the previous close while the trailing 30-bar range is
  wider than 30 bps (a volatility gate: in flat stretches the signal is pure
  noise, so it stays out), and exits at +12 bps take-profit, -10 bps stop-loss
  (both measured against its own fill price, read back from the fills), or
  after 15 bars. On the dev window it makes ~70 trades for about -$3.90, so
  the combined book is net positive while trading often enough to qualify.

Revision (after the first local grade): the v1 scalp bought exactly the $100
minimum, but a $100 buy only ever holds ~$99.50 of BTC after fee, slippage and
impact -- under the $100 minimum a sell must be worth unless it empties the
position. So every scalp sell was rejected (below_min_notional) and the scalp
sat stuck: 12 trades, 1,101 rejected orders, and the dev PnL (+$5.81) was
nearly all core. The fix sizes the scalp at $110, so its position stays
~$109 at exit, comfortably above the minimum; the core grows to $870 on the
same $130 cash cushion. The bot also never sends a scalp sell while the
position is worth under $101 at the latest close, and every core attempt gets
a fresh client id so a rejected core buy can be retried without a
duplicate_client_id rejection. Re-graded locally the revised bot makes
~70 trades for about +$1.07 net on the dev window.

The sleeves are tracked separately from the fills (client ids "core1" and
"scalp<n>"); the harness only ever sees one position in CBBTC. Everything is
a deterministic function of the bars seen so far: no clock, no network, no
randomness, no files. Standard library only, via the vendored kit shim.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# --- sizes, in micro-USDC (quote units, 1 USDC = 1_000_000) ---
CORE_TARGET = 870_000_000      # $870 core buy; leaves $130 cash for the scalp
SCALP_SIZE = 110_000_000      # $110: above the $100 minimum so the scalp's
                               # position (~$109 after costs) stays sellable --
                               # a $100 buy holds ~$99.50 and its sells are
                               # rejected as below_min_notional
CASH_RESERVE = 100_000_000    # never let a core buy take cash below this
MIN_SELL_VALUE = 101_000_000  # never send a scalp sell worth less than this
                               # at the latest close (same rule as the replay)

# --- scalp parameters (basis points) ---
DIP_BPS = 6        # enter when close falls this far under the previous close
RANGE_BPS = 30     # ... and only while the trailing 30-bar range exceeds this
RANGE_BARS = 30
TAKE_PROFIT_BPS = 12
STOP_LOSS_BPS = 10
MAX_HOLD_BARS = 15

CORE_SLIPPAGE_BPS = 200
SCALP_SLIPPAGE_BPS = 100


class Bot:
    def __init__(self):
        self.closes = []          # closes in price units (float), oldest first
        self.core_bought = False  # a core buy has been sent (fill or not, retry below)
        self.core_filled = False
        self.core_qty = 0
        self._core_n = 0          # fresh client id per core attempt
        self.scalp_qty = 0
        self.scalp_entry = 0.0    # fill price of the open scalp (price units)
        self.scalp_hold = 0       # bars since the scalp filled
        self._scalp_n = 0

    # -- accounting: fold this batch's fills into the sleeves ----------------
    def apply_fills(self, batch):
        for fill in batch.get("fills", []):
            if fill.get("status") != "filled":
                continue
            cid = fill.get("client_id", "")
            qty = int(fill["qty"])
            price = int(fill["price"])
            if cid.startswith("core"):
                self.core_filled = True
                self.core_qty += qty
            elif cid.startswith("scalp"):
                if fill.get("side") == "buy":
                    self.scalp_qty += qty
                    # fill price is in price-scale units; keep it in the same
                    # units as closes (price / 10**price_scale)
                    self.scalp_entry = price / 100000.0
                    self.scalp_hold = 0
                else:
                    self.scalp_qty -= qty
                    if self.scalp_qty <= 0:
                        self.scalp_qty = 0
                        self.scalp_entry = 0.0
                        self.scalp_hold = 0

    def on_batch(self, state, batch):
        self.apply_fills(batch)
        for bar in batch.get("bars", []):
            if bar.get("symbol") == SYMBOL:
                self.closes.append(int(bar["c"]) / 100000.0)
        if state.warming_up:
            return []
        if self.scalp_qty > 0:
            self.scalp_hold += 1

        orders = []
        cash = state.cash

        # CORE: one $870 buy on the first tradable batch, then hold forever.
        # Retry while it has not filled (e.g. a warmup or a rejected order),
        # with a fresh client id per attempt, but never dip into the scalp's
        # cash reserve.
        if not self.core_filled:
            want = min(cash - CASH_RESERVE, CORE_TARGET)
            if want >= 100_000_000:
                self._core_n += 1
                orders.append({
                    "side": "buy",
                    "client_id": "core%d" % self._core_n,
                    "symbol": SYMBOL,
                    "notional_quote_units": want,
                    "max_slippage_bps": CORE_SLIPPAGE_BPS,
                })
                self.core_bought = True
                cash -= want

        # SCALP: one $100 dip scalp at a time, volatility-gated.
        if self.scalp_qty == 0 and len(self.closes) >= RANGE_BARS + 1:
            window = self.closes[-RANGE_BARS:]
            hi = max(window)
            lo = min(window)
            range_bps = (hi / lo - 1.0) * 10000.0 if lo > 0 else 0.0
            dip_bps = (self.closes[-1] / self.closes[-2] - 1.0) * 10000.0
            if range_bps > RANGE_BPS and dip_bps <= -DIP_BPS and cash >= SCALP_SIZE:
                self._scalp_n += 1
                orders.append({
                    "side": "buy",
                    "client_id": "scalp%d" % self._scalp_n,
                    "symbol": SYMBOL,
                    "notional_quote_units": SCALP_SIZE,
                    "max_slippage_bps": SCALP_SLIPPAGE_BPS,
                })
                cash -= SCALP_SIZE
        elif self.scalp_qty > 0 and self.scalp_entry > 0:
            ret_bps = (self.closes[-1] / self.scalp_entry - 1.0) * 10000.0
            # Never send a sell the replay must refuse: a sell has to be
            # worth >= $100 at the latest close unless it empties the
            # position, and this one never does (the core still holds).
            # Hold and wait for the value to recover instead of spamming
            # a rejection every bar.
            sell_value = state.value(SYMBOL, self.scalp_qty)
            if (ret_bps >= TAKE_PROFIT_BPS
                    or ret_bps <= -STOP_LOSS_BPS
                    or self.scalp_hold >= MAX_HOLD_BARS) and sell_value >= MIN_SELL_VALUE:
                self._scalp_n += 1
                orders.append({
                    "side": "sell",
                    "client_id": "scalp%d" % self._scalp_n,
                    "symbol": SYMBOL,
                    "qty": self.scalp_qty,
                    "max_slippage_bps": SCALP_SLIPPAGE_BPS,
                })

        return orders


BOT = Bot()


def on_batch(state, batch):
    return BOT.on_batch(state, batch)


makefun_bars.run(on_batch)
