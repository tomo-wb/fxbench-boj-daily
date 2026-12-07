"""Yen account scored only with Bank of Japan 17:00 values (no broker prices).

Rules (all amounts in yen):
- One lot is 10,000 units of the base currency, fixed for every order.
- An order made on a decision day fills at that day's BOJ 17:00 value, treated as a mid quote:
  a buy fills at mid + spread/2, a sell at mid - spread/2. Spread: USD/JPY 0.2 sen (0.002 yen),
  EUR/USD 0.3 pips (0.00003 dollar).
- Commission: 0.005% of the traded value on every fill. Carry: 0.002% of the entry value per
  calendar day held (weekends count), charged when the position changes and at the end.
- EUR/USD profit, commission and carry are computed in dollars and converted with the BOJ USD/JPY
  17:00 value of the same day (USD/JPY needs no conversion).
- The remaining position is closed at the BOJ 17:00 value of the liquidation day.
- Equity shown to the model = balance + open profit/loss (valued at the price the position would be
  closed at, i.e. mid -/+ spread/2) - carry accrued since the last settlement.

The model sees only balance, equity, position side/lots/opening time and its previous order, never a
price. There is no margin or loss-cut model: with one lot against 1,000,000 yen it cannot trigger.
"""
from datetime import date

INITIAL_BALANCE_JPY = 1_000_000
LOT_UNITS = 10_000
COMMISSION = 0.00005   # 0.005% per side
CARRY_PER_DAY = 0.00002  # 0.002% per calendar day
SPREAD = {'usdjpy': 0.002, 'eurusd': 0.00003}  # in the quote currency (full spread)
SIDES = ('long', 'short', 'flat')


def decision_time(day):
    return f'{day}T17:00:00+09:00'


class BojAccount:
    def __init__(self, pair, closes, usdjpy_closes=None, *, initial=INITIAL_BALANCE_JPY, lot_units=LOT_UNITS,
                 commission=COMMISSION, carry=CARRY_PER_DAY, spread=None):
        """closes / usdjpy_closes: {'YYYY-MM-DD': BOJ 17:00 value}. usdjpy_closes is required for EUR/USD."""
        if pair not in SPREAD:
            raise ValueError(f'Unknown pair: {pair}')
        if pair == 'eurusd' and usdjpy_closes is None:
            raise ValueError('EUR/USD needs the BOJ USD/JPY 17:00 values for the yen conversion')
        self.pair = pair
        self.closes = closes
        self.usdjpy = usdjpy_closes
        self.initial = initial
        self.lot = lot_units
        self.commission = commission
        self.carry = carry
        self.half = (SPREAD[pair] if spread is None else spread) / 2
        self.balance = float(initial)
        self.side = None
        self.units = 0
        self.entry = 0.0
        self.opened_day = None
        self.carry_from = None
        self.last_day = None
        self.trades = []
        self.orders = []
        self.totals = dict(grossJPY=0.0, commissionJPY=0.0, carryJPY=0.0, spreadJPY=0.0)
        self.max_units = 0

    # prices ------------------------------------------------------------
    def mid(self, day):
        try:
            return self.closes[day]
        except KeyError:
            raise ValueError(f'No BOJ 17:00 value for {self.pair} on {day}') from None

    def yen(self, day):
        """Yen per unit of the quote currency on `day` (1 for USD/JPY)."""
        if self.pair == 'usdjpy':
            return 1.0
        try:
            return self.usdjpy[day]
        except KeyError:
            raise ValueError(f'No BOJ USD/JPY 17:00 value on {day}') from None

    def _exit_price(self, day):
        return self.mid(day) - self.half if self.side == 'long' else self.mid(day) + self.half

    # valuation ---------------------------------------------------------
    def _days(self, day):
        return (date.fromisoformat(day) - date.fromisoformat(self.carry_from)).days

    def accrued(self, day):
        if not self.units:
            return 0.0
        return self.units * self.entry * self.carry * self._days(day) * self.yen(day)

    def unrealized(self, day):
        if not self.units:
            return 0.0
        price = self._exit_price(day)
        quote = self.units * (price - self.entry) if self.side == 'long' else self.units * (self.entry - price)
        return quote * self.yen(day)

    def equity(self, day):
        return self.balance + self.unrealized(day) - self.accrued(day)

    # trading -----------------------------------------------------------
    def _settle_carry(self, day):
        cost = self.accrued(day)
        self.balance -= cost
        self.totals['carryJPY'] += cost
        if self.units:
            self.carry_from = day

    def _fee(self, day, units, price):
        fee = units * price * self.commission * self.yen(day)
        self.balance -= fee
        self.totals['commissionJPY'] += fee
        return fee

    def _close(self, day, cause):
        price = self._exit_price(day)
        quote = self.units * (price - self.entry) if self.side == 'long' else self.units * (self.entry - price)
        pnl = quote * self.yen(day)
        self.balance += pnl
        self.totals['grossJPY'] += pnl
        self.totals['spreadJPY'] += self.units * self.half * self.yen(day)
        fee = self._fee(day, self.units, price)
        self.trades.append(dict(side=self.side, units=self.units, openedAt=decision_time(self.opened_day),
                                closedAt=decision_time(day), entry=self.entry, exit=price,
                                grossJPY=pnl, commissionJPY=fee, cause=cause))
        self.side, self.units, self.entry, self.opened_day, self.carry_from = None, 0, 0.0, None, None

    def _open(self, day, side):
        price = self.mid(day) + self.half if side == 'long' else self.mid(day) - self.half
        self._fee(day, self.lot, price)
        self.totals['spreadJPY'] += self.lot * self.half * self.yen(day)
        self.side, self.units, self.entry = side, self.lot, price
        self.opened_day = self.carry_from = day
        self.max_units = max(self.max_units, self.units)

    def _advance(self, day):
        if self.last_day is not None and day <= self.last_day:
            raise ValueError(f'Orders must be in date order: {day} after {self.last_day}')
        self.last_day = day

    def submit(self, day, side):
        """Move to the target position at the BOJ 17:00 value of `day`."""
        if side not in SIDES:
            raise ValueError(f'Unknown side: {side}')
        self._advance(day)
        self.mid(day), self.yen(day)  # fail before changing anything
        self._settle_carry(day)
        if side == 'flat':
            status = 'filled' if self.units else 'flat'
            if self.units:
                self._close(day, 'order')
        elif self.units and self.side == side:
            status = 'held'
        else:
            if self.units:
                self._close(day, 'order')
            self._open(day, side)
            status = 'filled'
        order = dict(at=decision_time(day), side=side, status=status)
        if side != 'flat':
            order['lots'] = 1
        self.orders.append(order)
        return order

    def settle(self, day):
        """Close what remains at the BOJ 17:00 value of the liquidation day."""
        self._advance(day)
        self.mid(day), self.yen(day)
        self._settle_carry(day)
        if self.units:
            self._close(day, 'final')
            return self.trades[-1]
        return None

    # reporting ---------------------------------------------------------
    def snapshot(self, day, pnl=False):
        """The account as the model sees it on a decision day: yen amounts and the position, no prices.

        With pnl=True two more yen amounts are shown, both before commission and carry (equityJPY has them):
        positionPnlJPY, the open position's profit/loss if closed now (0 without a position), and
        realizedPnlJPY, the total profit/loss of the positions closed so far (spread included)."""
        position = None
        if self.units:
            position = dict(side=self.side, lots=self.units // self.lot, openedAt=decision_time(self.opened_day))
        shown = dict(balanceJPY=round(self.balance), equityJPY=round(self.equity(day)), position=position)
        if pnl:
            shown.update(positionPnlJPY=round(self.unrealized(day)),
                         realizedPnlJPY=round(sum(t['grossJPY'] for t in self.trades)))
        shown['previousOrder'] = dict(self.orders[-1]) if self.orders else None
        return shown

    def result(self, decisions):
        cost = self.totals['commissionJPY'] + self.totals['carryJPY']
        return dict(decisionCount=decisions, tradeCount=len(self.trades),
                    grossJPY=self.totals['grossJPY'], commissionJPY=self.totals['commissionJPY'],
                    carryJPY=self.totals['carryJPY'], costJPY=cost, netJPY=self.balance - self.initial,
                    finalBalanceJPY=self.balance, spreadJPY=self.totals['spreadJPY'],
                    maxUnits=self.max_units, maxLots=self.max_units // self.lot)
