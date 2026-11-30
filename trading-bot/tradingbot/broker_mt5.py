"""MetaTrader 5 broker adapter (Windows only).

STATUS: written against the official MetaTrader5 Python API but NOT yet run against a
live terminal. Validate on a DEMO account with check_mt5.py before trusting it.
It refuses to connect to a real-money account unless require_demo=False.
"""
import math
import time
from datetime import datetime, timedelta, timezone

from .models import AccountInfo, BrokerPending, BrokerReject, ClosedTrade, Position, SymbolSpec

MAGIC = 515151


class MT5Broker:
    def __init__(self, require_demo: bool = True, cfg=None):
        self.cfg = cfg
        self.require_demo = require_demo
        if require_demo and self.cfg is not None:
            current_cap = float(getattr(self.cfg, "demo_risk_cap_pct", 0.0) or 0.0)
            self.cfg.demo_risk_cap_pct = min(current_cap, 0.001) if current_cap > 0 else 0.001
        import MetaTrader5 as mt5            # imported here so other OSes can run the simulator
        self.mt5 = mt5
        if not mt5.initialize():
            raise ConnectionError(f"MT5 initialize failed: {mt5.last_error()}")
        info = mt5.account_info()
        if info is None:
            raise ConnectionError("MT5 is not logged in to an account")
        if require_demo and info.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            mt5.shutdown()
            raise SystemExit("Refusing to run: this is not a DEMO account.")

    def shutdown(self):
        """Release the MetaTrader 5 terminal connection."""
        self.mt5.shutdown()

    def now(self) -> float:
        return time.time()

    # ---- info ----
    def account(self) -> AccountInfo:
        m = self.mt5
        a = m.account_info()
        if a is None:
            raise ConnectionError(f"account_info failed: {m.last_error()}")
        if self.require_demo and a.trade_mode != m.ACCOUNT_TRADE_MODE_DEMO:
            raise ConnectionError("DEMO account requirement violated; trading paused.")
        return AccountInfo(a.balance, a.equity, a.margin_free,
                           a.trade_mode == m.ACCOUNT_TRADE_MODE_DEMO,
                           a.margin_mode == m.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
                           getattr(a, "currency", "UNKNOWN"))

    def spec(self, symbol: str) -> SymbolSpec:
        m = self.mt5
        m.symbol_select(symbol, True)
        i = m.symbol_info(symbol)
        if i is None:
            raise ConnectionError(f"symbol_info failed for {symbol}: {m.last_error()}")
        tick_value = i.trade_tick_value_loss or i.trade_tick_value   # loss side is what risk needs
        return SymbolSpec(symbol, i.volume_min, i.volume_step, i.volume_max,
                          i.trade_tick_size, tick_value, i.digits, i.trade_stops_level * i.point)

    def quote(self, symbol: str):
        t = self.mt5.symbol_info_tick(symbol)
        if t is None:
            raise ConnectionError(f"no tick for {symbol}: {self.mt5.last_error()}")
        return (t.bid, t.ask)

    def candles(self, symbol: str, n: int, tf: str = "H1"):
        """Last n COMPLETED H1 candles (the still-forming bar is dropped). Times are broker
        server time; the checklist's session rules assume UTC, so check your broker's offset."""
        import pandas as pd
        frame = {"M1": self.mt5.TIMEFRAME_M1, "M5": self.mt5.TIMEFRAME_M5, "M15": self.mt5.TIMEFRAME_M15,
                 "H1": self.mt5.TIMEFRAME_H1}[tf]
        rates = self.mt5.copy_rates_from_pos(symbol, frame, 0, n + 1)
        if rates is None or len(rates) < 2:
            raise ConnectionError(f"copy_rates failed for {symbol}: {self.mt5.last_error()}")
        df = pd.DataFrame(rates)
        df.index = pd.to_datetime(df.pop("time"), unit="s")
        return df[["open", "high", "low", "close"]].iloc[:-1]

    # ---- positions ----
    def _to_position(self, p) -> Position:
        side = "BUY" if p.type == self.mt5.POSITION_TYPE_BUY else "SELL"
        return Position(p.ticket, p.comment if p.magic == MAGIC else "", p.symbol, side,
                        p.volume, p.price_open, p.sl, p.tp, float(p.time))

    def positions(self):
        res = self.mt5.positions_get()
        if res is None:
            if self.mt5.last_error()[0] != 1:     # 1 = RES_S_OK: "no positions" is not an error
                raise ConnectionError(f"positions_get failed: {self.mt5.last_error()}")
            return []
        return [self._to_position(p) for p in res]

    def floating_net_pnl(self, position):
        """Conservative net floating P&L; None means costs/history cannot be verified."""
        cfg = self.cfg
        if cfg is None or cfg.commission_per_lot <= 0:
            return None
        if position is None or not position.client_id:
            return None

        m = self.mt5
        found = m.positions_get(ticket=position.ticket)
        if not found or len(found) != 1:
            return None
        raw = found[0]
        if raw.magic != MAGIC or raw.comment != position.client_id:
            return None

        identifier = getattr(raw, "identifier", None)
        if not identifier:
            return None
        deals = m.history_deals_get(position=identifier)
        if deals is None:
            return None
        entries = [d for d in deals if d.entry == m.DEAL_ENTRY_IN]
        if not entries or any(d.entry == m.DEAL_ENTRY_OUT for d in deals):
            return None

        entry_costs = sum(
            float(getattr(d, "commission", 0.0))
            + float(getattr(d, "fee", 0.0))
            for d in entries
        )
        expected_commission = cfg.commission_per_lot * float(raw.volume)
        remaining_commission = max(0.0, expected_commission - abs(entry_costs))

        spec = self.spec(raw.symbol)
        if spec.tick_size <= 0 or spec.tick_value <= 0:
            return None
        slippage_cost = (
            cfg.slippage_price / spec.tick_size
            * spec.tick_value * float(raw.volume)
        )
        return (
            float(raw.profit) + float(raw.swap) + entry_costs
            - remaining_commission - slippage_cost
        )

    def find_position(self, client_id: str):
        return next((p for p in self.positions() if p.client_id == client_id), None)

    # ---- orders ----
    def pending_orders(self):
        """Return active orders; an empty result is distinct from a query error."""
        m = self.mt5
        raw = m.orders_get()
        if raw is None:
            err = m.last_error()
            if err and err[0] == 1:
                return []
            raise ConnectionError(f"orders_get failed: {err}")

        result = []
        for order in raw:
            magic = getattr(order, "magic", 0)
            comment = getattr(order, "comment", "") or ""
            result.append({
                "ticket": getattr(order, "ticket", None),
                "magic": magic,
                "client_id": comment if magic == MAGIC else "",
                "symbol": getattr(order, "symbol", ""),
                "volume": getattr(order, "volume_current", None),
            })
        return result

    def _filling(self, symbol):
        m = self.mt5
        info = m.symbol_info(symbol)
        if info is None:
            raise BrokerReject(
                f"symbol_info unavailable for {symbol}: {m.last_error()}"
            )

        # SYMBOL_FILLING_FOK=1 and SYMBOL_FILLING_IOC=2 are capability flags.
        # FOK avoids partial execution; IOC is the safe fallback because its
        # unfilled remainder is cancelled. Never use RETURN for this entry path.
        mode = int(info.filling_mode)
        if mode & 1:
            return m.ORDER_FILLING_FOK
        if mode & 2:
            return m.ORDER_FILLING_IOC
        raise BrokerReject(
            f"{symbol} supports neither FOK nor IOC; refusing market entry"
        )

    def send_market(self, client_id, symbol, side, volume, sl, tp) -> Position:
        m = self.mt5
        bid, ask = self.quote(symbol)
        req = {
            "action": m.TRADE_ACTION_DEAL, "symbol": symbol, "volume": volume,
            "type": m.ORDER_TYPE_BUY if side == "BUY" else m.ORDER_TYPE_SELL,
            "price": ask if side == "BUY" else bid, "sl": sl, "tp": tp,
            "deviation": 20, "magic": MAGIC, "comment": client_id[:31],
            "type_time": m.ORDER_TIME_GTC, "type_filling": self._filling(symbol),
        }
        res = m.order_send(req)
        if res is None:
            # A missing response does not prove the server rejected the order.
            raise BrokerPending(
                f"order_send returned None; outcome is unknown: {m.last_error()}"
            )

        done = m.TRADE_RETCODE_DONE
        partial = getattr(m, "TRADE_RETCODE_DONE_PARTIAL", None)
        placed = getattr(m, "TRADE_RETCODE_PLACED", None)

        if res.retcode not in (done, partial):
            # Only explicit, documented rejection-style results are treated
            # as definite rejection. Unknown results remain ambiguous.
            definite_names = (
                "TRADE_RETCODE_REQUOTE",
                "TRADE_RETCODE_REJECT",
                "TRADE_RETCODE_CANCEL",
                "TRADE_RETCODE_INVALID",
                "TRADE_RETCODE_INVALID_VOLUME",
                "TRADE_RETCODE_INVALID_PRICE",
                "TRADE_RETCODE_INVALID_STOPS",
                "TRADE_RETCODE_TRADE_DISABLED",
                "TRADE_RETCODE_MARKET_CLOSED",
                "TRADE_RETCODE_NO_MONEY",
                "TRADE_RETCODE_PRICE_CHANGED",
                "TRADE_RETCODE_PRICE_OFF",
                "TRADE_RETCODE_INVALID_EXPIRATION",
                "TRADE_RETCODE_INVALID_FILL",
                "TRADE_RETCODE_ONLY_REAL",
                "TRADE_RETCODE_LIMIT_ORDERS",
                "TRADE_RETCODE_LIMIT_VOLUME",
                "TRADE_RETCODE_INVALID_ORDER",
            )
            definite = {
                getattr(m, name) for name in definite_names
                if hasattr(m, name)
            }
            message = f"{res.retcode} {getattr(res, 'comment', '')}"
            if res.retcode in definite:
                raise BrokerReject(message)

            # PLACED and every unclassified response require reconciliation.
            raise BrokerPending(
                f"broker response is not a confirmed fill or rejection: {message}"
            )

        # res.order is an order ticket, not a reliable position-ticket substitute.
        # Resolve the actual position by its TreeBot client comment and magic number.
        matches = [
            p for p in self.positions()
            if p.client_id == client_id
        ]
        if len(matches) != 1:
            raise BrokerPending(
                f"execution retcode {res.retcode}; expected one visible position, "
                f"found {len(matches)}"
            )

        pos = matches[0]
        if pos.symbol != symbol or pos.side != side:
            raise BrokerPending("visible position does not match requested symbol and side")
        try:
            actual_volume = float(pos.volume)
            requested_volume = float(volume)
        except (TypeError, ValueError, OverflowError):
            raise BrokerPending("visible position has invalid volume")
        if not math.isfinite(actual_volume) or actual_volume <= 0:
            raise BrokerPending("visible position has invalid volume")
        if not math.isfinite(requested_volume) or requested_volume <= 0:
            raise BrokerPending("requested volume is invalid")

        try:
            residuals = [
                order for order in self.pending_orders()
                if order["client_id"] == client_id
            ]
        except Exception as e:
            raise BrokerPending(
                f"could not verify residual orders after execution: {e!r}"
            )

        if residuals:
            raise BrokerPending(
                f"execution has active residual order(s): "
                f"{[o['ticket'] for o in residuals]}"
            )

        return pos

    def close_position(self, ticket: int) -> None:
        m = self.mt5
        found = m.positions_get(ticket=ticket)
        if not found:
            return
        p = found[0]
        bid, ask = self.quote(p.symbol)
        buy = p.type == m.POSITION_TYPE_BUY
        res = m.order_send({
            "action": m.TRADE_ACTION_DEAL, "symbol": p.symbol, "volume": p.volume,
            "type": m.ORDER_TYPE_SELL if buy else m.ORDER_TYPE_BUY, "position": ticket,
            "price": bid if buy else ask, "deviation": 20, "magic": MAGIC,
            "comment": "tm-close", "type_time": m.ORDER_TIME_GTC,
            "type_filling": self._filling(p.symbol)})
        if res is None or res.retcode != m.TRADE_RETCODE_DONE:
            raise ConnectionError(f"close failed: {res and (res.retcode, res.comment)}")

    def close_all(self) -> None:
        for p in self.positions():
            if p.client_id:
                self.close_position(p.ticket)

    def cancel_pending(self) -> None:
        m = self.mt5

        # Cancel only TreeBot orders carrying our magic number and client prefix.
        before = [
            o for o in self.pending_orders()
            if o["magic"] == MAGIC and o["client_id"].startswith("tm")
        ]

        for order in before:
            result = m.order_send({
                "action": m.TRADE_ACTION_REMOVE,
                "order": order["ticket"],
            })
            if result is None or result.retcode != m.TRADE_RETCODE_DONE:
                raise BrokerPending(
                    f"could not verify cancellation request for order "
                    f"{order['ticket']}: "
                    f"{result and (result.retcode, getattr(result, 'comment', ''))}"
                )

        # A successful request response is not enough: verify the orders
        # have actually disappeared from the active-order list.
        remaining = {
            order["ticket"] for order in self.pending_orders()
            if order["magic"] == MAGIC
            and order["client_id"].startswith("tm")
        }
        if remaining:
            raise BrokerPending(
                f"TreeBot pending orders remain after cancellation: "
                f"{sorted(remaining)}"
            )

    # ---- history ----
    def closed_trade(self, client_id: str, ticket=None):
        """Net result (profit + commission + swap + fees) once the position has fully closed."""
        m = self.mt5
        pid = ticket
        if pid is None:                                    # fallback: find the entry deal by comment
            now = datetime.now(timezone.utc)
            deals = m.history_deals_get(now - timedelta(days=30), now + timedelta(days=2)) or []
            entry = next((d for d in deals if d.magic == MAGIC and d.comment == client_id
                          and d.entry == m.DEAL_ENTRY_IN), None)
            if entry is None:
                return None
            pid = entry.position_id
        deals = m.history_deals_get(position=pid) or []
        if not any(d.entry == m.DEAL_ENTRY_OUT for d in deals):
            return None
        net = sum(d.profit + d.commission + d.swap + d.fee for d in deals)
        return ClosedTrade(client_id, net, max(d.time for d in deals))
