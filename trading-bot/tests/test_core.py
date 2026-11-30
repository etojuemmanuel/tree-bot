import os
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tradingbot.analytics import summarize
from tradingbot.broker_sim import SimBroker
from tradingbot.config import Config
from tradingbot.database import Database
from tradingbot.kill_switch import KillSwitch
from tradingbot.models import Mode, Signal
from tradingbot.orchestrator import Bot
from tradingbot.risk_manager import RiskManager
from tradingbot.trade_scheduler import assign
from tradingbot.tree_manager import TreeManager


def make(strategy=lambda now, b: [], equity=10000.0, path=":memory:", seed=1, cfg=None):
    cfg = cfg or Config()
    broker = SimBroker(equity=equity, seed=seed)
    db = Database(path)
    return Bot(cfg, db, broker, strategy), broker, db


def one_shot(side="BUY", symbol="EURUSD"):
    fired = []

    def strat(now, broker):
        if fired:
            return []
        fired.append(1)
        return [Signal(symbol, side, 0.0020, now)]
    return strat


def random_strategy(seed=3):
    rng = random.Random(seed)

    def strat(now, broker):
        if rng.random() < 0.5:
            return [Signal(rng.choice(["EURUSD", "GBPUSD", "USDJPY"]),
                           rng.choice(["BUY", "SELL"]), 0.0020, now)]
        return []
    return strat


class TreeRules(unittest.TestCase):
    def test_child_budget_math(self):
        db, cfg = Database(), Config()
        tree = TreeManager(db, cfg)
        rid = tree.create_root(Signal("EURUSD", "BUY", 0.002, 0), 50.0, 0)
        kids = tree.on_closed(rid, 150.0, 0)            # a 3R win on $50 risk
        self.assertEqual(len(kids), 2)
        for k in kids:
            n = db.node(k)
            self.assertAlmostEqual(n["budget"], 25.0)        # 1/6 of profit
            self.assertAlmostEqual(n["planned_loss"], 12.5)  # half of that = risk/4
        self.assertAlmostEqual(float(db.kv_get("root_pool")), 15.0)   # 10% of 150

    def test_loss_kills_only_its_branch_and_is_idempotent(self):
        db = Database()
        tree = TreeManager(db, Config())
        rid = tree.create_root(Signal("EURUSD", "BUY", 0.002, 0), 50.0, 0)
        k1, k2 = tree.on_closed(rid, 150.0, 0)
        self.assertEqual(tree.on_closed(k1, -12.5, 1), [])
        self.assertEqual(db.node(k1)["state"], "LOST")
        self.assertEqual(db.node(k2)["state"], "QUEUED")          # sibling continues
        tree.on_closed(k1, +999.0, 2)                              # duplicate event ignored
        self.assertEqual(db.node(k1)["net_pnl"], -12.5)

    def test_cancel_descendants(self):
        db, tree = Database(), TreeManager(Database(), Config())
        tree.db = db
        p = db.add_node(level=0, state="OPEN", budget=1, planned_loss=1)
        c = db.add_node(parent_id=p, root_id=p, level=1, state="QUEUED", budget=1, planned_loss=1)
        g = db.add_node(parent_id=c, root_id=p, level=2, state="QUEUED", budget=1, planned_loss=1)
        self.assertCountEqual(tree.cancel_descendants(p), [c, g])
        self.assertEqual(db.node(g)["state"], "CANCELLED")

    def test_unused_budget_expires(self):
        db, cfg = Database(), Config()
        tree = TreeManager(db, cfg)
        rid = tree.create_root(Signal("EURUSD", "BUY", 0.002, 0), 50.0, 0)
        kids = tree.on_closed(rid, 150.0, 0)
        tree.expire(cfg.child_ttl_s + 1)
        self.assertTrue(all(db.node(k)["state"] == "EXPIRED" for k in kids))

    def test_scheduler_assigns_without_position_ceiling(self):
        cfg = Config()
        sigs = [Signal("EURUSD", "BUY", 0.002, 0)]
        kid = {"node_id": 9}
        # Unlinked signals are independent roots, not child-tree entries.
        self.assertIsNone(assign(sigs, [kid], 2, 0, cfg)[0][0])
        self.assertIsNone(assign(sigs, [kid], 1, 1, cfg)[0][0])
        self.assertIsNone(assign(sigs, [], 10, 0, cfg)[0][0])

    def test_scheduler_prioritises_higher_quality_signals(self):
        cfg = Config()
        low = Signal("EURUSD", "BUY", 0.002, 1, "rejection", 45.0)
        high = Signal("GBPUSD", "SELL", 0.002, 2, "sweep", 82.0)

        ranked = assign([low, high], [], 0, 0, cfg)

        self.assertEqual([item[1] for item in ranked], [high, low])


class RiskRules(unittest.TestCase):
    def setUp(self):
        self.bot, self.broker, self.db = make()
        self.spec = self.broker.spec("EURUSD")
        self.acct = self.broker.account()

    def ev(self, planned, sig=None, quote=None):
        sig = sig or Signal("EURUSD", "BUY", 0.0020, self.broker.now())
        return self.bot.risk.evaluate(planned, sig, self.spec, quote or self.broker.quote("EURUSD"),
                                      self.acct, self.broker.now())

    def test_volume_rounds_down_never_up(self):
        d = self.ev(12.5)                       # $200/lot -> 0.0625 lot -> 0.06
        self.assertTrue(d.approved)
        self.assertAlmostEqual(d.volume, 0.06)
        self.assertLessEqual(d.risk_amount, 12.5)

    def test_dust_below_minimum_lot_is_rejected_permanently(self):
        d = self.ev(1.5)                        # min lot risks $2 > $1.50
        self.assertFalse(d.approved)
        self.assertEqual(d.reason, "below_min_lot")
        self.assertTrue(d.permanent)

    def test_risk_manager_does_not_enforce_open_position_count(self):
        self.bot.cfg.block_correlated = False
        for sym, side in (("EURUSD", "BUY"), ("USDJPY", "SELL")):
            self.db.add_node(level=0, state="OPEN", budget=1, planned_loss=1, symbol=sym,
                             side=side, risk_amount=1.0)
        self.assertTrue(self.ev(50).approved)

    def test_risk_manager_caps_total_open_risk(self):
        self.db.add_node(level=0, state="OPEN", budget=1, planned_loss=1, symbol="USDJPY",
                         side="SELL", risk_amount=149.0)        # $1 of headroom left: below one minimum lot
        d = self.bot.risk.evaluate(50, Signal("EURUSD", "BUY", 0.0020, self.broker.now()),
                                   self.spec, self.broker.quote("EURUSD"), self.acct,
                                   self.broker.now())
        self.assertFalse(d.approved)                            # headroom ($1) cannot fund a minimum lot ($2)
        self.assertEqual(d.reason, "no_risk_headroom")

    def test_commission_and_slippage_reduce_risk_sized_volume(self):
        self.bot.cfg.commission_per_lot = 7.0
        self.bot.cfg.slippage_price = 0.00002

        d = self.ev(12.5)

        self.assertTrue(d.approved)
        from tradingbot.costs import extra_cost_price
        cost = extra_cost_price(self.spec, self.bot.cfg)
        expected = d.volume * (
            (0.0020 + cost) / self.spec.tick_size * self.spec.tick_value
        )
        self.assertAlmostEqual(d.risk_amount, expected)
        self.assertLessEqual(d.risk_amount, 12.5)

    def test_demo_cap_limits_per_trade_risk(self):
        self.bot.cfg.demo_risk_cap_pct = 0.001

        d = self.ev(50.0)

        self.assertTrue(d.approved)
        self.assertLessEqual(d.risk_amount, self.acct.equity * 0.001)

    def test_demo_cap_limits_fixed_currency_risk(self):
        self.bot.cfg.demo_risk_cap_pct = 0.001
        self.bot.cfg.risk_per_trade_amount = 500.0

        d = self.ev(500.0)

        self.assertTrue(d.approved)
        self.assertLessEqual(d.risk_amount, self.acct.equity * 0.001)

    def test_demo_cap_limits_total_open_risk(self):
        self.bot.cfg.demo_risk_cap_pct = 0.001
        self.bot.cfg.block_correlated = False
        self.db.add_node(
            level=0, state="OPEN", budget=9, planned_loss=9,
            symbol="USDJPY", side="SELL", risk_amount=9.0
        )

        d = self.ev(50.0)

        self.assertFalse(d.approved)
        self.assertEqual(d.reason, "no_risk_headroom")

    def test_allocation_caps_per_trade_risk(self):
        self.bot.cfg.allocated_capital = 1000.0
        self.bot.cfg.max_trade_risk_pct = 0.01

        d = self.ev(50.0)

        self.assertTrue(d.approved)
        self.assertLessEqual(d.risk_amount, 10.0)
        self.assertAlmostEqual(d.risk_amount, 10.0)

    def test_allocation_caps_total_open_risk(self):
        self.bot.cfg.allocated_capital = 1000.0
        self.bot.cfg.max_trade_risk_pct = 0.05
        self.db.add_node(
            level=0, state="OPEN", budget=14, planned_loss=14,
            symbol="USDJPY", side="SELL", risk_amount=14.0
        )

        d = self.ev(50.0)

        self.assertFalse(d.approved)
        self.assertEqual(d.reason, "no_risk_headroom")

    def test_allocation_scales_daily_loss_limit(self):
        self.bot.cfg.allocated_capital = 1000.0
        self.bot.cfg.daily_loss_pct = 0.03

        self.bot.tick()
        self.broker.balance = 9965.0
        self.bot.tick()

        self.assertEqual(self.bot.kill.mode, Mode.PAUSE)

    def test_stale_signal(self):
        old = Signal("EURUSD", "BUY", 0.0020, self.broker.now() - 10_000)
        self.assertEqual(self.ev(50, old).reason, "stale_signal")

    def test_wide_spread(self):
        self.assertEqual(self.ev(50, quote=(1.1000, 1.1010)).reason, "spread_too_wide")

    def test_commission_is_included_in_spread_cost_gate(self):
        self.bot.cfg.commission_per_lot = 7.0
        quote = (1.10000, 1.10035)  # raw spread is below the 0.00040 limit
        d = self.ev(50, quote=quote)
        self.assertFalse(d.approved)
        self.assertEqual(d.reason, "spread_too_wide")

    def test_correlated_exposure_blocked(self):
        self.db.add_node(level=0, state="OPEN", budget=1, planned_loss=1, symbol="EURUSD",
                         side="BUY", risk_amount=10.0)
        self.assertEqual(self.ev(50, Signal("GBPUSD", "BUY", 0.002, self.broker.now()),
                                 self.broker.quote("GBPUSD")).reason, "correlated_exposure")
        jpy = self.bot.risk.evaluate(50, Signal("USDJPY", "BUY", 0.20, self.broker.now()),
                                     self.broker.spec("USDJPY"), self.broker.quote("USDJPY"),
                                     self.acct, self.broker.now())
        self.assertTrue(jpy.approved)         # long USD does not overlap EUR-long / USD-short

    def test_daily_loss_pauses_and_drawdown_freezes(self):
        self.bot.tick()
        self.broker.balance = 9600              # -4% on the day
        self.bot.tick()
        self.assertEqual(self.bot.kill.mode, Mode.PAUSE)
        self.broker.balance = 8900              # -11% from peak
        self.bot.tick()
        self.assertEqual(self.bot.kill.mode, Mode.FREEZE)


class KillSwitchRules(unittest.TestCase):
    def test_persists_across_restart_and_needs_explicit_reset(self):
        path = os.path.join(tempfile.mkdtemp(), "k.db")
        k1 = KillSwitch(Database(path))
        self.assertTrue(k1.trigger(Mode.FREEZE, "test"))
        k2 = KillSwitch(Database(path))                      # "restart"
        self.assertEqual(k2.mode, Mode.FREEZE)
        self.assertFalse(k2.trigger(Mode.PAUSE, "weaker"))   # cannot downgrade
        self.assertFalse(k2.reset("op", confirm="yes"))
        self.assertEqual(k2.mode, Mode.FREEZE)
        self.assertTrue(k2.reset("op", confirm="RESET"))
        self.assertEqual(k2.mode, Mode.NONE)

    def test_paused_bot_sends_no_orders(self):
        bot, broker, db = make(random_strategy())
        bot.kill.trigger(Mode.PAUSE, "test")
        for _ in range(50):
            bot.tick()
            broker.step()
        self.assertEqual(broker.send_calls, 0)

    def test_liquidate_closes_everything(self):
        bot, broker, db = make(one_shot())
        bot.tick()
        self.assertEqual(len(broker.positions()), 1)
        bot.kill.trigger(Mode.LIQUIDATE, "drill")
        bot.tick()
        self.assertEqual(len(broker.positions()), 0)
        bot.tick()
        self.assertEqual(db.nodes("OPEN"), [])               # booked, nothing left open


class ExecutionSafety(unittest.TestCase):
    def _open_test_position(self, cfg=None, side="BUY"):
        bot, broker, db = make(one_shot(side=side), cfg=cfg)
        bot.tick()
        positions = broker.positions()
        self.assertEqual(len(positions), 1)
        node = db.nodes("OPEN", "SENDING")[0]
        self.assertEqual(node["ticket"], positions[0].ticket)
        return bot, broker, db, node, positions[0]

    def test_sending_order_within_grace_reserves_planned_risk(self):
        bot, broker, db, node, pos = self._open_test_position()
        now = broker.now()
        planned_risk = node["risk_amount"]

        db.update_node(
            node["node_id"],
            state="SENDING",
            ticket=None,
            sent_ts=now,
            live_risk_amount=999999.0,
        )

        self.assertTrue(
            bot.exec._refresh_live_risk([], broker.account(), now)
        )
        refreshed = db.node(node["node_id"])
        self.assertIsNone(refreshed["live_risk_amount"])
        self.assertEqual(refreshed["risk_amount"], planned_risk)
        self.assertEqual(bot.kill.mode, Mode.NONE)

        bot.cfg.max_open_risk_pct = (
            planned_risk / (2.0 * broker.account().equity)
        )
        decision = bot.risk.evaluate(
            1000.0,
            Signal("GBPUSD", "BUY", 0.0020, now),
            broker.spec("GBPUSD"),
            broker.quote("GBPUSD"),
            broker.account(),
            now,
        )
        self.assertFalse(decision.approved)
        self.assertEqual(decision.reason, "no_risk_headroom")

    def test_sending_order_missing_after_grace_pauses(self):
        bot, broker, db, node, pos = self._open_test_position()
        now = broker.now()
        db.update_node(
            node["node_id"],
            state="SENDING",
            ticket=None,
            sent_ts=now - bot.cfg.send_grace_s - 1,
        )

        self.assertFalse(
            bot.exec._refresh_live_risk([], broker.account(), now)
        )
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "live_risk_position_missing")

    def test_invalid_open_risk_pauses_and_rejects(self):
        from unittest.mock import patch

        for invalid_risk in (float("nan"), float("inf"), -1.0):
            with self.subTest(invalid_risk=invalid_risk):
                bot, broker, db, node, pos = self._open_test_position()
                now = broker.now()
                rows = db.nodes("OPEN", "SENDING")
                rows[0]["live_risk_amount"] = invalid_risk

                with patch.object(bot.risk.db, "nodes", return_value=rows):
                    decision = bot.risk.evaluate(
                        1000.0,
                        Signal("GBPUSD", "BUY", 0.0020, now),
                        broker.spec("GBPUSD"),
                        broker.quote("GBPUSD"),
                        broker.account(),
                        now,
                    )

                self.assertFalse(decision.approved)
                self.assertEqual(decision.reason, "invalid_open_risk")
                self.assertEqual(bot.kill.mode, Mode.PAUSE)
                self.assertEqual(bot.kill.reason, "invalid_open_risk")

    def test_live_risk_uses_actual_position_and_costs_without_overwriting_plan(self):
        cfg = Config(commission_per_lot=7.0, slippage_price=0.00002)
        bot, broker, db, node, pos = self._open_test_position(cfg)
        historical_risk = node["risk_amount"]
        spec = broker.spec(pos.symbol)
        extra_cost = 7.0 / (spec.tick_value / spec.tick_size) + 0.00002
        expected = pos.volume * (
            (abs(pos.open_price - pos.sl) + extra_cost)
            / spec.tick_size * spec.tick_value
        )

        self.assertTrue(bot.exec._refresh_live_risk(broker.positions(), broker.account()))
        refreshed = db.node(node["node_id"])
        self.assertAlmostEqual(refreshed["live_risk_amount"], expected)
        self.assertEqual(refreshed["risk_amount"], historical_risk)

    def test_risk_manager_uses_live_risk_instead_of_stale_planned_risk(self):
        bot, broker, db, node, pos = self._open_test_position()
        self.assertTrue(bot.exec._refresh_live_risk(broker.positions(), broker.account()))
        live_risk = db.node(node["node_id"])["live_risk_amount"]
        self.assertIsNotNone(live_risk)

        bot.cfg.max_open_risk_pct = live_risk / (2.0 * broker.account().equity)
        decision = bot.risk.evaluate(
            1000.0,
            Signal("GBPUSD", "BUY", 0.0020, broker.now()),
            broker.spec("GBPUSD"),
            broker.quote("GBPUSD"),
            broker.account(),
            broker.now(),
        )
        self.assertFalse(decision.approved)
        self.assertEqual(decision.reason, "no_risk_headroom")

    def test_partial_fill_reserves_actual_risk_plus_residual_risk(self):
        from dataclasses import replace

        bot, broker, db, node, pos = self._open_test_position()
        requested = float(node["requested_volume"])
        filled = requested / 2.0
        remaining = requested - filled

        # Model a partial fill whose protective stop has moved farther away.
        # This makes actual filled-position risk larger than the original plan.
        changed = replace(
            pos,
            volume=filled,
            sl=(
                pos.open_price - 0.01
                if pos.side == "BUY"
                else pos.open_price + 0.01
            ),
        )
        broker._positions[pos.ticket] = changed

        pending = {
            "client_id": pos.client_id,
            "ticket": pos.ticket + 5000,
            "symbol": pos.symbol,
            "volume": remaining,
        }
        broker.pending_orders = lambda: [pending]

        spec = broker.spec(pos.symbol)
        extra_cost = (
            bot.cfg.commission_per_lot / (spec.tick_value / spec.tick_size)
            if bot.cfg.commission_per_lot
            else 0.0
        ) + bot.cfg.slippage_price
        stop_distance = (
            max(0.0, changed.open_price - changed.sl)
            if changed.side == "BUY"
            else max(0.0, changed.sl - changed.open_price)
        )
        actual_risk = filled * (
            (stop_distance + extra_cost) / spec.tick_size * spec.tick_value
        )
        residual_risk = node["risk_amount"] * remaining / requested
        expected_combined = actual_risk + residual_risk

        # Repeated reconciliation must preserve the combined reservation.
        for _ in range(2):
            bot.exec.reconcile(broker.now(), broker.account())
            refreshed = db.node(node["node_id"])
            self.assertAlmostEqual(
                refreshed["live_risk_amount"], expected_combined
            )
            self.assertEqual(bot.kill.mode, Mode.PAUSE)
            self.assertEqual(bot.kill.reason, "live_risk_residual_order")

        # Once the broker confirms the residual order is gone, only the
        # actual filled-position risk remains reserved.
        broker.pending_orders = lambda: []
        bot.exec.reconcile(broker.now(), broker.account())
        refreshed = db.node(node["node_id"])
        self.assertAlmostEqual(refreshed["live_risk_amount"], actual_risk)

        # Reconciliation must not automatically clear a safety pause.
        self.assertEqual(bot.kill.mode, Mode.PAUSE)

    def test_break_even_and_profit_locking_stops_keep_cost_reservation(self):
        from dataclasses import replace

        cfg = Config(commission_per_lot=7.0, slippage_price=0.00002)

        for side in ("BUY", "SELL"):
            for stop_kind in ("break_even", "profit_lock"):
                with self.subTest(side=side, stop_kind=stop_kind):
                    bot, broker, db, node, pos = self._open_test_position(
                        cfg=cfg, side=side
                    )

                    if stop_kind == "break_even":
                        stop = pos.open_price
                    elif side == "BUY":
                        stop = pos.open_price + 0.001
                    else:
                        stop = pos.open_price - 0.001

                    broker._positions[pos.ticket] = replace(pos, sl=stop)

                    spec = broker.spec(pos.symbol)
                    extra_cost = (
                        cfg.commission_per_lot
                        / (spec.tick_value / spec.tick_size)
                        + cfg.slippage_price
                    )
                    expected = (
                        pos.volume
                        * extra_cost
                        / spec.tick_size
                        * spec.tick_value
                    )

                    self.assertTrue(
                        bot.exec._refresh_live_risk(
                            broker.positions(), broker.account()
                        )
                    )
                    self.assertAlmostEqual(
                        db.node(node["node_id"])["live_risk_amount"],
                        expected,
                    )
                    self.assertEqual(bot.kill.mode, Mode.NONE)

    def test_fractional_pending_order_ticket_is_rejected(self):
        bot, broker, db, node, pos = self._open_test_position()
        broker.pending_orders = lambda: [{
            "client_id": pos.client_id,
            "ticket": pos.ticket + 0.5,
            "symbol": pos.symbol,
            "volume": 0.01,
        }]

        bot.exec.reconcile(broker.now(), broker.account())

        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(
            bot.kill.reason,
            "pending_order_invalid_identity_or_volume",
        )

    def test_missing_protective_stop_pauses_without_closing_position(self):
        bot, broker, db, node, pos = self._open_test_position()
        from dataclasses import replace
        broker._positions[pos.ticket] = replace(pos, sl=0.0)

        self.assertFalse(bot.exec._refresh_live_risk(broker.positions(), broker.account()))
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "live_risk_invalid_position_data")
        self.assertIsNotNone(broker.find_position(pos.client_id))

    def test_position_ticket_mismatch_pauses_without_closing_position(self):
        bot, broker, db, node, pos = self._open_test_position()
        db.update_node(node["node_id"], ticket=pos.ticket + 999)

        self.assertFalse(bot.exec._refresh_live_risk(broker.positions(), broker.account()))
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "live_risk_position_mismatch")
        self.assertIsNotNone(broker.find_position(pos.client_id))

    def test_demo_live_risk_cap_breach_pauses_without_closing_position(self):
        bot, broker, db, node, pos = self._open_test_position()
        bot.cfg.demo_risk_cap_pct = 0.000001

        self.assertFalse(bot.exec._refresh_live_risk(broker.positions(), broker.account()))
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "live_risk_demo_cap_exceeded")
        self.assertIsNotNone(broker.find_position(pos.client_id))

    def test_demo_cap_pauses_on_unmanaged_position_without_closing_it(self):
        bot, broker, db = make(one_shot(), cfg=Config(demo_risk_cap_pct=0.001))
        external = broker.send_market(
            "manual-external", "EURUSD", "BUY", 0.01, 1.0, 2.0
        )
        sends_before = broker.send_calls

        bot.tick()

        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "unmanaged_position")
        self.assertEqual(broker.send_calls, sends_before)
        self.assertIsNotNone(broker.find_position("manual-external"))
        events = db.conn.execute(
            "SELECT COUNT(*) FROM audit WHERE event_type='unmanaged_positions_detected'"
        ).fetchone()[0]
        self.assertEqual(events, 1)

        bot.tick()
        events_after = db.conn.execute(
            "SELECT COUNT(*) FROM audit WHERE event_type='unmanaged_positions_detected'"
        ).fetchone()[0]
        self.assertEqual(events_after, 1)

    def test_unmanaged_position_does_not_pause_without_demo_cap(self):
        bot, broker, db = make(one_shot())
        broker.send_market("manual-external", "EURUSD", "BUY", 0.01, 1.0, 2.0)

        bot.tick()

        self.assertEqual(bot.kill.mode, Mode.NONE)
        self.assertEqual(len(broker.positions()), 2)

    def test_duplicate_root_creation_is_not_submitted(self):
        bot, broker, db = make(one_shot())
        with patch.object(bot.tree, "create_root", return_value=None), \
             patch.object(bot.exec, "submit") as submit:
            bot.tick()

        submit.assert_not_called()
        count = db.conn.execute(
            "SELECT COUNT(*) FROM audit WHERE event_type='duplicate_signal'"
        ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_unconfirmed_order_stays_sending_and_pauses(self):
        bot, broker, db = make(one_shot())
        broker.fail_next = "disconnect"

        bot.tick()

        self.assertEqual(len(db.nodes("SENDING")), 1)
        self.assertEqual(db.nodes("SENDING")[0]["client_id"], "tm1a1")
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "ambiguous_order_state")
        self.assertEqual(broker.send_calls, 1)

    def test_lost_ack_does_not_duplicate_order(self):
        bot, broker, db = make(one_shot())
        broker.fail_next = "lost_ack"
        bot.tick()
        self.assertEqual(broker.send_calls, 1)
        self.assertEqual(len(broker.positions()), 1)
        self.assertEqual(len(db.nodes("OPEN")), 1)
        for _ in range(5):
            bot.tick()
        self.assertEqual(broker.send_calls, 1)

    def test_rejected_root_is_cancelled_not_retried(self):
        bot, broker, db = make(one_shot())
        broker.fail_next = "reject"
        bot.tick()
        self.assertEqual(db.nodes("CANCELLED")[0]["level"], 0)
        self.assertEqual(broker.send_calls, 1)

    def test_unverifiable_order_pauses_then_resolves_after_reconnect(self):
        bot, broker, db = make(one_shot())
        broker.fail_next = "lost_ack"
        real_find, calls = broker.find_position, []

        def flaky(cid):
            if not calls:
                calls.append(1)
                raise ConnectionError("still offline")
            return real_find(cid)
        broker.find_position = flaky
        bot.tick()
        self.assertEqual(db.nodes("SENDING")[0]["client_id"], "tm1a1")
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        bot.tick()                                           # reconcile finds the position
        self.assertEqual(len(db.nodes("OPEN")), 1)
        self.assertEqual(broker.send_calls, 1)
        self.assertEqual(bot.kill.mode, Mode.PAUSE)          # stays paused until a human resets

    def test_restart_recovers_without_resending(self):
        path = os.path.join(tempfile.mkdtemp(), "r.db")
        bot, broker, db = make(one_shot(), path=path)
        bot.tick()
        self.assertEqual(len(db.nodes("OPEN")), 1)
        bot2 = Bot(Config(), Database(path), broker, lambda now, b: [])   # new process
        bot2.startup()
        self.assertEqual(broker.send_calls, 1)
        for _ in range(300):
            broker.step()
            bot2.tick()
        self.assertEqual(bot2.db.nodes("OPEN", "SENDING"), [])
        self.assertGreaterEqual(len(bot2.db.nodes("WON", "LOST")), 1)

    def test_broker_offline_pauses(self):
        bot, broker, db = make(one_shot())
        broker.connected = False
        bot.tick()
        self.assertEqual(bot.kill.mode, Mode.PAUSE)


    def test_partial_fill_found_during_ambiguous_resolution_pauses(self):
        from dataclasses import replace

        bot, broker, db = make(one_shot())
        broker.fail_next = "lost_ack"
        original_send = broker.send_market

        def partial_lost_ack(*args, **kwargs):
            try:
                return original_send(*args, **kwargs)
            except TimeoutError:
                pos = broker.positions()[0]
                broker._positions[pos.ticket] = replace(
                    pos, volume=pos.volume / 2.0
                )
                raise

        broker.send_market = partial_lost_ack
        bot.tick()

        node = db.nodes("OPEN")[0]
        pos = broker.positions()[0]
        self.assertAlmostEqual(node["volume"], pos.volume)
        self.assertLess(node["volume"], node["requested_volume"])
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "partial_fill_detected")
        self.assertEqual(broker.send_calls, 1)

    def test_partial_fill_found_during_sending_reconciliation_pauses(self):
        from dataclasses import replace

        bot, broker, db, node, pos = self._open_test_position()
        partial = replace(pos, volume=pos.volume / 2.0)
        broker._positions[pos.ticket] = partial
        db.update_node(
            node["node_id"], state="SENDING", ticket=None, opened_ts=None
        )

        bot.exec.reconcile(broker.now(), broker.account())

        adopted = db.node(node["node_id"])
        self.assertEqual(adopted["state"], "OPEN")
        self.assertEqual(adopted["ticket"], pos.ticket)
        self.assertAlmostEqual(adopted["volume"], partial.volume)
        self.assertLess(adopted["volume"], adopted["requested_volume"])
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "partial_fill_detected")

    def test_partial_late_fill_adoption_pauses(self):
        from dataclasses import replace

        bot, broker, db, node, pos = self._open_test_position()
        partial = replace(pos, volume=pos.volume / 2.0)
        broker._positions[pos.ticket] = partial
        db.update_node(node["node_id"], state="CANCELLED", ticket=None)

        bot.exec.reconcile(broker.now(), broker.account())

        adopted = db.node(node["node_id"])
        self.assertEqual(adopted["state"], "OPEN")
        self.assertEqual(adopted["ticket"], pos.ticket)
        self.assertAlmostEqual(adopted["volume"], partial.volume)
        self.assertLess(adopted["volume"], adopted["requested_volume"])
        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(bot.kill.reason, "partial_fill_detected")

    def test_missing_pending_order_visibility_pauses_reconciliation(self):
        bot, broker, db = make(one_shot())
        broker.pending_orders = None

        bot.exec.reconcile(broker.now(), broker.account())

        self.assertEqual(bot.kill.mode, Mode.PAUSE)
        self.assertEqual(
            bot.kill.reason, "pending_order_visibility_unavailable"
        )
        self.assertEqual(db.nodes("OPEN", "SENDING"), [])


class FullSimulationInvariants(unittest.TestCase):
    def test_invariants_over_a_long_run(self):
        bot, broker, db = make(random_strategy(), seed=11)
        start = broker.balance
        for _ in range(3000):
            bot.tick()
            self.assertLessEqual(len(broker.positions()), 2)           # never more than 2 open
            self.assertLessEqual(len(db.nodes("OPEN", "SENDING")), 2)
            broker.step()
        bot.strategy = lambda now, b: []
        bot.tick()
        nodes = {n["node_id"]: n for n in db.nodes()}
        done = [n for n in nodes.values() if n["state"] in ("WON", "LOST")]
        self.assertGreater(len(done), 20)
        for n in nodes.values():
            if n["parent_id"]:
                self.assertEqual(nodes[n["parent_id"]]["state"], "WON")  # only winners spawn
            if n["state"] == "LOST":
                self.assertEqual(db.children_of(n["node_id"]), [])       # losers have no children
            if n["state"] in ("WON", "LOST", "OPEN") and n["risk_amount"]:
                self.assertLessEqual(n["risk_amount"], n["planned_loss"] + 1e-9)  # risk <= budget
        # the ledger must match the broker's actual balance change
        self.assertAlmostEqual(sum(n["net_pnl"] for n in done), broker.balance - start, places=6)
        s = summarize(db)
        self.assertEqual(s["trades"], len(done))


if __name__ == "__main__":
    unittest.main(verbosity=2)
