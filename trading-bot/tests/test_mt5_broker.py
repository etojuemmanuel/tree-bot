import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tradingbot.broker_mt5 import MT5Broker, MAGIC
from tradingbot.config import Config
from tradingbot.models import BrokerPending, Position


class FakeMT5(types.ModuleType):
    ACCOUNT_TRADE_MODE_DEMO = 0
    ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    RES_S_OK = 1
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_REMOVE = 2
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    POSITION_TYPE_BUY = 0
    POSITION_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_RETURN = 2
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_DONE_PARTIAL = 10010
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_REJECT = 10006

    def __init__(self):
        super().__init__("MetaTrader5")
        self.raw = SimpleNamespace(
            ticket=123, identifier=456, magic=MAGIC, comment="tm123",
            symbol="EURUSD", volume=0.10, profit=5.0, swap=0.20,
            type=0, time=1000, price_open=1.1, sl=1.09, tp=1.12,
        )
        self.positions_available = True
        self.order_result = SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE, order=999,
            price=1.101, comment="done",
        )
        self.last_request = None
        self.trade_mode = 0
        self.filling_mode = 2
        self.orders = []
        self.remove_orders_success = True
        self.deals = [
            SimpleNamespace(entry=0, commission=-0.35, fee=0.0),
        ]

    def initialize(self):
        return True

    def account_info(self):
        return SimpleNamespace(
            trade_mode=self.trade_mode, balance=1000.0, equity=1000.0,
            margin_free=900.0, margin_mode=2, currency="USD",
        )

    def positions_get(self, ticket=None):
        if not self.positions_available:
            return []
        if ticket is None or ticket == self.raw.ticket:
            return [self.raw]
        return []

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=1.099, ask=1.101)

    def order_send(self, request):
        self.last_request = request
        if request["action"] == self.TRADE_ACTION_REMOVE:
            if self.remove_orders_success:
                self.orders = [
                    order for order in self.orders
                    if order.ticket != request["order"]
                ]
        return self.order_result

    def orders_get(self):
        return tuple(self.orders)

    def last_error(self):
        return (1, "OK")

    def history_deals_get(self, position=None):
        return self.deals

    def symbol_select(self, symbol, enabled):
        return True

    def symbol_info(self, symbol):
        return SimpleNamespace(
            volume_min=0.01, volume_step=0.01, volume_max=100.0,
            trade_tick_size=0.00001, trade_tick_value_loss=1.0,
            trade_tick_value=1.0, digits=5, trade_stops_level=0,
            point=0.00001, filling_mode=self.filling_mode,
        )


class MT5FloatingPnLTests(unittest.TestCase):
    def setUp(self):
        self.mt5 = FakeMT5()
        self.patch = patch.dict(sys.modules, {"MetaTrader5": self.mt5})
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.position = Position(
            123, "tm123", "EURUSD", "BUY", 0.10, 1.1, 1.09, 1.12, 1000
        )

    def test_account_allows_demo_mode(self):
        broker = MT5Broker(cfg=Config())
        self.assertTrue(broker.account().is_demo)

    def test_account_rejects_switch_to_real_mode(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.trade_mode = 1
        with self.assertRaisesRegex(ConnectionError, "DEMO account requirement"):
            broker.account()

    def test_demo_broker_activates_risk_cap(self):
        cfg = Config()
        MT5Broker(cfg=cfg)
        self.assertEqual(cfg.demo_risk_cap_pct, 0.001)

    def test_demo_broker_preserves_stricter_cap(self):
        cfg = Config(demo_risk_cap_pct=0.0005)
        MT5Broker(cfg=cfg)
        self.assertEqual(cfg.demo_risk_cap_pct, 0.0005)

    def test_non_demo_broker_does_not_activate_demo_cap(self):
        cfg = Config()
        MT5Broker(require_demo=False, cfg=cfg)
        self.assertEqual(cfg.demo_risk_cap_pct, 0.0)

    def test_net_pnl_deducts_entry_and_remaining_costs(self):
        cfg = Config(commission_per_lot=7.0, slippage_price=0.00002)
        broker = MT5Broker(cfg=cfg)
        # 5.00 profit + 0.20 swap - 0.35 entry cost
        # - 0.35 remaining commission - 0.20 slippage.
        self.assertAlmostEqual(
            broker.floating_net_pnl(self.position), 4.30, places=6
        )

    def test_missing_history_fails_closed(self):
        broker = MT5Broker(cfg=Config(commission_per_lot=7.0))
        self.mt5.deals = None
        self.assertIsNone(broker.floating_net_pnl(self.position))

    def test_unconfigured_commission_fails_closed(self):
        broker = MT5Broker(cfg=Config())
        self.assertIsNone(broker.floating_net_pnl(self.position))

    def test_non_treebot_position_fails_closed(self):
        broker = MT5Broker(cfg=Config(commission_per_lot=7.0))
        self.mt5.raw.magic = 999
        self.assertIsNone(broker.floating_net_pnl(self.position))

    def test_position_with_exit_deal_fails_closed(self):
        broker = MT5Broker(cfg=Config(commission_per_lot=7.0))
        self.mt5.deals.append(
            SimpleNamespace(entry=1, commission=0.0, fee=0.0)
        )
        self.assertIsNone(broker.floating_net_pnl(self.position))


    def test_market_order_uses_actual_position_ticket_not_order_ticket(self):
        broker = MT5Broker(cfg=Config())
        pos = broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)

        self.assertEqual(pos.ticket, 123)
        self.assertNotEqual(pos.ticket, self.mt5.order_result.order)
        self.assertEqual(pos.volume, 0.10)
        self.assertEqual(self.mt5.last_request["comment"], "tm123")

    def test_partial_fill_returns_verified_actual_position_and_volume(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.order_result.retcode = self.mt5.TRADE_RETCODE_DONE_PARTIAL
        self.mt5.raw.volume = 0.04

        pos = broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)

        self.assertEqual(pos.ticket, 123)
        self.assertAlmostEqual(pos.volume, 0.04)

    def test_partial_fill_without_visible_position_remains_pending(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.order_result.retcode = self.mt5.TRADE_RETCODE_DONE_PARTIAL
        self.mt5.positions_available = False

        with self.assertRaises(BrokerPending):
            broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)

    def test_done_without_visible_position_remains_pending(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.positions_available = False

        with self.assertRaises(BrokerPending):
            broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)

    def test_fok_is_preferred_when_both_modes_are_supported(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.filling_mode = 3
        broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)
        self.assertEqual(
            self.mt5.last_request["type_filling"],
            self.mt5.ORDER_FILLING_FOK,
        )

    def test_unsupported_filling_mode_rejects_before_send(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.symbol_info = lambda symbol: SimpleNamespace(
            volume_min=0.01, volume_step=0.01, volume_max=100.0,
            trade_tick_size=0.00001, trade_tick_value_loss=1.0,
            trade_tick_value=1.0, digits=5, trade_stops_level=0,
            point=0.00001, filling_mode=0,
        )
        with self.assertRaises(Exception):
            broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)
        self.assertIsNone(self.mt5.last_request)

    def test_placed_retcode_remains_pending(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.order_result.retcode = self.mt5.TRADE_RETCODE_PLACED
        self.mt5.orders = [
            SimpleNamespace(
                ticket=777, magic=MAGIC, comment="tm123",
                symbol="EURUSD", volume_current=0.10,
            )
        ]
        with self.assertRaises(BrokerPending):
            broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)

        self.assertEqual(broker.pending_orders()[0]["client_id"], "tm123")

    def test_partial_fill_with_residual_order_remains_pending(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.order_result.retcode = self.mt5.TRADE_RETCODE_DONE_PARTIAL
        self.mt5.raw.volume = 0.04
        self.mt5.orders = [
            SimpleNamespace(
                ticket=778, magic=MAGIC, comment="tm123",
                symbol="EURUSD", volume_current=0.06,
            )
        ]
        with self.assertRaises(BrokerPending):
            broker.send_market("tm123", "EURUSD", "BUY", 0.10, 1.09, 1.12)

    def test_cancel_pending_verifies_order_disappears(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.orders = [
            SimpleNamespace(
                ticket=779, magic=MAGIC, comment="tm123",
                symbol="EURUSD", volume_current=0.10,
            )
        ]
        broker.cancel_pending()
        self.assertEqual(self.mt5.orders, [])

    def test_cancel_pending_fails_if_order_remains(self):
        broker = MT5Broker(cfg=Config())
        self.mt5.remove_orders_success = False
        self.mt5.orders = [
            SimpleNamespace(
                ticket=780, magic=MAGIC, comment="tm123",
                symbol="EURUSD", volume_current=0.10,
            )
        ]
        with self.assertRaises(BrokerPending):
            broker.cancel_pending()
        self.assertEqual(len(self.mt5.orders), 1)


if __name__ == "__main__":
    unittest.main()
