import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from tradingbot.candle_strategy import CandleStrategy


class FakeBroker:
    def __init__(self, last_candle_timestamp):
        self.calls = 0
        self.frame = self.make_frame(last_candle_timestamp)

    @staticmethod
    def make_frame(last_candle_timestamp):
        index = pd.date_range(
            end=pd.Timestamp(last_candle_timestamp, unit="s"),
            periods=120,
            freq="5min",
        )
        return pd.DataFrame(
            {
                "open": [1.1] * 120,
                "high": [1.2] * 120,
                "low": [1.0] * 120,
                "close": [1.1] * 120,
            },
            index=index,
        )

    def candles(self, symbol, n, tf):
        self.calls += 1
        return self.frame

    def quote(self, symbol):
        return 1.0999, 1.1001

    def spec(self, symbol):
        return SimpleNamespace()


class CandleStrategySchedulingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(ctx_tf="M5", ck_spread_frac=1.0)
        self.base = 1_700_000_100
        self.first_close = self.base + 300
        self.signal = pd.DataFrame({
            "side": [0],
            "pattern": ["pin"],
            "stop": [0.001],
        })

    def test_fetches_and_evaluates_once_per_completed_m5_candle(self):
        strategy = CandleStrategy(self.cfg, ["EURUSD"])
        broker = FakeBroker(self.base)

        with patch(
            "tradingbot.candle_strategy.candle_signals",
            return_value=self.signal,
        ) as calculate:
            strategy(self.first_close, broker)

            for offset in (60, 120, 180, 240):
                strategy(self.first_close + offset, broker)

            self.assertEqual(broker.calls, 1)
            self.assertEqual(calculate.call_count, 1)

            next_close = self.first_close + 300
            next_bucket = (next_close // 300) * 300 - 300
            broker.frame = broker.make_frame(next_bucket)
            strategy(next_close, broker)

            self.assertEqual(broker.calls, 2)
            self.assertEqual(calculate.call_count, 2)

    def test_does_not_evaluate_stale_candle_after_data_gap(self):
        expected_bucket = (self.first_close // 300) * 300 - 300
        broker = FakeBroker(expected_bucket - 300)
        strategy = CandleStrategy(self.cfg, ["EURUSD"])

        with patch(
            "tradingbot.candle_strategy.candle_signals",
            return_value=self.signal,
        ) as calculate:
            strategy(self.first_close, broker)

            for offset in (60, 120, 180, 240):
                strategy(self.first_close + offset, broker)

            self.assertEqual(broker.calls, 1)
            calculate.assert_not_called()

            next_close = self.first_close + 300
            strategy(next_close, broker)
            self.assertEqual(broker.calls, 2)
            calculate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
