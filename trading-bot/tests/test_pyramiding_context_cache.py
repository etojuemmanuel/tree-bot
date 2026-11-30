import unittest

import numpy as np
import pandas as pd

from tradingbot.market_context import PyramidingContextCache


class FakeBroker:
    def __init__(self, now):
        self.clock = now
        self.frames = {}
        self.calls = []

        for tf, minutes, count in (("M1", 1, 300), ("M5", 5, 300)):
            # HistoricalBroker supplies timezone-naive UTC candle indexes.
            end = pd.Timestamp(now, unit="s") - pd.Timedelta(minutes=minutes)
            index = pd.date_range(
                end=end, periods=count, freq=f"{minutes}min"
            )
            close = 1.1 + np.arange(count) * 0.00001
            self.frames[tf] = pd.DataFrame({
                "open": close - 0.000005,
                "high": close + 0.00001,
                "low": close - 0.00001,
                "close": close,
            }, index=index)

    def now(self):
        return self.clock

    def candles(self, symbol, n, tf="H1"):
        self.calls.append((symbol, tf))
        return self.frames[tf].tail(n).copy()


class PyramidingContextCacheTests(unittest.TestCase):
    def setUp(self):
        self.now = float(pd.Timestamp(
            "2023-11-14 22:15:00", tz="UTC"
        ).timestamp())
        self.broker = FakeBroker(self.now)
        self.cache = PyramidingContextCache()

    def test_returns_only_fresh_completed_m1_and_m5_contexts(self):
        self.cache.begin_cycle()
        result = self.cache.get(self.broker, "EURUSD")

        self.assertIsNotNone(result)
        self.assertEqual(set(result), {"M1", "M5"})
        self.assertGreaterEqual(len(result["M1"]), 260)
        self.assertGreaterEqual(len(result["M5"]), 260)
        self.assertEqual(
            self.broker.calls,
            [("EURUSD", "M1"), ("EURUSD", "M5")],
        )

        # The latest returned candles close exactly at replay time.
        for tf, minutes in (("M1", 1), ("M5", 5)):
            latest_close = (
                result[tf].index[-1].timestamp() + minutes * 60
            )
            self.assertAlmostEqual(latest_close, self.now)

    def test_rejects_stale_m1_context(self):
        self.broker.clock += 181
        self.cache.begin_cycle()

        self.assertIsNone(self.cache.get(self.broker, "EURUSD"))

    def test_cycle_cache_avoids_duplicate_fetches(self):
        self.cache.begin_cycle()
        first = self.cache.get(self.broker, "EURUSD")
        second = self.cache.get(self.broker, "EURUSD")

        self.assertIs(first["M1"], second["M1"])
        self.assertIs(first["M5"], second["M5"])
        self.assertEqual(len(self.broker.calls), 2)


if __name__ == "__main__":
    unittest.main()
