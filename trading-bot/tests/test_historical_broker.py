import sqlite3
import tempfile
import unittest
from pathlib import Path

from tradingbot.broker_historical import HistoricalBroker
from tradingbot.models import BrokerReject, SymbolSpec


BASE = 1_700_000_100  # epoch-aligned to five-minute boundaries


def make_bar(ts, bid_open=1.1000, bid_high=1.1010,
             bid_low=1.0990, bid_close=1.1005):
    spread = 0.0002
    return (
        ts,
        bid_open, bid_high, bid_low, bid_close,
        bid_open + spread, bid_high + spread,
        bid_low + spread, bid_close + spread,
    )


class HistoricalBrokerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "historical.sqlite3"
        self.spec = SymbolSpec(
            "EURUSD", 0.01, 0.01, 10.0,
            0.0001, 1.0, 5,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def create_database(self, timestamps=None, bars=None, quality=None,
                        identity="confirmed"):
        if bars is None:
            if timestamps is None:
                timestamps = [BASE + i * 60 for i in range(12)]
            bars = [make_bar(ts) for ts in timestamps]

        conn = sqlite3.connect(self.db_path)
        conn.executescript("""
            CREATE TABLE datasets (
                dataset_id TEXT PRIMARY KEY,
                instrument TEXT,
                year INTEGER,
                source_file TEXT,
                sha256 TEXT,
                record_count INTEGER,
                first_timestamp INTEGER,
                last_timestamp INTEGER,
                identification_status TEXT,
                quality_status TEXT
            );

            CREATE TABLE bars (
                dataset_id TEXT,
                ts INTEGER,
                bid_open REAL,
                bid_high REAL,
                bid_low REAL,
                bid_close REAL,
                ask_open REAL,
                ask_high REAL,
                ask_low REAL,
                ask_close REAL,
                source_v REAL
            );
        """)

        conn.execute("""
            INSERT INTO datasets VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            "TEST", "EURUSD", 2021, "test.json.gz", "testhash",
            len(bars), bars[0][0], bars[-1][0],
            identity,
            quality or HistoricalBroker.ALLOWED_QUALITY,
        ))

        conn.executemany("""
            INSERT INTO bars (
                dataset_id, ts,
                bid_open, bid_high, bid_low, bid_close,
                ask_open, ask_high, ask_low, ask_close
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [("TEST", *bar) for bar in bars])

        conn.commit()
        conn.close()

    def make_broker(self, **kwargs):
        return HistoricalBroker(
            self.db_path,
            "TEST",
            self.spec,
            initial_balance=1000,
            **kwargs,
        )

    def test_loads_confirmed_audited_dataset(self):
        self.create_database()
        broker = self.make_broker()
        self.assertEqual(broker.metadata["instrument"], "EURUSD")
        self.assertEqual(len(broker.data), 12)

    def test_rejects_provisional_identity_without_opt_in(self):
        self.create_database(identity="provisional_price_profile")
        with self.assertRaisesRegex(ValueError, "identification is provisional"):
            self.make_broker()

    def test_allows_explicit_provisional_identity_research(self):
        self.create_database(identity="provisional_price_profile")
        broker = self.make_broker(allow_provisional_identity=True)
        self.assertEqual(broker.metadata["identification_status"],
                         "provisional_price_profile")

    def test_rejects_provisional_quality_dataset(self):
        self.create_database(quality="research_only_provisional")
        with self.assertRaisesRegex(ValueError, "not approved"):
            self.make_broker()

    def test_rejects_wrong_symbol_specification(self):
        self.create_database()
        wrong = SymbolSpec("XAUUSD", 0.01, 0.01, 10, 0.01, 1, 2)
        with self.assertRaisesRegex(ValueError, "does not match"):
            HistoricalBroker(self.db_path, "TEST", wrong)

    def test_market_entry_uses_next_contiguous_bar_open(self):
        self.create_database()
        broker = self.make_broker()

        position = broker.send_market(
            "tm1a1", "EURUSD", "BUY", 0.01, 1.0900, 1.1200
        )

        self.assertAlmostEqual(position.open_price, 1.1002)
        self.assertEqual(position.open_time, BASE + 60)
        self.assertEqual(broker.now(), BASE + 60)

        broker.advance()
        self.assertEqual(broker.now(), BASE + 120)

    def test_skips_entry_when_next_m1_bar_is_missing(self):
        timestamps = [BASE, BASE + 60, BASE + 180, BASE + 240]
        self.create_database(timestamps=timestamps)
        broker = self.make_broker()

        broker.send_market(
            "tm1a1", "EURUSD", "BUY", 0.01, 1.0900, 1.1200
        )
        broker.advance()

        with self.assertRaisesRegex(BrokerReject, "Next M1 bar is missing"):
            broker.send_market(
                "tm2a1", "EURUSD", "BUY", 0.01, 1.0900, 1.1200
            )

    def test_stop_wins_when_stop_and_target_both_hit(self):
        bars = [make_bar(BASE)]
        bars.append(make_bar(
            BASE + 60,
            bid_open=1.1000,
            bid_high=1.1030,
            bid_low=1.0980,
            bid_close=1.1000,
        ))
        bars.extend(make_bar(BASE + i * 60) for i in range(2, 12))
        self.create_database(bars=bars)
        broker = self.make_broker()

        position = broker.send_market(
            "tm1a1", "EURUSD", "BUY", 1.0, 1.0990, 1.1020
        )
        broker.advance()

        self.assertEqual(broker.positions(), [])
        closed = broker.closed_trade("tm1a1", position.ticket)
        self.assertIsNotNone(closed)
        self.assertAlmostEqual(closed.net_pnl, -12.0)

    def test_m5_candle_requires_all_five_minutes(self):
        timestamps = [BASE + i * 60 for i in range(5)]
        self.create_database(timestamps=timestamps)
        broker = self.make_broker()

        for _ in range(4):
            broker.advance()

        candles = broker.candles("EURUSD", 10, "M5")
        self.assertEqual(len(candles), 1)

    def test_m5_candle_rejects_missing_minute(self):
        timestamps = [
            BASE, BASE + 60, BASE + 120, BASE + 240, BASE + 300
        ]
        self.create_database(timestamps=timestamps)
        broker = self.make_broker()

        for _ in range(4):
            broker.advance()

        candles = broker.candles("EURUSD", 10, "M5")
        self.assertEqual(len(candles), 0)

    def test_commission_and_slippage_are_included_in_net_pnl(self):
        self.create_database()
        broker = self.make_broker(
            commission_per_lot=7.0,
            slippage_price=0.0001,
        )

        position = broker.send_market(
            "tm1a1", "EURUSD", "BUY", 1.0, 1.0900, 1.1200
        )
        self.assertAlmostEqual(position.open_price, 1.1003)

        broker.advance()
        floating = broker.floating_net_pnl(position)
        self.assertAlmostEqual(floating, -6.0)

        broker.close_position(position.ticket)
        closed = broker.closed_trade("tm1a1")
        self.assertIsNotNone(closed)
        self.assertAlmostEqual(closed.net_pnl, -6.0)

    def test_historical_database_connection_is_read_only(self):
        self.create_database()
        broker = self.make_broker()
        conn = broker._connect_read_only()
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn.execute("DELETE FROM bars")
        finally:
            conn.close()

    def test_duplicate_timestamps_are_rejected(self):
        timestamps = [BASE, BASE + 60, BASE + 60]
        self.create_database(timestamps=timestamps)
        with self.assertRaisesRegex(ValueError, "Duplicate timestamps"):
            self.make_broker()


if __name__ == "__main__":
    unittest.main()
