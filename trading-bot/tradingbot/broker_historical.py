"""Offline historical M1 broker.

Reads one audited dataset from the historical SQLite database in read-only mode.
No MT5 connection, synthetic prices, or database writes are used.
"""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from urllib.parse import quote

import pandas as pd

from .models import (
    AccountInfo, BrokerReject, ClosedTrade, Position, SymbolSpec,
)


class HistoricalBroker:
    """Deterministic single-dataset historical broker.

    The current cursor represents the latest completed M1 bar.
    Market orders fill at the next contiguous M1 bar's open.
    Call advance() to process that next bar's intrabar stop/target range.
    """

    ALLOWED_QUALITY = "basic_audit_passed_not_execution_approved"

    def __init__(
        self,
        db_path,
        dataset_id,
        spec: SymbolSpec,
        initial_balance=1000.0,
        commission_per_lot=0.0,
        slippage_price=0.0,
        allow_provisional_identity=False,
    ):
        self.db_path = Path(db_path).expanduser().resolve()
        self.dataset_id = str(dataset_id)
        self.specification = spec
        self.balance = float(initial_balance)
        self.commission_per_lot = float(commission_per_lot)
        self.slippage_price = float(slippage_price)

        if not self.db_path.is_file():
            raise FileNotFoundError(self.db_path)
        if not math.isfinite(self.balance) or self.balance <= 0:
            raise ValueError("initial_balance must be finite and positive")
        if not math.isfinite(self.commission_per_lot) or self.commission_per_lot < 0:
            raise ValueError("commission_per_lot must be finite and non-negative")
        if not math.isfinite(self.slippage_price) or self.slippage_price < 0:
            raise ValueError("slippage_price must be finite and non-negative")

        self._validate_spec(spec)
        self.metadata, self.data = self._load_dataset(
            allow_provisional_identity
        )

        if spec.symbol != self.metadata["instrument"]:
            raise ValueError(
                f"Spec symbol {spec.symbol!r} does not match dataset "
                f"instrument {self.metadata['instrument']!r}"
            )

        if self.data.empty:
            raise ValueError("Historical dataset contains no bars")

        self.index = 0
        self._positions = {}
        self._history = {}
        self.trade_details = []
        self._ticket = 0
        self.connected = True
        self._candle_cache = self._build_candle_cache()

    @staticmethod
    def _validate_spec(spec):
        if not isinstance(spec, SymbolSpec):
            raise TypeError("spec must be a SymbolSpec")

        positive = (
            spec.volume_min, spec.volume_step, spec.volume_max,
            spec.tick_size, spec.tick_value,
        )
        if not all(math.isfinite(float(v)) and float(v) > 0 for v in positive):
            raise ValueError("SymbolSpec volume and tick values must be positive")
        if spec.volume_min > spec.volume_max:
            raise ValueError("volume_min cannot exceed volume_max")
        if isinstance(spec.digits, bool) or not isinstance(spec.digits, int):
            raise ValueError("spec.digits must be an integer")

    def _connect_read_only(self):
        uri = "file:" + quote(str(self.db_path), safe="/:") + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        return conn

    def _load_dataset(self, allow_provisional_identity):
        conn = self._connect_read_only()
        try:
            row = conn.execute(
                "SELECT * FROM datasets WHERE dataset_id=?",
                (self.dataset_id,),
            ).fetchone()

            if row is None:
                raise ValueError(f"Dataset not found: {self.dataset_id}")

            metadata = dict(row)

            if metadata["quality_status"] != self.ALLOWED_QUALITY:
                raise ValueError(
                    "Dataset is not approved for execution-grade research: "
                    f"{metadata['quality_status']}"
                )

            if (
                metadata["identification_status"] != "confirmed"
                and not allow_provisional_identity
            ):
                raise ValueError(
                    "Dataset instrument identification is provisional. "
                    "Pass allow_provisional_identity=True only after "
                    "reviewing the dataset mapping."
                )

            rows = conn.execute(
                """
                SELECT ts, bid_open, bid_high, bid_low, bid_close,
                       ask_open, ask_high, ask_low, ask_close
                FROM bars
                WHERE dataset_id=?
                ORDER BY ts
                """,
                (self.dataset_id,),
            ).fetchall()

            if len(rows) != int(metadata["record_count"]):
                raise ValueError("Dataset record count does not match metadata")

            if not rows:
                raise ValueError("Dataset has no bars")

            frame = pd.DataFrame([dict(r) for r in rows])
        finally:
            conn.close()

        numeric = frame.columns
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="raise")

        if frame["ts"].duplicated().any():
            raise ValueError("Duplicate timestamps in historical dataset")
        if not frame["ts"].is_monotonic_increasing:
            raise ValueError("Historical timestamps are not increasing")

        if int(frame["ts"].iloc[0]) != int(metadata["first_timestamp"]):
            raise ValueError("First timestamp does not match dataset metadata")
        if int(frame["ts"].iloc[-1]) != int(metadata["last_timestamp"]):
            raise ValueError("Last timestamp does not match dataset metadata")

        price_columns = [
            "bid_open", "bid_high", "bid_low", "bid_close",
            "ask_open", "ask_high", "ask_low", "ask_close",
        ]
        if not frame[price_columns].apply(
            lambda col: col.map(math.isfinite).all()
        ).all():
            raise ValueError("Non-finite price found")

        if (frame[price_columns] <= 0).any().any():
            raise ValueError("Non-positive price found")

        if (frame["ask_open"] < frame["bid_open"]).any():
            raise ValueError("Ask open is below bid open")
        if (frame["ask_close"] < frame["bid_close"]).any():
            raise ValueError("Ask close is below bid close")

        for prefix in ("bid", "ask"):
            if (frame[f"{prefix}_high"] < frame[f"{prefix}_low"]).any():
                raise ValueError(f"Invalid {prefix} high/low")
            if (frame[f"{prefix}_high"] < frame[f"{prefix}_open"]).any():
                raise ValueError(f"Invalid {prefix} open/high")
            if (frame[f"{prefix}_high"] < frame[f"{prefix}_close"]).any():
                raise ValueError(f"Invalid {prefix} close/high")
            if (frame[f"{prefix}_low"] > frame[f"{prefix}_open"]).any():
                raise ValueError(f"Invalid {prefix} open/low")
            if (frame[f"{prefix}_low"] > frame[f"{prefix}_close"]).any():
                raise ValueError(f"Invalid {prefix} close/low")

        frame["time"] = pd.to_datetime(frame["ts"], unit="s")
        frame = frame.set_index("time")
        return metadata, frame

    def _guard(self):
        if not self.connected:
            raise ConnectionError("historical broker is closed")

    def shutdown(self):
        self.connected = False

    def now(self):
        self._guard()
        return float(self.data["ts"].iloc[self.index] + 60)

    def spec(self, symbol):
        self._guard()
        if symbol != self.specification.symbol:
            raise ValueError(f"Dataset does not contain {symbol}")
        return self.specification

    def _current(self):
        self._guard()
        return self.data.iloc[self.index]

    def quote(self, symbol):
        if symbol != self.specification.symbol:
            raise ValueError(f"Dataset does not contain {symbol}")
        bar = self._current()
        return float(bar.bid_close), float(bar.ask_close)

    def _build_candle_cache(self):
        """Precompute midpoint candles and retain only complete timeframes."""
        midpoint = pd.DataFrame(index=self.data.index)

        for field in ("open", "high", "low", "close"):
            midpoint[field] = (
                self.data[f"bid_{field}"] + self.data[f"ask_{field}"]
            ) / 2.0

        cache = {"M1": midpoint}
        minute_ns = 60 * 1_000_000_000

        for tf, minutes in (("M5", 5), ("M15", 15), ("H1", 60)):
            buckets = midpoint.index.floor(f"{minutes}min")

            grouped = midpoint.groupby(buckets).agg({
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
            })

            metadata = pd.DataFrame({
                "timestamp": midpoint.index,
            }, index=buckets).groupby(level=0)["timestamp"].agg(
                ["count", "min", "max"]
            )

            expected_delta = pd.Timedelta(minutes=minutes)
            complete = (
                (metadata["count"] == minutes)
                & (metadata["min"] == metadata.index)
                & (
                    metadata["max"]
                    == metadata.index + expected_delta
                    - pd.Timedelta(minutes=1)
                )
            )

            cache[tf] = grouped.loc[metadata.index[complete.to_numpy()]]

        return cache

    def candles(self, symbol, n, tf="H1"):
        """Return cached candles available at the current historical time."""
        self._guard()

        if symbol != self.specification.symbol:
            raise ValueError(f"Dataset does not contain {symbol}")
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError("n must be a positive integer")

        minutes_by_tf = {"M1": 1, "M5": 5, "M15": 15, "H1": 60}
        if tf not in minutes_by_tf:
            raise ValueError(f"Unsupported timeframe: {tf}")

        cached = self._candle_cache[tf]

        if tf == "M1":
            end_pos = self.index + 1
        else:
            minutes = minutes_by_tf[tf]
            # A higher-timeframe bar is visible only after its final M1
            # constituent has closed.
            cutoff = (
                self.data.index[self.index]
                + pd.Timedelta(minutes=1 - minutes)
            )
            end_pos = cached.index.searchsorted(cutoff, side="right")

        return cached.iloc[max(0, end_pos - n):end_pos].copy()

    def _next_bar(self):
        if self.index + 1 >= len(self.data):
            raise BrokerReject("No next M1 bar available")

        current_ts = int(self.data["ts"].iloc[self.index])
        next_bar = self.data.iloc[self.index + 1]
        if int(next_bar.ts) != current_ts + 60:
            raise BrokerReject("Next M1 bar is missing; entry skipped")
        return next_bar

    def send_market(self, client_id, symbol, side, volume, sl, tp):
        self._guard()

        if symbol != self.specification.symbol:
            raise BrokerReject("Symbol does not match historical dataset")
        if side not in ("BUY", "SELL"):
            raise BrokerReject("Side must be BUY or SELL")
        if any(not math.isfinite(float(v)) for v in (volume, sl, tp)):
            raise BrokerReject("Non-finite order parameter")
        if volume < self.specification.volume_min:
            raise BrokerReject("Volume below minimum")
        if volume > self.specification.volume_max:
            raise BrokerReject("Volume above maximum")

        steps = (volume - self.specification.volume_min) / self.specification.volume_step
        if abs(steps - round(steps)) > 1e-7:
            raise BrokerReject("Volume does not match volume step")

        if not client_id or self.find_position(client_id):
            raise BrokerReject("Invalid or duplicate client ID")
        if client_id in self._history:
            raise BrokerReject("Client ID has already been closed")

        bar = self._next_bar()
        raw_entry = float(bar.ask_open if side == "BUY" else bar.bid_open)
        entry = (
            raw_entry + self.slippage_price
            if side == "BUY"
            else raw_entry - self.slippage_price
        )

        if entry <= 0:
            raise BrokerReject("Invalid execution price after slippage")

        self._ticket += 1
        position = Position(
            self._ticket,
            client_id,
            symbol,
            side,
            float(volume),
            entry,
            float(sl),
            float(tp),
            float(bar.ts),
        )
        self._positions[position.ticket] = position
        return position

    def positions(self):
        self._guard()
        return list(self._positions.values())

    def find_position(self, client_id):
        self._guard()
        return next(
            (p for p in self._positions.values() if p.client_id == client_id),
            None,
        )

    def closed_trade(self, client_id, ticket=None):
        self._guard()
        return self._history.get(client_id)

    def _pnl(self, position, exit_price):
        move = (
            exit_price - position.open_price
            if position.side == "BUY"
            else position.open_price - exit_price
        )
        spec = self.specification
        gross = move / spec.tick_size * spec.tick_value * position.volume
        commission = self.commission_per_lot * position.volume
        return gross - commission

    def floating_net_pnl(self, position):
        self._guard()
        bid, ask = self.quote(position.symbol)
        raw_exit = bid if position.side == "BUY" else ask
        exit_price = (
            raw_exit - self.slippage_price
            if position.side == "BUY"
            else raw_exit + self.slippage_price
        )
        return self._pnl(position, exit_price)

    def account(self):
        self._guard()
        equity = self.balance + sum(
            self.floating_net_pnl(p) for p in self._positions.values()
        )
        return AccountInfo(
            self.balance, equity, equity, True, True, "USD"
        )

    def _close(self, position, raw_price, close_time, exit_reason):
        exit_price = (
            raw_price - self.slippage_price
            if position.side == "BUY"
            else raw_price + self.slippage_price
        )
        pnl = self._pnl(position, exit_price)
        self.balance += pnl

        self.trade_details.append({
            "client_id": position.client_id,
            "symbol": position.symbol,
            "side": position.side,
            "volume": position.volume,
            "entry_time": position.open_time,
            "entry_price": position.open_price,
            "stop_loss": position.sl,
            "take_profit": position.tp,
            "exit_time": float(close_time),
            "exit_price": exit_price,
            "net_pnl": pnl,
            "exit_reason": exit_reason,
        })

        self._history[position.client_id] = ClosedTrade(
            position.client_id, pnl, float(close_time)
        )
        self._positions.pop(position.ticket, None)

    def close_position(self, ticket):
        self._guard()
        position = self._positions.get(ticket)
        if position is None:
            return
        bid, ask = self.quote(position.symbol)
        raw_exit = bid if position.side == "BUY" else ask
        self._close(position, raw_exit, self.now(), "manual_or_engine_close")

    def close_all(self):
        self._guard()
        for ticket in list(self._positions):
            self.close_position(ticket)

    def pending_orders(self):
        self._guard()
        return []

    def cancel_pending(self):
        self._guard()

    def _process_bar(self, bar):
        """Apply conservative M1 stop/target execution to existing positions."""
        timestamp = float(bar.ts + 60)

        for position in list(self._positions.values()):
            if position.side == "BUY":
                op = float(bar.bid_open)
                hi = float(bar.bid_high)
                lo = float(bar.bid_low)
            else:
                op = float(bar.ask_open)
                hi = float(bar.ask_high)
                lo = float(bar.ask_low)

            stop = position.sl
            target = position.tp
            exit_price = None
            exit_reason = None

            # Gap-through orders execute at the first available open.
            if position.side == "BUY":
                if stop > 0 and op <= stop:
                    exit_price = op
                    exit_reason = "stop_loss_gap"
                elif target > 0 and op >= target:
                    exit_price = op
                    exit_reason = "take_profit_gap"
            else:
                if stop > 0 and op >= stop:
                    exit_price = op
                    exit_reason = "stop_loss_gap"
                elif target > 0 and op <= target:
                    exit_price = op
                    exit_reason = "take_profit_gap"

            if exit_price is None:
                if position.side == "BUY":
                    stop_hit = stop > 0 and lo <= stop
                    target_hit = target > 0 and hi >= target
                else:
                    stop_hit = stop > 0 and hi >= stop
                    target_hit = target > 0 and lo <= target

                # Conservative rule: stop wins if both are touched.
                if stop_hit:
                    exit_price = stop
                    exit_reason = "stop_loss"
                elif target_hit:
                    exit_price = target
                    exit_reason = "take_profit"

            if exit_price is not None:
                self._close(position, exit_price, timestamp, exit_reason)

    def advance(self):
        """Process the next M1 bar; return False when the dataset is exhausted."""
        self._guard()
        if self.index + 1 >= len(self.data):
            return False

        bar = self.data.iloc[self.index + 1]
        self.index += 1
        self._process_bar(bar)
        return True
