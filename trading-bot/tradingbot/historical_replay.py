"""Offline historical replay using the real TreeBot execution and risk engine."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

from .advanced_bot import AdvancedBot
from .broker_historical import HistoricalBroker
from .candle_strategy import CandleStrategy
from .confluence_strategy import ConfluenceStrategy
from .config import Config
from .database import Database
from .market_context import PyramidingContextCache
from .models import SymbolSpec


def build_config(args):
    return Config(
        ctx_tf="M5",
        ctx_htf="15min",
        rr=args.rr,
        max_open=1,
        reserve_root_slots=0,
        root_risk_pct=args.risk_pct,
        max_trade_risk_pct=args.risk_pct,
        max_open_risk_pct=args.risk_pct,
        checklist_enabled=False,
        equity_guard_enabled=False,
        journal_enabled=False,
        multi_slot_enabled=False,
        one_open_per_symbol=True,
        one_open_per_tree=True,
        pyramiding_enabled=True,
        commission_per_lot=args.commission,
        slippage_price=args.slippage,
    )


def make_strategy(name, cfg, symbol):
    if name == "candle":
        return CandleStrategy(cfg, [symbol])
    if name == "confluence":
        return ConfluenceStrategy(cfg, [symbol])
    raise ValueError(f"Unsupported strategy: {name}")


def validate_replay_log_path(log_db):
    if not log_db:
        return None

    log_path = Path(log_db).expanduser()

    if log_path.exists():
        raise FileExistsError(
            f"Replay log database already exists; refusing to overwrite: {log_path}"
        )
    if not log_path.parent.is_dir():
        raise FileNotFoundError(
            f"Replay log database directory does not exist: {log_path.parent}"
        )

    return log_path


def run_replay(args):
    spec = SymbolSpec(
        symbol=args.symbol,
        volume_min=args.volume_min,
        volume_step=args.volume_step,
        volume_max=args.volume_max,
        tick_size=args.tick_size,
        tick_value=args.tick_value,
        digits=args.digits,
    )

    log_path = validate_replay_log_path(getattr(args, "log_db", None))

    broker = HistoricalBroker(
        db_path=args.db,
        dataset_id=args.dataset_id,
        spec=spec,
        initial_balance=args.balance,
        commission_per_lot=args.commission,
        slippage_price=args.slippage,
        allow_provisional_identity=args.allow_provisional_identity,
    )

    db = Database(str(log_path)) if log_path is not None else Database()

    cfg = build_config(args)
    strategy = make_strategy(args.strategy, cfg, args.symbol)
    bot = AdvancedBot(
        cfg, db, broker, strategy,
        ctx_cache=PyramidingContextCache(),
    )

    try:
        total_bars = len(broker.data)
        if args.warmup >= total_bars - 1:
            raise ValueError(
                f"Warm-up ({args.warmup}) leaves no bars to replay "
                f"from dataset ({total_bars} bars)"
            )

        print(f"Dataset: {args.dataset_id}")
        print(f"Instrument: {args.symbol}")
        print(f"Strategy: {args.strategy}")
        print(f"Bars available: {total_bars:,}")
        print(f"Warm-up bars: {args.warmup:,}")
        print("Mode: OFFLINE HISTORICAL — no live broker connection")

        for _ in range(args.warmup):
            if not broker.advance():
                raise RuntimeError("Dataset ended during warm-up")

        bot.startup()

        replay_bars = 0
        peak_equity = broker.account().equity
        max_drawdown_pct = 0.0
        started = time.monotonic()

        # A signal at a bar close can only fill at the next contiguous M1 open.
        while (
            broker.index < total_bars - 1
            and (
                args.max_bars is None
                or replay_bars < args.max_bars
            )
        ):
            bot.tick()

            if not broker.advance():
                break

            replay_bars += 1

            # Sample equity periodically to keep long replays efficient.
            if replay_bars % 60 == 0:
                equity = broker.account().equity
                peak_equity = max(peak_equity, equity)
                if peak_equity > 0:
                    dd = (peak_equity - equity) / peak_equity * 100
                    max_drawdown_pct = max(max_drawdown_pct, dd)

            if replay_bars % 10000 == 0:
                elapsed = time.monotonic() - started
                print(
                    f"Processed {replay_bars:,} bars; "
                    f"index {broker.index:,}/{total_bars:,}; "
                    f"{elapsed:.1f}s",
                    flush=True,
                )

        # Reconcile any final exits without generating another entry signal.
        bot.exec.reconcile(broker.now(), broker.account())

        account = broker.account()
        closed = list(broker._history.values())

        if args.trades_csv:
            output_path = Path(args.trades_csv).expanduser()
            fields = [
                "client_id", "symbol", "side", "volume",
                "entry_time", "entry_price", "stop_loss", "take_profit",
                "exit_time", "exit_price", "net_pnl", "exit_reason",
            ]
            with output_path.open(
                "x", newline="", encoding="utf-8"
            ) as output_file:
                writer = csv.DictWriter(output_file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(broker.trade_details)
            print(f"Trade details CSV: {output_path.resolve()}")

        wins = [t for t in closed if t.net_pnl > 0]
        losses = [t for t in closed if t.net_pnl < 0]
        gross_profit = sum(t.net_pnl for t in wins)
        gross_loss = abs(sum(t.net_pnl for t in losses))
        realized = sum(t.net_pnl for t in closed)

        result = {
            "dataset_id": args.dataset_id,
            "instrument": args.symbol,
            "strategy": args.strategy,
            "kill_switch_mode": bot.kill.mode.value,
            "kill_switch_reason": bot.kill.reason,
            "kill_switch_timestamp": db.kv_get("kill_ts", ""),
            "quality_status": broker.metadata["quality_status"],
            "identification_status": broker.metadata["identification_status"],
            "bars_in_dataset": total_bars,
            "warmup_bars": args.warmup,
            "max_bars": args.max_bars,
            "replay_bars": replay_bars,
            "initial_balance": args.balance,
            "final_balance": round(account.balance, 2),
            "final_equity": round(account.equity, 2),
            "realized_net_pnl": round(realized, 2),
            "floating_net_pnl": round(account.equity - account.balance, 2),
            "return_pct": round(
                (account.equity / args.balance - 1) * 100, 3
            ),
            "closed_trades": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": round(
                len(wins) / len(closed) * 100, 2
            ) if closed else 0.0,
            "profit_factor": round(
                gross_profit / gross_loss, 3
            ) if gross_loss > 0 else (
                None if gross_profit == 0 else "infinite"
            ),
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "max_sampled_drawdown_pct": round(max_drawdown_pct, 3),
            "open_positions_at_end": len(broker.positions()),
            "commission_per_lot": args.commission,
            "slippage_price": args.slippage,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "forced_end_closes": 0,
        }

        print("\n===== HISTORICAL REPLAY RESULT =====")
        print(json.dumps(result, indent=2))
        return result

    finally:
        broker.shutdown()
        db.close()


def main():
    parser = argparse.ArgumentParser(
        description="Run an offline TreeBot historical replay."
    )
    parser.add_argument("--db", required=True, help="Historical SQLite database")
    parser.add_argument("--log-db", help="Optional persistent replay decision/audit database; will not overwrite")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument(
        "--strategy", required=True, choices=("candle", "confluence")
    )
    parser.add_argument("--allow-provisional-identity", action="store_true")
    parser.add_argument("--balance", type=float, default=1000.0)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument(
        "--max-bars", type=int, default=None,
        help="Optional maximum number of M1 replay bars after warm-up",
    )
    parser.add_argument("--risk-pct", type=float, default=0.005)
    parser.add_argument("--rr", type=float, default=2.0)
    parser.add_argument("--commission", type=float, default=0.0)
    parser.add_argument("--slippage", type=float, default=0.0)
    parser.add_argument(
        "--trades-csv",
        help="Optional CSV path for detailed closed-trade records; will not overwrite",
    )
    parser.add_argument("--volume-min", type=float, default=0.01)
    parser.add_argument("--volume-step", type=float, default=0.01)
    parser.add_argument("--volume-max", type=float, default=100.0)
    parser.add_argument("--tick-size", type=float, default=0.00001)
    parser.add_argument("--tick-value", type=float, default=1.0)
    parser.add_argument("--digits", type=int, default=5)
    args = parser.parse_args()

    numeric = (
        args.balance, args.risk_pct, args.rr, args.commission,
        args.slippage, args.warmup, args.volume_min, args.volume_step,
        args.volume_max, args.tick_size, args.tick_value,
    )
    if not all(math.isfinite(float(v)) for v in numeric):
        parser.error("All numeric arguments must be finite")
    if args.balance <= 0 or args.risk_pct <= 0 or args.rr <= 0:
        parser.error("Balance, risk percentage and RR must be positive")
    if args.warmup < 300:
        parser.error("Warm-up must be at least 300 M1 bars")
    if args.max_bars is not None and args.max_bars < 1:
        parser.error("--max-bars must be a positive integer")
    if args.commission < 0 or args.slippage < 0:
        parser.error("Commission and slippage cannot be negative")

    if args.trades_csv:
        output_path = Path(args.trades_csv).expanduser()
        if output_path.exists():
            parser.error(f"Trade CSV already exists; refusing to overwrite: {output_path}")
        if not output_path.parent.is_dir():
            parser.error(f"Trade CSV parent directory does not exist: {output_path.parent}")

    run_replay(args)


if __name__ == "__main__":
    main()
