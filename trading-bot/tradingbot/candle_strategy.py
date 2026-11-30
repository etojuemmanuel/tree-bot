"""Candle strategy: candle patterns in the direction of the trend, after a pullback.

Rules, all on CLOSED candles only:
  trend     price above a RISING 50 EMA (buys) / below a FALLING 50 EMA (sells)
  pullback  the pattern candle reaches back to within 0.5 ATR of the 20 EMA
  pattern   engulfing candle, or a pin bar (long wick >= 2x body and >= 60% of range, close in the far third)
  stop      beyond the pattern candle (and the one before it) + 0.2 ATR, kept between 1 and 2.5 ATR
  target    rr x stop (default 2R)
  filters   London/overlap/New York hours, ATR within 0.6-1.8x of normal, all-in cost under the cap
Signals pass through AdvancedBot's existing tree and risk controls; this strategy does not disable child or profit-funded branch logic.
This is a transparent starting point, not a proven edge: test it with candle_research.py first.
"""
import numpy as np
import pandas as pd

from .costs import extra_cost_price
from .models import Signal


def patterns(df: pd.DataFrame) -> dict:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    po, pc = o.shift(1), c.shift(1)
    body, rng = (c - o).abs(), (h - l).replace(0, np.nan)
    low_w, up_w = np.minimum(o, c) - l, h - np.maximum(o, c)
    return {
        "bull_eng": (c > o) & (pc < po) & (c >= po) & (o <= pc),
        "bear_eng": (c < o) & (pc > po) & (c <= po) & (o >= pc),
        "bull_pin": (low_w >= 2 * body) & (low_w / rng >= 0.6) & (c >= l + 0.66 * rng),
        "bear_pin": (up_w >= 2 * body) & (up_w / rng >= 0.6) & (c <= h - 0.66 * rng),
    }


def candle_signals(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Per bar: side (+1 buy, -1 sell, 0 none), pattern name and stop distance. Uses only data up to each bar."""
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ema20, ema50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    up = (c > ema50) & (ema50 > ema50.shift(5))
    dn = (c < ema50) & (ema50 < ema50.shift(5))
    p = patterns(df)
    hours = pd.Series(df.index.hour, index=df.index)
    ok = (hours >= 7) & (hours < 21) & ((atr / atr.rolling(100).median()).between(0.6, 1.8))
    buy = up & (p["bull_eng"] | p["bull_pin"]) & (l <= ema20 + 0.5 * atr) & ok
    sell = dn & (p["bear_eng"] | p["bear_pin"]) & (h >= ema20 - 0.5 * atr) & ok
    lo, hi = cfg.ck_stop_atr_lo * atr, cfg.ck_stop_atr_hi * atr
    stop_buy = ((c - np.minimum(l, l.shift(1))) + 0.2 * atr).clip(lower=lo, upper=hi)
    stop_sell = ((np.maximum(h, h.shift(1)) - c) + 0.2 * atr).clip(lower=lo, upper=hi)
    eng = np.where(buy, p["bull_eng"], p["bear_eng"])
    return pd.DataFrame({
        "side": np.where(buy, 1, np.where(sell, -1, 0)),
        "pattern": np.where(eng, "engulfing", "pin"),
        "stop": np.where(buy, stop_buy, stop_sell),
    }, index=df.index)


class CandleStrategy:
    def __init__(self, cfg, symbols):
        self.cfg, self.symbols, self.last = cfg, symbols, {}

    def __call__(self, now, broker):
        out = []
        period_seconds = {
            "M1": 60,
            "M5": 300,
            "M15": 900,
            "H1": 3600,
        }.get(str(self.cfg.ctx_tf).upper())

        for sym in self.symbols:
            if period_seconds is not None:
                # now is the close time of the latest completed M1 bar.
                closed_bucket = (
                    int(float(now)) // period_seconds
                ) * period_seconds - period_seconds

                if self.last.get(sym) == closed_bucket:
                    continue

                # Avoid repeatedly fetching a missing interval during a gap.
                self.last[sym] = closed_bucket
                df = broker.candles(sym, 300, self.cfg.ctx_tf)

                if df is None or len(df) < 120:
                    continue

                # Reject an older cached candle returned across a data gap.
                actual_bucket = int(
                    pd.Timestamp(df.index[-1]).value // 1_000_000_000
                )
                if actual_bucket != closed_bucket:
                    continue
            else:
                # Preserve original behavior for unrecognized timeframes.
                df = broker.candles(sym, 300, self.cfg.ctx_tf)
                if df is None or len(df) < 120 or self.last.get(sym) == df.index[-1]:
                    continue
                self.last[sym] = df.index[-1]

            s = candle_signals(df, self.cfg).iloc[-1]
            if s["side"] == 0:
                continue
            bid, ask = broker.quote(sym)
            cost = ask - bid + extra_cost_price(broker.spec(sym), self.cfg)
            if cost > self.cfg.ck_spread_frac * s["stop"]:
                continue
            out.append(Signal(sym, "BUY" if s["side"] > 0 else "SELL", float(s["stop"]), now,
                              f"candle:{s['pattern']}"))
        return out
