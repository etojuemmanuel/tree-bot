"""Confluence strategy (an explainable 'AI-style' score, NOT a black box and NOT a copy of any product).
Five yes/no checks on closed candles; trade when at least `confluence_min_score` (default 4) agree:
  1 trend        close above a rising 50 EMA (buys) / below a falling one (sells)
  2 momentum     RSI 55-75 (buys) / 25-45 (sells): strong but not exhausted
  3 breakout     close beyond the prior 20-bar high/low, in a candle whose body is at least half an ATR
  4 expansion    ATR above its 20-bar average (the market is moving)
  5 session      London / overlap / New York hours
Stop 1.5 ATR. Signals still pass through AdvancedBot's existing tree, checklist, risk and execution controls. Test before trusting it."""
import numpy as np
import pandas as pd

from .costs import extra_cost_price
from .models import Signal


def confluence_scores(df: pd.DataFrame, cfg) -> pd.DataFrame:
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    pc = c.shift(1)
    atr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    d = c.diff()
    rs = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean() / (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    hh, ll, body = h.rolling(20).max().shift(1), l.rolling(20).min().shift(1), (c - o).abs()
    expand = atr > atr.rolling(20).mean()
    hours = pd.Series(df.index.hour, index=df.index)
    sess = (hours >= 7) & (hours < 21)
    buy = ((c > ema50) & (ema50 > ema50.shift(5))).astype(int) + ((rsi > 55) & (rsi < 75)) + \
        ((c > hh) & (c > o) & (body >= 0.5 * atr)) + expand + sess
    sell = ((c < ema50) & (ema50 < ema50.shift(5))).astype(int) + ((rsi < 45) & (rsi > 25)) + \
        ((c < ll) & (c < o) & (body >= 0.5 * atr)) + expand + sess
    stop = (1.5 * atr).clip(lower=cfg.ck_stop_atr_lo * atr, upper=cfg.ck_stop_atr_hi * atr)
    return pd.DataFrame({"buy": buy, "sell": sell, "stop": stop}, index=df.index)


class ConfluenceStrategy:
    def __init__(self, cfg, symbols):
        if not isinstance(cfg.confluence_min_score, int) or not 1 <= cfg.confluence_min_score <= 5:
            raise ValueError("confluence_min_score must be an integer from 1 to 5")
        self.cfg, self.symbols, self.last = cfg, symbols, {}

    def __call__(self, now, broker):
        out, need = [], self.cfg.confluence_min_score
        for sym in self.symbols:
            df = broker.candles(sym, 300, self.cfg.ctx_tf)
            if df is None or len(df) < 120 or self.last.get(sym) == df.index[-1]:
                continue
            self.last[sym] = df.index[-1]
            s = confluence_scores(df, self.cfg).iloc[-1]
            side = 1 if (s["buy"] >= need and s["buy"] > s["sell"]) else -1 if (s["sell"] >= need and s["sell"] > s["buy"]) else 0
            if side == 0 or not s["stop"] > 0:
                continue
            bid, ask = broker.quote(sym)
            if ask - bid + extra_cost_price(broker.spec(sym), self.cfg) > self.cfg.ck_spread_frac * s["stop"]:
                continue
            out.append(Signal(sym, "BUY" if side > 0 else "SELL", float(s["stop"]), now,
                              f"confluence:{int(s['buy'] if side > 0 else s['sell'])}/5"))
        return out
