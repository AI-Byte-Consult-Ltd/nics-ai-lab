"""Mirrored market: the same chart turned upside down.

Why (finding of 28.11.2026): the trade head learned only from the moments the scanner
picked, and the history it saw was one-sided. Asked on every candle, it answered SHORT
on all 1392 bars of a rising day. A model must not be able to learn "one side is better"
from the history alone, only from what the chart looks like.

The mirror of a chart is the chart reflected around a price (p -> K - p): every rise
becomes a fall of the same size. A long on the real chart and a short on the mirrored
chart are the same trade with the same outcome. So:
  - in training, every sample is used as it is or mirrored, with equal probability:
    longs and shorts, up-moves and down-moves are exactly balanced;
  - in scoring, a long is scored on the real chart AND as a short on the mirrored chart,
    and the two answers are averaged (trading.predict_signal(symmetric=True)): the model
    then gives exactly the same score to a long here and a short on the mirrored chart.

Nothing is recomputed from prices: every feature has an exact mirror rule (negate, swap
with its opposite, or keep). tests/test_candle_trades.py checks the rules against the
features of a really reflected series.
"""
from __future__ import annotations

import numpy as np

from nics.market import data as market

# features that change sign when the chart is turned upside down
NEGATE = {"ret_atr", "body_atr", "rsi14", "ema20_dist_atr", "ema50_dist_atr", "ema200_dist_atr",
          "ema20_slope_atr", "macd_hist_atr", "bb_pos", "stoch_k"}
# features that trade places with their opposite
SWAP = [("upper_wick_atr", "lower_wick_atr"), ("dist_high20_atr", "dist_low20_atr"),
        ("dist_high100_atr", "dist_low100_atr"), ("pat_bull_engulf", "pat_bear_engulf"),
        ("pat_hammer", "pat_shooting_star")]
# the only bar feature whose mirror rule is a choice: volatility as a share of price is kept
# as it is (a reflected price would change it, and it says nothing about direction)
KEPT_BY_CHOICE = {"atr_pct"}


def bar_maps() -> tuple[np.ndarray, np.ndarray]:
    """(source column for every column, sign for every column) for the CURRENT BAR_FEATURES."""
    names = list(market.BAR_FEATURES)
    src = np.arange(len(names))
    sign = np.ones(len(names), dtype=np.float32)
    for a, b in SWAP:
        if a in names and b in names:
            src[names.index(a)], src[names.index(b)] = names.index(b), names.index(a)
    for k, n in enumerate(names):
        if n in NEGATE or n.startswith("d1_"):  # daily trend states: long <-> short
            sign[k] = -1.0
    return src, sign


def mirror_windows(x: np.ndarray, which: np.ndarray | None = None) -> np.ndarray:
    """x: (batch, bars, features). Returns a copy with the rows in `which` (bool mask, default
    all) mirrored."""
    src, sign = bar_maps()
    out = x.copy()
    rows = np.ones(len(x), bool) if which is None else which
    if rows.any():
        out[rows] = x[rows][:, :, src] * sign
    return out


def mirror_setup_features(f: np.ndarray, which: np.ndarray | None = None) -> np.ndarray:
    """f: (batch, signal features). Only the direction changes sign: distances to entry, stop
    and take are measured along the trade, so they stay the same."""
    out = f.copy()
    rows = np.ones(len(f), bool) if which is None else which
    out[rows, market.SIGNAL_FEATURES.index("direction")] *= -1.0
    return out


def mirror_horizon(y: np.ndarray, which: np.ndarray | None = None) -> np.ndarray:
    """Horizon classes 0 = down, 1 = flat, 2 = up: down and up trade places."""
    out = y.copy()
    rows = np.ones(len(y), bool) if which is None else which
    out[rows] = 2 - y[rows]
    return out
