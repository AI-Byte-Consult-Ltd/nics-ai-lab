"""Market data for NICS Trading: snapshot loading, features, labels, splits.

A snapshot is a directory (data/market/<date>/) written by:
  scripts/fetch_market_data.py   our systems, via n8n [41 LAB] Market Data Export
      candles.csv          Vantage MT5 bridge candles, all instruments, 1min..4h
      signals.csv          every NICS scanner signal (all modes, strong and weak)
      signal_events.csv    signal lifecycle (TP/SL/breakeven/time exit events)
      signal_decisions.csv what users decided on each delivered signal (counts, no user ids)
      algo_events.csv      EA opens and closes on our algo-trading accounts, with the real result in $
      swing_shadow.csv     our shadow swing strategies, trade by trade
      manual_algo.csv      manual signals executed by our EA
      economic_events.csv, journal.csv, instrument_specs.csv
  scripts/fetch_public_history.py
      public_candles.csv   public D1/W1 history (Kraken, Yahoo), source per row
  scripts/fetch_mt5_history.py
      own_trades_<label>.csv  our closed positions from the MT5 terminal

Every file is optional except candles.csv; missing ones are simply skipped.

Leakage rules (docs/architecture.md, project instructions):
  - every feature at bar t uses only bars <= t;
  - a setup's window ends at the last bar CLOSED at its creation time;
  - labels look forward, so splits are by wall-clock time and a sample is
    kept only if its label is fully known before the next split starts;
  - a setup's outcome is re-derived from candles after its creation time,
    and a bar touching both TP1 and SL counts as a loss (conservative).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from nics.market.indicators import INDICATOR_FEATURES, PATTERN_FEATURES, indicator_block
from nics.market.trend_context import TREND_FEATURES

ATR_PERIOD = 14
WARMUP = 60  # bars before every indicator is ready (EMA50, ADX, ATR)
INTERVALS = ["1min", "5min", "15min", "1h", "4h", "1day", "1week"]
INTERVAL_SECONDS = {"1min": 60, "5min": 300, "15min": 900, "1h": 3600, "4h": 14400,
                    "1day": 86400, "1week": 7 * 86400}
BASE_FEATURES = [
    "ret_atr",        # (close - prev close) / ATR
    "range_atr",      # (high - low) / ATR
    "body_atr",       # (close - open) / ATR
    "upper_wick_atr",
    "lower_wick_atr",
    "atr_pct",        # ATR / close * 100: volatility regime
    "vol_z",          # volume z-score over the window
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
BAR_FEATURES_CORE = (BASE_FEATURES + INDICATOR_FEATURES + PATTERN_FEATURES
                     + [f"tf_{i}" for i in INTERVALS] + ["is_public"])
# The feature list in use. The daily trend context (trend_context.py, 0.14.0) adds TREND_FEATURES
# at the end when it is on. Who decides: a loaded model decides for itself (its manifest), so a
# champion trained without the context keeps working; otherwise the config (trend_context.enabled).
BAR_FEATURES = list(BAR_FEATURES_CORE)
_TREND = {"on": False, "locked": False}


def use_trend_context(on: bool, lock: bool = False) -> None:
    """Switch the trend features in or out of BAR_FEATURES (in place). lock=True: set by a
    loaded model's manifest; later config calls in the same process do not change it."""
    if _TREND["locked"] and not lock:
        return
    _TREND.update(on=bool(on), locked=_TREND["locked"] or lock)
    BAR_FEATURES[:] = BAR_FEATURES_CORE + (TREND_FEATURES if on else [])


def trend_context_on() -> bool:
    return _TREND["on"]


METHOD_KINDS = ["method_range_both_sides", "method_breakout20", "method_ema_pullback", "method_level_bounce"]
SETUP_KINDS = (["scanner_scheduled", "scanner_targeted", "scanner_scalper", "shadow", "ea_manual", "own_trade"]
               + METHOD_KINDS)
STRATEGIES = ["NICS-CASCADE-2026-08-v2", "NICS-INTRADAY-2026-08-v1", "NICS-SCALPER-BETA-v0.1"]
_SIGNAL_CORE = [
    "direction",      # +1 long, -1 short
    "entry_dist_atr", # (entry - close at setup time) / ATR, signed by direction
    "sl_dist_atr",    # |entry - SL| / ATR
    "tp1_dist_atr",   # |TP1 - entry| / ATR
    "reward_risk",    # tp1_dist / sl_dist
    "spread_atr",     # (ask - bid) / ATR at setup time
    "day_range_used", # today's range so far / average daily range (ATR "room left" rule)
    "rr_tp2",         # reward/risk to TP2 and TP3 where the setup has them, else 0
    "rr_tp3",
    "scanner_confidence",   # confidence_score / 100 (scanner setups, else 0)
    "scanner_opportunity",  # opportunity score / 100
    "scanner_technical",    # technical score / 10
    "has_scanner_scores",
]

# Add-on setups (discipline research 27.11.2026, src/nics/market/methods.py add_on_winners): when a
# method setup is +1 R in profit, a second entry with its stop at the first entry. A trial, like the
# trend context: off by default; a loaded model decides for itself from its manifest.
ADDON_KIND = "method_add_on_winner"
SETUP_KINDS_CORE = list(SETUP_KINDS)
_ADDONS = {"on": False, "locked": False}

# Candle trades (28.11.2026, src/nics/market/candle_trades.py): on EVERY sampled candle of every
# timeframe, a long and a short with the same stop and the same take, labelled from later candles.
# A trial, like the two above: off by default; a loaded model decides for itself from its manifest.
CANDLE_KIND = "candle_trade"
_CANDLES = {"on": False, "locked": False}


def _signal_features() -> list[str]:
    return (_SIGNAL_CORE + [f"kind_{k}" for k in SETUP_KINDS] + [f"strategy_{v}" for v in STRATEGIES]
            + ["strategy_other"])


SIGNAL_FEATURES = _signal_features()


def use_add_ons(on: bool, lock: bool = False) -> None:
    """Switch the add-on setup kind in or out of SETUP_KINDS / SIGNAL_FEATURES (in place)."""
    if _ADDONS["locked"] and not lock:
        return
    _ADDONS.update(on=bool(on), locked=_ADDONS["locked"] or lock)
    _set_kinds()


def _set_kinds() -> None:
    SETUP_KINDS[:] = (SETUP_KINDS_CORE + ([ADDON_KIND] if _ADDONS["on"] else [])
                      + ([CANDLE_KIND] if _CANDLES["on"] else []))
    SIGNAL_FEATURES[:] = _signal_features()


def add_ons_on() -> bool:
    return _ADDONS["on"]


def use_candle_trades(on: bool, lock: bool = False) -> None:
    """Switch the candle-trade kind in or out of SETUP_KINDS / SIGNAL_FEATURES (in place)."""
    if _CANDLES["locked"] and not lock:
        return
    _CANDLES.update(on=bool(on), locked=_CANDLES["locked"] or lock)
    _set_kinds()


def candle_trades_on() -> bool:
    return _CANDLES["on"]


# Broker / prop symbol spellings -> our symbol names (for MT5 terminal trades).
SYMBOL_ALIASES = {
    "SP500": "US500", "US500": "US500", "SPX500": "US500", "NAS100": "US100", "USTEC": "US100",
    "US100": "US100", "NDX100": "US100", "DJ30": "US30", "US30": "US30", "GER40": "GER40", "DE40": "GER40",
    "DAX40": "GER40", "JP225": "JP225", "NIKKEI225": "JP225", "JPN225": "JP225", "HK50": "HK50",
    "XAUUSD": "XAU/USD", "GOLD": "XAU/USD", "XAUUSD247": "XAUUSD247", "XAGUSD": "XAG/USD",
    "SILVER": "XAG/USD", "BTCUSD": "BTC/USD", "ETHUSD": "ETH/USD", "CLBRENT": "UKOUSDft",
    "UKOUSD": "UKOUSDft", "UKOUSDFT": "UKOUSDft", "BRENT": "UKOUSDft", "NVDA": "NVIDIA",
    "NVIDIA": "NVIDIA", "TSLA": "TSLA", "META": "META", "AMZN": "AMAZON", "AMAZON": "AMAZON",
    "NFLX": "NFLX", "SPCX": "SPCX", "USOIL": "USOUSD", "WTI": "USOUSD", "FRA40": "FRA40", "US2000": "US2000",
}


def _ts(value: str) -> float:
    value = value.strip().replace("Z", "+00:00")
    return datetime.fromisoformat(value).timestamp()


def _f(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def canonical_symbol(raw: str, known: set[str]) -> str | None:
    if raw in known:
        return raw
    norm = lambda x: "".join(ch for ch in x.upper() if ch.isalnum())  # noqa: E731
    key = norm(raw)
    cands = [key] + [key[: -len(s)] for s in ("PRO", "RAW", "ECN", "M", "R") if key.endswith(s)]
    if "." in raw:  # other brokers' suffixes: PG.us, US2000.r -> PG, US2000
        cands.append(norm(raw.split(".")[0]))
    if key.endswith("USDT"):  # crypto quoted in tether on some brokers: BTCUSDt -> BTCUSD
        cands.append(key[:-1])
    # our own feed names with a suffix (US2000.r, FRA40.r) match their bare form
    bare = {norm(s.split(".")[0]): s for s in known}
    for k in cands:
        if k in SYMBOL_ALIASES:
            a = SYMBOL_ALIASES[k]
            if a in known:
                return a
            if norm(a.split(".")[0]) in bare:
                return bare[norm(a.split(".")[0])]
        if len(k) == 6 and f"{k[:3]}/{k[3:]}" in known:  # EURUSD -> EUR/USD
            return f"{k[:3]}/{k[3:]}"
        if k in bare:
            return bare[k]
    return None


@dataclass
class Series:
    symbol: str
    interval: str
    public: bool
    t: np.ndarray       # unix seconds of candle OPEN, ascending
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    spread: np.ndarray  # ask - bid, 0 where unknown
    feats: np.ndarray | None = field(default=None, repr=False)
    atr: np.ndarray | None = field(default=None, repr=False)
    htf: np.ndarray | None = field(default=None, repr=False)  # daily trend context, set by trend_context.attach

    @property
    def key(self) -> str:
        return f"{'public' if self.public else 'broker'}|{self.symbol}|{self.interval}"

    @property
    def bar_seconds(self) -> int:
        return INTERVAL_SECONDS[self.interval]


def load_series(snapshot: Path, use_public: bool = True, intervals: list[str] | None = None) -> list[Series]:
    """All candle series in the snapshot: broker (candles.csv) + public (public_candles.csv)."""
    wanted = set(intervals or INTERVALS)
    rows: dict[tuple, list] = {}
    files = [("candles.csv", False)] + ([("public_candles.csv", True)] if use_public else [])
    for name, public in files:
        path = snapshot / name
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["interval"] not in wanted:
                    continue
                bid, ask = _f(r.get("bid")) or 0.0, _f(r.get("ask")) or 0.0
                rows.setdefault((r["symbol"], r["interval"], public), []).append((
                    _ts(r["candle_time"]), float(r["open"]), float(r["high"]), float(r["low"]),
                    float(r["close"]), _f(r.get("volume")) or 0.0, max(ask - bid, 0.0) if bid and ask else 0.0,
                ))
    out = []
    for (sym, iv, public), rs in sorted(rows.items()):
        rs.sort(key=lambda x: x[0])
        a = np.array(rs, dtype=np.float64)
        keep = np.concatenate([[True], np.diff(a[:, 0]) > 0])  # drop duplicate timestamps
        a = a[keep]
        out.append(Series(sym, iv, public, a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]))
    return out


def atr(s: Series, period: int = ATR_PERIOD) -> np.ndarray:
    prev_c = np.concatenate([[s.c[0]], s.c[:-1]])
    tr = np.maximum(s.h - s.l, np.maximum(abs(s.h - prev_c), abs(s.l - prev_c)))
    out = np.full_like(tr, np.nan)
    if len(tr) >= period:
        csum = np.cumsum(tr)
        out[period - 1:] = (csum[period - 1:] - np.concatenate([[0.0], csum[:-period]])) / period
    return out


def bar_features(s: Series) -> tuple[np.ndarray, np.ndarray]:
    """(features[n, len(BAR_FEATURES)] float32, atr[n]). Rows before ATR is ready are NaN.
    Also stored on the series (s.feats, s.atr)."""
    a = atr(s)
    safe = np.where(a > 0, a, np.nan)
    prev_c = np.concatenate([[s.c[0]], s.c[:-1]])
    top = np.maximum(s.o, s.c)
    bot = np.minimum(s.o, s.c)
    hours = (s.t % 86400) / 3600.0
    dow = ((s.t // 86400) + 3) % 7  # 1970-01-01 was a Thursday
    base = np.stack([
        (s.c - prev_c) / safe,
        (s.h - s.l) / safe,
        (s.c - s.o) / safe,
        (s.h - top) / safe,
        (bot - s.l) / safe,
        a / s.c * 100.0,
        np.zeros_like(s.c),  # vol_z filled per window
        np.sin(2 * math.pi * hours / 24), np.cos(2 * math.pi * hours / 24),
        np.sin(2 * math.pi * dow / 7), np.cos(2 * math.pi * dow / 7),
    ], axis=1)
    base = np.clip(base, -20, 20)
    # after ATR is ready, a zero ATR (flat bars) gives NaN: treat as no movement
    base[ATR_PERIOD - 1:] = np.nan_to_num(base[ATR_PERIOD - 1:], nan=0.0)
    onehot = np.zeros((len(s.c), len(INTERVALS) + 1))
    onehot[:, INTERVALS.index(s.interval)] = 1.0
    onehot[:, -1] = 1.0 if s.public else 0.0
    ind = indicator_block(s.o, s.h, s.l, s.c, a)
    ind[WARMUP - 1:] = np.nan_to_num(ind[WARMUP - 1:], nan=0.0)
    parts = [base, ind, onehot]
    if _TREND["on"]:
        parts.append(s.htf if s.htf is not None and len(s.htf) == len(s.c) else np.zeros((len(s.c), len(TREND_FEATURES))))
    f = np.concatenate(parts, axis=1).astype(np.float32)
    s.feats, s.atr = f, a
    return f, a


def window(features: np.ndarray, vol: np.ndarray, end: int, length: int) -> np.ndarray | None:
    """Window of `length` bars ending at index `end` (inclusive), or None if not available."""
    start = end - length + 1
    if start < 0:
        return None
    w = features[start:end + 1].copy()
    if np.isnan(w).any():
        return None
    v = vol[start:end + 1]
    sd = v.std()
    w[:, BAR_FEATURES.index("vol_z")] = (v - v.mean()) / sd if sd > 0 else 0.0
    return w.astype(np.float32)


def horizon_label(s: Series, a: np.ndarray, i: int, horizon: int, flat_atr: float) -> int | None:
    j = i + horizon
    if j >= len(s.c) or not a[i] > 0:
        return None
    move = (s.c[j] - s.c[i]) / a[i]
    return 0 if move < -flat_atr else (2 if move > flat_atr else 1)


def signal_outcome(s: Series, start: int, direction: int, sl: float, tp1: float, max_bars: int):
    """(label, resolving bar index): label 1 = TP1 before SL, 0 = SL first (or both in
    one bar). Returns (None, None) if neither is hit within max_bars."""
    for k in range(start, min(start + max_bars, len(s.c))):
        hit_sl = s.l[k] <= sl if direction > 0 else s.h[k] >= sl
        hit_tp = s.h[k] >= tp1 if direction > 0 else s.l[k] <= tp1
        if hit_sl:
            return 0, k
        if hit_tp:
            return 1, k
    return None, None


def last_closed_bar(s: Series, at: float, bar_seconds: int | None = None) -> int:
    """Index of the last candle fully closed at time `at` (candle_time = open time)."""
    return int(np.searchsorted(s.t + (bar_seconds or s.bar_seconds), at, side="right")) - 1


def load_signals(snapshot: Path) -> list[dict]:
    return _read(snapshot / "signals.csv")


def load_setups(snapshot: Path, known_symbols: set[str]) -> tuple[list[dict], dict]:
    """Every trade idea with entry / SL / TP and a time, from all our sources, in one shape:
    {id, kind, symbol, direction (+1/-1), t, entry, sl, tp1}. Returns (setups, skipped counts)."""
    out, skipped = [], {}

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    def add(sid, kind, sym, direction, t, entry, sl, tp1, **extra):
        if sym is None or sym not in known_symbols:
            return skip(f"{kind}:no_candles")
        if None in (t, entry, sl, tp1) or entry <= 0:
            return skip(f"{kind}:bad_levels")
        d = 1 if str(direction).upper() in ("LONG", "BUY", "1") else -1
        if (d > 0 and not (sl < entry < tp1)) or (d < 0 and not (tp1 < entry < sl)):
            return skip(f"{kind}:bad_levels")
        out.append({"id": sid, "kind": kind, "symbol": sym, "direction": d, "t": t,
                    "entry": entry, "sl": sl, "tp1": tp1, **extra})

    for r in load_signals(snapshot):
        mode = (r.get("origin_mode") or "SCHEDULED").upper()
        kind = {"TARGETED": "scanner_targeted", "SCALPER": "scanner_scalper"}.get(mode, "scanner_scheduled")
        lo, hi = _f(r.get("entry_low")), _f(r.get("entry_high"))
        entry = (lo + hi) / 2 if lo is not None and hi is not None else None
        add(r.get("id"), kind, r.get("symbol"), r.get("direction"), _ts(r["created_at"]) if r.get("created_at") else None,
            entry, _f(r.get("stop_loss")), _f(r.get("tp1")), tp2=_f(r.get("tp2")), tp3=_f(r.get("tp3")),
            confidence=_f(r.get("confidence_score")), opportunity=_f(r.get("opportunity_score")),
            technical=_f(r.get("technical_score")), strategy=r.get("strategy_version") or "",
            group=(r.get("plan_group") or "").upper())
    for r in _read(snapshot / "swing_shadow.csv"):
        if (r.get("status") or "").upper() == "SKIPPED" or not r.get("entry_time"):
            skip("shadow:not_entered")
            continue
        add(f"shadow-{r['id']}", "shadow", r.get("symbol"), r.get("direction"), _ts(r["entry_time"]),
            _f(r.get("entry_price")), _f(r.get("stop_loss")), _f(r.get("take_profit")))
    for r in _read(snapshot / "manual_algo.csv"):
        if not _f(r.get("ea_fill_price")):  # only signals the EA actually filled are trades
            skip("ea_manual:not_filled")
            continue
        add(f"ea-{r['id']}", "ea_manual", r.get("symbol"), r.get("direction"),
            _ts(r["created_at"]) if r.get("created_at") else None,
            _f(r.get("ea_fill_price")), _f(r.get("stop_loss")), _f(r.get("take_profit")))
    for path in sorted(snapshot.glob("own_trades_*.csv")):
        for r in _read(path):
            add(f"own-{r.get('label')}-{r.get('position_id')}", "own_trade",
                canonical_symbol(r.get("symbol") or "", known_symbols), r.get("direction"),
                _ts(r["open_time"]) if r.get("open_time") else None,
                _f(r.get("open_price")), _f(r.get("stop_loss")), _f(r.get("take_profit")),
                label=r.get("label") or "", price_basis=r.get("price_basis") or "")
    return dedupe_own_trades(out, skipped), skipped


def dedupe_own_trades(setups: list[dict], skipped: dict) -> list[dict]:
    """Trades from account files that are already in the data as another record are dropped:
      - the same position in two files of different labels (a terminal export and an imported
        broker report): same symbol, side and entry price, opened within 3 h 1 min (the report
        clock may be the broker's server time);
      - a trade that executed one of our own ideas (scanner signal or EA manual order): same
        symbol and side, opened from 1 min before to 15 min after the idea was created."""
    ideas: dict[tuple, list[float]] = {}
    for st in setups:
        if st["kind"].startswith("scanner") or st["kind"] == "ea_manual":
            ideas.setdefault((st["symbol"], st["direction"]), []).append(st["t"])
    for v in ideas.values():
        v.sort()
    seen: dict[tuple, list[tuple[float, str]]] = {}
    out = []
    for st in setups:
        if st["kind"] != "own_trade":
            out.append(st)
            continue
        key = (st["symbol"], st["direction"])
        ts = ideas.get(key, [])
        j = int(np.searchsorted(ts, st["t"] - 900, side="left"))
        if j < len(ts) and ts[j] <= st["t"] + 60:
            skipped["own_trade:same_as_our_idea"] = skipped.get("own_trade:same_as_our_idea", 0) + 1
            continue
        pk = key + (round(st["entry"], 6),)
        lab = st.get("label", "")
        if any(abs(t - st["t"]) <= 3 * 3600 + 60 and l != lab for t, l in seen.get(pk, [])):
            skipped["own_trade:duplicate_position"] = skipped.get("own_trade:duplicate_position", 0) + 1
            continue
        seen.setdefault(pk, []).append((st["t"], lab))
        out.append(st)
    return out


def rebase_foreign(setups: list[dict], series: dict, max_gap: float = 0.10) -> tuple[list[dict], dict]:
    """Trades from another broker's report (price_basis "foreign") quote that broker's prices,
    which differ from our feed by a few points (index CFDs, Brent on a later futures month).
    Their outcome is labelled on OUR candles, so entry / SL / TP are shifted by the median gap
    between the trade's entry and the middle of our bar at that moment, per label, symbol and
    week; distances (risk, reward) stay exactly as traded. A week whose gap is over `max_gap`
    of the price (a wrong symbol match) drops its trades. Returns (setups, counts)."""
    gaps: dict[tuple, list[float]] = {}
    for st in setups:
        if st.get("price_basis") != "foreign" or st["symbol"] not in series:
            continue
        s = series[st["symbol"]]
        k = int(np.searchsorted(s.t, st["t"], side="right")) - 1
        if 0 <= k < len(s.t) and st["t"] - s.t[k] <= 2 * s.bar_seconds:
            wk = int(st["t"] // (7 * 86400))
            gaps.setdefault((st.get("label"), st["symbol"], wk), []).append(st["entry"] - (s.h[k] + s.l[k]) / 2)
    med = {k: float(np.median(v)) for k, v in gaps.items()}
    counts = {"shifted": 0, "no_bars": 0, "gap_too_big": 0}
    out = []
    for st in setups:
        if st.get("price_basis") != "foreign":
            out.append(st)
            continue
        g = med.get((st.get("label"), st["symbol"], int(st["t"] // (7 * 86400))))
        if g is None:
            counts["no_bars"] += 1
            continue
        if abs(g) > max_gap * st["entry"]:
            counts["gap_too_big"] += 1
            continue
        m = dict(st)
        for f in ("entry", "sl", "tp1", "tp2", "tp3"):
            if m.get(f):
                m[f] = m[f] - g
        m["price_gap"] = g
        counts["shifted"] += 1
        out.append(m)
    return out, counts


def recorded_tp1(snapshot: Path) -> dict[str, int]:
    """Signal id -> 1 if our tracker recorded TP1 before SL, 0 if SL first (from signal_events).
    Used only to check that candle-derived labels agree with what the tracker saw."""
    first: dict[str, int] = {}
    for r in sorted(_read(snapshot / "signal_events.csv"), key=lambda r: (r.get("event_time") or "")):
        sid, ev = r.get("signal_id"), (r.get("event_type") or "").upper()
        if sid in first:
            continue
        if ev == "TP1_HIT":
            first[sid] = 1
        elif ev == "SL_HIT":
            first[sid] = 0
    return first


def split_bounds(start_times: np.ndarray, fractions=(0.7, 0.15)) -> tuple[float, float]:
    q1, q2 = np.quantile(start_times, [fractions[0], fractions[0] + fractions[1]])
    return float(q1), float(q2)


def apply_split(start_times: np.ndarray, label_end_times: np.ndarray, q1: float, q2: float):
    """Masks (train, val, test) for fixed wall-clock boundaries. A sample is kept only if its
    label is fully known before the next split begins (label_end < boundary); this handles
    weekend and missing-bar gaps, where a fixed number of bars spans more wall-clock time."""
    train = label_end_times < q1
    val = (start_times >= q1) & (label_end_times < q2)
    test = start_times >= q2
    return train, val, test


def time_split(start_times: np.ndarray, label_end_times: np.ndarray, fractions=(0.7, 0.15)):
    """Boundaries from quantiles of start_times, then apply_split. Returns (train, val, test, (q1, q2))."""
    q1, q2 = split_bounds(start_times, fractions)
    return (*apply_split(start_times, label_end_times, q1, q2), (q1, q2))


def mirror_setup(st: dict) -> dict:
    """The same idea in the OPPOSITE direction: same entry, same stop and take distances
    (so the same reward:risk). Used to ask the model which direction it would take."""
    e = st["entry"]
    m = dict(st)
    m.update(id=f"{st['id']}|mirror", direction=-st["direction"], sl=2 * e - st["sl"], tp1=2 * e - st["tp1"],
             tp2=2 * e - st["tp2"] if st.get("tp2") else st.get("tp2"),
             tp3=2 * e - st["tp3"] if st.get("tp3") else st.get("tp3"), mirror=True)
    return m


def day_range_used(s: Series, days: int = 14) -> np.ndarray:
    """Per bar: today's (UTC day) high-low range up to and including this bar, divided by
    the average full-day range of the previous `days` days. Our ATR "room left" rule:
    late entries after ~75-80 % of the daily range has been travelled tend to fail."""
    out = np.zeros(len(s.c))
    day = (s.t // 86400).astype(np.int64)
    ranges: list[float] = []
    cur, hi, lo = None, -np.inf, np.inf
    for i in range(len(s.c)):
        if day[i] != cur:
            if cur is not None:
                ranges.append(hi - lo)
            cur, hi, lo = day[i], -np.inf, np.inf
        hi, lo = max(hi, s.h[i]), min(lo, s.l[i])
        past = ranges[-days:]
        avg = sum(past) / len(past) if past else 0.0
        out[i] = min((hi - lo) / avg, 5.0) if avg > 0 else 0.0
    return out
