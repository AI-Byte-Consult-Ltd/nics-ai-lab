"""Candle trades: learn on EVERY candle, not only on the moments the scanner picked.

For every sampled candle of every timeframe two trades are written down, decided at the
close of that candle: a LONG and a SHORT with the same stop distance and the same take
distance. What happened to each is read from the candles that came after. So the model
sees, for the same chart, both sides and both results, and there are exactly as many long
examples as short ones.

Stop and take (one construction per candle, drawn with a fixed seed, the same for both sides):
  - "atr":  stop = 1.0 / 1.5 / 2.5 ATR of that timeframe;
  - "wide": our wide-stop rule of 27.11.2026: the stop goes beyond the level (the 20-bar
            low for a long, the 20-bar high for a short) plus 0.3-0.5 of the average daily
            range. To keep both sides identical the distance is the larger of the two, so
            both stops are beyond their level. Only from 15-minute candles up;
  - take = 1, 2 or 3 times the stop distance.

Outcome: take before stop = 1, stop first = 0, and a candle that touches both counts as the
stop (conservative). A trade still open after `max_bars` candles is a time exit: it does
not teach the take/stop head, but the trading simulation closes it at the market and
counts its real result. Costs: the spread at the decision candle, in R.

Causal: a trade decided at the close of candle i uses candles <= i for its inputs and its
stop, and candles > i only for its outcome. Time splits keep a trade only if its outcome
is known before the next split starts (nics.market.data.apply_split).

Research on past data. Nothing here sends signals or touches any account or EA.
"""
from __future__ import annotations

import numpy as np

from nics.market import data as market
from nics.market.indicators import rolling

DAY = 86400
WEEK = 7 * DAY
DEFAULTS = {
    "intervals": {"1min": 30, "5min": 6, "15min": 2, "1h": 1, "4h": 1, "1day": 1, "1week": 1},
    "max_bars": 192,
    "stop_atr": [1.0, 1.5, 2.5],
    "reward_risk": [1.0, 2.0, 3.0],
    "wide": {"share": 0.34, "level_bars": 20, "daily_range": [0.3, 0.4, 0.5],
             "from_interval": "15min", "max_daily_ranges": 1.5},
    "on_public": True,
    "public_stride": 3,
    "mirror": True,
    "symmetric_scoring": True,
    "loss_weight": 1.0,
    "decision_interval": "15min",
    "regime_move": 1.0,
    "gate": {"min_trades": 100, "min_val_trades": 30, "long_share": [0.3, 0.7], "min_regime_weeks": 5,
             "min_mean_r": 0.0, "min_regime_r": -0.05, "min_long_share_gap": 0.05},
}


def settings(cfg) -> dict:
    """candle_trades section of the config over the defaults (one level of nesting)."""
    raw = dict((cfg.get("candle_trades") or {}))
    out = {}
    for k, v in DEFAULTS.items():
        if isinstance(v, dict) and k != "intervals":
            out[k] = {**v, **dict(raw.get(k) or {})}
        else:
            out[k] = raw.get(k, v)
    out["intervals"] = dict(out["intervals"])
    return out


def daily_range_stats(s, days: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """Per bar: (today's range so far / average daily range, average daily range), where the
    average is over the previous `days` finished UTC days. The first value is the same as
    nics.market.data.day_range_used; here it is vectorised and the average is returned too."""
    n = len(s.c)
    if n == 0:
        return np.zeros(0), np.zeros(0)
    day = (s.t // DAY).astype(np.int64)
    rank = np.concatenate([[0], np.cumsum(np.diff(day) != 0)])
    last = np.concatenate([np.flatnonzero(np.diff(rank) != 0), [n - 1]])  # last bar of every day
    hi, lo = np.empty(n), np.empty(n)
    a = 0
    for b in last + 1:  # running high / low inside each day (exact: no value depends on later days)
        hi[a:b] = np.maximum.accumulate(s.h[a:b])
        lo[a:b] = np.minimum.accumulate(s.l[a:b])
        a = b
    full = (hi - lo)[last]
    csum = np.concatenate([[0.0], np.cumsum(full)])
    d = np.arange(len(full))
    a0 = np.maximum(d - days, 0)
    cnt = d - a0
    avg_day = np.where(cnt > 0, (csum[d] - csum[a0]) / np.maximum(cnt, 1), 0.0)
    avg = avg_day[rank]
    with np.errstate(invalid="ignore", divide="ignore"):
        room = np.where(avg > 0, np.minimum((hi - lo) / avg, 5.0), 0.0)
    return room, avg


def first_hits(h: np.ndarray, l: np.ndarray, idx: np.ndarray, up: np.ndarray, dn: np.ndarray,
               max_bars: int, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For every decision bar idx[n]: the first later bar (1..max_bars ahead) whose high reaches
    up[n, j], and the first whose low reaches dn[n, j]. Returns two (n, J) arrays of offsets;
    max_bars + 1 where the level was not reached in that many bars (or the series ended)."""
    hp = np.concatenate([h, np.full(max_bars + 1, -np.inf)])
    lp = np.concatenate([l, np.full(max_bars + 1, np.inf)])
    vh = np.lib.stride_tricks.sliding_window_view(hp, max_bars)
    vl = np.lib.stride_tricks.sliding_window_view(lp, max_bars)
    ku = np.empty(up.shape, dtype=np.int32)
    kd = np.empty(dn.shape, dtype=np.int32)
    for a in range(0, len(idx), chunk):
        i = idx[a:a + chunk] + 1
        hit = vh[i][:, :, None] >= up[a:a + chunk][:, None, :]
        ku[a:a + chunk] = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, max_bars + 1)
        hit = vl[i][:, :, None] <= dn[a:a + chunk][:, None, :]
        kd[a:a + chunk] = np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, max_bars + 1)
    return ku, kd


FIELDS = ("sid", "end", "dir", "sl_atr", "rr", "spread_atr", "room", "y", "r", "t0", "t1", "cost",
          "iv", "public", "wide", "pair")
# compact types: long public history gives millions of rows, and this must fit in laptop memory
DTYPES = {"sid": np.int32, "end": np.int32, "dir": np.int8, "sl_atr": np.float64, "rr": np.float32,
          "spread_atr": np.float32, "room": np.float32, "y": np.int8, "r": np.float32, "t0": np.float64,
          "t1": np.float64, "cost": np.float32, "iv": np.int8, "public": np.bool_, "wide": np.bool_,
          "pair": np.int32}


def series_trades(s, k: int, stride: int, cc: dict, rng: np.random.Generator, first_ok: int,
                  window: int, pair0: int = 0) -> dict | None:
    """Both-side trades for one candle series (s.feats / s.atr must be set). Rows come as a
    block of longs followed by the same candles as shorts; `pair` ties the two sides."""
    n = len(s.c)
    idx = np.arange(first_ok, n - 1, stride)
    if len(idx) == 0:
        return None
    a = s.atr
    ok = (a[idx] > 0) & ~np.isnan(s.feats[idx - window + 1]).any(axis=1)
    idx = idx[ok]
    if len(idx) == 0:
        return None
    m = int(cc["max_bars"])
    room, avg_day = daily_range_stats(s)
    c, atr_i = s.c[idx], a[idx]
    dist = rng.choice(np.array(cc["stop_atr"], dtype=np.float64), len(idx)) * atr_i
    wide = np.zeros(len(idx), bool)
    w = cc["wide"]
    order = market.INTERVALS
    if w["share"] > 0 and order.index(s.interval) >= order.index(w["from_interval"]) and s.interval not in ("1day", "1week"):
        lb = int(w["level_bars"])
        hi, lo = rolling(s.h, lb, np.max)[idx], rolling(s.l, lb, np.min)[idx]
        buf = rng.choice(np.array(w["daily_range"], dtype=np.float64), len(idx)) * avg_day[idx]
        with np.errstate(invalid="ignore"):
            d_wide = np.maximum(c - lo, hi - c) + buf
            want = (rng.random(len(idx)) < w["share"]) & (avg_day[idx] > 0) & np.isfinite(d_wide) \
                & (d_wide <= w["max_daily_ranges"] * avg_day[idx]) & (d_wide >= 0.5 * atr_i)
        dist = np.where(want, d_wide, dist)
        wide = want
    rr = rng.choice(np.array(cc["reward_risk"], dtype=np.float64), len(idx))
    up = np.stack([c + dist, c + rr * dist], axis=1)
    dn = np.stack([c - dist, c - rr * dist], axis=1)
    ku, kd = first_hits(s.h, s.l, idx, up, dn, m)
    left = n - 1 - idx  # candles that exist after the decision candle
    spread_atr = s.spread[idx] / atr_i
    out = {f: [] for f in FIELDS}
    pair = pair0 + np.arange(len(idx))
    sides = ((1, kd[:, 0], ku[:, 1]), (-1, ku[:, 0], kd[:, 1]))
    # a candle is used only when BOTH sides have a known result (a time exit needs max_bars
    # candles after it), so there are always exactly as many longs as shorts
    keep = np.ones(len(idx), bool)
    for _, k_sl, k_tp in sides:
        keep &= (np.minimum(k_sl, k_tp) <= m) | (left >= m)
    for d, k_sl, k_tp in sides:
        win_ = k_tp < k_sl                       # take strictly before the stop
        loss = (k_sl <= k_tp) & (k_sl <= m)      # stop first, or both in one candle
        resolved = win_ | loss
        y = np.where(win_, 1, np.where(loss, 0, -1))
        k_end = np.where(resolved, np.minimum(k_sl, k_tp), m)
        j = np.minimum(idx + k_end, n - 1)
        r = np.where(win_, rr, np.where(loss, -1.0, d * (s.c[j] - c) / dist))
        out["sid"].append(np.full(keep.sum(), k)); out["end"].append(idx[keep])
        out["dir"].append(np.full(keep.sum(), d)); out["sl_atr"].append((dist / atr_i)[keep])
        out["rr"].append(rr[keep]); out["spread_atr"].append(spread_atr[keep]); out["room"].append(room[idx][keep])
        out["y"].append(y[keep]); out["r"].append(r[keep])
        out["t0"].append((s.t[idx] + s.bar_seconds)[keep]); out["t1"].append((s.t[j] + s.bar_seconds)[keep])
        out["cost"].append((s.spread[idx] / dist)[keep])
        out["iv"].append(np.full(keep.sum(), market.INTERVALS.index(s.interval)))
        out["public"].append(np.full(keep.sum(), s.public)); out["wide"].append(wide[keep])
        out["pair"].append(pair[keep])
    return {f: np.concatenate(v).astype(DTYPES[f]) for f, v in out.items()}


def empty() -> dict:
    return {f: np.zeros(0, dtype=DTYPES[f]) for f in FIELDS}


def generate(series_list, cc: dict, first_ok: int, window: int, seed: int = 0) -> dict:
    """Candle trades for every series whose timeframe is in cc["intervals"] (stride per timeframe)."""
    parts, pair0 = [], 0
    for k, s in enumerate(series_list):
        stride = cc["intervals"].get(s.interval)
        if not stride or s.atr is None or (s.public and not cc["on_public"]):
            continue
        # one random stream per series, so adding an instrument does not change the others
        key = sum(ord(ch) * (j + 1) for j, ch in enumerate(s.key)) % (2 ** 31)
        if s.public:
            stride = int(stride) * int(cc["public_stride"])
        part = series_trades(s, k, int(stride), cc, np.random.default_rng([seed, key]), first_ok, window, pair0)
        if part is not None and len(part["y"]):
            parts.append(part)
            pair0 = int(part["pair"].max()) + 1
    if not parts:
        return empty()
    return {f: np.concatenate([p[f] for p in parts]) for f in FIELDS}


def features(C: dict, rows: np.ndarray) -> np.ndarray:
    """Signal-head inputs for candle-trade rows, in the CURRENT SIGNAL_FEATURES layout."""
    names = market.SIGNAL_FEATURES
    f = np.zeros((len(rows), len(names)), dtype=np.float32)
    f[:, names.index("direction")] = C["dir"][rows]
    f[:, names.index("sl_dist_atr")] = C["sl_atr"][rows]
    f[:, names.index("tp1_dist_atr")] = C["sl_atr"][rows] * C["rr"][rows]
    f[:, names.index("reward_risk")] = C["rr"][rows]
    f[:, names.index("spread_atr")] = C["spread_atr"][rows]
    f[:, names.index("day_range_used")] = C["room"][rows]
    f[:, names.index(f"kind_{market.CANDLE_KIND}")] = 1.0
    return f


def expectation(p: np.ndarray, rr: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Expected R of a trade after the spread, from the model's P(take before stop)."""
    return p * rr - (1.0 - p) - cost


def simulate(C: dict, rows: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """The model as its own trader on the decision candles in `rows` (p = its probability for
    each of these rows). On every candle it compares its long and its short (same stop and
    take) and opens the better side when that side's expected R after the spread is at least
    `threshold`. One open trade per instrument. Results are real: take, stop, or the market
    price at the time exit, minus the spread."""
    if len(rows) == 0:
        return {k: np.zeros(0) for k in ("t0", "sid", "dir", "R", "E", "pair", "pref", "pref_t0", "pref_sid")}
    e = expectation(p, C["rr"][rows], C["cost"][rows])
    pair, d = C["pair"][rows], C["dir"][rows]
    order = np.lexsort((d, pair))  # per pair: short (-1) then long (+1)
    pr = pair[order]
    both = np.flatnonzero((pr[:-1] == pr[1:]))  # index of the short row of complete pairs
    i_s, i_l = order[both], order[both + 1]
    side_long = e[i_l] > e[i_s]
    pick = np.where(side_long, i_l, i_s)        # equal expectations -> short row, counted as no preference
    tie = e[i_l] == e[i_s]
    best = e[pick]
    t0 = C["t0"][rows][pick]
    by_time = np.argsort(t0, kind="stable")
    busy: dict[int, float] = {}
    taken = []
    sid = C["sid"][rows]
    t1 = C["t1"][rows]
    for q in by_time:
        if tie[q] or best[q] < threshold:
            continue
        j = pick[q]
        if t0[q] < busy.get(int(sid[j]), -np.inf):
            continue
        busy[int(sid[j])] = float(t1[j])
        taken.append(j)
    taken = np.array(taken, dtype=np.int64)
    return {"t0": C["t0"][rows][taken], "sid": sid[taken], "dir": d[taken],
            "R": (C["r"][rows].astype(np.float64) - C["cost"][rows])[taken], "E": e[taken], "pair": pair[taken],
            # every candle, traded or not: which side the model liked more (+1 long, -1 short, 0 none)
            "pref": np.where(tie, 0, np.where(side_long, 1, -1)), "pref_t0": t0, "pref_sid": sid[pick]}


def choose_threshold(C: dict, rows: np.ndarray, p: np.ndarray, min_trades: int) -> tuple[float, dict]:
    """Threshold on the expected R, chosen on VALIDATION only: the one with the best average
    result among those that still leave at least `min_trades` trades. 0.0 if none does."""
    best_thr, best_r, table = 0.0, -np.inf, {}
    for thr in np.round(np.linspace(0.0, 0.5, 11), 2):
        sim = simulate(C, rows, p, float(thr))
        n = len(sim["R"])
        table[f"{thr:.2f}"] = {"trades": int(n), "mean_R": float(sim["R"].mean()) if n else None}
        if n >= min_trades and sim["R"].mean() > best_r:
            best_thr, best_r = float(thr), float(sim["R"].mean())
    return best_thr, table


def week_regimes(series_list, t_from: float, t_to: float, interval: str, move: float) -> dict:
    """(series index, week) -> "up" / "down" / "flat": where the instrument went that week inside
    [t_from, t_to), in average daily ranges (move = how many of them make an up or a down week).
    A description of the test period, used only to report results by market direction."""
    out = {}
    for k, s in enumerate(series_list):
        if s.public or s.interval != interval:
            continue
        m = (s.t >= t_from) & (s.t < t_to)
        if m.sum() < 2:
            continue
        _, avg = daily_range_stats(s)
        wk = week_of(s.t[m])
        c, av = s.c[m], avg[m]
        for w in np.unique(wk):
            j = np.flatnonzero(wk == w)
            if len(j) < 2 or not av[j[0]] > 0:
                continue
            x = (c[j[-1]] - c[j[0]]) / av[j[0]]
            out[(k, int(w))] = "up" if x > move else ("down" if x < -move else "flat")
    return out


def week_of(t: np.ndarray) -> np.ndarray:
    """Week number with weeks starting on Monday (1970-01-05 was a Monday)."""
    return ((np.asarray(t) - 4 * DAY) // WEEK).astype(np.int64)


def _side_stats(r: np.ndarray, d: np.ndarray) -> dict:
    out = {"trades": int(len(r)), "mean_R": float(r.mean()) if len(r) else None,
           "total_R": float(r.sum()) if len(r) else 0.0,
           "long_share": float((d > 0).mean()) if len(r) else None}
    for name, m in (("long", d > 0), ("short", d < 0)):
        out[name] = {"trades": int(m.sum()), "mean_R": float(r[m].mean()) if m.any() else None,
                     "total_R": float(r[m].sum()) if m.any() else 0.0, "wins": int((r[m] > 0).sum()),
                     "win_share": float((r[m] > 0).mean()) if m.any() else None}
    return out


def _merge_stats(parts: list[dict]) -> dict:
    """Sum of several _side_stats blocks (walk-forward: one block per test week)."""
    n = sum(p["trades"] for p in parts)
    tot = sum(p["total_R"] for p in parts)
    out = {"trades": n, "mean_R": tot / n if n else None, "total_R": tot,
           "long_share": sum(p["long"]["trades"] for p in parts) / n if n else None}
    for name in ("long", "short"):
        k = sum(p[name]["trades"] for p in parts)
        t = sum(p[name]["total_R"] for p in parts)
        w = sum(p[name].get("wins", 0) for p in parts)
        out[name] = {"trades": k, "mean_R": t / k if k else None, "total_R": t, "wins": w,
                     "win_share": w / k if k else None}
    return out


def combine(reports: list[dict]) -> dict:
    """One report from the test reports of several walk-forward weeks (counts and R are summed),
    in the same shape as report(), so the same gate can be applied to all weeks together."""
    out = _merge_stats(reports)
    e = [(r["mean_expected_R"], r["trades"]) for r in reports if r.get("mean_expected_R") is not None]
    out["mean_expected_R"] = sum(a * b for a, b in e) / sum(b for _, b in e) if e and sum(b for _, b in e) else None
    out["by_week_direction"] = {}
    for name in ("up", "down", "flat"):
        parts = [r["by_week_direction"][name] for r in reports]
        st = _merge_stats(parts)
        st["instrument_weeks"] = sum(p["instrument_weeks"] for p in parts)
        st["candles"] = sum(p["candles"] for p in parts)
        liked = sum((p["long_preferred_share"] or 0.0) * p["candles"] for p in parts)
        st["long_preferred_share"] = liked / st["candles"] if st["candles"] else None
        out["by_week_direction"][name] = st
    out["candles"] = sum(r["candles"] for r in reports)
    liked = sum((r["long_preferred_share"] or 0.0) * r["candles"] for r in reports)
    out["long_preferred_share"] = liked / out["candles"] if out["candles"] else None
    return out


def summary_ru(rep: dict, g: dict, title: str) -> str:
    """Short plain-Russian summary of a trader report and its gate (for the laptop text file)."""
    def r(x):
        return "нет данных" if x is None else f"{x:+.2f} R"

    def pct(x):
        return "нет данных" if x is None else f"{100 * x:.0f} %"
    up, down = rep["by_week_direction"]["up"], rep["by_week_direction"]["down"]
    lines = [
        title,
        "Прошлые данные, не прогноз и не гарантия.",
        f"Сделок: {rep['trades']} (лонг {rep['long']['trades']}, шорт {rep['short']['trades']}), "
        f"итог {rep['total_R']:+.1f} R, в среднем {r(rep['mean_R'])} на сделку после спреда.",
        f"Лонги: {r(rep['long']['mean_R'])}, шорты: {r(rep['short']['mean_R'])}. "
        f"Модель ждала в среднем {r(rep.get('mean_expected_R'))}.",
        f"Недели роста ({up['instrument_weeks']}): {up['trades']} сделок, {r(up['mean_R'])}, "
        f"лонг лучше шорта на {pct(up['long_preferred_share'])} свечей.",
        f"Недели падения ({down['instrument_weeks']}): {down['trades']} сделок, {r(down['mean_R'])}, "
        f"лонг лучше шорта на {pct(down['long_preferred_share'])} свечей.",
        "Допуск: ПРОЙДЕН." if g["passed"] else "Допуск: НЕ пройден (" + ", ".join(g["failed"]) + ").",
    ]
    return "\n".join(lines)


def report(sim: dict, regimes: dict) -> dict:
    """Simulation result in total and by market direction of the week (up / down / flat)."""
    out = _side_stats(sim["R"], sim["dir"])
    out["mean_expected_R"] = float(sim["E"].mean()) if len(sim["E"]) else None  # vs mean_R: is it inflated?
    reg = np.array([regimes.get((int(k), int(w)), "flat") for k, w in zip(sim["sid"], week_of(sim["t0"]))], dtype=object) \
        if len(sim["R"]) else np.zeros(0, dtype=object)
    preg = np.array([regimes.get((int(k), int(w)), "flat") for k, w in zip(sim["pref_sid"], week_of(sim["pref_t0"]))],
                    dtype=object) if len(sim.get("pref", [])) else np.zeros(0, dtype=object)
    counts = {name: sum(1 for v in regimes.values() if v == name) for name in ("up", "down", "flat")}
    out["by_week_direction"] = {}
    for name in ("up", "down", "flat"):
        m = reg == name
        st = _side_stats(sim["R"][m], sim["dir"][m]) if len(reg) else _side_stats(np.zeros(0), np.zeros(0))
        st["instrument_weeks"] = counts[name]
        pm = preg == name
        st["candles"] = int(pm.sum())
        # on every candle of such weeks, traded or not: how often the model liked the long more
        st["long_preferred_share"] = float((sim["pref"][pm] > 0).mean()) if pm.any() else None
        out["by_week_direction"][name] = st
    pref = sim.get("pref", np.zeros(0))
    out["candles"] = int(len(pref))
    out["long_preferred_share"] = float((pref > 0).mean()) if len(pref) else None
    return out


def gate(rep: dict, g: dict) -> dict:
    """Release gate for the model as its own trader. All checks are on the TEST period (never
    seen in training, threshold fixed on validation). A model that trades one side only, or
    earns only because the market went one way, does not pass."""
    up, down = rep["by_week_direction"]["up"], rep["by_week_direction"]["down"]
    checks = []

    def add(name, ok, value, need):
        checks.append({"check": name, "ok": bool(ok), "value": value, "need": need})

    add("enough_trades", rep["trades"] >= g["min_trades"], rep["trades"], f">= {g['min_trades']}")
    add("up_and_down_weeks_in_test",
        min(up["instrument_weeks"], down["instrument_weeks"]) >= g["min_regime_weeks"],
        [up["instrument_weeks"], down["instrument_weeks"]], f"each >= {g['min_regime_weeks']}")
    ls = rep["long_share"]
    lo, hi = g["long_share"]
    add("both_sides_traded", ls is not None and lo <= ls <= hi, ls, f"{lo}..{hi}")
    a, b = up["long_preferred_share"], down["long_preferred_share"]
    gap = (a - b) if a is not None and b is not None else None
    add("side_follows_the_market", gap is not None and gap >= g["min_long_share_gap"], gap,
        f"long preferred in up weeks more often than in down weeks by >= {g['min_long_share_gap']}")
    add("positive_after_spread", rep["mean_R"] is not None and rep["mean_R"] > g["min_mean_r"], rep["mean_R"],
        f"> {g['min_mean_r']}")
    for name, st in (("up", up), ("down", down)):
        add(f"not_losing_in_{name}_weeks", st["mean_R"] is not None and st["mean_R"] > g["min_regime_r"],
            st["mean_R"], f"> {g['min_regime_r']}")
    return {"passed": all(c["ok"] for c in checks), "checks": checks,
            "failed": [c["check"] for c in checks if not c["ok"]]}
