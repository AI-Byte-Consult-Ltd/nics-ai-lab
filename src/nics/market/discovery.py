"""Hypothesis discovery: the lab asks its own questions about a rule and answers them on data.

Research only. Nothing here sends a signal or changes the scanner, any model in use or any EA.

For one rule (first: a close beyond the 20-bar channel) the engine does the whole research
loop without a person choosing what to look at:

  1. EVENTS    every time the rule fires, both sides, on every instrument;
  2. OUTCOME   what the rule's own trade gave in R (its stop and take, costs, time exit),
               plus how far price went for and against it;
  3. STATE     a description of the market at the close of the event bar, bars <= that bar
               only, oriented by the trade direction (so longs and shorts are one sample);
  4. HYPOTHESES  generated mechanically: "when <state feature> is low / middle / high the rule
               gives a different result", then pairs of the strongest ones;
  5. TEST      a hypothesis is formed on the EARLY part of history only and confirmed on the
               LATE part only, with a correction for the number of hypotheses tried
               (Benjamini-Hochberg) and a sign check on both halves of the late part;
  6. CONTROL   the same search on shuffled outcomes shows how many "confirmations" pure
               chance gives with this many hypotheses on this data;
  7. TRANSFER  a confirmed hypothesis is tested, thresholds frozen, on another timeframe;
  8. MEMORY    every hypothesis, confirmed or not, goes to a ledger, so a negative result is
               kept and nothing is tested twice without knowing it.

Honesty notes:
  - a hypothesis is judged by R of the trades, never by the share of "false" events (that
    share is predictable even on a random walk, see false_breakout.py);
  - a confirmed difference is not yet a profit: the text says separately whether the trades
    inside the condition earn more than zero after costs;
  - events of correlated instruments overlap in time, so the t values are optimistic; the
    shuffle control keeps the instrument structure but not that overlap;
  - a bar touching both stop and take counts as a loss (the lab's rule) and the share of such
    bars is reported.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from nics.market import data as market
from nics.market import methods

PARAMS = dict(cooldown=6, max_bars=48, cost_r=0.03, start=220, min_n=100, t_select=2.0, fdr=0.10,
              top_pairs=6, permutations=200, in_share=0.6)

# name: (Russian description, intraday only)
FEATURES = {
    "adx": ("сила тренда ADX(14)", False),
    "with_rsi": ("RSI(14) по направлению сделки", False),
    "ext_ema20": ("удалённость от EMA20 по направлению сделки, ATR", False),
    "ext_ema50": ("удалённость от EMA50 по направлению сделки, ATR", False),
    "ext_ema200": ("положение относительно EMA200 по направлению сделки, ATR", False),
    "slope_ema20": ("наклон EMA20 по направлению сделки, ATR за 5 свечей", False),
    "macd_with": ("гистограмма MACD по направлению сделки, ATR", False),
    "vol_regime": ("волатильность: ATR к своей медиане за 100 свечей", False),
    "squeeze": ("сжатие перед событием: средний размер 5 свечей к среднему за 20", False),
    "base_width": ("ширина 20-свечного канала перед событием, ATR", False),
    "depth": ("глубина закрытия за границей канала, ATR", False),
    "bar_range": ("размер свечи события, ATR", False),
    "ret_with": ("ход свечи события по направлению сделки, ATR", False),
    "close_pos": ("закрытие у края свечи по направлению (1 = у самого края)", False),
    "room_100": ("расстояние до экстремума 100 свечей по направлению, ATR", False),
    "prior_breaks": ("сколько таких же закрытий за канал было за 20 свечей до события", False),
    "run_len": ("сколько свечей подряд закрылись по направлению перед событием", False),
    "day_room": ("доля среднего дневного диапазона, уже пройденная за день", True),
    "hour": ("час UTC", True),
}
RULES = {
    "breakout20_raw": "закрытие за 20-свечным каналом (без условия по ADX)",
    "method_breakout20": "пробой 20-свечного канала в тренде (ADX > 20)",
    "method_ema_pullback": "откат к EMA20 в тренде",
    "method_level_bounce": "отбой от уровня (два касания)",
    "method_range_both_sides": "торговля в диапазоне, обе стороны",
}
# Conditions written in the rule itself: always tested, so the lab also checks its own rule.
FIXED = {"breakout20_raw": [("adx", 20.0, "собственное условие правила в обучении: ADX > 20")]}
BUCKET_RU = {"low": "низкое", "mid": "среднее", "high": "высокое"}


def series_from_hlc(symbol: str, interval: str, a: np.ndarray, public: bool = True) -> market.Series:
    """A Series from rows (t, high, low, close) when the source has no open and no volume
    (two-year hourly bars). The open is the previous close; volume and spread are zero."""
    c = a[:, 3]
    o = np.concatenate([[c[0]], c[:-1]])
    z = np.zeros(len(c))
    return market.Series(symbol, interval, public, a[:, 0].copy(), o, a[:, 1].copy(), a[:, 2].copy(), c.copy(), z, z.copy())


def to_4h(s: market.Series) -> market.Series:
    """Four-hour bars from hourly ones (blocks of the UTC day; a block with any hour counts)."""
    key = (s.t // 14400).astype(np.int64)
    st = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    en = np.r_[st[1:] - 1, len(key) - 1]
    return market.Series(s.symbol, "4h", s.public, key[st] * 14400.0, s.o[st], np.maximum.reduceat(s.h, st),
                         np.minimum.reduceat(s.l, st), s.c[en], np.add.reduceat(s.v, st), s.spread[en])


def _raw_breakout(s, x, start):
    out = []
    for i in range(start, len(s.c)):
        a = x["a"][i]
        if not (a > 0) or np.isnan(x["hi20"][i]):
            continue
        if s.c[i] > x["hi20"][i]:
            out.append({"direction": 1, "bar": i, "entry": float(s.c[i]), "sl": s.c[i] - 1.5 * a, "tp1": s.c[i] + 2.0 * a})
        elif s.c[i] < x["lo20"][i]:
            out.append({"direction": -1, "bar": i, "entry": float(s.c[i]), "sl": s.c[i] + 1.5 * a, "tp1": s.c[i] - 2.0 * a})
    return out


def outcome(s, i: int, d: int, entry: float, sl: float, tp: float, max_bars: int):
    """The rule's own trade from the close of bar i. Returns None while the result is not known
    yet, else (R before costs, how it ended, best move for it in R, worst move against it in R,
    stop and take in one bar). Stop and take in one bar = stop (the lab's rule)."""
    risk = abs(entry - sl)
    if not risk > 0:
        return None
    end = i + max_bars
    mfe = mae = 0.0
    for k in range(i + 1, min(end, len(s.c) - 1) + 1):
        hit_sl = s.l[k] <= sl if d > 0 else s.h[k] >= sl
        hit_tp = s.h[k] >= tp if d > 0 else s.l[k] <= tp
        fav = (s.h[k] - entry) * d if d > 0 else (entry - s.l[k])
        adv = (entry - s.l[k]) if d > 0 else (s.h[k] - entry)
        mfe, mae = max(mfe, fav / risk), max(mae, adv / risk)
        if hit_sl:
            return -1.0, "stop", min(mfe, abs(tp - entry) / risk), 1.0, bool(hit_tp)
        if hit_tp:
            return abs(tp - entry) / risk, "take", abs(tp - entry) / risk, min(mae, 1.0), False
    if end > len(s.c) - 1:
        return None
    return (s.c[end] - entry) * d / risk, "time", mfe, mae, False


def _col(name: str) -> int:
    return market.BAR_FEATURES_CORE.index(name)


def state(s, x, room, i: int, d: int) -> dict:
    """The market at the close of bar i as the rule's trade sees it. Bars <= i only."""
    f, a = s.feats[i], x["a"][i]
    hi, lo = x["hi20"][i], x["lo20"][i]
    rng = s.h[i] - s.l[i]
    r5, r20 = (s.h[i - 4:i + 1] - s.l[i - 4:i + 1]).mean(), (s.h[i - 19:i + 1] - s.l[i - 19:i + 1]).mean()
    med = np.nanmedian(x["a"][i - 99:i + 1])
    j0 = i - 20
    prior = int(np.sum(s.c[j0:i] > x["hi20"][j0:i])) if d > 0 else int(np.sum(s.c[j0:i] < x["lo20"][j0:i]))
    run = 0
    while run < 20 and (s.c[i - 1 - run] - s.c[i - 2 - run]) * d > 0:
        run += 1
    return {
        "adx": float((f[_col("adx14")] + 1) * 50),
        "with_rsi": float(f[_col("rsi14")] * d),
        "ext_ema20": float(f[_col("ema20_dist_atr")] * d),
        "ext_ema50": float(f[_col("ema50_dist_atr")] * d),
        "ext_ema200": float(f[_col("ema200_dist_atr")] * d),
        "slope_ema20": float(f[_col("ema20_slope_atr")] * d),
        "macd_with": float(f[_col("macd_hist_atr")] * d),
        "vol_regime": float(a / med) if med > 0 else 1.0,
        "squeeze": float(r5 / r20) if r20 > 0 else 1.0,
        "base_width": float((hi - lo) / a),
        "depth": float((s.c[i] - hi) / a if d > 0 else (lo - s.c[i]) / a),
        "bar_range": float(rng / a),
        "ret_with": float(f[_col("ret_atr")] * d),
        "close_pos": float(((s.c[i] - s.l[i]) if d > 0 else (s.h[i] - s.c[i])) / rng) if rng > 0 else 0.5,
        "room_100": float(f[_col("dist_high100_atr")] if d > 0 else f[_col("dist_low100_atr")]),
        "prior_breaks": float(prior),
        "run_len": float(run),
        "day_room": float(room[i]),
        "hour": float((s.t[i] % 86400) // 3600),
    }


def events(s: market.Series, rule: str = "breakout20_raw", P: dict | None = None) -> list[dict]:
    """Every firing of the rule on one series, with state, outcome and time."""
    P = {**PARAMS, **(P or {})}
    if s.feats is None:
        market.bar_features(s)
    x = methods._ctx(s)
    fn = _raw_breakout if rule == "breakout20_raw" else methods.METHODS[rule]
    room = market.day_range_used(s) if s.bar_seconds < 86400 else np.zeros(len(s.c))
    out, last = [], {1: -10**9, -1: -10**9}
    for st in fn(s, x, P["start"]):
        i, d = st["bar"], st["direction"]
        if i - last[d] < P["cooldown"] or np.isnan(s.feats[i]).any():
            continue
        last[d] = i
        res = outcome(s, i, d, st["entry"], st["sl"], st["tp1"], P["max_bars"])
        if res is None:
            continue
        r, how, mfe, mae, both = res
        out.append({"symbol": s.symbol, "interval": s.interval, "t": float(s.t[i] + s.bar_seconds), "dir": d, "bar": i,
                    "r": float(r - P["cost_r"]), "how": how, "mfe": float(mfe), "mae": float(mae), "both": both,
                    "x": state(s, x, room, i, d)})
    return out


def feature_names(intraday: bool) -> list[str]:
    return [k for k, (_, only_intraday) in FEATURES.items() if intraday or not only_intraday]


def matrix(ev: list[dict], names: list[str]):
    X = np.array([[e["x"][k] for k in names] for e in ev], dtype=np.float64).reshape(len(ev), len(names))
    return X, np.array([e["r"] for e in ev]), np.array([e["t"] for e in ev])


def conditions(X: np.ndarray, names: list[str], ins: np.ndarray, rule: str = "") -> list[dict]:
    """Hypotheses as conditions on the state. Thresholds come from the early part only and do not
    look at any outcome. Each condition: {feature, bucket, lo, hi}; lo < value <= hi."""
    out = []
    for j, name in enumerate(names):
        v = X[ins, j]
        if len(v) == 0:
            continue
        q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
        if q1 == q2:  # a feature with few values (counts): below / above the middle
            if v.min() < q1:
                out.append({"feature": name, "bucket": "low", "lo": -math.inf, "hi": float(q1) - 1e-9})
            if v.max() > q1:
                out.append({"feature": name, "bucket": "high", "lo": float(q1), "hi": math.inf})
            continue
        out += [{"feature": name, "bucket": "low", "lo": -math.inf, "hi": float(q1)},
                {"feature": name, "bucket": "mid", "lo": float(q1), "hi": float(q2)},
                {"feature": name, "bucket": "high", "lo": float(q2), "hi": math.inf}]
    for name, thr, why in FIXED.get(rule, []):
        if name in names:
            out.append({"feature": name, "bucket": "high", "lo": thr, "hi": math.inf, "fixed": why})
    return out


def mask(c: dict, X: np.ndarray, names: list[str]) -> np.ndarray:
    m = np.ones(len(X), dtype=bool)
    for part in c.get("parts", [c]):
        v = X[:, names.index(part["feature"])]
        m &= (v > part["lo"]) & (v <= part["hi"])
    return m


def welch(a: np.ndarray, b: np.ndarray):
    """(mean a - mean b, t). t = 0 when either side is too small to say anything."""
    if len(a) < 2 or len(b) < 2:
        return 0.0, 0.0
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    diff = float(a.mean() - b.mean())
    return diff, (diff / se if se > 0 else 0.0)


def p_one_sided(t: float) -> float:
    return 0.5 * math.erfc(t / math.sqrt(2))


def benjamini_hochberg(p: list[float], q: float) -> list[bool]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    passed, k_max = [False] * len(p), 0
    for rank, i in enumerate(order, 1):
        if p[i] <= q * rank / len(p):
            k_max = rank
    for rank, i in enumerate(order, 1):
        passed[i] = rank <= k_max
    return passed


def _side(r: np.ndarray, m: np.ndarray) -> dict:
    diff, t = welch(r[m], r[~m])
    inside = r[m]
    return {"n": int(m.sum()), "effect": round(diff, 4), "t": round(t, 2),
            "mean_r": round(float(inside.mean()), 4) if len(inside) else 0.0,
            "mean_t": round(float(inside.mean() / (inside.std(ddof=1) / math.sqrt(len(inside)))), 2)
            if len(inside) > 1 and inside.std(ddof=1) > 0 else 0.0}


def search(masks: list[np.ndarray], conds: list[dict], r: np.ndarray, t: np.ndarray, ins: np.ndarray, P: dict,
           detail: bool = True) -> list[dict]:
    """Form hypotheses on the early part (ins), confirm on the late part. masks[k] belongs to
    conds[k]. Returns one record per condition (single ones and the pairs built on the way)."""
    oos = ~ins
    t_mid = np.median(t[oos]) if oos.any() else 0.0
    h1, h2 = oos & (t <= t_mid), oos & (t > t_mid)
    rec = []

    def test_in(c, m):
        diff, tt = welch(r[ins & m], r[ins & ~m])
        n = int((ins & m).sum())
        return {"cond": c, "mask": m, "n_in": n, "eff_in": diff, "t_in": tt,
                "picked": bool(c.get("fixed")) or (n >= P["min_n"] and abs(tt) >= P["t_select"])}

    rec = [test_in(c, m) for c, m in zip(conds, masks)]
    best = sorted((x for x in rec if x["picked"] and not x["cond"].get("fixed")), key=lambda x: -abs(x["t_in"]))[: P["top_pairs"]]
    for a in range(len(best)):
        for b in range(a + 1, len(best)):
            ca, cb = best[a]["cond"], best[b]["cond"]
            if ca["feature"] == cb["feature"] or best[a]["eff_in"] * best[b]["eff_in"] <= 0:
                continue
            rec.append(test_in({"parts": [ca, cb]}, best[a]["mask"] & best[b]["mask"]))
    picked = [x for x in rec if x["picked"]]
    ps = []
    for x in picked:
        sign = 1.0 if x["eff_in"] >= 0 else -1.0
        m = x["mask"]
        x["eff_out"], x["t_out"] = welch(r[oos & m], r[oos & ~m])
        x["n_out"] = int((oos & m).sum())
        x["p"] = p_one_sided(sign * x["t_out"]) if x["n_out"] >= P["min_n"] else 1.0
        x["halves"] = bool(sign * welch(r[h1 & m], r[h1 & ~m])[0] > 0 and sign * welch(r[h2 & m], r[h2 & ~m])[0] > 0)
        ps.append(x["p"])
    for x, ok in zip(picked, benjamini_hochberg(ps, P["fdr"]) if ps else []):
        x["confirmed"] = bool(ok and x["halves"] and x["n_out"] >= P["min_n"])
    for x in rec:
        x["verdict"] = ("confirmed" if x.get("confirmed") else "not_confirmed" if x["picked"] else
                        "too_few" if x["n_in"] < P["min_n"] else "no_effect_early")
        if detail:
            x["in"], x["out"] = _side(r[ins], x["mask"][ins]), _side(r[oos], x["mask"][oos])
    return rec


def chance_level(masks, conds, r, t, ins, groups: np.ndarray, P: dict, seed: int = 0) -> dict:
    """The same search on outcomes shuffled inside each instrument: how many confirmations
    pure chance gives with this many hypotheses on this data."""
    rng = np.random.default_rng(seed)
    idx = [np.nonzero(groups == g)[0] for g in np.unique(groups)]
    counts = []
    for _ in range(int(P["permutations"])):
        rp = r.copy()
        for ix in idx:
            rp[ix] = r[rng.permutation(ix)]
        counts.append(sum(1 for x in search(masks, conds, rp, t, ins, P, detail=False)
                          if x["verdict"] == "confirmed" and not x["cond"].get("fixed")))
    return {"permutations": len(counts), "mean_confirmed": round(float(np.mean(counts)), 2) if counts else 0.0,
            "max_confirmed": int(max(counts)) if counts else 0, "counts": counts}


LEDGER_KEY_VERSION = 2


def cond_id(rule: str, dataset: str, c: dict) -> str:
    """The same hypothesis keeps its id from night to night: rule, data set (D1 / H1 / H4, without
    the dates in its label) and the named part of the range of each feature (low / mid / high),
    not the numeric thresholds, which move a little whenever a day of data is added."""
    parts = sorted(f"{p['feature']}:{p.get('bucket')}:{'fixed' if p.get('fixed') else ''}" for p in c.get("parts", [c]))
    return hashlib.sha1(f"{rule}|{(dataset.split() or [''])[0]}|{'&'.join(parts)}".encode()).hexdigest()[:12]


def _part_ru(p: dict) -> str:
    name = FEATURES[p["feature"]][0]
    if p.get("fixed"):
        return f"{name} выше {p['lo']:g} ({p['fixed']})"
    if math.isinf(p["lo"]):
        return f"{name} {BUCKET_RU['low']} (до {p['hi']:.2f})"
    if math.isinf(p["hi"]):
        return f"{name} {BUCKET_RU['high']} (выше {p['lo']:.2f})"
    return f"{name} {BUCKET_RU['mid']} ({p['lo']:.2f}…{p['hi']:.2f})"


def statement(c: dict) -> str:
    return " И ".join(_part_ru(p) for p in c.get("parts", [c]))


def study(ev: list[dict], rule: str, dataset: str, intraday: bool, split_t: float | None = None,
          P: dict | None = None, seed: int = 0) -> dict:
    """The whole loop on one set of events. split_t = boundary between the early part (where
    hypotheses are formed) and the late part (where they are confirmed); default by in_share."""
    P = {**PARAMS, **(P or {})}
    names = feature_names(intraday)
    ev = sorted(ev, key=lambda e: e["t"])
    X, r, t = matrix(ev, names)
    if split_t is None:
        split_t = float(np.quantile(t, P["in_share"])) if len(t) else 0.0
    ins = t < split_t
    base = {"n": len(ev), "n_in": int(ins.sum()), "n_out": int((~ins).sum())}
    if base["n_in"] < 3 * P["min_n"] or base["n_out"] < 3 * P["min_n"]:
        return {"rule": rule, "dataset": dataset, "base": base, "hypotheses": [], "names": names, "split_t": split_t,
                "note": "too few events for an early and a late part"}

    def avg(x):
        return {"mean_r": round(float(x.mean()), 4), "t": round(float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))), 2),
                "win_pct": round(float((x > 0).mean() * 100), 1)}

    base.update({"all": avg(r), "in": avg(r[ins]), "out": avg(r[~ins]),
                 "stop_pct": round(100 * sum(e["how"] == "stop" for e in ev) / len(ev), 1),
                 "take_pct": round(100 * sum(e["how"] == "take" for e in ev) / len(ev), 1),
                 "both_in_one_bar_pct": round(100 * sum(e["both"] for e in ev) / len(ev), 2),
                 "symbols": len({e["symbol"] for e in ev})})
    conds = conditions(X, names, ins, rule)
    masks = [mask(c, X, names) for c in conds]
    rec = search(masks, conds, r, t, ins, P)
    groups = np.array([e["symbol"] for e in ev])
    chance = chance_level(masks, conds, r, t, ins, groups, P, seed)
    hyps = []
    for x in rec:
        c = x["cond"]
        h = {"id": cond_id(rule, dataset, c), "rule": rule, "dataset": dataset, "cond": c, "statement": statement(c),
             "verdict": x["verdict"], "fixed": bool(c.get("fixed")), "in": x["in"], "out": x["out"]}
        if x["picked"]:
            h.update(p=round(float(x["p"]), 5), halves=x["halves"])
        hyps.append(h)
    found = sum(1 for h in hyps if h["verdict"] == "confirmed" and not h["fixed"])
    chance["share_with_as_many"] = round(float(np.mean([c >= found for c in chance.pop("counts")])), 3) if found else 1.0
    return {"rule": rule, "dataset": dataset, "base": base, "names": names, "split_t": split_t, "hypotheses": hyps,
            "tested": len(hyps), "picked": sum(1 for x in rec if x["picked"]), "confirmed": found, "chance": chance}


def transfer(hyps: list[dict], ev: list[dict], intraday: bool, P: dict | None = None) -> list[dict]:
    """Confirmed hypotheses of one set tested on another set (another timeframe) with the
    thresholds frozen: no fitting there at all. The state is in ATR units, so it carries over."""
    P = {**PARAMS, **(P or {})}
    names = feature_names(intraday)
    X, r, _ = matrix(ev, names)
    out = []
    for h in hyps:
        parts = h["cond"].get("parts", [h["cond"]])
        if any(p["feature"] not in names for p in parts) or len(ev) == 0:
            continue
        m = mask(h["cond"], X, names)
        s = _side(r, m)
        sign = 1.0 if h["in"]["effect"] >= 0 else -1.0
        s["p"] = round(p_one_sided(sign * s["t"]), 5) if s["n"] >= P["min_n"] else 1.0
        s["holds"] = bool(s["n"] >= P["min_n"] and sign * s["effect"] > 0 and s["p"] < 0.05)
        out.append({"id": h["id"], "statement": h["statement"], "from": h["dataset"], **s})
    return out


def proposals(studies: list[dict], transfers: dict[str, list[dict]]) -> list[str]:
    """The next experiments, derived from the results (not written by hand for one case)."""
    out = []
    for s in studies:
        ds = s["dataset"]
        conf = [h for h in s["hypotheses"] if h["verdict"] == "confirmed" and not h["fixed"]]
        fail = [h for h in s["hypotheses"] if h["verdict"] == "not_confirmed" and not h["fixed"]]
        for h in conf:
            tr = next((x for x in transfers.get(ds, []) if x["id"] == h["id"]), None)
            where = "перенос на другой таймфрейм подтвердился" if tr and tr["holds"] else \
                    "на другом таймфрейме не подтвердилось" if tr else "перенос не проверялся"
            earns = h["out"]["mean_r"] > 0 and h["out"]["mean_t"] >= 2
            scope = "" if tr and tr["holds"] else " только на этом таймфрейме"
            nxt = "проверить как отдельное правило в тени" if earns else "дать модели как входной признак в пробной ночной модели"
            out.append(f"[{ds}] «{h['statement']}»: {where}. Следующий опыт{scope}: считать вперёд на наших свечах "
                       f"брокера с сегодняшнего дня (ничего не подбирая) и {nxt}.")
        if not conf and s["hypotheses"]:
            strong = sorted(fail, key=lambda h: -abs(h["in"]["t"]))[:2]
            for h in strong:
                out.append(f"[{ds}] «{h['statement']}» было сильным в ранней части (t {h['in']['t']:+}) и исчезло в поздней "
                           f"(t {h['out']['t']:+}). Следующий опыт: проверить по периодам, не зависит ли эффект от режима рынка.")
            out.append(f"[{ds}] Ни одно состояние из {len(s['names'])} признаков не меняет результат правила устойчиво. "
                       "Следующий опыт: другая конструкция сделки на тех же событиях (выход по времени, вход против пробоя), "
                       "а не новые фильтры входа.")
    return out
