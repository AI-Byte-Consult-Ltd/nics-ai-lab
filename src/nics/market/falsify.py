"""Falsification: the lab tries to prove its own confirmed hypotheses wrong (research program, direction 8).

Research only. Nothing here sends a signal or changes the scanner, any model in use or any EA.

discovery.py confirms a hypothesis when it holds on the late part of history after a correction
for the number of hypotheses. That is one test. This module is the independent second opinion:
every confirmed hypothesis is attacked from several sides, with its thresholds frozen, and it
keeps the word "confirmed" only if no attack succeeds.

  permutation   outcomes of the late part are shuffled inside each instrument: how often does
                chance give an effect this large (a p-value that needs no formula);
  one_symbol    at least 40 % of the effect must remain when any single instrument is removed
                (a finding that lives in one instrument is a fact about it, not about the rule);
  periods       the late part is cut into four equal stretches of time: the sign must hold in
                at least three (one lucky stretch is not a finding);
  sides         the sign must not turn over between longs and shorts;
  shuffled_bars the alternative explanation "it is made by the way the rule builds its trade":
                the same rule and the same frozen condition on charts whose bars are put in a
                random order. Such a chart has the same bars and no memory. An effect that is
                still there does not come from market behaviour; it is mechanical;
  lookahead     the state of sampled events is computed again with the future cut off and must
                be identical (a leak of future bars into the condition).

`ledger_fdr` repeats the correction for the number of hypotheses over the WHOLE ledger: every
rule and every timeframe at once, not one set at a time.

Honest limits: instruments move together, so the permutation p-value is optimistic; passing every
check makes a hypothesis harder to doubt, it does not make it a cause or a profit.
"""
from __future__ import annotations

import numpy as np

from nics.market import data as market
from nics.market import discovery as dz

PARAMS = dict(permutations=1000, alpha=0.05, min_side=30, keep_share=0.4, blocks=4, blocks_needed=3, mechanical_share=0.5,
              lookahead_series=3, lookahead_events=40)
CHECKS_RU = {"permutation": "перемешивание исходов", "one_symbol": "исключение одного инструмента",
             "periods": "четыре отрезка времени", "sides": "покупки и продажи отдельно",
             "shuffled_bars": "те же свечи в случайном порядке", "lookahead": "утечка будущего"}


def _effect(r: np.ndarray, m: np.ndarray, min_side: int) -> float | None:
    if m.sum() < min_side or (~m).sum() < min_side:
        return None
    return float(r[m].mean() - r[~m].mean())


def check_permutation(r, m, groups, n: int, seed: int, alpha: float) -> dict:
    real = float(r[m].mean() - r[~m].mean())
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    hits = 0
    for _ in range(n):
        rp = r.copy()
        for ix in idx:
            rp[ix] = r[rng.permutation(ix)]
        hits += abs(rp[m].mean() - rp[~m].mean()) >= abs(real)
    p = (hits + 1) / (n + 1)
    return {"name": "permutation", "passed": bool(p < alpha), "p": round(float(p), 4), "effect": round(real, 4)}


def check_one_symbol(r, m, groups, real: float, keep_share: float, min_side: int) -> dict:
    sign = 1.0 if real >= 0 else -1.0
    worst, who, lost = None, None, []
    for g in np.unique(groups):
        keep = groups != g
        e = _effect(r[keep], m[keep], min_side)
        if e is None:
            continue
        if worst is None or sign * e < sign * worst:
            worst, who = e, str(g)
        if sign * e < keep_share * abs(real):
            lost.append(str(g))
    return {"name": "one_symbol", "passed": bool(worst is not None and not lost),
            "weakest_effect": None if worst is None else round(worst, 4), "without": who, "effect_lost_without": lost[:5]}


def check_periods(r, m, t, sign: float, blocks: int, needed: int, min_side: int) -> dict:
    edges = np.quantile(t, np.linspace(0, 1, blocks + 1))
    effs = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (t >= a) & ((t < b) if b < edges[-1] else (t <= b))
        effs.append(_effect(r[k], m[k], max(5, min_side // blocks)))
    known = [e for e in effs if e is not None]
    same = sum(1 for e in known if sign * e > 0)
    return {"name": "periods", "passed": bool(len(known) >= needed and same >= needed), "same_sign": same,
            "measured": len(known), "effects": [None if e is None else round(e, 4) for e in effs]}


def check_sides(r, m, dirs, sign: float, min_side: int) -> dict:
    out = {}
    for name, d in (("long", 1), ("short", -1)):
        k = dirs == d
        e = _effect(r[k], m[k], min_side)
        out[name] = None if e is None else round(e, 4)
    known = [e for e in out.values() if e is not None]
    return {"name": "sides", "passed": bool(known and all(sign * e > 0 for e in known)), **out}


def shuffle_bars(s: market.Series, rng) -> market.Series:
    """The same bars in a random order: every bar keeps its own shape (gap, high, low, close against
    its open), the chart loses all memory. Times stay as they were."""
    prev = np.concatenate([[s.o[0]], s.c[:-1]])
    gap, up, dn, cl = np.log(s.o / prev), np.log(s.h / s.o), np.log(s.l / s.o), np.log(s.c / s.o)
    k = rng.permutation(len(s.c))
    gap, up, dn, cl = gap[k], up[k], dn[k], cl[k]
    c_prev = float(s.o[0])
    o, h, lo, c = (np.empty(len(k)) for _ in range(4))
    for i in range(len(k)):
        o[i] = c_prev * np.exp(gap[i])
        h[i], lo[i], c[i] = o[i] * np.exp(up[i]), o[i] * np.exp(dn[i]), o[i] * np.exp(cl[i])
        c_prev = c[i]
    return market.Series(s.symbol, s.interval, s.public, s.t.copy(), o, h, lo, c, s.v[k].copy(), s.spread[k].copy())


def check_shuffled_bars(series: list, rule: str, cond: dict, intraday: bool, real: float, share: float, seed: int,
                        min_side: int, events_fn=None) -> dict:
    events_fn = events_fn or dz.events
    rng = np.random.default_rng(seed)
    ev = []
    for s in series:
        ev += events_fn(shuffle_bars(s, rng), rule)
    names = dz.feature_names(intraday)
    if len(ev) < 2 * min_side:
        return {"name": "shuffled_bars", "passed": True, "note": "too few events on shuffled charts", "n": len(ev)}
    X, r, _ = dz.matrix(ev, names)
    m = dz.mask(cond, X, names)
    if m.sum() < min_side or (~m).sum() < min_side:
        return {"name": "shuffled_bars", "passed": True, "note": "the condition is too rare on shuffled charts", "n": len(ev)}
    eff, tt = dz.welch(r[m], r[~m])
    mechanical = bool(eff * real > 0 and abs(eff) >= share * abs(real) and abs(tt) >= 2.0)
    return {"name": "shuffled_bars", "passed": not mechanical, "effect_on_shuffled": round(float(eff), 4),
            "t": round(float(tt), 2), "n": len(ev), "share_of_real": round(float(eff / real), 2) if real else None}


def check_lookahead(series: list, rule: str, cond: dict, n_series: int, n_events: int, seed: int, events_fn=None) -> dict:
    events_fn = events_fn or dz.events
    feats = [p["feature"] for p in cond.get("parts", [cond])]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(series))[:n_series]
    checked = bad = 0
    for j in order:
        s = series[int(j)]
        cut = int(len(s.c) * 0.7)
        if cut < 400:
            continue
        full = {(e["bar"], e["dir"]): e for e in events_fn(s, rule)}
        part = market.Series(s.symbol, s.interval, s.public, s.t[:cut].copy(), s.o[:cut].copy(), s.h[:cut].copy(),
                             s.l[:cut].copy(), s.c[:cut].copy(), s.v[:cut].copy(), s.spread[:cut].copy())
        for e in events_fn(part, rule)[-n_events:]:
            f = full.get((e["bar"], e["dir"]))
            if f is None:
                continue  # the event of the cut chart has no outcome on the full one or the other way round
            checked += 1
            bad += any(abs(e["x"][k] - f["x"][k]) > 1e-9 for k in feats if k in e["x"])
    return {"name": "lookahead", "passed": bad == 0, "events_checked": checked, "differ": int(bad)}


def falsify(h: dict, ev: list[dict], split_t: float, intraday: bool, series: list | None = None,
            P: dict | None = None, seed: int = 0, events_fn=None) -> dict:
    """Attack one confirmed hypothesis. `ev` are the events of its own data set, `split_t` the boundary
    of its late part, `series` the charts behind the events (None: the two chart checks are skipped)."""
    P = {**PARAMS, **(P or {})}
    names = dz.feature_names(intraday)
    ev = sorted(ev, key=lambda e: e["t"])
    X, r, t = dz.matrix(ev, names)
    late = t >= split_t
    m = dz.mask(h["cond"], X, names)[late]
    r, t = r[late], t[late]
    groups = np.array([e["symbol"] for e in ev])[late]
    dirs = np.array([e["dir"] for e in ev])[late]
    if m.sum() < P["min_side"] or (~m).sum() < P["min_side"]:
        return {"survived": False, "failed": ["too_few"], "checks": []}
    real = float(r[m].mean() - r[~m].mean())
    sign = 1.0 if real >= 0 else -1.0
    checks = [check_permutation(r, m, groups, int(P["permutations"]), seed, P["alpha"]),
              check_one_symbol(r, m, groups, real, P["keep_share"], P["min_side"]),
              check_periods(r, m, t, sign, int(P["blocks"]), int(P["blocks_needed"]), P["min_side"]),
              check_sides(r, m, dirs, sign, P["min_side"])]
    if series:
        checks.append(check_shuffled_bars(series, h["rule"], h["cond"], intraday, real, P["mechanical_share"], seed,
                                          P["min_side"], events_fn))
        checks.append(check_lookahead(series, h["rule"], h["cond"], int(P["lookahead_series"]), int(P["lookahead_events"]),
                                      seed, events_fn))
    failed = [c["name"] for c in checks if not c["passed"]]
    return {"survived": not failed, "failed": failed, "checks": checks, "effect_late": round(real, 4)}


def ledger_fdr(rows: list[dict], q: float = 0.10) -> set[str]:
    """Ids of the hypotheses that stay confirmed when the correction for the number of hypotheses is
    made over the whole ledger at once (every picked hypothesis of every rule and timeframe)."""
    picked = [r for r in rows if r.get("p") is not None]
    ok = dz.benjamini_hochberg([float(r["p"]) for r in picked], q) if picked else []
    return {r["id"] for r, k in zip(picked, ok) if k and r.get("verdict") == "confirmed"}
