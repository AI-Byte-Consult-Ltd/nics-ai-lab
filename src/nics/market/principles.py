"""Library of general principles (research program, direction 9).

Research only. Nothing here sends a signal or changes the scanner, any model in use or any EA.

The hypothesis ledger holds hundreds of separate observations: "for rule R on timeframe T, when
state feature F is high, the rule's trades do worse". A principle is what several of them say
together: the same dependence on the same feature, found by different rules and on different
timeframes. Observations are merged, not stored as more rules:

  - "F low is better" and "F high is worse" are one statement: the result FALLS as F grows;
  - the two breakout rules are one family (they differ by one condition), so they count once.

Only hypotheses that were confirmed on the late part AND survived the falsification attacks
(falsify.py) count as evidence. Statuses, from weakest to strongest:

  discovered            confirmed somewhere, not yet attacked;
  testing               one piece of evidence (one rule family on one timeframe);
  confirmed_limited     the same dependence in two rule families on one timeframe, or in one
                        family on two timeframes;
  confirmed_independent the same dependence in at least two rule families AND on at least two
                        timeframes, with no surviving evidence for the opposite;
  refuted               it was confirmed, and every confirmation failed the attacks.

Each principle keeps where it holds and where the opposite was found (its limits). A principle is
a statement about the past behaviour of the lab's own rules on the data it was given. It is a
correlation, not a mechanism, and not an instruction to trade: its use is as an input for a
trial model or a subject for a shadow rule.

`chance` says how many principles of each status appear when the surviving confirmations are
handed to random features inside every data set: what the grouping gives without any shared cause.
"""
from __future__ import annotations

import numpy as np

from nics.market import discovery as dz

FAMILY = {"breakout20_raw": "breakout", "method_breakout20": "breakout", "method_ema_pullback": "pullback",
          "method_level_bounce": "level_bounce", "method_range_both_sides": "range"}
FAMILY_RU = {"breakout": "пробой канала", "pullback": "откат к EMA20", "level_bounce": "отбой от уровня",
             "range": "торговля в диапазоне"}
STATUS_RU = {"discovered": "обнаружен", "testing": "проверяется", "confirmed_limited": "подтверждён в ограниченных условиях",
             "confirmed_independent": "подтверждён независимо", "refuted": "опровергнут"}
ORDER = ["confirmed_independent", "confirmed_limited", "testing", "discovered", "refuted"]


def _slope(row: dict):
    """(feature, +1 / -1) when the row is a statement about one feature being low or high:
    +1 = the rule's result grows with the feature. None for middle ranges, pairs and fixed conditions."""
    cond = row.get("cond") or []
    if len(cond) != 1 or cond[0].get("fixed") or cond[0].get("bucket") not in ("low", "high"):
        return None
    eff = (row.get("out") or {}).get("effect")
    if not eff:
        return None
    return cond[0]["feature"], (1 if eff > 0 else -1) * (1 if cond[0]["bucket"] == "high" else -1)


def _scale(row: dict) -> str:
    return (row["dataset"].split() or [""])[0]


def _status(ev: list[dict], opposite: list[dict], raw: list[dict], failed: list[dict]) -> str:
    if not ev:
        return "refuted" if failed and not raw else "discovered"
    fam, sc = {e["family"] for e in ev}, {e["scale"] for e in ev}
    if len(fam) >= 2 and len(sc) >= 2 and not opposite:
        return "confirmed_independent"
    if len(fam) >= 2 or len(sc) >= 2:
        return "confirmed_limited"
    return "testing"


def _collect(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        if r.get("verdict") != "confirmed":
            continue
        k = _slope(r)
        if k is None:
            continue
        fa = r.get("falsification")
        item = {"id": r["id"], "rule": r["rule"], "family": FAMILY.get(r["rule"], r["rule"]), "scale": _scale(r),
                "bucket": r["cond"][0]["bucket"], "effect_late": r["out"]["effect"], "n_late": r["out"].get("n"), "statement": r["statement"]}
        slot = out.setdefault(k, {"survived": [], "failed": [], "raw": []})
        if fa is None:
            slot["raw"].append(item)
        elif fa.get("survived"):
            slot["survived"].append(item)
        else:
            slot["failed"].append({**item, "failed_checks": fa.get("failed", [])})
    return out


def _dedupe(ev: list[dict]) -> list[dict]:
    """One piece of evidence per rule family and timeframe (the strongest), so two rules of one family
    and the low / high halves of one feature do not count twice."""
    best: dict = {}
    for e in ev:
        k = (e["family"], e["scale"])
        if k not in best or abs(e["effect_late"]) > abs(best[k]["effect_late"]):
            best[k] = e
    return sorted(best.values(), key=lambda e: (e["scale"], e["family"]))


def build(rows: list[dict], previous: dict | None = None, today: str = "", permutations: int = 500, seed: int = 0) -> dict:
    """The library from the ledger rows. `previous` = the library of the last run: keeps the day a
    principle was first seen and the day its status last changed."""
    got = _collect(rows)
    prev = {p["key"]: p for p in (previous or {}).get("principles", [])}
    items = []
    for (feat, slope), slot in got.items():
        ev = _dedupe(slot["survived"])
        opp = _dedupe(got.get((feat, -slope), {}).get("survived", []))
        status = _status(ev, opp, slot["raw"], slot["failed"])
        key = f"{feat}:{'up' if slope > 0 else 'down'}"
        name = dz.FEATURES[feat][0] if feat in dz.FEATURES else feat
        was = prev.get(key) or {}
        items.append({
            "key": key, "feature": feat, "slope": slope, "status": status,
            "statement": f"чем выше «{name}», тем {'лучше' if slope > 0 else 'хуже'} результат сделки правила относительно остальных его сделок",
            "holds_in": ev, "opposite_found_in": opp, "failed_attacks": _dedupe(slot["failed"]), "not_attacked": _dedupe(slot["raw"]),
            "families": sorted({e["family"] for e in ev}), "scales": sorted({e["scale"] for e in ev}),
            "first_seen": was.get("first_seen") or today,
            "status_since": was.get("status_since") if was.get("status") == status else today,
            "previous_status": was.get("status") if was and was.get("status") != status else was.get("previous_status")})
    items.sort(key=lambda p: (ORDER.index(p["status"]), -len(p["holds_in"]), p["key"]))
    by = {s: sum(1 for p in items if p["status"] == s) for s in ORDER}
    return {"principles": items, "by_status": by, "chance": chance(rows, permutations, seed), "updated": today,
            "note": "Past behaviour of the lab's own rules. A correlation, not a mechanism and not a trading instruction."}


def chance(rows: list[dict], permutations: int = 500, seed: int = 0) -> dict:
    """The same grouping when the surviving confirmations of every data set are handed to random
    low / high statements of that set (their own effect sign kept): how many principles of the two
    confirmed statuses the grouping gives when no cause is shared between rules and timeframes."""
    rng = np.random.default_rng(seed)
    sets: dict = {}
    for r in rows:
        cond = r.get("cond") or []
        if len(cond) == 1 and not cond[0].get("fixed") and cond[0].get("bucket") in ("low", "high"):
            sets.setdefault((r["rule"], _scale(r)), []).append(r)
    surv = {k: [r for r in v if r.get("verdict") == "confirmed" and (r.get("falsification") or {}).get("survived")]
            for k, v in sets.items()}
    if not any(surv.values()) or permutations <= 0:
        return {"permutations": 0}
    counts = {"confirmed_limited": [], "confirmed_independent": []}
    for _ in range(permutations):
        fake = []
        for k, v in sets.items():
            for src, j in zip(surv[k], rng.choice(len(v), size=len(surv[k]), replace=False)):
                fake.append({**src, "cond": v[int(j)]["cond"]})
        got = _collect(fake)
        c = {"confirmed_limited": 0, "confirmed_independent": 0}
        for (feat, slope), slot in got.items():
            st = _status(_dedupe(slot["survived"]), _dedupe(got.get((feat, -slope), {}).get("survived", [])), [], [])
            if st in c:
                c[st] += 1
        for s in counts:
            counts[s].append(c[s])
    return {"permutations": permutations,
            **{f"mean_{s}": round(float(np.mean(v)), 2) for s, v in counts.items()},
            **{f"max_{s}": int(max(v)) for s, v in counts.items()}}


def russian(lib: dict) -> str:
    L = ["Библиотека общих принципов. Принцип собирается из гипотез, которые подтвердились на поздней истории и выдержали "
         "попытку опровержения, когда одну и ту же зависимость находят разные правила и разные таймфреймы. "
         "Это связь на прошлых данных, не механизм и не указание для торговли."]
    by = lib["by_status"]
    L.append("Сейчас в библиотеке: " + ", ".join(f"{STATUS_RU[s]}: {by[s]}" for s in ORDER if by.get(s)) + "."
             if any(by.values()) else "Принципов пока нет.")
    ch = lib.get("chance") or {}
    if ch.get("permutations"):
        L.append(f"Контроль случайности ({ch['permutations']} перемешиваний): без общей причины группировка сама даёт в среднем "
                 f"{ch['mean_confirmed_independent']} «подтверждённых независимо» и {ch['mean_confirmed_limited']} "
                 f"«подтверждённых в ограниченных условиях».")
    for p in lib["principles"]:
        if p["status"] in ("discovered",) and not p["not_attacked"]:
            continue
        L.append(f"[{STATUS_RU[p['status']]}] {p['statement']}.")
        if p["holds_in"]:
            L.append("    держится: " + "; ".join(
                f"{FAMILY_RU.get(e['family'], e['family'])}, {e['scale']} (при {'низком' if e.get('bucket') == 'low' else 'высоком'} "
                f"значении {e['effect_late']:+.2f}R к остальным, n {e['n_late']})" for e in p["holds_in"]))
        if p["opposite_found_in"]:
            L.append("    обратное найдено: " + "; ".join(f"{FAMILY_RU.get(e['family'], e['family'])}, {e['scale']} "
                                                          f"({e['effect_late']:+.2f}R)" for e in p["opposite_found_in"]))
        if p["failed_attacks"]:
            L.append("    не выдержали опровержения: " + "; ".join(f"{FAMILY_RU.get(e['family'], e['family'])}, {e['scale']}"
                                                                   for e in p["failed_attacks"]))
    return "\n".join(L)
