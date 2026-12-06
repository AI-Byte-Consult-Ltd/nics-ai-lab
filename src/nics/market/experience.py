"""Experience: every real trade as (state, action, what was predicted, what really happened, error).

The memory M of the research program (docs/research_program_2026-12-02.md, stage 1). Until
0.26.0 a trade taught the model one bit: "TP1 before the stop, yes or no". This module keeps
the whole result of every real trade idea we produced or executed:

  action      kind (scanner signal, shadow trade, EA-filled manual signal, own MT5 trade),
              instrument, side, entry, stop, take
  from candles (the same rule for every kind, so kinds are comparable)
              tp1_first       1 take first, 0 stop first, None not resolved in max_bars
              bars_to_result  candles until that
              r_plan          result of the plan in R: +reward/risk or -1, after spread
              mfe_r, mae_r    best move for the trade and worst move against it, in R, until the result
  after the exit (what the plan missed; `after_bars` candles from the result)
              after_best_r    furthest price went in the trade direction, in R from the entry
              after_worst_r   furthest it went against, in R from the entry
              after_close_r   where it closed at the end of that window, in R from the entry
              stopped_then_target   stop first, and then price still reached TP1
              took_then_ran         take first, and then price went on at least one more take distance
              took_then_back        take first, and then price came back through the entry
  recorded by our systems (how it was really closed)
              recorded_r      scanner tracker's realized R / EA and own trades: (close - entry) / risk
              recorded_how    final_result or close_reason
              hit_targets, pnl
  algo accounts (kind "algo_account", from algo_events.csv): every position our EA really opened
              on an algo-trading account, with how it was really closed (take, stop, stop-out, by
              hand) and the real result: recorded_r = result in $ / risk in $ at the open
  people      sent, accepted, declined, expired: what users decided on the delivered signal
              (counts only, no user ids)
  model       p_tp1 scored live in the shadow BEFORE the result was known, its error
              (p - outcome), and the expected R the score implied

Research and reporting only. Nothing here sends a signal or changes the scanner, any model in
use or any EA. Leakage: everything "from candles" and "after the exit" looks forward and is an
OUTCOME, never an input; states come from data.bar_features (bars closed at the trade's time).
"""
from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from nics.market import data as market

PARAMS = dict(after_bars=96, run_extra=1.0)  # 96 x 15 min = one day after the result
GROUPS = {"XAU/USD": "metals", "XAG/USD": "metals", "XAUUSD247": "metals", "COPPER": "metals", "XPD/USD": "metals",
          "XPT/USD": "metals", "UKOUSDft": "oil", "BTC/USD": "crypto", "ETH/USD": "crypto", "SOL/USD": "crypto",
          "US500": "indices", "US100": "indices", "US30": "indices", "GER40": "indices", "JP225": "indices",
          "HK50": "indices"}
FIELDS = ["id", "kind", "symbol", "group", "direction", "t", "entry", "sl", "tp1", "reward_risk", "cost_r",
          "tp1_first", "bars_to_result", "r_plan", "mfe_r", "mae_r",
          "after_best_r", "after_worst_r", "after_close_r", "stopped_then_target", "took_then_ran", "took_then_back",
          "recorded_r", "recorded_how", "hit_targets", "pnl", "delivery_status", "strength",
          "sent", "accepted", "declined", "expired", "p_tp1", "error", "expected_r", "account"]


def group_of(sym: str) -> str:
    return GROUPS.get(sym) or ("forex" if "/" in sym else "stocks")


def _ts(v) -> float | None:
    try:
        return datetime.fromisoformat(str(v).strip().replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def path_outcome(s, k0: int, d: int, entry: float, sl: float, tp: float, max_bars: int, P: dict | None = None,
                 known: tuple | None = None) -> dict:
    """What candles say happened to the plan from bar k0 on, and what price did after the result.
    known = (label, resolving bar) when the caller has already run data.signal_outcome."""
    P = {**PARAMS, **(P or {})}
    risk = abs(entry - sl)
    out = {k: None for k in ("tp1_first", "bars_to_result", "mfe_r", "mae_r", "after_best_r", "after_worst_r",
                             "after_close_r", "stopped_then_target", "took_then_ran", "took_then_back")}
    if not risk > 0 or k0 >= len(s.c):
        return out
    rr = abs(tp - entry) / risk

    def fav(lo, hi):  # furthest move for the trade over bars lo..hi, in R
        return float(((s.h[lo:hi + 1].max() - entry) if d > 0 else (entry - s.l[lo:hi + 1].min())) / risk)

    def adv(lo, hi):  # furthest move against it
        return float(((entry - s.l[lo:hi + 1].min()) if d > 0 else (s.h[lo:hi + 1].max() - entry)) / risk)

    y, k_end = known if known is not None else market.signal_outcome(s, k0, d, sl, tp, max_bars)
    last = k_end if k_end is not None else min(k0 + max_bars, len(s.c)) - 1
    mfe, mae = max(0.0, fav(k0, last)), max(0.0, adv(k0, last))
    out.update(mfe_r=min(mfe, rr) if y == 1 else mfe, mae_r=min(mae, 1.0) if y == 0 else mae)
    if y is None:
        return out
    out.update(tp1_first=int(y), bars_to_result=int(k_end - k0 + 1))
    end = k_end + int(P["after_bars"])
    if end >= len(s.c):  # the day after the result is not over yet
        return out
    best, worst = fav(k_end + 1, end), adv(k_end + 1, end)
    out.update(after_best_r=best, after_worst_r=worst,
               after_close_r=float((s.c[end] - entry) * d / risk),
               stopped_then_target=bool(y == 0 and best >= rr),
               took_then_ran=bool(y == 1 and best >= rr * (1 + P["run_extra"])),
               took_then_back=bool(y == 1 and worst >= 0.0))
    return out


def _recorded(snapshot: Path) -> dict[str, dict]:
    """How our systems recorded each trade's real close, by setup id (as data.load_setups names them)."""
    rec: dict[str, dict] = {}
    for r in market.load_signals(snapshot):
        rec[r.get("id")] = {"recorded_r": market._f(r.get("realized_r")), "recorded_how": r.get("final_result") or r.get("status") or "",
                            "hit_targets": r.get("hit_targets") or "", "pnl": None,
                            "delivery_status": r.get("delivery_status") or "",
                            "strength": (r.get("strategy_mode") or r.get("risk_profile") or "")}
    for r in market._read(snapshot / "swing_shadow.csv"):
        rec[f"shadow-{r['id']}"] = {"recorded_r": market._f(r.get("r_net")), "recorded_how": r.get("status") or "",
                                    "hit_targets": "", "pnl": None}
    for r in market._read(snapshot / "manual_algo.csv"):
        e, sl, cp = market._f(r.get("ea_fill_price")), market._f(r.get("stop_loss")), market._f(r.get("close_price"))
        d = 1 if str(r.get("direction")).upper() in ("LONG", "BUY", "1") else -1
        rr = (cp - e) * d / abs(e - sl) if None not in (e, sl, cp) and e != sl else None
        rec[f"ea-{r['id']}"] = {"recorded_r": rr, "recorded_how": r.get("close_reason") or r.get("status") or "",
                                "hit_targets": "", "pnl": market._f(r.get("pnl_usd"))}
    for path in sorted(snapshot.glob("own_trades_*.csv")):
        for r in market._read(path):
            e, sl, cp = market._f(r.get("open_price")), market._f(r.get("stop_loss")), market._f(r.get("close_price"))
            d = 1 if str(r.get("direction")).upper() in ("LONG", "BUY", "1") else -1
            rr = (cp - e) * d / abs(e - sl) if None not in (e, sl, cp) and e != sl else None
            rec[f"own-{r.get('label')}-{r.get('position_id')}"] = {
                "recorded_r": rr, "recorded_how": "closed", "hit_targets": "", "pnl": market._f(r.get("net") or r.get("profit"))}
    return rec


def _algo_trades(snapshot: Path, known: set[str]) -> tuple[list[dict], dict[str, dict], dict]:
    """Positions the EA opened on our algo-trading accounts, each matched to its close.
    Returns (setups, recorded close by setup id, counts). A close names its position only by
    account, side, lot and the start of the signal id, so the earliest open that fits is taken
    (the same rule as the daily account report)."""
    ev, seen = [], []
    for r in sorted(market._read(snapshot / "algo_events.csv"), key=lambda r: r.get("received_at") or ""):
        t = _ts(r.get("received_at"))
        if t is None:
            continue
        key = (r.get("mt5_login"), r.get("decision"), r.get("signal_id"), r.get("lot"), r.get("entry"))
        if any(k == key and abs(t - t0) < 60 for k, t0 in seen[-50:]):  # the EA sometimes reports twice
            continue
        seen.append((key, t))
        ev.append({**r, "t": t, "lot_f": market._f(r.get("lot")) or 0.0})
    opens = [e for e in ev if e.get("decision") == "LIVE_OPENED"]
    closes = [e for e in ev if str(e.get("decision") or "").startswith("CLOSED_")]
    used: set[int] = set()
    close_of: dict[int, dict] = {}
    for c in closes:
        for n, o in enumerate(opens):
            if (n not in used and o["t"] <= c["t"] and o.get("mt5_login") == c.get("mt5_login")
                    and o.get("direction") == c.get("direction") and abs(o["lot_f"] - c["lot_f"]) < 1e-9
                    and str(o.get("signal_id") or "").startswith(str(c.get("signal_id") or "\0"))):
                used.add(n)
                close_of[n] = c
                break
    setups, rec = [], {}
    counts = {"opens": len(opens), "closes": len(closes), "closes_matched": len(close_of), "bad_levels": 0, "no_candles": 0}
    for n, o in enumerate(opens):
        sym = market.canonical_symbol(o.get("symbol") or "", known)
        entry, sl, tp = market._f(o.get("entry")), market._f(o.get("stop_loss")), market._f(o.get("tp1"))
        d = 1 if str(o.get("direction")).upper() in ("LONG", "BUY", "1") else -1
        if sym is None:
            counts["no_candles"] += 1
            continue
        if None in (entry, sl, tp) or not ((sl < entry < tp) if d > 0 else (tp < entry < sl)):
            counts["bad_levels"] += 1
            continue
        sid = f"algo-{o.get('mt5_login')}-{o.get('id')}"
        setups.append({"id": sid, "kind": "algo_account", "symbol": sym, "direction": d, "t": o["t"],
                       "entry": entry, "sl": sl, "tp1": tp, "account": str(o.get("mt5_login") or "")})
        c, risk = close_of.get(n), market._f(o.get("risk_amount"))
        pnl = market._f(c.get("risk_amount")) if c else None
        rec[sid] = {"recorded_r": pnl / risk if pnl is not None and risk else None,
                    "recorded_how": c.get("decision") if c else "OPEN", "hit_targets": "", "pnl": pnl,
                    "closed_at": c["t"] if c else None}
    return setups, rec, counts


def _decisions(snapshot: Path) -> dict[str, dict]:
    out = {}
    for r in market._read(snapshot / "signal_decisions.csv"):
        out[r.get("signal_id")] = {k: int(market._f(r.get(k)) or 0) for k in ("sent", "accepted", "declined", "expired")}
    return out


def _predictions(path: Path | None) -> dict[str, tuple[float, float]]:
    """signal id -> (p_tp1, scored_at); the first score of a signal wins."""
    out: dict[str, tuple[float, float]] = {}
    if path is None or not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p, at = market._f(r.get("p_tp1")), _ts(r.get("scored_at"))
            if r.get("signal_id") and p is not None and at is not None and r["signal_id"] not in out:
                out[r["signal_id"]] = (p, at)
    return out


def build(snapshot: Path, interval: str = "15min", max_bars: int = 192, predictions: Path | None = None,
          P: dict | None = None) -> tuple[list[dict], dict]:
    """One record per real trade idea in the snapshot. Returns (records, notes)."""
    series = {s.symbol: s for s in market.load_series(snapshot, use_public=False, intervals=[interval])}
    for s in series.values():
        market.bar_features(s)
    setups, skipped = market.load_setups(snapshot, set(series))
    setups, rb = market.rebase_foreign(setups, series)
    for why, n in rb.items():
        if why != "shifted" and n:
            skipped[f"own_trade:{why}"] = skipped.get(f"own_trade:{why}", 0) + n
    recorded, decisions, preds = _recorded(snapshot), _decisions(snapshot), _predictions(predictions)
    algo, algo_rec, algo_counts = _algo_trades(snapshot, set(series))  # report only: never a training setup
    setups = setups + algo
    recorded.update(algo_rec)
    out = []
    for st in setups:
        s = series[st["symbol"]]
        d, entry, sl, tp = st["direction"], st["entry"], st["sl"], st["tp1"]
        risk = abs(entry - sl)
        k0 = int(np.searchsorted(s.t, st["t"], side="left"))
        i = market.last_closed_bar(s, st["t"])
        a = s.atr[i] if 0 <= i < len(s.c) else float("nan")
        cost = float(s.spread[i] / risk) if i >= 0 and risk > 0 else 0.0
        rr = abs(tp - entry) / risk
        rec = {"id": st["id"], "kind": st["kind"], "symbol": st["symbol"], "group": group_of(st["symbol"]),
               "direction": d, "t": st["t"], "entry": entry, "sl": sl, "tp1": tp, "reward_risk": rr, "cost_r": cost,
               "atr_ok": bool(a > 0), "account": st.get("account", "")}
        rec.update(path_outcome(s, k0, d, entry, sl, tp, max_bars, P))
        y = rec["tp1_first"]
        rec["r_plan"] = None if y is None else (rr if y == 1 else -1.0) - cost
        rec.update({"recorded_r": None, "recorded_how": "", "hit_targets": "", "pnl": None, "delivery_status": "", "strength": ""})
        rec.update(recorded.get(st["id"], {}))
        rec.update(decisions.get(st["id"], {"sent": None, "accepted": None, "declined": None, "expired": None}))
        rec.update(p_tp1=None, error=None, expected_r=None)
        if st["id"] in preds and y is not None:
            p, at = preds[st["id"]]
            t_res = s.t[k0 + rec["bars_to_result"] - 1] + s.bar_seconds
            if at < t_res:  # scored before the result was known: a real forecast
                rec.update(p_tp1=p, error=p - y, expected_r=p * rr - (1 - p) - cost)
        out.append(rec)
    notes = {"skipped": skipped, "setups": len(setups), "algo": algo_counts, "has_decisions": bool(decisions), "has_predictions": bool(preds),
             "interval": interval, "max_bars": max_bars}
    return out, notes


def _mean(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return (round(float(np.mean(x)), 4), len(x)) if x else (None, 0)


def _block(rs: list[dict]) -> dict:
    res = [r for r in rs if r["tp1_first"] is not None]
    aft = [r for r in res if r["after_best_r"] is not None]
    stops = [r for r in aft if r["tp1_first"] == 0]
    takes = [r for r in aft if r["tp1_first"] == 1]
    out = {"n": len(rs), "resolved": len(res)}
    if not res:
        return out
    out["tp1_pct"] = round(100 * sum(r["tp1_first"] for r in res) / len(res), 1)
    out["r_plan"], _ = _mean([r["r_plan"] for r in res])
    out["recorded_r"], out["recorded_n"] = _mean([r["recorded_r"] for r in res])
    out["mfe_r"], _ = _mean([r["mfe_r"] for r in res])
    out["mae_r"], _ = _mean([r["mae_r"] for r in res])
    if stops:
        out["stops"] = len(stops)
        out["stopped_then_target_pct"] = round(100 * sum(r["stopped_then_target"] for r in stops) / len(stops), 1)
        out["stops_mfe_before_r"], _ = _mean([r["mfe_r"] for r in stops])
    if takes:
        out["takes"] = len(takes)
        out["took_then_ran_pct"] = round(100 * sum(r["took_then_ran"] for r in takes) / len(takes), 1)
        out["took_then_back_pct"] = round(100 * sum(r["took_then_back"] for r in takes) / len(takes), 1)
    pr = [r for r in res if r["p_tp1"] is not None]
    if pr:
        e = np.array([r["error"] for r in pr])
        out["model"] = {"n": len(pr), "bias": round(float(e.mean()), 4), "brier": round(float((e ** 2).mean()), 4),
                        "base_brier": round(float(np.var([r["tp1_first"] for r in pr])), 4),
                        "expected_r": _mean([r["expected_r"] for r in pr])[0], "got_r": _mean([r["r_plan"] for r in pr])[0]}
    return out


def summarise(recs: list[dict]) -> dict:
    """The nightly experience report: results, what the plan missed, what people chose, where the model errs.
    Positions of the algo accounts are the same scanner ideas executed (per account, per part of the
    take ladder), so they are counted only in their own blocks, never in the totals."""
    ideas = [r for r in recs if r["kind"] != "algo_account"]
    out = {"all": _block(ideas)}
    for key in ("kind", "group", "symbol"):
        src = recs if key == "kind" else ideas
        vals = sorted({r[key] for r in src})
        out[f"by_{key}"] = {v: _block([r for r in src if r[key] == v]) for v in vals}
    out["by_side"] = {name: _block([r for r in ideas if r["direction"] == d]) for name, d in (("long", 1), ("short", -1))}
    sent = [r for r in recs if r.get("sent")]
    if sent:
        out["people"] = {"delivered_signals": len(sent),
                         "accepted_by_someone": _block([r for r in sent if r["accepted"]]),
                         "nobody_accepted": _block([r for r in sent if not r["accepted"]])}
    # our algo-trading accounts: how positions were really closed and what that gave, in R of the open risk;
    # for positions closed by hand, what the untouched plan (first of stop / take) did from the same entry
    algo = [r for r in recs if r["kind"] == "algo_account" and r["recorded_r"] is not None]
    if algo:
        def how(rs):
            m, n = _mean([r["recorded_r"] for r in rs])
            return {"n": n, "recorded_r": m, "total_usd": round(float(sum(r["pnl"] or 0.0 for r in rs)), 2)}
        hand = [r for r in algo if r["recorded_how"] == "CLOSED_OTHER" and r["r_plan"] is not None]
        out["algo"] = {"all": how(algo),
                       "by_close": {h: how([r for r in algo if r["recorded_how"] == h])
                                    for h in sorted({r["recorded_how"] for r in algo})},
                       "by_account": {a: how([r for r in algo if r["account"] == a]) for a in sorted({r["account"] for r in algo})},
                       "by_hand_vs_plan": ({"n": len(hand), "closed_by_hand_r": _mean([r["recorded_r"] for r in hand])[0],
                                            "plan_r": _mean([r["r_plan"] for r in hand])[0]} if hand else None)}
    # tracker against candles: do our recorded results agree with what candles say
    both = [r for r in recs if r["tp1_first"] is not None and r["recorded_r"] is not None and r["kind"].startswith("scanner")]
    if both:
        out["tracker"] = {"n": len(both), "same_sign_pct": round(100 * float(np.mean(
            [(r["recorded_r"] > 0) == (r["tp1_first"] == 1) for r in both])), 1)}
    # where the model was most wrong: the worst-forecast groups first
    wrong = []
    for key in ("kind", "group", "symbol"):
        for v, b in out[f"by_{key}"].items():
            m = b.get("model")
            if m and m["n"] >= 30:
                wrong.append({"where": f"{key}={v}", "n": m["n"], "bias": m["bias"], "brier": m["brier"],
                              "worse_than_no_skill": round(m["brier"] - m["base_brier"], 4)})
    out["model_worst"] = sorted(wrong, key=lambda w: -w["worse_than_no_skill"])[:8]
    return out


def write_csv(recs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
