"""Self-research on a rule: the lab forms hypotheses itself, tests them, keeps every result.

See src/nics/market/discovery.py for the method and the honesty notes. Research only: nothing is
sent to users, the scanner, any model in use or any EA.

  python scripts/discovery_research.py                       (rule breakout20_raw, all sets)
  python scripts/discovery_research.py --rule method_ema_pullback
  python scripts/discovery_research.py --rule all --no-yahoo

Sets (each has an EARLY part where hypotheses are formed and a LATE part where they are judged):
  D1   public daily bars of the latest snapshot in data/market (public_candles.csv);
       early = before --split-year, late = after;
  H1   about two years of public hourly bars for every instrument (same download as the level
       direction research); early = first 60 % of the time, late = the rest;
  H4   the same hourly bars folded into four-hour bars.
A hypothesis confirmed on one set is then tested on the others with its thresholds frozen.

Writes experiments/research/discovery_<rule>_last.json and .txt, updates the ledger
experiments/research/hypothesis_ledger.jsonl (every hypothesis ever tested, with its verdict)
and sends the summary to the private dashboard (--no-push to skip).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nics.market import data as market  # noqa: E402
from nics.market import discovery as dz  # noqa: E402
from nics.market import falsify as fz  # noqa: E402
from nics.telemetry.push import push  # noqa: E402

VERDICT_RU = {"confirmed": "подтвердилась", "not_confirmed": "не подтвердилась на поздней части",
              "no_effect_early": "нет эффекта уже в ранней части", "too_few": "мало случаев"}


def day(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%d.%m.%Y")


def line(h: dict) -> str:
    a, b = h["in"], h["out"]
    return (f"  «{h['statement']}»: раньше {a['effect']:+.2f}R к остальным (t {a['t']:+}, n {a['n']}), "
            f"позже {b['effect']:+.2f}R (t {b['t']:+}, n {b['n']}); сами сделки позже {b['mean_r']:+.3f}R на сделку (t {b['mean_t']:+})")


def russian(rule: str, studies: list[dict], transfers: dict, props: list[str]) -> str:
    L = [f"Самостоятельное исследование правила: {dz.RULES[rule]}.",
         "Проверка на прошлом, не прогноз. Публичная история, не цены нашего брокера. Издержки "
         f"{dz.PARAMS['cost_r']}R на сделку. Гипотеза формируется только на ранней части истории и принимается только "
         "по поздней, с поправкой на число гипотез. Ничего не меняется в торговле."]
    for s in studies:
        b = s["base"]
        if not s["hypotheses"]:
            L.append(f"\n{s['dataset']}: событий {b['n']}, для проверки мало.")
            continue
        L.append(f"\n{s['dataset']}: {b['symbols']} инструментов, событий {b['n']} (раньше {b['n_in']}, позже {b['n_out']}), "
                 f"граница {day(s['split_t'])}. Само правило: {b['all']['mean_r']:+.3f}R на сделку (t {b['all']['t']:+}), "
                 f"стоп {b['stop_pct']} %, тейк {b['take_pct']} %; раньше {b['in']['mean_r']:+.3f}R, позже {b['out']['mean_r']:+.3f}R. "
                 f"Стоп и тейк в одной свече (считается стопом): {b['both_in_one_bar_pct']} %.")
        ch = s["chance"]
        L.append(f"Гипотез составлено {s['tested']}, отобрано по ранней части {s['picked']}, подтвердилось на поздней {s['confirmed']}. "
                 f"Контроль случайности ({ch['permutations']} перемешиваний исходов): случай даёт в среднем {ch['mean_confirmed']} "
                 f"подтверждений, максимум {ch['max_confirmed']}"
                 + (f"; столько же или больше, чем у нас, в {ch['share_with_as_many'] * 100:.0f} % перемешиваний." if s["confirmed"] else "."))
        for h in s["hypotheses"]:
            if h["fixed"]:
                L.append("Собственное условие правила:")
                L.append(line(h) + f". Вывод: {'условие работает' if h['verdict'] == 'confirmed' else 'разницы не видно'}.")
        conf = [h for h in s["hypotheses"] if h["verdict"] == "confirmed" and not h["fixed"]]
        fail = [h for h in s["hypotheses"] if h["verdict"] == "not_confirmed" and not h["fixed"]]
        if conf:
            L.append(f"Подтвердились (из них выдержали попытку опровержения: {s.get('survived', 0)} из {len(conf)}):")
            for h in conf:
                L.append(line(h))
                fa = h.get("falsification")
                if fa:
                    L.append("    попытка опровергнуть: " + ("выдержала все проверки" if fa["survived"] else
                             "НЕ выдержала: " + ", ".join(fz.CHECKS_RU.get(x, x) for x in fa["failed"])))
                tr = [x for x in transfers.get(s["dataset"], {}).get(h["id"], [])]
                for x in tr:
                    L.append(f"    перенос на {x['to']}: {x['effect']:+.2f}R к остальным (t {x['t']:+}, n {x['n']}), "
                             f"{'держится' if x['holds'] else 'не держится'}")
        if fail:
            L.append("Отобраны по ранней части, но не подтвердились (отрицательный результат, сохранён):")
            L += [line(h) for h in sorted(fail, key=lambda h: -abs(h["in"]["t"]))[:8]]
    if props:
        L.append("\nСледующие опыты, которые предлагает сама проверка:")
        L += ["  " + p for p in props]
    return "\n".join(L)


def update_ledger(path: Path, studies: list[dict], version: str) -> int:
    """One line per hypothesis and data set; a rerun replaces the older line of the same id."""
    old = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if row.get("key") == dz.LEDGER_KEY_VERSION:  # ids of older runs changed every day: retested below
                    old[row["id"]] = row
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for s in studies:
        for h in s["hypotheses"]:
            prev = old.get(h["id"]) or {}
            row = {"id": h["id"], "rule": h["rule"], "dataset": h["dataset"], "statement": h["statement"],
                   "verdict": h["verdict"], "in": h["in"], "out": h["out"], "p": h.get("p"),
                   "tested": today, "lab_version": version, "key": dz.LEDGER_KEY_VERSION,
                   "first_tested": prev.get("first_tested") or prev.get("tested") or today,
                   "cond": [{"feature": c["feature"], "bucket": c.get("bucket"), "fixed": bool(c.get("fixed"))}
                            for c in h["cond"].get("parts", [h["cond"]])] if h.get("cond") else None}
            if h.get("falsification"):
                fa = h["falsification"]
                row["falsification"] = {"survived": fa["survived"], "failed": fa["failed"],
                                        "checks": {c["name"]: {k: v for k, v in c.items() if k != "name"} for c in fa["checks"]}}
            if prev and prev.get("verdict") != h["verdict"]:  # the verdict moved since the last run: keep the trace
                row["previous_verdict"], row["verdict_changed"] = prev.get("verdict"), today
            elif prev.get("verdict_changed"):
                row["previous_verdict"], row["verdict_changed"] = prev.get("previous_verdict"), prev["verdict_changed"]
            old[h["id"]] = row
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in old.values()) + "\n", encoding="utf-8")
    return len(old)


def run_rule(rule: str, daily: list, hourly: list, split_t: float, seed: int) -> dict:
    sets, used = [], []
    for name, series, intraday, split in (("D1", daily, False, split_t), ("H1", hourly, True, None),
                                          ("H4", [dz.to_4h(s) for s in hourly], True, None)):
        t0 = time.time()
        ev = []
        for s in series:
            ev += dz.events(s, rule)
        if not ev:
            continue
        label = f"{name} {day(min(e['t'] for e in ev))}–{day(max(e['t'] for e in ev))}"
        st = dz.study(ev, rule, label, intraday, split, seed=seed)
        print(f"  {rule} {label}: events {len(ev)}, confirmed {st.get('confirmed', 0)}, {time.time() - t0:.0f}s", flush=True)
        sets.append((st, ev, intraday))
        used.append((name, series, intraday, split))
    studies = [s for s, _, _ in sets]
    # the second opinion: every confirmed hypothesis is attacked with its thresholds frozen (falsify.py)
    for (st, ev, intraday), (_, series, _, _) in zip(sets, used):
        for h in st["hypotheses"]:
            if h["verdict"] == "confirmed" and not h["fixed"]:
                h["falsification"] = fz.falsify(h, ev, st["split_t"], intraday, series, seed=seed)
        conf = [h for h in st["hypotheses"] if h["verdict"] == "confirmed" and not h["fixed"]]
        st["survived"] = sum(1 for h in conf if h["falsification"]["survived"])
    transfers: dict = {}
    flat: dict = {}
    for st, _, _ in sets:
        conf = [h for h in st["hypotheses"] if h["verdict"] == "confirmed" and not h["fixed"]]
        for other, ev, intraday in sets:
            if other is st or not conf:
                continue
            for x in dz.transfer(conf, ev, intraday):
                x["to"] = other["dataset"]
                transfers.setdefault(st["dataset"], {}).setdefault(x["id"], []).append(x)
                if x["id"] not in flat.setdefault(st["dataset"], {}) or not x["holds"]:
                    flat[st["dataset"]][x["id"]] = x  # one refusal is enough to say "does not carry over"
    props = dz.proposals(studies, {k: list(v.values()) for k, v in flat.items()})
    return {"rule": rule, "studies": studies, "transfers": transfers, "proposals": props,
            "text": russian(rule, studies, transfers, props)}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", default="breakout20_raw", help="one of: " + ", ".join(dz.RULES) + ", all")
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--split-year", type=int, default=2022)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--no-yahoo", action="store_true", help="skip the two-year hourly download (D1 only)")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache" / "public_h1"))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "research"))
    args = ap.parse_args()
    rules = list(dz.RULES) if args.rule == "all" else [args.rule]
    for r in rules:
        if r not in dz.RULES:
            sys.exit(f"unknown rule {r}; known: {', '.join(dz.RULES)}")
    only = {x.strip() for x in args.symbols.split(",") if x.strip()}
    if args.snapshot:
        snap = Path(args.snapshot)
    else:
        snaps = sorted(p for p in (ROOT / "data" / "market").glob("*") if (p / "public_candles.csv").exists())
        snap = snaps[-1] if snaps else None
    daily = []
    if snap is not None:
        daily = [s for s in market.load_series(snap, use_public=True, intervals=["1day"])
                 if s.public and (not only or s.symbol in only) and len(s.c) > 400]
        print(f"snapshot {snap.name}: daily bars for {len(daily)} instruments", flush=True)
    else:
        print("no snapshot with public_candles.csv in data/market: the daily set is skipped "
              "(scripts/fetch_public_history.py --snapshot data/market/<date> makes one)", flush=True)
    hourly = []
    if not args.no_yahoo:
        from level_direction_research import YAHOO, yahoo_h1
        print("two years of public hourly bars for every instrument ...", flush=True)
        for sym in YAHOO:
            if only and sym not in only:
                continue
            try:
                a = yahoo_h1(sym, Path(args.cache))
            except Exception as e:  # one instrument without data must not stop the rest
                print(f"  {sym}: public hourly bars not available ({type(e).__name__})", flush=True)
                continue
            if a is not None and len(a) >= 2500:
                hourly.append(dz.series_from_hlc(sym, "1h", a))
    if not daily and not hourly:
        sys.exit("no data: neither a snapshot with public daily bars nor the hourly download")
    split_t = datetime(args.split_year, 1, 1, tzinfo=timezone.utc).timestamp()
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = []
    for rule in rules:
        res = run_rule(rule, daily, hourly, split_t, args.seed)
        (out / f"discovery_{rule}_last.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        (out / f"discovery_{rule}_last.txt").write_text(res["text"] + "\n", encoding="utf-8")
        n = update_ledger(out / "hypothesis_ledger.jsonl", res["studies"], version)
        print("\n" + res["text"] + f"\n\nКнига гипотез: {n} записей ({out / 'hypothesis_ledger.jsonl'})", flush=True)
        texts.append(res["text"])
        if not args.no_push:
            push("nics-trading", "eval", {"rule": rule, "sets": [{k: s.get(k) for k in ("dataset", "base", "tested", "picked", "confirmed", "chance")}
                                                                  for s in res["studies"]], "proposals": res["proposals"]},
                 text=res["text"], cycle=f"discovery_{rule}")


if __name__ == "__main__":
    main()
