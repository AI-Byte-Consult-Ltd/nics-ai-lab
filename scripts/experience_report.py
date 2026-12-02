"""Nightly experience report: every real trade with its whole result (src/nics/market/experience.py).

For every scanner signal (strong and weak), shadow trade, EA-filled manual signal and own MT5
trade of the snapshot: what candles say happened to the plan, how far price went for and against
it, what price did in the day AFTER the result, how our systems recorded the close, what users
decided on the delivered signal, and what the shadow model had forecast before the result.

  python scripts/experience_report.py --snapshot data/market/<date>

Writes shadow/experience.csv (one line per trade), shadow/experience_last.json and
shadow/experience_last.txt (short Russian summary), prints the summary as JSON on the last line.
Research and reporting only: nothing is sent to users, the scanner, any model in use or any EA.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.common.config import load_config  # noqa: E402
from nics.market import experience as xp  # noqa: E402

KIND_RU = {"scanner_scheduled": "сканер, авто", "scanner_targeted": "сканер, по запросу", "scanner_scalper": "сканер, скальпер",
           "shadow": "теневые стратегии", "algo_account": "счета алготрейдинга", "ea_manual": "ручные через советника", "own_trade": "свои сделки MT5"}
GROUP_RU = {"metals": "металлы", "oil": "нефть", "crypto": "крипто", "indices": "индексы", "forex": "форекс", "stocks": "акции"}
MIN_N = 20  # a group smaller than this is not printed: too few trades to say anything


def _r(v) -> str:
    return "н/д" if v is None else f"{v:+.2f}R"


def _line(name: str, b: dict) -> str:
    s = f"  {name}: {b['resolved']} с итогом, TP1 раньше стопа {b['tp1_pct']:.0f} %, по плану {_r(b['r_plan'])} на сделку"
    if b.get("recorded_n"):
        s += f", записано у нас {_r(b['recorded_r'])} ({b['recorded_n']})"
    return s


def russian(sm: dict, notes: dict, days: tuple[str, str] | None) -> str:
    a = sm["all"]
    L = ["Опыт: каждая реальная сделка с полным результатом."
         + (f" Период {days[0]}–{days[1]}." if days else ""),
         "Это разбор прошлого, не прогноз. Ничего не меняется в торговле."]
    if not a.get("resolved"):
        L.append(f"Сделок с итогом пока нет (всего идей {a['n']}).")
        return "\n".join(L)
    L.append(f"Всего идей {a['n']}, с итогом {a['resolved']}. TP1 раньше стопа {a['tp1_pct']:.0f} %, по плану {_r(a['r_plan'])} на сделку "
             f"после спреда. В среднем цена проходила в нашу сторону {_r(a['mfe_r'])}, против нас {_r(a['mae_r'])}.")
    if a.get("stops"):
        L.append(f"Стопы ({a['stops']}): в {a['stopped_then_target_pct']:.0f} % случаев цена за сутки после стопа всё же дошла до TP1; "
                 f"до стопа цена успевала пройти в нашу сторону в среднем {_r(a['stops_mfe_before_r'])}.")
    if a.get("takes"):
        L.append(f"Тейки ({a['takes']}): в {a['took_then_ran_pct']:.0f} % цена за сутки прошла ещё столько же и больше; "
                 f"в {a['took_then_back_pct']:.0f} % вернулась к входу.")
    for title, key, names in (("По источнику", "by_kind", KIND_RU), ("По рынку", "by_group", GROUP_RU),
                              ("По стороне", "by_side", {"long": "лонг", "short": "шорт"})):
        rows = [(names.get(k, k), b) for k, b in sm[key].items() if b.get("resolved", 0) >= MIN_N]
        if rows:
            L.append(f"{title}:")
            L += [_line(n, b) for n, b in rows]
    p = sm.get("people")
    if p:
        acc, no = p["accepted_by_someone"], p["nobody_accepted"]
        L.append(f"Решения пользователей (доставлено сигналов: {p['delivered_signals']}):")
        for name, b in (("кто-то принял", acc), ("никто не принял", no)):
            L.append(_line(name, b) if b.get("resolved", 0) >= MIN_N else f"  {name}: {b.get('resolved', 0)} с итогом, для вывода мало")
    elif not notes.get("has_decisions"):
        L.append("Решения пользователей: в этой выгрузке их ещё нет.")
    al = sm.get("algo")
    if al:
        how_ru = {"CLOSED_TP": "по тейку", "CLOSED_SL": "по стопу", "CLOSED_SO": "стоп-аут", "CLOSED_OTHER": "вручную"}
        L.append(f"Счета алготрейдинга, реальные закрытия ({al['all']['n']} позиций): в среднем {_r(al['all']['recorded_r'])} "
                 f"от риска на позицию, всего {al['all']['total_usd']:+.2f} $.")
        L += [f"  {how_ru.get(h, h)}: {b['n']}, в среднем {_r(b['recorded_r'])}, всего {b['total_usd']:+.2f} $"
              for h, b in al["by_close"].items()]
        L += [f"  счёт {a}: {b['n']} позиций, в среднем {_r(b['recorded_r'])}, всего {b['total_usd']:+.2f} $"
              for a, b in al["by_account"].items()]
        hv = al.get("by_hand_vs_plan")
        if hv and hv["n"] >= MIN_N:
            L.append(f"  Закрытые вручную ({hv['n']}): получили {_r(hv['closed_by_hand_r'])}; тот же вход без вмешательства "
                     f"(первое из стопа и тейка) дал бы {_r(hv['plan_r'])}.")
    t = sm.get("tracker")
    if t:
        L.append(f"Сверка: наш учёт и свечи сходятся по знаку результата в {t['same_sign_pct']:.0f} % из {t['n']} сигналов сканера.")
    m = a.get("model")
    if m:
        L.append(f"Прогноз модели в тени, сделанный до результата ({m['n']} сигналов): ждала {_r(m['expected_r'])} на сделку, "
                 f"получилось {_r(m['got_r'])}; вероятность TP1 в среднем {'завышала' if m['bias'] > 0 else 'занижала'} на "
                 f"{abs(m['bias']) * 100:.0f} п.п.; ошибка {m['brier']:.3f} против {m['base_brier']:.3f} у прогноза без знаний "
                 f"({'хуже' if m['brier'] > m['base_brier'] else 'лучше'}).")
        if sm.get("model_worst"):
            L.append("Где модель ошибается сильнее всего (это вход для следующих опытов, не запрет на сделки):")
            for w in sm["model_worst"][:5]:
                key, v = w["where"].split("=", 1)
                v = KIND_RU.get(v, GROUP_RU.get(v, v))
                L.append(f"  {v}: {w['n']} прогнозов, смещение {w['bias'] * 100:+.0f} п.п., ошибка на {w['worse_than_no_skill']:+.3f} "
                         f"к прогнозу без знаний")
    else:
        L.append("Прогнозов модели, сделанных до результата, для этих сделок пока нет.")
    return "\n".join(L)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/trading/nano.yaml"))
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", default=None, help="folder for the three files (default: the model's shadow folder)")
    ap.add_argument("--predictions", default=None, help="shadow predictions.csv (default: in the shadow folder)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    shadow = Path(args.out) if args.out else ROOT / cfg.paths.experiments_dir / "shadow"
    shadow.mkdir(parents=True, exist_ok=True)
    preds = Path(args.predictions) if args.predictions else shadow / "predictions.csv"
    recs, notes = xp.build(Path(args.snapshot), interval=cfg.data.signal_interval, max_bars=int(cfg.data.signal_max_bars),
                           predictions=preds)
    xp.write_csv(recs, shadow / "experience.csv")
    sm = xp.summarise(recs)
    days = None
    if recs:
        ts = [r["t"] for r in recs]
        days = tuple(datetime.fromtimestamp(x, timezone.utc).strftime("%d.%m.%Y") for x in (min(ts), max(ts)))
    text = russian(sm, notes, days)
    out = {"note": "Past trades, not a forecast. Outcomes from broker candles; a bar touching both stop and target "
                   "counts as a loss. 'After' = one day of candles after the result.",
           "notes": notes, **sm, "updated_at": datetime.now(timezone.utc).isoformat()}
    (shadow / "experience_last.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (shadow / "experience_last.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(json.dumps({"all": sm["all"], "by_kind": sm["by_kind"], "by_group": sm["by_group"], "by_side": sm["by_side"],
                      "people": sm.get("people"), "algo": sm.get("algo"), "tracker": sm.get("tracker"), "model_worst": sm["model_worst"],
                      "notes": notes}, ensure_ascii=False))


if __name__ == "__main__":
    main()
