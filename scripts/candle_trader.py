"""NICS Trading as its own trader: learn on every candle, check on fresh weeks, gate.

The model learns on every sampled candle of every timeframe (a long and a short with the
same stop and take, src/nics/market/candle_trades.py), on mirrored charts
(src/nics/market/mirror.py) and, as before, on every scanner signal, shadow trade and own
trade with its real outcome. This script trains such a model and judges it as a trader.

  train         one model on the usual time split (train / validation / test = the newest
                part of our broker data). If it passes the gate on the test period it is
                kept as experiments/trading/<model_id>/trader/ (apart from the champion that
                scores scanner signals; that one is not touched).
  walkforward   an honest check on the last N full weeks: for every week a fresh model is
                trained only on what was known before that week (the 2 weeks before it are
                validation) and trades that week. The gate is applied to all weeks together.
                N trainings from scratch: hours on the laptop.

Shadow only. Nothing is sent to users, the scanner, any account or any EA.

  python scripts/candle_trader.py train
  python scripts/candle_trader.py walkforward --weeks 4
  (both take --snapshot data/market/<date>; default is the newest one. --fetch downloads a fresh one first.)
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.common.config import load_config  # noqa: E402
from nics.market import candle_trades as ct  # noqa: E402
from nics.market import data as market  # noqa: E402

WEEK = ct.WEEK


def iso(t: float) -> str:
    return datetime.fromtimestamp(float(t), timezone.utc).isoformat()


def newest_snapshot() -> Path:
    snaps = sorted(p for p in (ROOT / "data" / "market").glob("*") if p.is_dir() and (p / "candles.csv").exists())
    if not snaps:
        sys.exit("No snapshot in data/market/. Run with --fetch (needs NICS_DATA_URL / NICS_DATA_KEY).")
    return snaps[-1]


def fetch(cfg) -> Path:
    snap = ROOT / "data" / "market" / datetime.now(timezone.utc).strftime("%Y-%m-%d")
    py = sys.executable
    subprocess.run([py, "scripts/fetch_market_data.py", "--out", str(snap)], cwd=ROOT, check=True)
    for cmd in (["scripts/fetch_public_history.py", "--snapshot", str(snap)],
                ["scripts/fetch_dukascopy.py", "--snapshot", str(snap), "--from-year",
                 str((cfg.data.get("dukascopy") or {}).get("from_year", 2008))]):
        if subprocess.run([py] + cmd, cwd=ROOT).returncode != 0:
            print(f"skipped: {cmd[0]}")
    return snap


def champion_trend(base: Path) -> str:
    """The trader model uses the same daily trend inputs as the current champion."""
    man = base / "champion" / "training-manifest.json"
    if not man.exists():
        return "config"
    return "on" if "d1_trend_vote" in json.loads(man.read_text(encoding="utf-8")).get("bar_features", []) else "off"


def train_one(args, snap: Path, exp: str, extra: list[str]) -> tuple[Path, dict]:
    cmd = [sys.executable, "scripts/train_trading.py", "--config", args.config, "--snapshot", str(snap),
           "--experiment-id", exp, "--candle-trades", "on", "--trend-context", args.trend_context] + extra
    if args.max_steps:
        cmd += ["--max-steps", str(args.max_steps)]
    if args.no_public:
        cmd += ["--no-public"]
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError((p.stdout + p.stderr)[-3000:])
    rel = Path(re.findall(r"RELEASE_DIR=(.+)", p.stdout)[-1].strip())
    return rel, json.loads((rel / "metrics.json").read_text(encoding="utf-8"))


def cmd_train(args, cfg, base: Path, snap: Path, stamp: str) -> dict:
    rel, m = train_one(args, snap, args.experiment_id or f"trader-{stamp}", [])
    c = m["candle"]
    out = {"kind": "train", "at": datetime.now(timezone.utc).isoformat(), "snapshot": snap.name,
           "experiment_id": rel.parent.name, "release": str(rel), "gate": c["gate"],
           "head": {k: {x: c[k].get(x) for x in ("n", "auc", "base_rate_tp1")} for k in ("val", "test")},
           "trader": c.get("trader"), "trades_in_dataset": c["trades"], "kept_as_trader": False}
    text = "NICS Trading как самостоятельный трейдер: модель не оценена (нет свечей для решения)."
    if "test" in (c.get("trader") or {}):
        text = ct.summary_ru(c["trader"]["test"], c["gate"],
                             f"NICS Trading сам торгует, проверка на свежих данных "
                             f"{c['trader']['test_from'][:10]} .. {c['trader']['test_until'][:10]}")
    if c["gate"]["passed"]:
        trader = base / "trader"
        if trader.exists():
            shutil.rmtree(trader)
        shutil.copytree(rel, trader)
        (base / "trader.json").write_text(json.dumps({k: out[k] for k in ("experiment_id", "at", "snapshot", "gate")},
                                                     indent=2), encoding="utf-8")
        out["kept_as_trader"] = True
        text += "\nМодель сохранена как «трейдер» (только тень, никуда не отправляется)."
    else:
        text += "\nМодель НЕ принята как «трейдер». Прежняя (если была) остаётся."
    out["text"] = text
    return out


def cmd_walkforward(args, cfg, base: Path, snap: Path, stamp: str) -> dict:
    cc = ct.settings(cfg)
    own = [s for s in market.load_series(snap, use_public=False, intervals=[cc["decision_interval"]])]
    if not own:
        sys.exit(f"No broker {cc['decision_interval']} candles in {snap}.")
    t_first, t_last = min(s.t[0] for s in own), max(s.t[-1] for s in own)
    last_monday = float(ct.week_of([t_last])[0] * WEEK + 4 * ct.DAY)  # start of the week of the last candle
    folds = []
    for k in range(args.weeks, 0, -1):
        test_from = last_monday - k * WEEK
        val_from = test_from - args.val_weeks * WEEK
        if val_from - t_first < 4 * WEEK:
            print(f"week from {iso(test_from)[:10]} skipped: less than 4 weeks of our candles before validation")
            continue
        folds.append((val_from, test_from, test_from + WEEK))
    if not folds:
        sys.exit("Not enough broker history for a walk-forward check yet.")
    weeks = []
    for val_from, test_from, test_until in folds:
        rel, m = train_one(args, snap, f"wf-{stamp}-{iso(test_from)[:10]}",
                           ["--val-from", iso(val_from), "--test-from", iso(test_from), "--test-until", iso(test_until)])
        c = m["candle"]
        if "test" not in (c.get("trader") or {}):
            print(f"week from {iso(test_from)[:10]}: no decision candles, skipped")
            continue
        weeks.append({"test_from": iso(test_from), "test_until": iso(test_until),
                      "threshold": c["trader"]["threshold_expected_R_from_val"], "test": c["trader"]["test"],
                      "test_auc": c["test"].get("auc"), "experiment_id": rel.parent.name})
        t = c["trader"]["test"]
        print(f"week {iso(test_from)[:10]}: trades {t['trades']}, mean R {t['mean_R']}, long share {t['long_share']}",
              flush=True)
        shutil.rmtree(rel.parent / "checkpoints", ignore_errors=True)
    if not weeks:
        sys.exit("No week could be evaluated.")
    total = ct.combine([w["test"] for w in weeks])
    gate = ct.gate(total, cc["gate"])
    text = ct.summary_ru(total, gate, f"NICS Trading сам торгует, проверка по неделям: {len(weeks)} нед., "
                                      f"{weeks[0]['test_from'][:10]} .. {weeks[-1]['test_until'][:10]} "
                                      f"(на каждую неделю модель обучена только на данных до неё)")
    for w in weeks:
        t = w["test"]
        mr = "нет сделок" if t["mean_R"] is None else f"{t['total_R']:+.1f} R"
        text += f"\n  неделя с {w['test_from'][:10]}: {t['trades']} сделок, {mr}, лонгов {t['long']['trades']}, шортов {t['short']['trades']}"
    return {"kind": "walkforward", "at": datetime.now(timezone.utc).isoformat(), "snapshot": snap.name,
            "weeks": weeks, "total": total, "gate": gate, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "walkforward"])
    ap.add_argument("--config", default=str(ROOT / "configs/trading/nano.yaml"))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--fetch", action="store_true", help="download a fresh snapshot first")
    ap.add_argument("--weeks", type=int, default=4, help="walkforward: how many last full weeks")
    ap.add_argument("--val-weeks", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-public", action="store_true")
    ap.add_argument("--trend-context", choices=["config", "on", "off", "champion"], default="champion")
    ap.add_argument("--experiment-id", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = ROOT / cfg.paths.experiments_dir
    base.mkdir(parents=True, exist_ok=True)
    if args.trend_context == "champion":
        args.trend_context = champion_trend(base)
    snap = Path(args.snapshot) if args.snapshot else (fetch(cfg) if args.fetch else newest_snapshot())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (cmd_train if args.mode == "train" else cmd_walkforward)(args, cfg, base, snap, stamp)
    shadow = base / "shadow"
    shadow.mkdir(parents=True, exist_ok=True)
    name = "candle_trader" if args.mode == "train" else "candle_walkforward"
    (shadow / f"{name}_last.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (shadow / f"{name}_last.txt").write_text(out["text"] + "\n", encoding="utf-8")
    with open(shadow / f"{name}_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({k: v for k, v in out.items() if k != "weeks"}) + "\n")
    print(out["text"])
    print(f"CANDLE_RESULT={shadow / (name + '_last.json')}")


if __name__ == "__main__":
    main()
