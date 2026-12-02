"""Nightly self-research (research program, stage 4): the lab questions its own rules every night.

Run by scripts/self_learn.py after the champion is settled; can be run by hand:

  python scripts/research_night.py --snapshot data/market/<date>

Steps (each one may fail without stopping the others):
  1. hypotheses about every coded rule (scripts/discovery_research.py --rule all): formed on early
     history, confirmed only on late history, every verdict kept in the ledger
     experiments/research/hypothesis_ledger.jsonl;
  2. market states: hand-made against the states the champion finds itself
     (scripts/states_research.py);
  3. the summary of the night: what is new in the ledger, what was confirmed and what stopped
     being confirmed, and where the shadow forecasts were most wrong (from the experience report),
     as the questions for the next experiments.

Writes <experiments_dir>/shadow/research_last.txt and .json and prints the summary as JSON on the
last line. Research only: nothing is sent to users, the scanner, any model in use or any EA.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.common.config import load_config  # noqa: E402
from nics.market import discovery as dz  # noqa: E402

VERDICT_RU = {"confirmed": "подтверждена", "not_confirmed": "не подтвердилась на поздней части",
              "no_effect_early": "нет эффекта уже в ранней части", "too_few": "мало случаев"}


def step(cmd: list[str], timeout: float, log: list[str]) -> bool:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT, timeout=timeout)
    except subprocess.TimeoutExpired:
        log.append(f"timeout after {timeout:.0f}s: {' '.join(cmd[1:3])}")
        return False
    if p.returncode != 0:
        log.append(f"failed ({p.returncode}): {' '.join(cmd[1:3])}: {(p.stdout + p.stderr)[-600:]}")
        return False
    return True


def read_ledger(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                if row.get("key") == dz.LEDGER_KEY_VERSION:
                    out[row["id"]] = row
    return out


def ledger_summary(before: dict[str, dict], after: dict[str, dict], today: str) -> dict:
    """What the night changed in the ledger. `before` is the ledger as it was before the run."""
    by = {}
    for r in after.values():
        by[r["verdict"]] = by.get(r["verdict"], 0) + 1
    new = [r for i, r in after.items() if i not in before]
    gained = [r for i, r in after.items() if i in before and r["verdict"] == "confirmed" and before[i]["verdict"] != "confirmed"]
    lost = [r for i, r in after.items() if i in before and before[i]["verdict"] == "confirmed" and r["verdict"] != "confirmed"]
    tested_today = [r for r in after.values() if r.get("tested") == today]

    def brief(r):
        return {"rule": r["rule"], "dataset": (r["dataset"].split() or [""])[0], "statement": r["statement"],
                "effect_late": (r.get("out") or {}).get("effect"), "n_late": (r.get("out") or {}).get("n"),
                "since": r.get("first_tested")}
    confirmed = sorted((r for r in after.values() if r["verdict"] == "confirmed"),
                       key=lambda r: -abs((r.get("out") or {}).get("effect") or 0.0))
    return {"total": len(after), "by_verdict": by, "tested_today": len(tested_today), "new": len(new),
            "newly_confirmed": [brief(r) for r in gained] + [brief(r) for r in new if r["verdict"] == "confirmed" and before],
            "no_longer_confirmed": [brief(r) for r in lost],
            "confirmed": [brief(r) for r in confirmed[:12]], "first_run": not before}


def russian(sm: dict, states_text: str | None, worst: list[dict], log: list[str]) -> str:
    L = ["Самоисследование за ночь. Лаборатория сама проверяет свои правила: гипотеза формируется на ранней истории и "
         "принимается только по поздней. Проверка на прошлом, не прогноз. В торговле ничего не меняется."]
    by = sm["by_verdict"]
    L.append(f"Книга гипотез: {sm['total']} записей, проверено этой ночью {sm['tested_today']}"
             + (f", новых {sm['new']}" if not sm["first_run"] else "") + ". "
             + ", ".join(f"{VERDICT_RU.get(k, k)}: {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1])) + ".")

    def line(r):
        eff = f"{r['effect_late']:+.2f}R к остальным сделкам правила" if r.get("effect_late") is not None else "эффект н/д"
        return f"  [{dz.RULES.get(r['rule'], r['rule'])}, {r['dataset']}] «{r['statement']}»: на поздней части {eff} (n {r.get('n_late')})"
    if sm["newly_confirmed"]:
        L.append("Подтвердились этой ночью впервые:")
        L += [line(r) for r in sm["newly_confirmed"][:8]]
    if sm["no_longer_confirmed"]:
        L.append("Перестали подтверждаться (отрицательный результат, сохранён):")
        L += [line(r) for r in sm["no_longer_confirmed"][:8]]
    if not sm["first_run"] and not sm["newly_confirmed"] and not sm["no_longer_confirmed"]:
        L.append("Изменений в вердиктах за ночь нет.")
    if sm["confirmed"]:
        L.append("Сейчас подтверждены (самые сильные; это входы для модели и темы для теневых правил, не условия для сделок):")
        L += [line(r) for r in sm["confirmed"][:6]]
    if worst:
        L.append("Где прогноз модели в тени ошибался сильнее всего (вопросы для следующих опытов):")
        L += [f"  {w['where']}: {w['n']} прогнозов, смещение {w['bias'] * 100:+.0f} п.п." for w in worst[:5]]
    if states_text:
        L.append("")
        L.append(states_text.strip())
    if log:
        L.append("")
        L.append("Не выполнено этой ночью: " + "; ".join(x.split(":")[0] for x in log))
    return "\n".join(L)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/trading/nano.yaml"))
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--research-dir", default=str(ROOT / "experiments" / "research"))
    ap.add_argument("--no-yahoo", action="store_true", help="daily set only (no hourly download)")
    ap.add_argument("--skip-discovery", action="store_true")
    ap.add_argument("--skip-states", action="store_true")
    ap.add_argument("--release", default=None, help="model for the states step (default: the champion)")
    ap.add_argument("--timeout-hours", type=float, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rc = cfg.get("research_night") or {}
    timeout = float(args.timeout_hours or rc.get("timeout_hours", 2)) * 3600
    shadow = ROOT / cfg.paths.experiments_dir / "shadow"
    shadow.mkdir(parents=True, exist_ok=True)
    rdir = Path(args.research_dir)
    py, log = sys.executable, []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    before = read_ledger(rdir / "hypothesis_ledger.jsonl")
    if not args.skip_discovery:
        cmd = [py, "scripts/discovery_research.py", "--rule", "all", "--snapshot", args.snapshot, "--no-push", "--out", str(rdir)]
        step(cmd + (["--no-yahoo"] if args.no_yahoo else []), timeout, log)
    after = read_ledger(rdir / "hypothesis_ledger.jsonl")
    sm = ledger_summary(before, after, today)

    states_text = None
    if not args.skip_states:
        cmd = [py, "scripts/states_research.py", "--config", args.config, "--snapshot", args.snapshot, "--out", str(rdir)]
        if step(cmd + (["--release", args.release] if args.release else []), timeout, log) and (rdir / "states_last.txt").exists():
            states_text = (rdir / "states_last.txt").read_text(encoding="utf-8")

    worst = []
    xp = shadow / "experience_last.json"
    if xp.exists():
        try:
            worst = json.loads(xp.read_text(encoding="utf-8")).get("model_worst") or []
        except ValueError:
            worst = []
    text = russian(sm, states_text, worst, log)
    out = {"ledger": sm, "model_worst": worst[:5], "not_done": log, "updated_at": datetime.now(timezone.utc).isoformat()}
    (shadow / "research_last.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (shadow / "research_last.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(json.dumps({"ledger": {k: sm[k] for k in ("total", "by_verdict", "tested_today", "new")},
                      "newly_confirmed": len(sm["newly_confirmed"]), "no_longer_confirmed": len(sm["no_longer_confirmed"]),
                      "not_done": [x.split(":")[0] for x in log]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
