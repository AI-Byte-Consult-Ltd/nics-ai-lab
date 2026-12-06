"""NICS Trading self-learning cycle: download -> learn -> compare -> keep the better model.

Run nightly on the laptop (scripts/windows/install_tasks.bat sets that up):
  1. download a fresh snapshot of all our data from Vantage / the scanner
     (+ public D1/W1 history, + our MT5 trades if --mt5-label is given);
  2. re-score the current champion on the NEW data (fair comparison: same split),
     and check its live shadow predictions against outcomes that happened since;
  3. train a challenger warm-started from the champion (and, once a week, one
     from random weights, so the model can also escape its own history);
  4. promote the challenger only if its VALIDATION score on the new data beats the
     champion's by at least self_learning.min_improvement; otherwise the champion
     stays. The test split is never used for this choice (it would stop being an
     honest held-out measurement); it is only reported, next to the forward test of
     live shadow predictions;
  5. log everything, delete old snapshots and old resume checkpoints.

Nothing here trades or sends signals. The champion is used for shadow scoring only
(scripts/score_live.py) until we decide otherwise.

  python scripts/self_learn.py                       (full cycle)
  python scripts/self_learn.py --skip-fetch --snapshot data/market/<date>
  python scripts/self_learn.py --mt5-label prop      (also export trades of the open MT5 terminal)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.common.config import load_config  # noqa: E402


def start_language_night(now: datetime | None = None) -> bool:
    """After the nightly trading cycle the laptop is free: give the rest of the night to NICS Language.

    Runs only at night (a cycle started by hand during the day never starts it) and never
    affects the trading cycle: any failure here is only logged. NICS_LANGUAGE_AUTO=0 turns
    it off, NICS_LANGUAGE_UNTIL changes the stop time (default 08:00 local)."""
    now = now or datetime.now()
    if os.environ.get("NICS_LANGUAGE_AUTO", "1") == "0" or not (3 <= now.hour < 7):
        return False
    try:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "language_auto.py"),
                        "--until", os.environ.get("NICS_LANGUAGE_UNTIL", "08:00")], cwd=ROOT)
    except Exception as e:  # noqa: BLE001
        print(f"language night not started: {e}")
    return True


def pid_alive(pid: int) -> bool:
    """True if a process with this PID is still running (a lock left by a laptop that was
    switched off mid-cycle points to a dead PID and is ignored)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_is_live(lock: Path) -> bool:
    if not lock.exists() or time.time() - lock.stat().st_mtime > 12 * 3600:
        return False
    parts = lock.read_text(encoding="utf-8", errors="ignore").split()
    pid = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else -1
    return pid_alive(pid) if pid > 0 else True


def run(cmd: list[str], log) -> str:
    log(f"$ {' '.join(cmd)}")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ, cwd=ROOT)
    tail = ((p.stdout or "") + (p.stderr or ""))[-4000:]
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{tail}")
    return p.stdout


def forecast_text(t: dict, title: str | None = None) -> str:
    """Short Russian summary of the forecast-head trial for the private dashboard."""
    f = t.get("forecast") or {}
    L = [title or "Пробная модель с прогнозом на 5, 15 и 30 свечей вперёд. Прогноз даётся диапазоном: нижний, средний и "
         "верхний уровень. Проверка на прошлом. В торговле ничего не меняется."]
    if t.get("val_score") is not None:
        cs = t.get("champion_val_score")
        L.append(f"Общая оценка на проверочной части (меньше лучше): пробная {t['val_score']:.4f}"
                 + (f", действующая {cs:.4f}." if cs is not None else ", действующей модели ещё нет."))
    for name, key in (("Свежие недели, все данные", "test"), ("Свежие недели, только свечи нашего брокера", "test_broker_only")):
        hz = (f.get(key) or {}).get("by_horizon") or {}
        if not hz or (key != "test" and hz == ((f.get("test") or {}).get("by_horizon") or {})):
            continue
        want = (f.get(key) or {}).get("band_should_hold", 0.8)
        L.append(f"{name} (в честном диапазоне должно оказываться {want * 100:.0f} % исходов):")
        for h, m in hz.items():
            L.append(f"  через {h} свечей: в диапазон попало {m['in_band'] * 100:.0f} % из {m['n']}; ошибка прогноза "
                     f"{m['pinball']:.3f} против {m['no_knowledge_pinball']:.3f} у прогноза без знаний, "
                     f"{'лучше' if (m['skill'] or 0) > 0 else 'не лучше'} на {abs(m['skill'] or 0) * 100:.1f} %")
    if len(L) <= 2:
        L.append("Для оценки прогноза на свежих неделях данных пока мало.")
    return "\n".join(L)


def outcome_text(t: dict) -> str:
    """Short Russian summary of the outcome-head trial for the private dashboard."""
    names = {"mfe_r": "ход цены в сторону сделки", "mae_r": "ход против сделки", "time_share": "время до результата",
             "after_best_r": "ход за сутки после выхода"}
    L = ["Пробная модель, которая учится на полном результате сделки (не только «тейк раньше стопа»). "
         "Проверка на прошлом, не прогноз. В торговле ничего не меняется."]
    cs = t.get("champion_val_score")
    L.append(f"Общая оценка на проверочной части (меньше лучше): пробная {t['val_score']:.4f}"
             + (f", действующая {cs:.4f}." if cs is not None else ", действующей модели ещё нет."))
    test = (t.get("outcome") or {}).get("test") or {}
    rows = [(names[k], test[k]) for k in names if isinstance(test.get(k), dict) and test[k].get("skill") is not None]
    if rows:
        L.append("Прогноз результата на свежих неделях против прогноза без знаний (одно среднее число на все сделки):")
        for name, m in rows:
            L.append(f"  {name}: ошибка {m['mean_abs_error']:.2f} против {m['no_knowledge_error']:.2f}, "
                     f"{'лучше' if m['skill'] > 0 else 'не лучше'} на {abs(m['skill']) * 100:.0f} % ({m['n']} сделок)")
    else:
        L.append("Для оценки прогноза результата на свежих неделях сделок пока мало.")
    return "\n".join(L)


def gate_verdict(cand: dict, champ_fresh: dict, cand_fresh: dict, now: datetime, days: float, min_n: int,
                 max_days: float) -> tuple[str, str]:
    """Independent test before a candidate replaces the champion (Alexander, 02.12.2026).
    Both frozen models are scored on our own setups that appeared after the candidate was nominated.
    Returns (decision, reason); decision is wait / promote / drop."""
    age = (now - datetime.fromisoformat(cand["nominated_at"])).total_seconds() / 86400
    n = min(int(champ_fresh.get("n") or 0), int(cand_fresh.get("n") or 0))
    if age < days:
        return "wait", f"{age:.1f} of {days:g} days in the shadow, {n} fresh results"
    if n < min_n:
        if age >= max_days:
            return "drop", f"only {n} fresh results in {age:.0f} days (need {min_n})"
        return "wait", f"{n} fresh results, need {min_n}"
    a, b = cand_fresh.get("bce"), champ_fresh.get("bce")
    if a is None or b is None:
        return "wait", "fresh results cannot be scored yet"
    if a < b:
        return "promote", f"fresh data: candidate {a:.4f} vs champion {b:.4f} on {n} results (lower is better)"
    return "drop", f"fresh data: candidate {a:.4f} is not better than champion {b:.4f} on {n} results"


def rollback(base: Path, log) -> None:
    """Put the previous champion back (its release folder is kept under its experiment id)."""
    champ_json = base / "champion.json"
    cur = json.loads(champ_json.read_text()) if champ_json.exists() else None
    prev_id = cur and cur.get("replaced")
    rel = base / str(prev_id) / "release"
    if not prev_id or not (rel / "model.safetensors").exists():
        sys.exit(f"nothing to roll back to: previous champion {prev_id} has no release folder in {base}")
    shutil.rmtree(base / "champion", ignore_errors=True)
    shutil.copytree(rel, base / "champion")
    new = {"experiment_id": prev_id, "release": str(rel), "promoted_at": datetime.now(timezone.utc).isoformat(),
           "rolled_back_from": cur["experiment_id"], "replaced": cur["experiment_id"],
           "last_scratch_at": cur.get("last_scratch_at")}
    champ_json.write_text(json.dumps(new, indent=2))
    with open(base / "champion_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(new) + "\n")
    log(f"ROLLED BACK to {prev_id} (was {cur['experiment_id']})")


def val_quality(m: dict) -> dict:
    """Validation quality measures of a metrics dict (None when a measure is not available)."""
    return {"signal_val_auc": ((m.get("signal") or {}).get("val") or {}).get("auc"),
            "horizon_val_acc": ((m.get("horizon") or {}).get("val") or {}).get("accuracy")}


def quality_drop(challenger: dict, champion: dict, tol: float) -> list[str]:
    """Measures on which the challenger is worse than the champion by more than `tol`."""
    out = []
    for k in ("signal_val_auc", "horizon_val_acc"):
        a, b = challenger.get(k), champion.get(k)
        if a is not None and b is not None and a == a and b == b and a < b - tol:
            out.append(f"{k} {a:.3f} < {b:.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/trading/nano.yaml"))
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--rollback", action="store_true", help="put the previous champion back and exit")
    ap.add_argument("--no-research", action="store_true", help="skip the self-research step of the night (research_night.py)")
    ap.add_argument("--mt5-label", default=None, help="label of the MT5 account open in the terminal")
    ap.add_argument("--from-scratch", action="store_true", help="also train a model from random weights now")
    ap.add_argument("--candles", action="store_true",
                    help="also train the every-candle trader model now (otherwise: first night and scratch nights)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sl = cfg.get("self_learning") or {}
    base = ROOT / cfg.paths.experiments_dir
    base.mkdir(parents=True, exist_ok=True)
    champ_dir, champ_json = base / "champion", base / "champion.json"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lock = base / "self_learn.lock"
    if args.rollback:
        if lock_is_live(lock):
            sys.exit(f"A cycle is running ({lock}); roll back after it ends.")
        rollback(base, print)
        return
    if lock_is_live(lock):
        sys.exit(f"Another cycle is running ({lock}). Delete the file if it is stale.")
    lock.write_text(f"{stamp} {os.getpid()}")
    logf = open(base / "self_learn.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    report = {"cycle": stamp, "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        py = sys.executable
        # 1. data
        snap = Path(args.snapshot) if args.snapshot else ROOT / "data" / "market" / datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if not args.skip_fetch:
            run([py, "scripts/fetch_market_data.py", "--out", str(snap)], log)
            try:
                run([py, "scripts/fetch_public_history.py", "--snapshot", str(snap)], log)
            except RuntimeError as e:
                log(f"public history skipped: {e}")
            dk = cfg.data.get("dukascopy") or {}
            if cfg.data.get("use_public", True) and dk.get("enabled", True):
                try:  # long H1/H4 history; cached, so only the newest months are downloaded again
                    run([py, "scripts/fetch_dukascopy.py", "--snapshot", str(snap),
                         "--from-year", str(dk.get("from_year", 2008))], log)
                except RuntimeError as e:
                    log(f"Dukascopy history skipped: {e}")
        prev = sorted(p for p in (ROOT / "data" / "market").glob("*") if p.is_dir() and p != snap)
        for older in reversed(prev):  # keep our MT5 trades: carry the latest file of each account forward
            for f in older.glob("own_trades_*.csv"):
                if not (snap / f.name).exists():
                    shutil.copy2(f, snap / f.name)
        # broker reports imported by scripts/import_broker_report.py (kept outside snapshots, never deleted)
        for inbox in (ROOT / "data" / "own_trades", base / "own_trades"):
            for f in sorted(inbox.glob("own_trades_*.csv")):
                shutil.copy2(f, snap / f.name)
            if (inbox / "provenance.json").exists():
                shutil.copy2(inbox / "provenance.json", snap / f"own_trades_provenance_{inbox.parent.name}.json")
        if args.mt5_label:
            try:
                run([py, "scripts/fetch_mt5_history.py", "--snapshot", str(snap), "--label", args.mt5_label], log)
            except RuntimeError as e:
                log(f"MT5 export skipped: {e}")
        report["snapshot"] = snap.name

        # 2. champion on the new data + forward check of its live shadow predictions
        champion = json.loads(champ_json.read_text()) if champ_json.exists() else None
        champ_score, champ_val = None, {}
        if champion and (champ_dir / "model.safetensors").exists():
            out = base / f"eval-champion-{stamp}.json"
            try:
                run([py, "scripts/eval_trading.py", "--config", args.config, "--release", str(champ_dir),
                     "--snapshot", str(snap), "--predictions", str(base / "shadow" / "predictions.csv"),
                     "--out", str(out)], log)
                ev = json.loads(out.read_text())
                champ_score = ev["val_score"]
                champ_val = val_quality(ev)
                report["champion"] = {"experiment_id": champion["experiment_id"], "val_score": champ_score,
                                      "test_score": ev["test_score"], **champ_val,
                                      "forward_shadow": ev.get("forward_shadow")}
            except RuntimeError as e:  # e.g. feature schema changed after a code update
                log(f"champion cannot be evaluated on current code, it will be replaced: {e}")
        log(f"champion: {champion and champion.get('experiment_id')} score on new data: {champ_score}")

        # 2b. shadow direction test: scanner direction vs the model's own direction, per day
        try:
            out = run([py, "scripts/direction_report.py", "--config", args.config, "--snapshot", str(snap)], log)
            report["direction_shadow"] = json.loads(out.strip().splitlines()[-1])
        except (RuntimeError, ValueError, IndexError) as e:
            log(f"direction report skipped: {e}")

        # 2c. candidate rules from trading books, measured in shadow (docs/rules_registry.md)
        try:
            out = run([py, "scripts/rules_shadow.py", "--config", args.config, "--snapshot", str(snap)], log)
            report["rules_shadow"] = json.loads(out.strip().splitlines()[-1])
        except (RuntimeError, ValueError, IndexError) as e:
            log(f"rules shadow skipped: {e}")

        # 2d. experience: every real trade with its full result, what price did after the exit,
        # what users chose and where the shadow forecast was wrong (src/nics/market/experience.py)
        try:
            out = run([py, "scripts/experience_report.py", "--config", args.config, "--snapshot", str(snap)], log)
            report["experience"] = json.loads(out.strip().splitlines()[-1])
        except (RuntimeError, ValueError, IndexError) as e:
            log(f"experience report skipped: {e}")

        # 3. challengers
        last_scratch = champion.get("last_scratch_at") if champion else None
        need_scratch = (args.from_scratch or champ_score is None or not last_scratch or
                        datetime.fromisoformat(last_scratch) < datetime.now(timezone.utc)
                        - timedelta(days=int(sl.get("scratch_every_days", 7))))
        plans = []
        if champ_score is not None:
            plans.append(("warm", ["--init-from", str(champ_dir), "--max-steps", str(sl.get("finetune_steps", 1500)),
                                   "--lr-scale", str(sl.get("lr_scale", 0.5))]))
        champ_man = json.loads((champ_dir / "training-manifest.json").read_text(encoding="utf-8")) \
            if champion and (champ_dir / "training-manifest.json").exists() else {}
        champ_has_outcomes = bool(champ_man.get("outcome_head"))
        champ_has_forecast = bool(champ_man.get("forecast_head"))
        if need_scratch:
            plans.append(("scratch", (["--outcomes", "on"] if champ_has_outcomes else [])
                          + (["--forecast", "on"] if champ_has_forecast else [])))
        # daily trend context (trend_context.py, 0.14.0) as a fair trial: a fresh model WITH the six
        # trend features, judged like every challenger (validation score on the same new data).
        # It replaces the champion only if it is better; then the champion keeps the features.
        tc = cfg.get("trend_context") or {}
        trial_file = base / "shadow" / "trend_trial_last.json"
        champ_has_trend = bool(champion) and (champ_dir / "training-manifest.json").exists() and \
            "d1_trend_vote" in json.loads((champ_dir / "training-manifest.json").read_text()).get("bar_features", [])
        if tc.get("trial") and not tc.get("enabled") and not champ_has_trend and (need_scratch or not trial_file.exists()):
            plans.append(("trend", ["--trend-context", "on"]))
        # add-to-winner setups (methods.add_on_winners, discipline research 27.11.2026) as a trial in
        # the same way: a fresh model that also learns from add-on setups, with the champion's trend
        # features, judged on the same validation set (add-ons never enter validation or test).
        ao = cfg.get("add_ons") or {}
        addon_file = base / "shadow" / "add_on_trial_last.json"
        champ_sig = json.loads((champ_dir / "training-manifest.json").read_text()).get("signal_features", []) \
            if champion and (champ_dir / "training-manifest.json").exists() else []
        champ_has_addons = "kind_method_add_on_winner" in champ_sig
        if ao.get("trial") and not ao.get("enabled") and not champ_has_addons and (need_scratch or not addon_file.exists()):
            plans.append(("addons", ["--add-ons", "on", "--trend-context", "on" if champ_has_trend else "off"]))
        # the whole result of a trade as a learning target (research program stage 1b, 0.28.0), a trial
        # in the same way: a fresh model with the outcome head and the champion's features, judged by
        # the same validation score (which does not contain the new head's own loss).
        oc = cfg.get("outcomes") or {}
        outcome_file = base / "shadow" / "outcome_trial_last.json"
        if oc.get("trial") and not oc.get("enabled") and not champ_has_outcomes and (need_scratch or not outcome_file.exists()):
            plans.append(("outcomes", ["--outcomes", "on", "--trend-context", "on" if champ_has_trend else "off",
                                       "--add-ons", "on" if champ_has_addons else "off"]))
        # forecast with uncertainty (stage 2, 0.29.0), a trial in the same way: a fresh model that also
        # forecasts the move after 5 / 15 / 30 bars as a range, with the champion's other settings.
        fc = cfg.get("forecast") or {}
        forecast_file = base / "shadow" / "forecast_trial_last.json"
        if fc.get("trial") and not fc.get("enabled") and not champ_has_forecast and (need_scratch or not forecast_file.exists()):
            plans.append(("forecast", ["--forecast", "on", "--trend-context", "on" if champ_has_trend else "off",
                                       "--add-ons", "on" if champ_has_addons else "off",
                                       "--outcomes", "on" if champ_has_outcomes else "off"]))
        results = []
        for kind, extra in plans:
            exp = f"self-{stamp}-{kind}"
            outp = run([py, "scripts/train_trading.py", "--config", args.config, "--snapshot", str(snap),
                        "--experiment-id", exp] + extra, log)
            rel = Path(re.findall(r"RELEASE_DIR=(.+)", outp)[-1].strip())
            m = json.loads((rel / "metrics.json").read_text())
            results.append({"kind": kind, "experiment_id": exp, "release": str(rel), "val_score": m["val_score"],
                            "test_score": m["test_score"], **val_quality(m),
                            "signal_test_auc": (m.get("signal") or {}).get("test", {}).get("auc"),
                            "horizon_test_acc": m["horizon"]["test"].get("accuracy"),
                            "horizon_majority": m["horizon"]["test"].get("majority_baseline"),
                            **({"outcome": m["outcome"]} if m.get("outcome") else {}),
                            **({"forecast": m["forecast"]} if m.get("forecast") else {})})
            log(f"challenger {exp}: val_score {m['val_score']:.4f} (test {m['test_score']:.4f}, report only)")
        report["challengers"] = results
        trial = next((r for r in results if r["kind"] == "trend"), None)
        if trial:
            others = [r["val_score"] for r in results if r["kind"] != "trend"]
            report["trend_trial"] = {"val_score": trial["val_score"], "champion_val_score": champ_score,
                                     "best_other_challenger": min(others) if others else None,
                                     "at": datetime.now(timezone.utc).isoformat()}
            trial_file.parent.mkdir(parents=True, exist_ok=True)
            trial_file.write_text(json.dumps(report["trend_trial"], indent=2), encoding="utf-8")
            log(f"trend-context trial: val {trial['val_score']:.4f} vs champion {champ_score} "
                f"and other challengers {others}")
        atrial = next((r for r in results if r["kind"] == "addons"), None)
        if atrial:
            others = [r["val_score"] for r in results if r["kind"] != "addons"]
            report["add_on_trial"] = {"val_score": atrial["val_score"], "champion_val_score": champ_score,
                                      "best_other_challenger": min(others) if others else None,
                                      "signal_val_auc": atrial.get("signal_val_auc"),
                                      "at": datetime.now(timezone.utc).isoformat()}
            addon_file.parent.mkdir(parents=True, exist_ok=True)
            addon_file.write_text(json.dumps(report["add_on_trial"], indent=2), encoding="utf-8")
            log(f"add-on trial: val {atrial['val_score']:.4f} vs champion {champ_score} and other challengers {others}")

        ftrial = next((r for r in results if r["kind"] == "forecast"), None)
        if ftrial:
            others = [r["val_score"] for r in results if r["kind"] != "forecast"]
            report["forecast_trial"] = {"val_score": ftrial["val_score"], "champion_val_score": champ_score,
                                        "best_other_challenger": min(others) if others else None,
                                        "forecast": ftrial.get("forecast"), "at": datetime.now(timezone.utc).isoformat()}
            forecast_file.parent.mkdir(parents=True, exist_ok=True)
            forecast_file.write_text(json.dumps(report["forecast_trial"], indent=2), encoding="utf-8")
            (base / "shadow" / "forecast_trial_last.txt").write_text(forecast_text(report["forecast_trial"]) + "\n",
                                                                     encoding="utf-8")
            log(f"forecast trial: val {ftrial['val_score']:.4f} vs champion {champ_score} and other challengers {others}")
        otrial = next((r for r in results if r["kind"] == "outcomes"), None)
        if otrial:
            others = [r["val_score"] for r in results if r["kind"] != "outcomes"]
            report["outcome_trial"] = {"val_score": otrial["val_score"], "champion_val_score": champ_score,
                                       "best_other_challenger": min(others) if others else None,
                                       "signal_val_auc": otrial.get("signal_val_auc"),
                                       "signal_test_auc": otrial.get("signal_test_auc"),
                                       "outcome": otrial.get("outcome"),
                                       "at": datetime.now(timezone.utc).isoformat()}
            outcome_file.parent.mkdir(parents=True, exist_ok=True)
            outcome_file.write_text(json.dumps(report["outcome_trial"], indent=2), encoding="utf-8")
            (base / "shadow" / "outcome_trial_last.txt").write_text(outcome_text(report["outcome_trial"]) + "\n",
                                                                    encoding="utf-8")
            log(f"outcome trial: val {otrial['val_score']:.4f} vs champion {champ_score} and other challengers {others}")

        # 4. promote
        # The validation score is a loss: it can improve a little while the model separates good
        # setups from bad ones worse (22.11.2026: a challenger won by 0.003 and its signal AUC and
        # horizon accuracy fell). So a challenger must also not be clearly worse than the champion
        # on the two validation quality measures. Validation only; test stays report-only.
        tol = float(sl.get("quality_tolerance", 0.01))
        for r in results:
            r["quality_drop"] = quality_drop(r, champ_val, tol) if champ_score is not None else []
            if r["quality_drop"]:
                log(f"challenger {r['experiment_id']} not eligible: worse than the champion on validation "
                    f"{r['quality_drop']}")
        eligible = [r for r in results if not r["quality_drop"]]
        best = min(eligible, key=lambda r: r["val_score"]) if eligible else None
        margin = float(sl.get("min_improvement", 0.002))
        wins = best is not None and (champ_score is None or best["val_score"] < champ_score - margin)

        def crown(rel: str, exp_id: str, val, test, extra: dict) -> None:
            if champ_dir.exists():
                shutil.rmtree(champ_dir)
            shutil.copytree(rel, champ_dir)
            new = {"experiment_id": exp_id, "release": rel,
                   "promoted_at": datetime.now(timezone.utc).isoformat(), "val_score": val, "test_score": test,
                   "replaced": champion and champion.get("experiment_id"), "replaced_score_on_same_data": champ_score,
                   "snapshot": snap.name,
                   "last_scratch_at": (datetime.now(timezone.utc).isoformat() if need_scratch
                                       else champion.get("last_scratch_at")), **extra}
            champ_json.write_text(json.dumps(new, indent=2))
            with open(base / "champion_history.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(new) + "\n")

        # Independent test before a replacement (Alexander, 02.12.2026): the validation winner only becomes
        # a CANDIDATE. Its weights are frozen; after `days` days both it and the champion are scored on our
        # own setups that appeared after the nomination, and it replaces the champion only if it is better
        # there too. The very first model (no champion to compare with) is taken at once.
        gate = sl.get("promotion_gate") or {}
        gated = bool(gate.get("enabled", True)) and champ_score is not None
        cand_dir, cand_json = base / "candidate", base / "candidate.json"
        cand = json.loads(cand_json.read_text()) if cand_json.exists() and (cand_dir / "model.safetensors").exists() else None
        promote = False
        if cand and gated:
            fresh = {"champion": {}, "candidate": {}}
            age_days = (datetime.now(timezone.utc) - datetime.fromisoformat(cand["nominated_at"])).total_seconds() / 86400
            for who, rel in ((("champion", champ_dir), ("candidate", cand_dir)) if age_days >= float(gate.get("days", 7)) else ()):
                out = base / f"eval-fresh-{who}-{stamp}.json"
                try:
                    run([py, "scripts/eval_trading.py", "--config", args.config, "--release", str(rel), "--snapshot", str(snap),
                         "--fresh-since", cand["nominated_at"], "--out", str(out)], log)
                    fresh[who] = json.loads(out.read_text()).get("fresh") or {}
                except RuntimeError as e:
                    log(f"fresh-data check of the {who} failed: {e}")
                out.unlink(missing_ok=True)
            decision, why = gate_verdict(cand, fresh["champion"], fresh["candidate"], datetime.now(timezone.utc),
                                         float(gate.get("days", 7)), int(gate.get("min_results", 30)),
                                         float(gate.get("max_days", 28)))
            report["candidate"] = {"experiment_id": cand["experiment_id"], "nominated_at": cand["nominated_at"],
                                   "decision": decision, "reason": why, "fresh": fresh}
            log(f"candidate {cand['experiment_id']}: {decision} ({why})")
            if decision != "wait":
                if decision == "promote":
                    crown(cand["release"], cand["experiment_id"], cand.get("val_score"), cand.get("test_score"),
                          {"gate": {"nominated_at": cand["nominated_at"], "reason": why, "fresh": fresh}})
                    promote = True
                    log(f"PROMOTED {cand['experiment_id']} after the independent test")
                with open(base / "candidate_history.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({**cand, "decision": decision, "reason": why, "fresh": fresh,
                                        "decided_at": datetime.now(timezone.utc).isoformat()}) + "\n")
                shutil.rmtree(cand_dir, ignore_errors=True)
                cand_json.unlink(missing_ok=True)
                cand = None
        if wins and not gated:
            crown(best["release"], best["experiment_id"], best["val_score"], best["test_score"], {})
            promote = True
            log(f"PROMOTED {best['experiment_id']} (val {best['val_score']:.4f} vs {champ_score})")
        elif wins and cand is None and not promote:
            shutil.rmtree(cand_dir, ignore_errors=True)
            shutil.copytree(best["release"], cand_dir)
            cand = {"experiment_id": best["experiment_id"], "release": best["release"],
                    "nominated_at": datetime.now(timezone.utc).isoformat(), "val_score": best["val_score"],
                    "test_score": best["test_score"], "champion_val_score": champ_score, "snapshot": snap.name}
            cand_json.write_text(json.dumps(cand, indent=2))
            report["nominated"] = {"experiment_id": cand["experiment_id"], "nominated_at": cand["nominated_at"],
                                   "decision": "nominated", "reason": f"val {best['val_score']:.4f} vs {champ_score:.4f}"}
            log(f"NOMINATED {best['experiment_id']} (val {best['val_score']:.4f} vs {champ_score}): "
                f"replaces the champion only after the independent test")
        elif wins and cand is not None:
            log(f"validation winner {best['experiment_id']} not nominated: candidate {cand['experiment_id']} is still in its test")
        if not promote:
            if champion and need_scratch:
                champion["last_scratch_at"] = datetime.now(timezone.utc).isoformat()
                champ_json.write_text(json.dumps(champion, indent=2))
            log(f"champion kept (val {champ_score}); best challenger {best and best['val_score']}")
        report["promoted"] = bool(promote)
        report["champion_now"] = json.loads(champ_json.read_text())["experiment_id"] if champ_json.exists() else None

        # 4b. the model as its own trader (candle_trades.py, 28.11.2026): one extra fresh model that
        # learns on every candle (long and short, same stop and take), on mirrored charts and on
        # the scanner trades with their outcomes. It never competes for the champion above: it is
        # kept apart as "trader", and only if it passes the gate on the test period. A failure
        # here never fails the cycle.
        ctc = cfg.get("candle_trades") or {}
        candle_file = base / "shadow" / "candle_trader_last.json"
        if ctc.get("trial") and (need_scratch or args.candles or not candle_file.exists()):
            try:
                cmd = [py, "scripts/candle_trader.py", "train", "--config", args.config, "--snapshot", str(snap),
                       "--experiment-id", f"self-{stamp}-candles"]
                log(f"$ {' '.join(cmd)}")
                done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ, cwd=ROOT,
                                      timeout=float(ctc.get("night_timeout_hours", 3)) * 3600)
                if done.returncode != 0:
                    raise RuntimeError(((done.stdout or "") + (done.stderr or ""))[-1500:])
                last = json.loads(candle_file.read_text(encoding="utf-8"))
                test = (last.get("trader") or {}).get("test") or {}
                report["candle_trader"] = {
                    "experiment_id": last.get("experiment_id"), "gate_passed": last["gate"]["passed"],
                    "gate_failed": last["gate"]["failed"], "kept_as_trader": last.get("kept_as_trader"),
                    "test_trades": test.get("trades"), "test_mean_R": test.get("mean_R"),
                    "test_long_share": test.get("long_share"),
                    "test_candle_auc": (last.get("head") or {}).get("test", {}).get("auc")}
                log(f"candle trader: gate {'PASSED' if last['gate']['passed'] else 'not passed ' + str(last['gate']['failed'])}")
            except Exception as e:  # noqa: BLE001 - a trial must never break the nightly cycle
                log(f"candle trader skipped: {str(e)[-1500:]}")

        # 4c. self-research of the night (research program stage 4): hypotheses about every coded rule
        # with the ledger, and market states of the champion. Research only; never fails the cycle.
        if (cfg.get("research_night") or {}).get("enabled", True) and not args.no_research:
            try:
                out = run([py, "scripts/research_night.py", "--config", args.config, "--snapshot", str(snap)], log)
                report["research_night"] = json.loads(out.strip().splitlines()[-1])
            except Exception as e:  # noqa: BLE001
                log(f"research night skipped: {str(e)[-1500:]}")

        # 5. housekeeping: old snapshots, resume checkpoints of experiments that were not promoted
        keep = int(sl.get("keep_snapshots", 3))
        snaps = sorted(p for p in (ROOT / "data" / "market").glob("*") if p.is_dir())
        for old in snaps[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
        champ_now = report["champion_now"]
        for exp in base.glob("self-*"):
            if exp.name != champ_now and (exp / "checkpoints").exists():
                shutil.rmtree(exp / "checkpoints", ignore_errors=True)
    except Exception as e:
        report["error"] = str(e)[-2000:]
        log(f"CYCLE FAILED: {e}")
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        (base / "self_learn_last.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with open(base / "self_learn_history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(report) + "\n")
        # 6. send the short report to Alexander's private dashboard (metrics only, never fails the cycle)
        if os.environ.get("NICS_DASHBOARD_PUSH", "1") != "0":
            try:
                from nics.telemetry.push import push
                push("nics-trading", "self_learn", report, cycle=stamp, log=log)
                # direction summary + candidate-rules summary go in one text block on the desk
                texts = [p.read_text(encoding="utf-8", errors="replace").strip()
                         for p in (base / "shadow" / "direction_last.txt", base / "shadow" / "rules_last.txt",
                                   base / "shadow" / "experience_last.txt",
                                   base / "shadow" / "outcome_trial_last.txt",
                                   base / "shadow" / "forecast_trial_last.txt",
                                   base / "shadow" / "research_last.txt")
                         if p.exists()]
                if texts:
                    push("nics-trading", "direction", report.get("direction_shadow") or {},
                         text="\n\n".join(texts), cycle=stamp, log=log)
                from nics.market.registry import summary as rules_registry
                push("nics-trading", "rules", rules_registry(), cycle=stamp, log=log)  # rules list block
            except Exception as e:  # noqa: BLE001 - the dashboard must never break training
                log(f"dashboard push skipped: {e}")
        lock.unlink(missing_ok=True)
        logf.close()
    print(json.dumps(report, indent=2))
    start_language_night()
    if "error" in report:
        sys.exit(1)


if __name__ == "__main__":
    main()
