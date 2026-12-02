"""Smoke test for the self-learning cycle on SYNTHETIC data (results meaningless).

Runs scripts/self_learn.py twice on a synthetic snapshot: the first run has no
champion (trains from random weights and promotes), the second warm-starts a
challenger from the champion and compares both on the same data. Also checks
the forward report of shadow predictions.

  python tests/test_self_learning.py
"""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from test_trading_pipeline import make_snapshot  # noqa: E402


def check_quality_guard() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from self_learn import quality_drop, val_quality
    champ = {"signal_val_auc": 0.62, "horizon_val_acc": 0.44}
    assert quality_drop({"signal_val_auc": 0.615, "horizon_val_acc": 0.44}, champ, 0.01) == []
    assert len(quality_drop({"signal_val_auc": 0.57, "horizon_val_acc": 0.36}, champ, 0.01)) == 2
    assert quality_drop({"signal_val_auc": None, "horizon_val_acc": 0.5}, champ, 0.01) == []
    assert quality_drop({"signal_val_auc": 0.1}, {}, 0.01) == []  # no champion measures: no veto
    assert val_quality({"signal": {"note": "x"}, "horizon": {"val": {"accuracy": 0.4}}}) == \
        {"signal_val_auc": None, "horizon_val_acc": 0.4}


def check_gate_and_rollback() -> None:
    """The champion is replaced only after the independent test; the previous one can be put back."""
    from datetime import datetime, timedelta, timezone
    from self_learn import gate_verdict, rollback
    now = datetime.now(timezone.utc)
    young = {"nominated_at": (now - timedelta(days=2)).isoformat()}
    old = {"nominated_at": (now - timedelta(days=8)).isoformat()}
    stale = {"nominated_at": (now - timedelta(days=30)).isoformat()}
    good, bad, few = {"n": 80, "bce": 0.60}, {"n": 80, "bce": 0.66}, {"n": 5, "bce": 0.1}
    assert gate_verdict(young, bad, good, now, 7, 30, 28)[0] == "wait"      # better, but too early
    assert gate_verdict(old, bad, good, now, 7, 30, 28)[0] == "promote"
    assert gate_verdict(old, good, bad, now, 7, 30, 28)[0] == "drop"        # worse on fresh data
    assert gate_verdict(old, good, good, now, 7, 30, 28)[0] == "drop"       # equal is not better
    assert gate_verdict(old, bad, few, now, 7, 30, 28)[0] == "wait"         # too few fresh results
    assert gate_verdict(stale, bad, few, now, 7, 30, 28)[0] == "drop"
    assert gate_verdict(old, {}, {}, now, 7, 30, 28)[0] == "wait"
    tmp = Path(tempfile.mkdtemp())
    try:
        for name in ("a", "b"):
            (tmp / name / "release").mkdir(parents=True)
            (tmp / name / "release" / "model.safetensors").write_text(name)
        shutil.copytree(tmp / "b" / "release", tmp / "champion")
        (tmp / "champion.json").write_text(json.dumps({"experiment_id": "b", "replaced": "a"}))
        rollback(tmp, lambda m: None)
        assert (tmp / "champion" / "model.safetensors").read_text() == "a"
        now_c = json.loads((tmp / "champion.json").read_text())
        assert now_c["experiment_id"] == "a" and now_c["rolled_back_from"] == "b"
        assert len((tmp / "champion_history.jsonl").read_text().splitlines()) == 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    check_quality_guard()
    check_gate_and_rollback()
    tmp = Path(tempfile.mkdtemp())
    try:
        snap = tmp / "snap"
        snap.mkdir()
        make_snapshot(snap)
        exp = tmp / "exp"
        text = (ROOT / "configs/trading/nano.yaml").read_text()
        for a, b in (("max_steps: 3000", "max_steps: 40"), ("eval_interval: 100", "eval_interval: 20"),
                     ("finetune_steps: 1500", "finetune_steps: 20"), ("keep_snapshots: 3", "keep_snapshots: 1000"),
                     ("min_signal_samples: 50", "min_signal_samples: 10"),
                     ("min_filtered_trades: 20", "min_filtered_trades: 5"),
                     ("experiments_dir: experiments/trading/nics-trading-nano", f"experiments_dir: {exp}")):
            assert a in text, a
            text = text.replace(a, b)
        cfg = tmp / "c.yaml"
        cfg.write_text(text)
        cmd = [sys.executable, str(ROOT / "scripts/self_learn.py"), "--config", str(cfg),
               "--skip-fetch", "--no-research", "--snapshot", str(snap)]
        subprocess.run(cmd, check=True)
        first = json.loads((exp / "self_learn_last.json").read_text())
        assert first["promoted"] and first["champion_now"], first
        # the outcome-head trial ran, was judged by the same validation score and wrote its summary
        ot = first["outcome_trial"]
        assert ot["val_score"] > 0 and ot["outcome"]["names"], ot
        assert "не прогноз" in (exp / "shadow" / "outcome_trial_last.txt").read_text(encoding="utf-8")
        ft = first["forecast_trial"]
        assert ft["val_score"] > 0 and ft["forecast"]["horizons_bars"] == [5, 15, 30], ft
        assert (exp / "shadow" / "forecast_trial_last.txt").exists()
        # the every-candle trader trial ran, was judged by its gate and did not touch the champion
        ct = first["candle_trader"]
        assert ct["experiment_id"].endswith("-candles") and isinstance(ct["gate_passed"], bool), ct
        assert not first["champion_now"].endswith("-candles"), first
        assert ct["kept_as_trader"] == (exp / "trader" / "model.safetensors").exists()
        # a shadow prediction made "before" the outcomes, to exercise the forward report
        ids = [r["id"] for r in csv.DictReader(open(snap / "signals.csv"))][:50]
        (exp / "shadow").mkdir(exist_ok=True)
        with open(exp / "shadow" / "predictions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["signal_id", "p_tp1", "scored_at"])
            for sid in ids:
                w.writerow([sid, 0.5, "2025-12-31T00:00:00+00:00"])
        # a candidate "nominated long ago" with the champion's own weights: the independent test runs on fresh
        # setups, finds it not better and drops it; the champion stays
        shutil.copytree(exp / "champion", exp / "candidate")
        (exp / "candidate.json").write_text(json.dumps({"experiment_id": "twin", "release": str(exp / "champion"),
                                                        "nominated_at": "2000-01-01T00:00:00+00:00"}))
        subprocess.run(cmd, check=True)
        second = json.loads((exp / "self_learn_last.json").read_text())
        cd = second["candidate"]
        assert cd["decision"] == "drop" and cd["fresh"]["champion"]["n"] >= 30, cd
        assert cd["fresh"]["champion"]["bce"] == cd["fresh"]["candidate"]["bce"], cd
        assert second["champion_now"] == first["champion_now"] and not second["promoted"], second
        assert "twin" in (exp / "candidate_history.jsonl").read_text()
        if "nominated" in second:  # a validation winner of this night waits as the next candidate, not promoted
            assert json.loads((exp / "candidate.json").read_text())["experiment_id"] == second["nominated"]["experiment_id"]
        else:
            assert not (exp / "candidate.json").exists()
        assert any(c["kind"] == "warm" for c in second["challengers"]), second
        assert second["champion"]["forward_shadow"]["n"] > 0, second["champion"]
        print("SELF-LEARNING SMOKE TEST PASSED (synthetic data, results meaningless)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
