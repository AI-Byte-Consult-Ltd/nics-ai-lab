"""Offline test of the nightly self-research summary (scripts/research_night.py) and of the ledger.

SYNTHETIC data, results meaningless. Checks:
  - a hypothesis keeps its id when a day of data is added (thresholds and dates in labels move);
  - the ledger keeps the first test date and the trace of a changed verdict, and drops rows of the
    old daily-changing ids;
  - the night summary counts new, newly confirmed and no-longer-confirmed hypotheses;
  - the script writes its files when both heavy steps are skipped, and names a failed step.

  python tests/test_research_night.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nics.market import discovery as dz  # noqa: E402
import discovery_research as dr  # noqa: E402
import research_night as rn  # noqa: E402


def hyp(i, verdict, rule="breakout20_raw", dataset="D1 01.01.2016–01.12.2026", eff=0.2):
    return {"id": i, "rule": rule, "dataset": dataset, "statement": f"условие {i}", "verdict": verdict,
            "in": {"effect": 0.3, "t": 3.0, "n": 200}, "out": {"effect": eff, "t": 2.5, "n": 150, "mean_r": 0.0, "mean_t": 0.0}, "p": 0.01}


def main() -> None:
    c1 = {"feature": "squeeze", "bucket": "high", "lo": 0.431, "hi": float("inf")}
    c2 = {"feature": "squeeze", "bucket": "high", "lo": 0.437, "hi": float("inf")}
    assert dz.cond_id("r", "D1 01.01.2016–01.12.2026", c1) == dz.cond_id("r", "D1 01.01.2016–02.12.2026", c2)
    assert dz.cond_id("r", "D1 x", c1) != dz.cond_id("r", "H1 x", c1) != dz.cond_id("r2", "H1 x", c1)
    assert dz.cond_id("r", "D1 x", c1) != dz.cond_id("r", "D1 x", {**c1, "bucket": "low"})
    assert dz.cond_id("r", "D1 x", {**c1, "fixed": "rule"}) != dz.cond_id("r", "D1 x", c1)

    tmp = Path(tempfile.mkdtemp())
    try:
        led = tmp / "research" / "hypothesis_ledger.jsonl"
        led.parent.mkdir(parents=True)
        led.write_text(json.dumps({"id": "old", "rule": "x", "dataset": "D1", "statement": "s", "verdict": "confirmed"}) + "\n")
        n = dr.update_ledger(led, [{"hypotheses": [hyp("a", "confirmed"), hyp("b", "not_confirmed"), hyp("c", "no_effect_early")]}], "0.0.0")
        assert n == 3  # the row with an old-style id is dropped, its hypothesis is retested under the stable id
        first = rn.read_ledger(led)
        assert set(first) == {"a", "b", "c"} and all(r["key"] == dz.LEDGER_KEY_VERSION and r["first_tested"] for r in first.values())
        # make the first night look older, then a second night changes two verdicts and adds one hypothesis
        rows = [dict(r, first_tested="2026-11-30", tested="2026-11-30") for r in first.values()]
        led.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        before = rn.read_ledger(led)
        dr.update_ledger(led, [{"hypotheses": [hyp("a", "not_confirmed"), hyp("b", "confirmed", eff=0.4), hyp("c", "no_effect_early"),
                                               hyp("d", "confirmed", rule="method_ema_pullback", eff=-0.3)]}], "0.0.1")
        after = rn.read_ledger(led)
        assert after["a"]["first_tested"] == "2026-11-30" and after["a"]["previous_verdict"] == "confirmed" and after["a"]["verdict_changed"]
        assert "previous_verdict" not in after["c"] and after["d"]["first_tested"] == after["d"]["tested"]
        today = after["d"]["tested"]
        sm = rn.ledger_summary(before, after, today)
        assert sm["total"] == 4 and sm["new"] == 1 and sm["tested_today"] == 4 and not sm["first_run"]
        assert sm["by_verdict"] == {"not_confirmed": 1, "confirmed": 2, "no_effect_early": 1}
        assert {r["statement"] for r in sm["newly_confirmed"]} == {"условие b", "условие d"}
        assert [r["statement"] for r in sm["no_longer_confirmed"]] == ["условие a"]
        assert [r["statement"] for r in sm["confirmed"]] == ["условие b", "условие d"]  # strongest late effect first
        txt = rn.russian(sm, "Состояния рынка: тест.", [{"where": "group=metals", "n": 40, "bias": 0.12}], ["failed (1): x"])
        assert "Перестали подтверждаться" in txt and "условие b" in txt and "group=metals" in txt and "Состояния рынка" in txt
        assert "не условия для сделок" in txt and "фильтр" not in txt and "Не выполнено" in txt
        assert rn.ledger_summary({}, after, today)["first_run"] and rn.ledger_summary({}, after, today)["newly_confirmed"] == []

        # the script with both heavy steps skipped, then with a step that fails (no model): the night still reports
        cfg = tmp / "c.yaml"
        cfg.write_text((ROOT / "configs/trading/nano.yaml").read_text().replace(
            "experiments_dir: experiments/trading/nics-trading-nano", f"experiments_dir: {tmp / 'exp'}"))
        base = [sys.executable, str(ROOT / "scripts/research_night.py"), "--config", str(cfg), "--snapshot", str(tmp),
                "--research-dir", str(led.parent), "--skip-discovery"]
        r = subprocess.run(base + ["--skip-states"], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        last = json.loads(r.stdout.strip().splitlines()[-1])
        assert last["ledger"]["total"] == 4 and last["not_done"] == []
        assert "Книга гипотез: 4 записей" in (tmp / "exp" / "shadow" / "research_last.txt").read_text(encoding="utf-8")
        # the night left a record that lets it be repeated, and the principles library next to the ledger
        runs = [json.loads(x) for x in (led.parent / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert runs[-1]["run_id"] == last["run_id"] and runs[-1]["lab_version"] and "discovery" in runs[-1]["parameters"]
        assert (led.parent / "principles.json").exists() and "principles" in last
        r = subprocess.run(base, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0 and json.loads(r.stdout.strip().splitlines()[-1])["not_done"], r.stdout[-800:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("research night: OK")


if __name__ == "__main__":
    main()
