"""Offline test of experience records (src/nics/market/experience.py, scripts/experience_report.py).

Hand-made bars for the path logic, then a SYNTHETIC snapshot (results meaningless). Checks:
  - stop first and price still reaches the target afterwards -> stopped_then_target;
  - take first, then price runs on / comes back to the entry;
  - a bar touching both stop and target counts as a loss;
  - an unfinished "day after" leaves the after-fields empty instead of guessing;
  - outcomes do not change when later candles are appended (no lookahead in what is known);
  - a model score made AFTER the result is not counted as a forecast;
  - user decisions are joined by signal id, as counts;
  - the nightly script writes its three files.

  python tests/test_experience.py
"""
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from nics.market import data as market  # noqa: E402
from nics.market import experience as xp  # noqa: E402
from test_trading_pipeline import make_snapshot  # noqa: E402


class S:  # minimal series
    def __init__(self, h, l, c=None):
        self.h, self.l = np.array(h, float), np.array(l, float)
        self.c = np.array(c, float) if c is not None else (self.h + self.l) / 2


def flat(n, lo=99.9, hi=100.1):
    return [hi] * n, [lo] * n


def main() -> None:
    P = {"after_bars": 5}
    # long 100, stop 99, take 102. Bar 1 hits the stop, later bars reach 102.
    h, l = flat(10)
    l[1] = 98.9
    h[4] = 102.3
    o = xp.path_outcome(S(h, l), 0, 1, 100.0, 99.0, 102.0, 8, P)
    assert o["tp1_first"] == 0 and o["bars_to_result"] == 2 and o["stopped_then_target"] is True, o
    assert abs(o["mae_r"] - 1.0) < 1e-9 and abs(o["after_best_r"] - 2.3) < 1e-9, o
    # the same on the short side (mirror around 100)
    o = xp.path_outcome(S([200 - x for x in l], [200 - x for x in h]), 0, -1, 100.0, 101.0, 98.0, 8, P)
    assert o["tp1_first"] == 0 and o["stopped_then_target"] is True, o
    # stop first, price never comes back
    h, l = flat(10)
    l[1] = 98.9
    for k in range(2, 10):
        h[k], l[k] = 98.5, 98.0
    o = xp.path_outcome(S(h, l), 0, 1, 100.0, 99.0, 102.0, 8, P)
    assert o["tp1_first"] == 0 and o["stopped_then_target"] is False and o["after_close_r"] < -1, o
    # take first, then price goes one more take distance
    h, l = flat(10)
    h[2] = 102.1
    h[5], l[5] = 104.2, 103.0
    o = xp.path_outcome(S(h, l), 0, 1, 100.0, 99.0, 102.0, 8, P)
    assert o["tp1_first"] == 1 and o["took_then_ran"] is True and abs(o["mfe_r"] - 2.0) < 1e-9, o
    # take first, then back through the entry
    h, l = flat(10)
    h[2] = 102.1
    l[4] = 99.5
    o = xp.path_outcome(S(h, l), 0, 1, 100.0, 99.0, 102.0, 8, P)
    assert o["tp1_first"] == 1 and o["took_then_back"] is True and o["took_then_ran"] is False, o
    # one bar touches both: a loss
    h, l = flat(10)
    h[1], l[1] = 102.5, 98.5
    assert xp.path_outcome(S(h, l), 0, 1, 100.0, 99.0, 102.0, 8, P)["tp1_first"] == 0
    # not resolved: only the path so far
    h, l = flat(10)
    o = xp.path_outcome(S(h, l), 0, 1, 100.0, 99.0, 102.0, 8, P)
    assert o["tp1_first"] is None and o["after_best_r"] is None and abs(o["mfe_r"] - 0.1) < 1e-9, o
    # the day after the result is not over: no after-fields, no flags
    h, l = flat(6)
    l[3] = 98.9
    o = xp.path_outcome(S(h, l), 0, 1, 100.0, 99.0, 102.0, 8, P)
    assert o["tp1_first"] == 0 and o["after_best_r"] is None and o["stopped_then_target"] is None, o

    tmp = Path(tempfile.mkdtemp())
    try:
        snap = tmp / "snap"
        snap.mkdir()
        make_snapshot(snap)
        recs, notes = xp.build(snap)
        assert len(recs) == notes["setups"] > 300 and not notes["has_decisions"]
        assert {r["kind"] for r in recs} >= {"scanner_scheduled", "scanner_targeted", "shadow", "own_trade"}
        res = [r for r in recs if r["tp1_first"] is not None]
        assert len(res) > 200
        for r in res:
            assert r["mae_r"] >= 0 and r["mfe_r"] >= 0 and r["cost_r"] >= 0
            assert (r["tp1_first"] == 1) == (r["r_plan"] > 0)
            if r["tp1_first"] == 0:
                assert r["mae_r"] <= 1 + 1e-9
        aft = [r for r in res if r["after_best_r"] is not None]
        assert any(r["stopped_then_target"] for r in aft) and any(r["took_then_back"] for r in aft)

        # no lookahead in what is already known: cut the last 400 candles off, earlier results stay
        cut = tmp / "cut"
        shutil.copytree(snap, cut)
        rows = list(csv.reader(open(snap / "candles.csv", newline="")))
        t_cut = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=15 * 2600)).isoformat()
        with open(cut / "candles.csv", "w", newline="") as f:
            csv.writer(f).writerows([rows[0]] + [r for r in rows[1:] if r[3] < t_cut])
        early = {r["id"]: r for r in xp.build(cut)[0] if r["after_best_r"] is not None}
        full = {r["id"]: r for r in recs}
        assert len(early) > 150
        for sid, r in early.items():
            for k in ("tp1_first", "bars_to_result", "mfe_r", "mae_r", "after_best_r", "after_close_r", "stopped_then_target"):
                assert r[k] == full[sid][k], (sid, k, r[k], full[sid][k])

        # decisions and model scores
        scanner = [r for r in res if r["kind"].startswith("scanner")]
        with open(snap / "signal_decisions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["signal_id", "deliveries", "sent", "accepted", "declined", "expired", "pending", "first_accept_at"])
            for k, r in enumerate(scanner[:120]):
                w.writerow([r["id"], 3, 3, 1 if k % 2 == 0 else 0, 1, 1, 0, ""])
        pred = tmp / "predictions.csv"
        with open(pred, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["signal_id", "p_tp1", "scored_at"])
            for k, r in enumerate(scanner[:100]):
                late = k % 4 == 0  # every fourth score is written a week after the trade: not a forecast
                at = datetime.fromtimestamp(r["t"] + (7 * 86400 if late else 60), timezone.utc).isoformat()
                w.writerow([r["id"], 0.9, at])
        recs2, notes2 = xp.build(snap, predictions=pred)
        by = {r["id"]: r for r in recs2}
        assert notes2["has_decisions"] and notes2["has_predictions"]
        assert by[scanner[0]["id"]]["accepted"] == 1 and by[scanner[1]["id"]]["accepted"] == 0 and by[scanner[0]["id"]]["sent"] == 3
        assert by[scanner[0]["id"]]["p_tp1"] is None  # scored after the result
        assert by[scanner[1]["id"]]["p_tp1"] == 0.9 and abs(by[scanner[1]["id"]]["error"] - (0.9 - scanner[1]["tp1_first"])) < 1e-9
        sm = xp.summarise(recs2)
        assert sm["people"]["delivered_signals"] == 120
        assert sm["people"]["accepted_by_someone"]["n"] == 60 and sm["people"]["nobody_accepted"]["n"] == 60
        m = sm["all"]["model"]
        assert 50 <= m["n"] <= 75 and m["bias"] > 0.2 and m["brier"] > m["base_brier"]  # a constant 0.9 is a bad forecast
        assert sm["all"]["resolved"] == len(res)

        # algo accounts: opens matched to their closes, the real result in R of the open risk
        t0 = datetime(2026, 1, 10, tzinfo=timezone.utc)
        px = {r[3]: float(r[7]) for r in rows[1:] if r[1] == "XAU/USD" and r[2] == "15min"}

        def at(minutes):
            return (t0 + timedelta(minutes=minutes)).isoformat()
        c0 = px[at(0)]
        ev = [  # id, login, decision, symbol, direction, lot, entry, stop, take, risk or result in $, signal id, time
            [1, 111, "LIVE_OPENED", "XAUUSD+", "LONG", 0.02, c0, c0 * 0.99, c0 * 1.01, 20.0, "NICS-XAUUSD-20260110-000000-01", at(1)],
            [2, 111, "LIVE_OPENED", "XAUUSD+", "LONG", 0.02, c0, c0 * 0.99, c0 * 1.01, 20.0, "NICS-XAUUSD-20260110-000000-01", at(1.2)],
            [3, 111, "LIVE_OPENED", "XAUUSD+", "LONG", 0.01, c0, c0 * 0.99, c0 * 1.02, 10.0, "NICS-XAUUSD-20260110-000000-02", at(2)],
            [4, 222, "LIVE_OPENED", "XAUUSD+", "LONG", 0.02, c0, c0 * 0.99, c0 * 1.01, 40.0, "NICS-XAUUSD-20260110-000000-01", at(3)],
            [5, 111, "CLOSED_TP", "XAUUSD", "LONG", 0.02, c0 * 1.01, 0, 0, 19.0, "NICS-XAUUSD-20260110-", at(60)],
            [6, 111, "CLOSED_OTHER", "XAUUSD", "LONG", 0.01, c0 * 0.998, 0, 0, -2.0, "NICS-XAUUSD-20260110-", at(90)],
            [7, 222, "CLOSED_SL", "XAUUSD", "LONG", 0.02, c0 * 0.99, 0, 0, -41.0, "NICS-XAUUSD-20260110-", at(120)],
            [8, 111, "LIVE_OPENED", "UNKNOWN", "LONG", 0.01, 5.0, 4.0, 6.0, 10.0, "NICS-UNKNOWN-1", at(4)],
            [9, 111, "LIVE_OPENED", "XAUUSD+", "SHORT", 0.01, c0, c0 * 0.99, c0 * 1.01, 10.0, "NICS-XAUUSD-20260110-000500-01", at(5)],
        ]
        with open(snap / "algo_events.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "mt5_login", "decision", "symbol", "direction", "lot", "entry", "stop_loss", "tp1", "risk_amount",
                        "signal_id", "received_at"])
            w.writerows(ev)
        recs3, notes3 = xp.build(snap, predictions=pred)
        assert notes3["algo"] == {"opens": 5, "closes": 3, "closes_matched": 3, "bad_levels": 1, "no_candles": 1}, notes3["algo"]
        al = {r["id"]: r for r in recs3 if r["kind"] == "algo_account"}
        assert set(al) == {"algo-111-1", "algo-111-3", "algo-222-4"}  # the repeated report of the same open is dropped
        assert al["algo-111-1"]["recorded_how"] == "CLOSED_TP" and abs(al["algo-111-1"]["recorded_r"] - 0.95) < 1e-9
        assert al["algo-111-3"]["recorded_how"] == "CLOSED_OTHER" and abs(al["algo-111-3"]["recorded_r"] + 0.2) < 1e-9
        assert al["algo-222-4"]["recorded_how"] == "CLOSED_SL" and al["algo-222-4"]["account"] == "222"
        sm3 = xp.summarise(recs3)
        assert sm3["all"] == sm["all"]  # executed positions never change the totals of trade ideas
        assert sm3["by_kind"]["algo_account"]["n"] == 3 and sm3["algo"]["all"]["n"] == 3
        assert sm3["algo"]["by_close"]["CLOSED_SL"]["total_usd"] == -41.0 and set(sm3["algo"]["by_account"]) == {"111", "222"}

        # the nightly script
        out = tmp / "out"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "experience_report.py"), "--snapshot", str(snap),
                            "--out", str(out), "--predictions", str(pred)], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        last = json.loads(r.stdout.strip().splitlines()[-1])
        assert last["all"]["resolved"] == len(res) and last["people"]["delivered_signals"] == 120
        lines = list(csv.DictReader(open(out / "experience.csv", newline="", encoding="utf-8")))
        assert len(lines) == len(recs3) and set(lines[0]) == set(xp.FIELDS)
        text = (out / "experience_last.txt").read_text(encoding="utf-8")
        assert "фильтр" not in text and "Решения пользователей" in text and "не прогноз" in text
        assert "Счета алготрейдинга, реальные закрытия (3 позиций)" in text and last["algo"]["all"]["n"] == 3
        assert json.loads((out / "experience_last.json").read_text(encoding="utf-8"))["all"]["n"] == len(recs2)
        print(text)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _ = market
    print("experience: OK")


if __name__ == "__main__":
    main()
