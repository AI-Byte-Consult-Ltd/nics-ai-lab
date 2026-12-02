"""Offline test of the hypothesis discovery engine (src/nics/market/discovery.py).

SYNTHETIC random-walk bars and synthetic outcomes, results meaningless. Checks:
  - no lookahead: cutting the future off keeps early events, their state and outcome identical;
  - a mirrored chart gives the same events with the opposite side and the same state;
  - outcomes follow the rule's own stop and take;
  - on pure noise the search confirms (almost) nothing;
  - a planted dependence on one state feature is found, named and survives the late part;
  - Benjamini-Hochberg and the transfer test behave;
  - the script runs on a snapshot and writes the ledger.

  python tests/test_discovery.py
"""
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.market import data as market  # noqa: E402
from nics.market import discovery as dz  # noqa: E402


def bars(n: int, seed: int, step: int = 86400):
    rnd = random.Random(seed)
    t0 = datetime(2012, 1, 2, tzinfo=timezone.utc).timestamp()
    rows, p = [], 100.0
    for i in range(n):
        o = p
        p = o * (1 + rnd.gauss(0, 0.01))
        rows.append((t0 + step * i, o, max(o, p) * (1 + abs(rnd.gauss(0, 0.003))), min(o, p) * (1 - abs(rnd.gauss(0, 0.003))), p,
                     float(rnd.randint(50, 150))))
    return np.array(rows)


def series(a: np.ndarray, sym: str = "TEST", interval: str = "1day") -> market.Series:
    return market.Series(sym, interval, True, a[:, 0].copy(), a[:, 1].copy(), a[:, 2].copy(), a[:, 3].copy(), a[:, 4].copy(),
                         a[:, 5].copy(), np.zeros(len(a)))


def main() -> None:
    a = bars(4000, 1)
    ev = dz.events(series(a))
    assert len(ev) > 150, len(ev)
    assert {e["dir"] for e in ev} == {1, -1}

    # no lookahead: the same early events with the future cut off
    cut = 2500
    ev2 = dz.events(series(a[:cut]))
    early = [e for e in ev if e["bar"] < cut - dz.PARAMS["max_bars"] - 1]
    early2 = [e for e in ev2 if e["bar"] < cut - dz.PARAMS["max_bars"] - 1]
    assert len(early) == len(early2) > 50
    for x, y in zip(early, early2):
        assert x["bar"] == y["bar"] and x["dir"] == y["dir"] and x["r"] == y["r"] and x["x"] == y["x"], (x, y)

    # outcomes follow the rule's own trade: stop 1.5 ATR, take 2 ATR
    cost, take = dz.PARAMS["cost_r"], 2.0 / 1.5
    for e in ev:
        if e["how"] == "stop":
            assert abs(e["r"] - (-1.0 - cost)) < 1e-9
        elif e["how"] == "take":
            assert abs(e["r"] - (take - cost)) < 1e-9
        else:
            assert -1.0 - cost < e["r"] < take - cost
        assert 0.0 <= e["mae"] <= 1.0 + 1e-9 and e["mfe"] >= 0.0

    # mirrored chart (price -> 1 / price): the same events on the other side, the same state
    m = a.copy()
    m[:, 1], m[:, 2], m[:, 3], m[:, 4] = 1 / a[:, 1], 1 / a[:, 3], 1 / a[:, 2], 1 / a[:, 4]
    evm = {e["bar"]: e for e in dz.events(series(m))}
    same = [(e, evm[e["bar"]]) for e in ev if e["bar"] in evm]
    assert len(same) > 0.6 * len(ev), (len(same), len(ev))
    assert all(x["dir"] == -y["dir"] for x, y in same)
    close = [abs(x["x"]["close_pos"] - y["x"]["close_pos"]) < 0.05 and abs(x["x"]["adx"] - y["x"]["adx"]) < 5 for x, y in same]
    assert np.mean(close) > 0.9, np.mean(close)

    # hourly bars without open and volume, folded into four-hour bars
    h = bars(3000, 3, step=3600)
    s1 = dz.series_from_hlc("TEST", "1h", h[:, [0, 2, 3, 4]])
    s4 = dz.to_4h(s1)
    assert s4.interval == "4h" and len(s4.c) == len(np.unique(s1.t // 14400)) and s4.h.max() == s1.h.max()
    assert all("hour" in e["x"] and 0 <= e["x"]["hour"] <= 23 for e in dz.events(s1))

    # Benjamini-Hochberg
    assert dz.benjamini_hochberg([0.001, 0.02, 0.04, 0.5], 0.10) == [True, True, True, False]
    assert dz.benjamini_hochberg([0.2, 0.5, 0.9], 0.10) == [False, False, False]

    # pure noise: the search must confirm (almost) nothing; planted effect: it must be found
    names = dz.feature_names(False)
    rng = np.random.default_rng(5)
    P = {"permutations": 30}

    def fake(n, seed, plant=None, weight=0.0):
        r_ = np.random.default_rng(seed)
        X = r_.normal(size=(n, len(names)))
        out = r_.normal(scale=1.0, size=n)
        if plant:
            out = out + weight * (X[:, names.index(plant)] > 0.43)
        return [{"symbol": f"S{i % 5}", "t": float(i), "r": float(out[i]), "how": "time", "both": False,
                 "x": {k: float(X[i, j]) for j, k in enumerate(names)}} for i in range(n)]

    noise = [dz.study(fake(3000, seed), "breakout20_raw", "noise", False, P=P)["confirmed"] for seed in range(8)]
    assert sum(noise) <= 2, noise
    st = dz.study(fake(6000, 11, plant="squeeze", weight=0.5), "breakout20_raw", "planted", False, P=P)
    conf = [x for x in st["hypotheses"] if x["verdict"] == "confirmed"]
    assert any(x["cond"].get("feature") == "squeeze" and x["cond"]["bucket"] == "high" for x in conf), [x["statement"] for x in conf]
    assert st["chance"]["mean_confirmed"] < 1.0 and st["chance"]["share_with_as_many"] <= 0.2, st["chance"]
    assert len({x["id"] for x in st["hypotheses"]}) == len(st["hypotheses"])
    fixed = [x for x in st["hypotheses"] if x["fixed"]]
    assert len(fixed) == 1 and fixed[0]["cond"]["feature"] == "adx"  # the rule's own condition is always tested

    # transfer: the planted effect holds on fresh data with frozen thresholds, not on noise
    hyp = [x for x in conf if x["cond"].get("feature") == "squeeze"]
    assert dz.transfer(hyp, fake(3000, 12, plant="squeeze", weight=0.5), False)[0]["holds"]
    assert not dz.transfer(hyp, fake(3000, 13), False)[0]["holds"]
    assert dz.proposals([st], {}) and all("фильтр" not in p or "а не новые фильтры" in p for p in dz.proposals([st], {}))
    _ = rng

    # the script on a snapshot
    tmp = Path(tempfile.mkdtemp())
    try:
        snap = tmp / "data" / "market" / "2026-12-02"
        snap.mkdir(parents=True)
        with open(snap / "public_candles.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["source", "symbol", "interval", "candle_time", "open", "high", "low", "close", "volume", "bid", "ask"])
            for k in range(4):
                b = bars(5000, 20 + k)
                for row in b:
                    ts = datetime.fromtimestamp(row[0], timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    w.writerow(["public:test", f"SYM{k}", "1day", ts, row[1], row[2], row[3], row[4], row[5], "", ""])
        cmd = [sys.executable, str(ROOT / "scripts" / "discovery_research.py"), "--snapshot", str(snap), "--no-push",
               "--no-yahoo", "--split-year", "2019", "--out", str(tmp / "out")]
        for _ in range(2):  # a rerun replaces ledger lines instead of doubling them
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        res = json.loads((tmp / "out" / "discovery_breakout20_raw_last.json").read_text(encoding="utf-8"))
        ledger = [json.loads(x) for x in (tmp / "out" / "hypothesis_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(ledger) == len(res["studies"][0]["hypotheses"]) > 30
        assert {x["verdict"] for x in ledger} <= {"confirmed", "not_confirmed", "no_effect_early", "too_few"}
        print(r.stdout[-1200:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("discovery: OK")


if __name__ == "__main__":
    main()
