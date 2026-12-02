"""Offline test of market states (src/nics/market/states.py, scripts/states_research.py).

SYNTHETIC data, results meaningless. Checks:
  - hand-made states use no future bars and name an obvious trend, range and burst correctly;
  - k-means finds planted groups;
  - "explained" is clearly positive when the state really decides what comes next, about zero on
    noise, and shuffled labels do not pass as a finding;
  - the script runs on a snapshot with a freshly trained model and writes its files.

  python tests/test_states.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from nics.market import states as st  # noqa: E402
from test_trading_pipeline import make_snapshot  # noqa: E402


class S:
    def __init__(self, c, width):
        self.c = np.array(c, float)
        self.h, self.l = self.c + np.array(width) / 2, self.c - np.array(width) / 2


def main() -> None:
    rng = np.random.default_rng(0)
    # 300 flat noisy bars, 100 bars straight up, 100 flat again, then 30 very wide bars
    c = np.concatenate([100 + rng.normal(0, 0.05, 300), 100 + np.arange(1, 101) * 0.5, 150 + rng.normal(0, 0.05, 100),
                        150 + rng.normal(0, 0.05, 30)])
    w = np.concatenate([np.full(500, 0.2), np.full(30, 2.0)])
    s = S(c, w)
    hs = st.hand_states(s)
    name = [st.HAND_STATES[i] if i >= 0 else None for i in hs]
    assert name[50] is None and name[250] in ("range", "transition")
    assert set(name[330:400]) == {"trend_up"} and name[480] in ("range", "transition") and name[525] == "unstable"
    down = st.hand_states(S(250 - c, w))
    assert st.HAND_STATES[down[350]] == "trend_down"
    cut = st.hand_states(S(c[:420], w[:420]))
    assert np.array_equal(cut, hs[:420])  # no future bar is used

    # k-means on three planted groups
    X = np.concatenate([rng.normal(m, 0.3, size=(300, 4)) for m in (-3, 0, 3)])
    C = st.kmeans(X, 3, seed=1)
    lab = st.assign(X, C)
    assert all(len(set(lab[k:k + 300])) == 1 for k in (0, 300, 600)) and len(set(lab)) == 3

    # "explained": a real dependence, noise, chance control
    n = 6000
    lab_tr, lab_te = rng.integers(0, 4, n), rng.integers(0, 4, n)
    grp = np.zeros(n, int)
    real_tr, real_te = lab_tr * 1.0 + rng.normal(0, 1, n), lab_te * 1.0 + rng.normal(0, 1, n)
    noise_tr, noise_te = rng.normal(0, 1, n), rng.normal(0, 1, n)
    e = st.explained(lab_tr, real_tr, grp, lab_te, real_te, grp)
    assert e["n"] == n and 0.45 < e["explained"] < 0.65, e
    assert abs(st.explained(lab_tr, noise_tr, grp, lab_te, noise_te, grp)["explained"]) < 0.01
    real_tr[:50] = np.nan  # unknown outcomes are skipped
    j = st.judge(lab_tr, lab_te, np.stack([real_tr, noise_tr], 1), np.stack([real_te, noise_te], 1), grp, grp, ["real", "noise"], 10)
    assert j["real"]["beats_chance"] and j["real"]["chance_max"] < 0.01 and not j["noise"]["beats_chance"], j
    d = st.describe(lab_te, np.stack([real_te, noise_te], 1), ["real", "noise"], hand_te=rng.integers(0, 5, n))
    assert len(d) == 4 and abs(sum(r["share"] for r in d) - 1) < 1e-6 and all("mostly" in r for r in d)
    assert d[3]["real"] - d[0]["real"] > 2.5

    # knowledge boundaries: far rows are novel, the bands follow training's own distances, shuffles are not a finding
    ref, calib = rng.normal(0, 1, (2000, 8)), rng.normal(0, 1, (2000, 8))
    near, far = rng.normal(0, 1, (500, 8)), rng.normal(6, 1, (500, 8))
    edges = st.novelty(calib, ref)
    b_near, b_far = st.novelty_bands(st.novelty(near, ref), edges), st.novelty_bands(st.novelty(far, ref), edges)
    assert (b_far == 3).all() and 0.35 < (b_near == 0).mean() < 0.65 and (b_near == 3).mean() < 0.05
    x = rng.normal(0, 1, 800)
    assert st.rank_corr_chance(x, x + rng.normal(0, 0.5, 800), 100)["p"] < 0.05
    assert st.rank_corr_chance(x, rng.normal(0, 1, 800), 100)["p"] > 0.05

    tmp = Path(tempfile.mkdtemp())
    try:
        make_snapshot(tmp)
        cfg = tmp / "smoke.yaml"
        text = (ROOT / "configs/trading/nano.yaml").read_text()
        for a, b in (("max_steps: 3000", "max_steps: 40"), ("eval_interval: 100", "eval_interval: 20"),
                     ("experiments_dir: experiments/trading/nics-trading-nano", f"experiments_dir: {tmp / 'exp'}"),
                     ("min_signal_samples: 50", "min_signal_samples: 10"), ("min_filtered_trades: 20", "min_filtered_trades: 5")):
            assert a in text, a
            text = text.replace(a, b)
        cfg.write_text(text)
        subprocess.run([sys.executable, str(ROOT / "scripts/train_trading.py"), "--config", str(cfg), "--snapshot", str(tmp),
                        "--experiment-id", "m"], check=True, capture_output=True)
        r = subprocess.run([sys.executable, str(ROOT / "scripts/states_research.py"), "--config", str(cfg), "--snapshot", str(tmp),
                            "--release", str(tmp / "exp" / "m" / "release"), "--out", str(tmp / "out"), "--cap", "3000", "--min-test", "200"],
                           capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        last = json.loads(r.stdout.strip().splitlines()[-1])
        assert last["k"] == st.PARAMS["k"], r.stdout[-1500:]
        assert set(last["learned"]) == {"size_5", "size_15", "size_30", "move_15"}
        assert set(last["learned_within_instrument"]) == set(last["learned"]) and 0 <= last["agreement"] <= 1
        res = json.loads((tmp / "out" / "states_last.json").read_text(encoding="utf-8"))
        assert len(res["learned_states"]) <= st.PARAMS["k"] and len(res["hand_states"]) >= 3
        txt = (tmp / "out" / "states_last.txt").read_text(encoding="utf-8")
        assert "не прогноз" in txt and "фильтр" not in txt
        assert "boundaries" in res  # with no forecast head it carries a note, with one the bands
        print(txt)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("states: OK")


if __name__ == "__main__":
    main()
