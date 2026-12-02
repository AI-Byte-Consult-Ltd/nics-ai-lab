"""Offline test of the transfer study (scripts/transfer_research.py).

SYNTHETIC data and a model trained for a few steps, results meaningless. Checks:
  - every system gives a valid candle chart, the same for the same seed, and the test parameters
    lie outside the training ones;
  - a chart uses no future (cutting it does not change earlier bars' features);
  - shuffled weights keep every tensor's numbers and lose their order;
  - the verdict says "helps" only when the model with knowledge is ahead of BOTH other models;
  - the whole study runs and reports every system, model and step.

  python tests/test_transfer.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import transfer_research as tr  # noqa: E402
from nics.common.config import load_config  # noqa: E402
from nics.market import data as market  # noqa: E402
from nics.training import trading as T  # noqa: E402


def main() -> None:
    for system in tr.SYSTEMS:
        a, pa = tr.chart(system, 400, "train", np.random.default_rng(1))
        b, _ = tr.chart(system, 400, "train", np.random.default_rng(1))
        assert np.array_equal(a.c, b.c), system
        assert np.all(a.h >= np.maximum(a.o, a.c)) and np.all(a.l <= np.minimum(a.o, a.c)) and np.all(a.l > 0), system
        assert np.allclose(a.o[1:], a.c[:-1]), system
        assert np.isfinite(a.feats[market.WARMUP:]).all(), system
        _, pb = tr.chart(system, 400, "test", np.random.default_rng(1))
        for k, v in pa.items():
            lo, hi = min(tr.RANGES[system]["train"][k]), max(tr.RANGES[system]["train"][k])
            assert lo <= v <= hi, (system, k)
            if k != "coupling":
                assert not (lo <= pb[k] <= hi), (system, k)
        # no future: the first 300 bars of the chart give the same features when the rest is cut off
        cut = market.Series(a.symbol, a.interval, a.public, a.t[:300], a.o[:300], a.h[:300], a.l[:300], a.c[:300], a.v[:300], a.spread[:300])
        market.bar_features(cut)
        assert np.allclose(cut.feats[market.WARMUP:], a.feats[market.WARMUP:300], atol=1e-5), system

    # an oscillator is an oscillator: the harmonic chart comes back to itself after its period
    z, p = tr.level("harmonic", 600, "train", np.random.default_rng(3))
    lag = int(round(p["period"] * tr.SUB))
    assert np.corrcoef(z[:-lag], z[lag:])[0, 1] > 0.95
    assert abs(np.corrcoef(np.diff(tr.level("random_walk", 600, "train", np.random.default_rng(3))[0])[:-1],
                           np.diff(tr.level("random_walk", 600, "train", np.random.default_rng(3))[0])[1:])[0, 1]) < 0.1

    state = {"w": torch.arange(12.0).view(3, 4), "n": torch.tensor(5)}
    sh = tr.shuffled_weights(state, np.random.default_rng(0))
    assert sorted(sh["w"].flatten().tolist()) == sorted(state["w"].flatten().tolist()) and not torch.equal(sh["w"], state["w"])
    assert sh["n"] == 5

    sk = {"scratch": {"9": [0.10, 0.11, 0.09]}, "nics": {"9": [0.30, 0.31, 0.29]}, "shuffled": {"9": [0.10, 0.12, 0.08]}}
    assert tr.verdict(sk, "9", "9")["final"]["knowledge_helps"]
    sk["shuffled"]["9"] = [0.30, 0.32, 0.28]   # the gain is the scale of the weights, not knowledge
    v = tr.verdict(sk, "9", "9")["final"]
    assert not v["knowledge_helps"] and not v["knowledge_hurts"]
    sk["nics"]["9"] = [0.01, 0.02, 0.00]
    assert tr.verdict(sk, "9", "9")["final"]["knowledge_hurts"]

    # the whole study, tiny
    cfg = load_config(ROOT / "configs/trading/nano.yaml")
    T.use_forecast(True)
    torch.manual_seed(0)
    state = {k: v.clone() for k, v in T.new_model(cfg).state_dict().items()}
    res = tr.study(cfg, state, ["random_walk", "harmonic"], steps=4, seeds=2, n_train=2, n_test=1, n_bars=260, eval_rows=40,
                   lr=5e-4, batch=8, log=lambda *_: None)
    for name in ("random_walk", "harmonic"):
        r = res["systems"][name]
        assert set(r["skill"]) == set(tr.VARIANTS) and set(r["skill"]["nics"]) == {"0", "4"}
        assert set(r["verdict"]) == {"early", "final"} and 0 <= r["in_band_final"]["scratch"] <= 1
    text = tr.russian(res, "test")
    assert "случайное блуждание" in text and "Итог" in text
    print("ok")


if __name__ == "__main__":
    main()
