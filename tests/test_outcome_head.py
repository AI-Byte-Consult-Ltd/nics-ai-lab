"""Offline test of the outcome head: the model learns the whole result of a trade (trial, 0.28.0).

SYNTHETIC data, results meaningless. Checks:
  - a model without the head has the same weights layout and the same answers as before;
  - unknown outcome numbers (NaN) are skipped by the loss;
  - every labelled setup gets its outcome numbers, in sane ranges;
  - the "day after the result" number is hidden in training when that day reaches into validation;
  - training with --outcomes on writes the head, its error against a forecast without knowledge,
    and the usual metrics; the release loads back with the head; a warm start keeps it;
  - a release without the head still loads and trains as before.

  python tests/test_outcome_head.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from nics.common.config import load_config  # noqa: E402
from nics.models.trading.model import NicsTradingConfig, NicsTradingModel, outcome_loss  # noqa: E402
from nics.training import trading as T  # noqa: E402
from test_trading_pipeline import make_snapshot  # noqa: E402


def main() -> None:
    # the head is optional and changes nothing when it is off
    torch.manual_seed(0)
    plain = NicsTradingModel(NicsTradingConfig(n_features=7, n_signal_features=5, d_model=16, n_layers=1, n_heads=2, max_seq_len=8))
    assert plain.outcome_head is None and not any(k.startswith("outcome_head") for k in plain.state_dict())
    torch.manual_seed(0)
    full = NicsTradingModel(NicsTradingConfig(n_features=7, n_signal_features=5, d_model=16, n_layers=1, n_heads=2, max_seq_len=8,
                                              n_outcome=4))
    plain.eval(); full.eval()
    x, f = torch.randn(3, 8, 7), torch.randn(3, 5)
    a, _ = plain.forward_signal(x, f)
    b, none = plain.forward_trade(x, f)
    assert torch.allclose(a, b) and none is None
    full.load_state_dict(plain.state_dict(), strict=False)
    c, o = full.forward_trade(x, f)
    assert torch.allclose(a, c) and o.shape == (3, 4)

    # NaN targets are skipped
    pred = torch.zeros(2, 4, requires_grad=True)
    tgt = torch.tensor([[1.0, float("nan"), 0.5, float("nan")], [float("nan")] * 4])
    loss = outcome_loss(pred, tgt)
    assert torch.isfinite(loss) and loss.item() > 0
    assert outcome_loss(pred, torch.full((2, 4), float("nan"))).item() == 0.0

    tmp = Path(tempfile.mkdtemp())
    try:
        make_snapshot(tmp)
        cfgp = tmp / "smoke.yaml"
        text = (ROOT / "configs/trading/nano.yaml").read_text()
        for a_, b_ in (("max_steps: 3000", "max_steps: 60"), ("eval_interval: 100", "eval_interval: 20"),
                       ("experiments_dir: experiments/trading/nics-trading-nano", f"experiments_dir: {tmp / 'exp'}"),
                       ("min_signal_samples: 50", "min_signal_samples: 10"), ("min_filtered_trades: 20", "min_filtered_trades: 5")):
            assert a_ in text, a_
            text = text.replace(a_, b_)
        cfgp.write_text(text)
        cfg = load_config(str(cfgp))
        assert not T.outcomes_on(cfg) and (cfg.get("outcomes") or {}).get("trial")  # off by default, tried at night

        # outcome numbers of every labelled setup
        series, H, S, _ = T.build_samples(cfg, tmp, use_public=True)
        O = S["o"]
        assert O.shape == (len(S["y"]), len(T.OUTCOME_NAMES)) and len(O) > 300
        mfe, mae, share, after = (O[:, j] for j in range(4))
        assert not np.isnan(O[:, :3]).any() and (mfe >= 0).all() and (mae >= 0).all()
        assert (share > 0).all() and (share <= 1).all()
        lost, won = S["y"] == 0, S["y"] == 1
        assert np.allclose(mae[lost], 1.0) and (mae[won] < 1.0 + 1e-6).all()  # a stopped trade went exactly one risk against
        assert np.allclose(mfe[won], np.minimum(S["rr"][won], T.OUTCOME_CAP), atol=1e-4)  # a take = exactly the reward
        known = ~np.isnan(after)
        assert known.mean() > 0.8 and (S["ta"][known] > S["t1"][known]).all() and np.isinf(S["ta"][~known]).all()
        assert (np.abs(after[known]) <= T.OUTCOME_CAP).all()
        # hidden where the day after the result reaches past the end of training
        (_, _, _), (s_tr, s_va, s_te), (q1, q2), _ = T.make_splits(H, S, cfg.data.split)
        Ot = T.train_outcomes(S, q1)
        late = s_tr & (S["ta"] >= q1)
        assert late.any() and np.isnan(Ot[late, 3]).all() and not np.isnan(Ot[late, :3]).any()
        assert np.array_equal(np.isnan(Ot[s_tr & (S["ta"] < q1), 3]), np.isnan(O[s_tr & (S["ta"] < q1), 3]))

        def train(exp, *extra):
            subprocess.run([sys.executable, str(ROOT / "scripts/train_trading.py"), "--config", str(cfgp), "--snapshot", str(tmp),
                            "--experiment-id", exp, *extra], check=True, capture_output=True)
            rel = tmp / "exp" / exp / "release"
            return rel, json.loads((rel / "metrics.json").read_text()), json.loads((rel / "training-manifest.json").read_text())

        rel, m, man = train("with", "--outcomes", "on")
        assert man["outcome_head"] == T.OUTCOME_NAMES and T.release_has_outcomes(rel)
        assert "val_score" in m and "signal" in m and m["outcome"]["names"] == T.OUTCOME_NAMES
        test = m["outcome"]["test"]
        assert test["n"] > 20 and all(k in test["mfe_r"] for k in ("mean_abs_error", "no_knowledge_error", "skill")), test
        model, _ = T.load_release(rel, cfg)
        assert model.outcome_head is not None
        _, _, man2 = train("warm", "--init-from", str(rel), "--max-steps", "20")  # a warm start keeps the layout
        assert man2["outcome_head"] == T.OUTCOME_NAMES and man2["init"].startswith("warm-start")

        rel0, m0, man0 = train("without")
        assert man0["outcome_head"] == [] and "outcome" not in m0 and not T.release_has_outcomes(rel0)
        model0, _ = T.load_release(rel0, cfg)
        assert model0.outcome_head is None
        _, _, man3 = train("warm0", "--init-from", str(rel0), "--max-steps", "20", "--outcomes", "on")  # the weights decide
        assert man3["outcome_head"] == []
        print(json.dumps(test, indent=1))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("outcome head: OK")


if __name__ == "__main__":
    main()
