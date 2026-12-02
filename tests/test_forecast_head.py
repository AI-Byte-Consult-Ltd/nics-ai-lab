"""Offline test of the forecast head: the move after 5 / 15 / 30 bars as a range (trial, 0.29.0).

SYNTHETIC data, results meaningless. Checks:
  - a model without the head has the same weights layout and the same answers as before;
  - the pinball loss is the textbook one, skips unknown targets, and its minimum is the quantile;
  - targets: the real later close in ATR, nothing past the end of the data, time when known;
  - targets that become known after the end of training are hidden in training;
  - training with --forecast on writes the head and its metrics (range coverage and loss against
    a forecast without knowledge), quantile levels never cross, the release loads back, a warm
    start keeps the head; a release without the head still loads and trains as before.

  python tests/test_forecast_head.py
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
from nics.models.trading.model import NicsTradingConfig, NicsTradingModel, pinball_loss  # noqa: E402
from nics.training import trading as T  # noqa: E402
from test_trading_pipeline import make_snapshot  # noqa: E402


def main() -> None:
    kw = dict(n_features=7, n_signal_features=5, d_model=16, n_layers=1, n_heads=2, max_seq_len=8)
    torch.manual_seed(0)
    plain = NicsTradingModel(NicsTradingConfig(**kw))
    assert plain.forecast_head is None and not any(k.startswith("forecast_head") for k in plain.state_dict())
    full = NicsTradingModel(NicsTradingConfig(**kw, n_forecast=9))
    full.load_state_dict(plain.state_dict(), strict=False)
    plain.eval(); full.eval()
    x = torch.randn(4, 8, 7)
    a, _ = plain.forward_horizon(x)
    b, none = plain.forward_bar(x)
    c, q = full.forward_bar(x)
    assert torch.allclose(a, b) and torch.allclose(a, c) and none is None and q.shape == (4, 9)

    # pinball loss
    qs = torch.tensor([0.1, 0.5, 0.9])
    pred = torch.tensor([[[0.0, 0.0, 0.0]]])
    assert abs(pinball_loss(pred, torch.tensor([[1.0]]), qs).item() - (0.1 + 0.5 + 0.9) / 3) < 1e-6
    assert abs(pinball_loss(pred, torch.tensor([[-1.0]]), qs).item() - (0.9 + 0.5 + 0.1) / 3) < 1e-6
    assert pinball_loss(pred, torch.tensor([[float("nan")]]), qs).item() == 0.0
    y = torch.randn(4000, 1)
    grid = torch.linspace(-3, 3, 121)
    for j, level in enumerate((0.1, 0.5, 0.9)):  # the level that minimises the loss is the quantile of the data
        losses = [pinball_loss(torch.full((4000, 1, 1), float(g)), y, qs[j:j + 1]).item() for g in grid]
        assert abs(float(grid[int(np.argmin(losses))]) - float(torch.quantile(y, level))) < 0.11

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
        assert not T.forecast_on(cfg) and (cfg.get("forecast") or {}).get("trial")

        series, H, S, _ = T.build_samples(cfg, tmp, use_public=True)
        fy, ft = H["fy"], H["ft"]
        assert fy.shape == (len(H["y"]), 3) == ft.shape and np.isnan(fy).mean() < 0.2
        for k in np.random.default_rng(0).choice(len(fy), 300, replace=False):
            s, i = series[int(H["sid"][k])], int(H["end"][k])
            for j, h in enumerate(T.FORECAST_HORIZONS):
                if i + h < len(s.c):
                    assert abs(fy[k, j] - np.clip((s.c[i + h] - s.c[i]) / s.atr[i], -T.FORECAST_CAP, T.FORECAST_CAP)) < 1e-4
                    assert ft[k, j] == s.t[i + h] + s.bar_seconds > H["t0"][k]
                else:
                    assert np.isnan(fy[k, j]) and np.isinf(ft[k, j])
        splits = T.make_splits(H, S, cfg.data.split)
        (h_tr, h_va, h_te), _, (q1, q2), _ = splits
        Ft = T.train_forecast(H, q1)
        late = h_tr[:, None] & (ft >= q1)
        assert np.isnan(Ft[late]).all() and np.array_equal(np.isnan(Ft[ft < q1]), np.isnan(fy[ft < q1]))

        def train(exp, *extra):
            subprocess.run([sys.executable, str(ROOT / "scripts/train_trading.py"), "--config", str(cfgp), "--snapshot", str(tmp),
                            "--experiment-id", exp, *extra], check=True, capture_output=True)
            rel = tmp / "exp" / exp / "release"
            return rel, json.loads((rel / "metrics.json").read_text()), json.loads((rel / "training-manifest.json").read_text())

        rel, m, man = train("with", "--forecast", "on")
        assert man["forecast_head"]["horizons_bars"] == T.FORECAST_HORIZONS and T.release_has_forecast(rel)
        assert "val_score" in m and set(m["forecast"]["test"]["by_horizon"]) == {"5", "15", "30"}, m["forecast"]["test"]
        five = m["forecast"]["test"]["by_horizon"]["5"]
        assert five["n"] > 100 and 0 <= five["in_band"] <= 1 and five["no_knowledge_pinball"] > 0 and five["by_timeframe"]
        assert 0.6 < five["no_knowledge_in_band"] < 0.95  # the no-knowledge band is about honest on a random walk
        model, _ = T.load_release(rel, cfg)
        assert model.forecast_head is not None
        win = T.Windows(series, cfg.data.window)
        p = T.predict_forecast(model, win, H, np.flatnonzero(h_te)[:200])
        assert p.shape == (200, 3, 3) and (np.diff(p, axis=-1) >= 0).all()  # lower <= middle <= upper
        _, _, man2 = train("warm", "--init-from", str(rel), "--max-steps", "20")
        assert man2["forecast_head"] and man2["init"].startswith("warm-start")

        rel0, m0, man0 = train("without")
        assert man0["forecast_head"] == {} and "forecast" not in m0 and not T.release_has_forecast(rel0)
        model0, _ = T.load_release(rel0, cfg)
        assert model0.forecast_head is None
        _, _, man3 = train("both", "--forecast", "on", "--outcomes", "on")  # the two trial heads work together
        assert man3["forecast_head"] and man3["outcome_head"]
        sys.path.insert(0, str(ROOT / "scripts"))
        from self_learn import forecast_text
        txt = forecast_text({"val_score": m["val_score"], "champion_val_score": None, "forecast": m["forecast"]})
        assert "через 5 свечей" in txt and "фильтр" not in txt
        print(txt)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("forecast head: OK")


if __name__ == "__main__":
    main()
