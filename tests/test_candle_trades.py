"""Checks for candle trades, the mirror and the release gate (SYNTHETIC data, results meaningless).

  python tests/test_candle_trades.py
"""
import copy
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

from nics.market import candle_trades as ct  # noqa: E402
from nics.market import data as market  # noqa: E402
from nics.market import mirror  # noqa: E402
from nics.market import trend_context  # noqa: E402
from test_trading_pipeline import make_snapshot  # noqa: E402


def series(n=1500, seed=1, interval="15min", drift=0.0):
    rnd = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rnd.normal(drift, 0.002, n)))
    o = np.concatenate([[100.0], c[:-1]])
    h = np.maximum(o, c) * (1 + np.abs(rnd.normal(0, 0.001, n)))
    l = np.minimum(o, c) * (1 - np.abs(rnd.normal(0, 0.001, n)))
    t = 1767225600.0 + np.arange(n) * market.INTERVAL_SECONDS[interval]
    return market.Series("TEST", interval, False, t, o, h, l, c, rnd.integers(1, 100, n).astype(float),
                         np.full(n, 0.01))


def reflected(s):
    k = s.h.max() + s.l.min()
    return market.Series(s.symbol, s.interval, s.public, s.t, k - s.o, k - s.l, k - s.h, k - s.c, s.v, s.spread)


def check_mirror_rules() -> None:
    """The feature mirror rules give the features of a really reflected chart."""
    for trend in (False, True):
        market.use_trend_context(trend)
        s, m = series(), reflected(series())
        if trend:
            for x in (s, m):
                x.htf = np.zeros((len(x.c), len(trend_context.TREND_FEATURES)))
            day = lambda z: trend_context.daily_states(z.h, z.l, z.c)  # noqa: E731
            d, dm = day(series(900, 5, "1day")), day(reflected(series(900, 5, "1day")))
            assert np.array_equal(dm, -d), "daily trend states must flip sign on the mirrored chart"
        f, _ = market.bar_features(s)
        fm, _ = market.bar_features(m)
        ok = ~np.isnan(f).any(axis=1)
        got = mirror.mirror_windows(f[ok][None])[0]
        cols = [k for k, n in enumerate(market.BAR_FEATURES) if n not in mirror.KEPT_BY_CHOICE]
        diff = np.abs(got[:, cols] - fm[ok][:, cols]).max(axis=0)
        bad = {market.BAR_FEATURES[c]: float(x) for c, x in zip(cols, diff) if x > 2e-3}
        assert not bad, bad
        twice = mirror.mirror_windows(mirror.mirror_windows(f[ok][None]))[0]
        assert np.array_equal(twice, f[ok])  # mirror of the mirror is the chart itself
    market.use_trend_context(False)
    y = np.array([0, 1, 2, 2])
    assert list(mirror.mirror_horizon(y)) == [2, 1, 0, 0]
    assert list(mirror.mirror_horizon(y, np.array([True, False, False, True]))) == [2, 1, 2, 0]


def brute(s, i, d, dist, rr, m):
    sl, tp = s.c[i] - d * dist, s.c[i] + d * rr * dist
    for k in range(i + 1, min(i + 1 + m, len(s.c))):
        if (s.l[k] <= sl) if d > 0 else (s.h[k] >= sl):
            return 0, k
        if (s.h[k] >= tp) if d > 0 else (s.l[k] <= tp):
            return 1, k
    return -1, None


def check_labels() -> None:
    """Vectorised outcomes equal a plain bar-by-bar walk; both sides are balanced; no look-ahead."""
    market.use_candle_trades(True)
    cc = copy.deepcopy(ct.DEFAULTS)
    cc["max_bars"] = 40
    s = series(1200, 3)
    market.bar_features(s)
    first_ok = 96 - 1 + market.WARMUP
    C = ct.series_trades(s, 0, 2, cc, np.random.default_rng(7), first_ok, 96)
    n_long, n_short = int((C["dir"] > 0).sum()), int((C["dir"] < 0).sum())
    assert n_long == n_short > 300, (n_long, n_short)  # the same candles on both sides
    assert C["wide"].any() and not C["wide"].all()
    for j in range(len(C["y"])):
        i, d = int(C["end"][j]), int(C["dir"][j])
        dist = C["sl_atr"][j] * s.atr[i]
        y, k = brute(s, i, d, dist, C["rr"][j], 40)
        assert y == C["y"][j], (j, y, C["y"][j])
        if y >= 0:
            assert C["t1"][j] == s.t[k] + s.bar_seconds
            assert C["r"][j] == (C["rr"][j] if y else -1.0)
        else:
            assert abs(C["r"][j] - d * (s.c[i + 40] - s.c[i]) / dist) < 1e-5
        assert C["t0"][j] == s.t[i] + s.bar_seconds
    # the two sides of a pair share stop and take distances
    order = np.lexsort((C["dir"], C["pair"]))
    a, b = order[0::2], order[1::2]
    assert np.array_equal(C["pair"][a], C["pair"][b])
    assert np.array_equal(C["sl_atr"][a], C["sl_atr"][b]) and np.array_equal(C["rr"][a], C["rr"][b])
    # wide stops are beyond the 20-bar level on BOTH sides
    w = np.flatnonzero(C["wide"].astype(bool))
    for j in w[:200]:
        i = int(C["end"][j]); dist = C["sl_atr"][j] * s.atr[i]
        assert s.c[i] - dist < s.l[i - 19:i + 1].min() and s.c[i] + dist > s.h[i - 19:i + 1].max()
    # no look-ahead: changing the future does not change what is decided at candle i
    cut = 700
    s2 = series(1200, 3)
    s2.h[cut + 1:] *= 1.5; s2.l[cut + 1:] *= 0.5; s2.c[cut + 1:] *= 1.1
    market.bar_features(s2)
    C2 = ct.series_trades(s2, 0, 2, cc, np.random.default_rng(7), first_ok, 96)
    def decided(c):  # what is fixed at the decision candle: stop, take, inputs
        return {(int(e), int(d)): (x, r, sp, ro, w) for e, d, x, r, sp, ro, w in
                zip(c["end"], c["dir"], c["sl_atr"], c["rr"], c["spread_atr"], c["room"], c["wide"]) if e <= cut}
    old, new = decided(C), decided(C2)
    assert all(old[k] == new[k] for k in set(old) & set(new)) and len(set(old) & set(new)) > 100
    # day range: the vectorised version equals the original loop
    room, avg = ct.daily_range_stats(s)
    assert np.allclose(room, market.day_range_used(s)) and (avg[-1] > 0)
    f = ct.features(C, np.arange(10))
    names = market.SIGNAL_FEATURES
    assert f.shape == (10, len(names)) and f[:, names.index("kind_candle_trade")].all()
    assert np.allclose(f[:, names.index("tp1_dist_atr")] / f[:, names.index("sl_dist_atr")], f[:, names.index("reward_risk")])
    market.use_candle_trades(False)
    assert "kind_candle_trade" not in market.SIGNAL_FEATURES  # default schema is untouched


def check_simulation_and_gate() -> None:
    C = {k: np.zeros(0) for k in ct.FIELDS}
    n = 400
    rnd = np.random.default_rng(0)
    t0 = np.repeat(np.arange(n) * 1800.0, 2) + 1767571200.0  # a Monday
    d = np.tile([1.0, -1.0], n)
    up_week = ct.week_of(t0) == ct.week_of(t0[:1])[0]
    good = np.where(up_week, d > 0, d < 0)  # longs win in the first week, shorts later
    C.update(sid=np.zeros(2 * n), end=np.arange(2 * n), dir=d, rr=np.full(2 * n, 2.0), cost=np.full(2 * n, 0.05),
             r=np.where(good, 2.0, -1.0), t0=t0, t1=t0 + 900, pair=np.repeat(np.arange(n), 2),
             y=good.astype(float), iv=np.full(2 * n, 2), public=np.zeros(2 * n), wide=np.zeros(2 * n),
             sl_atr=np.ones(2 * n), spread_atr=np.zeros(2 * n), room=np.zeros(2 * n))
    rows = np.arange(2 * n)
    weeks = sorted(set(ct.week_of(t0).tolist()))
    regimes = {(0, weeks[0]): "up", **{(0, w): "down" for w in weeks[1:]}}
    g = dict(ct.DEFAULTS["gate"], min_trades=50, min_regime_weeks=1)
    # a model that sees the right side
    p = np.where(good, 0.7, 0.2) + rnd.normal(0, 0.01, 2 * n)
    thr, _ = ct.choose_threshold(C, rows, p, 30)
    rep = ct.report(ct.simulate(C, rows, p, thr), regimes)
    assert rep["trades"] == n and abs(rep["mean_R"] - 1.95) < 1e-9, rep
    assert rep["by_week_direction"]["up"]["long_preferred_share"] == 1.0
    assert rep["by_week_direction"]["down"]["long_preferred_share"] == 0.0
    # the 27.11 failure: short on every candle. It earns in the down weeks and still must not pass.
    p_short = np.where(d < 0, 0.7, 0.2)
    rep_s = ct.report(ct.simulate(C, rows, p_short, 0.0), regimes)
    res = ct.gate(rep_s, g)
    assert rep_s["long_share"] == 0.0 and not res["passed"], res
    assert {"both_sides_traded", "side_follows_the_market", "not_losing_in_up_weeks"} <= set(res["failed"]), res
    assert ct.gate(rep, dict(g, long_share=[0.1, 0.9]))["passed"]
    assert not ct.gate(rep, dict(g, min_regime_weeks=50))["passed"]  # a one-way test period proves nothing
    # one open trade per instrument: overlapping decisions are skipped
    C["t1"] = t0 + 3600
    assert len(ct.simulate(C, rows, p, 0.0)["R"]) == n // 2
    # spread-aware: with a spread bigger than the edge nothing is taken
    C["cost"] = np.full(2 * n, 5.0)
    assert len(ct.simulate(C, rows, p, 0.0)["R"]) == 0


def check_training() -> None:
    """End to end: a model trained with candle trades and the mirror; its scores are exactly symmetric."""
    tmp = Path(tempfile.mkdtemp())
    try:
        make_snapshot(tmp)
        cfg = tmp / "smoke.yaml"
        text = (ROOT / "configs/trading/nano.yaml").read_text()
        for a, b in (("max_steps: 3000", "max_steps: 40"), ("eval_interval: 100", "eval_interval: 20"),
                     ("experiments_dir: experiments/trading/nics-trading-nano", f"experiments_dir: {tmp / 'exp'}"),
                     ("min_signal_samples: 50", "min_signal_samples: 10"),
                     ("min_filtered_trades: 20", "min_filtered_trades: 5")):
            assert a in text, a
            text = text.replace(a, b)
        cfg.write_text(text)
        out = subprocess.run([sys.executable, str(ROOT / "scripts/train_trading.py"), "--config", str(cfg),
                              "--snapshot", str(tmp), "--experiment-id", "candles", "--candle-trades", "on"],
                             check=True, capture_output=True, text=True).stdout
        assert "CANDLE_GATE=" in out, out[-2000:]
        rel = tmp / "exp" / "candles" / "release"
        metrics = json.loads((rel / "metrics.json").read_text())
        man = json.loads((rel / "training-manifest.json").read_text())
        c = man["split"]["candle_trades"]
        assert c["enabled"] and c["long"] == c["short"] > 1000, c
        assert c["train"] > 0 and c["val"] > 0 and c["test"] > 0 and c["train_public"] > 0, c
        assert {"15min", "1h", "1day"} <= set(c["train_by_timeframe"]), c
        assert "kind_candle_trade" in man["signal_features"]
        cm = metrics["candle"]
        assert "gate" in cm and isinstance(cm["gate"]["passed"], bool), cm
        assert cm["trader"]["test"]["candles"] > 0 and "by_week_direction" in cm["trader"]["test"], cm
        assert "val_score" in metrics and "signal" in metrics  # the usual report is still there

        # symmetric scoring: a long on the chart == a short on the mirrored chart, to the last digit
        from nics.common.config import load_config
        from nics.training import trading as T
        cf = load_config(cfg)
        model, _ = T.load_release(rel, cf)
        srs, H, S, _ = T.build_samples(cf, tmp, use_public=False)
        C = T.build_candles(cf, srs)
        win = T.Windows(srs, cf.data.window)
        rows = np.flatnonzero(C["dir"] > 0)[:64]
        x = win(C["sid"][rows].astype(np.int64), C["end"][rows].astype(np.int64))
        f = ct.features(C, rows)

        class W:  # serves prepared windows
            def __init__(self, a): self.a = a
            def __call__(self, sid, end): return self.a[sid]
        ar = np.arange(len(rows))
        p_long = T.predict_rows(model, W(x), ar, ar, f, symmetric=True)
        p_mirror_short = T.predict_rows(model, W(mirror.mirror_windows(x)), ar, ar,
                                        mirror.mirror_setup_features(f), symmetric=True)
        assert np.allclose(p_long, p_mirror_short, atol=1e-6), np.abs(p_long - p_mirror_short).max()
        print("candle training smoke passed:", json.dumps(cm["gate"]["failed"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_walkforward() -> None:
    """Week-by-week check: each week's model is trained only on earlier data."""
    tmp = Path(tempfile.mkdtemp())
    try:
        snap = tmp / "snap"
        snap.mkdir()
        make_snapshot(snap, bars=7000)  # about 10 weeks of 15-minute candles
        cfg = tmp / "wf.yaml"
        text = (ROOT / "configs/trading/nano.yaml").read_text()
        for a, b in (("max_steps: 3000", "max_steps: 20"), ("eval_interval: 100", "eval_interval: 10"),
                     ("experiments_dir: experiments/trading/nics-trading-nano", f"experiments_dir: {tmp / 'exp'}"),
                     ("min_signal_samples: 50", "min_signal_samples: 10")):
            assert a in text, a
            text = text.replace(a, b)
        cfg.write_text(text)
        subprocess.run([sys.executable, str(ROOT / "scripts/candle_trader.py"), "walkforward", "--config", str(cfg),
                        "--snapshot", str(snap), "--weeks", "2"], check=True, capture_output=True, text=True)
        out = json.loads((tmp / "exp" / "shadow" / "candle_walkforward_last.json").read_text())
        assert len(out["weeks"]) == 2 and isinstance(out["gate"]["passed"], bool), out["text"]
        for w in out["weeks"]:
            man = json.loads((tmp / "exp" / w["experiment_id"] / "release" / "training-manifest.json").read_text())
            sp = man["split"]
            assert sp["test_from"][:19] == w["test_from"][:19] and sp["walk_forward"]["test_until"] == w["test_until"]
            assert sp["train_until"] < sp["test_from"]
        assert out["total"]["candles"] == sum(w["test"]["candles"] for w in out["weeks"])
        assert "Допуск" in out["text"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    check_mirror_rules()
    check_labels()
    check_simulation_and_gate()
    check_training()
    check_walkforward()
    print("CANDLE TRADES TESTS PASSED (synthetic data, results meaningless)")


if __name__ == "__main__":
    main()
