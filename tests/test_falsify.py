"""Offline test of the falsification engine (src/nics/market/falsify.py).

SYNTHETIC data, results meaningless. Checks that the attacks do what they say:
  - a dependence planted in every instrument, period and side survives;
  - pure noise fails the permutation test;
  - a dependence that lives in one instrument only fails "one_symbol";
  - a dependence that exists in one stretch of time only fails "periods";
  - a dependence with the opposite sign for longs and shorts fails "sides";
  - shuffled bars keep every bar and lose the order; an effect that comes only from the shape of
    the event bar is called mechanical, an effect that is not on shuffled charts is not;
  - the lookahead check catches a state that reads a future bar;
  - the correction over the whole ledger keeps fewer hypotheses than the per-set one.

  python tests/test_falsify.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from nics.market import discovery as dz  # noqa: E402
from nics.market import falsify as fz  # noqa: E402
from test_discovery import bars, series  # noqa: E402

NAMES = dz.feature_names(False)
COND = {"feature": "squeeze", "bucket": "high", "lo": 0.5, "hi": float("inf")}
H = {"rule": "breakout20_raw", "cond": COND}
P = {"permutations": 300}


def make(n, rng, effect):
    """Events of 8 instruments over 1000 days; effect(symbol, t, dir, inside) is added to noise."""
    ev = []
    for k in range(n):
        sym, t, d = f"S{k % 8}", float(k % 1000) * 86400, 1 if rng.random() < 0.5 else -1
        x = {name: float(rng.random()) for name in NAMES}
        ev.append({"symbol": sym, "t": t, "dir": d, "bar": k, "x": x,
                   "r": float(rng.normal(0, 1) + effect(sym, t, d, x["squeeze"] > 0.5))})
    return ev


def failed(ev):
    return fz.falsify(H, ev, 500 * 86400, False, None, P)["failed"]


def main() -> None:
    rng = np.random.default_rng(0)
    real = fz.falsify(H, make(8000, rng, lambda s, t, d, m: 0.5 * m), 500 * 86400, False, None, P)
    assert real["survived"] and real["failed"] == [] and 0.35 < real["effect_late"] < 0.65, real
    assert "permutation" in failed(make(8000, rng, lambda s, t, d, m: 0.0))
    one = failed(make(8000, rng, lambda s, t, d, m: 2.0 * m * (s == "S3")))
    assert "one_symbol" in one, one
    assert "periods" in failed(make(8000, rng, lambda s, t, d, m: 1.5 * m * (t >= 880 * 86400)))
    assert "sides" in failed(make(8000, rng, lambda s, t, d, m: (0.9 if d > 0 else -0.3) * m))

    # the same bars in a random order
    s = series(bars(1500, 3))
    z = fz.shuffle_bars(s, np.random.default_rng(1))
    shape = lambda q: np.sort(np.round(np.log(q.h / q.o) - np.log(q.l / q.o), 9))  # noqa: E731
    assert np.allclose(shape(s), shape(z)) and not np.allclose(s.c, z.c) and np.array_equal(s.t, z.t)
    assert (z.h >= np.maximum(z.o, z.c) - 1e-9).all() and (z.l <= np.minimum(z.o, z.c) + 1e-9).all()

    # mechanical effect: the outcome depends only on the shape of the event bar, so it stays on shuffled charts
    many = [series(bars(2500, 10 + k), f"S{k}") for k in range(4)]

    def by_shape(q, rule):
        ev = dz.events(q, rule)
        for e in ev:
            e["r"] = float(2.0 * (e["x"]["close_pos"] - 0.5))
        return ev

    def no_effect(q, rule):
        ev = dz.events(q, rule)
        g = np.random.default_rng(len(q.c) + int(q.c[-1] * 1000) % 1000)
        for e in ev:
            e["r"] = float(g.normal(0, 1))
        return ev
    cp = {"feature": "close_pos", "bucket": "high", "lo": 0.8, "hi": float("inf")}
    mech = fz.check_shuffled_bars(many, "breakout20_raw", cp, False, 0.4, 0.5, 0, 30, by_shape)
    assert not mech["passed"] and mech["effect_on_shuffled"] > 0.2, mech
    clean = fz.check_shuffled_bars(many, "breakout20_raw", cp, False, 0.4, 0.5, 0, 30, no_effect)
    assert clean["passed"], clean

    # lookahead: an honest state passes, a state that reads the next bar is caught
    ok = fz.check_lookahead(many, "breakout20_raw", cp, 3, 40, 0)
    assert ok["passed"] and ok["events_checked"] > 20, ok

    def leaky(q, rule):
        ev = dz.events(q, rule)
        for e in ev:
            j = min(e["bar"] + 60, len(q.c) - 1)  # a "feature" that depends on where the chart ends up
            e["x"]["close_pos"] = float(q.c[-1] / q.c[j])
        return ev
    bad = fz.check_lookahead(many, "breakout20_raw", cp, 3, 40, 0, leaky)
    assert not bad["passed"] and bad["differ"] > 0, bad

    # the whole ledger at once is stricter than one set
    rows = [{"id": f"h{k}", "p": 0.004, "verdict": "confirmed"} for k in range(3)] + \
           [{"id": f"n{k}", "p": 0.6, "verdict": "not_confirmed"} for k in range(200)] + [{"id": "x", "p": None, "verdict": "no_effect_early"}]
    assert fz.ledger_fdr(rows, 0.10) == set()            # 0.004 does not survive 203 hypotheses
    assert fz.ledger_fdr(rows[:3] + rows[-1:], 0.10) == {"h0", "h1", "h2"}
    print("falsify: OK")


if __name__ == "__main__":
    main()
