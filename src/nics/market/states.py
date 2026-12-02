"""States of the market: does the model see states, not candles? (research program, stage 3)

Two ways to name the state of a market at a bar, both using only bars closed by then:

  hand-made   five states from two plain measures of the last 20 bars: how straight price moved
              (net move / path travelled) and how wide the bars are against the usual width:
              unstable, trend up, trend down, transition, range.
  learned     the model's own summary of the window (the encoder output Z, the vector every head
              reads) is cut into K groups by k-means fitted on the TRAINING period only. Nobody
              tells the model what a state is; a group is just "windows the model sees alike".

A way of naming states is worth something only if states differ in what happens NEXT. So each
is judged on bars it has never seen (the test period): for every state, the average later
outcome is taken from the training period, then used as the forecast for the test bars in that
state. `explained` is how much of the spread of real outcomes this removes, against one average
for all bars of the same timeframe (1 - squared error / squared error of that average):
  > 0  the states separate what comes next; 0 or below: they do not.
Outcomes: size of the move after N bars (|move| in ATR: later volatility) and the move itself
(direction). The same test on shuffled state labels shows what chance gives.

Honest limits: neighbouring bars overlap, so numbers are optimistic about their own precision;
a state that predicts later volatility says nothing about direction; this is research, nothing
here is sent anywhere or changes any model in use.
"""
from __future__ import annotations

import numpy as np

HAND_STATES = ["unstable", "trend_up", "trend_down", "transition", "range"]
PARAMS = dict(k=6, lookback=20, usual=100, unstable=1.5, trend=0.35, transition=0.2, iters=40, permutations=20)


def hand_states(s, P: dict | None = None) -> np.ndarray:
    """State index (into HAND_STATES) for every bar of a series, -1 while there is too little history.
    Uses bars up to and including the bar itself (the bar is closed when the state is read)."""
    P = {**PARAMS, **(P or {})}
    n, lb, us = len(s.c), int(P["lookback"]), int(P["usual"])
    out = np.full(n, -1, dtype=np.int64)
    if n <= max(lb, us):
        return out
    c = np.asarray(s.c, float)
    step = np.abs(np.diff(c, prepend=c[0]))
    path = np.convolve(step, np.ones(lb), "full")[:n]  # travelled over the last lb bars
    net = np.zeros(n)
    net[lb:] = c[lb:] - c[:-lb]
    eff = np.divide(np.abs(net), path, out=np.zeros(n), where=path > 0)
    width = np.asarray(s.h, float) - np.asarray(s.l, float)
    csum = np.concatenate([[0.0], np.cumsum(width)])
    recent = (csum[lb:] - csum[:-lb]) / lb          # mean width of bars i-lb+1..i, for i >= lb-1
    usual = (csum[us:] - csum[:-us]) / us
    ratio = np.zeros(n)
    i0 = us - 1
    ratio[i0:] = np.divide(recent[i0 - (lb - 1):], usual, out=np.zeros(n - i0), where=usual > 0)
    idx = np.arange(max(lb, us), n)
    e, r, d = eff[idx], ratio[idx], np.sign(net[idx])
    st = np.full(len(idx), HAND_STATES.index("range"))
    st[e > P["transition"]] = HAND_STATES.index("transition")
    st[(e > P["trend"]) & (d > 0)] = HAND_STATES.index("trend_up")
    st[(e > P["trend"]) & (d < 0)] = HAND_STATES.index("trend_down")
    st[r > P["unstable"]] = HAND_STATES.index("unstable")
    out[idx] = st
    return out


def kmeans(X: np.ndarray, k: int, iters: int = 40, seed: int = 0) -> np.ndarray:
    """Plain k-means with k-means++ starts. Returns the centres (k, dim)."""
    rng = np.random.default_rng(seed)
    centres = [X[rng.integers(len(X))]]
    d2 = ((X - centres[0]) ** 2).sum(1)
    for _ in range(1, k):
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
        d2 = np.minimum(d2, ((X - centres[-1]) ** 2).sum(1))
    C = np.array(centres, dtype=np.float64)
    for _ in range(iters):
        lab = assign(X, C)
        new = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(new, C, atol=1e-6):
            break
        C = new
    return C


def assign(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    d = (X ** 2).sum(1, keepdims=True) - 2 * X @ C.T + (C ** 2).sum(1)
    return d.argmin(1)


def explained(lab_tr, y_tr, grp_tr, lab_te, y_te, grp_te, min_n: int = 30) -> dict:
    """Out-of-sample share of the spread of y removed by knowing the state (see the module text).
    grp = timeframe of the bar: the reference is one training average per timeframe, and a state's
    average is taken per timeframe too, so states cannot win by merely knowing the timeframe."""
    ok_tr, ok_te = ~np.isnan(y_tr), ~np.isnan(y_te)
    se_state, se_ref, n = 0.0, 0.0, 0
    for g in np.unique(grp_te[ok_te]):
        tr, te = ok_tr & (grp_tr == g), ok_te & (grp_te == g)
        if tr.sum() < min_n or te.sum() == 0:
            continue
        ref = y_tr[tr].mean()
        pred = np.full(te.sum(), ref)
        lt = lab_te[te]
        for v in np.unique(lt):
            m = tr & (lab_tr == v)
            if m.sum() >= min_n:
                pred[lt == v] = y_tr[m].mean()
        se_state += float(((y_te[te] - pred) ** 2).sum())
        se_ref += float(((y_te[te] - ref) ** 2).sum())
        n += int(te.sum())
    return {"n": n, "explained": round(1 - se_state / se_ref, 5) if se_ref > 0 else None}


def judge(lab_tr, lab_te, Y_tr, Y_te, grp_tr, grp_te, names: list[str], permutations: int = 20, seed: int = 0) -> dict:
    """For every outcome column: explained share on the test period, and what shuffled labels give."""
    rng = np.random.default_rng(seed)
    out = {}
    for j, name in enumerate(names):
        e = explained(lab_tr, Y_tr[:, j], grp_tr, lab_te, Y_te[:, j], grp_te)
        ch = []
        for _ in range(permutations):  # the same states, handed to bars at random in both periods
            e2 = explained(rng.permutation(lab_tr), Y_tr[:, j], grp_tr, rng.permutation(lab_te), Y_te[:, j], grp_te)["explained"]
            if e2 is not None:
                ch.append(e2)
        e["chance_max"] = round(float(max(ch)), 5) if ch else None
        e["beats_chance"] = bool(e["explained"] is not None and ch and e["explained"] > max(ch) and e["explained"] > 0)
        out[name] = e
    return out


def describe(lab_te, Y_te, names: list[str], hand_te=None) -> list[dict]:
    """What each state looked like on the test period: its share of bars, what followed it, and
    (for learned states) which hand-made state it mostly coincides with."""
    rows = []
    for v in np.unique(lab_te):
        m = lab_te == v
        row = {"state": int(v), "share": round(float(m.mean()), 4), "n": int(m.sum())}
        for j, name in enumerate(names):
            y = Y_te[m, j]
            y = y[~np.isnan(y)]
            row[name] = round(float(y.mean()), 4) if len(y) else None
        if hand_te is not None:
            h = hand_te[m]
            h = h[h >= 0]
            if len(h):
                top = int(np.bincount(h, minlength=len(HAND_STATES)).argmax())
                row["mostly"] = HAND_STATES[top]
                row["mostly_share"] = round(float((h == top).mean()), 3)
        rows.append(row)
    return rows


# Knowledge boundaries (research program, direction 4): how unlike the model's training bars is this bar,
# and does the forecast get worse where the bar is unfamiliar.
NOVELTY_BANDS = ["familiar", "less_familiar", "unfamiliar", "unknown"]
NOVELTY_EDGES = [0.5, 0.9, 0.99]  # shares of training bars that are closer to the rest of training than this


def novelty(Z: np.ndarray, ref: np.ndarray, k: int = 10, bs: int = 2000) -> np.ndarray:
    """Distance from every row of Z to its k-th nearest row of `ref` (summaries of training bars).
    Large = the model has seen nothing like this bar."""
    out = np.empty(len(Z))
    r2 = (ref ** 2).sum(1)
    for a in range(0, len(Z), bs):
        z = Z[a:a + bs]
        d = np.maximum((z ** 2).sum(1, keepdims=True) - 2 * z @ ref.T + r2, 0.0)
        out[a:a + bs] = np.sqrt(np.partition(d, k - 1, axis=1)[:, k - 1])
    return out


def novelty_bands(nov: np.ndarray, calib: np.ndarray) -> np.ndarray:
    """Band index (into NOVELTY_BANDS) for every bar. `calib` = novelty of training bars that were NOT
    in the reference set: the edges are their quantiles, so 'unknown' means further from training
    than 99 % of training bars themselves."""
    return np.searchsorted(np.quantile(calib, NOVELTY_EDGES), nov, side="right")


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def rank_corr_chance(a: np.ndarray, b: np.ndarray, permutations: int = 200, seed: int = 0) -> dict:
    """Rank correlation with what shuffling gives: p = share of shuffles at least as far from zero."""
    rng = np.random.default_rng(seed)
    real = rank_corr(a, b)
    hits = sum(abs(rank_corr(a, rng.permutation(b))) >= abs(real) for _ in range(permutations))
    return {"corr": round(real, 4), "p": round((hits + 1) / (permutations + 1), 4), "n": int(len(a))}

