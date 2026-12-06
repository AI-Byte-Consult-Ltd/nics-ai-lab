"""NICS Trading: shared pipeline used by train / eval / shadow scoring / self-learning.

  build_samples  -> horizon samples (every candle series) + trade setups (every source,
                    plus methodology setups generated on history), all labelled
  make_splits    -> train / val / test by wall-clock time (boundaries from broker data)
  final_metrics  -> metrics on val / test, by timeframe and setup kind, with test_score
  load_release   -> a trained model back from release/ (checks the feature schema)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from nics.market import candle_trades
from nics.market import experience
from nics.market import data as market
from nics.market import methods as methodologies
from nics.market import mirror
from nics.market import trend_context
from nics.models.trading.model import NicsTradingConfig, NicsTradingModel

VOL_COL = market.BAR_FEATURES.index("vol_z")


def iso(t: float) -> str:
    return datetime.fromtimestamp(float(t), timezone.utc).isoformat()


class Windows:
    """Builds input windows lazily from (series index, end bar) pairs, so millions of
    candles fit in laptop memory."""

    def __init__(self, series, length):
        self.series, self.length = series, length

    def __call__(self, sid: np.ndarray, end: np.ndarray) -> np.ndarray:
        out = np.empty((len(sid), self.length, len(market.BAR_FEATURES)), dtype=np.float32)
        for n, (k, i) in enumerate(zip(sid, end)):
            s = self.series[k]
            a = i - self.length + 1
            out[n] = s.feats[a:i + 1]
            v = s.v[a:i + 1]
            sd = v.std()
            out[n, :, VOL_COL] = (v - v.mean()) / sd if sd > 0 else 0.0
        return out


# The whole result of a trade as numbers the outcome head learns (trial since 0.28.0). All in units
# of the trade's own risk, measured in the trade direction, so a mirrored chart gives the same numbers.
#   mfe_r        furthest move for the trade until the result (capped)
#   mae_r        furthest move against it until the result
#   time_share   candles until the result / candles allowed
#   after_best_r furthest move for the trade in the day AFTER the result (a stopped trade that
#                then reaches its target shows up here). Known later than the label: see `ta`.
OUTCOME_NAMES = ["mfe_r", "mae_r", "time_share", "after_best_r"]
OUTCOME_CAP = 4.0
_OUTCOMES = {"on": None}  # None = follow the config


def use_outcomes(on: bool | None) -> None:
    _OUTCOMES["on"] = on


def outcomes_on(cfg) -> bool:
    if _OUTCOMES["on"] is not None:
        return bool(_OUTCOMES["on"])
    return bool((cfg.get("outcomes") or {}).get("enabled", False))


def outcome_targets(s, k0: int, st: dict, max_bars: int, known: tuple | None = None) -> tuple[list[float], float]:
    """(targets in OUTCOME_NAMES order, time when the last of them became known)."""
    day = max(1, int(86400 // s.bar_seconds))
    o = experience.path_outcome(s, k0, st["direction"], st["entry"], st["sl"], st["tp1"], max_bars, {"after_bars": day},
                                known=known)
    nan = float("nan")
    if o["tp1_first"] is None:
        return [nan] * len(OUTCOME_NAMES), float("inf")
    k_end = k0 + o["bars_to_result"] - 1
    after, ta = nan, float("inf")
    if o["after_best_r"] is not None:
        after = float(np.clip(o["after_best_r"], -OUTCOME_CAP, OUTCOME_CAP))
        ta = float(s.t[k_end + day] + s.bar_seconds)
    return [min(o["mfe_r"], OUTCOME_CAP), min(o["mae_r"], OUTCOME_CAP), o["bars_to_result"] / max_bars, after], ta


# Forecast with uncertainty (research program stage 2, trial since 0.29.0): the move of the close
# after FORECAST_HORIZONS bars, in ATR of the last closed bar, as FORECAST_QUANTILES levels.
FORECAST_HORIZONS = [5, 15, 30]
FORECAST_QUANTILES = [0.1, 0.5, 0.9]
FORECAST_CAP = 20.0  # ATR; a broken tick must not dominate the loss
_FORECAST = {"on": None}  # None = follow the config


def use_forecast(on: bool | None) -> None:
    _FORECAST["on"] = on


def forecast_on(cfg) -> bool:
    if _FORECAST["on"] is not None:
        return bool(_FORECAST["on"])
    return bool((cfg.get("forecast") or {}).get("enabled", False))


def forecast_targets(s, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For bars idx of one series: (moves after each horizon in ATR, time each became known).
    A horizon that runs past the end of the data is NaN / inf."""
    y = np.full((len(idx), len(FORECAST_HORIZONS)), np.nan, dtype=np.float32)
    t = np.full((len(idx), len(FORECAST_HORIZONS)), np.inf)
    for j, h in enumerate(FORECAST_HORIZONS):
        ok = idx + h < len(s.c)
        k = idx[ok]
        y[ok, j] = np.clip((s.c[k + h] - s.c[k]) / s.atr[k], -FORECAST_CAP, FORECAST_CAP)
        t[ok, j] = s.t[k + h] + s.bar_seconds
    return y, t


def train_forecast(H, q1: float) -> np.ndarray:
    """Forecast targets a model may learn from when training ends at q1 (later ones are hidden)."""
    y = H["fy"].copy()
    y[H["ft"] >= q1] = np.nan
    return y


@torch.no_grad()
def predict_forecast(model, win, H, rows: np.ndarray, bs=512) -> np.ndarray:
    """(rows, horizons, quantiles), quantile levels sorted so that they never cross."""
    model.eval()
    out = []
    for k in range(0, len(rows), bs):
        r = rows[k:k + bs]
        q = model.forward_bar(torch.from_numpy(win(H["sid"][r], H["end"][r])))[1]
        out.append(torch.sort(q.view(len(r), len(FORECAST_HORIZONS), len(FORECAST_QUANTILES)), dim=-1).values.numpy())
    model.train()
    return np.concatenate(out) if out else np.zeros((0, len(FORECAST_HORIZONS), len(FORECAST_QUANTILES)), dtype=np.float32)


def forecast_val_loss(model, win, H, rows: np.ndarray, until: float) -> float | None:
    """Mean pinball loss on validation rows, only targets known before `until` (the test start)."""
    if len(rows) == 0:
        return None
    pred, true = predict_forecast(model, win, H, rows), H["fy"][rows].copy()
    true[H["ft"][rows] >= until] = np.nan
    ok = ~np.isnan(true)
    if not ok.any():
        return None
    q = np.array(FORECAST_QUANTILES)
    d = true[..., None] - pred
    return float(np.maximum(q * d, (q - 1) * d)[ok].mean())


def _pinball(pred: np.ndarray, y: np.ndarray) -> float:
    q = np.array(FORECAST_QUANTILES)
    d = y[:, None] - pred
    return float(np.maximum(q * d, (q - 1) * d).mean())


def forecast_metrics(model, win, H, h_tr, mask, q1: float, until: float | None = None, cap: int = 30000, seed: int = 0) -> dict:
    """The forecast on `mask` against a forecast without knowledge (the same three levels for
    every bar of a timeframe: the quantiles of the training moves of that timeframe).
    skill > 0 = lower pinball loss than that; in_band = share of real moves between the lowest and
    the highest level (the honest value is the distance between those two quantile levels).
    until: only targets known before this time count (validation must not look into the test)."""
    if model.forecast_head is None or not mask.any():
        return {"n": 0}
    rows = np.flatnonzero(mask)
    if len(rows) > cap:
        rows = np.sort(np.random.default_rng(seed).choice(rows, cap, replace=False))
    pred, true, iv = predict_forecast(model, win, H, rows), H["fy"][rows].copy(), H["iv"][rows]
    if until is not None:
        true[H["ft"][rows] >= until] = np.nan
    ytr, ivtr = train_forecast(H, q1)[h_tr], H["iv"][h_tr]
    want = FORECAST_QUANTILES[-1] - FORECAST_QUANTILES[0]
    out = {"n": int(len(rows)), "quantiles": FORECAST_QUANTILES, "band_should_hold": round(want, 2), "by_horizon": {}}

    def measure(sel, j):
        """(pinball model, pinball no knowledge, in band model, in band no knowledge, n) or None."""
        pm, pn, bm, bn, n = 0.0, 0.0, 0.0, 0.0, 0
        for v in np.unique(iv[sel]):
            ok = sel & (iv == v) & ~np.isnan(true[:, j])
            ref = ytr[ivtr == v, j]
            ref = ref[~np.isnan(ref)]
            if ok.sum() == 0 or len(ref) < 100:
                continue
            naive = np.quantile(ref, FORECAST_QUANTILES)
            y, p, k = true[ok, j], pred[ok, j], int(ok.sum())
            pm += _pinball(p, y) * k; pn += _pinball(np.broadcast_to(naive, p.shape), y) * k
            bm += float(((y >= p[:, 0]) & (y <= p[:, -1])).sum()); bn += float(((y >= naive[0]) & (y <= naive[-1])).sum())
            n += k
        if n < 50:
            return None
        return {"n": n, "pinball": round(pm / n, 4), "no_knowledge_pinball": round(pn / n, 4),
                "skill": round(1 - pm / pn, 4) if pn > 0 else None,
                "in_band": round(bm / n, 4), "no_knowledge_in_band": round(bn / n, 4)}

    everything = np.ones(len(rows), bool)
    for j, h in enumerate(FORECAST_HORIZONS):
        m = measure(everything, j)
        if m:
            m["by_timeframe"] = {market.INTERVALS[int(v)]: x for v in np.unique(iv)
                                 if (x := measure(iv == v, j)) is not None}
            out["by_horizon"][str(h)] = m
    return out


def setup_features(st: dict, s, i: int, room: np.ndarray) -> list[float]:
    a = s.atr[i]
    risk = abs(st["entry"] - st["sl"])
    sl_d, tp_d = risk / a, abs(st["tp1"] - st["entry"]) / a

    def rr(tp):
        return abs(tp - st["entry"]) / risk if tp and risk > 0 else 0.0

    conf, opp, tech = st.get("confidence"), st.get("opportunity"), st.get("technical")
    has = any(v is not None for v in (conf, opp, tech))
    strat = st.get("strategy") or ""
    return ([st["direction"], st["direction"] * (st["entry"] - s.c[i]) / a, sl_d, tp_d, tp_d / sl_d,
             s.spread[i] / a, float(room[i]), rr(st.get("tp2")), rr(st.get("tp3")),
             (conf or 0) / 100, (opp or 0) / 100, float(np.clip((tech or 0) / 10, -2, 2)), float(has)]
            + [1.0 if st["kind"] == k else 0.0 for k in market.SETUP_KINDS]
            + [1.0 if strat == v else 0.0 for v in market.STRATEGIES]
            + [1.0 if strat and strat not in market.STRATEGIES else 0.0])


def build_samples(cfg, snapshot: Path, use_public: bool, label_setups: bool = True, mirror_scanner: bool = False):
    """mirror_scanner=True adds, for every scanner signal, the same idea in the opposite
    direction (id "<id>|mirror"): used only by the direction shadow test, never in training."""
    d = cfg.data
    ivcfg = dict(d.intervals)
    series = market.load_series(snapshot, use_public=use_public, intervals=list(ivcfg))
    if not series:
        sys.exit(f"No candles in {snapshot} for intervals {list(ivcfg)}.")
    market.use_trend_context(bool((cfg.get("trend_context") or {}).get("enabled", False)))  # no-op if a model locked it
    market.use_add_ons(bool((cfg.get("add_ons") or {}).get("enabled", False)))  # same rule
    market.use_candle_trades(bool((cfg.get("candle_trades") or {}).get("enabled", False)))  # same rule
    if market.trend_context_on():
        # daily candles for the context even when this run trains on other timeframes only
        extra = [] if "1day" in ivcfg else market.load_series(snapshot, use_public=use_public, intervals=["1day"])
        real = trend_context.CACHE.parents[1] / "market"  # data/market/<date>: nightly snapshots
        save_to = trend_context.CACHE if real in snapshot.resolve().parents else None
        trend_context.prepare(series + extra, save_to=save_to)
    first_ok = d.window - 1 + market.WARMUP  # every feature is ready from here

    H = {k: [] for k in ("sid", "end", "y", "t0", "t1", "iv", "public", "fy", "ft")}
    inventory = {}
    for k, s in enumerate(series):
        f, a = market.bar_features(s)
        c = ivcfg[s.interval]
        stride, hz = int(c["stride"]), int(c["horizon"])
        idx = np.arange(first_ok, len(s.c) - hz, stride)
        inventory[s.key] = {"bars": int(len(s.c)), "from": iso(s.t[0]), "to": iso(s.t[-1])}
        if len(idx) == 0:
            continue
        ok = (a[idx] > 0) & ~np.isnan(f[idx - d.window + 1]).any(axis=1)
        idx = idx[ok]
        move = (s.c[idx + hz] - s.c[idx]) / a[idx]
        y = np.where(move < -d.flat_atr, 0, np.where(move > d.flat_atr, 2, 1))
        bs = s.bar_seconds
        H["sid"].append(np.full(len(idx), k)); H["end"].append(idx); H["y"].append(y)
        H["t0"].append(s.t[idx] + bs); H["t1"].append(s.t[idx + hz] + bs)
        H["iv"].append(np.full(len(idx), market.INTERVALS.index(s.interval)))
        H["public"].append(np.full(len(idx), s.public))
        fy, ft = forecast_targets(s, idx)
        H["fy"].append(fy); H["ft"].append(ft)
        inventory[s.key]["horizon_samples"] = int(len(idx))
    H = {k: np.concatenate(v) if v else np.array([]) for k, v in H.items()}

    # Trade setups from every source + methodologies, labelled from broker candles of one timeframe.
    sig_iv = d.signal_interval
    broker = {s.symbol: (k, s) for k, s in enumerate(series) if not s.public and s.interval == sig_iv}
    room = {sym: market.day_range_used(s) for sym, (_, s) in broker.items()}
    setups, skipped = market.load_setups(snapshot, set(broker))
    setups, rb = market.rebase_foreign(setups, {sym: s for sym, (_, s) in broker.items()})
    for why, n in rb.items():
        if why != "shifted" and n:
            skipped[f"own_trade:{why}"] = skipped.get(f"own_trade:{why}", 0) + n
    mcfg = cfg.get("methods") or {}
    if mcfg.get("enabled", True):
        gen = methodologies.generate(series, set(mcfg.get("intervals", ["1h", "4h"])), market.WARMUP,
                                     int(mcfg.get("cooldown_bars", 6)), public=bool(mcfg.get("on_public", True)),
                                     add_ons=market.add_ons_on())
        # broker-timeframe setups are labelled on broker candles; public-history setups on their own series
        setups += [st for st in gen if st["symbol"] in broker or series[st["series"]].public]
    if mirror_scanner:
        setups += [market.mirror_setup(st) for st in setups if st["kind"].startswith("scanner")]
    tracker = market.recorded_tp1(snapshot)
    S = {k: [] for k in ("sid", "end", "f", "y", "t0", "t1", "rr", "cost", "kind", "id", "public", "o", "ta")}
    max_hours = d.signal_max_bars * market.INTERVAL_SECONDS[sig_iv] / 3600
    agree = {"n": 0, "same": 0}

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    for st in setups:
        pub = "series" in st and series[st["series"]].public
        if pub:
            k = st["series"]; s = series[k]
            if k not in room:
                room[k] = market.day_range_used(s)
        else:
            k, s = broker[st["symbol"]]
        sroom = room[k] if pub else room[st["symbol"]]
        max_bars = max(1, int(max_hours * 3600 / s.bar_seconds)) if pub else d.signal_max_bars
        a = s.atr
        i = market.last_closed_bar(s, st["t"])  # window = bars CLOSED at setup time
        if i < first_ok or not a[i] > 0 or np.isnan(s.feats[i - d.window + 1:i + 1]).any():
            skip(f"{st['kind']}:no_window")
            continue
        y, t1 = -1, np.inf
        o, ta = [float("nan")] * len(OUTCOME_NAMES), np.inf
        if label_setups:
            k0 = int(np.searchsorted(s.t, st["t"], side="left"))  # outcome from the bar in progress on
            y, k_end = market.signal_outcome(s, k0, st["direction"], st["sl"], st["tp1"], max_bars)
            if y is None:
                skip(f"{st['kind']}:no_outcome_yet")
                continue
            t1 = s.t[k_end] + s.bar_seconds
            o, ta = outcome_targets(s, k0, st, max_bars, known=(y, k_end))
            if st["id"] in tracker:
                agree["n"] += 1; agree["same"] += int(tracker[st["id"]] == y)
        f = setup_features(st, s, i, sroom)
        S["sid"].append(k); S["end"].append(i); S["y"].append(y); S["f"].append(f)
        S["t0"].append(st["t"]); S["t1"].append(t1)
        S["rr"].append(f[4]); S["cost"].append(f[5] / f[2])  # round-trip spread in R
        S["kind"].append(st["kind"]); S["id"].append(st["id"]); S["public"].append(pub)
        S["o"].append(o); S["ta"].append(ta)
    S = {k: np.array(v, dtype=np.float32 if k in ("f", "o") else None) for k, v in S.items()}
    if len(S["f"]) == 0:
        S["f"] = np.zeros((0, len(market.SIGNAL_FEATURES)), dtype=np.float32)
        S["o"] = np.zeros((0, len(OUTCOME_NAMES)), dtype=np.float32)
    return series, H, S, {"skipped": skipped, "tracker_agreement": agree, "inventory": inventory}


def build_candles(cfg, series) -> dict:
    """Candle trades (both sides on every sampled candle) for the series of build_samples.
    Empty when the candle-trade schema is off (config, or the manifest of a loaded model)."""
    if not market.candle_trades_on():
        return candle_trades.empty()
    cc = candle_trades.settings(cfg)
    first_ok = cfg.data.window - 1 + market.WARMUP
    return candle_trades.generate(series, cc, first_ok, cfg.data.window, seed=int(cfg.get("seed", 0)))


def candle_splits(C, q1, q2, test_until=None):
    """(train, val, test) masks for candle trades: same time rule as everything else. Public
    history only teaches. Train and val masks are for the take/stop head (resolved trades);
    the *_all masks also hold time exits, for the trading simulation."""
    if len(C["y"]) == 0:
        z = np.zeros(0, bool)
        return {"train": z, "val": z, "test": z, "val_all": z, "test_all": z}
    tr, va, te = market.apply_split(C["t0"], C["t1"], q1, q2)
    if test_until is not None:
        te = te & (C["t0"] < test_until)
    own, res = ~C["public"].astype(bool), C["y"] >= 0
    return {"train": tr & res, "val": va & own & res, "test": te & own & res,
            "val_all": va & own, "test_all": te & own}


def make_splits(H, S, fractions, bounds=None, test_until=None):
    """Boundaries come from OUR broker data; public history before them is training data.
    bounds=(q1, q2) sets them by hand and test_until ends the test period (walk-forward)."""
    own = ~H["public"].astype(bool)
    q1, q2 = bounds or market.split_bounds(H["t0"][own] if own.any() else H["t0"], tuple(fractions))
    h = market.apply_split(H["t0"], H["t1"], q1, q2)
    s = market.apply_split(S["t0"], S["t1"], q1, q2) if len(S["y"]) else (np.zeros(0, bool),) * 3
    if test_until is not None:
        h = (h[0], h[1], h[2] & (H["t0"] < test_until))
        if len(S["y"]):
            s = (s[0], s[1], s[2] & (S["t0"] < test_until))
    if len(S["y"]) and "public" in S:  # public-history setups only teach; val/test = our own setups
        pub = S["public"].astype(bool)
        s = (s[0], s[1] & ~pub, s[2] & ~pub)
    if len(S["y"]) and "kind" in S:  # add-on setups only teach, so validation is the same set with or without them
        add = S["kind"] == market.ADDON_KIND
        s = (s[0], s[1] & ~add, s[2] & ~add)
    return h, s, (q1, q2), own


def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def r_per_trade(y, rr, cost):
    """Realised R per trade: TP1 = +reward/risk, SL = -1, both minus spread cost."""
    return np.where(y == 1, rr, -1.0) - cost


@torch.no_grad()
def eval_horizon(model, win, H, mask, bs=512):
    sid, end, y = H["sid"][mask], H["end"][mask], H["y"][mask].astype(np.int64)
    if len(y) == 0:
        return {"n": 0}
    model.eval()
    loss_sum, correct = 0.0, 0
    for k in range(0, len(y), bs):
        xb, yb = torch.from_numpy(win(sid[k:k + bs], end[k:k + bs])), torch.from_numpy(y[k:k + bs])
        logits, loss = model.forward_horizon(xb, yb)
        loss_sum += loss.item() * len(yb); correct += (logits.argmax(-1) == yb).sum().item()
    model.train()
    n = len(y)
    return {"n": int(n), "loss": loss_sum / n, "accuracy": correct / n,
            "majority_baseline": float(np.bincount(y, minlength=3).max() / n)}


@torch.no_grad()
def predict_rows(model, win, sid, end, feats, symmetric=False, bs=512):
    """P(take before stop) for setups given as (series, last bar, signal features); `feats` is
    a matrix or a function chunk -> matrix. symmetric=True also scores every setup on the
    mirrored chart (as the opposite side) and averages the two logits, so a long here and a
    short on the mirrored chart always get the same score (nics.market.mirror)."""
    model.eval()
    out = []
    for k in range(0, len(sid), bs):
        x = win(sid[k:k + bs], end[k:k + bs])
        f = feats(slice(k, k + bs)) if callable(feats) else feats[k:k + bs]
        logit, _ = model.forward_signal(torch.from_numpy(x), torch.from_numpy(f))
        if symmetric:
            l2, _ = model.forward_signal(torch.from_numpy(mirror.mirror_windows(x)),
                                         torch.from_numpy(mirror.mirror_setup_features(f)))
            logit = (logit + l2) / 2
        out.append(torch.sigmoid(logit).numpy())
    model.train()
    return np.concatenate(out) if out else np.array([])


def predict_signal(model, win, S, mask, bs=512, symmetric=False):
    return predict_rows(model, win, S["sid"][mask], S["end"][mask], S["f"][mask], symmetric=symmetric, bs=bs)


def predict_candles(model, win, C, rows, symmetric=True, bs=512):
    """rows: index array into the candle trades."""
    sid, end = C["sid"][rows].astype(np.int64), C["end"][rows].astype(np.int64)
    return predict_rows(model, win, sid, end, lambda sl: candle_trades.features(C, rows[sl]),
                        symmetric=symmetric, bs=bs)


def candle_metrics(model, win, C, cs, series, cfg, q1, q2, test_until=None, rng=None) -> dict:
    """The candle-trade head on validation and test: how well it separates takes from stops,
    and the model as its own trader (simulation on the decision timeframe, both sides, real
    results after the spread), in total and by the market direction of each week, with the
    release gate. The threshold is chosen on validation and applied once to test."""
    cc = candle_trades.settings(cfg)
    sym = bool(cc["symmetric_scoring"])
    rng = rng or np.random.default_rng(int(cfg.get("seed", 0)))
    cap = int(cfg.training.get("eval_max_samples", 20000))
    out = {"note": "Measured on past data. Not a forecast and not a guarantee of future results.",
           "symmetric_scoring": sym,
           "trades": {"all": int(len(C["y"])), "long": int((C["dir"] > 0).sum()), "short": int((C["dir"] < 0).sum()),
                      "time_exits": int((C["y"] < 0).sum()), "wide_stop": int(C["wide"].astype(bool).sum()),
                      "train": int(cs["train"].sum()), "val": int(cs["val"].sum()), "test": int(cs["test"].sum())}}
    for name in ("val", "test"):
        rows = np.flatnonzero(cs[name])
        if len(rows) > cap:
            rows = np.sort(rng.choice(rows, cap, replace=False))
        if len(rows) == 0:
            out[name] = {"n": 0}
            continue
        p, y, d = predict_candles(model, win, C, rows, sym), C["y"][rows].astype(np.int64), C["dir"][rows]
        m = signal_metrics(y, p)
        m["long"] = signal_metrics(y[d > 0], p[d > 0])
        m["short"] = signal_metrics(y[d < 0], p[d < 0])
        if name == "test":
            ivs = C["iv"][rows]
            m["by_timeframe"] = {market.INTERVALS[int(i)]: signal_metrics(y[ivs == i], p[ivs == i])
                                 for i in np.unique(ivs)}
        out[name] = m
    div = market.INTERVALS.index(cc["decision_interval"])
    rv = np.flatnonzero(cs["val_all"] & (C["iv"] == div))
    rt = np.flatnonzero(cs["test_all"] & (C["iv"] == div))
    if len(rv) == 0 or len(rt) == 0:
        out["trader"] = {"note": f"No {cc['decision_interval']} candle trades in validation or test yet."}
        out["gate"] = {"passed": False, "checks": [], "failed": ["no_decision_candles"]}
        return out
    pv, pt = predict_candles(model, win, C, rv, sym), predict_candles(model, win, C, rt, sym)
    thr, table = candle_trades.choose_threshold(C, rv, pv, int(cc["gate"]["min_val_trades"]))
    t_end = float(test_until) if test_until is not None else float(C["t1"][rt].max()) + 1
    reg_v = candle_trades.week_regimes(series, q1, q2, cc["decision_interval"], float(cc["regime_move"]))
    reg_t = candle_trades.week_regimes(series, q2, t_end, cc["decision_interval"], float(cc["regime_move"]))
    sim_t = candle_trades.simulate(C, rt, pt, thr)
    out["trader"] = {
        "decision_interval": cc["decision_interval"], "threshold_expected_R_from_val": thr,
        "val_thresholds": table,
        "val": candle_trades.report(candle_trades.simulate(C, rv, pv, thr), reg_v),
        "test": candle_trades.report(sim_t, reg_t),
        "test_from": iso(q2), "test_until": iso(t_end),
    }
    out["gate"] = candle_trades.gate(out["trader"]["test"], cc["gate"])
    return out


def train_outcomes(S, q1: float) -> np.ndarray:
    """Outcome targets a model may learn from when training ends at q1: the day after the result
    must be over before q1 too, otherwise that number is hidden (no look into validation)."""
    o = S["o"].copy()
    if len(o):
        o[S["ta"] >= q1, OUTCOME_NAMES.index("after_best_r")] = np.nan
    return o


@torch.no_grad()
def predict_outcomes(model, win, S, mask, bs=512) -> np.ndarray:
    model.eval()
    sid, end, f = S["sid"][mask], S["end"][mask], S["f"][mask]
    out = [model.forward_trade(torch.from_numpy(win(sid[k:k + bs], end[k:k + bs])), torch.from_numpy(f[k:k + bs]))[1].numpy()
           for k in range(0, len(sid), bs)]
    model.train()
    return np.concatenate(out) if out else np.zeros((0, len(OUTCOME_NAMES)), dtype=np.float32)


def outcome_metrics(model, win, S, s_tr, mask, q1: float) -> dict:
    """Error of the outcome head on `mask` against a forecast without knowledge: the middle value
    of the training trades, the same number for every trade. skill > 0 = better than that."""
    if model.outcome_head is None or not mask.any():
        return {"n": 0}
    pred, true, base = predict_outcomes(model, win, S, mask), S["o"][mask], train_outcomes(S, q1)[s_tr]
    out = {"n": int(mask.sum())}
    for j, name in enumerate(OUTCOME_NAMES):
        ok = ~np.isnan(true[:, j])
        ref = base[:, j][~np.isnan(base[:, j])]
        if ok.sum() < 20 or len(ref) < 20:
            out[name] = {"n": int(ok.sum())}
            continue
        err = float(np.abs(pred[ok, j] - true[ok, j]).mean())
        naive = float(np.abs(np.median(ref) - true[ok, j]).mean())
        out[name] = {"n": int(ok.sum()), "mean_abs_error": round(err, 4), "no_knowledge_error": round(naive, 4),
                     "skill": round(1 - err / naive, 4) if naive > 0 else None}
    return out


def signal_metrics(y, p):
    if len(y) == 0:
        return {"n": 0}
    eps = 1e-6
    return {
        "n": int(len(y)),
        "base_rate_tp1": float(y.mean()),
        "bce": float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))),
        "brier": float(np.mean((p - y) ** 2)),
        "auc": auc(y, p),
    }


def final_metrics(model, win, H, S, splits, cfg) -> dict:
    (h_tr, h_va, h_te), (s_tr, s_va, s_te), (q1, q2), own = splits
    m = {"note": "Measured on past data. Not a forecast and not a guarantee of future results.",
         "train_until": iso(q1), "test_from": iso(q2)}
    hm = {"val": eval_horizon(model, win, H, h_va), "test": eval_horizon(model, win, H, h_te)}
    hm["test_by_timeframe"] = {market.INTERVALS[int(i)]: eval_horizon(model, win, H, h_te & (H["iv"] == i))
                               for i in np.unique(H["iv"][h_te])} if h_te.any() else {}
    hm["test_broker_only"] = eval_horizon(model, win, H, h_te & own)
    m["horizon"] = hm
    score = hm["test"].get("loss", 0.0)
    vscore = hm["val"].get("loss", 0.0)
    if s_va.any() and s_te.any():
        pv, pt = predict_signal(model, win, S, s_va), predict_signal(model, win, S, s_te)
        rv = r_per_trade(S["y"][s_va], S["rr"][s_va], S["cost"][s_va])
        rt = r_per_trade(S["y"][s_te], S["rr"][s_te], S["cost"][s_te])
        thr_best, r_best = None, float(rv.mean())
        for thr in np.linspace(0.3, 0.8, 26):  # threshold chosen on VAL only, applied once to TEST
            keep = pv >= thr
            if keep.sum() >= cfg.training.min_filtered_trades and rv[keep].mean() > r_best:
                thr_best, r_best = float(thr), float(rv[keep].mean())
        keep_t = pt >= thr_best if thr_best is not None else np.ones_like(pt, dtype=bool)
        kinds_t = S["kind"][s_te]
        st = signal_metrics(S["y"][s_te], pt)
        m["signal"] = {
            "val": signal_metrics(S["y"][s_va], pv), "test": st,
            "test_by_kind": {str(k): signal_metrics(S["y"][s_te][kinds_t == k], pt[kinds_t == k])
                             for k in np.unique(kinds_t)},
            "threshold_from_val": thr_best,
            "test_all_setups_mean_R_after_spread": float(rt.mean()),
            "test_filtered_mean_R_after_spread": float(rt[keep_t].mean()) if keep_t.any() else None,
            "test_filtered_trades": int(keep_t.sum()), "test_all_trades": int(len(rt)),
        }
        score += cfg.training.signal_loss_weight * st["bce"]
        vscore += cfg.training.signal_loss_weight * m["signal"]["val"]["bce"]
    else:
        m["signal"] = {"note": "Not enough setups with outcomes in val/test yet."}
    m["val_score"] = float(vscore)   # lower is better; the ONLY score used to pick a champion
    m["test_score"] = float(score)   # lower is better; reported, never used for selection
    return m


def new_model(cfg) -> NicsTradingModel:
    return NicsTradingModel(NicsTradingConfig(
        n_features=len(market.BAR_FEATURES), n_signal_features=len(market.SIGNAL_FEATURES),
        d_model=cfg.model.d_model, n_layers=cfg.model.n_layers, n_heads=cfg.model.n_heads,
        max_seq_len=cfg.data.window, dropout=cfg.model.dropout,
        n_outcome=len(OUTCOME_NAMES) if outcomes_on(cfg) else 0,
        n_forecast=len(FORECAST_HORIZONS) * len(FORECAST_QUANTILES) if forecast_on(cfg) else 0))


def release_has_forecast(release_dir: Path) -> bool:
    """True when these weights carry the forecast head (releases before 0.29.0 never do)."""
    return any(k.startswith("forecast_head.") for k in load_file(str(Path(release_dir) / "model.safetensors")))


def release_has_outcomes(release_dir: Path) -> bool:
    """True when these weights carry the outcome head (releases before 0.28.0 never do)."""
    return any(k.startswith("outcome_head.") for k in load_file(str(Path(release_dir) / "model.safetensors")))


def lock_schema_from(manifest: dict) -> None:
    """A model always runs with the features it was trained with (trend context on or off)."""
    feats = manifest.get("bar_features") or []
    market.use_trend_context(all(f in feats for f in trend_context.TREND_FEATURES), lock=True)
    market.use_add_ons(f"kind_{market.ADDON_KIND}" in (manifest.get("signal_features") or []), lock=True)
    market.use_candle_trades(f"kind_{market.CANDLE_KIND}" in (manifest.get("signal_features") or []), lock=True)


def schema_matches(manifest: dict) -> bool:
    return (manifest.get("bar_features") == market.BAR_FEATURES
            and manifest.get("signal_features") == market.SIGNAL_FEATURES)


def load_release(release_dir: Path, cfg) -> tuple[NicsTradingModel, dict]:
    manifest = json.loads((release_dir / "training-manifest.json").read_text(encoding="utf-8"))
    lock_schema_from(manifest)
    if not schema_matches(manifest):
        raise ValueError("feature schema of these weights differs from the current code; retrain from scratch")
    weights = load_file(str(release_dir / "model.safetensors"))
    use_outcomes(any(k.startswith("outcome_head.") for k in weights))  # the layout these weights were trained with
    use_forecast(any(k.startswith("forecast_head.") for k in weights))
    model = new_model(cfg)
    model.load_state_dict(weights)
    model.eval()
    return model, manifest
