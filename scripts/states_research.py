"""States of the market: hand-made against the states the model finds itself (src/nics/market/states.py).

Takes a trained model (the champion by default), reads its own summary of every window, cuts
the summaries of the model's TRAINING period into K groups and asks on its TEST period: do these
groups differ in what happens next (size of the later move, direction of the later move)? The
same question for five hand-made states (range, transition, trend up, trend down, unstable) and
for shuffled labels (chance). Research only: nothing is sent to users, the scanner or any EA.

  python scripts/states_research.py --snapshot data/market/<date>
  python scripts/states_research.py --snapshot data/market/<date> --release experiments/trading/nics-trading-nano/<exp>/release

Writes experiments/research/states_last.json and .txt, prints the summary as JSON on the last line.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.common.config import load_config  # noqa: E402
from nics.market import data as market  # noqa: E402
from nics.market import states as st  # noqa: E402
from nics.training import trading as T  # noqa: E402

HAND_RU = {"unstable": "нестабильность", "trend_up": "тренд вверх", "trend_down": "тренд вниз", "transition": "переход",
           "range": "равновесие"}
OUT_RU = {"size_5": "размер хода через 5 свечей", "size_15": "размер хода через 15 свечей", "size_30": "размер хода через 30 свечей",
          "move_15": "направление хода через 15 свечей"}
OUTCOMES = list(OUT_RU)


def outcomes(fy: np.ndarray) -> np.ndarray:
    """Columns in OUTCOMES order from the forecast targets (moves after 5 / 15 / 30 bars in ATR)."""
    return np.stack([np.abs(fy[:, 0]), np.abs(fy[:, 1]), np.abs(fy[:, 2]), fy[:, 1]], axis=1)


@torch.no_grad()
def encode(model, win, H, rows: np.ndarray, bs: int = 512) -> np.ndarray:
    model.eval()
    return np.concatenate([model.encode(torch.from_numpy(win(H["sid"][rows[k:k + bs]], H["end"][rows[k:k + bs]]))).numpy()
                           for k in range(0, len(rows), bs)]).astype(np.float64)


def study(model, series, H, q1: float, q2: float, window: int, cap: int = 40000, k: int | None = None, seed: int = 0,
          permutations: int | None = None, min_test: int = 500) -> dict:
    rng = np.random.default_rng(seed)
    P = dict(st.PARAMS)
    k = int(k or P["k"])
    permutations = int(P["permutations"] if permutations is None else permutations)
    hs = [st.hand_states(s) for s in series]
    hand = np.array([hs[int(a)][int(b)] for a, b in zip(H["sid"], H["end"])]) if len(H["sid"]) else np.zeros(0, int)
    tr_all, te_all = np.flatnonzero((H["t1"] < q1) & (hand >= 0)), np.flatnonzero((H["t0"] >= q2) & (hand >= 0))
    if len(tr_all) < 2000 or len(te_all) < min_test:
        return {"note": "too few bars", "train": int(len(tr_all)), "test": int(len(te_all))}
    tr = np.sort(rng.choice(tr_all, cap, replace=False)) if len(tr_all) > cap else tr_all
    te = np.sort(rng.choice(te_all, cap, replace=False)) if len(te_all) > cap else te_all
    win = T.Windows(series, window)
    Ztr, Zte = encode(model, win, H, tr), encode(model, win, H, te)
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-9
    Ztr, Zte = (Ztr - mu) / sd, (Zte - mu) / sd
    C = st.kmeans(Ztr, k, iters=int(P["iters"]), seed=seed)
    ltr, lte = st.assign(Ztr, C), st.assign(Zte, C)
    Ytr, Yte = outcomes(T.train_forecast(H, q1)[tr]), outcomes(H["fy"][te])
    gtr, gte = H["iv"][tr], H["iv"][te]
    res = {"k": k, "train_bars": int(len(tr)), "test_bars": int(len(te)),
           "train_until": T.iso(q1), "test_from": T.iso(q2),
           "learned": st.judge(ltr, lte, Ytr, Yte, gtr, gte, OUTCOMES, permutations, seed),
           "hand_made": st.judge(hand[tr], hand[te], Ytr, Yte, gtr, gte, OUTCOMES, permutations, seed),
           # the stricter question: the same, when the usual behaviour of the instrument itself is already known
           # (reference = one training average per instrument and timeframe). Removes "this instrument drifts up".
           "learned_within_instrument": st.judge(ltr, lte, Ytr, Yte, H["sid"][tr], H["sid"][te], OUTCOMES, permutations, seed),
           "hand_made_within_instrument": st.judge(hand[tr], hand[te], Ytr, Yte, H["sid"][tr], H["sid"][te], OUTCOMES,
                                                   permutations, seed),
           "learned_states": st.describe(lte, Yte, OUTCOMES, hand[te]),
           "hand_states": st.describe(hand[te], Yte, OUTCOMES)}
    # how much the two ways of naming states agree (share of test bars whose learned state's main hand state is theirs)
    main = {r["state"]: st.HAND_STATES.index(r["mostly"]) for r in res["learned_states"] if "mostly" in r}
    res["agreement"] = round(float(np.mean([main.get(int(a), -1) == int(b) for a, b in zip(lte, hand[te])])), 3)
    try:  # knowledge boundaries (direction 4): never lets the states study fail
        res["boundaries"] = boundaries(model, win, H, tr, te, Ztr, Zte, q1, seed)
    except Exception as e:  # noqa: BLE001
        res["boundaries"] = {"note": f"failed: {e}"}
    return res


BAND_RU = {"familiar": "знакомые", "less_familiar": "менее знакомые", "unfamiliar": "непривычные", "unknown": "незнакомые"}


def boundaries(model, win, H, tr: np.ndarray, te: np.ndarray, Ztr: np.ndarray, Zte: np.ndarray, q1: float, seed: int = 0,
               ref_cap: int = 6000, min_n: int = 100) -> dict:
    """Where the model's knowledge ends. Novelty of a test bar = distance of the model's summary of it to
    the summaries of training bars. Asked on the test period: does the forecast get worse on unfamiliar
    bars, and does the model itself widen its range where it is wrong more."""
    if model.forecast_head is None:
        return {"note": "the model has no forecast head"}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(Ztr))
    half = min(ref_cap, len(Ztr) // 2)
    ref, calib = Ztr[order[:half]], Ztr[order[half:2 * half]]
    nov, band = st.novelty(Zte, ref), None
    band = st.novelty_bands(nov, st.novelty(calib, ref))
    pred, true, iv = T.predict_forecast(model, win, H, te), H["fy"][te], H["iv"][te]
    ytr, ivtr = T.train_forecast(H, q1)[tr], H["iv"][tr]
    q = np.array(T.FORECAST_QUANTILES)
    naive = np.full(pred.shape, np.nan)
    for v in np.unique(iv):
        for j in range(len(T.FORECAST_HORIZONS)):
            r = ytr[ivtr == v, j]
            r = r[~np.isnan(r)]
            if len(r) >= 100:
                naive[iv == v, j] = np.quantile(r, T.FORECAST_QUANTILES)

    def pin(p):
        d = true[..., None] - p
        return np.maximum(q * d, (q - 1) * d).mean(-1)  # (bars, horizons)
    pm, pn = pin(pred), pin(naive)
    inside = ((true >= pred[..., 0]) & (true <= pred[..., -1])).astype(float)
    inside[np.isnan(true)] = np.nan
    out = {"reference_bars": int(len(ref)), "bands": [], "by_horizon": {}}
    for b, name in enumerate(st.NOVELTY_BANDS):
        k = band == b
        row = {"band": name, "share": round(float(k.mean()), 4), "n": int(k.sum())}
        ok = k[:, None] & ~np.isnan(pm) & ~np.isnan(pn)
        if ok.sum() >= min_n:
            row.update(skill=round(float(1 - pm[ok].mean() / pn[ok].mean()), 4), pinball=round(float(pm[ok].mean()), 4),
                       in_band=round(float(np.nanmean(inside[k])), 4))
        out["bands"].append(row)
    for j, h in enumerate(T.FORECAST_HORIZONS):
        ok = ~np.isnan(pm[:, j]) & ~np.isnan(pn[:, j])
        if ok.sum() < min_n:
            continue
        width, miss = pred[ok, j, -1] - pred[ok, j, 0], np.abs(true[ok, j] - pred[ok, j, 1])
        out["by_horizon"][str(h)] = {
            # > 0: the forecast loses more to the no-knowledge forecast where the bar is unfamiliar
            "novelty_vs_excess_loss": st.rank_corr_chance(nov[ok], pm[ok, j] - pn[ok, j], seed=seed),
            # > 0: the model's own range is wider where its middle forecast is further off (it knows when it does not know)
            "own_range_vs_miss": st.rank_corr_chance(width, miss, seed=seed)}
    out["band_should_hold"] = round(T.FORECAST_QUANTILES[-1] - T.FORECAST_QUANTILES[0], 2)
    return out


def russian_boundaries(b: dict) -> list[str]:
    if "bands" not in b:
        return []
    L = ["Границы знаний. Для каждой свечи проверки измерено, насколько она не похожа на свечи обучения (по собственному "
         "описанию модели). «Незнакомые» = дальше от обучения, чем 99 % самих свечей обучения. Прогноз по группам "
         "(на сколько лучше прогноза без знаний; сколько реальных ходов попало в полосу, должно "
         f"{b['band_should_hold']:.0%}):"]
    for r in b["bands"]:
        L.append(f"  {BAND_RU[r['band']]}: {r['share']:.0%} свечей" + (f", лучше на {r['skill']:+.1%}, в полосе {r['in_band']:.0%}"
                                                                     if "skill" in r else ", мало данных"))
    for h, x in b["by_horizon"].items():
        a, c = x["novelty_vs_excess_loss"], x["own_range_vs_miss"]
        L.append(f"  через {h} свечей: связь «чем незнакомее, тем хуже прогноз» {a['corr']:+.3f} "
                 f"({'выше случая' if a['p'] < 0.05 else 'не выше случая'}); связь «модель шире ставит полосу там, где сильнее "
                 f"ошибается» {c['corr']:+.3f} ({'выше случая' if c['p'] < 0.05 else 'не выше случая'})")
    L.append("  Соседние свечи пересекаются, поэтому «выше случая» здесь оптимистично.")
    return L


def russian(res: dict, model_id: str) -> str:
    L = [f"Состояния рынка: заданные вручную против тех, что модель находит сама (модель {model_id}).",
         "Проверка на прошлом, не прогноз. В торговле ничего не меняется."]
    if "learned" not in res:
        L.append(f"Данных мало: свечей для обучения {res.get('train', 0)}, для проверки {res.get('test', 0)}.")
        return "\n".join(L)
    L.append(f"Состояния составлены на свечах до {res['train_until'][:10]}, проверены на свечах с {res['test_from'][:10]} "
             f"({res['test_bars']} свечей), которые модель не видела. Вопрос один: отличается ли то, что происходит ПОСЛЕ, "
             f"в разных состояниях. Число ниже: какую долю разброса исхода снимает знание состояния (0 % = никакой).")
    def cell(x):
        if x["explained"] is None:
            return "н/д"
        return f"{x['explained'] * 100:+.2f} % ({'выше случая' if x['beats_chance'] else 'не выше случая'})"
    for o in OUTCOMES:
        a, b = res["learned"][o], res["hand_made"][o]
        L.append(f"  {OUT_RU[o]}: состояния модели {cell(a)}, заданные вручную {cell(b)}")
    L.append("Строже: то же, когда обычное поведение самого инструмента уже известно (так убирается «этот инструмент "
             "просто растёт»):")
    for o in OUTCOMES:
        a, b = res["learned_within_instrument"][o], res["hand_made_within_instrument"][o]
        L.append(f"  {OUT_RU[o]}: состояния модели {cell(a)}, заданные вручную {cell(b)}")
    L.append(f"Состояния модели ({res['k']}), что было после них на проверке (ход в единицах ATR):")
    for r in sorted(res["learned_states"], key=lambda r: -r["share"]):
        L.append(f"  №{r['state'] + 1}: {r['share'] * 100:.0f} % свечей, чаще всего это «{HAND_RU.get(r.get('mostly'), '?')}» "
                 f"({(r.get('mostly_share') or 0) * 100:.0f} %); через 15 свечей размер хода {r['size_15']:.2f}, сам ход {r['move_15']:+.2f}")
    L.append("Заданные вручную:")
    for r in sorted(res["hand_states"], key=lambda r: -r["share"]):
        L.append(f"  {HAND_RU[st.HAND_STATES[r['state']]]}: {r['share'] * 100:.0f} % свечей; через 15 свечей размер хода "
                 f"{r['size_15']:.2f}, сам ход {r['move_15']:+.2f}")
    L.append(f"Совпадение двух способов: {res['agreement'] * 100:.0f} % свечей.")
    L += russian_boundaries(res.get("boundaries") or {})
    return "\n".join(L)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/trading/nano.yaml"))
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--release", default=None, help="release/ folder of a trained model (default: the champion)")
    ap.add_argument("--no-public", action="store_true")
    ap.add_argument("--cap", type=int, default=40000, help="at most this many bars from each period")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--min-test", type=int, default=500, help="fewer test bars than this: no verdict")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "experiments" / "research"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    rel = Path(args.release) if args.release else ROOT / cfg.paths.experiments_dir / "champion"
    if not (rel / "model.safetensors").exists():
        sys.exit(f"no trained model in {rel}")
    model, man = T.load_release(rel, cfg)
    use_public = not args.no_public and bool(cfg.data.get("use_public", True))
    series, H, S, _ = T.build_samples(cfg, Path(args.snapshot), use_public, label_setups=False)
    # the model's own boundaries: its training period makes the states, its test period judges them,
    # so the model has never been taught on a judged bar
    sp = man.get("split") or {}
    if sp.get("train_until") and sp.get("test_from"):
        q1, q2 = market._ts(sp["train_until"]), market._ts(sp["test_from"])
    else:
        _, _, (q1, q2), _ = T.make_splits(H, S, cfg.data.split)
    res = study(model, series, H, q1, q2, cfg.data.window, cap=args.cap, k=args.k, seed=args.seed, min_test=args.min_test)
    res.update(model=man.get("experiment_id"), snapshot=Path(args.snapshot).name, updated_at=datetime.now(timezone.utc).isoformat(),
               note="Past data, not a forecast. Neighbouring bars overlap, so the precision of these numbers is optimistic.")
    text = russian(res, str(man.get("experiment_id")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "states_last.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "states_last.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(json.dumps({k: res.get(k) for k in ("model", "k", "test_bars", "learned", "hand_made", "learned_within_instrument",
                                                 "hand_made_within_instrument", "agreement", "boundaries", "note")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
