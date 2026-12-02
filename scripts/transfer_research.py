"""Transfer beyond trading (research program, direction 12).

Research only. Nothing here sends a signal or changes the scanner, any model in use or any EA.

The question: does what NICS Trading learned on market charts help it learn a DIFFERENT system
faster or better than a model that starts from nothing? Six artificial systems are drawn as
candle charts (the same input the model always sees), with parameters for learning and other,
unseen parameters for the test:

  random_walk   pure chance. The control: no model may beat the forecast without knowledge here;
  harmonic      an oscillator with a constant period;
  damped        an oscillator that dies out and is pushed at random moments;
  logistic      the logistic map x -> r x (1 - x) in its chaotic range;
  cellular      a one-dimensional cellular automaton, the chart is the share of live cells;
  coupled       two oscillators tied by a spring (beats).

Three models with the SAME architecture learn the same task on each system (the move after
5 / 15 / 30 bars as 10 / 50 / 90 % levels):

  scratch       random weights;
  nics          the weights of a trained NICS Trading model;
  shuffled      the NICS weights with the numbers of every tensor put in a random order: the same
                sizes of weights and no knowledge. If `nics` is not better than `shuffled`, the
                gain comes from the scale of the weights, not from what was learned.

Measured on the unseen parameters, at several steps of learning and for several seeds:
skill = 1 - pinball loss / pinball loss of the forecast without knowledge (the same three levels
for every bar: quantiles of the training moves). Step 0 of `nics` is the forecast of the market
model on a system it has never seen.

Honest limits: a simulation says nothing about the physical world; skill here is forecasting on
synthetic charts, not understanding of a law (the period or r is not read out of the model); the
systems are simple and noise is low.

  python scripts/transfer_research.py --release experiments/trading/nics-trading-nano/<exp>/release
  python scripts/transfer_research.py --release ... --steps 600 --seeds 3

Writes experiments/research/transfer_last.json and .txt, appends a run record to
experiments/research/runs.jsonl, prints the summary as JSON on the last line.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.common.config import load_config  # noqa: E402
from nics.market import data as market  # noqa: E402
from nics.models.trading.model import pinball_loss  # noqa: E402
from nics.training import trading as T  # noqa: E402

SUB = 4  # steps of the system inside one bar (they make the high and the low)
SYSTEMS = ["random_walk", "harmonic", "damped", "logistic", "cellular", "coupled"]
SYSTEM_RU = {"random_walk": "случайное блуждание (контроль)", "harmonic": "гармонический осциллятор",
             "damped": "затухающий осциллятор с толчками", "logistic": "логистическое отображение",
             "cellular": "клеточный автомат", "coupled": "связанные осцилляторы"}
VARIANTS = ["scratch", "nics", "shuffled"]
VARIANT_RU = {"scratch": "с нуля", "nics": "со знаниями NICS", "shuffled": "веса NICS вперемешку"}
# parameters for learning and the unseen ones for the test
RANGES = {
    "harmonic": {"train": {"period": (20, 60)}, "test": {"period": (65, 90)}},
    "damped": {"train": {"period": (20, 60), "damping": (0.02, 0.08)}, "test": {"period": (65, 90), "damping": (0.10, 0.15)}},
    "logistic": {"train": {"r": (3.60, 3.80)}, "test": {"r": (3.85, 3.99)}},
    "cellular": {"train": {"rule": (30, 110, 54), "width": (64,)}, "test": {"rule": (22, 126), "width": (96,)}},
    "coupled": {"train": {"period": (20, 60), "ratio": (1.1, 1.4), "coupling": (0.05, 0.30)},
                "test": {"period": (65, 90), "ratio": (1.5, 1.8), "coupling": (0.05, 0.30)}},
    "random_walk": {"train": {}, "test": {}},
}


def _oscillators(n: int, w: np.ndarray, zeta: float, k: float, kick_rate: float, rng) -> np.ndarray:
    """Position of the first of len(w) oscillators joined in a chain by springs k; n steps of 1 / SUB bar."""
    dt = 1.0 / SUB
    x, v = rng.normal(0, 1, len(w)), rng.normal(0, 1, len(w)) * w
    out = np.empty(n)
    for i in range(n):
        a = -w * w * x - 2 * zeta * w * v
        if len(w) > 1:
            a[:-1] += k * w[0] ** 2 * (x[1:] - x[:-1])
            a[1:] += k * w[0] ** 2 * (x[:-1] - x[1:])
        if kick_rate and rng.random() < kick_rate * dt:
            v = v + rng.normal(0, 1.5, len(w)) * w
        v = v + a * dt
        x = x + v * dt
        out[i] = x[0]
    return out


def level(system: str, n_bars: int, split: str, rng) -> tuple[np.ndarray, dict]:
    """(the system's value at every step, the parameters drawn). `split` picks the parameter ranges."""
    R, n = RANGES[system][split], n_bars * SUB

    def u(name):
        return float(rng.uniform(*R[name]))
    if system == "random_walk":
        return np.cumsum(rng.normal(0, 1, n)), {}
    if system == "harmonic":
        p = {"period": u("period")}
        return _oscillators(n, np.array([2 * np.pi / p["period"]]), 0.0, 0.0, 0.0, rng), p
    if system == "damped":
        p = {"period": u("period"), "damping": u("damping")}
        return _oscillators(n, np.array([2 * np.pi / p["period"]]), p["damping"], 0.0, 1 / 80, rng), p
    if system == "coupled":
        p = {"period": u("period"), "ratio": u("ratio"), "coupling": u("coupling")}
        w = 2 * np.pi / p["period"]
        return _oscillators(n, np.array([w, w / p["ratio"]]), 0.0, p["coupling"], 0.0, rng), p
    if system == "logistic":
        p = {"r": u("r")}
        x, vals = float(rng.uniform(0.2, 0.8)), np.empty(n_bars + 1)
        for i in range(n_bars + 1):
            vals[i] = x
            x = p["r"] * x * (1 - x)
        return np.interp(np.arange(n) / SUB, np.arange(n_bars + 1), vals), p
    if system == "cellular":
        p = {"rule": int(rng.choice(R["rule"])), "width": int(rng.choice(R["width"]))}
        table = np.array([(p["rule"] >> i) & 1 for i in range(8)])
        cells, vals = rng.integers(0, 2, p["width"]), np.empty(n_bars + 1)
        for i in range(n_bars + 1):
            vals[i] = cells.mean()
            cells = table[4 * np.roll(cells, 1) + 2 * cells + np.roll(cells, -1)]
        return np.interp(np.arange(n) / SUB, np.arange(n_bars + 1), vals), p
    raise ValueError(system)


def chart(system: str, n_bars: int, split: str, rng, name: str = "") -> tuple[market.Series, dict]:
    """The system as a daily candle chart. Its value becomes the logarithm of price; a small random
    walk is added so that no bar is flat."""
    z, p = level(system, n_bars, split, rng)
    sd = float(np.std(np.diff(z))) or 1.0
    z = z / sd if system == "random_walk" else (z - z.mean()) / (float(np.std(z)) or 1.0) * 4.0
    z = z + np.cumsum(rng.normal(0, 0.03 if system != "random_walk" else 0.0, len(z)))
    price = 100.0 * np.exp(0.01 * z)
    first = np.concatenate([[price[0]], price[SUB - 1:-1:SUB]])  # the open = the last value of the bar before
    steps = price.reshape(n_bars, SUB)
    o, c = first, steps[:, -1]
    h, lo = np.maximum(steps.max(1), o), np.minimum(steps.min(1), o)
    s = market.Series(name or system, "1day", True, 1_000_000_000.0 + 86400.0 * np.arange(n_bars), o, h, lo, c,
                      np.ones(n_bars), np.zeros(n_bars))
    market.bar_features(s)
    return s, p


def dataset(system: str, split: str, n_series: int, n_bars: int, window: int, seed: int) -> dict:
    """Charts of one system and every usable bar of them: windows that are fully ready, targets known."""
    rng = np.random.default_rng([seed, SYSTEMS.index(system), 0 if split == "train" else 1])
    series, params, sid, end, fy = [], [], [], [], []
    for k in range(n_series):
        s, p = chart(system, n_bars, split, rng, f"{system}-{split}-{k}")
        idx = np.arange(market.WARMUP + window, n_bars - max(T.FORECAST_HORIZONS))
        y, _ = T.forecast_targets(s, idx)
        series.append(s); params.append(p)
        sid.append(np.full(len(idx), k)); end.append(idx); fy.append(y)
    return {"series": series, "params": params, "sid": np.concatenate(sid), "end": np.concatenate(end),
            "fy": np.concatenate(fy), "win": T.Windows(series, window)}


def pinball(pred: np.ndarray, y: np.ndarray) -> float:
    """pred (n, horizons, quantiles), y (n, horizons)."""
    q = np.array(T.FORECAST_QUANTILES)
    d = y[..., None] - pred
    return float(np.maximum(q * d, (q - 1) * d).mean())


def measure(model, D: dict, rows: np.ndarray, naive: np.ndarray) -> dict:
    pred, y = T.predict_forecast(model, D["win"], D, rows), D["fy"][rows]
    pm, pn = pinball(pred, y), pinball(np.broadcast_to(naive, pred.shape), y)
    return {"pinball": pm, "no_knowledge_pinball": pn, "skill": 1 - pm / pn,
            "in_band": float(((y >= pred[..., 0]) & (y <= pred[..., -1])).mean())}


def shuffled_weights(state: dict, rng) -> dict:
    """The same numbers in every tensor, in a random order: sizes of the weights kept, knowledge gone."""
    out = {}
    for k, v in state.items():
        flat = v.flatten()
        out[k] = flat[torch.from_numpy(rng.permutation(len(flat)))].view_as(v).clone() if v.is_floating_point() and v.numel() > 1 else v.clone()
    return out


def learn(model, tr: dict, te: dict, te_rows: np.ndarray, naive: np.ndarray, steps: int, evals: list[int], seed: int,
          lr: float, batch: int, weight_decay: float = 0.05) -> dict:
    """Train the forecast head and the encoder on `tr`; the test skill at every step of `evals`."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    q = torch.tensor(T.FORECAST_QUANTILES, dtype=torch.float32)
    y_all = torch.from_numpy(tr["fy"])
    curve = {}
    model.train()
    for step in range(steps + 1):
        if step in evals:
            curve[str(step)] = measure(model, te, te_rows, naive)
        if step == steps:
            break
        ix = rng.integers(0, len(tr["sid"]), batch)
        pred = model.forward_bar(torch.from_numpy(tr["win"](tr["sid"][ix], tr["end"][ix])))[1]
        loss = pinball_loss(pred.view(batch, len(T.FORECAST_HORIZONS), len(T.FORECAST_QUANTILES)), y_all[ix], q)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return curve


def verdict(sk: dict, early: str, last: str) -> dict:
    """sk[variant][step] = list of skills over seeds. Knowledge helps when `nics` is ahead of BOTH
    other models by more than two standard errors of the difference."""
    def gap(a, b, step):
        d = np.array(sk[a][step]) - np.array(sk[b][step])
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("inf")
        return float(d.mean()), se
    out = {}
    for name, step in (("early", early), ("final", last)):
        (d1, s1), (d2, s2) = gap("nics", "scratch", step), gap("nics", "shuffled", step)
        out[name] = {"step": int(step), "nics_minus_scratch": round(d1, 4), "se_scratch": round(s1, 4),
                     "nics_minus_shuffled": round(d2, 4), "se_shuffled": round(s2, 4),
                     "knowledge_helps": bool(d1 > 2 * s1 and d2 > 2 * s2),
                     "knowledge_hurts": bool(d1 < -2 * s1)}
    return out


def study(cfg, nics_state: dict, systems: list[str], steps: int, seeds: int, n_train: int, n_test: int, n_bars: int,
          eval_rows: int, lr: float, batch: int, data_seed: int = 0, log=print) -> dict:
    window = int(cfg.data.window)
    evals = sorted({0, steps} | {s for s in (25, 50, 100, 200, 400, 800, 1600) if s < steps})
    early = str(evals[min(2, len(evals) - 1)])
    out = {}
    for system in systems:
        tr = dataset(system, "train", n_train, n_bars, window, data_seed)
        te = dataset(system, "test", n_test, n_bars, window, data_seed)
        rows = np.arange(len(te["sid"]))
        if len(rows) > eval_rows:
            rows = np.sort(np.random.default_rng(data_seed).choice(rows, eval_rows, replace=False))
        naive = np.quantile(tr["fy"], T.FORECAST_QUANTILES, axis=0).T  # (horizons, quantiles)
        sk = {v: {str(e): [] for e in evals} for v in VARIANTS}
        band = {v: [] for v in VARIANTS}
        for seed in range(seeds):
            for variant in VARIANTS:
                torch.manual_seed(1000 + seed)
                model = T.new_model(cfg)
                if variant == "nics":
                    model.load_state_dict(copy.deepcopy(nics_state))
                elif variant == "shuffled":
                    model.load_state_dict(shuffled_weights(nics_state, np.random.default_rng(seed)))
                curve = learn(model, tr, te, rows, naive, steps, evals, seed, lr, batch)
                for e, m in curve.items():
                    sk[variant][e].append(m["skill"])
                band[variant].append(curve[str(steps)]["in_band"])
            log(f"  {system} seed {seed}: " + ", ".join(f"{v} {sk[v][str(steps)][-1]:+.3f}" for v in VARIANTS))
        out[system] = {
            "train_parameters": RANGES[system]["train"], "test_parameters": RANGES[system]["test"],
            "train_bars": int(len(tr["sid"])), "test_bars": int(len(rows)),
            "skill": {v: {e: {"mean": round(float(np.mean(x)), 4), "sd": round(float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, 4)}
                          for e, x in sk[v].items()} for v in VARIANTS},
            "in_band_final": {v: round(float(np.mean(band[v])), 4) for v in VARIANTS},
            "verdict": verdict(sk, early, str(steps))}
    return {"systems": out, "steps": steps, "seeds": seeds, "eval_steps": evals, "early_step": int(early),
            "band_should_hold": round(T.FORECAST_QUANTILES[-1] - T.FORECAST_QUANTILES[0], 2)}


def russian(res: dict, release: str) -> str:
    L = [f"Перенос на искусственные системы. Три модели одной архитектуры учат прогноз хода через 5, 15 и 30 свечей на шести "
         f"искусственных системах: с нуля, со знаниями NICS ({release}) и с весами NICS вперемешку (контроль: размер весов тот же, "
         f"знаний нет). Проверка на параметрах, которых в обучении не было. Шагов обучения {res['steps']}, запусков на каждую модель "
         f"{res['seeds']}. Число: на сколько прогноз лучше прогноза без знаний (0 = не лучше, 1 = идеально, минус = хуже)."]
    helped, hurt = [], []
    for name, r in res["systems"].items():
        L.append(f"{SYSTEM_RU[name]}:")
        for v in VARIANTS:
            s = r["skill"][v]
            L.append(f"    {VARIANT_RU[v]}: " + ", ".join(f"шаг {e} {s[e]['mean']:+.3f}" for e in s)
                     + f"; в полосу попало {r['in_band_final'][v]:.0%} (должно {res['band_should_hold']:.0%})")
        for when, word in (("early", "в начале обучения"), ("final", "в конце")):
            vd = r["verdict"][when]
            what = "знания NICS помогли" if vd["knowledge_helps"] else ("знания NICS помешали" if vd["knowledge_hurts"] else "разницы нет")
            L.append(f"    {word} (шаг {vd['step']}): {what}; к модели с нуля {vd['nics_minus_scratch']:+.3f} ± {vd['se_scratch']:.3f}, "
                     f"к весам вперемешку {vd['nics_minus_shuffled']:+.3f} ± {vd['se_shuffled']:.3f}")
            if name != "random_walk" and vd["knowledge_helps"]:
                helped.append(f"{SYSTEM_RU[name]} ({word})")
            if name != "random_walk" and vd["knowledge_hurts"]:
                hurt.append(f"{SYSTEM_RU[name]} ({word})")
    L.append("Итог: знания NICS помогли: " + ("; ".join(helped) if helped else "нигде") + ". Помешали: "
             + ("; ".join(hurt) if hurt else "нигде") + ".")
    rw = (res["systems"].get("random_walk") or {}).get("verdict", {}).get("early", {})
    if rw.get("knowledge_helps"):
        L.append("Оговорка: на случайном блуждании, где учить нечего, модель со знаниями NICS в начале тоже впереди. Значит, "
                 "преимущество в начале обучения это старт с разумной ширины прогноза, а не перенос знаний. Считать переносом "
                 "можно только преимущество в конце обучения и только там, где его нет на случайном блуждании.")
    L.append("Это прогноз на искусственных графиках, а не понимание закона, и ничего не говорит о физическом мире.")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/trading/nano.yaml")
    ap.add_argument("--release", required=True, help="trained NICS Trading weights WITH the forecast head")
    ap.add_argument("--systems", nargs="*", default=SYSTEMS)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--train-series", type=int, default=12)
    ap.add_argument("--test-series", type=int, default=6)
    ap.add_argument("--bars", type=int, default=1200)
    ap.add_argument("--eval-rows", type=int, default=2000)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--out", default="experiments/research")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    release = Path(args.release) if Path(args.release).is_absolute() else ROOT / args.release
    if not T.release_has_forecast(release):
        raise SystemExit("these weights have no forecast head; train with --forecast on")
    nics, manifest = T.load_release(release, cfg)  # also locks the feature schema and the heads
    state = {k: v.clone() for k, v in nics.state_dict().items()}
    lr = float(args.learning_rate or cfg.training.learning_rate)
    res = study(cfg, state, list(args.systems), args.steps, args.seeds, args.train_series, args.test_series, args.bars,
                args.eval_rows, lr, int(cfg.training.batch_size))
    res["release"] = manifest.get("experiment_id") or release.parent.name
    res["note"] = "Forecasting on synthetic charts. Not understanding of a law and no statement about the physical world."
    text = russian(res, res["release"])
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip() or None
    except OSError:
        commit = None
    res["run_id"] = f"transfer-{stamp}"
    (out / "transfer_last.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "transfer_last.txt").write_text(text + "\n", encoding="utf-8")
    weights = release / "sha256sums.txt"
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"run_id": res["run_id"], "kind": "transfer", "lab_version": (ROOT / "VERSION").read_text(encoding="utf-8").strip(),
                            "git_commit": commit, "weights": res["release"],
                            "weights_sha256": weights.read_text(encoding="utf-8").strip() if weights.exists() else None,
                            "seed": 0, "parameters": {"ranges": RANGES, "learning_rate": lr, "batch": int(cfg.training.batch_size)},
                            "arguments": {k: v for k, v in vars(args).items() if k != "out"},
                            "result": {k: v["verdict"] for k, v in res["systems"].items()}}, ensure_ascii=False) + "\n")
    print(text)
    print(json.dumps({"run_id": res["run_id"], "verdicts": {k: v["verdict"] for k, v in res["systems"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
