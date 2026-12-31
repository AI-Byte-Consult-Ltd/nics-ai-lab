"""Teach NICS Language the signal card task quickly: a focused run in its own slot.

The main experiment (experiments/text/nics-text-micro/...) keeps its plan and is never
changed here. This run starts from the main model's newest weights (or continues its own
last checkpoint) and trains on a mix of
  * our own signal card records (src/nics/text/card.py), generated in memory, and
  * windows of the main training tokens (replay), so general language is not forgotten.
During the run a quick code check (eval_card.py, --samples answers) shows the progress. At the
end the exam decides: --exam-samples answers with greedy decoding, exactly as the server writes
the card. A release folder releases/language/nics-text-micro-card-step-XXXXXX/ is written only
when at least --release-at percent pass AND the exam is better than the newest card release
(Alexander 31.12.2026: a new version goes live only if it passed the exam better than the
previous one). Training happens only in the lab, like every NICS model.

  python scripts/language_card_tune.py --max-minutes 90
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_card import evaluate  # noqa: E402
from nics.common.config import load_config  # noqa: E402
from nics.models.text.model import NicsTextConfig, NicsTextModel  # noqa: E402
from nics.telemetry.events import TelemetryWriter  # noqa: E402
from nics.text import card  # noqa: E402
from nics.text.tokenizer import NicsTokenizer  # noqa: E402
from nics.training.checkpoint import export_release, load_trainer_state, save_trainer_state  # noqa: E402
from release_language import newest_experiment  # noqa: E402

SLOT = "experiments/text/nics-text-micro-card"
MODEL_ID = "nics-text-micro-card"


def card_stream_tokens(tok: NicsTokenizer, records: int, seed: int) -> np.ndarray:
    bos, eos = tok.special_id("<bos>"), tok.special_id("<eos>")
    ids: list[int] = []
    gen = card.stream(seed)
    for _ in range(records):
        ids.append(bos)
        ids.extend(tok.encode(next(gen), allow_special=True))
        ids.append(eos)
    return np.array(ids, dtype=np.int64)


def windows(data: np.ndarray, n: int, block: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = rng.integers(0, len(data) - block - 1, size=n)
    x = np.stack([data[s:s + block] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1:s + 1 + block] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def replay_tokens(cfg) -> np.ndarray | None:
    path = ROOT / cfg["data"]["tokens_dir"] / "train.bin"
    return np.memmap(path, dtype=np.uint16, mode="r") if path.exists() else None


def build_model(cfg, vocab: int) -> NicsTextModel:
    m = cfg.model
    return NicsTextModel(NicsTextConfig(vocab_size=vocab, d_model=m.d_model, n_layers=m.n_layers, n_heads=m.n_heads,
                                        max_seq_len=m.max_seq_len, dropout=0.0,
                                        pos_encoding=m.get("pos_encoding", "learned")))


def newest_card_release() -> Path | None:
    folder = ROOT / "releases" / "language"
    found = sorted(folder.glob(f"{MODEL_ID}-step-*/model.safetensors")) if folder.is_dir() else []
    return found[-1].parent if found else None


def exam(model, tok, samples: int) -> dict:
    """The exam: greedy decoding like the server (n8n [76]), a fixed set of fact combinations."""
    return evaluate(model, tok, samples, seed=29, temperature=0.0)


def release_exam(release: Path, cfg, tok, samples: int) -> dict:
    """Exam of an earlier release, kept next to it (exam-N.json) so it is computed once."""
    cached = release / f"exam-{samples}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    model = build_model(cfg, tok.vocab_size)
    model.load_state_dict(load_file(str(release / "model.safetensors")))
    model.eval()
    result = exam(model, tok, samples)
    cached.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def better(new: dict, old: dict | None) -> bool:
    return old is None or new["passed"] > old["passed"]


def latest_checkpoint(exp: Path) -> Path | None:
    saved = sorted((exp / "checkpoints").glob("step-*/trainer-state.pt"))
    return saved[-1] if saved else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/text/micro.yaml")
    parser.add_argument("--max-minutes", type=float, default=90.0)
    parser.add_argument("--max-steps", type=int, default=1_000_000, help="total steps of this slot (time decides)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--card-share", type=float, default=0.5, help="part of each batch from card records")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--release-at", type=float, default=90.0)
    parser.add_argument("--exam-samples", type=int, default=300, help="answers in the final exam")
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config(str(ROOT / args.config))
    tok = NicsTokenizer.load(str(ROOT / cfg["data"]["tokenizer"]))
    model = build_model(cfg, tok.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.training.weight_decay)

    slot = ROOT / SLOT
    own = newest_experiment(slot) if slot.is_dir() else None
    if own is not None:
        exp = own
        state = load_trainer_state(latest_checkpoint(exp), model, optimizer)
        step = int(state["step"]) + 1
        print(f"Continuing {exp.name} at step {step}", flush=True)
    else:
        base = newest_experiment(ROOT / cfg["paths"]["experiments_dir"])
        if base is None:
            sys.exit("No main NICS Language checkpoint to start from.")
        base_ckpt = latest_checkpoint(base)
        state = load_trainer_state(base_ckpt, model)  # weights only; a fresh optimizer for this task
        exp = slot / datetime.now(timezone.utc).strftime("exp-%Y%m%dT%H%M%SZ")
        exp.mkdir(parents=True)
        (exp / "manifest.json").write_text(json.dumps({
            "model_id": MODEL_ID, "started_from": {"experiment": base.name, "step": int(state["step"])},
            "task": "card", "card_share": args.card_share, "lr": args.lr, "block": args.block,
            "pretrained_weights_used": None, "started_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2), encoding="utf-8")
        step = 0
        print(f"New card slot {exp.name} from {base.name} step {int(state['step'])}", flush=True)

    card_data = card_stream_tokens(tok, 20000, seed=20261230 + step)
    replay = replay_tokens(cfg)
    rng = np.random.default_rng(step + 7)
    n_card = max(1, round(args.batch * (args.card_share if replay is not None else 1.0)))
    telemetry = TelemetryWriter(exp / "events.jsonl")
    deadline = time.time() + args.max_minutes * 60
    result = None
    model.train()
    while step < args.max_steps and time.time() < deadline:
        x, y = windows(card_data, n_card, args.block, rng)
        if replay is not None and args.batch > n_card:
            rx, ry = windows(replay, args.batch - n_card, args.block, rng)
            x, y = torch.cat([x, rx]), torch.cat([y, ry])
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
        optimizer.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f}", flush=True)
            telemetry.emit("train", step=step, loss=round(loss.item(), 4))
        if step and step % args.eval_every == 0:
            save_trainer_state(exp / "checkpoints" / f"step-{step:06d}" / "trainer-state.pt", model, optimizer, step,
                               float("inf"), dict(cfg))
            model.eval()
            result = evaluate(model, tok, args.samples)
            model.train()
            print(f"card check at step {step}: {result['passed']}/{result['samples']}", flush=True)
            telemetry.emit("card_check", step=step, passed=result["passed"], samples=result["samples"])
            if result["pass_percent"] >= 98:
                break
        step += 1

    save_trainer_state(exp / "checkpoints" / f"step-{step:06d}" / "trainer-state.pt", model, optimizer, step,
                       float("inf"), dict(cfg))
    model.eval()
    result = exam(model, tok, args.exam_samples)
    previous = newest_card_release()
    baseline = release_exam(previous, cfg, tok, args.exam_samples) if previous else None
    report = {"model_name": MODEL_ID, "experiment_id": exp.name, "step": step,
              "card_check": {k: result[k] for k in ("samples", "passed", "pass_percent", "by_language")},
              "previous_release": previous.name if previous else None,
              "previous_exam": {k: baseline[k] for k in ("samples", "passed", "pass_percent")} if baseline else None,
              "example": result.get("example"), "failures": result.get("failures", [])[:2],
              "reported_at": datetime.now(timezone.utc).isoformat()}
    print(f"exam at step {step}: {result['passed']}/{result['samples']}"
          + (f", previous release {baseline['passed']}/{baseline['samples']}" if baseline else ""), flush=True)
    telemetry.emit("card_exam", step=step, passed=result["passed"], samples=result["samples"],
                   previous=baseline["passed"] if baseline else None)
    if result["pass_percent"] >= args.release_at and better(result, baseline):
        out = ROOT / "releases" / "language" / f"{MODEL_ID}-step-{step:06d}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copyfile(ROOT / cfg["data"]["tokenizer"], out / "tokenizer.json")
        shutil.copyfile(ROOT / args.config, out / "config.yaml")
        export_release(out, model, {
            "release": out.name, "model_id": MODEL_ID, "experiment_id": exp.name, "step": step, "task": "card",
            "card_check": report["card_check"], "parameters": sum(p.numel() for p in model.parameters()),
            "lab_version": (ROOT / "VERSION").read_text(encoding="utf-8").strip(),
            "released_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pretrained_weights_used": None,
            "source_of_truth": "nics-ai-lab; do not train this release further elsewhere",
        })
        (out / f"exam-{args.exam_samples}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                            encoding="utf-8")
        report["release"] = out.name
    else:
        report["release"] = None
        print("no new release: the exam is not better than the previous release" if baseline
              else f"no release: below {args.release_at} %", flush=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs" / "language_card_last.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not args.no_push:
        from nics.telemetry.push import push
        push("nics-language-card", "snapshot", report, cycle=report["reported_at"][:19])


if __name__ == "__main__":
    random.seed(0)
    main()
