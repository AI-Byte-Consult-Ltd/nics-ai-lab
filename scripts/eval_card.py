"""Check what the NICS Language model writes for the signal card task, by code.

Loads the newest checkpoint of an experiment, asks for card lines over the card languages
and fact combinations and runs every answer through nics.text.card.check(): every line
must be one of our sentences for a statement that is true for the signal. The share of
answers that pass decides whether the model may replace the current text source in the
Telegram signal card; a card that fails is never shown (the template lines are used).

  python scripts/eval_card.py --experiment experiments/text/nics-text-micro/<id> --samples 60
"""
import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_journal import load_model  # noqa: E402
from nics.text import card  # noqa: E402


def evaluate(model, tok, samples: int, seed: int = 13, temperature: float = 0.7, top_k: int = 40,
             max_new_tokens: int = 200) -> dict:
    rng = random.Random(seed)
    torch.manual_seed(seed)
    combos = list(itertools.product(card.CARD_LANGUAGES, card.all_facts()))
    rng.shuffle(combos)
    end_id = tok.special_id("<|end|>")
    passed, by_lang, failures, example, t0, new_tokens = 0, {}, [], None, time.time(), 0
    for lang, facts in itertools.islice(combos, samples):
        ids = [tok.special_id("<bos>")] + tok.encode(card.prompt(lang, facts), allow_special=True)
        with torch.no_grad():
            out = model.generate(torch.tensor([ids]), max_new_tokens, temperature=temperature, top_k=top_k, eos_id=end_id)
        answer = out[0, len(ids):].tolist()
        new_tokens += len(answer)
        ended = bool(answer) and answer[-1] == end_id
        text = tok.decode(answer[:-1] if ended else answer)
        problems = card.check(text, lang, facts) + ([] if ended else ["no end marker"])
        stat = by_lang.setdefault(lang, {"passed": 0, "total": 0})
        stat["total"] += 1
        if not problems:
            passed += 1
            stat["passed"] += 1
            example = example or {"lang": lang, "facts": facts, "text": text}
        elif len(failures) < 5:
            failures.append({"lang": lang, "facts": facts, "problems": problems[:3], "text": text[:300]})
    seconds = time.time() - t0
    return {"samples": samples, "passed": passed, "pass_percent": round(100.0 * passed / max(samples, 1), 1),
            "by_language": by_lang, "tokens_per_second": round(new_tokens / max(seconds, 1e-6), 1),
            "example": example, "failures": failures}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "text" / "micro.yaml"))
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--out", default=None, help="write the result as JSON to this file")
    args = parser.parse_args()
    model, tok, step = load_model(Path(args.experiment), args.config)
    result = {"step": step, **evaluate(model, tok, args.samples)}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2))  # ASCII only: a Windows log file may not take Cyrillic


if __name__ == "__main__":
    main()
