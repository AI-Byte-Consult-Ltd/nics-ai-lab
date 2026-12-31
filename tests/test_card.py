"""NICS Language task "card" (signal card lines): phrase bank, code check, facts mapping."""
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.text import card  # noqa: E402
from nics.text.tokenizer import DEFAULT_SPECIALS  # noqa: E402

BASE = {"dir": "long", "setup": "breakout", "htf": "agree", "d1": "with", "level": "clear", "stage": "early",
        "event": "no"}


def test_every_template_answer_passes_the_check():
    rng = random.Random(1)
    for facts in card.all_facts():
        for lang in card.CARD_LANGUAGES:
            text = card.compose(lang, facts, rng)
            assert card.check(text, lang, facts) == [], (lang, facts, text)


def test_record_uses_only_reserved_control_tokens_and_no_digits():
    rec = card.record("ru", BASE, random.Random(2))
    for token in re.findall(r"<\|[^|]+\|>", rec):
        assert token in DEFAULT_SPECIALS, token
    assert not re.search(r"\d", rec.split("<|out|>")[1])


def test_a_reason_that_is_not_true_is_refused():
    facts = {**BASE, "d1": "against"}
    text = "+ " + sorted(card.sentences("en", "setup_breakout", "long"))[0] + "\n+ The daily trend is on the side of the trade.\n! " \
        + sorted(card.sentences("en", "risk_d1", "long"))[0]
    assert any("reason not true" in p for p in card.check(text, "en", facts))


def test_wrong_direction_missing_risk_other_language_and_numbers_are_refused():
    rng = random.Random(3)
    facts = {**BASE, "event": "yes", "stage": "late"}
    good = card.compose("en", facts, rng)
    assert card.check(good, "en", facts) == []
    assert card.check(good, "en", {**facts, "dir": "short"})          # "up" written for a short
    assert card.check("\n".join(good.split("\n")[:-1]), "en", facts)  # one risk missing
    assert card.check(good, "es", facts)                             # English for a Spanish card
    assert card.check(good.replace(".", " 5.", 1), "en", facts)
    assert card.check(good + "\n! The market can turn, a stop is a must.", "en", facts)


def test_split_gives_card_fields():
    text = card.compose("ru", BASE, random.Random(4))
    fields = card.split(text)
    assert len(fields["why"]) == 2 and len(fields["riskFlags"]) == 1


def test_facts_from_a_real_scanner_signal():
    signal = {"direction": "LONG", "setupType": "BREAKOUT", "htfTrend": "UP", "htfTrendSource": "M15_H1_AGREE",
              "entryStage": "LATE", "d1w1": {"alignment": "AGAINST", "intoLevel": False}}
    assert card.facts_from_signal(signal) == {"dir": "long", "setup": "breakout", "htf": "agree", "d1": "against",
                                              "level": "clear", "stage": "late", "event": "no"}
    unknown = card.facts_from_signal({"direction": "SHORT"}, calendar_events=2)
    assert unknown == {"dir": "short", "setup": "other", "htf": "partial", "d1": "flat", "level": "clear",
                       "stage": "mid", "event": "yes"}
    assert card.risk_keys(unknown)[:2] == ["risk_event", "risk_htf"]
    assert "why_early" not in card.why_keys(unknown)


def test_card_task_takes_the_run_until_a_card_release_exists(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import language_auto
    monkeypatch.setattr(language_auto, "ROOT", tmp_path)
    assert language_auto.card_first_minutes(90) == 80
    assert language_auto.card_first_minutes(20) == 0
    assert language_auto.card_first_minutes(400) == 240
    release = tmp_path / "releases" / "language" / "nics-text-micro-card-step-000900"
    release.mkdir(parents=True)
    (release / "model.safetensors").write_bytes(b"x")
    assert language_auto.card_first_minutes(90) == 75   # released, no card run on record: the weekly run is due
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "language_card_last.json").write_text(
        json.dumps({"reported_at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
    assert language_auto.card_first_minutes(90) == 0    # ran today: next week


def test_facts_daily_trend_from_mtf_shadow():
    # same rule as the server engine (n8n [76]): no d1w1 tag, the daily trend only gives a counter-trend risk
    against = card.facts_from_signal({"direction": "LONG", "mtfShadow": {"d1": "DOWN", "alignment": "AGAINST"}})
    assert against["d1"] == "against"
    with_it = card.facts_from_signal({"direction": "LONG", "mtfShadow": {"d1": "UP", "alignment": "ALIGNED"}})
    assert with_it["d1"] == "flat" and "why_d1" not in card.why_keys(with_it)
