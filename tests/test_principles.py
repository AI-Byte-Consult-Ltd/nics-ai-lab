"""Offline test of the principles library (src/nics/market/principles.py).

SYNTHETIC ledger rows, results meaningless. Checks:
  - "low is better" and "high is worse" merge into one principle; two rules of one family count once;
  - the five statuses: discovered, testing, confirmed_limited, confirmed_independent, refuted;
  - evidence for the opposite keeps a principle from "confirmed_independent" and is listed as a limit;
  - hypotheses that failed the attacks are never evidence;
  - the day a principle was first seen and the day its status changed are kept;
  - the chance control runs and the text names every status and says it is not a trading instruction.

  python tests/test_principles.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from nics.market import principles as pr  # noqa: E402


def row(i, rule, scale, feat, bucket, eff, survived=True, verdict="confirmed"):
    r = {"id": str(i), "rule": rule, "dataset": f"{scale} 01.01.2016–01.12.2026", "statement": f"{feat} {bucket}", "verdict": verdict,
         "cond": [{"feature": feat, "bucket": bucket, "fixed": False}], "out": {"effect": eff, "n": 300}, "p": 0.01}
    if survived is not None:
        r["falsification"] = {"survived": survived, "failed": [] if survived else ["permutation"]}
    return r


def main() -> None:
    rows = [
        # close_pos: falls with the feature in three families on D1 and one on H1 -> independent
        row(1, "breakout20_raw", "D1", "close_pos", "low", 0.2), row(2, "method_breakout20", "D1", "close_pos", "low", 0.3),
        row(3, "method_level_bounce", "D1", "close_pos", "high", -0.3), row(4, "method_ema_pullback", "H1", "close_pos", "high", -0.1),
        # adx: two families, one timeframe -> limited
        row(5, "method_ema_pullback", "D1", "adx", "high", 0.2), row(6, "method_level_bounce", "D1", "adx", "low", -0.2),
        # squeeze: both directions survive in different places -> never "independent", the opposite is a limit
        row(7, "breakout20_raw", "D1", "squeeze", "high", 0.2), row(8, "method_level_bounce", "H1", "squeeze", "high", 0.2),
        row(9, "method_range_both_sides", "H4", "squeeze", "high", -0.2),
        # run_len: one piece of evidence -> testing; depth: every confirmation failed the attacks -> refuted
        row(10, "method_ema_pullback", "D1", "run_len", "high", -0.2),
        row(11, "breakout20_raw", "H1", "depth", "high", 0.2, survived=False),
        # hour: confirmed, not attacked yet -> discovered; a not confirmed row and a middle range are ignored
        row(12, "breakout20_raw", "H1", "hour", "high", 0.2, survived=None),
        row(13, "breakout20_raw", "H1", "bar_range", "high", 0.5, verdict="not_confirmed"),
        row(14, "breakout20_raw", "H1", "bar_range", "mid", 0.5),
        # filler so that the chance control has statements to hand confirmations to
        *[row(100 + k, rule, sc, f, b, 0.0, verdict="no_effect_early") for k, (rule, sc, f, b) in enumerate(
            (r, s, f, b) for r in pr.FAMILY for s in ("D1", "H1", "H4") for f in ("vol_regime", "base_width", "ret_with") for b in ("low", "high"))],
    ]
    lib = pr.build(rows, None, "2026-12-01", permutations=50)
    P = {p["key"]: p for p in lib["principles"]}
    assert P["close_pos:down"]["status"] == "confirmed_independent" and P["close_pos:down"]["families"] == ["breakout", "level_bounce", "pullback"]
    assert len(P["close_pos:down"]["holds_in"]) == 3  # the two breakout rules on D1 are one piece of evidence
    assert "close_pos:up" not in P
    assert P["adx:up"]["status"] == "confirmed_limited" and P["adx:up"]["scales"] == ["D1"]
    assert P["squeeze:up"]["status"] == "confirmed_limited" and len(P["squeeze:up"]["opposite_found_in"]) == 1
    assert P["squeeze:down"]["status"] == "testing"
    assert P["run_len:down"]["status"] == "testing"
    assert P["depth:up"]["status"] == "refuted" and P["depth:up"]["holds_in"] == []
    assert P["hour:up"]["status"] == "discovered"
    assert not any(k.startswith("bar_range") for k in P)
    assert lib["by_status"] == {"confirmed_independent": 1, "confirmed_limited": 2, "testing": 2, "discovered": 1, "refuted": 1}
    assert lib["chance"]["permutations"] == 50 and lib["chance"]["mean_confirmed_independent"] < 1
    txt = pr.russian(lib)
    assert all(pr.STATUS_RU[s] in txt for s in pr.ORDER) and "не указание для торговли" in txt and "фильтр" not in txt

    # the next night the H1 evidence of close_pos fails its attack: the status drops and the change is kept
    rows[3] = row(4, "method_ema_pullback", "H1", "close_pos", "high", -0.1, survived=False)
    lib2 = pr.build(rows, lib, "2026-12-02", permutations=0)
    c = {p["key"]: p for p in lib2["principles"]}["close_pos:down"]
    assert c["status"] == "confirmed_limited" and c["previous_status"] == "confirmed_independent"
    assert c["first_seen"] == "2026-12-01" and c["status_since"] == "2026-12-02"
    a = {p["key"]: p for p in lib2["principles"]}["adx:up"]
    assert a["status_since"] == "2026-12-01" and a["previous_status"] is None
    print("principles: OK")


if __name__ == "__main__":
    main()
