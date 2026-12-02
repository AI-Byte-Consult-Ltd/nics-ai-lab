# NICS research program: from learning rules to forming and testing hypotheses (02.12.2026, lab 0.26.0)

Status words: **built** = in the code and covered by tests; **measured** = a number on real data
exists; **not measured** = no number on real data yet; **planned** = not built.

Trading is the first laboratory: every day reality checks the hypotheses. The loop is
data -> hypothesis -> training -> forecast -> real result -> error -> new version.

## 1. The loop in the code today (checked 02.12.2026)

| Part of the loop | Where | State |
|---|---|---|
| Observations O, representation Z = E(O, M) | `market/data.py` (scale-free candle features), encoder in `models/trading/model.py` (167K parameters) | built, trained nightly |
| World model: where price is N bars later | horizon head, down / flat / up, one horizon per timeframe | built; measured 30.11: at the majority baseline (0.442 vs 0.446), so no forecast skill yet |
| Forecast with uncertainty, several horizons (5 / 15 / 30 bars) | none | planned (stage 2) |
| Action and its consequence: W(Z, A) | signal head P(take before stop) for a trade idea; since 0.25.0 a long and a short on every candle (`market/candle_trades.py`) | built; candle trader not measured on real data (needs a laptop run) |
| Reality answers, error is measured | `scripts/score_live.py` scores each new scanner signal in the shadow, the next night `self_learn.py` compares with what followed (forward test) | built; measured 30.11: n 8932, AUC 0.589, mean R after spread -0.128 |
| Memory of experience M | nightly snapshot `data/market/<date>/`: candles, every scanner signal, signal events, shadow trades, EA-filled manual signals, own MT5 trades | built |
| New version theta(k+1) = Train(theta(k), M) | `scripts/self_learn.py`: warm challenger nightly, scratch weekly, promotion only on validation | built; warm fine-tune changes almost nothing by design (see 24.11 notes) |
| Forming hypotheses, testing them, keeping negative results | `market/discovery.py`, `scripts/discovery_research.py`, ledger | **built and measured in 0.26.0** (below) |

## 2. Does training use every real trade and its real result? Partly.

Used: every scanner signal (all modes, strong and weak), shadow trades, manual signals the EA
filled, own trades from the MT5 terminal. Each becomes a training example with its outcome.

The outcome is one bit: did price reach TP1 before the stop, re-derived from later candles
(`data.signal_outcome`). The tracker's own record is used only to check agreement.

Not used, although exported: `realized_r`, `mfe_r`, `mae_r`, `exit_price`, `final_result`,
`hit_targets` (TP2..TP4), `close_reason`, `pnl_usd`.

Not exported to the lab at all: what the user decided on a delivered signal
(`signal_deliveries.user_decision`) and where price went after the trade was closed.

So the model does not see "this calculation led to this result" in R, does not see how a person
closed, and cannot learn that a stopped trade later went to the target. Stage 1 closes this.

## 3. First step built: the lab asks its own questions (0.26.0)

`src/nics/market/discovery.py` runs the research loop for one rule without a person choosing
what to look at: events -> the rule's own trade in R -> state of the market at the event (19
features, oriented by the trade side) -> hypotheses generated mechanically (each feature low /
middle / high, then pairs of the strongest) -> formed on the early part of history, confirmed
only on the late part with a correction for the number of hypotheses (Benjamini-Hochberg, 10 %)
and a sign check on both halves of the late part -> the same search on shuffled outcomes shows
what chance alone gives -> confirmed hypotheses are tested on other timeframes with frozen
thresholds -> every hypothesis, confirmed or not, is written to
`experiments/research/hypothesis_ledger.jsonl`.

The rule's own condition is tested too (for the channel breakout: ADX > 20).

### Measured 02.12.2026 (public history, not our broker's prices; costs 0.03 R per trade)

Sets: D1 25 instruments 2017-2026 (early part before 2022); H1 34 instruments, two years;
H4 folded from H1.

| Rule | Set | Events | Rule itself, R per trade (t) | Hypotheses | Confirmed late | Chance gives (mean) |
|---|---|---|---|---|---|---|
| close beyond the 20-bar channel | D1 | 3060 | +0.016 (0.78) | 53 | 1 | 0.07 |
| | H1 | 14151 | -0.038 (-3.91) | 59 | 0 | 0.17 |
| | H4 | 3737 | -0.044 (-2.36) | 64 | 0 | 0.10 |
| same with ADX > 20 (in training) | D1 | 1968 | +0.012 (0.45) | 52 | 1 | 0.13 |
| | H1 | 10603 | -0.048 (-4.30) | 58 | 0 | 0.13 |
| | H4 | 2632 | -0.058 (-2.60) | 67 | 1 | 0.13 |
| pullback to EMA20 | D1 | 3277 | -0.102 (-4.88) | 58 | 12 | 0.58 |
| | H1 | 14959 | -0.024 (-2.47) | 59 | 2 | 0.10 |
| | H4 | 3843 | -0.053 (-2.76) | 58 | 0 | 0.27 |
| bounce from a level | D1 | 7415 | -0.074 (-4.59) | 58 | 4 | 0.30 |
| | H1 | 32088 | -0.020 (-2.56) | 58 | 0 | 0.30 |
| | H4 | 8366 | -0.015 (-0.99) | 57 | 0 | 0.10 |
| range, both sides | D1 | 981 | -0.233 (-4.57) | 57 | 0 | 0.35 |
| | H1 | 2675 | +0.010 (0.29) | 60 | 7 | 0.14 |
| | H4 | 808 | -0.014 (-0.22) | 54 | 0 | 0.07 |

What the lab found for the 20-bar breakout (the questions of 02.12):

- **Why does a breakout continue or fail, and what differs?** On hourly and four-hour bars no
  state out of 19 changes the result in a way that survives the late part: 0 confirmed of 59 and
  0 of 64, chance level 0.1-0.2. This agrees with the false-breakout study of 25.11 (12 other
  features, no profit edge). Negative result, kept in the ledger.
- **The rule's own condition ADX > 20 makes no visible difference** on any set (t -0.59, -1.71,
  +0.59 on the late parts).
- **One new condition, on daily bars only:** a breakout bar that did NOT close at its extreme
  (close position up to 0.68 of the bar) gives +0.15 R more than the rest in both periods (t 2.45
  early, 2.57 late), +0.10 R per trade in the late part (t 2.13). Shuffled outcomes give one or
  more such confirmations in 6 % of runs, so this is weak evidence, not a result to trade.
  Frozen thresholds on H1 and H4: no effect (+0.01 R, -0.01 R).

First candidate for a general principle (cognitive knowledge extraction): the same state shows
up in three of the four rule families on daily bars (breakout, pullback, level bounce; not the range rule). Entering after a daily bar that closed at its extreme
in the trade direction is worse than the rest (level bounce: -0.28 R, t -6.19 late; EMA pullback:
-0.25 R, t -4.20 late), entering after a bar that closed away from it is better (level bounce
+0.32 R, t 6.74 late). In neutral words: on the daily scale an impulse that ends at its extreme is
followed by a give-back more often than by continuation; on the hourly scale this does not hold.
Caveats: for rules whose stop depends on the bar (pullback, bounce) part of the effect may be
mechanical; public data; the trades of these rules lose on average, so "better" mostly means
"less bad". Next check: forward on broker candles from 02.12, nothing fitted.

Limits, said plainly: the hypotheses are an enumeration we designed, not ideas invented by the
neural model; the model does not take part yet. Events of correlated instruments overlap, so t
values are optimistic. Nothing here is a forecast.

## 4. Stages (each ends with a number on data it did not see; shadow only)

| # | Stage | What is built | Where | Done when |
|---|---|---|---|---|
| 0 | Hypothesis engine and ledger | this release | `market/discovery.py` | done 02.12 |
| 1a | Experience with real results | user decisions per signal exported (counts only, no user ids); one record per real trade: result in R, best and worst move, time to result, where price went in the day after the exit, how our systems recorded the close, the shadow forecast made before the result and its error; nightly report | n8n `[41 LAB]` (read-only SELECT), `fetch_market_data.py`, `market/experience.py`, `scripts/experience_report.py`, step 2d of `self_learn.py` | done 02.12 (0.27.0); first numbers on real data after the next nightly cycle |
| 1b | Real results as training targets | optional third head of the model: for every real setup it learns how far price went for the trade and against it, the time to the result and how far price went in the day after (a stopped trade that then reached the target is seen); the day-after number is hidden in training when that day reaches into validation; trial model in the nightly cycle, judged by the unchanged validation score | `models/trading/model.py`, `training/trading.py`, `train_trading.py --outcomes on`, `self_learn.py` | built 02.12 (0.28.0); done when the trial's validation score and its outcome error on fresh weeks are known on real data |
| 2 | Forecast with uncertainty | optional fourth head: the close after 5 / 15 / 30 bars as three levels (10 / 50 / 90 %) in ATR units, on every timeframe, pinball loss; targets known after the training boundary are hidden; trial model in the nightly cycle; metrics against a forecast without knowledge (the training quantiles of the same timeframe) | `models/trading/model.py`, `training/trading.py`, `train_trading.py --forecast on`, `self_learn.py` | built 02.12 (0.29.0). First measurement, public D1 + W1 only, one run: see below. Done when the same is known on our broker candles (15 min to 4 h) |
| 3 | States, not candles | states learned from the encoder output (clusters of Z) compared with hand-made ones (trend, range, transition, unstable): do they separate later outcomes on unseen data | new `market/states.py` | states differ in later volatility / direction out of sample |
| 4 | Self-research every night | discovery for every rule in the registry after the nightly cycle; new event set "where the model was most wrong" from stage 1; ledger on the CEO desk | `self_learn.py`, `discovery.py`, n8n `[42 OPS]` | the desk shows new, confirmed, refuted hypotheses per week |
| 5 | Principles library | a hypothesis becomes a principle only when confirmed on at least two rules and two scales or asset groups; principles become model inputs in a trial model that must beat the champion | `market/registry.py`, `docs/rules_registry.md` | first principle with forward evidence, or an honest "none yet" |
| 6 | Outside the market | the same engine and the stage-2 head on non-financial series (public physical and information series); does what was learned on markets help there against a model trained from zero | new `scripts/transfer_research.py` | a measured yes or no |

First measurement of stage 2 (02.12.2026, public daily and weekly history of 40 instruments, model
trained from random weights on bars before 08.05.2023, tested on 13.03.2025 onwards, one run, one
seed; our broker candles were not available in the cloud):

| Horizon | Real moves inside the 10-90 % range (honest value 80 %) | Pinball loss, model | Without knowledge | Better by |
|---|---|---|---|---|
| 5 bars | 81 % of 13 188 | 0.408 | 0.417 | 2.3 % |
| 15 bars | 80 % of 12 688 | 0.711 | 0.727 | 2.2 % |
| 30 bars | 82 % of 11 938 | 1.025 | 1.052 | 2.6 % |

Read plainly: the range is honest (it holds about as many outcomes as it claims) and slightly
narrower than a fixed range. The gain is small, on daily bars only (about +2.7 %; on weekly bars
none), and samples of neighbouring days overlap, so it is not yet evidence of a forecast of
direction. It is a past test, not a forecast of future results.

Order of work: 1 and 2 first (they give the model real results and a forecast that can be
wrong in a measurable way), 4 and 5 run on top of them, 3 and 6 are research with uncertain
outcome. The candle trader of 0.25.0 is the action model W(Z, A) of this program and still needs
its first run on real data.

## 5. How to run

```bat
.\scripts\windows\discovery.bat                  :: channel breakout, D1 + H1 + H4
.\scripts\windows\discovery.bat --rule all       :: all five rules
```

Result: `experiments\research\discovery_<rule>_last.txt`, ledger
`experiments\research\hypothesis_ledger.jsonl`. Test: `python tests/test_discovery.py`.
