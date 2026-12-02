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
| 1a | Experience with real results | user decisions per signal exported (counts only, no user ids); one record per real trade: result in R, best and worst move, time to result, where price went in the day after the exit, how our systems recorded the close, the shadow forecast made before the result and its error; nightly report | n8n `[41 LAB]` (read-only SELECT), `fetch_market_data.py`, `market/experience.py`, `scripts/experience_report.py`, step 2d of `self_learn.py` | done 02.12 (0.27.0). Since 0.30.0 real closes come from the algo-trading accounts (every open and close the EA reports: take, stop, stop-out, other), shown per account and per way of closing in the nightly report; report only, not training. The bot has no other users yet (decision of 02.12). First numbers on real data after the next nightly cycle |
| 1b | Real results as training targets | optional third head of the model: for every real setup it learns how far price went for the trade and against it, the time to the result and how far price went in the day after (a stopped trade that then reached the target is seen); the day-after number is hidden in training when that day reaches into validation; trial model in the nightly cycle, judged by the unchanged validation score | `models/trading/model.py`, `training/trading.py`, `train_trading.py --outcomes on`, `self_learn.py` | built 02.12 (0.28.0); done when the trial's validation score and its outcome error on fresh weeks are known on real data |
| 2 | Forecast with uncertainty | optional fourth head: the close after 5 / 15 / 30 bars as three levels (10 / 50 / 90 %) in ATR units, on every timeframe, pinball loss; targets known after the training boundary are hidden; trial model in the nightly cycle; metrics against a forecast without knowledge (the training quantiles of the same timeframe) | `models/trading/model.py`, `training/trading.py`, `train_trading.py --forecast on`, `self_learn.py` | built 02.12 (0.29.0). First measurement, public D1 + W1 only, one run: see below. Done when the same is known on our broker candles (15 min to 4 h) |
| 3 | States, not candles | the model's own summary of a window (encoder output) cut into 6 groups by k-means on its training period, against five hand-made states (range, transition, trend up, trend down, unstable); both judged on the model's test period: how much of the spread of the later move a state removes, against shuffled labels and against the usual behaviour of the instrument itself | `market/states.py`, `scripts/states_research.py` | built 02.12 (0.30.0). First measurement, public D1 + W1, one model, one test period: see below. Done when repeated on broker candles and on a second test period |
| 4 | Self-research every night | after the nightly cycle: hypotheses for every rule the engine knows (five rule families, D1 + H1 + H4), the ledger with stable ids (first test date, changed verdicts kept), the states study on the champion, summary of the night on the private dashboard: new, confirmed, no longer confirmed, and where the shadow forecasts were most wrong | `scripts/research_night.py`, step 4c of `self_learn.py`, `discovery.py` | built 02.12 (0.30.0); test run on public data: 872 hypotheses, 28 confirmed, chance gives about 3. NOT built: the other 29 rules of the registry are not event sets of the engine yet; "where the model was most wrong" is listed as questions, not yet turned into hypotheses |
| 5 | Falsification and principles library | every confirmed hypothesis is attacked (permutation, one instrument removed, stretches of time, longs and shorts, shuffled bars, lookahead); survivors are merged by state feature and direction across rule families and timeframes into principles with five statuses, limits of applicability and a chance control; kept apart from the ledger | `market/falsify.py`, `market/principles.py`, `research_night.py` | built 02.12 (0.32.0). First run on public data: 16 of 28 confirmed hypotheses survive; one principle "confirmed in limited conditions" (daily bars, three rule families), none confirmed independently. NOT built: principles as inputs of a trial model |
| 6 | Outside the market | six artificial systems drawn as candle charts (random walk as the control, harmonic, damped and coupled oscillators, logistic map, cellular automaton), test on parameters not seen in training; three models of one architecture learn the 5 / 15 / 30 bar forecast: random weights, NICS weights, NICS weights shuffled inside every tensor (same scale, no knowledge) | `scripts/transfer_research.py` | measured 02.12 in the cloud (300 steps, 3 seeds, weights `cloud-forecast-d1`): after 300 steps the NICS weights are ahead of both other models on the three oscillators (skill +0.19 against +0.01 from random weights and +0.09 to +0.12 shuffled); no difference on the cellular automaton; slightly worse on the logistic map and on the random walk (-0.02 to -0.03). The early lead also appears on the random walk, so it is a start from a sensible forecast width, not transfer. No model is calibrated on unseen oscillator periods (26 to 49 % of moves inside the band that should hold 80 %) and training had not converged. One set of weights, one run length: a candidate finding, not a proof |
| 7 | Knowledge boundaries | novelty of a bar (distance of the model's summary to training summaries), four bands from familiar to unknown, forecast skill and range coverage per band, does the model widen its range where it is wrong more | `market/states.py`, `scripts/states_research.py` | measured 02.12 in the cloud: skill stays positive in every band (+1.0 / +3.1 / +4.5 / +2.4 %), coverage falls from 82 % to 72 % on the 1 % of bars furthest from training; own range against miss +0.13 to +0.16. One model, one period |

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

First measurement of stage 3 (02.12.2026, same model and data as above: 13 213 test bars from
13.03.2025 that the model never saw). Share of the spread of the later outcome removed by knowing
the state (0 % = none); in brackets the stricter test, where the usual behaviour of the instrument
itself is already known:

| Later outcome | States the model found itself | Hand-made states |
|---|---|---|
| size of the move after 5 bars | +2.04 % (+0.28 %) | -0.24 % (-0.76 %) |
| size of the move after 15 bars | +1.83 % (+2.23 %) | -0.74 % (-0.91 %) |
| size of the move after 30 bars | +3.00 % (+3.49 %) | -0.85 % (-2.38 %) |
| the move itself after 15 bars | +2.84 % (+1.29 %) | +0.30 % (-0.02 %) |

All eight numbers of the learned states are above 20 shuffles of the labels; the hand-made ones
are not (one exception, +0.30 %). The two namings agree on 48 % of bars: every learned state is
mostly "range" by the hand-made measure, so the model groups windows by something else. Read
plainly: what the encoder learned carries a little information about what comes next, and five
states drawn by hand from two measures carry none out of sample. Limits: one model, one test
period (2025-2026, mostly rising markets, which helps the direction number), daily and weekly
public bars, neighbouring bars overlap, a share of 2-3 % is small. A candidate, not a proof and
not a trading rule.

Order of work: 1 and 2 first (they give the model real results and a forecast that can be
wrong in a measurable way), 4 and 5 run on top of them, 3 and 6 are research with uncertain
outcome. The candle trader of 0.25.0 is the action model W(Z, A) of this program and still needs
its first run on real data.

## 5. How to run

```bat
.\scripts\windows\discovery.bat                  :: channel breakout, D1 + H1 + H4
.\scripts\windows\discovery.bat --rule all       :: all five rules
```

Night of self-research by hand (the nightly cycle runs it itself, `self_learn.py --no-research` skips it):

```bat
python scripts\research_night.py --snapshot data\market\<date>
python scripts\states_research.py --snapshot data\market\<date>
```

Summary of the night: `experiments\trading\nics-trading-nano\shadow\research_last.txt`, states:
`experiments\research\states_last.txt`.

Result: `experiments\research\discovery_<rule>_last.txt`, ledger
`experiments\research\hypothesis_ledger.jsonl`. Test: `python tests/test_discovery.py`.
