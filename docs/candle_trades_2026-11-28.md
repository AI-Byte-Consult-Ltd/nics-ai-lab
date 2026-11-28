# NICS Trading learns on every candle (28.11.2026, lab 0.25.0)

Status words used here: **built** = in the code and covered by tests on synthetic data;
**not measured** = no number on real data yet (the data lives on the laptop);
**planned** = not built.

## 1. What training did before this change (checked in the code)

| Part of the original design | State before 0.25.0 |
|---|---|
| Learn on all timeframes and candles | Partly. The *horizon* head learned on every timeframe (1min..1week), but only the question "where is the close N bars later: down / flat / up". No stop, no take, no trade. |
| Learn on scanner trades and their outcomes | Yes. The *trade* head learned P(take before stop) on scanner signals (all modes, strong and weak), shadow trades, EA and own trades, and method setups on history, each labelled from later candles. |
| Know what a trade gives on ANY candle | No. The trade head saw only the moments somebody had already picked. A candle nobody picked was outside what it had learned. |
| Both sides equally | No. Real setups are one-sided (26.11: 1275 scanner longs against 131 shorts), and nothing balanced them. |

Result seen on 28.11: asked on every 15-minute candle of Friday 27.11, the model chose SHORT
on all 1392 candles of a rising day (97 trades, -40.15 R), with expected results that did not
depend on the threshold. That is the behaviour of a head used outside its training data.

## 2. What is built

1. **A long and a short on every sampled candle** (`src/nics/market/candle_trades.py`).
   Every timeframe: 1min (one candle in 30), 5min (1 in 6), 15min (1 in 2), 1h, 4h, 1day, 1week
   (every candle); public history one candle in 3. Decided at the candle's close, entry at that
   close. Both sides get the same stop distance and the same take distance:
   - stop 1.0 / 1.5 / 2.5 ATR of the timeframe, or (about a third of the candles, from 15min up)
     the wide-stop rule of 27.11: beyond the 20-bar level plus 0.3-0.5 of the average daily
     range. The distance is the larger of the two sides, so both stops are beyond their level;
   - take 1, 2 or 3 stop distances.
   Outcome from later candles: take first = 1, stop first = 0, both in one candle = stop.
   Still open after 192 candles = time exit: it does not teach the take/stop head, but the
   simulation closes it at the market price and counts the real result. A candle is used only
   if both sides have a known result, so longs and shorts are always exactly equal in number.
2. **Mirrored charts** (`src/nics/market/mirror.py`). In training every sample (candle trades,
   scanner and other setups, horizon samples) is used as it is or upside down, 50/50. A long on
   the chart and a short on the mirrored chart are the same trade with the same outcome, so the
   history cannot teach "one side is better". Each input has an exact mirror rule; the test
   compares them with the inputs of a really reflected series.
3. **Separate long and short scores, spread-aware threshold.** On a candle the model scores its
   long and its short. Each score is the average of two passes: the trade on the chart and the
   opposite trade on the mirrored chart, so the scores are exactly symmetric. Expected result
   = P x take - (1 - P) - spread, in R. The better side is opened only if its expected result
   is at least a threshold; the threshold is chosen on validation and never on test.
4. **Scanner trades and outcomes stay as supervised examples**: half of every trade-head batch
   is real setups (scanner, shadow, EA, own trades, methods) with their own loss, half is
   candle trades with its own loss. The setup kind, strategy version and scanner scores remain
   inputs, so the model sees "this kind of trade, in this context, ended like this".
5. **Check on fresh weeks** (`scripts/candle_trader.py`):
   - `train`: the usual time split; the newest part of our broker data is the test period;
   - `walkforward`: for each of the last N full weeks a fresh model is trained only on what
     was known before that week (2 weeks before it are validation) and trades that week.
   Every instrument-week is marked up / down / flat by its move in average daily ranges, and
   results are reported by that mark.
6. **Release gate** (all on the test period, `candle_trades.gate`): at least 100 trades; at
   least 5 up and 5 down instrument-weeks in the test; long share of trades between 30 and
   70 %; in up weeks the long is preferred more often than in down weeks (by 5 points or more);
   average result after spread above 0; not losing (worse than -0.05 R) in up weeks nor in
   down weeks. Short-on-every-candle fails three of these even in a falling market (tested).
7. **Where the model lives.** A model that passes is kept as
   `experiments/trading/nics-trading-nano/trader/`. It never replaces the champion that scores
   scanner signals, and nothing reads it for trading. The nightly cycle trains one such model
   on the first night and then on scratch nights (weekly); a failure there cannot fail the cycle.

## 3. No look-ahead

- Inputs and the stop of a candle trade use candles up to and including the decision candle;
  the average daily range uses finished days only. Test: changing all later candles does not
  change anything decided earlier.
- Time split: a trade is in train / validation only if its result was known before the next
  part starts. Public history only teaches. The test period is touched once, at the end.
- Early stopping and the threshold use validation only.
- Vectorised outcomes are checked against a plain candle-by-candle walk.

## 4. What is recorded for every run

`release/training-manifest.json`: git commit, seed, full config, feature lists, checksums of
the snapshot files, split boundaries, counts of candle trades (long, short, time exits, wide
stops, by timeframe, public), counts of real setups by kind and by side.
`release/metrics.json` -> `candle`: AUC / Brier of the candle head on validation and test (all,
long, short, by timeframe), the trader simulation (trades, R after spread, by side, by week
direction, expected against real R), every gate check with its value.
`shadow/candle_trader_last.txt`, `shadow/candle_walkforward_last.txt`: short summaries.

## 5. Known limits

- **Not measured on real data yet.** Tests use random walks, where the gate rightly fails.
- The simulation: one open trade per instrument, entry at the candle close, the spread of that
  candle as the only cost (no commission, swap or slippage), no cap on open trades in total,
  no news or session rules. It is a research measure, not an account statement.
- One stop/take construction per candle is drawn at random (fixed seed), not all nine.
- Time exits are left out of the take/stop target, so the expected result ignores them; the
  simulation counts them, which is why expected and real R are reported side by side.
- Weekly retraining only (nightly warm fine-tuning does not move the model, see 24.11).
- The test period of `train` is about two weeks; `walkforward` is the wider check.

## 6. Planned, not built

- Daily shadow list "what the trader model would open today" next to the scanner.
- A desk block for the trader gate (today: text files on the laptop and a key in the nightly report).
- Using the trader model for scanner-direction opinions (today the old champion does that).
- Any use in live signals or the EA: only after the gate holds for several weeks, and only by
  Alexander's decision.
