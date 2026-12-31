# Changelog

All notable changes to this repository are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows
[Semantic Versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`):

- **MAJOR** -- breaking changes to checkpoint format, telemetry schema, or
  repository layout that downstream consumers (the website API, R2 sync)
  depend on.
- **MINOR** -- a new capability: a new model, a new dataset, a new pipeline
  stage.
- **PATCH** -- fixes, docs, tooling that don't add or break a capability.

Every merged change bumps [`VERSION`](VERSION) and gets an entry here --
no silent, unversioned changes.

## [0.37.0] - 2026-12-31

Signal cards after the first release (Alexander 31.12.2026: tune the cards once a week, a bigger
exam, a new version only if it passes the exam better than the previous one).

- `scripts/language_auto.py`: once a card release exists, the card task gets one run a week
  (90 min, at most what leaves the main model its minimum); the other nights go to the main model.
- `scripts/language_card_tune.py`: the final exam is 300 answers with greedy decoding, the way the
  server writes the card (n8n [76]); the quick 60-answer check stays for progress. A release is
  written only when the exam passes `--release-at` AND beats the newest card release's exam (its
  result is kept as `exam-300.json` next to it). The slot has no step limit, time decides.
- `src/nics/text/card.py` `facts_from_signal`: [01 CORE] signals carry no `d1w1` tag when the card
  is written; the daily trend of `mtfShadow` now gives the counter-trend risk (never a "with the
  trend" reason, which would also claim the weekly trend). Same rule as the server engine.

## [0.36.1] - 2026-12-30

- A remotely requested NICS Language run never started on Windows: `language_remote.py` opened
  `logs\language_remote.txt` for the child's output while the 2-minute task already held it
  (PermissionError, seen 22.11 and 30.12). The run now writes `logs\language_remote_run.txt`.

## [0.36.0] - 2026-12-30

NICS Language task "card": the "why" and "risk" lines of the Telegram signal card, so our own
model can replace the third-party model there (Alexander 30.12.2026: needed at once).

- `src/nics/text/card.py`: our own phrase bank (ru, en, es), closed-vocabulary facts from the
  scanner's fields (`facts_from_signal`), the template answer and `check()`: every line must be,
  word for word, one of our sentences for a statement that is TRUE for the signal, two reasons
  (the first about the setup), the expected number of risks, no digits. A failed card is shown
  with the template lines.
- `scripts/language_card_tune.py`: focused run in its own slot `experiments/text/nics-text-micro-card/`,
  started from the main model's newest weights (main experiment untouched), batches half card
  records, half replay of the main tokens; code check every 300 steps; a release folder
  `releases/language/nics-text-micro-card-step-XXXXXX/` when 90 % or more pass; report to the
  dashboard as model `nics-language-card`.
- `language_auto.py` gives the card run nearly all of a run (at most 240 min) until the first
  card release exists, then the main plan continues. Card records also join the main token mix
  (`make_language_examples.py`, 30 000 records); a changed `card.py` rebuilds the tokens.
- `scripts/eval_card.py`; the night report adds the card check.

## [0.35.2] - 2026-12-09

### Fixed
- `import_broker_report.py` read nothing from an MT5 history report saved by a Russian-language
  terminal ("Отчет торговой истории": Позиции / Ордера / Сделки). Both languages are read now.

## [0.35.1] - 2026-12-07

### Fixed
- The nightly cycle has failed at the direction report since 05.12 (and so trained nothing): since
  0.34.1 the child scripts print UTF-8, but `self_learn.py` read their output with the Windows code
  page (cp1252); a byte it cannot decode killed the reader thread, the output became `None`, and
  `None + str` ended the cycle ("unsupported operand type(s) for +: 'NoneType' and 'str'").
  `self_learn.py` and `candle_trader.py` now read child output as UTF-8 (undecodable bytes replaced).

## [0.35.0] - 2026-12-06

### Added
- Broker trade reports as training data (`scripts/import_broker_report.py`): MT5 "Trade History
  Report" (.xlsx) and MT4 "Detailed Statement" (.htm) become `own_trades_<label>.csv` in the
  existing own-trades format, for accounts whose terminal is not on the laptop and for trade
  histories shared with us. Server time -> UTC (UTC+2 / +3 by US summer time, checked against a
  public BTC price), SL/TP from the opening order, no account number or name written,
  `provenance.json` per label (file, sha256, broker, dates, counts). Re-importing a newer report of
  the same account adds only new positions.
- `self_learn.py` copies `data/own_trades/` and `experiments/trading/nics-trading-nano/own_trades/`
  into every night's snapshot.
- `data.rebase_foreign`: another broker's prices are shifted onto our feed by the median entry gap
  per label, symbol and week before labelling on our candles; risk and reward distances unchanged.
- `data.dedupe_own_trades`: a trade that executed one of our scanner / EA manual ideas, or the same
  position present in two files, is counted once.
- `canonical_symbol`: other brokers' names (btcusdt, us2000, ger_40, FRA_40, USOIL, NVDA.us, ...).

### Unchanged
- Model, features, setup kinds and the time split are unchanged: the split boundaries come from
  candle samples, so added trades fall into train / val / test by their own time. Docs:
  `docs/broker_reports_2026-12-06.md`.

## [0.34.1] - 2026-12-03

### Fixed
- Laptop code was stuck at 28.11 (0.25.0): every night since then `git pull --ff-only` failed with
  "Cannot fast-forward to multiple branches" whenever GitHub had a new branch, so the laptop never
  got 0.26-0.34. All `.bat` files and the remote Language start now pull `origin main` explicitly.
- `direction_report.py` and `rules_shadow.py` crashed every night on the Windows console code page
  (UnicodeEncodeError cp1252 on Russian text), so the direction and rules reports were skipped.
  The `.bat` files that run Python now set `PYTHONIOENCODING=utf-8`.

## [0.34.0] - 2026-12-02

### Added
- Knowledge boundaries (research program direction 4), inside the states study (`market/states.py`,
  `scripts/states_research.py`, so it runs every night with it): novelty of a bar = distance of the
  model's own summary of it to the summaries of training bars; four bands whose edges are the
  distances of training bars themselves ("unknown" = further than 99 % of them). On the model's
  test period, per band: forecast skill against the forecast without knowledge and the share of
  real moves inside the 10-90 % range. Two rank correlations with a shuffle control: novelty against
  the excess forecast loss, and the model's own range width against how far its middle forecast was off.
- First measurement (cloud, public D1 + W1, weights `cloud-forecast-d1`, test from 13.03.2025):
  familiar 42 % of bars, skill +1.0 %, in range 82 %; less familiar 45 %, +3.1 %, 82 %; unfamiliar
  12 %, +4.5 %, 79 %; unknown 1 %, +2.4 %, 72 % (should be 80 %). So the forecast does not lose its
  edge on unfamiliar bars, but its range becomes too narrow on the 1 % furthest from training. The
  model widens its range where it is further off (rank correlation +0.13 to +0.16, above chance).
  One model, one period, overlapping bars: a candidate finding.

## [0.33.0] - 2026-12-02

### Added
- Transfer beyond trading (`scripts/transfer_research.py`, research program direction 12): six
  artificial systems drawn as candle charts (random walk as the control, harmonic, damped and
  coupled oscillators, logistic map, one-dimensional cellular automaton), with training parameters
  and unseen test parameters. Three models of one architecture learn the 5 / 15 / 30 bar forecast:
  random weights, the weights of a trained NICS Trading model, and those weights shuffled inside
  every tensor (same scale, no knowledge). Skill against the forecast without knowledge at several
  steps and seeds; "knowledge helps" only when the NICS weights beat BOTH other models by more than
  two standard errors. Every run is appended to `experiments/research/runs.jsonl`.
- First measurement (cloud, 300 steps, 3 seeds, weights `cloud-forecast-d1`): ahead of both other
  models on the three oscillators at the end of training (skill about +0.19 against +0.01 from
  random weights and +0.09 to +0.12 shuffled), no difference on the cellular automaton, slightly
  worse on the logistic map and the random walk. The early lead is also there on the random walk,
  so it is not counted as transfer. Coverage on unseen oscillator periods is poor for every model
  (26 to 49 % instead of 80 %). A candidate finding from one set of weights; a simulation says
  nothing about the physical world.
- `tests/test_transfer.py`.

## [0.32.0] - 2026-12-02

### Added
- Falsification (`market/falsify.py`): every hypothesis confirmed by the discovery engine is
  attacked with its thresholds frozen: permutation of outcomes inside each instrument, removal of
  any one instrument, four stretches of time, longs and shorts apart, the same rule on charts
  whose bars are put in a random order (a mechanical effect of the trade construction), and a
  lookahead check of the state. The ledger keeps the result of every check. `ledger_fdr` repeats
  the multiple-testing correction over the whole ledger.
- Principles library (`market/principles.py`, files `experiments/research/principles.json` and
  `.txt`, kept apart from the hypothesis ledger): hypotheses that survived are merged by state
  feature and direction across rule families and timeframes, with the statuses discovered,
  testing, confirmed in limited conditions, confirmed independently, refuted, the places where a
  principle holds and where the opposite was found, and a chance control of the grouping.
- `research_night.py` writes one record per night to `experiments/research/runs.jsonl`: run id,
  code version and commit, data checksums, parameters, seed, result.

### Measured (02.12.2026, public daily and two-year hourly history, one run)
- Of 28 confirmed hypotheses 16 survived every attack; 8 failed the permutation test, 7 the
  long / short test, 1 the test over stretches of time. None was mechanical, none leaked the future.
  With the correction over the whole ledger (872 hypotheses) 20 stay confirmed.
- Library: 1 principle confirmed in limited conditions (daily bars only, three rule families:
  the closer the event bar closes to its extreme in the trade direction, the worse the trade
  against the rule's other trades), 5 being tested, 3 refuted, none confirmed independently.
  Chance alone gives 0.69 "limited" and 0.33 "independent" principles on average.

## [0.31.0] - 2026-12-02

### Changed
- Nightly cycle: the champion is no longer replaced on the validation score alone (decision of
  02.12.2026). The validation winner becomes a candidate with frozen weights
  (`candidate/`, `candidate.json`). After 7 days both the candidate and the champion are scored on
  our own setups that appeared after the nomination (`eval_trading.py --fresh-since`); the
  candidate replaces the champion only if it is better there too, otherwise it is dropped. Every
  decision is kept in `candidate_history.jsonl`. Config block `self_learning.promotion_gate`.
  The very first model, when there is no champion to compare with, is still taken at once.

### Added
- `self_learn.py --rollback`: puts the previous champion back from its kept release folder.

## [0.30.0] - 2026-12-02

### Added
- Market states (research program, stage 3): `market/states.py` and `scripts/states_research.py`.
  The encoder output of a trained model is cut into 6 groups by k-means on the model's training
  period and compared with five hand-made states on its test period: how much of the spread of
  the later move (size after 5 / 15 / 30 bars, direction after 15) a state removes, against
  shuffled labels and against the usual behaviour of the instrument. First measurement in
  `docs/research_program_2026-12-02.md` (public D1 + W1, one model, one test period).
- Self-research every night (stage 4): `scripts/research_night.py`, step 4c of `self_learn.py`
  (`--no-research` skips it, config block `research_night`). Hypotheses for all five rule
  families, the states study, and a summary of the night on the private dashboard
  (`shadow/research_last.txt`). A failed step is named in the summary and does not stop the night.
- Real closes of the algo-trading accounts in the experience report: new optional snapshot table
  `algo_events.csv` (opens and closes the EA reports), section per account and per way of closing.
  Report only, never training.

### Changed
- Hypothesis ledger: ids no longer depend on the date range and the numeric thresholds, so a
  hypothesis keeps its id from night to night; rows keep the first test date and the previous
  verdict when it changes. Rows with old ids are dropped once and retested (`key` 2).
- `fetch_market_data.py`: a failed optional table (`signal_decisions`, `algo_events`) gives an
  empty file instead of stopping the nightly cycle.

### Not built
- The other rules of the registry are not event sets of the hypothesis engine yet (five of them
  are); "where the model was most wrong" is listed in the summary, not turned into hypotheses.

## [0.29.0] - 2026-12-02

### Added
- Forecast head (trial): the model can forecast where the close will be after 5, 15 and 30 bars
  as three quantile levels (10 / 50 / 90 %) in ATR units, on every timeframe. Optional fourth
  head of `NicsTradingModel` (`n_forecast`, off by default), `pinball_loss`, targets and metrics
  in `training/trading.py` (`forecast_targets`, `forecast_metrics`: share of real moves inside
  the range and pinball loss against the training quantiles of the same timeframe).
  `train_trading.py --forecast on|off|config`, config block `forecast`. Targets that become
  known after the training boundary are hidden in training; validation counts only targets known
  before the test starts. The head takes part in choosing the best training step; `val_score` in
  `metrics.json` is unchanged and stays comparable with the champion.
- `self_learn.py`: forecast trial next to the other trials, summary in
  `shadow/forecast_trial_last.json` and `.txt` (the text goes to the private dashboard).
  Test `tests/test_forecast_head.py`.

### Measured
- Public daily and weekly history only (one run, one seed, test from 13.03.2025): the 10-90 %
  range held 81 / 80 / 82 % of real moves at 5 / 15 / 30 bars; pinball loss 2.2-2.6 % below the
  forecast without knowledge. Small, daily bars only, not evidence of a direction forecast.
  Not measured on our broker candles yet. Table in `docs/research_program_2026-12-02.md`.

### Compatibility
- A model without the head has the same weights layout and outputs as before; existing releases
  load unchanged. `load_release` and a warm start follow the layout of the weights.

## [0.28.0] - 2026-12-02

### Added
- Outcome head (trial): the model can learn the whole result of a real trade, not only "TP1
  before the stop". Optional third head of `NicsTradingModel` (`n_outcome`, off by default) with
  four numbers per setup in units of the trade's risk: furthest move for the trade, furthest move
  against it, share of the allowed time until the result, furthest move for the trade in the day
  after the result. Targets come from `experience.path_outcome`; unknown ones are skipped by the
  loss; the day-after number is hidden in training when that day ends after the training
  boundary (no look into validation). `train_trading.py --outcomes on|off|config`, config block
  `outcomes` (enabled false, trial true, loss_weight 0.5). `metrics.json` gets `outcome`: error
  per number on validation and test against a forecast without knowledge (training median).
- `self_learn.py`: outcome trial next to the trend and add-on trials (first night, then on
  scratch nights): a fresh model with the head, judged by the unchanged validation score, which
  does not contain the head's own loss. Summary in `shadow/outcome_trial_last.json` and `.txt`
  (the text goes to the private dashboard). Test `tests/test_outcome_head.py`.

### Compatibility
- A model without the head has the same weights layout and the same outputs as before; every
  existing release loads unchanged. `load_release` and a warm start follow the layout of the
  weights, whatever the config says.

### Notes
- Not measured on real data yet: the first numbers come from the next nightly cycle. On trial
  nights the cycle is longer by one training run.

## [0.27.0] - 2026-12-02

### Added
- Experience records (`src/nics/market/experience.py`, `scripts/experience_report.py`, test
  `tests/test_experience.py`): one record per real trade idea (scanner signal strong or weak,
  shadow trade, EA-filled manual signal, own MT5 trade) with the plan's result in R, best and
  worst move until the result, what price did in the day after the result (stopped and then
  reached the target; took and then ran on or came back to the entry), how our systems recorded
  the close, what users decided on the delivered signal (counts, no user ids) and the shadow
  forecast made before the result with its error. Nightly step 2d of `self_learn.py` writes
  `shadow/experience.csv`, `experience_last.json` and `experience_last.txt`; the text goes to
  the private dashboard with the direction and rules summaries. A score made after the result
  is never counted as a forecast; an unfinished day after the result leaves the fields empty.
- `scripts/fetch_market_data.py`: new table `signal_decisions.csv` (per signal: deliveries, sent,
  accepted, declined, expired, pending), from a new read-only branch of the lab export.

### Notes
- Records and report only. Training targets are unchanged in this release (still "TP1 before
  the stop"); real results as targets come as a trial model (stage 1b of
  `docs/research_program_2026-12-02.md`). No numbers on real data yet: the first report appears
  after the next nightly cycle.

## [0.26.0] - 2026-12-02

### Added
- Hypothesis discovery (`src/nics/market/discovery.py`, `scripts/discovery_research.py`,
  `scripts/windows/discovery.bat`, test `tests/test_discovery.py`): for one rule the lab builds
  the events, the rule's own trade in R and the state of the market at the event, generates
  hypotheses mechanically (each state feature low / middle / high, pairs of the strongest),
  forms them on the early part of history and confirms them only on the late part
  (Benjamini-Hochberg 10 %, same sign in both halves), runs the same search on shuffled outcomes
  as a chance control, tests confirmed hypotheses on other timeframes with frozen thresholds and
  writes every hypothesis with its verdict to `experiments/research/hypothesis_ledger.jsonl`.
  Rules: close beyond the 20-bar channel (with and without ADX > 20), EMA20 pullback, level
  bounce, range both sides. The rule's own condition is tested as well.
- `docs/research_program_2026-12-02.md`: the research program mapped to the code, what training
  really uses from our trades, the first measured results and the stages.

### Notes
- Research only: nothing is sent to users, the scanner, any model in use, any account or any EA.
- Measured on public history on 02.12.2026 (numbers in the doc). The hypotheses are an
  enumeration, the neural model does not take part yet.

## [0.25.0] - 2026-11-28

### Added
- NICS Trading learns on every candle, not only on the moments the scanner picked
  (`docs/candle_trades_2026-11-28.md`). On every sampled candle of every timeframe: a long and
  a short with the same stop and take (ATR stops and the wide-stop rule of 27.11), labelled from
  later candles, always as many longs as shorts (`src/nics/market/candle_trades.py`).
- Mirrored charts in training and exactly symmetric long / short scores in scoring
  (`src/nics/market/mirror.py`, `trading.predict_rows(symmetric=True)`).
- The model as its own trader: `scripts/candle_trader.py train | walkforward`, simulation with a
  spread-aware threshold chosen on validation, results by up / down weeks, and a release gate
  that a one-sided model cannot pass. A passing model is kept apart as `trader/`; the champion
  for scanner signals is not replaced. Windows: `candle_train.bat`, `candle_walkforward.bat`.
- `train_trading.py --candle-trades on|off`, `--val-from / --test-from / --test-until` for
  walk-forward splits. `self_learn.py` trains the trader model on the first night and on
  scratch nights (`--candles` forces it); a failure there never fails the cycle.

### Notes
- Trial, off by default: with `candle_trades.enabled: false` training, the champion, shadow
  scoring and opinions behave as in 0.24.0. Shadow only: nothing is sent to users, the scanner,
  any account or any EA.
- Not measured on real data yet: tests run on synthetic random walks only.

## [0.24.0] - 2026-11-27

### Added
- Risk discipline and trade management from two trading-psychology books, written as our own
  testable rules (no book text, no names): `src/nics/market/discipline.py`,
  `scripts/discipline_research.py`, report `docs/discipline_research_2026-11-27.md`.
  Confirmed: trades are independent, fixed risk, trailing exits beat a fixed take on an entry
  with an edge. Rejected: streak or 20-trade-window sizing, a 24-hour time stop, averaging down.
  Adding to winners earns only by adding exposure.
- Add-on setups `method_add_on_winner` (`methods.add_on_winners`): a method setup at +1 R before
  its stop gives a second setup with the stop at the first entry. Nightly **trial**
  (`add_ons.trial`): `self_learn.py` trains one extra fresh model with them (first night, then on
  scratch nights); the setups only teach and never enter validation or test, so the trial is
  judged on the champion's validation set. A loaded model keeps its own schema (manifest).
  `train_trading.py --add-ons on|off`.
- Registry statuses "trial" and "checked"; author names of the reviewed books added to the
  hashed banned list.

## [0.23.0] - 2026-11-27

### Added
- NICS Language task "aquaterra-chat": 142 hand-written examples in the game's chat format
  (`data_registry/language_tasks/aquaterra-chat.jsonl`, English, 16 topics, our own phrases
  with `{placeholders}` that the game fills in; no personal data, no dialogue of a real
  resident). `make_language_examples.py` holds about a tenth of the distinct records out
  for validation and repeats the rest 200 times (about 3 million tokens, close to 2 % of
  the training tokens), so the task is not lost among the corpus.
- `language_auto.py` rebuilds the tokens once when a task file is added or changed; the
  tokenizer and the checkpoint stay, training continues.

## [0.22.0] - 2026-11-26

### Added
- NICS Language releases for other products: `scripts/release_language.py` and
  `scripts/windows/language_release.bat` make one folder under `releases/language/` with
  the weights only (`model.safetensors`), the tokenizer, the config, a manifest (step,
  validation loss, lab version, text sources), a README with the loading code and
  checksums. Training is not touched. Decision of 2026-11-26: the lab is the single
  source of truth for the weights; products receive releases and send dialogues back.

## [0.21.0] - 2026-11-26

### Added
- Research only, nothing is sent to users, the scanner or any EA.
- `src/nics/market/replay_edge.py`, `scripts/replay_edge_research.py`, `tests/test_replay_edge.py`:
  search for conditions with an edge in the multi-year replay of the live scanner (47 thousand
  simulated trades 2022-2026, 12 instruments). Gradient boosting in numpy plus ridge, walk-forward
  by calendar year, shuffled-target control. Result on real data: no condition found for any of
  the four entry/stop constructions; the best fifth of trades by score is still about -0.02 to
  -0.045 R on unseen years.
- `src/nics/market/dip_long.py`, `scripts/dip_long_research.py`, `tests/test_dip_long.py`: daily
  long-only rule "buy a short dip inside a long uptrend, sell on the first close above the 5-day
  mean", with costs and financing, per-period table and a daily mark-to-market portfolio with a
  cap on open positions. Result on public daily history (1990-2026): six stock indices, three
  lower closes in a row: +0.34 % per trade after costs, t 6.5, positive in all five periods;
  as a portfolio about +4.5 % a year at a 26 % drawdown (Sharpe near 0.55), losing years 7 of 36.
  Today's large stocks look stronger but the list is survivor-biased. Metals, oil and forex: no
  effect. The mirrored short rule does not work.
- `experiments/research/` is ignored: outputs are rebuilt by the scripts.

## [0.20.1] - 2026-11-25

### Added
- NICS Vision Geo: `scripts/train_geo.py --continue` and `scripts/windows/geo_continue.bat`
  continue training from the weights of the latest run (same classes, lower learning rate,
  30 epochs by default) instead of random weights. The starting weights are scored on
  validation first and stay the result unless a later epoch beats them, so a continued run is
  never worse on validation; the report says which happened.

## [0.20.1] - 2026-11-25

### Fixed
- `false_breakout`: the first laptop run gave about -0.3 R per trade for every entry
  construction (t about -19). Most of it came from counting a trade as a loss whenever its stop
  and take were both inside one hourly bar, which is frequent right after a breakout. Such trades
  now count as 0 R (unknown order) and their share is printed. Constructions are also shown per
  filled trade: with a negative average, a construction that enters less often looked better
  only because it traded less.
- The summary lists instruments skipped for lack of long history (the first run had long
  history for 2 instruments only).

## [0.20.0] - 2026-11-25

### Added
- False-breakout research on public hourly history (`src/nics/market/false_breakout.py`,
  `scripts/false_breakout_research.py`, `scripts/windows/false_breakout.bat`, test
  `tests/test_false_breakout.py`). Every fresh close beyond the 5-day low / high (without the last
  6 hours), both sides, with 12 features known at the close of the breakout bar (level touches,
  age, round number, hour, D1 and H4 trend, extension from D1 EMA20, depth, bar range, close
  position, approach speed, tick-volume ratio). Label: close back beyond the level within 6 h
  before a 1 ATR move. Compares entry constructions on the same events (market now, wait for a
  second close, retest limit) and fits a logistic "probability of false" on years before 2018,
  judged only on 2018-2026. Research only, nothing is sent to trading. `--fetch` first adds
  missing Dukascopy hourly months for all instruments (cached).
- Lesson from the synthetic test, written into the module: the SHARE of false breakouts is
  predictable even on a random walk, so features are judged by R, not by that share.

## [0.19.2] - 2026-11-23

### Fixed
- `scripts/level_direction_research.py`: the first laptop run covered one instrument only,
  because the long hourly cache on the laptop holds EUR/USD alone. The script now also
  downloads about two years of public hourly bars for all 34 instruments (Yahoo chart API,
  cached per day in `data/cache/public_h1`, internal research only, not redistributed) and
  reports them as a second set with results by asset group. `--no-yahoo` skips it.
- The summary now reaches the private dashboard: it is sent as model `nics-trading`, kind
  `eval` (the previous names were not on the dashboard's list and got HTTP 403).

## [0.19.1] - 2026-11-23

### Added
- `scripts/geo_compare.py` and `scripts/windows/geo_compare.bat`: fair comparison of the locally
  trained NICS Vision Geo model with a web export (by default the model in the phone app) on the
  same test photos, museum photos and open media archive photos separately, answers limited to
  the classes both models know. Read-only: nothing is trained or sent.

## [0.19.0] - 2026-11-23

### Added
- `src/nics/market/level_direction.py` and `scripts/level_direction_research.py`: the level
  method replayed on public hourly history since 2008 with five ways to choose the direction
  of a plan (the live rule, pullback inside a long-term uptrend treated as a buy, no shorts at
  the low, both together, long-term trend only). Our broker intraday history is ten falling
  weeks, so a direction rule cannot be judged on it. Reports R with a pessimistic fill-bar
  rule, a stop-free 24-hour direction check, results by era, asset group and market state.
  Research only: nothing is sent to the scanner, the level method or any EA.
  `scripts/windows/level_direction.bat` runs it on the laptop and sends the summary to the
  private dashboard. `tests/test_level_direction.py` (offline, includes a no-look-ahead check).

## [0.18.1] - 2026-11-23

### Fixed
- `scripts/train_geo.py` crashed on Windows after a finished run while printing the Russian
  summary (console encoding cp1252), so the report never reached the CEO desk. Output is now
  UTF-8 with replacement. New `--resend` (and `scripts/windows/geo_report.bat`) prints and sends
  the report of the latest finished run without training again.

## [0.18.0] - 2026-11-22

### Added
- `scripts/geo_export_web.py`: exports a trained NICS Vision Geo model for the phone web
  app: float16 weights with BatchNorm folded (`geo-model.bin`, 1.9 MB) and the layer list,
  classes, calibration and all answer texts (`geo-model.json`). The app runs the layers
  with its own JavaScript engine on the device (site repository, `public/geo/`), no
  third-party runtime; checked against PyTorch on three photos: largest logit difference
  0.013, largest probability difference 0.002.

## [0.17.1] - 2026-11-22

### Fixed
- A remotely requested NICS Language run now updates the checkout first
  (`git pull --ff-only`), so it uses the newest code and text sources.

## [0.17.0] - 2026-11-22

### Added
- **NICS Vision Geo** (`src/nics/geo/`), built from scratch: rocks and minerals from photos.
  Nothing from the 2026-08 `nics-vision-nano` (Fashion-MNIST) is reused.
  - `taxonomy.py`: 50 classes in 11 groups (native elements, sulfides, oxides, carbonates,
    silicates, rocks, meteorites), mapping of museum specimen names to classes, and
    people-written texts (ru/en) on what each find may indicate, how to check it by hand,
    and cautions (asbestos in serpentinite).
  - `licence.py`: licence gate per image (CC0, public domain, CC BY, CC BY-SA pass;
    NC, ND, unknown refused).
  - `sources.py`: readers for the Smithsonian NMNH Mineral Sciences Open Access bulk
    metadata (CC0), the NHM London Data Portal (CC BY 4.0) and Wikimedia Commons
    (per-file licence; first live run from the laptop).
  - `dataset.py`: selection with caps per class and per specimen, download and resize to
    192 px without EXIF, near-duplicate removal (difference hash), split by specimen.
  - `model.py`: GeoNet, our own inverted-residual CNN with squeeze-excitation and a
    class + group head, about 0.98 M parameters, random initialisation.
  - `train.py`: class-balanced sampling, colour-honest augmentation, checkpoint chosen on
    validation, temperature calibration, test once; top-1/top-3/balanced accuracy, ECE,
    per-class recall, top confusions.
  - `advisor.py`: the answer to a person, with probabilities, alternatives, hand checks,
    what it may indicate, and the fixed limit "a photo is a hint, an assay is proof";
    abstains below 25 %.
- Scripts `geo_fetch.py`, `geo_build.py`, `train_geo.py` (snapshot to the CEO desk as
  `nics-vision`), `geo_identify.py`; `scripts/windows/geo_train.bat`; config
  `configs/vision/geo_micro.yaml`.
- Datasets `smithsonian-nmnh-minsci-v1`, `nhm-london-mineralogy-v1` (in use) and
  `wikimedia-commons-geo-v1` (planned); `docs/vision-geo.md`; model card
  `model_cards/nics-vision-geo-micro.md`; `tests/test_vision_geo.py` (10 tests).

### Trial
- First cloud run (4 CPU threads, 27 min, 20 epochs, 6,683 museum photos, 39 classes):
  test top-1 61.4 %, top-3 81.4 %, balanced accuracy 51.2 % (chance 2.6 %), ECE 6.0 %.
  Under-trained; museum photos only, field accuracy unknown.

## [0.16.1] - 2026-11-22

### Fixed
- NICS Trading nightly cycle: a challenger now replaces the champion only if, besides a better
  validation score, it is not worse than the champion by more than `quality_tolerance` (0.01) in
  validation signal AUC or validation horizon accuracy. Reason: on 2026-11-22 the trend-features
  trial won by 0.003 of validation score while its test signal AUC fell from 0.618 to 0.571 and
  its horizon accuracy from 0.438 to 0.357. Selection still uses validation data only; test stays
  report-only. The night report carries `signal_val_auc`, `horizon_val_acc` and `quality_drop`.

## [0.16.0] - 2026-11-22

### Added
- Corpus: Alexander Lunin's own novel, Russian original and English edition
  (`own-book-ru`, `own-book-en`, 59 chapters each, about 2.7 MB and 1.6 MB of text).
  Author-owned, permission given 2026-11-22. First literary text in the corpus.
- Source kind `github_md`: Markdown files of one folder of a public GitHub repository.
- `language_auto.py` notices new texts: tokens are rebuilt once, the tokenizer and the
  checkpoint stay, training continues. A source that fails to download is retried on
  the next run without rebuilding anything.

## [0.15.1] - 2026-11-22

### Added
- `language_auto.py --gentle`: lowest CPU priority and half of the processor threads,
  so the laptop stays usable during a daytime run. Remote requests always use it;
  the nightly run keeps full speed.

## [0.15.0] - 2026-11-22

### Added
- Remote start of a NICS Language run: `scripts/language_remote.py` runs inside the
  2-minute task, reads `control/language_request.json` from `origin/main` and starts
  `language_auto.py --max-minutes N` once per request id. Minutes are clamped to
  10..240, requests expire at `not_after`, nothing starts between 02:00 and 08:00
  local time. The file carries no commands, only this one fixed action.

## [0.14.2] - 2026-11-22

### Added
- The journal check also takes the direction of the trade: a post that uses a word of the
  opposite side, or never states the side, is refused.
- Trial on the cloud machine (task records only, 415 steps, about 50 minutes of CPU):
  80 of 80 generated posts pass the full check in all five languages. This shows that the
  format can be learned; it says nothing yet about the model trained on the laptop.

## [0.14.1] - 2026-11-22

### Fixed
- The journal check now also refuses a post in the wrong language, a mixed one or one
  with an invented word: every word must be one our own phrases use in the requested
  language (closed vocabulary). Found on a trial model that wrote fluent Spanish for an
  English request and passed the earlier check.

## [0.14.0] - 2026-11-22

Ten well-known trading methods tested on our data; the trend methods that beat ours become
inputs of NICS Trading. No live system changes behaviour (the scanner, the level method, the bot
and the EAs are untouched; a shadow stream in n8n only measures).

### Added
- `src/nics/market/classic_methods.py`: ten methods as code rules with our own parameters
  (neutral ids m01–m10), our four training methods and the D20 swing rule ported to daily bars,
  and an honest daily backtester (next-open entries, gaps through stops, stop before target,
  spread + swap costs, open positions marked at the end).
- `scripts/methods_research.py`: reproduces the research table from a lab snapshot.
- `docs/methods_research_2026-11-22.md`: method, results, checks (random-timing control,
  fat tails, years, groups, parameters chosen on in-sample only), same-window comparison with
  the scanner and the level method.
- `src/nics/market/trend_context.py`: daily states of five trend methods (12-month momentum,
  EMA50/200, channel 55/20 passed the bar; cloud and MACD trend borderline) + their vote, as
  six new bar features on every timeframe, strictly causal (only daily candles closed by the
  bar's close). Broker D1 where it exists, scaled public D1 before it. The nightly cycle stores
  the latest states in `data/context/daily_trend.csv`; live scoring reads them from there.
- `tests/test_trend_context.py`; registry: status `feature` and five `rejected` rules.

### Changed
- The trend features are a **trial**, not switched on for everyone (`trend_context.enabled: false`,
  `trial: true`): the nightly cycle trains one extra fresh model WITH them (first night, then on
  weekly scratch nights) and it replaces the champion only if its validation score on the same new
  data is better; a champion that has them keeps them (a loaded model always runs with the
  features it was trained with, `lock_schema_from`). The current champion keeps working unchanged.
  Why a trial: a quick check on our broker 1h/4h/D1 data (1500 steps, same seed) showed no gain
  for the intraday heads (validation score 1.7432 with vs 1.7415 without; signal test AUC 0.589
  vs 0.585); the methods are strong on daily positions, which is not what the model predicts yet.
- `train_trading.py --trend-context on|off|config`.
## [0.13.1] - 2026-11-22

### Added
- `scripts/eval_journal.py`: asks the current weights for journal posts over all languages
  and fact combinations and counts how many pass the code check. Run after every training
  night; the share is part of the night report on the dashboard.

## [0.13.0] - 2026-11-22

NICS Language: our own task examples for the first task (journal post about a demo trade).

### Added
- `src/nics/text/examples.py`: phrase bank written by us in ru, en, es, bg, pt and a
  composer of "facts in, text out" records. The model writes value slots, never a number,
  a ticker or the trader's note; `check()` validates a generated post by code (exact
  slots, no digits, only `<b>`/`<i>`, length) and `fill()` puts escaped real values in.
- `scripts/make_language_examples.py` and task records in `scripts/encode_corpus.py`
  (about 4 % of the training tokens), so the first model learns the task format together
  with general language. The night run writes them automatically.

## [0.12.0] - 2026-11-22

NICS Language: first training corpus and unattended nightly training on the laptop.

### Added
- Corpus sources with licences read on 2026-11-22: United Nations Parallel Corpus v1.0
  (ru, en, es; small samples of ar, zh) and Europarl v8 (bg, pt, es, en; small samples of
  de, fr, it, pl). New source kind `opus_mono` in `scripts/prepare_language_corpus.py`:
  the file is read as a stream and reading stops at the size limit, repeated and very
  short lines are dropped, nothing raw is kept on disk.
- `scripts/language_auto.py`: does whatever is missing (corpus, tokenizer, token files)
  and then trains nics-text-micro until a stop time; an interrupted night continues the
  next night. `scripts/language_night.py`: one training session with a report.
  `scripts\windows\language_train.bat` for a run by hand.
- The nightly NICS Trading cycle (`scripts/self_learn.py`) now gives the rest of the night
  to NICS Language (until 08:00 local time; only for cycles that end between 03:00 and
  07:00). `NICS_LANGUAGE_AUTO=0` turns it off, `NICS_LANGUAGE_UNTIL` moves the stop time.
- Every stage reports its status to the private dashboard (model `nics-language`).
- `scripts/encode_corpus.py --langs`: the tokenizer learns all languages that have text,
  the first model is trained on ru, en, es, bg, pt.

### Changed
- The corpus provenance file moved to `data/processed/language/datasets.json` (not
  tracked), so building the corpus on the laptop cannot block `git pull`.

### Known limits
- The first corpus is official and parliamentary language only; Project Gutenberg is
  still refused (licence page unreachable), Turkish has no source yet.

## [0.11.0] - 2026-11-22

NICS Language, stages 0 and 1 of the from-scratch plan. Nothing is trained yet and no
production system is changed.

### Added
- `src/nics/text/tokenizer.py`: our own byte-level BPE tokenizer (merge learning, encoder,
  decoder; standard library only). Lossless on any Unicode text, digits never merge,
  control tokens are produced only on request so user text cannot inject them. One
  vocabulary for all 12 site languages (ru, en, es, bg, pt, de, fr, it, pl, tr, ar, zh),
  value slots for prices and symbols so the model never writes a number itself.
- NICS Language model: rotary positions (`pos_encoding: rope`) and a key/value cache for
  generation (same logits as a full pass, checked by test), top-k / greedy sampling, stop token.
- `configs/text/micro.yaml` (23.6M parameters) and `configs/text/alpha.yaml` (50.3M).
- `scripts/prepare_language_corpus.py` + `data_registry/language_sources.json`: corpus
  builder with a licence gate (licence stated, commercial use allowed, date the licence was
  read). `scripts/encode_corpus.py`: token files with a by-document train/validation split.
- `scripts/bench_text.py` and `scripts\windows\bench_language.bat`: measured training and
  generation speed of micro and alpha on the machine it runs on.
- `src/nics/billing/metering.py`: token metering and credit pricing (1 credit = 0.01 EUR is
  the wallet unit; proposed prices per 1K tokens, dated, append-only). Computes only.
- Tests: `test_tokenizer.py`, `test_text_model.py`, `test_language_pipeline.py` (end to
  end on synthetic text, including stop and resume), `test_metering.py`.

### Changed
- `scripts/train_tokenizer.py` and `scripts/train_text.py` rewritten for the own tokenizer,
  memory-mapped token files, a time budget for nightly runs (`--max-minutes`) and resume.
  Validation loss is measured on fixed windows. Resume continues after the saved step.

### Removed
- Dependency on the third-party `tokenizers` library.
- `scripts/prepare_text_data.py` (Tiny Shakespeare download): NICS Language is not trained on
  it. `configs/text/nano.yaml` and the `nics-text-nano` card stay as an archived record.

## [0.10.1] - 2026-11-21

### Fixed
- `scripts/db_backup.py` no longer stops with "Set NICS_BACKUP_KEY ... first" when the key
  was set with `setx` in the same window or not set at all: it reads the value saved by
  `setx` from the Windows user environment, otherwise asks for it once with hidden input
  and saves it the same way for the nightly task. The server address defaults to the NICS
  n8n, so `NICS_DATA_URL` / `NICS_BACKUP_URL` are optional.

### Added
- After every real run `db_backup.py` reports the result (finished time, rows, tables, size,
  folder or the error) to the CEO desk through the existing lab metrics webhook
  (`model=nics-db`, `kind=db_backup`, key `NICS_DATA_KEY`). The desk shows it in the new
  block «Бэкап». No data and no keys are sent; a failed report never fails the backup.

## [0.10.0] - 2026-11-21

### Added
- `src/nics/market/registry.py`: machine-readable rules registry. It lists every rule the
  model learns from, every rule in shadow and the queue, with status, date and version,
  in neutral names only. After every nightly cycle it is pushed to the CEO desk as
  kind `rules` and shown there as a separate list. A test keeps it in sync with
  `methods.py` and `rules.py`.
- Queue extended with 11 neutral rule ideas from trading books. They are added one at a
  time through shadow.

## [0.9.3] - 2026-11-21

### Added
- `scripts/db_backup.py`: full backup of the NICS Trading production database to the
  laptop through the read-only n8n workflow "[00 OPS] Database Backup Export"
  (schema + every table as primary-key-ordered gzip JSONL, manifest with row counts,
  `.partial` until complete, keeps the last 14). Secret values of `app_secrets` are
  replaced by `__REDACTED__` on the server.
- `scripts/db_restore.py`: turns a backup folder into one SQL file for `psql`
  (schema -> data -> foreign keys/triggers -> sequences).
- Scheduled task "NICS DB backup" every night at 04:15 (`install_tasks.bat`).
- `tests/test_db_backup.py`: offline test against a fake server.

## [0.9.2] - 2026-11-21

### Added
- The model's opinion message now also gives its OWN plan. `scripts/opinion_live.py`
  scores a grid of variants (both directions; entry as in the signal or at market; stop
  0.75-2.5 ATR; take 1-3 R) and picks the one with the best expected R after spread.
  The message shows entry, stop, take, its chance, the expected R, and the expected R of
  the signal's own plan for comparison. Still shadow, still only to Alexander.
  `shadow/opinions_sent.csv` gains the plan columns (an older log is rewritten in place).

## [0.9.1] - 2026-11-21

### Added
- Second candidate rule in shadow: `rule_level_squeeze_breakout` (level methodology:
  squeeze into a level, breakout stop with luft, ATR reserve under 75 %, target 3 R).

### Changed
- No names of authors, schools, courses or companies anywhere: rule ids, descriptions,
  outputs, registry and changelog use neutral words only. `tests/test_rules_shadow.py`
  checks the rule outputs against a hashed list of such names.

## [0.9.0] - 2026-11-21

### Added
- **Trading-book rules, measured in shadow before the model learns them.**
  `src/nics/market/rules.py` holds candidate rules coded with our own parameters (no book
  text copied). Every night `scripts/rules_shadow.py` measures each one by itself:
  backtest on public history, our broker history before the day it was added, and forward
  from that day. Stop entries must actually fill, and a bar touching both stop and target
  counts as a loss. Results: `shadow/rules/<rule>.json`, `shadow/rules_last.txt`, and the
  CEO desk (same block as the direction test). The model does not train on a candidate
  until it is promoted after a 2-4 week forward review.
- First candidate: `rule_strong_trend_pullback` (pullback in a strong ADX trend).
- `docs/rules_registry.md`: every rule given to the model, with source idea, exact
  definition, date, status and result, so no rule is added twice.
- `tests/test_rules_shadow.py` (offline).

## [0.8.0] - 2026-11-21

### Added
- **Model opinion on every signal sent to users, for Alexander only.** New
  `scripts/opinion_live.py`, run every 2 minutes by the new scheduled task "NICS Trading
  opinion" (`scripts/windows/opinion.bat`). It fetches the last day of scanner signals,
  keeps those with `delivery_status` SENT from the last 3 hours that have no opinion yet,
  downloads 6 days of 15-minute candles for those symbols only, scores each signal and
  its mirror with the champion, and POSTs the result to the n8n webhook
  `nics-lab-opinion` (same lab key), which sends it to Alexander in Telegram. Answered
  signals are logged in `shadow/opinions_sent.csv`. Shadow only: nothing changes
  signals, users, the bot or the EA.
- `scripts/windows/hidden.vbs`: the 2-minute and hourly tasks run without a console window.
- `tests/test_opinion.py` (offline).

### Fixed
- `scripts/direction_report.py` counted every scanner record (about 1000 a day, mostly
  READY repeats of the same idea every 3 minutes), which inflated the totals. The headline
  now counts only signals actually sent to users (`delivery_status` SENT); all records are
  also reported deduplicated by symbol + direction + hour, and raw. `plan_group` is
  reported as the asset class it is (forex, gold, stocks ...), not as signal strength.

## [0.7.2] - 2026-11-20

### Fixed
- Night of 19-20.11 the laptop was on but asleep, so neither the 03:30 cycle nor the hourly
  shadow scoring ran until it woke at ~08:00. Both scheduled tasks now have `WakeToRun`
  (`scripts/windows/install_tasks.ps1`). Takes effect after `install_tasks.bat` is run once
  more. Windows must allow wake timers (Power options -> Sleep -> Allow wake timers).

## [0.7.1] - 2026-11-20

### Added
- **Push to the private dashboard.** After every nightly cycle `scripts/self_learn.py`
  POSTs the cycle report (same content as `self_learn_last.json`) and
  `shadow/direction_last.txt` to the n8n webhook `nics-lab-metrics`
  (`src/nics/telemetry/push.py`). It reuses `NICS_DATA_KEY` (header `X-NICS-Lab-Key`)
  and derives the URL from `NICS_DATA_URL`; `NICS_METRICS_URL` overrides it,
  `NICS_DASHBOARD_PUSH=0` turns it off. Metrics only: no weights, data or keys leave
  the laptop. A failed push is logged and never fails the cycle.
  Tests: `tests/test_dashboard_push.py`.

## [0.7.0] - 2026-11-19

### Added
- **Direction shadow test** (Alexander's request). Every hour `score_live.py`
  asks the champion which direction it would take for each new scanner signal:
  it scores the signal and its mirror (opposite direction, same entry, same
  stop/take distances, same reward:risk) and keeps the side with the higher
  P(TP1 before SL) in `shadow/direction.csv`. Nothing is sent anywhere; the live
  signals and the EA are untouched.
- `scripts/direction_report.py`, run by the nightly cycle: per Sofia day, scanner
  vs model in R per signal, R total and $ at a fixed risk per signal (100 $),
  agreements, who won where they disagreed, per plan group. Outputs
  `shadow/direction_reports/<day>.json`, `shadow/direction_daily.csv`,
  `shadow/direction_last.txt` (Russian summary); the last 3 days are recomputed
  until every trade has an outcome. Summary also in `self_learn_last.json`.
- `market.mirror_setup`, `build_samples(..., mirror_scanner=True)` (never used in
  training); `tzdata` in requirements (Sofia days on Windows).
- `tests/test_direction_shadow.py`.

## [0.6.0] - 2026-11-19

### Added
- **Long public H1/H4 history from Dukascopy** (`scripts/fetch_dukascopy.py`,
  dataset `nics-dukascopy-history-v1`): FX, gold, silver, Brent, indices and BTC
  since 2008 (`data.dukascopy.from_year`). Monthly files, paced and cached in
  `data/cache/dukascopy/`; high/low columns and price scale detected from the data
  and checked against our broker close. The nightly cycle runs it after the
  D1/W1 download; a refusal or failure only skips it for that night.
- **Methodologies on public history** (`methods.on_public`): the four methods run
  on every public 1h/4h series too, labelled on the same candles over the same
  48 h. These setups are training-only (never in validation or test, so the
  champion is still chosen on our own signals), and every signal batch is half
  our setups, half public ones.
- `tests/test_dukascopy.py` (offline, synthetic file).

## [0.5.2] - 2026-11-19

### Changed
- `install_tasks.bat` now registers the tasks through `install_tasks.ps1`
  (Register-ScheduledTask): a missed 03:30 run starts as soon as the laptop is
  on again (StartWhenAvailable), both tasks wait for a network connection and
  run on battery, no overlapping runs. The laptop does not have to stay on.
- Laptop guide section 5 rewritten accordingly.
- `self_learn.py` lock stores the PID: a lock left by a laptop switched off
  mid-cycle is ignored on the next run instead of blocking it for 12 hours.

## [0.5.1] - 2026-11-19

### Fixed
- Windows setup: `requirements/cpu.txt` used `--index-url` for the PyTorch CPU
  index, which hid PyPI, so `pyyaml` and then `torch` were not installed. Now
  `--extra-index-url`.
- `scripts/windows/*.bat` call `venv\Scripts\python.exe` directly (no
  `activate`, which PowerShell blocks by default) and `setup.bat` stops with
  `SETUP FAILED` on the first error instead of carrying on.
- Laptop guide: PowerShell-safe commands, open a new window after `setx`,
  three new troubleshooting rows.

## [0.5.0] - 2026-11-19

### Added
- **Self-learning cycle** (`scripts/self_learn.py`, Windows tasks in
  `scripts/windows/`): nightly download of all our data, champion re-scored on
  the new data, warm-started challenger (weekly also from random weights),
  promotion only if the challenger beats the champion on the same new
  validation data (`self_learning.min_improvement`); the test split is
  report-only, never used for selection (review finding); logs, history,
  housekeeping.
- **Shadow scoring** (`scripts/score_live.py`) of new scanner signals by the
  champion, and a forward test of those scores against later outcomes
  (`scripts/eval_trading.py --predictions`). Nothing is sent or traded.
- **Indicators and candle patterns** as bar features
  (`src/nics/market/indicators.py`): RSI, EMA 20/50/200 distance and slope,
  MACD histogram, Bollinger position, stochastic, ADX, 20/100-bar
  channel distances; engulfing, hammer / shooting star, doji, inside and
  outside bars. All causal.
- **Trading methodologies** (`src/nics/market/methods.py`): range traded from
  both sides, 20-bar breakout, EMA pullback, level bounce, run on broker
  H1/H4 history; their setups are labelled from candles and the method is a
  feature, so the model learns which method works in which market.
- **How the scanner defines a signal** as setup features: confidence,
  opportunity and technical scores, TP2/TP3 reward/risk, strategy version,
  and the daily-range "room left" (ATR rule).
- Proprietary **commercial license** of AI Byte Consult Ltd; free use
  prohibited.
- Russian laptop guide `docs/laptop-guide-ru.md`.

### Fixed
- EA manual signals without an actual fill are no longer labelled as trades
  (review finding on 0.4.0).

## [0.4.0] - 2026-11-18

### Changed
- **NICS Trading now trains on all our trading data**, not only M15 candles
  (Alexander, 2026-11-18: "абсолютно на всех торговых данных, доступных и
  публичных, которые у нас есть, на результатах"):
  - every broker timeframe (1min, 5min, 15min, 1h, 4h) for every instrument
    in one model; timeframe and source are input features;
  - public D1/W1 history (Kraken, Yahoo) for years of context the broker
    store does not have (`--no-public` trains on our data only);
  - every trade setup with entry/SL/TP: all scanner signals (scheduled,
    on-request, scalper, strong and weak), shadow strategies, EA manual
    signals and our own closed MT5 trades; outcomes re-derived the same way
    for every source; metrics split by timeframe and by setup kind;
  - candle-derived TP1/SL labels are checked against the tracker's recorded
    lifecycle events (`label_agreement_with_tracker`).
- Split boundaries come from our broker data; public history before them
  is training data. A sample is kept only if its label is known before the
  next split starts.
- Windows are built lazily, so millions of candles fit in laptop memory.

### Added
- `scripts/fetch_public_history.py` (public D1/W1, source kept per row).
- `scripts/fetch_mt5_history.py` (our closed positions from a running MT5
  terminal, account number not stored).
- n8n `[41 LAB] Market Data Export` serves all our trading tables, paged.

### Fixed
- The bridge names timeframes `1min/5min/15min/1h/4h`, not `M15`; the
  0.3.0 fetch command would have found no candles.

## [0.3.0] - 2026-11-18

### Added
- **NICS Trading** (`nics-trading-nano`), prototype, not trained yet:
  market-sequence Transformer from random initialisation, reusing the
  NICS Language blocks (`src/nics/models/trading/model.py`). Two heads:
  where price is N bars later (down / flat / up, self-supervised from
  candles) and the probability a scanner signal reaches TP1 before SL.
- `src/nics/market/data.py`: scale-free candle features (ATR units),
  forward labels, signal outcomes re-derived from candles (a bar touching
  TP1 and SL counts as a loss), signal windows use only candles closed at
  signal time, and the time split keeps a sample only if its label ends
  before the next split starts (robust to weekend and missing-bar gaps).
- `scripts/fetch_market_data.py`: downloads a snapshot of our own data
  (Vantage MT5 candles + scanner signals) from the n8n lab export into
  `data/market/<date>/` with checksums. Data stays on the training machine.
- `scripts/train_trading.py`: train / val / test by time, early stopping on
  validation (overfitting guard), best-on-val weights, `metrics.json` with
  baselines (majority class, base rate) and mean R per trade after spread;
  the signal filter threshold is chosen on val and applied once to test.
- `tests/test_trading_pipeline.py`: end-to-end smoke test on synthetic data.
- Dataset `nics-market-v1` registered (own data, snapshots versioned by date).

## [0.2.0] - 2026-08-06

### Added
- `nics-vision-nano`: first trained checkpoint of the compact CNN
  classifier, trained from random initialisation on `fashion-mnist-v1` --
  see [`model_cards/nics-vision-nano.md`](model_cards/nics-vision-nano.md).
  Step-0 val loss (2.3038) and val accuracy (0.1313) match the `ln(10) ≈
  2.30` / chance-level sanity check for a 10-class classifier at random
  init; final val accuracy 0.8711 after 500 steps.
- `fashion-mnist-v1` registered in `data_registry/datasets.json` and
  `docs/dataset-register.md` -- selected over Imagenette/Imagewoof after
  checking license text directly (Imagenette/Imagewoof's Apache-2.0 covers
  code only, not an explicit commercial-use grant for the underlying
  ImageNet-derived images).
- Vision data/training scripts: `scripts/prepare_vision_data.py`,
  `scripts/train_vision.py`, `configs/vision/nano.yaml`.

## [0.1.1] - 2026-08-06

### Added
- Independent reproduction of `nics-text-nano` on the laptop (Windows,
  Intel Core Ultra 5 125H, CPU-only): `exp-0002-laptop`. Same seed (42),
  config (`configs/text/nano.yaml`), and dataset as `exp-0001`; confirms
  the from-scratch pipeline (tokenizer, model, checkpointing, telemetry,
  export) is reproducible on different hardware, not just the original
  sandbox. Step-0 loss (6.2509) again matches the `ln(512) ≈ 6.24`
  random-init sanity check; final loss matches `exp-0001` within
  floating-point noise.
- `experiments/text/nics-text-nano/exp-0002-laptop/manifest.json` and
  `events.jsonl` added as provenance (checkpoints and exported weights
  excluded per `docs/architecture.md` Section 3).

## [0.1.0] - 2026-08-05

### Added
- Repository scaffold: proprietary `LICENSE`, pinned `requirements/base.txt`
  and `requirements/cpu.txt`, `.gitignore` policy for weights/datasets.
- `nics-text-nano`: decoder-only Transformer architecture from scratch
  (RMSNorm, causal self-attention, SwiGLU, tied embeddings) --
  `src/nics/models/text/model.py`.
- `nics-vision-nano`: compact CNN classifier architecture from scratch --
  `src/nics/models/vision/model.py` (not yet trained).
- From-scratch byte-level BPE tokenizer training script
  (`scripts/train_tokenizer.py`).
- Dataset provenance registry (`data_registry/datasets.json`) with the
  first registered dataset, `tinyshakespeare-v1` (public domain).
- Full training pipeline (`scripts/train_text.py`): step-0 checkpoint
  (proof of random init), periodic resume checkpoints, JSONL telemetry,
  final `safetensors` export with checksums.
- Checkpoint/telemetry/export utilities (`src/nics/training/checkpoint.py`,
  `src/nics/telemetry/events.py`).
- First verified, from-scratch, end-to-end training run:
  `nics-text-nano` / `exp-0001` -- see
  [`model_cards/nics-text-nano.md`](model_cards/nics-text-nano.md).
- Governance docs: `docs/architecture.md`, `docs/model-ownership.md`,
  `docs/dataset-register.md`.
