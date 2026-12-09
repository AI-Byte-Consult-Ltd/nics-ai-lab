# Broker trade reports in NICS Trading training (06.12.2026, lab 0.35.0)

Real trades with known outcomes are one of the trade-head sources (`own_trade`). Until now only
accounts whose MT5 terminal runs on the laptop could be exported (`fetch_mt5_history.py`).
Reports saved from any terminal now go the same way.

## How to add a report

    python scripts/import_broker_report.py --report <file> --label <label> --out data/own_trades

- MT5: History tab -> right click -> Report -> Open XML (.xlsx, "Trade History Report").
  A "Trade Account Report" (Trade tab) has only open positions and pending orders: nothing to import.
- MT4: Account History -> Save as Detailed Report (.htm).
- The label is all that identifies the account. No account number or holder name is written.
- Importing a newer report of the same account adds only positions not yet in the file.
- The night cycle copies the folder into every new snapshot (`experiments/trading/nics-trading-nano/own_trades/`
  is read the same way). Nothing else is needed.

## What happens to the trades

1. Times: report times are the broker server clock. Default: UTC+3 while the US is on summer time,
   UTC+2 otherwise ("New York close" servers). Checked on 06.12 for the MT4 contest broker against
   the Kraken BTC/USD hourly range: trades at 20:33-20:36 server time on 04.12 only fit UTC+2.
   Use `--server-utc` for a broker on another clock.
2. SL/TP: MT5, from the order that opened the position (the Positions table shows the last level,
   often moved to breakeven). MT4 statements show only the last levels; a stop moved to entry or
   into profit makes the setup invalid and it is skipped (`own_trade:bad_levels`).
3. Symbols: `canonical_symbol` maps other brokers' names to our feed (btcusdt, spx500, ustec,
   us2000, ger_40, FRA_40, USOIL, NVDA.us, ...). Symbols we have no candles for are skipped.
4. Prices: another broker quotes CFDs a few points off our feed (e.g. S&P -3.4, Brent -3.8 on a
   later futures month). `rebase_foreign` shifts entry/SL/TP by the median gap between the trade
   entries and the middle of our bar at those moments, per label, symbol and week. Risk and reward
   distances stay as traded. A week with a gap over 10 % of price is dropped (wrong symbol match).
5. Duplicates: a trade opened 1 min before to 15 min after one of our scanner or EA manual ideas on
   the same symbol and side is the same idea, already in the data: dropped
   (`own_trade:same_as_our_idea`). The same position in two files of different labels
   (terminal export and report) is kept once (`own_trade:duplicate_position`).
6. Labels and outcomes: like every setup, TP1-before-SL is re-derived from our 15-min candles;
   a bar touching both counts as a loss.

## Leakage

Nothing changes in the split: the train/val/test boundaries come from the candle (horizon)
samples, so adding trades does not move them, and each trade lands in the split of its own time
with the existing "label known before the next split starts" rule. Model, features and setup kinds
are unchanged (imported trades use the existing `own_trade` kind), so the current champion is
still evaluated on the same feature schema.

## Imported on 06.12.2026

| label | report | period (open, UTC) | closed positions | with SL and TP |
|---|---|---|---|---|
| prop-report | MT5 Trade History Report, prop challenge (demo) | 13.11-05.12.2026 | 146 | 138 |
| contest-mt4 | MT4 Detailed Statement, trading contest account | 03.12-06.12.2026 | 79 | 79 |
| external-a | MT5 Trade History Report, a third party's real account, given to us for training | 04.09-04.11.2026 | 5002 | 4506 |

The prop "Trade Account Report" of 18.11 had no closed positions (one open position, closed later
and present in the history report). How many become labelled training setups is known only after
the first night run on the laptop (skip counts per reason are in the training manifest): trades on
instruments or dates without our candles are skipped.

## Added on 09.12.2026

| label | report | period (open, UTC) | closed positions | with SL and TP |
|---|---|---|---|---|
| vantage-real | MT5 history, our Vantage real account (manual) | 21.09-02.10.2026 | 117 | 91 |
| elena-ea | MT5 history (Russian terminal), algo account | 08.05-25.11.2026 | 6604 | 379 |
| akylinch | MT5 history (Russian terminal), algo account | 05.11-08.12.2026 | 1416 | 560 |

`akylinch` replaces `akylinch-ea` (an export of the EA event log of 07.12: requested prices, no
real fills); that file is now empty. Most EA trades executed our scanner signals and are dropped
as duplicates of those ideas.
