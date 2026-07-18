# Kronos Market Tests

This folder contains causal, research-only experiment tooling for Indian market tests.

## Current canonical workflow

All performance results produced before the causal timestamp, point-in-time selection, immutable snapshot, and portfolio-accounting repairs are historical artifacts. They must not be used as evidence for a live trading decision.

The only default operator entry point is:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.strategy_pipeline --start-date 2026-07-13 --end-date 2026-07-17 --dry-run
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.strategy_pipeline --start-date 2026-07-13 --end-date 2026-07-17 --model kronos-small --seed 42
```

It runs `preflight -> immutable snapshot -> causal validation -> quantitative evaluation -> decision` under the frozen `strategy_charter.json`. The July 13–17 evaluation uses a May 20–July 17 data window so screening, 200-period MAs, and volume baselines have causal warmup. The bundle records:

- an inclusive date window, exact symbol coverage, immutable CSV hashes, and aggregate data SHA256;
- full argv, Git SHA/dirty state, dependency hash, pinned model/tokenizer revisions, stage durations, retries, timeouts, and logs;
- output-existence checks and structured errors;
- closed trades, net P&L, win rate, and maximum drawdown;
- one shared-capital ledger with dynamic charges, risk/loss stops, matched ablations, cost stress, evidence metrics, and promotion gates;
- exactly one decision status: `PASS`, `FAIL`, `INSUFFICIENT`, or `INVALIDATED_RESEARCH_ONLY`.

The July 13–17 static liquid universe is not survivorship-safe for longer history. Longer testing must provide point-in-time universe membership.

The yfinance preset is screen-grade and always remains `INVALIDATED_RESEARCH_ONLY`. Raw signal-engine P&L is cost-neutral; only the shared-capital execution-accounting layer may produce research net P&L using dynamic charges and cost stress. Matched direction ablations use the same side-neutral horizon and cannot stand in for independent scanners. True NFO validation requires current daily Kite instruments plus broker-grade contract candles; it must return `INSUFFICIENT` when those inputs are unavailable rather than substituting cash-index proxies.

See `SMALL_MODEL_OPERATOR_GUIDE.md` for the exact operating and verification procedure.

## Historical workflows below

The remaining commands and dated findings are retained for reproducibility. Tuning/stability sweeps and sliced “walk-forward” reports must not select a production configuration or contaminate an untouched test set.

Current diagnostic sweep outputs are written to new run trees rather than mutating a source run:

- futures tuning: `market_runs/futures_tuning_validation/<timestamp>_tuning_sweep`;
- stability validation: `market_runs/stability_gate_validation/<timestamp>`.

The current local runner uses `yfinance` for candles because Codex MCP sessions are available to the chat agent, not directly to repo Python scripts. Kite MCP was verified separately and the NIFTY/BANKNIFTY tokens are stored in `kite_instruments.json` for future direct Kite API wiring.

Run today's prediction experiment:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.kronos_market_test predict --provider yfinance --symbols nifty50 banknifty --intervals 5m 15m 60m --modes conservative balanced exploratory
```

After market close, evaluate the same run:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.kronos_market_test evaluate --run-dir F:\CodeX\Kronos\market_runs\<run_id>
```

Create a synthetic paper-trading session from a prediction run:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.paper_trader create --run-dir F:\CodeX\Kronos\market_runs\<run_id> --min-agreement 2 --min-edge-pct 0.10 --risk-reward 2.0
```

Evaluate that paper session against actual candles:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.paper_trader evaluate --session-dir F:\CodeX\Kronos\market_runs\<run_id>\paper_trades\<session_id>
```

Run a weekly historical paper backtest across screened NSE stocks:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 5 --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --starting-cash 1000
```

Add first-pass trade filters:

```powershell
# VWAP alignment filter
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 5 --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --require-vwap

# Simple momentum baseline confirmation
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 5 --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --require-baseline

# Stock-specific discovered moving-average filter
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 5 --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --require-best-ma

# Stock-specific moving-average filter with ATR-sized stop/target
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 5 --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --min-edge-pct 0.15 --starting-cash 1000 --require-best-ma --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0

# Optional order-flow proxy filter inspired by live scalping videos.
# This approximates absorption from OHLCV only; it does not use real footprint/order-book data.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 5 --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --min-edge-pct 0.15 --starting-cash 1000 --require-best-ma --require-orderflow-proxy --orderflow-min-score 1.25 --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0
```

Initial finding from the 2026-06-05 weekly test: VWAP-only and baseline-only filters reduced aggregate simulated losses from about -38.9 rupees to near breakeven on the 1000-rupee-per-trade assumption. The stock-specific best-MA filter improved the same setup to about +9.45 rupees before costs across 30 closed trades. Adding ATR-sized stops/targets on top of the best-MA filter materially improved the one-week test to about +33.99 rupees across 33 closed trades. The order-flow proxy with a 1.25 score threshold reduced the trade count to 9 and produced about +15.57 rupees, with higher average return but lower total P&L. Treat it as an optional precision filter, not a replacement for real footprint/order-book data. This remains a small one-week sample and is not implementation-ready.

Run a futures-style backtest:

```powershell
# Futures proxy mode uses NIFTY/BANKNIFTY index candles and applies current futures lot sizes.
# This is useful for strategy development when Kite NFO historical candles are not available.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.futures_strategy_backtest --contracts NIFTY BANKNIFTY --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --min-edge-pct 0.15 --require-best-ma --lots 1 --starting-cash 300000 --margin-pct 15 --round-trip-cost-rupees-per-lot 100

# Narrower 60m futures-proxy test.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.futures_strategy_backtest --contracts NIFTY BANKNIFTY --intervals 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --min-edge-pct 0.10 --require-best-ma --lots 1 --starting-cash 300000 --margin-pct 15 --round-trip-cost-rupees-per-lot 100

# CSV mode expects one file per current futures contract in --csv-dir, for example NIFTY26JUNFUT.csv.
# Required columns: timestamps/open/high/low/close. volume is optional.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.futures_strategy_backtest --data-source csv --csv-dir F:\CodeX\Kronos\market_tests\futures_csv --contracts NIFTY BANKNIFTY --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --min-edge-pct 0.15 --require-best-ma --lots 1 --starting-cash 300000 --margin-pct 15 --round-trip-cost-rupees-per-lot 100
```

Initial futures finding from the 2026-06-05 proxy test: the broad multi-interval futures-proxy run with min edge 0.10 lost about -16707 rupees on one-lot NIFTY/BANKNIFTY exposure. Raising min edge to 0.15 reduced trade count and ended near breakeven at about +790 rupees. A 60m-only proxy run produced about +8748 rupees across only 2 closed trades, so it is promising but not enough evidence. True NFO futures candles should be tested through CSV mode or a refreshed Kite session before making any trading decision.

Run a longer side-by-side validation:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.validation_runner --trading-days 30 --period 60d --model kronos-small --seed 42 --equity-intervals 10m --futures-intervals 60m --equity-cost-bps 20 --futures-cost-rupees-per-lot 200
```

Longer validation finding from the 2026-06-05 30-trading-day run: equity 10m closed 59 trades, was only about +5.27 rupees gross, and ended about -112.73 rupees after 20 bps all-in costs. Futures 60m proxy closed 23 trades, was about -8091.60 rupees gross and about -12691.60 rupees after 200 rupees per-lot round-trip costs. This means the current equity setup is too frequent/thin after costs, and the futures proxy setup is not robust enough with BANKNIFTY included.

Run the narrowed validation and learning diagnostics:

```powershell
# Narrowed validation: stricter equity edge, NIFTY-only futures 60m.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.validation_runner --trading-days 30 --period 60d --model kronos-small --seed 42 --equity-intervals 10m --equity-min-edge-pct 0.25 --futures-contracts NIFTY --futures-intervals 60m --equity-cost-bps 20 --futures-cost-rupees-per-lot 200

# Explain what the run missed, filtered, or got wrong.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.learning_diagnostics --validation-run-dir F:\CodeX\Kronos\market_runs\validation_backtests\<run_id>
```

Narrowed validation finding from the 2026-06-05 30-trading-day run: stricter equity still lost about -95.37 rupees after costs, with only 27.8% closed-trade win rate. NIFTY-only futures 60m produced about +9346.38 rupees after estimated costs across 6 closed trades, with 66.7% win rate. The learning diagnostics showed equity failed mainly from wrong-direction trades and cost drag, while NIFTY futures still skipped many directional moves but the captured trades were profitable.

Run a deterministic futures tuning sweep:

```powershell
# Broad source run. Predictions are deterministically seeded per contract/interval/signal time,
# so fresh filtered reruns are comparable to the broad run.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.futures_strategy_backtest --contracts NIFTY --intervals 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --period 60d --trading-days 30 --min-edge-pct 0.05 --lots 1 --starting-cash 300000 --margin-pct 15 --round-trip-cost-rupees-per-lot 200 --output-dir market_runs\futures_tuning_base_deterministic

# Post-hoc filter sweep on the broad run.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.futures_tuning_sweep --run-dir F:\CodeX\Kronos\market_runs\futures_tuning_base_deterministic\<run_id> --holdout-days 10 --min-train-trades 4 --min-test-trades 1 --starting-cash 300000

# Fresh candidate rerun: NIFTY 60m, 10:30 only, SHORT-only, min edge 0.05.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.futures_strategy_backtest --contracts NIFTY --intervals 60m --signal-times 10:30 --model kronos-small --seed 42 --period 60d --trading-days 30 --min-edge-pct 0.05 --allowed-sides SHORT --lots 1 --starting-cash 300000 --margin-pct 15 --round-trip-cost-rupees-per-lot 200

# Summarize a multi-seed folder.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.summarize_futures_multiseed --run-root F:\CodeX\Kronos\market_runs\<multi_seed_folder> --title "NIFTY 60m SHORT Multi-seed Summary"
```

Current deterministic futures finding from the 2026-06-05 proxy tests: the broad NIFTY 60m run lost about -10123.51 rupees after estimated costs, so the raw strategy is not good enough. The tuned NIFTY 60m 10:30 SHORT-only candidate with min edge 0.05 stayed positive across 5 seeds: 56 total trades, mean net P&L about +13104.65 rupees, median +14422.05, worst seed +8139.55, and mean win rate 66.9%. The broader all-times SHORT-only candidate with min edge 0.10 was also positive across 5 seeds: 57 total trades, mean net P&L about +12496.58 rupees, worst seed +6456.38, and mean win rate 63.9%. The 10:30 SHORT-only setup is the current leading futures-proxy candidate, but it still uses index candles as a proxy and is not live-trade-ready until true NFO futures candles, walk-forward splits, and slippage checks pass.

OpenAlice-inspired technical confirmation is available as an optional OHLCV-only filter. It uses independent Python implementations of RSI, MACD histogram, relative volume, VWAP distance, ATR band, and moving-average alignment; no OpenAlice source code is copied into this repo.

```powershell
# Loose technical confirmation on the current leading futures-proxy candidate.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.futures_strategy_backtest --contracts NIFTY --intervals 60m --signal-times 10:30 --model kronos-small --seed 42 --period 60d --trading-days 30 --min-edge-pct 0.05 --allowed-sides SHORT --lots 1 --starting-cash 300000 --margin-pct 15 --round-trip-cost-rupees-per-lot 200 --require-technical-confirmation --technical-min-score 1.5
```

OpenAlice-inspired technical confirmation finding from the 2026-06-06 proxy retest: the loose score threshold of 1.5 slightly improved the 5-seed candidate from mean net P&L about +13104.65 rupees to about +13582.63 rupees, improved mean win rate from 66.9% to 72.1%, and reduced total trades from 56 to 48. The strict threshold of 3.0 hurt performance, reducing mean net P&L to about +4922.29 rupees. Treat the loose score as a confidence/risk-control feature worth keeping optional, not as proof of live edge.

OpenAlice-inspired stock finding from the 2026-06-06 weekly equity retest: on the existing best-MA plus ATR setup, the unfiltered run closed 31 trades, won 51.6%, and made about +24.05 rupees on the 1000-rupee-per-trade simulation. A loose technical score of 1.5 closed 30 trades, won 53.3%, and made about +26.17 rupees. A stricter score of 3.0 closed 24 trades, won 58.3%, and made about +31.07 rupees. This is a small one-week stock sample, but the stricter technical score improved trade quality in this equity lane.

Run OpenBB-style stock screening:

```powershell
# OpenBB-style candidate screening keeps the same trade strategy, but ranks stocks by
# relative strength vs NIFTY, ADX trend strength, Donchian/Keltner channel context,
# ATR/volatility regime, liquidity, and best-MA behavior.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 5 --candidate-score-mode openbb --candidate-benchmark-symbol ^NSEI --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --period 60d --trading-days 30 --candidate-score-days 10 --min-edge-pct 0.15 --starting-cash 1000 --require-best-ma --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0
```

OpenBB-style screening finding from the 2026-06-06 30-trading-day stock retest: the richer screen selected ADANIENT, ONGC, NTPC, ITC, and TCS instead of the legacy screen's ADANIENT, ONGC, ITC, NTPC, and SUNPHARMA. The full simulated run improved from 253 closed trades, 46.6% win rate, and about +91.90 rupees to 273 closed trades, 50.2% win rate, and about +170.43 rupees on the 1000-rupee-per-trade sizing. Rolling walk-forward also improved: legacy screening had 3/3 positive test windows with mean test P&L +23.72, while OpenBB-style screening had 3/3 positive test windows with mean test P&L +40.25.

Use the opportunity-explanation columns to reconstruct why a setup looked interesting:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 20 --candidate-score-mode openbb --candidate-benchmark-symbol ^NSEI --use-inplay-selector --inplay-cutoff-time 09:45 --inplay-top-per-day 5 --inplay-min-score 3.0 --require-inplay-direction-alignment --intervals 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --period 60d --trading-days 30 --candidate-score-days 10 --min-edge-pct 0.15 --starting-cash 1000 --require-best-ma --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0
```

Each `trade_instances.csv` row now includes `opportunity_score`, `opportunity_grade`, `opportunity_pathways`, `opportunity_notes`, `target_price`, `stop_price`, and `reward_to_risk`. The report's "Best Explained Opportunities" section ranks simulated setups by pathway evidence: Kronos time-series agreement, trend structure, VWAP/MA position, technical confirmation, relative participation, day-in-play behavior, and the stop/target plan. Treat this as a research explanation layer only; it does not place orders or make a live-trade readiness claim.

Replay what the opportunity scanner would have seen on a historical date:

```powershell
# Screens with candles available up to 09:45 IST on the requested date,
# generates 60m Kronos setups at 10:30 and 13:30, and checks later candles
# for ATR stop/target outcomes. This is historical paper reconstruction only.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.historical_opportunity_replay --as-of-date 2026-06-08 --screen-time 09:45 --candidate-count 10 --candidate-score-mode openbb --candidate-benchmark-symbol ^NSEI --use-inplay-selector --require-inplay-direction-alignment --intervals 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --period 30d --candidate-score-days 10 --min-edge-pct 0.15 --starting-cash 1000 --require-best-ma --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0 --forward-days 5
```

The replay writes `screened_candidates.csv`, optional `inplay_scores.csv`, `replay_results.csv`, and `historical_opportunity_replay.html` under `market_runs/historical_opportunity_replays/<run_id>`. Use it to inspect whether past opportunity narratives actually reached target, stop, or neither after the signal.

Cross-sector stock finding from the 2026-06-06 broader retest: `TATAMOTORS.NS` did not return data from Yahoo, so Tata Motors was tested through `TMPV.NS` and `TMCV.NS`. The OpenBB-style screen plus best-MA/ATR strategy was tested across 20 liquid/trending names from auto, banks, IT, energy, telecom, metals, pharma, consumer, and industrials. It closed 1030 simulated trades, won 43.7%, and made about +127.17 rupees on 1000-rupee-per-trade sizing. It was not good on every stock. Best net contributors were ADANIENT, TCS, RELIANCE, M&M, SBIN, TMPV, TMCV, ONGC, MARUTI, and NTPC. Loss-making names included ICICIBANK, INFY, TATASTEEL, HDFCBANK, SUNPHARMA, BHARTIARTL, EICHERMOT, LT, and JSWSTEEL. By interval, 60m and 10m were positive; 15m and 5m were negative. The next filter should restrict stock/interval combinations, especially avoiding weak 5m/15m lanes.

Run day-start in-play stock selection:

```powershell
# Select the top active stocks each day using only the opening window up to 09:45,
# then run later Kronos signals only on those in-play stocks.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-score-mode openbb --candidate-benchmark-symbol ^NSEI --use-inplay-selector --inplay-cutoff-time 09:45 --inplay-top-per-day 5 --inplay-min-score 3.0 --require-inplay-direction-alignment --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --period 60d --trading-days 30 --min-edge-pct 0.15 --require-best-ma --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0
```

Day-start in-play finding from the 2026-06-06 20-stock retest: plain in-play selection reduced trades from 1030 to 269 and made +98.25 rupees, improving average P&L per trade but not total P&L. Adding direction alignment, so Kronos trades only with the opening in-play direction, improved the run to 142 trades, 50.0% win rate, and +160.67 rupees. That is better full-run P&L and much better trade efficiency than the static cross-sector screen, but walk-forward was less stable: static OpenBB had 3/3 positive test windows with mean test P&L +30.96, while aligned in-play had 2/3 positive test windows with mean test P&L +29.26. The in-play selector is promising, but needs a stability gate before it becomes the default.

Run the stability gate on the in-play stock strategy:

```powershell
# Recommended shape after the first sweep: do not require warmup trades.
# Let a lane trade initially, then pause it when the recent same-symbol/same-interval
# shadow ledger falls below the win-rate/P&L gates.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 20 --candidate-score-mode openbb --candidate-benchmark-symbol ^NSEI --use-inplay-selector --inplay-cutoff-time 09:45 --inplay-top-per-day 5 --inplay-min-score 3.0 --require-inplay-direction-alignment --intervals 5m 10m 15m 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --period 60d --trading-days 30 --candidate-score-days 10 --min-edge-pct 0.15 --starting-cash 1000 --require-best-ma --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0 --use-stability-gate --stability-lookback-days 15 --stability-min-trades 0 --stability-min-win-rate-pct 55 --stability-min-pnl-rupees 0 --stability-min-avg-pnl-rupees 0
```

Sweep stability-gate thresholds from a run that was created with `--use-stability-gate`:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.stability_gate_sweep --trades-csv F:\CodeX\Kronos\market_runs\<stability_run_id>\trade_instances.csv
```

Stability-gate finding from the 2026-06-06 replay: a strict warmup gate with `--stability-min-trades 2` cut volume too hard, executing only 14 trades for about +49.32 rupees while blocking many profitable warmup trades. The best replayed threshold was a 15-day same-symbol/same-interval cool-down gate with `min_trades=0`, `min_win_rate_pct=55`, `min_pnl_rupees=0`, and `min_avg_pnl_rupees=0`. On the same 127 post-filter virtual signals, no gate made about +112.05 rupees, while the best replay executed 98 signals, blocked 29, and made about +135.99 rupees. Rolling walk-forward on the replay stayed 3/3 positive and improved mean test P&L from about +25.56 to +26.41 rupees. Treat this as replay evidence; a fresh rerun with the selected gate and longer out-of-sample data is still needed.

Run the 60m day-runner exit policy:

```powershell
# Keeps the original 60m prediction horizon, but if the first 60m result is profitable,
# lets the trade run until 15:15 unless a trailing stop or optional larger ATR target exits it.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.weekly_strategy_backtest --candidate-count 20 --candidate-score-mode openbb --candidate-benchmark-symbol ^NSEI --use-inplay-selector --inplay-cutoff-time 09:45 --inplay-top-per-day 5 --inplay-min-score 3.0 --require-inplay-direction-alignment --intervals 60m --signal-times 10:30 13:30 --model kronos-small --seed 42 --period 60d --trading-days 30 --candidate-score-days 10 --min-edge-pct 0.15 --starting-cash 1000 --require-best-ma --stop-mode atr --atr-window 14 --atr-stop-multiplier 1.0 --atr-target-multiplier 2.0 --exit-policy day-runner --runner-activate-min-return-pct 0 --runner-trailing-stop-atr-multiplier 1.5 --runner-target-atr-multiplier 0 --runner-exit-time 15:15
```

Exit-policy finding from the 2026-06-06 60m retest: the day-runner policy improved the same 60m in-play aligned cross-sector lane from 55 trades, 63.6% win rate, and about +122.59 rupees per 1000-rupee trade sizing to 55 trades, 50.9% win rate, and about +176.69 rupees. Walk-forward improved mean test P&L from about +20.82 to +30.77 rupees, but both variants had only 2/3 positive test windows. On the specific 2026-06-01 M&M short, the runner held to 15:15 and improved the 10000-rupee example from about +90.17 rupees to about +153.83 rupees. The runner is promising for trend days, but it lowers win rate and should be paired with stability filters before becoming the default.

Build a tax reserve tally from realized trade rows:

```powershell
# For Kronos stock intraday simulations, trade_instances.csv has no tax bucket,
# so classify closed rows as equity_intraday unless using a real broker ledger
# with segment/tax_bucket columns.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.tax_tally --trades-csv F:\CodeX\Kronos\market_runs\<run_id>\trade_instances.csv --default-tax-bucket equity_intraday --business-tax-rate-pct 30
```

The tax tally writes `tax_tally_trades.csv`, `tax_tally_daily.csv`, `tax_tally_monthly.csv`, `tax_tally_yearly.csv`, and `tax_tally_report.html`. Daily and monthly outputs are conservative keep-aside views that reserve tax on profitable periods. The yearly output nets realized losses inside supported buckets and applies the Section 112A LTCG exemption setting. This is only a planning estimate; use the broker tax P&L/contract notes and a CA for the final ITR.

Run rolling walk-forward diagnostics:

```powershell
# Compare existing trade-instance outputs with 15 train days and 5 test days.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.walk_forward_diagnostics --run-dirs F:\CodeX\Kronos\market_runs\<stock_baseline_run> F:\CodeX\Kronos\market_runs\<stock_technical_run> F:\CodeX\Kronos\market_runs\<futures_baseline_root> F:\CodeX\Kronos\market_runs\<futures_technical_root> --labels stocks_baseline stocks_score30 futures_baseline futures_score15 --train-days 15 --test-days 5 --step-days 5
```

Walk-forward finding from the 2026-06-06 harder retest: the 30-trading-day stock technical score 3.0 run made more total simulated P&L than stock baseline over the full run (+110.44 vs +91.90 rupees per 1000-rupee trade sizing), but it was less stable in rolling windows. Stock baseline had 3/3 positive test windows with mean test P&L +23.72, while stock score 3.0 had 2/3 positive test windows with mean test P&L +22.15. For futures-proxy, loose technical score 1.5 remained a small improvement over baseline: both had 10/15 positive seed-window tests, but technical score 1.5 improved mean test P&L from +1870.29 to +2029.62 rupees and mean win rate from 56.1% to 66.7%. The futures result is still yfinance-proxy evidence, not true NFO validation.

Track external research repos without copying their code:

```powershell
# Snapshots GitHub metadata for upstream Kronos, OpenBB, OpenAlice, and FinceptTerminal.
# This is a clean-room watchlist: use it to notice changes and write independent Kronos ideas.
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.external_repo_watch
```

The report is written under `market_runs\repo_watch\<timestamp>_repo_watch` with JSON and Markdown summaries. FinceptTerminal is marked observe-only/no-code-copy because its published license language is restrictive for derivative or internal/commercial use. OpenBB and OpenAlice are clean-room references for connector, indicator, screening, and research-workflow ideas. Any promising idea should be reimplemented independently and tested against Kronos backtests before being kept.

Start the Web UI and open `/market-tests` to view saved reports:

```powershell
cd F:\CodeX\Kronos\webui
F:\CodeX\Kronos\.venv\Scripts\python.exe app.py
```
