# Small Model Operator Guide

This guide operates the prepared Kronos research workflow. It does not authorize strategy redesign, broker execution, or live orders.

## Non-negotiable safety

- Never place or prepare a live order.
- Never call an order-placement endpoint.
- Never describe a screen-grade result as live-ready.
- Never hide `FAIL`, `INSUFFICIENT`, or `INVALIDATED_RESEARCH_ONLY`.
- A successful command means only that the research pipeline ran.

Work from `F:\CodeX\Kronos` with:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe
```

## The only default workflow

The canonical flow is:

```text
preflight -> immutable snapshot -> causal validation -> quantitative evaluation -> decision
```

It uses the frozen charter in `market_tests/strategy_charter.json`. The current static liquid universe is valid only for the July 13–17, 2026 replay. Longer tests require point-in-time index/universe membership.

First inspect the exact plan. A dry run performs no writes and no network access:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.strategy_pipeline --start-date 2026-07-13 --end-date 2026-07-17 --dry-run
```

Then execute the frozen screen-grade stock research run:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.strategy_pipeline --start-date 2026-07-13 --end-date 2026-07-17 --model kronos-small --seed 42 --timeout-seconds 1800 --retries 1
```

The preset:

- snapshots all 41 configured liquid NSE stocks plus `^NSEI` from May 20 through July 17;
- keeps that data/warmup window separate from the July 13–17 evaluation window;
- requires at least 30 complete common sessions, monotonic unique timestamps, regular-session bars, valid OHLC, and consistent daily bar counts before model execution;
- records both inclusive windows and the SHA256 of every CSV;
- uses no network data after the snapshot stage;
- evaluates one frozen 60-minute hypothesis on up to five point-in-time candidates per session; 5m/10m/15m lanes are recorded as out of scope;
- keeps raw signal-engine P&L cost-neutral, then uses the research execution-accounting layer with configurable Indian charges, tick rounding, 1 bp/side slippage, a 10 bp stop-gap sizing stress, one shared ₹10,000 account, 1% trade risk, 2% daily loss, 5% weekly loss, and 10% realized-drawdown stops;
- runs matched-opportunity flat, always-short, random-direction, recent-momentum, and Kronos-signal ablations on one side-neutral horizon, plus 1×/1.5×/2× cost stress; these isolate direction on inherited opportunities and are not independent scanners;
- writes full command logs, Git/dependency/model provenance, coverage, metrics, errors, and durations;
- can finish only as `PASS`, `FAIL`, `INSUFFICIENT`, or `INVALIDATED_RESEARCH_ONLY`.

Because the default source is yfinance, its final decision must remain `INVALIDATED_RESEARCH_ONLY`, even when its internal evidence check passes.

The checked last-week replay and its negative decision are recorded in
[`market_tests/validation_evidence/2026-07-13_to_2026-07-17.md`](market_tests/validation_evidence/2026-07-13_to_2026-07-17.md).

Promotion evidence is intentionally stricter than a one-week replay: at least 60 sessions, 100 non-overlapping executed decisions, three months, 70% positive months, positive 95% expectancy CI after 2× costs, DSR at least 0.95, PBO at most 0.20, maximum 25% single-trade concentration, maximum 10% realized drawdown, and positive paired uplift over the best matched simple baseline. The audit has found at least 2,295 prior trials, but the total is incomplete, so DSR and missing PBO inputs remain `INSUFFICIENT`, never silently passed.

## What to read

The command prints a run directory. Read these files in order:

1. `run_summary.json` — final status, reasons, coverage, P&L, drawdown, and sample size.
2. `manifest.json` — full provenance, state transitions, commands, durations, and declared outputs.
3. `logs/strategy_validation.stderr.log` — errors and retries.
4. The child strategy report only after reading the decision status.

Report:

- exact status and evidence status;
- coverage and data hash;
- closed trades, net P&L, win rate, and maximum drawdown;
- missing outputs or structured errors;
- the research-only caveat.

Do not lead with P&L. Lead with the validity status.

## Snapshot-only check

To test provider coverage and hashes without loading Kronos:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.strategy_pipeline --start-date 2026-07-13 --end-date 2026-07-17 --snapshot-only
```

This is still a networked, write-producing research run. Use `--dry-run` when no writes or network are allowed.

## True NFO readiness gate

NFO futures must use current Kite contract metadata and broker-grade futures candles. Cash-index or yfinance proxy candles are forbidden substitutes.

Readiness requires:

- `KITE_API_KEY`;
- `KITE_ACCESS_TOKEN`;
- a current-date Kite instrument master cached under `market_data/instrument_masters/kite/YYYY-MM-DD`;
- implemented broker-grade candle ingestion for the actual contract.

Check the gate with:

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.strategy_pipeline --start-date 2026-07-13 --end-date 2026-07-17 --asset-class nfo-futures --source kite
```

If credentials, the daily master, or contract candles are absent, the correct result is `INSUFFICIENT`. Do not fall back to proxy data.

## Canonical verification

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m pytest -q
```

The canonical suite includes every test under `tests/`. It intentionally excludes cloned repositories inside `market_runs/` and the optional `finetune/qlib_test.py` integration probe.

## Local report UI

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe webui\app.py
```

Open `http://127.0.0.1:7070/market-tests`. The server binds only to localhost, disables debug mode, restricts API CORS, and serves only manifest-declared artifacts.

## Retired as decision workflows

Do not use the old stability sweep, tuning sweep, tax tally, or window-slicing diagnostics to choose a “best” strategy. They may remain useful for historical inspection, but they do not create an untouched out-of-sample result. Do not tune against the final test period.

If explicitly run for diagnostics, new futures tuning outputs belong under `market_runs/futures_tuning_validation/<timestamp>_tuning_sweep`; stability validation outputs belong under `market_runs/stability_gate_validation/<timestamp>`. These commands create new outputs and never mutate the source run.
