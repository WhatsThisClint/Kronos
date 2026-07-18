# Kronos Repository Guide

## Purpose

Kronos model code lives under `model/`. Research-only Indian-market experiments live under `market_tests/`; generated runs belong under ignored `market_runs/`.

## Safety

- Never place live orders from this repository.
- Never substitute yfinance cash-index candles for broker-grade NFO futures data.
- Treat `PASS` as a software/evidence gate, not financial advice or permission to trade.
- Preserve immutable snapshots and manifests; create a new run instead of editing an old run.

## Canonical commands

```powershell
F:\CodeX\Kronos\.venv\Scripts\python.exe -m pytest -q
F:\CodeX\Kronos\.venv\Scripts\python.exe -m market_tests.strategy_pipeline --start-date 2026-07-13 --end-date 2026-07-17 --dry-run
```

Run the second command without `--dry-run` only when a networked screen-grade snapshot is intended.

## Research contract

- At decision time, only bars with `bar_end <= decision_at` may be visible.
- Screening, indicators, moving-average choice, thresholds, and other adaptive state must be fit from data available at that historical cutoff.
- Validation must use the immutable snapshot through `--snapshot-dir`; do not refetch inside a replay.
- Keep raw data/warmup bounds separate from evaluation bounds; the canonical replay snapshots 2026-05-20 through 2026-07-17 and evaluates only 2026-07-13 through 2026-07-17.
- Promotion metrics come from the shared-capital ledger and evidence gate, not bucketed strategy P&L.
- Record full argv, Git/dependency/model/data provenance, costs, coverage, errors, and output existence.
- Longer-history universe tests require point-in-time membership.

## Verification

Add focused tests under `tests/`, run them first, then run the canonical suite. `market_runs/` may contain cloned external repositories and is intentionally excluded from pytest discovery. `finetune/qlib_test.py` is an optional integration probe, not a canonical unit test.
