# FinceptTerminal Clean-Room Review

Source: https://github.com/Fincept-Corporation/FinceptTerminal

Reviewed on: 2026-06-06

## Decision

Do not copy or integrate FinceptTerminal source code into Kronos.

Use it only as a clean-room learning reference for broad product ideas. Its repository presents a large C++/Qt trading terminal with broker integrations, paper trading, indicators, backtesting, news, sentiment, and MCP-style tooling. Those categories are useful for our roadmap, but the project is not a small Python dependency and its published licensing language is restrictive for commercial, internal, derivative, and rebranded use.

## Useful Ideas To Reimplement Independently

- Indicator catalog: add more independent OHLCV indicators and keep each indicator test-covered.
- Strategy rule registry: express entry, filter, and exit policies as named reusable components.
- Paper-trading ledger: keep simulated orders, fills, costs, tax buckets, and risk events in one auditable table.
- Risk checks: require per-trade size, daily loss, symbol blocklist, and maximum trade count checks before any future live integration.
- News and sentiment inputs: treat them as optional context scores, not direct order triggers.
- Broker boundary: keep data access, paper execution, and live execution separated so accidental live orders remain impossible by default.

## Clean-Room Guardrails

- Do not copy source files, class names, schemas, UI layouts, terminal commands, broker adapters, or implementation workflows.
- Do not vendor the repository or build against it from Kronos.
- When an idea looks useful, write a Kronos-specific spec first, then implement it from general trading knowledge and our own tests.
- Keep all new functionality paper/backtest-only unless the user explicitly requests a separate live-trading phase.

## First Kronos Follow-Up

The best immediate addition is a strategy component registry that can combine:

- OpenBB-style stock screening,
- OpenAlice-inspired technical confirmation,
- in-play day-start selection,
- the stability gate,
- the day-runner exit policy,
- risk and tax tally outputs.

This should make experiments easier to compare without changing the underlying no-live-trade safety posture.
