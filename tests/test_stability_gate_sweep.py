from __future__ import annotations

import pandas as pd

from market_tests.stability_gate_sweep import (
    StabilityGateConfig,
    materialize_replay_trade_instances,
    replay_stability_gate,
    summarize_replay,
)


def _signals() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "stability_key": "A|60m",
                "symbol": "A",
                "interval": "60m",
                "signal_time_ts": pd.Timestamp("2026-06-01 10:30", tz="UTC"),
                "stability_virtual_pnl_rupees": 10.0,
            },
            {
                "stability_key": "A|60m",
                "symbol": "A",
                "interval": "60m",
                "signal_time_ts": pd.Timestamp("2026-06-02 10:30", tz="UTC"),
                "stability_virtual_pnl_rupees": 7.0,
            },
            {
                "stability_key": "A|60m",
                "symbol": "A",
                "interval": "60m",
                "signal_time_ts": pd.Timestamp("2026-06-03 10:30", tz="UTC"),
                "stability_virtual_pnl_rupees": -4.0,
            },
        ]
    )


def test_replay_stability_gate_blocks_until_min_trades_then_executes() -> None:
    config = StabilityGateConfig(
        lookback_days=10,
        min_trades=1,
        min_win_rate_pct=50.0,
        min_pnl_rupees=0.0,
        min_avg_pnl_rupees=0.0,
    )

    replayed = replay_stability_gate(_signals(), config)

    assert replayed["gate_passed"].tolist() == [False, True, True]
    assert replayed["executed_pnl_rupees"].sum() == 3.0
    assert replayed["blocked_pnl_rupees"].sum() == 10.0


def test_replay_summary_compares_against_no_gate_virtual_pnl() -> None:
    config = StabilityGateConfig(
        lookback_days=10,
        min_trades=0,
        min_win_rate_pct=0.0,
        min_pnl_rupees=-999.0,
        min_avg_pnl_rupees=-999.0,
    )

    replayed = replay_stability_gate(_signals(), config)
    summary = summarize_replay(replayed, config)

    assert summary["signals"] == 3
    assert summary["executed_signals"] == 3
    assert summary["baseline_virtual_pnl_rupees"] == 13.0
    assert summary["improvement_vs_no_gate_rupees"] == 0.0


def test_materialized_replay_marks_filtered_rows_and_zeroes_pnl() -> None:
    config = StabilityGateConfig(
        lookback_days=10,
        min_trades=1,
        min_win_rate_pct=50.0,
        min_pnl_rupees=0.0,
        min_avg_pnl_rupees=0.0,
    )

    replayed = replay_stability_gate(_signals(), config)
    materialized = materialize_replay_trade_instances(replayed)

    assert materialized["status"].tolist() == ["FILTERED", "CLOSED", "CLOSED"]
    assert materialized["pnl_rupees"].tolist() == [0.0, 7.0, -4.0]
    assert materialized.loc[0, "reason"].startswith("STABILITY_WARMUP")


def test_same_day_virtual_outcome_is_not_used_before_it_is_available() -> None:
    signals = pd.DataFrame(
        [
            {
                "stability_key": "A|60m",
                "signal_time_ts": pd.Timestamp("2026-06-01 10:30", tz="UTC"),
                "stability_virtual_pnl_rupees": 10.0,
            },
            {
                "stability_key": "A|60m",
                "signal_time_ts": pd.Timestamp("2026-06-01 13:30", tz="UTC"),
                "stability_virtual_pnl_rupees": 10.0,
            },
            {
                "stability_key": "A|60m",
                "signal_time_ts": pd.Timestamp("2026-06-02 10:30", tz="UTC"),
                "stability_virtual_pnl_rupees": 10.0,
            },
        ]
    )
    config = StabilityGateConfig(
        lookback_days=10,
        min_trades=1,
        min_win_rate_pct=0.0,
        min_pnl_rupees=0.0,
        min_avg_pnl_rupees=0.0,
    )

    replayed = replay_stability_gate(signals, config)

    assert replayed["gate_passed"].tolist() == [False, False, True]
