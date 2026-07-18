from __future__ import annotations

import pandas as pd
import pytest

from market_tests.execution_accounting import (
    IndianChargeConfig,
    LedgerConfig,
    build_ablation_inputs,
    calculate_round_trip_costs,
    run_ablations,
    simulate_chronological_ledger,
)


def _zero_equity_charges() -> IndianChargeConfig:
    return IndianChargeConfig.equity_intraday(
        stt_sell_bps=0.0,
        stamp_buy_bps=0.0,
        exchange_bps=0.0,
        brokerage_bps=0.0,
        brokerage_cap_per_order=0.0,
        sebi_bps=0.0,
        gst_pct=0.0,
        slippage_bps_per_side=0.0,
        tick_size=0.0,
    )


def test_april_2026_futures_stt_and_notional_charges() -> None:
    config = IndianChargeConfig.futures(
        brokerage_bps=0.0,
        brokerage_cap_per_order=0.0,
        exchange_bps=0.0,
        sebi_bps=0.0,
        gst_pct=0.0,
        slippage_bps_per_side=0.0,
        tick_size=0.0,
    )

    costs = calculate_round_trip_costs(
        side="LONG",
        quantity=50,
        entry_price=100.0,
        exit_price=101.0,
        config=config,
    )

    assert config.stt_sell_bps == 5.0
    assert costs["stt_rupees"] == pytest.approx(101 * 50 * 0.0005)
    assert costs["stamp_duty_rupees"] == pytest.approx(100 * 50 * 0.00002)


def test_cash_exchange_default_is_current_rs_2_97_per_lakh() -> None:
    assert IndianChargeConfig.equity_intraday().exchange_bps == pytest.approx(0.297)


def test_slippage_and_tick_rounding_are_adverse() -> None:
    config = IndianChargeConfig.equity_intraday(
        stt_sell_bps=0.0,
        stamp_buy_bps=0.0,
        exchange_bps=0.0,
        brokerage_bps=0.0,
        brokerage_cap_per_order=0.0,
        sebi_bps=0.0,
        gst_pct=0.0,
        slippage_bps_per_side=1.0,
        tick_size=0.05,
    )

    costs = calculate_round_trip_costs(
        side="LONG",
        quantity=1,
        entry_price=100.02,
        exit_price=101.03,
        config=config,
    )

    assert costs["entry_fill_price"] == pytest.approx(100.05)
    assert costs["exit_fill_price"] == pytest.approx(101.00)
    assert costs["net_pnl_rupees"] < costs["gross_pnl_rupees"]


def test_ledger_reserves_one_shared_account_and_rejects_overlap() -> None:
    trades = pd.DataFrame(
        [
            {
                "symbol": "A",
                "status": "CLOSED",
                "signal_time": "2026-07-13 10:00:00+05:30",
                "exit_time": "2026-07-13 12:00:00+05:30",
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 110.0,
                "shares": 10,
            },
            {
                "symbol": "B",
                "status": "CLOSED",
                "signal_time": "2026-07-13 11:00:00+05:30",
                "exit_time": "2026-07-13 11:30:00+05:30",
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 120.0,
                "shares": 10,
            },
            {
                "symbol": "C",
                "status": "CLOSED",
                "signal_time": "2026-07-13 13:00:00+05:30",
                "exit_time": "2026-07-13 14:00:00+05:30",
                "side": "SHORT",
                "entry_price": 100.0,
                "exit_price": 95.0,
                "shares": 10,
            },
        ]
    )
    config = LedgerConfig(
        starting_cash=10_000.0,
        instrument_type="equity_intraday",
        max_concurrent_positions=1,
        max_allocation_pct=100.0,
        charges=_zero_equity_charges(),
    )

    run = simulate_chronological_ledger(trades, config)

    assert run.trades["ledger_status"].tolist() == ["ACCEPTED", "REJECTED", "ACCEPTED"]
    assert run.trades.loc[1, "rejection_reason"] == "MAX_CONCURRENCY"
    assert run.summary["accepted_trades"] == 2
    assert run.summary["rejected_trades"] == 1
    assert run.summary["ending_cash"] == pytest.approx(10_150.0)
    assert run.daily_returns["net_pnl_rupees"].sum() == pytest.approx(150.0)


def test_ablations_keep_matched_fills_and_do_not_pool_flat_trades() -> None:
    trades = pd.DataFrame(
        [
            {
                "symbol": "A",
                "status": "CLOSED",
                "signal_time": "2026-07-13 10:00:00+05:30",
                "entry_time": "2026-07-13 10:05:00+05:30",
                "exit_time": "2026-07-13 11:00:00+05:30",
                "side": "LONG",
                "baseline_side": "SHORT",
                "entry_price": 100.0,
                "exit_price": 105.0,
                "horizon_exit_price": 110.0,
                "horizon_exit_time": "2026-07-13 11:00:00+05:30",
                "stop_price": 95.0,
                "shares": 1,
            }
        ]
    )
    config = LedgerConfig(
        starting_cash=10_000.0,
        instrument_type="equity_intraday",
        max_allocation_pct=100.0,
        charges=_zero_equity_charges(),
    )

    summary, _ = run_ablations(trades, config)
    pnl = summary.set_index("ablation")["net_pnl_rupees"]

    assert pnl["matched_flat"] == 0.0
    assert pnl["kronos_signal"] == 10.0
    assert pnl["matched_always_short"] == -10.0
    assert pnl["matched_recent_momentum"] == -10.0
    assert summary["matched_opportunity_count"].tolist() == [1, 1, 1, 1, 1]
    assert summary["opportunity_count_matches"].all()
    assert summary["invalid_input_rejection_count"].eq(0).all()
    assert summary["required_attribution_arms_present"].all()
    always_short = summary.set_index("ablation").loc["matched_always_short"]
    assert always_short["paired_uplift_available"]
    assert always_short["paired_opportunity_count"] == 1
    assert always_short["kronos_minus_baseline_mean_rupees"] == 20.0
    matched_flat = summary.set_index("ablation").loc["matched_flat"]
    assert matched_flat["paired_uplift_available"]
    assert matched_flat["paired_opportunity_count"] == 1
    assert matched_flat["kronos_minus_baseline_mean_rupees"] == 10.0
    assert matched_flat["kronos_minus_baseline_ci_low_rupees"] == 10.0
    assert matched_flat["kronos_minus_baseline_ci_high_rupees"] == 10.0


def test_matched_flipped_side_uses_neutral_horizon_and_symmetric_stop() -> None:
    trades = pd.DataFrame(
        [
            {
                "symbol": "A",
                "status": "CLOSED",
                "signal_time": "2026-07-13 10:00:00+05:30",
                "entry_time": "2026-07-13 10:05:00+05:30",
                "exit_time": "2026-07-13 10:20:00+05:30",
                "side": "LONG",
                "baseline_side": "SHORT",
                "entry_price": 100.0,
                "exit_price": 103.0,
                "stop_price": 95.0,
                "horizon_exit_price": 102.0,
                "horizon_exit_time": "2026-07-13 11:05:00+05:30",
                "shares": 1,
            }
        ]
    )

    arms = build_ablation_inputs(trades)

    assert all(len(arm) == 1 for arm in arms.values())
    assert all(arm.loc[0, "exit_price"] == 102.0 for arm in arms.values())
    assert all(
        arm.loc[0, "exit_time"] == "2026-07-13 11:05:00+05:30"
        for arm in arms.values()
    )
    assert arms["kronos_signal"].loc[0, "stop_price"] == 95.0
    assert arms["matched_always_short"].loc[0, "stop_price"] == 105.0
    assert arms["matched_recent_momentum"].loc[0, "stop_price"] == 105.0


def test_stop_distance_caps_integer_position_to_risk_budget() -> None:
    trades = pd.DataFrame(
        [
            {
                "symbol": "A",
                "status": "CLOSED",
                "signal_time": "2026-07-13 10:00:00+05:30",
                "exit_time": "2026-07-13 11:00:00+05:30",
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 102.0,
                "stop_price": 95.0,
                "shares": 100,
            }
        ]
    )
    config = LedgerConfig(
        starting_cash=10_000.0,
        instrument_type="equity_intraday",
        max_allocation_pct=100.0,
        charges=_zero_equity_charges(),
        risk_per_trade_pct=1.0,
    )

    run = simulate_chronological_ledger(trades, config)

    assert run.trades.loc[0, "quantity"] == 20
    assert run.trades.loc[0, "risk_budget_rupees"] == 100.0
    assert run.trades.loc[0, "planned_risk_rupees"] == 100.0


def test_stop_risk_sizing_includes_adverse_fill_costs_and_gap_stress() -> None:
    trades = pd.DataFrame(
        [
            {
                "symbol": "A",
                "status": "CLOSED",
                "signal_time": "2026-07-13 10:00:00+05:30",
                "exit_time": "2026-07-13 11:00:00+05:30",
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 102.0,
                "stop_price": 95.0,
                "shares": 100,
            }
        ]
    )
    config = LedgerConfig(
        starting_cash=10_000.0,
        instrument_type="equity_intraday",
        max_allocation_pct=100.0,
        charges=_zero_equity_charges(),
        risk_per_trade_pct=1.0,
        stop_gap_stress_bps=100.0,
    )

    run = simulate_chronological_ledger(trades, config)

    assert run.trades.loc[0, "stressed_stop_price"] == pytest.approx(94.05)
    assert run.trades.loc[0, "stop_risk_per_unit_rupees"] == pytest.approx(5.95)
    assert run.trades.loc[0, "quantity"] == 16
    assert run.trades.loc[0, "planned_risk_rupees"] <= 100.0


@pytest.mark.parametrize(
    ("limits", "second_day", "reason"),
    [
        ({"daily_loss_limit_pct": 2.0}, False, "DAILY_LOSS_LIMIT"),
        ({"weekly_loss_limit_pct": 2.0}, True, "WEEKLY_LOSS_LIMIT"),
        ({"max_drawdown_stop_pct": 2.0}, True, "MAX_DRAWDOWN_STOP"),
    ],
)
def test_realized_loss_limits_reject_new_entries(limits: dict, second_day: bool, reason: str) -> None:
    next_day = "14" if second_day else "13"
    trades = pd.DataFrame(
        [
            {
                "symbol": "A",
                "status": "CLOSED",
                "signal_time": "2026-07-13 10:00:00+05:30",
                "exit_time": "2026-07-13 11:00:00+05:30",
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 70.0,
                "shares": 10,
            },
            {
                "symbol": "B",
                "status": "CLOSED",
                "signal_time": f"2026-07-{next_day} 12:00:00+05:30",
                "exit_time": f"2026-07-{next_day} 13:00:00+05:30",
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 110.0,
                "shares": 10,
            },
        ]
    )
    config = LedgerConfig(
        starting_cash=10_000.0,
        instrument_type="equity_intraday",
        max_allocation_pct=100.0,
        charges=_zero_equity_charges(),
        **limits,
    )

    run = simulate_chronological_ledger(trades, config)

    assert run.trades.loc[1, "ledger_status"] == "REJECTED"
    assert run.trades.loc[1, "rejection_reason"] == reason
    assert run.summary["drawdown_basis"] == "realized_exit_equity_only"
