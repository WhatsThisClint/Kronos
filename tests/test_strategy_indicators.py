from __future__ import annotations

from argparse import Namespace

import numpy as np
import pandas as pd

from market_tests.kronos_market_test import IST
from market_tests.weekly_strategy_backtest import (
    build_inplay_selector,
    context_filters,
    directional_movement_index,
    donchian_context,
    evaluate_day_runner,
    evaluate_stability_gate,
    keltner_context,
    inplay_direction_aligned,
    macd_histogram_pct,
    record_stability_observation,
    relative_strength_index,
    relative_volume,
    score_candidate,
    stability_gate_key,
    summarize_stability_gate,
    technical_confirmation_filter,
)


def _technical_args(**overrides) -> Namespace:
    defaults = {
        "technical_min_score": 3.0,
        "technical_rsi_long_min": 40.0,
        "technical_rsi_long_max": 100.0,
        "technical_rsi_short_min": 0.0,
        "technical_rsi_short_max": 60.0,
        "technical_min_rvol": 1.0,
        "technical_min_atr_pct": 0.01,
        "technical_max_atr_pct": 5.0,
        "technical_max_vwap_distance_pct": 5.0,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def _trend_context(rows: int = 80, direction: int = 1) -> pd.DataFrame:
    timestamps = pd.date_range("2026-05-25 09:15", periods=rows, freq="5min", tz=IST)
    drift = np.linspace(0, 6, rows) * direction
    closes = 100 + drift + np.sin(np.linspace(0, 8, rows)) * 0.25
    volumes = np.full(rows, 1000.0)
    volumes[-1] = 1600.0
    df = pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": closes - 0.05 * direction,
            "high": closes + 0.35,
            "low": closes - 0.35,
            "close": closes,
            "volume": volumes,
        }
    )
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    return df


def _multi_day_context(days: int = 20, direction: int = 1, drift_per_day: float = 0.4) -> pd.DataFrame:
    rows = []
    base = 100.0
    for day in range(days):
        date = pd.Timestamp("2026-05-01") + pd.Timedelta(days=day)
        for bar in range(12):
            close = base + direction * (day * drift_per_day + bar * 0.03)
            rows.append(
                {
                    "timestamps": pd.Timestamp(date.date()).replace(hour=9, minute=15, tzinfo=IST) + pd.Timedelta(minutes=5 * bar),
                    "open": close - 0.05 * direction,
                    "high": close + 0.30,
                    "low": close - 0.30,
                    "close": close,
                    "volume": 1000.0 + day * 5,
                }
            )
    df = pd.DataFrame(rows)
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    return df


def test_relative_volume_detects_latest_volume_spike() -> None:
    rvol = relative_volume(pd.Series([100.0] * 20 + [250.0]), window=20)
    assert rvol == 2.5


def test_momentum_indicators_have_expected_direction() -> None:
    rising = _trend_context(direction=1)["close"]
    falling = _trend_context(direction=-1)["close"]
    recent_upswing = pd.Series([100.0] * 40 + list(np.linspace(100.0, 120.0, 40)))
    recent_downswing = pd.Series([100.0] * 40 + list(np.linspace(100.0, 80.0, 40)))

    assert relative_strength_index(rising, 14) > 50
    assert relative_strength_index(falling, 14) < 50
    assert macd_histogram_pct(recent_upswing, 12, 26, 9) > 0
    assert macd_histogram_pct(recent_downswing, 12, 26, 9) < 0


def test_technical_confirmation_scores_long_trend() -> None:
    context = _trend_context(direction=1)
    filters = context_filters(context, "LONG", best_ma_window=20)
    technical = technical_confirmation_filter(context, "LONG", _technical_args(), filters)

    assert filters["rsi_14"] is not None
    assert filters["macd_hist_pct"] is not None
    assert filters["rvol_20"] is not None
    assert technical["score"] >= 3.0
    assert technical["agreed"] is True


def test_openbb_style_screening_features_detect_trend_context() -> None:
    context = _multi_day_context(direction=1)
    dmi = directional_movement_index(context, 14)
    donchian = donchian_context(context, 20)
    keltner = keltner_context(context, 20, 1.5)

    assert dmi["adx"] is not None
    assert dmi["plus_di"] > dmi["minus_di"]
    assert donchian["position"] > 0.5
    assert keltner["position"] > 0.5


def test_openbb_candidate_score_prefers_relative_strength() -> None:
    benchmark = _multi_day_context(direction=1, drift_per_day=0.1)
    outperformer = _multi_day_context(direction=1, drift_per_day=0.6)
    laggard = _multi_day_context(direction=1, drift_per_day=0.05)
    args = Namespace(
        candidate_score_days=10,
        ma_windows=[9, 13, 20],
        ma_touch_tolerance_pct=0.35,
        candidate_benchmark_symbol="^NSEI",
        candidate_score_mode="openbb",
        candidate_adx_window=14,
        candidate_donchian_window=20,
        candidate_keltner_window=20,
        candidate_keltner_atr_multiplier=1.5,
        candidate_min_adx=15.0,
        candidate_max_atr_regime_pct=2.5,
        atr_window=14,
    )

    strong = score_candidate("STRONG.NS", "Strong", outperformer, args, benchmark)
    weak = score_candidate("WEAK.NS", "Weak", laggard, args, benchmark)

    assert strong.relative_return_pct > weak.relative_return_pct
    assert strong.score > weak.score


def test_inplay_selector_prefers_active_relative_strength() -> None:
    benchmark = _multi_day_context(direction=1, drift_per_day=0.05)
    active = _multi_day_context(direction=1, drift_per_day=0.6)
    inactive = _multi_day_context(direction=1, drift_per_day=0.02)
    active.loc[active["timestamps"].dt.date == active["timestamps"].dt.date.max(), "volume"] *= 5
    inactive.loc[inactive["timestamps"].dt.date == inactive["timestamps"].dt.date.max(), "volume"] *= 0.5

    args = Namespace(
        candidate_score_days=10,
        ma_windows=[9, 13, 20],
        ma_touch_tolerance_pct=0.35,
        candidate_benchmark_symbol="^NSEI",
        candidate_score_mode="openbb",
        candidate_adx_window=14,
        candidate_donchian_window=20,
        candidate_keltner_window=20,
        candidate_keltner_atr_multiplier=1.5,
        candidate_min_adx=15.0,
        candidate_max_atr_regime_pct=2.5,
        atr_window=14,
        trading_days=1,
        inplay_cutoff_time="09:45",
        inplay_volume_lookback_days=10,
        inplay_min_abs_opening_return_pct=0.01,
        inplay_min_abs_relative_strength_pct=0.01,
        inplay_min_turnover_lakh=0.01,
        inplay_min_score=1.0,
        inplay_top_per_day=1,
    )
    candidates = [
        score_candidate("ACTIVE.NS", "Active", active, args, benchmark),
        score_candidate("INACTIVE.NS", "Inactive", inactive, args, benchmark),
    ]
    scores, selected = build_inplay_selector(candidates, {"ACTIVE.NS": active, "INACTIVE.NS": inactive}, benchmark, args)

    selected_symbols = {key[0] for key in selected}
    assert "ACTIVE.NS" in selected_symbols
    assert "INACTIVE.NS" not in selected_symbols
    assert scores.loc[scores["symbol"] == "ACTIVE.NS", "inplay_score"].max() > scores.loc[scores["symbol"] == "INACTIVE.NS", "inplay_score"].max()
    assert inplay_direction_aligned("LONG", {"direction": "UP"})
    assert not inplay_direction_aligned("SHORT", {"direction": "UP"})


def test_stability_gate_uses_prior_observations_only() -> None:
    args = Namespace(
        use_stability_gate=True,
        stability_lookback_days=15,
        stability_min_trades=3,
        stability_min_win_rate_pct=50.0,
        stability_min_pnl_rupees=0.0,
        stability_min_avg_pnl_rupees=0.0,
    )
    key = stability_gate_key("ACTIVE.NS", "10m")
    history: dict[str, list[dict]] = {}
    cutoff = pd.Timestamp("2026-06-05 10:30", tz=IST)

    assert evaluate_stability_gate(history, key, cutoff, args)["passed"] is False

    record_stability_observation(history, key, pd.Timestamp("2026-06-03 10:30", tz=IST), 10.0)
    record_stability_observation(history, key, pd.Timestamp("2026-06-04 10:30", tz=IST), -2.0)
    record_stability_observation(history, key, pd.Timestamp("2026-06-04 13:30", tz=IST), 5.0)
    record_stability_observation(history, key, pd.Timestamp("2026-06-06 10:30", tz=IST), -100.0)

    stable = evaluate_stability_gate(history, key, cutoff, args)

    assert stable["passed"] is True
    assert stable["prior_trades"] == 3
    assert stable["prior_pnl_rupees"] == 13.0
    assert round(stable["prior_win_rate_pct"], 1) == 66.7


def test_stability_summary_separates_executed_and_blocked_virtual_pnl() -> None:
    trades = pd.DataFrame(
        [
            {
                "stability_key": "ACTIVE.NS|10m",
                "symbol": "ACTIVE.NS",
                "name": "Active",
                "interval": "10m",
                "status": "FILTERED",
                "reason": "Failed filters: STABILITY_WARMUP_0_OF_2",
                "pnl_rupees": None,
                "stability_virtual_pnl_rupees": 10.0,
                "stability_prior_trades": 0,
                "stability_prior_win_rate_pct": None,
                "stability_prior_pnl_rupees": 0.0,
            },
            {
                "stability_key": "ACTIVE.NS|10m",
                "symbol": "ACTIVE.NS",
                "name": "Active",
                "interval": "10m",
                "status": "CLOSED",
                "reason": "ATR",
                "pnl_rupees": 7.0,
                "stability_virtual_pnl_rupees": 7.0,
                "stability_prior_trades": 3,
                "stability_prior_win_rate_pct": 66.7,
                "stability_prior_pnl_rupees": 13.0,
            },
        ]
    )

    summary = summarize_stability_gate(trades)
    row = summary.iloc[0]

    assert row["evaluated_signals"] == 2
    assert row["blocked_by_gate"] == 1
    assert row["closed_after_gate"] == 1
    assert row["executed_pnl_rupees"] == 7.0
    assert row["blocked_virtual_pnl_rupees"] == 10.0


def _runner_args(**overrides) -> Namespace:
    defaults = {
        "runner_activate_min_return_pct": 0.0,
        "runner_trailing_stop_atr_multiplier": 1.0,
        "runner_target_atr_multiplier": 0.0,
        "runner_exit_time": "15:15",
        "runner_protect_breakeven": False,
        "atr_window": 14,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def _flat_atr_context() -> pd.DataFrame:
    timestamps = pd.date_range("2026-06-01 09:15", periods=20, freq="5min", tz=IST)
    return pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": [100.0] * 20,
            "high": [101.0] * 20,
            "low": [99.0] * 20,
            "close": [100.0] * 20,
            "volume": [1000.0] * 20,
            "amount": [100000.0] * 20,
        }
    )


def test_day_runner_extends_profitable_short_to_day_close() -> None:
    initial = pd.DataFrame(
        [
            {
                "timestamps": pd.Timestamp("2026-06-01 11:15", tz=IST),
                "open": 100.0,
                "high": 100.5,
                "low": 98.5,
                "close": 99.0,
            }
        ]
    )
    runner = pd.DataFrame(
        [
            {"timestamps": pd.Timestamp("2026-06-01 11:15", tz=IST), "open": 100.0, "high": 100.5, "low": 98.5, "close": 99.0},
            {"timestamps": pd.Timestamp("2026-06-01 12:15", tz=IST), "open": 99.0, "high": 99.5, "low": 97.0, "close": 97.2},
            {"timestamps": pd.Timestamp("2026-06-01 13:15", tz=IST), "open": 97.2, "high": 97.6, "low": 96.0, "close": 96.1},
        ]
    )

    result = evaluate_day_runner(
        "SHORT",
        entry=100.0,
        target_points=5.0,
        stop_points=2.0,
        initial_actual=initial,
        runner_actual=runner,
        context=_flat_atr_context(),
        args=_runner_args(),
    )

    assert result["runner_activated"] is True
    assert result["exit_reason"] == "RUNNER_DAY_CLOSE"
    assert result["exit_price"] == 96.1


def test_day_runner_does_not_override_initial_stop() -> None:
    initial = pd.DataFrame(
        [
            {
                "timestamps": pd.Timestamp("2026-06-01 11:15", tz=IST),
                "open": 100.0,
                "high": 103.0,
                "low": 98.0,
                "close": 99.0,
            }
        ]
    )

    result = evaluate_day_runner(
        "SHORT",
        entry=100.0,
        target_points=5.0,
        stop_points=2.0,
        initial_actual=initial,
        runner_actual=initial,
        context=_flat_atr_context(),
        args=_runner_args(),
    )

    assert result["runner_activated"] is False
    assert result["exit_reason"] == "STOP"
    assert result["exit_price"] == 102.0
