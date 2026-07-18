from __future__ import annotations

import pandas as pd

from market_tests.walk_forward_diagnostics import (
    build_walk_forward_windows,
    classify_learning_category,
    summarize_failures,
    summarize_walk_forward,
    add_train_test_stability,
)


def _row(day: int, net_pnl: float, status: str = "CLOSED", correct: bool = True) -> dict:
    return {
        "source_label": "sample",
        "run_id": "run1",
        "seed": 42,
        "strategy_type": "equity",
        "signal_time": f"2026-05-{day:02d} 10:30:00+05:30",
        "signal_date": pd.Timestamp(f"2026-05-{day:02d}").date(),
        "status": status,
        "side": "LONG" if status != "SKIPPED" else "NONE",
        "actual_direction": "LONG",
        "direction_correct_bool": correct,
        "net_pnl": net_pnl,
        "expected_move_pct": 0.2,
        "actual_move_pct": 0.3,
        "prediction_error_pct": 0.1,
        "technical_score": 3.0,
        "atr_pct": 0.5,
        "vwap_distance_pct": 0.1,
        "best_ma_distance_pct": 0.1,
        "rsi_14": 55.0,
        "macd_hist_pct": 0.01,
        "rvol_20": 1.2,
        "orderflow_proxy_score": 1.0,
    }


def test_walk_forward_windows_roll_by_date() -> None:
    trades = pd.DataFrame([_row(day, 10.0 if day % 2 else -5.0) for day in range(1, 21)])

    windows, test_rows = build_walk_forward_windows(trades, train_days=10, test_days=5, step_days=5)
    summary = add_train_test_stability(summarize_walk_forward(windows), windows)

    assert len(windows) == 2
    assert len(test_rows) == 10
    assert windows["test_closed"].tolist() == [5, 5]
    assert summary.loc[0, "window_count"] == 2


def test_failure_categories_are_summarized() -> None:
    rows = [
        _row(1, 10.0, "CLOSED", True),
        _row(2, -5.0, "CLOSED", True),
        _row(3, -5.0, "CLOSED", False),
        _row(4, 0.0, "FILTERED", True),
        _row(5, 0.0, "SKIPPED", False),
    ]
    df = pd.DataFrame(rows)
    df["learning_category"] = df.apply(classify_learning_category, axis=1)

    summary = summarize_failures(df)

    categories = set(summary["learning_category"])
    assert "winning_trade" in categories
    assert "direction_right_but_trade_lost" in categories
    assert "traded_wrong_direction" in categories
    assert "filter_blocked_correct_signal" in categories
    assert "model_missed_directional_move" in categories
