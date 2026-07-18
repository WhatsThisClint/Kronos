from __future__ import annotations

import numpy as np
import pandas as pd

from market_tests.chronological_validation import (
    ChronologicalSplit,
    EvidenceGateConfig,
    SplitSpec,
    TrialLedger,
    chronological_split,
    cost_stress_table,
    deflated_sharpe_probability,
    evaluate_evidence_gate,
    evidence_metrics,
    probability_backtest_overfitting,
    rolling_refit_evaluation,
    select_on_validation_then_test_once,
)


def test_split_keeps_test_untouched_and_purges_overlapping_outcome() -> None:
    rows = []
    for day in range(1, 16):
        exit_day = 9 if day == 7 else day
        rows.append(
            {
                "signal_date": f"2026-07-{day:02d}",
                "signal_time": f"2026-07-{day:02d} 10:00:00+05:30",
                "exit_time": f"2026-07-{exit_day:02d} 15:00:00+05:30",
                "value": day,
            }
        )

    split = chronological_split(
        pd.DataFrame(rows),
        SplitSpec(validation_days=3, test_days=3, min_train_days=5, purge_days=1),
    )

    assert split.boundaries["validation_start"] == "2026-07-09"
    assert split.boundaries["test_start"] == "2026-07-13"
    assert 7 not in split.train["value"].tolist()
    assert split.validation["value"].tolist() == [9, 10, 11]
    assert split.test["value"].tolist() == [13, 14, 15]


def test_selection_ranks_validation_and_opens_test_once() -> None:
    split = ChronologicalSplit(
        train=pd.DataFrame({"phase": ["train"], "A": [1.0], "B": [1.0]}),
        validation=pd.DataFrame({"phase": ["validation"], "A": [10.0], "B": [5.0]}),
        test=pd.DataFrame({"phase": ["test"], "A": [-100.0], "B": [100.0]}),
        boundaries={},
    )
    test_calls = 0

    def evaluate(frame: pd.DataFrame, config: dict) -> dict:
        nonlocal test_calls
        if frame.iloc[0]["phase"] == "test":
            test_calls += 1
        return {"trades": len(frame), "net_pnl": float(frame[config["name"]].sum())}

    ledger = TrialLedger()
    result = select_on_validation_then_test_once(
        configs=[{"name": "A"}, {"name": "B"}],
        split=split,
        evaluate=evaluate,
        score_key="net_pnl",
        trial_ledger=ledger,
    )

    assert result.selected_config == {"name": "A"}
    assert result.test_metrics["net_pnl"] == -100.0
    assert test_calls == 1
    assert len([record for record in ledger.records if record["phase"] == "test"]) == 1
    unselected = result.candidate_metrics[~result.candidate_metrics["selected"]]
    assert unselected["test_net_pnl"].isna().all()


def test_evidence_gate_and_cost_stress_have_clear_outcomes() -> None:
    rows = [
        {
            "signal_date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=index),
            "net_pnl_rupees": -1.0 if index % 10 == 0 else 10.0,
        }
        for index in range(90)
    ]
    metrics = evidence_metrics(pd.DataFrame(rows), starting_cash=10_000.0, bootstrap_samples=200)
    gate = evaluate_evidence_gate(
        metrics,
        EvidenceGateConfig(min_trades=30, min_months=3, max_single_trade_concentration_pct=10.0),
    )
    insufficient = evaluate_evidence_gate(
        {**metrics, "trades": 2},
        EvidenceGateConfig(min_trades=30, min_months=3),
    )
    stress = cost_stress_table(
        pd.DataFrame(
            [
                {"gross_pnl_rupees": 100.0, "total_costs_rupees": 40.0},
                {"gross_pnl_rupees": 100.0, "total_costs_rupees": 40.0},
            ]
        )
    )

    assert gate["status"] == "PASS"
    assert insufficient["status"] == "INSUFFICIENT"
    assert stress["net_pnl_rupees"].tolist() == [120.0, 80.0, 40.0]


def test_rolling_refit_calls_fit_for_every_window() -> None:
    rows = [
        {
            "signal_date": f"2026-07-{day:02d}",
            "signal_time": f"2026-07-{day:02d} 10:00:00+05:30",
            "exit_time": f"2026-07-{day:02d} 15:00:00+05:30",
            "value": float(day),
        }
        for day in range(1, 11)
    ]
    fitted = []

    def fit(train: pd.DataFrame) -> float:
        fitted.append(len(train))
        return float(train["value"].mean())

    result = rolling_refit_evaluation(
        pd.DataFrame(rows),
        train_days=4,
        test_days=2,
        step_days=2,
        fit=fit,
        evaluate=lambda test, model: {"score": float(test["value"].mean() - model)},
    )

    assert len(result) == 3
    assert fitted == [4, 4, 4]


def test_deflated_sharpe_penalizes_many_trials() -> None:
    returns = np.random.default_rng(42).normal(0.0015, 0.01, size=120)

    one_trial = deflated_sharpe_probability(returns, total_trials=1)
    many_trials = deflated_sharpe_probability(returns, total_trials=500)

    assert one_trial["status"] == "VALID"
    assert many_trials["status"] == "VALID"
    assert many_trials["probability"] <= one_trial["probability"]
    assert deflated_sharpe_probability(returns[:5], total_trials=10)["status"] == "INSUFFICIENT"


def test_probability_backtest_overfitting_uses_symmetric_oos_ranks() -> None:
    matrix = np.array(
        [
            [10.0, -2.0, 1.0],
            [8.0, -1.0, 1.0],
            [-2.0, 10.0, 1.0],
            [-1.0, 8.0, 1.0],
        ]
    )

    result = probability_backtest_overfitting(matrix)

    assert result["status"] == "VALID"
    assert result["combinations"] == 6
    assert 0.0 <= result["probability"] <= 1.0
    assert probability_backtest_overfitting(matrix[:3])["status"] == "INSUFFICIENT"


def test_evidence_gate_can_require_dsr_and_pbo() -> None:
    metrics = {
        "trades": 60,
        "sessions": 60,
        "independent_decisions": 60,
        "months": 4,
        "profit_factor": 1.4,
        "positive_month_rate_pct": 75.0,
        "expectancy_ci_low_rupees": 1.0,
        "largest_trade_concentration_pct": 5.0,
        "max_drawdown_pct": 3.0,
        "dsr_status": "VALID",
        "deflated_sharpe_probability": 0.97,
        "pbo_status": "VALID",
        "probability_backtest_overfitting": 0.25,
    }
    config = EvidenceGateConfig(require_dsr=True, require_pbo=True)

    assert evaluate_evidence_gate(metrics, config)["status"] == "PASS"
    assert evaluate_evidence_gate(
        {**metrics, "probability_backtest_overfitting": 0.75},
        config,
    )["status"] == "FAIL"


def test_non_finite_required_metrics_never_pass_gate() -> None:
    metrics = {
        "trades": 60,
        "sessions": 60,
        "independent_decisions": 60,
        "months": 4,
        "profit_factor": float("nan"),
        "positive_month_rate_pct": 75.0,
        "expectancy_ci_low_rupees": 1.0,
        "largest_trade_concentration_pct": 5.0,
        "max_drawdown_pct": 3.0,
    }

    failed = evaluate_evidence_gate(metrics)
    insufficient = evaluate_evidence_gate({**metrics, "trades": float("nan")})

    assert failed["status"] == "FAIL"
    assert "profit_factor is missing or non-finite" in failed["reasons"]
    assert insufficient["status"] == "INSUFFICIENT"
    assert "trades is missing or non-finite" in insufficient["reasons"]


def test_independent_decisions_are_not_collapsed_to_unique_sessions() -> None:
    rows = pd.DataFrame(
        [
            {"signal_date": "2026-07-13", "net_pnl_rupees": 1.0},
            {"signal_date": "2026-07-13", "net_pnl_rupees": 2.0},
            {"signal_date": "2026-07-14", "net_pnl_rupees": 3.0},
            {"signal_date": "2026-07-14", "net_pnl_rupees": 4.0},
        ]
    )

    metrics = evidence_metrics(rows, starting_cash=10_000.0, bootstrap_samples=50)

    assert metrics["sessions"] == 2
    assert metrics["independent_decisions"] == 4


def test_drawdown_includes_starting_cash_as_initial_peak() -> None:
    metrics = evidence_metrics(
        pd.DataFrame(
            [{"signal_date": "2026-07-13", "net_pnl_rupees": -100.0}]
        ),
        starting_cash=10_000.0,
        bootstrap_samples=20,
    )

    assert metrics["max_drawdown_pct"] == 1.0
