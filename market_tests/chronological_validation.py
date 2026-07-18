from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from itertools import combinations
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Iterable, Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitSpec:
    validation_days: int
    test_days: int
    min_train_days: int = 20
    purge_days: int = 1
    date_column: str = "signal_date"
    start_column: str = "signal_time"
    end_column: str = "exit_time"


@dataclass
class ChronologicalSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    boundaries: dict[str, str]


@dataclass(frozen=True)
class EvidenceGateConfig:
    min_trades: int = 30
    min_sessions: int = 20
    min_independent_decisions: int = 30
    min_months: int = 3
    min_profit_factor: float = 1.0
    min_positive_month_rate_pct: float = 50.0
    min_expectancy_ci_low: float = 0.0
    max_single_trade_concentration_pct: float = 25.0
    max_drawdown_pct: float = 10.0
    require_dsr: bool = False
    min_deflated_sharpe_probability: float = 0.95
    require_pbo: bool = False
    max_probability_backtest_overfitting: float = 0.50


@dataclass
class SelectionResult:
    selected_config: dict
    candidate_metrics: pd.DataFrame
    test_metrics: dict


def chronological_split(df: pd.DataFrame, spec: SplitSpec) -> ChronologicalSplit:
    """Create train/validation/untouched-test blocks with date gaps and horizon purge."""

    if spec.validation_days < 1 or spec.test_days < 1 or spec.min_train_days < 1 or spec.purge_days < 0:
        raise ValueError("Split day counts must be positive; purge_days may be zero.")
    if spec.date_column not in df:
        raise ValueError(f"Missing date column: {spec.date_column}")
    work = df.copy()
    work["_split_date"] = pd.to_datetime(work[spec.date_column], errors="coerce").dt.date
    dates = sorted(work["_split_date"].dropna().unique())
    required = spec.min_train_days + spec.validation_days + spec.test_days + 2 * spec.purge_days
    if len(dates) < required:
        raise ValueError(f"Need at least {required} dates; found {len(dates)}.")

    test_dates = dates[-spec.test_days :]
    validation_end = len(dates) - spec.test_days - spec.purge_days
    validation_start = validation_end - spec.validation_days
    validation_dates = dates[validation_start:validation_end]
    train_end = validation_start - spec.purge_days
    train_dates = dates[:train_end]
    if len(train_dates) < spec.min_train_days:
        raise ValueError(f"Need at least {spec.min_train_days} training dates after purge.")

    train = work[work["_split_date"].isin(train_dates)].copy()
    validation = work[work["_split_date"].isin(validation_dates)].copy()
    test = work[work["_split_date"].isin(test_dates)].copy()
    train = purge_overlapping_horizons(train, validation, spec.start_column, spec.end_column)
    validation = purge_overlapping_horizons(validation, test, spec.start_column, spec.end_column)
    for frame in (train, validation, test):
        frame.drop(columns="_split_date", inplace=True)
    return ChronologicalSplit(
        train=train,
        validation=validation,
        test=test,
        boundaries={
            "train_start": str(train_dates[0]),
            "train_end": str(train_dates[-1]),
            "validation_start": str(validation_dates[0]),
            "validation_end": str(validation_dates[-1]),
            "test_start": str(test_dates[0]),
            "test_end": str(test_dates[-1]),
        },
    )


def purge_overlapping_horizons(
    earlier: pd.DataFrame,
    later: pd.DataFrame,
    start_column: str = "signal_time",
    end_column: str = "exit_time",
) -> pd.DataFrame:
    """Remove earlier observations whose outcome is not known before later block starts."""

    if earlier.empty or later.empty or start_column not in later or end_column not in earlier:
        return earlier.copy()
    later_start = pd.to_datetime(later[start_column], errors="coerce", utc=True).min()
    earlier_end = pd.to_datetime(earlier[end_column], errors="coerce", utc=True)
    if pd.isna(later_start):
        return earlier.copy()
    return earlier[earlier_end.notna() & (earlier_end < later_start)].copy()


class TrialLedger:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.records: list[dict] = []
        self._test_recorded = False
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def record(self, *, phase: str, config: Mapping, metrics: Mapping, selected: bool = False) -> None:
        if phase == "test":
            if self._test_recorded:
                raise RuntimeError("Untouched test may be recorded only once.")
            self._test_recorded = True
        row = {
            "trial_number": len(self.records) + 1,
            "phase": phase,
            "config": _json_safe(_plain_config(config)),
            "metrics": _json_safe(dict(metrics)),
            "selected": bool(selected),
        }
        self.records.append(row)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, default=str, sort_keys=True, allow_nan=False) + "\n")


def _plain_config(config: Mapping | object) -> dict:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("Configurations must be mappings or dataclasses.")


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def select_on_validation_then_test_once(
    *,
    configs: Iterable[Mapping | object],
    split: ChronologicalSplit,
    evaluate: Callable[[pd.DataFrame, dict], Mapping[str, float]],
    score_key: str,
    min_train_observations: int = 1,
    observations_key: str = "trades",
    maximize: bool = True,
    trial_ledger: TrialLedger | None = None,
) -> SelectionResult:
    """Rank only validation metrics; evaluate the chosen config on test exactly once."""

    ledger = trial_ledger or TrialLedger()
    rows = []
    for config_value in configs:
        config = _plain_config(config_value)
        train_metrics = dict(evaluate(split.train.copy(), config))
        validation_metrics_ = dict(evaluate(split.validation.copy(), config))
        eligible = int(train_metrics.get(observations_key, 0)) >= min_train_observations
        ledger.record(phase="train", config=config, metrics=train_metrics)
        ledger.record(phase="validation", config=config, metrics=validation_metrics_, selected=False)
        row = {
            "config": config,
            "train_eligible": eligible,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics_.items()},
        }
        rows.append(row)
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        raise ValueError("No configurations supplied.")
    eligible = candidates[candidates["train_eligible"]].copy()
    validation_score = f"validation_{score_key}"
    if eligible.empty:
        raise ValueError("No configuration met minimum training observations.")
    if validation_score not in eligible:
        raise KeyError(f"Evaluator did not return score key: {score_key}")
    eligible = eligible[np.isfinite(pd.to_numeric(eligible[validation_score], errors="coerce"))]
    if eligible.empty:
        raise ValueError("No configuration met validation evidence requirements; test remains untouched.")

    selected_index = eligible[validation_score].astype(float).idxmax() if maximize else eligible[validation_score].astype(float).idxmin()
    selected_config = dict(candidates.loc[selected_index, "config"])
    candidates["selected"] = candidates.index == selected_index
    test_metrics = dict(evaluate(split.test.copy(), selected_config))
    ledger.record(phase="test", config=selected_config, metrics=test_metrics, selected=True)
    for key, value in test_metrics.items():
        if isinstance(value, (str, bool, list, tuple, dict)):
            candidates[f"test_{key}"] = pd.Series([None] * len(candidates), dtype="object")
        else:
            candidates[f"test_{key}"] = np.nan
        candidates.loc[selected_index, f"test_{key}"] = value
    candidates = candidates.sort_values(
        ["train_eligible", validation_score],
        ascending=[False, not maximize],
    ).reset_index(drop=True)
    return SelectionResult(selected_config, candidates, test_metrics)


def bootstrap_expectancy_ci(
    df: pd.DataFrame,
    *,
    pnl_column: str = "net_pnl_rupees",
    date_column: str = "signal_date",
    samples: int = 2_000,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> tuple[float, float]:
    """Day-block bootstrap for mean P&L per trade."""

    if samples < 1 or not 0 < confidence < 1:
        raise ValueError("samples must be positive and confidence must be in (0, 1).")
    work = df[[date_column, pnl_column]].copy()
    work[pnl_column] = pd.to_numeric(work[pnl_column], errors="coerce")
    work = work.dropna()
    if work.empty:
        return float("nan"), float("nan")
    blocks = [group[pnl_column].to_numpy(dtype=float) for _, group in work.groupby(date_column, sort=True)]
    rng = np.random.default_rng(random_seed)
    estimates = np.empty(samples)
    for index in range(samples):
        selected = rng.integers(0, len(blocks), size=len(blocks))
        estimates[index] = float(np.concatenate([blocks[item] for item in selected]).mean())
    alpha = (1 - confidence) / 2
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1 - alpha))


def deflated_sharpe_probability(
    daily_returns: Iterable[float],
    *,
    total_trials: int | None,
    min_sessions: int = 20,
) -> dict:
    """Probabilistic Sharpe deflated by the expected best of attempted trials."""

    values = np.asarray(list(daily_returns), dtype=float)
    values = values[np.isfinite(values)]
    if total_trials is None or total_trials < 1:
        return {
            "status": "INSUFFICIENT",
            "reason": "total trial count is required",
            "probability": None,
            "sessions": int(len(values)),
            "total_trials": total_trials,
        }
    if len(values) < min_sessions:
        return {
            "status": "INSUFFICIENT",
            "reason": f"sessions {len(values)} < {min_sessions}",
            "probability": None,
            "sessions": int(len(values)),
            "total_trials": int(total_trials),
        }
    standard_deviation = float(values.std(ddof=1))
    if not math.isfinite(standard_deviation) or standard_deviation <= 0:
        return {
            "status": "INSUFFICIENT",
            "reason": "daily returns have zero or invalid variance",
            "probability": None,
            "sessions": int(len(values)),
            "total_trials": int(total_trials),
        }

    sharpe = float(values.mean() / standard_deviation)
    centered = values - values.mean()
    population_deviation = float(values.std(ddof=0))
    skew = float(np.mean(centered**3) / population_deviation**3)
    kurtosis = float(np.mean(centered**4) / population_deviation**4)
    denominator_squared = max(
        1 - skew * sharpe + ((kurtosis - 1) / 4) * sharpe**2,
        1e-12,
    )
    sharpe_variance = denominator_squared / (len(values) - 1)
    if total_trials == 1:
        benchmark_sharpe = 0.0
    else:
        euler_gamma = 0.5772156649015329
        normal = NormalDist()
        expected_max_z = (
            (1 - euler_gamma) * normal.inv_cdf(1 - 1 / total_trials)
            + euler_gamma * normal.inv_cdf(1 - 1 / (total_trials * math.e))
        )
        benchmark_sharpe = math.sqrt(sharpe_variance) * expected_max_z
    statistic = (
        (sharpe - benchmark_sharpe)
        * math.sqrt(len(values) - 1)
        / math.sqrt(denominator_squared)
    )
    probability = NormalDist().cdf(statistic)
    return {
        "status": "VALID",
        "reason": "",
        "probability": float(probability),
        "sessions": int(len(values)),
        "total_trials": int(total_trials),
        "daily_sharpe": sharpe,
        "annualized_sharpe": sharpe * math.sqrt(252),
        "benchmark_daily_sharpe": float(benchmark_sharpe),
        "skew": skew,
        "kurtosis": kurtosis,
    }


def probability_backtest_overfitting(
    performance_matrix: pd.DataFrame | np.ndarray | None,
    *,
    max_combinations: int = 10_000,
    random_seed: int = 42,
) -> dict:
    """Combinatorial symmetric validation using OOS rank-logit of each IS winner."""

    if performance_matrix is None:
        return {
            "status": "INSUFFICIENT",
            "reason": "chronological slice-by-configuration matrix is required",
            "probability": None,
            "slices": 0,
            "configurations": 0,
            "combinations": 0,
        }
    matrix = np.asarray(performance_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("performance_matrix must be two-dimensional.")
    slices, configurations = matrix.shape
    if slices < 4 or slices % 2 or configurations < 2:
        return {
            "status": "INSUFFICIENT",
            "reason": "need an even number of at least 4 slices and at least 2 configurations",
            "probability": None,
            "slices": int(slices),
            "configurations": int(configurations),
            "combinations": 0,
        }
    if not np.isfinite(matrix).all():
        return {
            "status": "INSUFFICIENT",
            "reason": "performance matrix contains non-finite values",
            "probability": None,
            "slices": int(slices),
            "configurations": int(configurations),
            "combinations": 0,
        }

    half = slices // 2
    total_combinations = math.comb(slices, half)
    if total_combinations <= max_combinations:
        in_sample_splits = list(combinations(range(slices), half))
    else:
        rng = np.random.default_rng(random_seed)
        sampled: set[tuple[int, ...]] = set()
        while len(sampled) < max_combinations:
            sampled.add(tuple(sorted(rng.choice(slices, size=half, replace=False).tolist())))
        in_sample_splits = sorted(sampled)

    logits = []
    all_slices = set(range(slices))
    for in_sample in in_sample_splits:
        out_sample = sorted(all_slices - set(in_sample))
        in_performance = matrix[list(in_sample)].sum(axis=0)
        selected = int(np.argmax(in_performance))
        out_performance = matrix[out_sample].sum(axis=0)
        # Average rank for ties, ascending: 1 is worst and N is best.
        selected_value = out_performance[selected]
        lower = int((out_performance < selected_value).sum())
        equal = int((out_performance == selected_value).sum())
        rank = lower + (equal + 1) / 2
        relative_rank = rank / (configurations + 1)
        logits.append(math.log(relative_rank / (1 - relative_rank)))
    logits_array = np.asarray(logits, dtype=float)
    return {
        "status": "VALID",
        "reason": "",
        "probability": float((logits_array <= 0).mean()),
        "slices": int(slices),
        "configurations": int(configurations),
        "combinations": int(len(logits_array)),
        "median_oos_rank_logit": float(np.median(logits_array)),
    }


def evidence_metrics(
    df: pd.DataFrame,
    *,
    pnl_column: str = "net_pnl_rupees",
    date_column: str = "signal_date",
    starting_cash: float,
    bootstrap_samples: int = 2_000,
    total_trials: int | None = None,
    performance_matrix: pd.DataFrame | np.ndarray | None = None,
    independent_decisions: int | None = None,
) -> dict:
    """Measure accepted trades; callers must supply only non-overlapping decisions."""

    if not math.isfinite(starting_cash) or starting_cash <= 0:
        raise ValueError("starting_cash must be finite and positive.")
    work = df[[date_column, pnl_column]].copy()
    work[pnl_column] = pd.to_numeric(work[pnl_column], errors="coerce")
    work[date_column] = pd.to_datetime(work[date_column], errors="coerce")
    work = work.dropna().sort_values(date_column)
    pnl = work[pnl_column]
    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    profit_factor = gross_profit / gross_loss if gross_loss else (float("inf") if gross_profit else 0.0)
    work["month"] = work[date_column].dt.strftime("%Y-%m")
    monthly = work.groupby("month")[pnl_column].sum()
    daily_pnl = work.groupby(work[date_column].dt.date)[pnl_column].sum().sort_index()
    daily_start_equity = starting_cash + daily_pnl.cumsum().shift(fill_value=0.0)
    daily_returns = daily_pnl / daily_start_equity
    equity_path = np.concatenate(([starting_cash], starting_cash + pnl.cumsum().to_numpy(dtype=float)))
    peaks = np.maximum.accumulate(equity_path)
    drawdown = (peaks - equity_path) / np.where(peaks == 0, np.nan, peaks) * 100
    abs_total = float(pnl.abs().sum())
    ci_low, ci_high = bootstrap_expectancy_ci(
        work,
        pnl_column=pnl_column,
        date_column=date_column,
        samples=bootstrap_samples,
    )
    dsr = deflated_sharpe_probability(daily_returns, total_trials=total_trials)
    pbo = probability_backtest_overfitting(performance_matrix)
    decision_count = int(len(work) if independent_decisions is None else independent_decisions)
    return {
        "trades": int(len(work)),
        "sessions": int(len(daily_pnl)),
        "independent_decisions": decision_count,
        "nonoverlapping_executed_decisions": decision_count,
        "months": int(len(monthly)),
        "net_pnl_rupees": float(pnl.sum()),
        "expectancy_rupees": float(pnl.mean()) if len(pnl) else 0.0,
        "expectancy_ci_low_rupees": ci_low,
        "expectancy_ci_high_rupees": ci_high,
        "profit_factor": float(profit_factor),
        "positive_month_rate_pct": float((monthly > 0).mean() * 100) if len(monthly) else 0.0,
        "max_drawdown_pct": float(np.nanmax(drawdown) if len(drawdown) else 0.0),
        "largest_trade_concentration_pct": float(pnl.abs().max() / abs_total * 100) if abs_total else 0.0,
        "dsr_status": dsr["status"],
        "deflated_sharpe_probability": dsr["probability"],
        "dsr_reason": dsr["reason"],
        "dsr_total_trials": dsr.get("total_trials"),
        "dsr_daily_sharpe": dsr.get("daily_sharpe"),
        "dsr_benchmark_daily_sharpe": dsr.get("benchmark_daily_sharpe"),
        "pbo_status": pbo["status"],
        "probability_backtest_overfitting": pbo["probability"],
        "pbo_reason": pbo["reason"],
        "pbo_slices": pbo.get("slices"),
        "pbo_configurations": pbo.get("configurations"),
        "pbo_combinations": pbo.get("combinations"),
    }


def evaluate_evidence_gate(metrics: Mapping[str, float], config: EvidenceGateConfig = EvidenceGateConfig()) -> dict:
    def finite_metric(name: str) -> float | None:
        try:
            value = float(metrics.get(name))
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    insufficient = []
    for name, label, minimum in (
        ("trades", "trades", config.min_trades),
        ("sessions", "sessions", config.min_sessions),
        (
            "independent_decisions",
            "non-overlapping executed decisions",
            config.min_independent_decisions,
        ),
        ("months", "months", config.min_months),
    ):
        value = finite_metric(name)
        if value is None:
            insufficient.append(f"{label} is missing or non-finite")
        elif value < minimum:
            insufficient.append(f"{label} {value:g} < {minimum}")
    if config.require_dsr and metrics.get("dsr_status") != "VALID":
        insufficient.append(f"DSR unavailable: {metrics.get('dsr_reason', 'unknown reason')}")
    if config.require_pbo and metrics.get("pbo_status") != "VALID":
        insufficient.append(f"PBO unavailable: {metrics.get('pbo_reason', 'unknown reason')}")
    if insufficient:
        return {"status": "INSUFFICIENT", "reasons": insufficient}
    checks = [
        ("profit_factor", ">=", config.min_profit_factor),
        ("positive_month_rate_pct", ">=", config.min_positive_month_rate_pct),
        ("expectancy_ci_low_rupees", ">", config.min_expectancy_ci_low),
        (
            "largest_trade_concentration_pct",
            "<=",
            config.max_single_trade_concentration_pct,
        ),
        ("max_drawdown_pct", "<=", config.max_drawdown_pct),
    ]
    if config.require_dsr:
        checks.append(
            (
                "deflated_sharpe_probability",
                ">=",
                config.min_deflated_sharpe_probability,
            )
        )
    if config.require_pbo:
        checks.append(
            (
                "probability_backtest_overfitting",
                "<=",
                config.max_probability_backtest_overfitting,
            )
        )
    failed = []
    for name, operator, threshold in checks:
        value = finite_metric(name)
        if value is None:
            failed.append(f"{name} is missing or non-finite")
            continue
        if (
            (operator == ">=" and value < threshold)
            or (operator == ">" and value <= threshold)
            or (operator == "<=" and value > threshold)
        ):
            failed.append(f"{name} {value:.4g} {operator} {threshold:.4g}")
    return {"status": "PASS" if not failed else "FAIL", "reasons": failed}


def cost_stress_table(
    df: pd.DataFrame,
    *,
    gross_pnl_column: str = "gross_pnl_rupees",
    costs_column: str = "total_costs_rupees",
    multipliers: tuple[float, ...] = (1.0, 1.5, 2.0),
) -> pd.DataFrame:
    gross = pd.to_numeric(df[gross_pnl_column], errors="coerce").fillna(0.0)
    costs = pd.to_numeric(df[costs_column], errors="coerce").fillna(0.0)
    return pd.DataFrame(
        [
            {
                "cost_multiplier": multiplier,
                "net_pnl_rupees": float((gross - costs * multiplier).sum()),
                "positive": bool((gross - costs * multiplier).sum() > 0),
            }
            for multiplier in multipliers
        ]
    )


def rolling_refit_evaluation(
    df: pd.DataFrame,
    *,
    train_days: int,
    test_days: int,
    step_days: int,
    fit: Callable[[pd.DataFrame], object],
    evaluate: Callable[[pd.DataFrame, object], Mapping[str, float]],
    date_column: str = "signal_date",
    start_column: str = "signal_time",
    end_column: str = "exit_time",
) -> pd.DataFrame:
    """Genuine rolling evaluation: fit is called anew for every training window."""

    work = df.copy()
    work["_rolling_date"] = pd.to_datetime(work[date_column], errors="coerce").dt.date
    dates = sorted(work["_rolling_date"].dropna().unique())
    rows = []
    for split_index in range(train_days, len(dates) - test_days + 1, step_days):
        train_dates = dates[split_index - train_days : split_index]
        test_dates = dates[split_index : split_index + test_days]
        train = work[work["_rolling_date"].isin(train_dates)].drop(columns="_rolling_date")
        test = work[work["_rolling_date"].isin(test_dates)].drop(columns="_rolling_date")
        train = purge_overlapping_horizons(train, test, start_column, end_column)
        fitted = fit(train.copy())
        rows.append(
            {
                "window_id": len(rows),
                "train_start": str(train_dates[0]),
                "train_end": str(train_dates[-1]),
                "test_start": str(test_dates[0]),
                "test_end": str(test_dates[-1]),
                **dict(evaluate(test.copy(), fitted)),
            }
        )
    return pd.DataFrame(rows)
