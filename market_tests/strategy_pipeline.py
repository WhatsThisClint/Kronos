from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.data_snapshot import (
    broker_grade_readiness,
    cache_kite_instrument_master,
    create_yfinance_snapshot,
    parse_date,
    snapshot_plan,
)
from market_tests.kronos_market_test import MODELS
from market_tests.run_bundle import (
    RunBundle,
    atomic_write_json,
    run_command,
    sha256_file,
    structured_error,
)
from market_tests.validation_runner import build_run_summary, validate_snapshot
from market_tests.execution_accounting import (
    IndianChargeConfig,
    LedgerConfig,
    run_ablations,
    simulate_chronological_ledger,
)
from market_tests.chronological_validation import (
    EvidenceGateConfig,
    bootstrap_expectancy_ci,
    cost_stress_table,
    evaluate_evidence_gate,
    evidence_metrics,
)


CHARTER_PATH = Path(__file__).with_name("strategy_charter.json")
DEFAULT_RUN_ROOT = ROOT / "market_runs" / "research_pipeline"
INSTRUMENT_MASTER_ROOT = ROOT / "market_data" / "instrument_masters" / "kite"


def load_charter(path: Path = CHARTER_PATH) -> dict[str, Any]:
    charter = json.loads(path.read_text(encoding="utf-8"))
    if charter.get("scope", {}).get("live_orders_allowed") is not False:
        raise ValueError("strategy charter must explicitly prohibit live orders")
    return charter


def _trading_days(start_date: date, end_date: date) -> int:
    days = 0
    cursor = start_date
    while cursor <= end_date:
        if cursor.weekday() < 5:
            days += 1
        cursor = date.fromordinal(cursor.toordinal() + 1)
    return days


def build_strategy_command(
    *,
    snapshot_dir: Path,
    strategy_output_dir: Path,
    start_date: date,
    end_date: date,
    data_start_date: date,
    charter: dict[str, Any],
    model: str,
    seed: int,
) -> list[str]:
    strategy = charter["strategy"]
    costs = charter["costs"]
    command = [
        sys.executable,
        "-m",
        "market_tests.weekly_strategy_backtest",
        "--snapshot-dir",
        str(snapshot_dir),
        "--start-date",
        data_start_date.isoformat(),
        "--end-date",
        end_date.isoformat(),
        "--evaluation-start-date",
        start_date.isoformat(),
        "--evaluation-end-date",
        end_date.isoformat(),
        "--symbols",
        *charter["symbols"],
        "--candidate-count",
        str(strategy["candidate_count"]),
        "--candidate-score-mode",
        strategy["candidate_score_mode"],
        "--candidate-benchmark-symbol",
        charter["benchmark_symbol"],
        "--candidate-score-days",
        str(strategy["candidate_score_days"]),
        "--use-inplay-selector",
        "--inplay-cutoff-time",
        strategy["inplay_cutoff_time"],
        "--inplay-top-per-day",
        str(strategy["inplay_top_per_day"]),
        "--inplay-min-score",
        str(strategy["inplay_min_score"]),
        "--require-inplay-direction-alignment",
        "--intervals",
        *strategy["intervals"],
        "--signal-times",
        *strategy["signal_times"],
        "--model",
        model,
        "--seed",
        str(seed),
        "--lookback",
        str(strategy["lookback"]),
        "--trading-days",
        str(_trading_days(start_date, end_date)),
        "--min-edge-pct",
        str(strategy["min_edge_pct"]),
        "--stop-mode",
        strategy["stop_mode"],
        "--atr-window",
        str(strategy["atr_window"]),
        "--atr-stop-multiplier",
        str(strategy["atr_stop_multiplier"]),
        "--atr-target-multiplier",
        str(strategy["atr_target_multiplier"]),
        "--round-trip-cost-bps",
        str(costs["engine_round_trip_cost_bps"]),
        "--starting-cash",
        str(charter["portfolio"]["starting_cash"]),
        "--output-dir",
        str(strategy_output_dir),
    ]
    if strategy.get("require_best_ma"):
        command.append("--require-best-ma")
    return command


def build_plan(args: argparse.Namespace, charter: dict[str, Any]) -> dict[str, Any]:
    minimum_slippage = float(charter["portfolio"]["slippage_bps_per_side"])
    if args.slippage_bps_per_side < minimum_slippage:
        raise ValueError(
            "slippage_bps_per_side cannot be lower than the frozen charter "
            f"minimum of {minimum_slippage:g}"
        )
    symbols = [*charter["symbols"], charter["benchmark_symbol"]]
    data_start_date = args.start_date - timedelta(days=int(charter["snapshot"]["warmup_calendar_days"]))
    placeholder_run = args.run_root / "<run_id>"
    snapshot_dir = placeholder_run / "snapshot"
    strategy_output_dir = placeholder_run / "strategy_runs"
    return {
        "pipeline": [
            "preflight",
            "immutable_snapshot",
            "strategy_validation",
            "quantitative_evaluation",
            "decision",
        ],
        "research_only": True,
        "live_orders_allowed": False,
        "asset_class": args.asset_class,
        "source": args.source,
        "snapshot": snapshot_plan(
            start_date=data_start_date,
            end_date=args.end_date,
            symbols=symbols,
            interval=charter["snapshot"]["interval"],
            source=args.source,
            output_dir=snapshot_dir,
            retries=args.retries,
            timeout_seconds=min(args.timeout_seconds, 60),
            evaluation_start_date=args.start_date,
            evaluation_end_date=args.end_date,
        ),
        "strategy_argv": build_strategy_command(
            snapshot_dir=snapshot_dir,
            strategy_output_dir=strategy_output_dir,
            start_date=args.start_date,
            end_date=args.end_date,
            data_start_date=data_start_date,
            charter=charter,
            model=args.model,
            seed=args.seed,
        ),
        "minimum_coverage": charter["snapshot"]["minimum_symbol_coverage"],
        "minimum_closed_trades": charter["validation"]["minimum_closed_trades"],
        "runner": {
            "timeout_seconds": args.timeout_seconds,
            "retries": args.retries,
            "slippage_bps_per_side": args.slippage_bps_per_side,
        },
    }


def _extract_run_dir(stdout_log: Path) -> Path | None:
    if not stdout_log.is_file():
        return None
    for line in reversed(stdout_log.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.startswith("Run directory:"):
            value = Path(line.split(":", 1)[1].strip())
            return value if value.is_absolute() else ROOT / value
    return None


def run_quantitative_evaluation(
    strategy_run_dir: Path,
    output_dir: Path,
    *,
    charter: dict[str, Any],
    seed: int,
    slippage_bps_per_side: float,
) -> dict[str, Any]:
    trades_path = strategy_run_dir / "trade_instances.csv"
    if not trades_path.is_file():
        raise FileNotFoundError(f"strategy trades missing: {trades_path}")
    source = pd.read_csv(trades_path)
    closed = source
    if "status" in source:
        closed = source[source["status"].astype(str).str.upper() == "CLOSED"].copy()

    portfolio = charter["portfolio"]
    charges = IndianChargeConfig.equity_intraday(slippage_bps_per_side=slippage_bps_per_side)
    ledger_config = LedgerConfig(
        starting_cash=float(portfolio["starting_cash"]),
        instrument_type="equity_intraday",
        max_concurrent_positions=int(portfolio["max_concurrent_positions"]),
        max_allocation_pct=float(portfolio["max_allocation_pct"]),
        charges=charges,
        risk_per_trade_pct=float(portfolio["risk_per_trade_pct"]),
        daily_loss_limit_pct=float(portfolio["daily_loss_limit_pct"]),
        weekly_loss_limit_pct=float(portfolio["weekly_loss_limit_pct"]),
        max_drawdown_stop_pct=float(portfolio["max_drawdown_stop_pct"]),
        stop_gap_stress_bps=float(portfolio["stop_gap_stress_bps"]),
    )
    ledger_run = simulate_chronological_ledger(closed, ledger_config)
    ablation_summary, _ = run_ablations(closed, ledger_config, random_seed=seed)
    known_minimum_total_trials = charter["validation"].get("known_minimum_total_trials")
    audited_total_trials = (
        known_minimum_total_trials
        if charter["validation"].get("total_trials_complete") is True
        else None
    )
    accepted = ledger_run.trades
    if not accepted.empty:
        accepted = accepted[accepted["ledger_status"] == "ACCEPTED"].copy()
        accepted["_evidence_exit_time"] = pd.to_datetime(
            accepted["exit_time"],
            errors="coerce",
            utc=True,
        )
        accepted = accepted.sort_values(
            ["_evidence_exit_time", "source_row"],
            na_position="last",
        ).reset_index(drop=True)
    exit_timestamps = pd.to_datetime(
        accepted.get("exit_time", pd.Series(dtype=str)),
        errors="coerce",
        utc=True,
    )
    evidence_rows = pd.DataFrame({
        "signal_date": exit_timestamps,
        "net_pnl_rupees": pd.to_numeric(
            accepted.get("net_pnl_rupees", pd.Series(dtype=float)),
            errors="coerce",
        ),
    })
    metrics = evidence_metrics(
        evidence_rows,
        starting_cash=ledger_config.starting_cash,
        bootstrap_samples=2_000,
        total_trials=audited_total_trials,
        performance_matrix=None,
    )
    metrics["known_minimum_total_trials"] = known_minimum_total_trials
    metrics["total_trials_complete"] = audited_total_trials is not None
    day_block_rows = evidence_rows.copy()
    day_block_rows["signal_date"] = pd.to_datetime(
        day_block_rows["signal_date"],
        errors="coerce",
        utc=True,
    ).dt.date
    ci_low, ci_high = bootstrap_expectancy_ci(
        day_block_rows,
        pnl_column="net_pnl_rupees",
        date_column="signal_date",
        samples=2_000,
    )
    metrics["expectancy_ci_low_rupees"] = ci_low
    metrics["expectancy_ci_high_rupees"] = ci_high
    metrics["independent_decisions"] = int(len(accepted))
    metrics["nonoverlapping_executed_decisions"] = int(len(accepted))
    metrics["decision_count_definition"] = (
        "accepted max-concurrency-one executions; not a claim of statistical independence"
    )
    gate_config = EvidenceGateConfig(
        min_trades=int(charter["validation"]["minimum_closed_trades"]),
        min_sessions=int(charter["validation"]["minimum_sessions"]),
        min_independent_decisions=int(charter["validation"]["minimum_independent_decisions"]),
        min_months=int(charter["validation"]["minimum_months"]),
        min_positive_month_rate_pct=float(charter["validation"]["minimum_positive_month_rate_pct"]),
        max_single_trade_concentration_pct=float(
            charter["validation"]["maximum_single_trade_concentration_pct"]
        ),
        max_drawdown_pct=float(charter["validation"]["maximum_drawdown_pct"]),
        require_dsr=True,
        min_deflated_sharpe_probability=float(
            charter["validation"]["minimum_deflated_sharpe_probability"]
        ),
        require_pbo=True,
        max_probability_backtest_overfitting=float(
            charter["validation"]["maximum_probability_backtest_overfitting"]
        ),
    )
    evidence_gate = evaluate_evidence_gate(metrics, gate_config)
    if {"gross_pnl_rupees", "total_costs_rupees"}.issubset(accepted.columns):
        stress = cost_stress_table(accepted, multipliers=(1.0, 1.5, 2.0))
    else:
        stress = pd.DataFrame(
            [
                {"cost_multiplier": multiplier, "net_pnl_rupees": 0.0, "positive": False}
                for multiplier in (1.0, 1.5, 2.0)
            ]
        )
    two_x_rows = evidence_rows.copy()
    if not accepted.empty and {"gross_pnl_rupees", "total_costs_rupees"}.issubset(accepted.columns):
        two_x_rows["net_pnl_rupees"] = (
            pd.to_numeric(accepted["gross_pnl_rupees"], errors="coerce").to_numpy()
            - 2.0 * pd.to_numeric(accepted["total_costs_rupees"], errors="coerce").to_numpy()
        )
    two_x_metrics = evidence_metrics(
        two_x_rows,
        starting_cash=ledger_config.starting_cash,
        bootstrap_samples=2_000,
        total_trials=audited_total_trials,
        performance_matrix=None,
    )
    two_x_metrics["known_minimum_total_trials"] = known_minimum_total_trials
    two_x_metrics["total_trials_complete"] = audited_total_trials is not None
    two_x_day_blocks = two_x_rows.copy()
    two_x_day_blocks["signal_date"] = pd.to_datetime(
        two_x_day_blocks["signal_date"],
        errors="coerce",
        utc=True,
    ).dt.date
    two_x_ci_low, two_x_ci_high = bootstrap_expectancy_ci(
        two_x_day_blocks,
        pnl_column="net_pnl_rupees",
        date_column="signal_date",
        samples=2_000,
    )
    two_x_metrics["expectancy_ci_low_rupees"] = two_x_ci_low
    two_x_metrics["expectancy_ci_high_rupees"] = two_x_ci_high
    ablation_summary["expectancy_rupees"] = ablation_summary.apply(
        lambda row: (
            float(row["net_pnl_rupees"]) / int(row["accepted_trades"])
            if int(row["accepted_trades"]) > 0 else 0.0
        ),
        axis=1,
    )
    required_names = set(charter["validation"]["required_baselines"])
    actual_names = set(ablation_summary["ablation"].astype(str))
    simple_names = required_names - {"kronos_signal"}
    simple = ablation_summary[ablation_summary["ablation"].isin(simple_names)]
    kronos_rows = ablation_summary[ablation_summary["ablation"] == "kronos_signal"]
    coverage_reasons: list[str] = []
    missing_names = sorted(required_names - actual_names)
    unexpected_names = sorted(actual_names - required_names)
    duplicate_names = sorted(
        ablation_summary.loc[
            ablation_summary["ablation"].duplicated(keep=False),
            "ablation",
        ].astype(str).unique()
    )
    if missing_names:
        coverage_reasons.append(f"required attribution arms missing: {', '.join(missing_names)}")
    if unexpected_names:
        coverage_reasons.append(f"unexpected attribution arms: {', '.join(unexpected_names)}")
    if duplicate_names:
        coverage_reasons.append(f"duplicate attribution arms: {', '.join(duplicate_names)}")
    if len(closed) == 0:
        coverage_reasons.append("matched attribution has no source opportunities")
    for _, row in ablation_summary.iterrows():
        name = str(row["ablation"])
        if int(row.get("source_opportunity_count", -1)) != len(closed):
            coverage_reasons.append(f"{name} source-opportunity count differs from strategy")
        if not bool(row.get("opportunity_count_matches", False)):
            coverage_reasons.append(f"{name} changed the matched opportunity set")
        if int(row.get("invalid_input_rejection_count", 0)) > 0:
            coverage_reasons.append(f"{name} has malformed counterfactual inputs")
        if (
            name not in {"matched_flat", "kronos_signal"}
            and int(row.get("active_opportunity_count", 0)) == 0
        ):
            coverage_reasons.append(f"{name} has no active directional opportunities")
    for _, row in simple.iterrows():
        if not bool(row.get("paired_uplift_available", False)):
            coverage_reasons.append(f"{row['ablation']} paired uplift is unavailable")
    baseline_available = (
        not coverage_reasons
        and len(simple) == len(simple_names)
        and len(kronos_rows) == 1
    )
    baseline_uplift: dict[str, Any] = {
        "available": baseline_available,
        "required_arms": sorted(required_names),
        "actual_arms": sorted(actual_names),
        "coverage_reasons": coverage_reasons,
    }
    if baseline_available:
        best_simple = simple.sort_values("net_pnl_rupees", ascending=False).iloc[0]
        kronos = kronos_rows.iloc[0]
        baseline_uplift.update(
            {
                "best_simple_baseline": str(best_simple["ablation"]),
                "best_simple_net_pnl_rupees": float(best_simple["net_pnl_rupees"]),
                "kronos_net_pnl_rupees": float(kronos["net_pnl_rupees"]),
                "incremental_net_pnl_rupees": float(
                    kronos["net_pnl_rupees"] - best_simple["net_pnl_rupees"]
                ),
                "best_simple_expectancy_rupees": float(best_simple["expectancy_rupees"]),
                "kronos_expectancy_rupees": float(kronos["expectancy_rupees"]),
                "incremental_expectancy_rupees": float(
                    kronos["expectancy_rupees"] - best_simple["expectancy_rupees"]
                ),
                "paired_opportunity_count": int(best_simple["paired_opportunity_count"]),
                "paired_uplift_mean_rupees": float(
                    best_simple["kronos_minus_baseline_mean_rupees"]
                ),
                "paired_uplift_ci_low_rupees": float(
                    best_simple["kronos_minus_baseline_ci_low_rupees"]
                ),
                "paired_uplift_ci_high_rupees": float(
                    best_simple["kronos_minus_baseline_ci_high_rupees"]
                ),
            }
        )

    promotion_gate = {
        "status": evidence_gate["status"],
        "reasons": list(evidence_gate["reasons"]),
        "performance_checks_deferred": evidence_gate["status"] == "INSUFFICIENT",
        "two_x_cost_expectancy_ci_low_rupees": two_x_metrics["expectancy_ci_low_rupees"],
        "baseline_uplift": baseline_uplift,
    }
    if evidence_gate["status"] == "PASS":
        unavailable = []
        failures = []
        missing_stop_sizing = int(ledger_run.summary.get("accepted_without_stop_risk_sizing", 0))
        if missing_stop_sizing:
            unavailable.append(
                f"{missing_stop_sizing} accepted trades lack stop-based 1% risk sizing"
            )
        two_x_low = float(two_x_metrics["expectancy_ci_low_rupees"])
        if not math.isfinite(two_x_low):
            unavailable.append("2x cost expectancy confidence interval is unavailable")
        elif two_x_low <= 0:
            failures.append(f"2x cost expectancy CI lower bound {two_x_low:.4f} <= 0")
        if not baseline_available:
            unavailable.append("matched simple baseline uplift is unavailable")
        else:
            if baseline_uplift["incremental_net_pnl_rupees"] <= 0:
                failures.append("Kronos net P&L does not exceed the best matched simple baseline")
            if baseline_uplift["incremental_expectancy_rupees"] <= 0:
                failures.append("Kronos expectancy does not exceed the best matched simple baseline")
            paired_ci_low = float(baseline_uplift["paired_uplift_ci_low_rupees"])
            if not math.isfinite(paired_ci_low):
                unavailable.append("paired Kronos-minus-baseline confidence interval is unavailable")
            elif paired_ci_low <= 0:
                failures.append(
                    f"paired Kronos-minus-baseline CI lower bound {paired_ci_low:.4f} <= 0"
                )
        if unavailable:
            promotion_gate["status"] = "INSUFFICIENT"
            promotion_gate["reasons"] = unavailable
        elif failures:
            promotion_gate["status"] = "FAIL"
            promotion_gate["reasons"] = failures
        else:
            promotion_gate["status"] = "PASS"
            promotion_gate["reasons"] = []
        promotion_gate["performance_checks_deferred"] = False

    output_dir.mkdir(parents=True, exist_ok=False)
    ledger_run.trades.to_csv(output_dir / "ledger_trades.csv", index=False)
    ledger_run.equity_curve.to_csv(output_dir / "equity_curve.csv", index=False)
    ledger_run.daily_returns.to_csv(output_dir / "daily_returns.csv", index=False)
    ablation_summary.to_csv(output_dir / "ablation_summary.csv", index=False)
    stress.to_csv(output_dir / "cost_stress.csv", index=False)
    atomic_write_json(output_dir / "portfolio_summary.json", ledger_run.summary)
    atomic_write_json(output_dir / "evidence_metrics.json", metrics)
    atomic_write_json(output_dir / "two_x_cost_evidence_metrics.json", two_x_metrics)
    atomic_write_json(output_dir / "baseline_uplift.json", baseline_uplift)
    atomic_write_json(
        output_dir / "evidence_gate.json",
        {
            **evidence_gate,
            "config": asdict(gate_config),
            "charge_config": asdict(charges),
            "ledger_config": {
                **asdict(ledger_config),
                "charges": asdict(charges),
            },
        },
    )
    atomic_write_json(output_dir / "promotion_gate.json", promotion_gate)
    quantitative_paths = {
        "ledger_trades": output_dir / "ledger_trades.csv",
        "equity_curve": output_dir / "equity_curve.csv",
        "daily_returns": output_dir / "daily_returns.csv",
        "portfolio_summary": output_dir / "portfolio_summary.json",
        "ablation_summary": output_dir / "ablation_summary.csv",
        "evidence_metrics": output_dir / "evidence_metrics.json",
        "evidence_gate": output_dir / "evidence_gate.json",
        "promotion_gate": output_dir / "promotion_gate.json",
        "two_x_cost_evidence_metrics": output_dir / "two_x_cost_evidence_metrics.json",
        "baseline_uplift": output_dir / "baseline_uplift.json",
        "cost_stress": output_dir / "cost_stress.csv",
    }
    quantitative_manifest = output_dir / "quantitative_manifest.json"
    atomic_write_json(
        quantitative_manifest,
        {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "strategy_run_dir": str(strategy_run_dir),
            "status": promotion_gate["status"],
            "required_attribution_arms": sorted(required_names),
            "files": {
                name: {
                    "path": path.name,
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for name, path in quantitative_paths.items()
            },
            "cross_checks": {
                "accepted_trades": int(ledger_run.summary["accepted_trades"]),
                "net_pnl_rupees": float(ledger_run.summary["net_pnl_rupees"]),
                "total_costs_rupees": float(ledger_run.summary["total_costs_rupees"]),
            },
        },
    )
    quantitative_paths["quantitative_manifest"] = quantitative_manifest
    return {
        "status": promotion_gate["status"],
        "reasons": promotion_gate["reasons"],
        "evidence_metrics": metrics,
        "promotion_gate": promotion_gate,
        "portfolio_summary": ledger_run.summary,
        "outputs": quantitative_paths,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the frozen causal stock-research pipeline. This command can never place orders."
    )
    parser.add_argument("--start-date", type=parse_date, required=True)
    parser.add_argument("--end-date", type=parse_date, required=True)
    parser.add_argument("--asset-class", choices=["cash-equity", "nfo-futures"], default="cash-equity")
    parser.add_argument("--source", choices=["yfinance", "kite"], default="yfinance")
    parser.add_argument("--model", choices=sorted(MODELS), default="kronos-small")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--slippage-bps-per-side", type=float, default=1.0)
    parser.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("--refresh-instrument-master", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    charter = load_charter()
    plan = build_plan(args, charter)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "no_network": True, "no_writes": True, "plan": plan}, indent=2))
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.run_root / f"{timestamp}_cash_research_seed{args.seed}"
    model_provenance = {"name": args.model, **MODELS[args.model]}
    bundle = RunBundle(
        run_dir,
        root=ROOT,
        argv=[sys.executable, "-m", "market_tests.strategy_pipeline", *sys.argv[1:]],
        charter=charter,
        model=model_provenance,
        runner={
            "timeout_seconds": args.timeout_seconds,
            "retries": args.retries,
            "slippage_bps_per_side": args.slippage_bps_per_side,
        },
    )
    snapshot_dir = run_dir / "snapshot"
    data_start_date = args.start_date - timedelta(days=int(charter["snapshot"]["warmup_calendar_days"]))
    strategy_run_dir: Path | None = None
    strategy_execution_attempted = False
    strategy_execution_failed = False
    strategy_execution_error = ""
    quantitative_output_dir: Path | None = None
    snapshot_manifest: dict[str, Any] = {}
    snapshot_validation: dict[str, Any] = {}

    try:
        started = time.monotonic()
        stage = bundle.start_stage("preflight")
        if args.end_date < args.start_date:
            raise ValueError("end_date must be on or after start_date")
        if args.slippage_bps_per_side < 0:
            raise ValueError("slippage_bps_per_side cannot be negative")
        if args.asset_class == "nfo-futures" or args.source == "kite":
            if args.refresh_instrument_master:
                cache_kite_instrument_master(
                    INSTRUMENT_MASTER_ROOT,
                    timeout_seconds=min(args.timeout_seconds, 60),
                    retries=args.retries,
                )
            readiness = broker_grade_readiness(INSTRUMENT_MASTER_ROOT)
            bundle.finish_stage(stage, state="partial", started_monotonic=started, details=readiness)
            reasons = [
                *readiness["reasons"],
                "broker-grade Kite candle ingestion is required for NFO validation",
                "no proxy index or yfinance data was substituted",
            ]
            bundle.finish(
                state="partial",
                decision_status="INSUFFICIENT",
                evidence_status="INSUFFICIENT",
                reasons=reasons,
                coverage={},
                metrics={},
                data_sha256="",
            )
            print(f"Run directory: {run_dir}")
            print(json.dumps(json.loads(bundle.summary_path.read_text(encoding="utf-8")), indent=2))
            return
        if args.asset_class != "cash-equity" or args.source != "yfinance":
            raise ValueError("canonical research preset requires cash-equity with yfinance screen-grade data")
        window_matches_charter = (
            args.start_date == date(2026, 7, 13) and args.end_date == date(2026, 7, 17)
        )
        preflight = {
            "window_matches_static_universe_charter": window_matches_charter,
            "research_only": True,
            "live_orders_allowed": False,
        }
        if not window_matches_charter:
            raise ValueError(
                "the frozen static universe is chartered only for 2026-07-13 through 2026-07-17; "
                "longer validation requires point-in-time membership"
            )
        bundle.finish_stage(stage, state="completed", started_monotonic=started, details=preflight)

        started = time.monotonic()
        stage = bundle.start_stage("immutable_snapshot")
        snapshot_manifest = create_yfinance_snapshot(
            snapshot_dir,
            start_date=data_start_date,
            end_date=args.end_date,
            symbols=[*charter["symbols"], charter["benchmark_symbol"]],
            interval=charter["snapshot"]["interval"],
            retries=args.retries,
            timeout_seconds=min(args.timeout_seconds, 60),
            evaluation_start_date=args.start_date,
            evaluation_end_date=args.end_date,
        )
        bundle.set_output("snapshot_manifest", snapshot_dir / "snapshot_manifest.json")
        snapshot_state = snapshot_manifest["state"]
        snapshot_validation = validate_snapshot(
            snapshot_dir,
            minimum_coverage=charter["snapshot"]["minimum_symbol_coverage"],
            minimum_common_sessions=charter["snapshot"]["minimum_common_sessions"],
            minimum_evaluation_sessions=charter["evaluation_window"]["trading_sessions"],
        )
        validated_snapshot_state = (
            "failed" if snapshot_validation["status"] == "FAIL"
            else ("partial" if snapshot_validation["status"] == "INSUFFICIENT" else snapshot_state)
        )
        bundle.finish_stage(
            stage,
            state=validated_snapshot_state,
            started_monotonic=started,
            details={
                "coverage": snapshot_manifest["coverage"],
                "data_sha256": snapshot_manifest["data_sha256"],
                "validation_status": snapshot_validation["status"],
                "validation_errors": snapshot_validation["errors"],
                "validation_warnings": snapshot_validation["warnings"],
            },
        )

        if not args.snapshot_only and snapshot_validation["status"] == "PASS":
            started = time.monotonic()
            stage = bundle.start_stage("strategy_validation")
            strategy_output_dir = run_dir / "strategy_runs"
            command = build_strategy_command(
                snapshot_dir=snapshot_dir,
                strategy_output_dir=strategy_output_dir,
                start_date=args.start_date,
                end_date=args.end_date,
                data_start_date=data_start_date,
                charter=charter,
                model=args.model,
                seed=args.seed,
            )
            strategy_execution_attempted = True
            result = run_command(
                command,
                cwd=ROOT,
                logs_dir=run_dir / "logs",
                name="strategy_validation",
                timeout_seconds=args.timeout_seconds,
                retries=args.retries,
                on_attempt_error=bundle.add_error,
            )
            strategy_run_dir = _extract_run_dir(Path(result.stdout_log))
            strategy_execution_failed = result.returncode != 0 or strategy_run_dir is None
            if result.returncode != 0:
                strategy_execution_error = f"strategy command returned {result.returncode}"
            elif strategy_run_dir is None:
                strategy_execution_error = "strategy command succeeded but emitted no run directory"
            if strategy_execution_failed and result.returncode == 0:
                bundle.add_error(
                    structured_error(
                        RuntimeError(strategy_execution_error),
                        stage="strategy_validation",
                    )
                )
            details = {
                "argv": result.argv,
                "returncode": result.returncode,
                "attempts": result.attempts,
                "command_duration_seconds": result.duration_seconds,
                "stdout_log": str(Path(result.stdout_log).relative_to(run_dir)),
                "stderr_log": str(Path(result.stderr_log).relative_to(run_dir)),
                "strategy_run_dir": (
                    str(strategy_run_dir.relative_to(run_dir))
                    if strategy_run_dir and strategy_run_dir.is_relative_to(run_dir)
                    else str(strategy_run_dir or "")
                ),
            }
            bundle.set_output("strategy_stdout_log", Path(result.stdout_log))
            bundle.set_output("strategy_stderr_log", Path(result.stderr_log))
            if strategy_run_dir and strategy_run_dir.is_relative_to(run_dir):
                strategy_manifest = strategy_run_dir / "manifest.json"
                if strategy_manifest.is_file():
                    bundle.set_output("strategy_manifest", strategy_manifest)
            bundle.finish_stage(
                stage,
                state="completed" if result.returncode == 0 and strategy_run_dir else "failed",
                started_monotonic=started,
                details=details,
            )

            if result.returncode == 0 and strategy_run_dir:
                started = time.monotonic()
                stage = bundle.start_stage("quantitative_evaluation")
                quantitative_output_dir = run_dir / "quantitative_evaluation"
                quantitative = run_quantitative_evaluation(
                    strategy_run_dir,
                    quantitative_output_dir,
                    charter=charter,
                    seed=args.seed,
                    slippage_bps_per_side=args.slippage_bps_per_side,
                )
                for name, path in quantitative["outputs"].items():
                    bundle.set_output(name, path)
                bundle.finish_stage(
                    stage,
                    state="completed",
                    started_monotonic=started,
                    details={
                        "status": quantitative["status"],
                        "reasons": quantitative["reasons"],
                        "portfolio_summary": quantitative["portfolio_summary"],
                        "evidence_metrics": quantitative["evidence_metrics"],
                    },
                )

        started = time.monotonic()
        stage = bundle.start_stage("decision")
        summary = build_run_summary(
            snapshot_dir,
            strategy_run_dir=strategy_run_dir,
            quantitative_output_dir=quantitative_output_dir,
            strategy_execution_attempted=strategy_execution_attempted,
            strategy_execution_failed=strategy_execution_failed,
            strategy_execution_error=strategy_execution_error,
            minimum_coverage=charter["snapshot"]["minimum_symbol_coverage"],
            minimum_closed_trades=charter["validation"]["minimum_closed_trades"],
            minimum_common_sessions=charter["snapshot"]["minimum_common_sessions"],
            minimum_evaluation_sessions=charter["evaluation_window"]["trading_sessions"],
        )
        bundle.finish_stage(
            stage,
            state="failed" if summary["evidence_status"] == "FAIL" else "completed",
            started_monotonic=started,
            details={
                "status": summary["status"],
                "evidence_status": summary["evidence_status"],
                "reasons": summary["reasons"],
            },
        )
        terminal_state = "failed" if summary["evidence_status"] == "FAIL" else (
            "partial"
            if snapshot_manifest.get("state") == "partial" or snapshot_validation.get("status") == "INSUFFICIENT"
            else "completed"
        )
        bundle.finish(
            state=terminal_state,
            decision_status=summary["status"],
            evidence_status=summary["evidence_status"],
            reasons=summary["reasons"],
            coverage=summary["coverage"],
            metrics=summary["metrics"],
            data_sha256=summary["data_sha256"],
        )
    except BaseException as exc:
        bundle.add_error(structured_error(exc, stage="pipeline"))
        bundle.finish(
            state="failed",
            decision_status="FAIL",
            evidence_status="FAIL",
            reasons=[f"{type(exc).__name__}: {exc}"],
            coverage=snapshot_manifest.get("coverage", {}),
            metrics={},
            data_sha256=snapshot_manifest.get("data_sha256", ""),
        )
        print(f"Run directory: {run_dir}")
        print(json.dumps(json.loads(bundle.summary_path.read_text(encoding="utf-8")), indent=2))
        raise

    print(f"Run directory: {run_dir}")
    print(f"Run summary: {bundle.summary_path}")
    print(json.dumps(json.loads(bundle.summary_path.read_text(encoding="utf-8")), indent=2))


if __name__ == "__main__":
    main()
