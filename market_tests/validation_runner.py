from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.data_snapshot import REQUIRED_COLUMNS
from market_tests.run_bundle import DECISION_STATUSES, atomic_write_json, sha256_file, sha256_json


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_snapshot(
    snapshot_dir: Path,
    *,
    minimum_coverage: float = 1.0,
    minimum_common_sessions: int = 30,
    minimum_evaluation_sessions: int = 5,
) -> dict[str, Any]:
    manifest_path = snapshot_dir / "snapshot_manifest.json"
    errors: list[str] = []
    warnings: list[str] = []
    if not manifest_path.is_file():
        return {
            "status": "FAIL",
            "errors": [f"missing snapshot manifest: {manifest_path}"],
            "warnings": [],
            "coverage": {"ratio": 0.0},
            "data_sha256": "",
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "FAIL",
            "errors": [f"invalid snapshot manifest: {type(exc).__name__}: {exc}"],
            "warnings": [],
            "coverage": {"ratio": 0.0},
            "data_sha256": "",
        }

    requested_symbols = list(manifest.get("symbols", []))
    files = manifest.get("files", {})
    file_metadata = manifest.get("file_metadata", {})
    start_date = date.fromisoformat(manifest["start_date"])
    end_date_exclusive = date.fromisoformat(manifest["end_date"]) + timedelta(days=1)
    verified_hashes: dict[str, str] = {}
    dates_by_symbol: dict[str, set[date]] = {}
    daily_counts_by_symbol: dict[str, dict[date, int]] = {}
    valid_symbols = 0

    if manifest.get("columns") != REQUIRED_COLUMNS:
        errors.append(f"snapshot columns must exactly equal {REQUIRED_COLUMNS}")
    if not requested_symbols:
        errors.append("snapshot has no requested symbols")

    for symbol in requested_symbols:
        relative = files.get(symbol)
        if not isinstance(relative, str) or not relative:
            errors.append(f"{symbol}: file mapping missing")
            continue
        path = (snapshot_dir / relative).resolve()
        if not _inside(path, snapshot_dir):
            errors.append(f"{symbol}: mapped file escapes snapshot directory")
            continue
        if not path.is_file():
            errors.append(f"{symbol}: file missing: {relative}")
            continue
        digest = sha256_file(path)
        expected_digest = file_metadata.get(symbol, {}).get("sha256")
        if not expected_digest or digest != expected_digest:
            errors.append(f"{symbol}: SHA256 mismatch")
            continue
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            errors.append(f"{symbol}: unreadable CSV: {type(exc).__name__}: {exc}")
            continue
        if list(frame.columns) != REQUIRED_COLUMNS:
            errors.append(f"{symbol}: columns differ from snapshot contract")
            continue
        timestamps = pd.to_datetime(frame["timestamps"], errors="coerce", utc=True)
        if timestamps.isna().any() or timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
            errors.append(f"{symbol}: timestamps must be valid, unique, and increasing")
            continue
        if frame.empty:
            errors.append(f"{symbol}: no rows")
            continue
        local_timestamps = timestamps.dt.tz_convert("Asia/Kolkata")
        timestamp_dates = local_timestamps.dt.date
        if timestamp_dates.min() < start_date or timestamp_dates.max() >= end_date_exclusive:
            errors.append(f"{symbol}: timestamps fall outside the declared inclusive date window")
            continue
        local_times = local_timestamps.dt.time
        outside_session = (local_times < time(9, 15)) | (local_times > time(15, 25))
        if outside_session.any():
            errors.append(f"{symbol}: {int(outside_session.sum())} bars fall outside NSE regular-session starts")
            continue
        numeric = frame[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
        if numeric[["open", "high", "low", "close"]].isna().any().any():
            errors.append(f"{symbol}: non-numeric OHLC values")
            continue
        invalid_ohlc = (
            (numeric["high"] < numeric[["open", "low", "close"]].max(axis=1))
            | (numeric["low"] > numeric[["open", "high", "close"]].min(axis=1))
            | (numeric[["open", "high", "low", "close"]] <= 0).any(axis=1)
            | (numeric["volume"] < 0)
        )
        if invalid_ohlc.any():
            errors.append(f"{symbol}: {int(invalid_ohlc.sum())} invalid OHLCV rows")
            continue
        recorded_rows = file_metadata.get(symbol, {}).get("rows")
        if recorded_rows != len(frame):
            errors.append(f"{symbol}: row-count mismatch")
            continue
        verified_hashes[symbol] = digest
        counts = pd.Series(timestamp_dates).value_counts().sort_index()
        dates_by_symbol[symbol] = set(counts.index)
        daily_counts_by_symbol[symbol] = {day: int(count) for day, count in counts.items()}
        valid_symbols += 1

    requested_count = len(requested_symbols)
    coverage_ratio = valid_symbols / requested_count if requested_count else 0.0
    recomputed_data_hash = sha256_json({symbol: verified_hashes[symbol] for symbol in sorted(verified_hashes)})
    if verified_hashes and manifest.get("data_sha256") != recomputed_data_hash:
        errors.append("aggregate data SHA256 mismatch")
    if coverage_ratio < minimum_coverage:
        warnings.append(f"coverage {coverage_ratio:.3f} is below required {minimum_coverage:.3f}")
    common_dates = (
        set.intersection(*dates_by_symbol.values())
        if dates_by_symbol and len(dates_by_symbol) == valid_symbols
        else set()
    )
    evaluation_window = manifest.get("evaluation_window") or {
        "start_date": manifest.get("start_date"),
        "end_date": manifest.get("end_date"),
    }
    evaluation_start = date.fromisoformat(evaluation_window["start_date"])
    evaluation_end = date.fromisoformat(evaluation_window["end_date"])
    evaluation_common_dates = {
        trading_date for trading_date in common_dates if evaluation_start <= trading_date <= evaluation_end
    }
    if len(common_dates) < minimum_common_sessions:
        warnings.append(f"common sessions {len(common_dates)} are below required {minimum_common_sessions}")
    if len(evaluation_common_dates) < minimum_evaluation_sessions:
        warnings.append(
            f"evaluation sessions {len(evaluation_common_dates)} are below required {minimum_evaluation_sessions}"
        )
    inconsistent_dates = []
    nonstandard_dates = []
    for trading_date in sorted(common_dates):
        counts = {
            daily_counts_by_symbol[symbol][trading_date]
            for symbol in daily_counts_by_symbol
            if trading_date in daily_counts_by_symbol[symbol]
        }
        if len(counts) != 1:
            inconsistent_dates.append(str(trading_date))
        if manifest.get("interval") == "5m" and counts != {75}:
            nonstandard_dates.append(str(trading_date))
    if inconsistent_dates:
        warnings.append(f"inconsistent per-symbol bar counts on {len(inconsistent_dates)} common sessions")
    if nonstandard_dates:
        warnings.append(f"nonstandard 5m regular-session bar count on {len(nonstandard_dates)} common sessions")

    if errors:
        status = "FAIL"
    elif warnings:
        status = "INSUFFICIENT"
    else:
        status = "PASS"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "coverage": {
            "requested_symbols": requested_count,
            "valid_symbols": valid_symbols,
            "failed_symbols": requested_count - valid_symbols,
            "ratio": coverage_ratio,
            "minimum_required": minimum_coverage,
            "common_sessions": len(common_dates),
            "minimum_common_sessions": minimum_common_sessions,
            "evaluation_sessions": len(evaluation_common_dates),
            "minimum_evaluation_sessions": minimum_evaluation_sessions,
            "inconsistent_session_count": len(inconsistent_dates),
            "nonstandard_session_count": len(nonstandard_dates),
        },
        "data_sha256": recomputed_data_hash,
        "source": manifest.get("source", ""),
        "source_grade": manifest.get("source_grade", ""),
        "broker_grade": bool(manifest.get("broker_grade", False)),
        "window": {
            "data_start_date": manifest.get("start_date"),
            "data_end_date": manifest.get("end_date"),
            "evaluation_start_date": evaluation_window.get("start_date"),
            "evaluation_end_date": evaluation_window.get("end_date"),
            "interval": manifest.get("interval"),
        },
    }


def _find_output(run_dir: Path, manifest: dict[str, Any], *names: str) -> Path | None:
    outputs = manifest.get("outputs", {})
    for name in names:
        value = outputs.get(name)
        if not isinstance(value, str) or not value:
            continue
        candidate = (run_dir / value).resolve()
        if _inside(candidate, run_dir) and candidate.is_file():
            return candidate
    for fallback in names:
        candidate = run_dir / f"{fallback}.csv"
        if candidate.is_file():
            return candidate
    return None


def validate_strategy_run(
    strategy_run_dir: Path | None,
    *,
    minimum_closed_trades: int = 20,
    execution_attempted: bool = False,
    execution_failed: bool = False,
    execution_error: str = "",
) -> dict[str, Any]:
    if execution_failed or (execution_attempted and strategy_run_dir is None):
        reason = execution_error or "strategy execution was attempted but did not produce a run directory"
        return {
            "status": "FAIL",
            "errors": [reason],
            "warnings": [],
            "metrics": {},
            "outputs": {},
        }
    if strategy_run_dir is None:
        return {
            "status": "INSUFFICIENT",
            "errors": [],
            "warnings": ["strategy was not executed"],
            "metrics": {},
            "outputs": {},
        }
    manifest_path = strategy_run_dir / "manifest.json"
    if not manifest_path.is_file():
        return {
            "status": "FAIL",
            "errors": [f"strategy manifest missing: {manifest_path}"],
            "warnings": [],
            "metrics": {},
            "outputs": {},
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "FAIL",
            "errors": [f"invalid strategy manifest: {type(exc).__name__}: {exc}"],
            "warnings": [],
            "metrics": {},
            "outputs": {},
        }

    errors: list[str] = []
    warnings: list[str] = []
    declared_outputs: dict[str, str] = {}
    for name, value in manifest.get("outputs", {}).items():
        if not isinstance(value, str) or not value:
            continue
        candidate = (strategy_run_dir / value).resolve()
        if not _inside(candidate, strategy_run_dir):
            errors.append(f"declared output escapes run directory: {name}")
        elif not candidate.is_file():
            errors.append(f"declared output missing: {name}={value}")
        else:
            declared_outputs[name] = str(candidate)

    trades_path = _find_output(strategy_run_dir, manifest, "trade_instances")
    if trades_path is None:
        errors.append("trade_instances output is missing")
        return {
            "status": "FAIL",
            "errors": errors,
            "warnings": warnings,
            "metrics": {},
            "outputs": declared_outputs,
        }

    try:
        trades = pd.read_csv(trades_path)
    except Exception as exc:
        errors.append(f"trade_instances is unreadable: {type(exc).__name__}: {exc}")
        trades = pd.DataFrame()
    closed = trades
    if "status" in trades.columns:
        closed = trades[trades["status"].astype(str).str.upper() == "CLOSED"].copy()
    pnl_column = next((name for name in ("net_pnl_rupees", "pnl_rupees", "realized_pnl_rupees") if name in closed.columns), None)
    pnl = pd.to_numeric(closed[pnl_column], errors="coerce").fillna(0.0) if pnl_column else pd.Series(dtype=float)
    cumulative = pnl.cumsum()
    drawdown = cumulative - cumulative.cummax() if not cumulative.empty else pd.Series(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    metrics = {
        "closed_trades": int(len(closed)),
        "net_pnl_rupees": float(pnl.sum()) if not pnl.empty else 0.0,
        "win_rate_pct": float((pnl > 0).mean() * 100) if not pnl.empty else 0.0,
        "max_drawdown_rupees": float(drawdown.min()) if not drawdown.empty else 0.0,
        "profit_factor": float(wins.sum() / abs(losses.sum())) if not losses.empty else None,
    }
    if len(closed) < minimum_closed_trades:
        warnings.append(f"closed trades {len(closed)} are below required {minimum_closed_trades}")
    if errors:
        status = "FAIL"
    elif len(closed) < minimum_closed_trades:
        status = "INSUFFICIENT"
    else:
        status = "PASS"
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "metrics": metrics,
        "outputs": declared_outputs,
    }


def validate_quantitative_evaluation(output_dir: Path | None) -> dict[str, Any]:
    if output_dir is None:
        return {
            "status": "INSUFFICIENT",
            "errors": [],
            "warnings": ["quantitative shared-capital evaluation was not executed"],
            "metrics": {},
            "outputs": {},
        }
    required = {
        "quantitative_manifest": output_dir / "quantitative_manifest.json",
        "portfolio_summary": output_dir / "portfolio_summary.json",
        "evidence_metrics": output_dir / "evidence_metrics.json",
        "evidence_gate": output_dir / "evidence_gate.json",
        "promotion_gate": output_dir / "promotion_gate.json",
        "two_x_cost_evidence_metrics": output_dir / "two_x_cost_evidence_metrics.json",
        "baseline_uplift": output_dir / "baseline_uplift.json",
        "ledger_trades": output_dir / "ledger_trades.csv",
        "equity_curve": output_dir / "equity_curve.csv",
        "daily_returns": output_dir / "daily_returns.csv",
        "ablation_summary": output_dir / "ablation_summary.csv",
        "cost_stress": output_dir / "cost_stress.csv",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        return {
            "status": "FAIL",
            "errors": [f"quantitative output missing: {name}" for name in missing],
            "warnings": [],
            "metrics": {},
            "outputs": {name: str(path) for name, path in required.items() if path.is_file()},
        }
    try:
        quantitative_manifest = json.loads(
            required["quantitative_manifest"].read_text(encoding="utf-8")
        )
        portfolio = json.loads(required["portfolio_summary"].read_text(encoding="utf-8"))
        evidence = json.loads(required["evidence_metrics"].read_text(encoding="utf-8"))
        evidence_gate = json.loads(required["evidence_gate"].read_text(encoding="utf-8"))
        gate = json.loads(required["promotion_gate"].read_text(encoding="utf-8"))
        two_x_evidence = json.loads(
            required["two_x_cost_evidence_metrics"].read_text(encoding="utf-8")
        )
        baseline = json.loads(required["baseline_uplift"].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "FAIL",
            "errors": [f"invalid quantitative JSON: {type(exc).__name__}: {exc}"],
            "warnings": [],
            "metrics": {},
            "outputs": {name: str(path) for name, path in required.items()},
        }
    errors: list[str] = []
    manifest_files = quantitative_manifest.get("files", {})
    for name, path in required.items():
        if name == "quantitative_manifest":
            continue
        metadata = manifest_files.get(name)
        if not isinstance(metadata, dict):
            errors.append(f"quantitative manifest has no entry for {name}")
            continue
        if metadata.get("path") != path.name:
            errors.append(f"quantitative manifest path mismatch for {name}")
        if metadata.get("sha256") != sha256_file(path):
            errors.append(f"quantitative output SHA256 mismatch: {name}")
        if metadata.get("bytes") != path.stat().st_size:
            errors.append(f"quantitative output byte-count mismatch: {name}")
    try:
        ledger = pd.read_csv(required["ledger_trades"])
        ablations = pd.read_csv(required["ablation_summary"])
    except Exception as exc:
        errors.append(f"quantitative CSV is unreadable: {type(exc).__name__}: {exc}")
        ledger = pd.DataFrame()
        ablations = pd.DataFrame()

    def finite_number(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    def expect_close(label: str, actual: Any, expected: float, tolerance: float = 1e-8) -> None:
        actual_number = finite_number(actual)
        if actual_number is None or not math.isclose(
            actual_number,
            expected,
            rel_tol=tolerance,
            abs_tol=tolerance,
        ):
            errors.append(f"{label} does not reconcile to the ledger")

    def expect_int(label: str, actual: Any, expected: int) -> None:
        actual_number = finite_number(actual)
        if (
            actual_number is None
            or not actual_number.is_integer()
            or int(actual_number) != expected
        ):
            errors.append(f"{label} does not reconcile to the ledger")

    if "ledger_status" not in ledger:
        errors.append("ledger_trades is missing ledger_status")
        accepted = pd.DataFrame()
    else:
        accepted = ledger[ledger["ledger_status"].astype(str) == "ACCEPTED"].copy()
        accepted_net = pd.to_numeric(
            accepted.get("net_pnl_rupees", pd.Series(dtype=float)),
            errors="coerce",
        )
        accepted_costs = pd.to_numeric(
            accepted.get("total_costs_rupees", pd.Series(dtype=float)),
            errors="coerce",
        )
        if accepted_net.isna().any() or accepted_costs.isna().any():
            errors.append("accepted ledger rows contain non-numeric P&L or costs")
        else:
            expected_count = int(len(accepted))
            expected_net = float(accepted_net.sum())
            expected_costs = float(accepted_costs.sum())
            expect_int(
                "portfolio accepted_trades",
                portfolio.get("accepted_trades"),
                expected_count,
            )
            expect_close("portfolio net_pnl_rupees", portfolio.get("net_pnl_rupees"), expected_net)
            expect_close(
                "portfolio total_costs_rupees",
                portfolio.get("total_costs_rupees"),
                expected_costs,
            )
            expect_int("evidence trades", evidence.get("trades"), expected_count)
            expect_close("evidence net_pnl_rupees", evidence.get("net_pnl_rupees"), expected_net)
            manifest_checks = quantitative_manifest.get("cross_checks", {})
            expect_int(
                "quantitative manifest accepted_trades",
                manifest_checks.get("accepted_trades"),
                expected_count,
            )
            expect_close(
                "quantitative manifest net_pnl_rupees",
                manifest_checks.get("net_pnl_rupees"),
                expected_net,
            )
            expect_close(
                "quantitative manifest total_costs_rupees",
                manifest_checks.get("total_costs_rupees"),
                expected_costs,
            )

    required_arms = set(quantitative_manifest.get("required_attribution_arms", []))
    if "ablation" not in ablations:
        errors.append("ablation_summary is missing ablation")
        actual_arms: set[str] = set()
    else:
        actual_arms = set(ablations["ablation"].astype(str))
        if ablations["ablation"].duplicated().any():
            errors.append("ablation_summary contains duplicate attribution arms")
    if not required_arms or actual_arms != required_arms:
        errors.append("ablation arm set does not match the quantitative manifest")
    if set(baseline.get("required_arms", [])) != required_arms:
        errors.append("baseline required arm set does not match the quantitative manifest")
    if set(baseline.get("actual_arms", [])) != actual_arms:
        errors.append("baseline actual arm set does not match ablation_summary")

    status = gate.get("status")
    if status not in {"PASS", "FAIL", "INSUFFICIENT"}:
        errors.append(f"invalid evidence gate status: {status!r}")
    if quantitative_manifest.get("status") != status:
        errors.append("quantitative manifest status differs from promotion gate")
    if evidence_gate.get("status") not in {"PASS", "FAIL", "INSUFFICIENT"}:
        errors.append(f"invalid base evidence gate status: {evidence_gate.get('status')!r}")
    if status == "PASS":
        if evidence_gate.get("status") != "PASS":
            errors.append("promotion PASS requires the base evidence gate to pass")
        if evidence.get("dsr_status") != "VALID" or evidence.get("pbo_status") != "VALID":
            errors.append("promotion PASS requires valid DSR and PBO")
        two_x_low = finite_number(two_x_evidence.get("expectancy_ci_low_rupees"))
        if two_x_low is None or two_x_low <= 0:
            errors.append("promotion PASS requires a positive finite 2x-cost expectancy CI")
        paired_low = finite_number(baseline.get("paired_uplift_ci_low_rupees"))
        if not baseline.get("available") or baseline.get("coverage_reasons"):
            errors.append("promotion PASS requires complete matched baseline coverage")
        if paired_low is None or paired_low <= 0:
            errors.append("promotion PASS requires a positive paired baseline-uplift CI")
        for name in ("incremental_net_pnl_rupees", "incremental_expectancy_rupees"):
            value = finite_number(baseline.get(name))
            if value is None or value <= 0:
                errors.append(f"promotion PASS requires positive finite {name}")
    if errors:
        return {
            "status": "FAIL",
            "errors": errors,
            "warnings": [],
            "metrics": {},
            "outputs": {name: str(path) for name, path in required.items()},
        }
    metrics = {
        **portfolio,
        **{f"evidence_{key}": value for key, value in evidence.items()},
        "closed_trades": int(portfolio.get("accepted_trades", 0)),
        "net_pnl_rupees": float(portfolio.get("net_pnl_rupees", 0.0)),
        "max_drawdown_pct": float(portfolio.get("max_drawdown_pct", 0.0)),
    }
    return {
        "status": status,
        "errors": list(gate.get("reasons", [])) if status == "FAIL" else [],
        "warnings": list(gate.get("reasons", [])) if status == "INSUFFICIENT" else [],
        "metrics": metrics,
        "outputs": {name: str(path) for name, path in required.items()},
        "gate": gate,
    }


def build_run_summary(
    snapshot_dir: Path,
    *,
    strategy_run_dir: Path | None,
    minimum_coverage: float,
    minimum_closed_trades: int,
    minimum_common_sessions: int = 30,
    minimum_evaluation_sessions: int = 5,
    quantitative_output_dir: Path | None = None,
    strategy_execution_attempted: bool = False,
    strategy_execution_failed: bool = False,
    strategy_execution_error: str = "",
) -> dict[str, Any]:
    snapshot = validate_snapshot(
        snapshot_dir,
        minimum_coverage=minimum_coverage,
        minimum_common_sessions=minimum_common_sessions,
        minimum_evaluation_sessions=minimum_evaluation_sessions,
    )
    strategy = validate_strategy_run(
        strategy_run_dir,
        minimum_closed_trades=minimum_closed_trades,
        execution_attempted=strategy_execution_attempted,
        execution_failed=strategy_execution_failed,
        execution_error=strategy_execution_error,
    )
    quantitative = validate_quantitative_evaluation(quantitative_output_dir)
    statuses = {snapshot["status"], strategy["status"], quantitative["status"]}
    if "FAIL" in statuses:
        evidence_status = "FAIL"
    elif "INSUFFICIENT" in statuses:
        evidence_status = "INSUFFICIENT"
    else:
        evidence_status = "PASS"
    if evidence_status == "FAIL":
        decision_status = "FAIL"
    elif not snapshot.get("broker_grade", False):
        decision_status = "INVALIDATED_RESEARCH_ONLY"
    else:
        decision_status = evidence_status
    assert decision_status in DECISION_STATUSES
    reasons = [
        *snapshot.get("errors", []),
        *snapshot.get("warnings", []),
        *strategy.get("errors", []),
        *strategy.get("warnings", []),
        *quantitative.get("errors", []),
        *quantitative.get("warnings", []),
    ]
    if not snapshot.get("broker_grade", False):
        reasons.append("screen-grade data cannot qualify a strategy for live deployment")
    return {
        "schema_version": 1,
        "status": decision_status,
        "evidence_status": evidence_status,
        "research_only": True,
        "live_orders_allowed": False,
        "reasons": reasons,
        "coverage": snapshot["coverage"],
        "metrics": quantitative["metrics"] or strategy["metrics"],
        "data_sha256": snapshot.get("data_sha256", ""),
        "snapshot_validation": snapshot,
        "strategy_validation": strategy,
        "quantitative_evaluation": quantitative,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate an immutable snapshot and one frozen strategy run.")
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--strategy-run-dir", type=Path)
    parser.add_argument("--strategy-execution-attempted", action="store_true")
    parser.add_argument("--strategy-execution-failed", action="store_true")
    parser.add_argument("--strategy-execution-error", default="")
    parser.add_argument("--quantitative-output-dir", type=Path)
    parser.add_argument("--minimum-coverage", type=float, default=1.0)
    parser.add_argument("--minimum-common-sessions", type=int, default=30)
    parser.add_argument("--minimum-evaluation-sessions", type=int, default=5)
    parser.add_argument("--minimum-closed-trades", type=int, default=20)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = {
        "operation": "validate_snapshot_and_strategy",
        "snapshot_dir": str(args.snapshot_dir),
        "strategy_run_dir": str(args.strategy_run_dir) if args.strategy_run_dir else "",
        "strategy_execution_attempted": args.strategy_execution_attempted,
        "strategy_execution_failed": args.strategy_execution_failed,
        "quantitative_output_dir": str(args.quantitative_output_dir) if args.quantitative_output_dir else "",
        "minimum_coverage": args.minimum_coverage,
        "minimum_common_sessions": args.minimum_common_sessions,
        "minimum_evaluation_sessions": args.minimum_evaluation_sessions,
        "minimum_closed_trades": args.minimum_closed_trades,
        "output": str(args.output) if args.output else "",
    }
    if args.dry_run:
        print(json.dumps({"dry_run": True, "no_network": True, "no_writes": True, "plan": plan}, indent=2))
        return
    summary = build_run_summary(
        args.snapshot_dir,
        strategy_run_dir=args.strategy_run_dir,
        quantitative_output_dir=args.quantitative_output_dir,
        strategy_execution_attempted=args.strategy_execution_attempted,
        strategy_execution_failed=args.strategy_execution_failed,
        strategy_execution_error=args.strategy_execution_error,
        minimum_coverage=args.minimum_coverage,
        minimum_closed_trades=args.minimum_closed_trades,
        minimum_common_sessions=args.minimum_common_sessions,
        minimum_evaluation_sessions=args.minimum_evaluation_sessions,
    )
    if args.output:
        atomic_write_json(args.output, summary)
    print(json.dumps(summary, indent=2))
    if summary["evidence_status"] == "FAIL":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
