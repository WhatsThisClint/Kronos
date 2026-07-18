from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.chronological_validation import (
    EvidenceGateConfig,
    SplitSpec,
    TrialLedger,
    chronological_split,
    evaluate_evidence_gate,
    evidence_metrics,
)


@dataclass(frozen=True)
class StabilityGateConfig:
    lookback_days: int
    min_trades: int
    min_win_rate_pct: float
    min_pnl_rupees: float
    min_avg_pnl_rupees: float


REQUIRED_COLUMNS = {
    "stability_key",
    "signal_time",
    "stability_virtual_pnl_rupees",
}


def load_virtual_signals(trades_csv: Path) -> pd.DataFrame:
    trades = pd.read_csv(trades_csv)
    missing = REQUIRED_COLUMNS - set(trades.columns)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"{trades_csv} is missing required stability columns: {missing_text}")

    signals = trades.copy()
    signals["stability_virtual_pnl_rupees"] = pd.to_numeric(signals["stability_virtual_pnl_rupees"], errors="coerce")
    signals = signals[signals["stability_key"].notna() & signals["stability_virtual_pnl_rupees"].notna()].copy()
    if signals.empty:
        raise ValueError("No stability virtual signals found. Run weekly_strategy_backtest with --use-stability-gate first.")

    signals["signal_time_ts"] = pd.to_datetime(signals["signal_time"], errors="coerce", utc=True)
    signals = signals[signals["signal_time_ts"].notna()].copy()
    if signals.empty:
        raise ValueError("No parseable signal_time values found.")

    optional_columns = [
        "signal_time",
        "exit_time",
        "symbol",
        "name",
        "interval",
        "side",
        "status",
        "reason",
        "actual_direction",
        "direction_correct",
        "expected_move_pct",
        "actual_move_pct",
        "predicted_move_pct",
        "prediction_error_pct",
        "technical_score",
        "atr_pct",
        "vwap_distance_pct",
        "best_ma_distance_pct",
        "rsi_14",
        "macd_hist_pct",
        "rvol_20",
        "orderflow_proxy_score",
    ]
    keep_columns = [column for column in optional_columns if column in signals.columns]
    signals["outcome_available_ts"] = pd.NaT
    if "exit_time" in signals:
        signals["outcome_available_ts"] = pd.to_datetime(signals["exit_time"], errors="coerce", utc=True)
    # Virtual outcomes without an exit timestamp are not safe for another same-day decision.
    fallback = signals["signal_time_ts"].dt.normalize() + pd.Timedelta(days=1)
    signals["outcome_available_ts"] = signals["outcome_available_ts"].fillna(fallback)
    return signals[
        ["stability_key", "signal_time_ts", "outcome_available_ts", "stability_virtual_pnl_rupees", *keep_columns]
    ].sort_values(
        ["stability_key", "signal_time_ts"]
    )


def evaluate_prior(prior: list[dict], config: StabilityGateConfig) -> dict:
    prior_trades = len(prior)
    prior_wins = int(sum(float(row["pnl"]) > 0 for row in prior))
    prior_pnl = float(sum(float(row["pnl"]) for row in prior))
    prior_win_rate = (prior_wins / prior_trades * 100) if prior_trades else None
    prior_avg = (prior_pnl / prior_trades) if prior_trades else None

    reasons = []
    if prior_trades < config.min_trades:
        reasons.append(f"WARMUP_{prior_trades}_OF_{config.min_trades}")
    if prior_trades and prior_win_rate is not None and prior_win_rate < config.min_win_rate_pct:
        reasons.append(f"WINRATE_{prior_win_rate:.1f}_LT_{config.min_win_rate_pct:.1f}")
    if prior_trades and prior_pnl < config.min_pnl_rupees:
        reasons.append(f"PNL_{prior_pnl:.2f}_LT_{config.min_pnl_rupees:.2f}")
    if prior_trades and prior_avg is not None and prior_avg < config.min_avg_pnl_rupees:
        reasons.append(f"AVG_{prior_avg:.2f}_LT_{config.min_avg_pnl_rupees:.2f}")

    return {
        "passed": not reasons,
        "reason": "PASS" if not reasons else "+".join(reasons),
        "prior_trades": prior_trades,
        "prior_wins": prior_wins,
        "prior_win_rate_pct": prior_win_rate,
        "prior_pnl_rupees": prior_pnl,
        "prior_avg_pnl_rupees": prior_avg,
    }


def replay_stability_gate(signals: pd.DataFrame, config: StabilityGateConfig) -> pd.DataFrame:
    rows = []
    for key, group in signals.groupby("stability_key", dropna=False):
        history: list[dict] = []
        for _, signal in group.sort_values("signal_time_ts").iterrows():
            signal_time = signal["signal_time_ts"]
            window_start = signal_time - pd.Timedelta(days=config.lookback_days) if config.lookback_days else None
            prior = [
                row
                for row in history
                if row["outcome_available_time"] <= signal_time
                and (window_start is None or row["signal_time"] >= window_start)
            ]
            gate = evaluate_prior(prior, config)
            pnl = float(signal["stability_virtual_pnl_rupees"])
            row = {
                **asdict(config),
                "stability_key": key,
                "signal_time_ts": signal_time,
                "outcome_available_ts": signal.get(
                    "outcome_available_ts",
                    signal_time.normalize() + pd.Timedelta(days=1),
                ),
                "virtual_pnl_rupees": pnl,
                "gate_passed": gate["passed"],
                "gate_reason": gate["reason"],
                "executed_pnl_rupees": pnl if gate["passed"] else 0.0,
                "blocked_pnl_rupees": 0.0 if gate["passed"] else pnl,
                "prior_trades": gate["prior_trades"],
                "prior_wins": gate["prior_wins"],
                "prior_win_rate_pct": gate["prior_win_rate_pct"],
                "prior_pnl_rupees": gate["prior_pnl_rupees"],
                "prior_avg_pnl_rupees": gate["prior_avg_pnl_rupees"],
            }
            for optional in [
                "signal_time",
                "exit_time",
                "symbol",
                "name",
                "interval",
                "side",
                "status",
                "reason",
                "actual_direction",
                "direction_correct",
                "expected_move_pct",
                "actual_move_pct",
                "predicted_move_pct",
                "prediction_error_pct",
                "technical_score",
                "atr_pct",
                "vwap_distance_pct",
                "best_ma_distance_pct",
                "rsi_14",
                "macd_hist_pct",
                "rvol_20",
                "orderflow_proxy_score",
                "_split_phase",
            ]:
                if optional in signal:
                    row[optional] = signal[optional]
            rows.append(row)
            history.append(
                {
                    "signal_time": signal_time,
                    "outcome_available_time": row["outcome_available_ts"],
                    "pnl": pnl,
                }
            )
    return pd.DataFrame(rows).sort_values(["signal_time_ts", "stability_key"]).reset_index(drop=True)


def summarize_replay(replayed: pd.DataFrame, config: StabilityGateConfig) -> dict:
    executed = replayed[replayed["gate_passed"]].copy()
    blocked = replayed[~replayed["gate_passed"]].copy()
    baseline_pnl = float(replayed["virtual_pnl_rupees"].sum())
    executed_pnl = float(executed["executed_pnl_rupees"].sum()) if not executed.empty else 0.0
    blocked_pnl = float(blocked["blocked_pnl_rupees"].sum()) if not blocked.empty else 0.0
    return {
        **asdict(config),
        "signals": int(len(replayed)),
        "executed_signals": int(len(executed)),
        "blocked_signals": int(len(blocked)),
        "pass_rate_pct": float(len(executed) / len(replayed) * 100) if len(replayed) else 0.0,
        "baseline_virtual_pnl_rupees": baseline_pnl,
        "executed_pnl_rupees": executed_pnl,
        "blocked_pnl_rupees": blocked_pnl,
        "improvement_vs_no_gate_rupees": executed_pnl - baseline_pnl,
        "executed_win_rate_pct": float((executed["virtual_pnl_rupees"] > 0).sum() / len(executed) * 100) if len(executed) else None,
        "executed_avg_pnl_rupees": float(executed["virtual_pnl_rupees"].mean()) if len(executed) else None,
        "blocked_win_rate_pct": float((blocked["virtual_pnl_rupees"] > 0).sum() / len(blocked) * 100) if len(blocked) else None,
        "blocked_avg_pnl_rupees": float(blocked["virtual_pnl_rupees"].mean()) if len(blocked) else None,
    }


def summarize_replay_by_interval(replayed: pd.DataFrame, config: StabilityGateConfig) -> pd.DataFrame:
    if "interval" not in replayed.columns:
        return pd.DataFrame()
    rows = []
    for interval, group in replayed.groupby("interval", dropna=False):
        summary = summarize_replay(group, config)
        summary["interval"] = interval
        rows.append(summary)
    return pd.DataFrame(rows)


def materialize_replay_trade_instances(replayed: pd.DataFrame) -> pd.DataFrame:
    out = replayed.copy()
    if "status" in out.columns:
        out["source_status"] = out["status"]
    if "reason" in out.columns:
        out["source_reason"] = out["reason"]
    out["status"] = out["gate_passed"].map(lambda passed: "CLOSED" if bool(passed) else "FILTERED")
    out["reason"] = out["gate_reason"].map(lambda reason: "STABILITY_PASS" if reason == "PASS" else f"STABILITY_{reason}")
    out["pnl_rupees"] = out["executed_pnl_rupees"]
    out["stability_virtual_pnl_rupees"] = out["virtual_pnl_rupees"]
    if "signal_time" not in out.columns:
        out["signal_time"] = out["signal_time_ts"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
    return out


def materialize_no_gate_trade_instances(signals: pd.DataFrame) -> pd.DataFrame:
    out = signals.copy()
    if "status" in out.columns:
        out["source_status"] = out["status"]
    if "reason" in out.columns:
        out["source_reason"] = out["reason"]
    out["status"] = "CLOSED"
    out["reason"] = "NO_STABILITY_GATE"
    out["pnl_rupees"] = out["stability_virtual_pnl_rupees"].astype(float)
    if "signal_time" not in out.columns:
        out["signal_time"] = out["signal_time_ts"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
    return out


def build_configs(args: argparse.Namespace) -> list[StabilityGateConfig]:
    configs = []
    for lookback_days in args.lookback_days:
        for min_trades in args.min_trades:
            for min_win_rate_pct in args.min_win_rate_pct:
                for min_pnl_rupees in args.min_pnl_rupees:
                    for min_avg_pnl_rupees in args.min_avg_pnl_rupees:
                        configs.append(
                            StabilityGateConfig(
                                lookback_days=int(lookback_days),
                                min_trades=int(min_trades),
                                min_win_rate_pct=float(min_win_rate_pct),
                                min_pnl_rupees=float(min_pnl_rupees),
                                min_avg_pnl_rupees=float(min_avg_pnl_rupees),
                            )
                        )
    return configs


def run_sweep(
    trades_csv: Path,
    output_dir: Path,
    configs: list[StabilityGateConfig],
    *,
    validation_days: int = 6,
    test_days: int = 5,
    min_train_days: int = 12,
    purge_days: int = 1,
    min_train_signals: int = 1,
    min_validation_signals: int = 1,
    starting_cash: float = 10_000.0,
) -> dict[str, Path]:
    signals = load_virtual_signals(trades_csv)
    split = chronological_split(
        signals,
        SplitSpec(
            validation_days=validation_days,
            test_days=test_days,
            min_train_days=min_train_days,
            purge_days=purge_days,
            date_column="signal_time_ts",
            start_column="signal_time_ts",
            end_column="outcome_available_ts",
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trial_ledger = TrialLedger(output_dir / "stability_gate_trial_ledger.jsonl")
    summary_rows = []
    validation_dates = sorted(pd.to_datetime(split.validation["signal_time_ts"], utc=True).dt.date.unique())
    validation_performance = []
    train_validation = pd.concat(
        [
            split.train.assign(_split_phase="train"),
            split.validation.assign(_split_phase="validation"),
        ],
        ignore_index=True,
    )
    for config in configs:
        replayed = replay_stability_gate(train_validation, config)
        train_summary = summarize_replay(replayed[replayed["_split_phase"] == "train"], config)
        validation_summary = summarize_replay(replayed[replayed["_split_phase"] == "validation"], config)
        validation_rows = replayed[replayed["_split_phase"] == "validation"].copy()
        validation_rows["signal_date"] = pd.to_datetime(
            validation_rows["signal_time_ts"], errors="coerce", utc=True
        ).dt.date
        validation_performance.append(
            validation_rows.groupby("signal_date")["executed_pnl_rupees"]
            .sum()
            .reindex(validation_dates, fill_value=0.0)
            .to_numpy(dtype=float)
        )
        eligible = (
            train_summary["executed_signals"] >= min_train_signals
            and validation_summary["executed_signals"] >= min_validation_signals
        )
        row = {
            **asdict(config),
            "train_eligible": eligible,
            **{f"train_{key}": value for key, value in train_summary.items() if key not in asdict(config)},
            **{f"validation_{key}": value for key, value in validation_summary.items() if key not in asdict(config)},
        }
        summary_rows.append(row)
        trial_ledger.record(phase="train", config=asdict(config), metrics=train_summary)
        trial_ledger.record(phase="validation", config=asdict(config), metrics=validation_summary)

    summary = pd.DataFrame(summary_rows)
    eligible = summary[summary["train_eligible"]]
    if eligible.empty:
        raise RuntimeError("No stability configuration met train/validation signal minimums.")
    selected_index = eligible["validation_executed_pnl_rupees"].astype(float).idxmax()
    summary["selected"] = summary.index == selected_index
    summary = summary.sort_values(
        ["train_eligible", "validation_executed_pnl_rupees", "validation_executed_signals"],
        ascending=[False, False, False],
    )
    selected_row = summary[summary["selected"]].iloc[0]
    best_config = StabilityGateConfig(
        lookback_days=int(selected_row["lookback_days"]),
        min_trades=int(selected_row["min_trades"]),
        min_win_rate_pct=float(selected_row["min_win_rate_pct"]),
        min_pnl_rupees=float(selected_row["min_pnl_rupees"]),
        min_avg_pnl_rupees=float(selected_row["min_avg_pnl_rupees"]),
    )
    all_phases = pd.concat(
        [
            split.train.assign(_split_phase="train"),
            split.validation.assign(_split_phase="validation"),
            split.test.assign(_split_phase="test"),
        ],
        ignore_index=True,
    )
    best_replayed = replay_stability_gate(all_phases, best_config)
    test_replayed = best_replayed[best_replayed["_split_phase"] == "test"]
    test_summary = summarize_replay(test_replayed, best_config)
    test_evidence_rows = test_replayed[test_replayed["gate_passed"]].copy()
    test_evidence_rows["signal_date"] = pd.to_datetime(
        test_evidence_rows["signal_time_ts"], errors="coerce", utc=True
    )
    test_evidence_rows["net_pnl_rupees"] = test_evidence_rows["executed_pnl_rupees"]
    test_evidence = evidence_metrics(
        test_evidence_rows,
        pnl_column="net_pnl_rupees",
        date_column="signal_date",
        starting_cash=starting_cash,
        bootstrap_samples=500,
        total_trials=len(configs),
        performance_matrix=pd.DataFrame(validation_performance).T if validation_performance else None,
    )
    test_gate = evaluate_evidence_gate(
        test_evidence,
        EvidenceGateConfig(require_dsr=True, require_pbo=True),
    )
    test_summary.update({f"evidence_{key}": value for key, value in test_evidence.items()})
    test_summary["evidence_status"] = test_gate["status"]
    test_summary["evidence_reasons"] = "; ".join(test_gate["reasons"])
    trial_ledger.record(phase="test", config=asdict(best_config), metrics=test_summary, selected=True)
    for key, value in test_summary.items():
        if key in asdict(best_config):
            continue
        summary[f"test_{key}"] = None
        summary.loc[summary["selected"], f"test_{key}"] = value

    paths = {
        "summary": output_dir / "stability_gate_sweep.csv",
        "best": output_dir / "stability_gate_sweep_best.csv",
        "trial_ledger": output_dir / "stability_gate_trial_ledger.jsonl",
    }
    money_columns = [column for column in summary.columns if column.endswith("_rupees")]
    summary[money_columns] = summary[money_columns].round(4)
    summary.to_csv(paths["summary"], index=False)
    summary[summary["selected"]].to_csv(paths["best"], index=False)

    best_replay = materialize_replay_trade_instances(best_replayed)
    paths["best_replay"] = output_dir / "stability_gate_best_replay_trade_instances.csv"
    best_replay.to_csv(paths["best_replay"], index=False)
    replay_run_dir = output_dir / "best_replay_run"
    replay_run_dir.mkdir(parents=True, exist_ok=True)
    best_replay.to_csv(replay_run_dir / "trade_instances.csv", index=False)
    (replay_run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": replay_run_dir.name,
                "created_at": datetime.now().isoformat(),
                "source_trades_csv": str(trades_csv),
                "source_kind": "stability_gate_replay",
                "best_stability_gate_config": asdict(best_config),
                "split_boundaries": split.boundaries,
                "test_policy": "evaluated_once_after_validation_selection",
                "outputs": {"trade_instances": "trade_instances.csv"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    paths["best_replay_run"] = replay_run_dir

    no_gate_run_dir = output_dir / "no_gate_virtual_run"
    no_gate_run_dir.mkdir(parents=True, exist_ok=True)
    materialize_no_gate_trade_instances(signals).to_csv(no_gate_run_dir / "trade_instances.csv", index=False)
    (no_gate_run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": no_gate_run_dir.name,
                "created_at": datetime.now().isoformat(),
                "source_trades_csv": str(trades_csv),
                "source_kind": "stability_gate_no_gate_virtual_replay",
                "outputs": {"trade_instances": "trade_instances.csv"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    paths["no_gate_virtual_run"] = no_gate_run_dir

    by_interval = summarize_replay_by_interval(test_replayed, best_config)
    if not by_interval.empty:
        by_interval = by_interval.sort_values(
            ["executed_pnl_rupees", "interval"],
            ascending=[False, True],
        )
        money_columns = [column for column in by_interval.columns if column.endswith("_rupees")]
        by_interval[money_columns] = by_interval[money_columns].round(4)
        paths["by_interval"] = output_dir / "stability_gate_sweep_by_interval.csv"
        by_interval.to_csv(paths["by_interval"], index=False)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay stability-gate thresholds from a virtual-signal trade_instances.csv.")
    parser.add_argument("--trades-csv", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lookback-days", nargs="+", type=int, default=[7, 15, 30])
    parser.add_argument("--min-trades", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--min-win-rate-pct", nargs="+", type=float, default=[0.0, 40.0, 45.0, 50.0, 55.0])
    parser.add_argument("--min-pnl-rupees", nargs="+", type=float, default=[-25.0, 0.0, 10.0])
    parser.add_argument("--min-avg-pnl-rupees", nargs="+", type=float, default=[-5.0, 0.0, 1.0])
    parser.add_argument("--validation-days", type=int, default=6)
    parser.add_argument("--test-days", type=int, default=5)
    parser.add_argument("--min-train-days", type=int, default=12)
    parser.add_argument("--purge-days", type=int, default=1)
    parser.add_argument("--min-train-signals", type=int, default=1)
    parser.add_argument("--min-validation-signals", type=int, default=1)
    parser.add_argument("--starting-cash", type=float, default=10_000.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_id = f"{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}_stability_gate_validation"
    output_dir = args.output_dir or ROOT / "market_runs" / "stability_gate_validation" / run_id
    paths = run_sweep(
        args.trades_csv,
        output_dir,
        build_configs(args),
        validation_days=args.validation_days,
        test_days=args.test_days,
        min_train_days=args.min_train_days,
        purge_days=args.purge_days,
        min_train_signals=args.min_train_signals,
        min_validation_signals=args.min_validation_signals,
        starting_cash=args.starting_cash,
    )
    print("Stability gate sweep written:")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
