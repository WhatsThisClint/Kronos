from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from market_tests.kronos_market_test import IST


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class WindowMetrics:
    source_label: str
    run_id: str
    seed: int | None
    strategy_type: str
    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_rows: int
    train_closed: int
    train_win_rate_pct: float
    train_net_pnl: float
    train_direction_accuracy_pct: float
    test_rows: int
    test_closed: int
    test_win_rate_pct: float
    test_net_pnl: float
    test_direction_accuracy_pct: float
    test_filtered_correct: int
    test_traded_wrong_direction: int
    test_direction_right_but_lost: int
    test_model_missed_directional: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run rolling fixed-output diagnostics on existing trade rows; this command does not refit a strategy."
    )
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True, help="Run dirs or roots containing trade_instances.csv files.")
    parser.add_argument("--labels", nargs="*", default=[], help="Optional labels matching --run-dirs.")
    parser.add_argument("--train-days", type=int, default=15)
    parser.add_argument("--test-days", type=int, default=5)
    parser.add_argument("--step-days", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "market_runs" / "walk_forward_diagnostics")
    parser.add_argument("--title", default="Kronos Rolling Trade Diagnostics (No Refit)")
    return parser.parse_args()


def parse_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def numeric_column(df: pd.DataFrame, name: str, default: float = 0.0) -> pd.Series:
    if name not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[name], errors="coerce").fillna(default)


def discover_trade_runs(root: Path) -> list[Path]:
    root = root.resolve()
    if (root / "trade_instances.csv").exists():
        return [root]
    runs = sorted({path.parent for path in root.rglob("trade_instances.csv")})
    if not runs:
        raise FileNotFoundError(f"No trade_instances.csv found under {root}")
    return runs


def read_manifest(run_dir: Path) -> dict:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def infer_seed(run_dir: Path, manifest: dict) -> int | None:
    if manifest.get("seed") is not None:
        try:
            return int(manifest["seed"])
        except (TypeError, ValueError):
            return None
    match = re.search(r"_seed(\d+)", run_dir.name)
    return int(match.group(1)) if match else None


def normalize_trades(run_dir: Path, source_label: str) -> pd.DataFrame:
    manifest = read_manifest(run_dir)
    raw = pd.read_csv(run_dir / "trade_instances.csv")
    strategy_type = "futures" if "net_pnl_rupees" in raw.columns else "equity"
    seed = infer_seed(run_dir, manifest)

    df = raw.copy()
    df["source_label"] = source_label
    df["run_id"] = manifest.get("run_id", run_dir.name)
    df["run_dir"] = str(run_dir)
    df["seed"] = seed
    df["strategy_type"] = strategy_type
    df["signal_ts"] = pd.to_datetime(df["signal_time"], errors="coerce")
    df["signal_date"] = df["signal_ts"].dt.date
    df["signal_clock"] = df["signal_ts"].dt.strftime("%H:%M")

    if strategy_type == "futures":
        df["entity"] = df["contract"] if "contract" in df.columns else ""
        df["net_pnl"] = numeric_column(df, "net_pnl_rupees")
        df["gross_pnl"] = numeric_column(df, "gross_pnl_rupees")
        df["cost_drag"] = numeric_column(df, "costs_rupees")
    else:
        df["entity"] = df["symbol"] if "symbol" in df.columns else ""
        df["net_pnl"] = numeric_column(df, "pnl_rupees")
        df["gross_pnl"] = numeric_column(df, "gross_return_pct")
        df["cost_drag"] = df["gross_pnl"] - df["net_pnl"]

    for column in [
        "actual_move_pct",
        "predicted_move_pct",
        "prediction_error_pct",
        "expected_move_pct",
        "atr_pct",
        "vwap_distance_pct",
        "best_ma_distance_pct",
        "technical_score",
        "rsi_14",
        "macd_hist_pct",
        "rvol_20",
        "orderflow_proxy_score",
    ]:
        df[column] = numeric_column(df, column, default=float("nan"))

    if "direction_correct" in df.columns:
        df["direction_correct_bool"] = df["direction_correct"].map(parse_bool)
    else:
        df["direction_correct_bool"] = pd.Series(pd.NA, index=df.index)
    if "actual_direction" not in df.columns:
        df["actual_direction"] = ""
    if "side" not in df.columns:
        df["side"] = ""
    df["learning_category"] = df.apply(classify_learning_category, axis=1)
    return df


def classify_learning_category(row: pd.Series) -> str:
    status = str(row.get("status", ""))
    side = str(row.get("side", ""))
    actual_direction = str(row.get("actual_direction", ""))
    correct = row.get("direction_correct_bool")
    net_pnl = float(row.get("net_pnl", 0.0) or 0.0)

    if actual_direction not in {"LONG", "SHORT"}:
        return "no_directional_opportunity"
    if status == "SKIPPED" and side == "NONE":
        return "model_missed_directional_move"
    if status == "FILTERED" and correct is True:
        return "filter_blocked_correct_signal"
    if status == "FILTERED" and correct is False:
        return "filter_blocked_wrong_signal"
    if status == "CLOSED" and correct is False:
        return "traded_wrong_direction"
    if status == "CLOSED" and net_pnl <= 0:
        return "direction_right_but_trade_lost"
    if status == "CLOSED" and net_pnl > 0:
        return "winning_trade"
    return "unclassified"


def load_all_trades(run_dirs: list[Path], labels: list[str]) -> pd.DataFrame:
    if labels and len(labels) != len(run_dirs):
        raise ValueError("--labels must either be omitted or match --run-dirs count.")
    frames = []
    for index, root in enumerate(run_dirs):
        label = labels[index] if labels else root.name
        for run_dir in discover_trade_runs(root):
            frames.append(normalize_trades(run_dir, label))
    if not frames:
        raise RuntimeError("No trade rows loaded.")
    return pd.concat(frames, ignore_index=True)


def period_metrics(df: pd.DataFrame) -> dict:
    closed = df[df["status"] == "CLOSED"].copy()
    wins = int((closed["net_pnl"] > 0).sum()) if not closed.empty else 0
    direction = df["direction_correct_bool"].dropna()
    return {
        "rows": int(len(df)),
        "closed": int(len(closed)),
        "win_rate_pct": float(wins / len(closed) * 100) if not closed.empty else 0.0,
        "net_pnl": float(closed["net_pnl"].sum()) if not closed.empty else 0.0,
        "direction_accuracy_pct": float(direction.mean() * 100) if not direction.empty else 0.0,
    }


def build_walk_forward_windows(
    trades: pd.DataFrame,
    train_days: int,
    test_days: int,
    step_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice fixed historical outputs; not a walk-forward refit or independent OOS test."""
    trades = trades.copy()
    if "learning_category" not in trades.columns:
        trades["learning_category"] = trades.apply(classify_learning_category, axis=1)
    rows: list[WindowMetrics] = []
    test_frames = []
    group_keys = ["source_label", "run_id", "seed", "strategy_type"]
    for keys, group in trades.dropna(subset=["signal_date"]).groupby(group_keys, dropna=False):
        source_label, run_id, seed, strategy_type = keys
        dates = sorted(group["signal_date"].dropna().unique())
        if len(dates) < train_days + test_days:
            continue
        window_id = 0
        for split_index in range(train_days, len(dates) - test_days + 1, step_days):
            train_dates = dates[split_index - train_days : split_index]
            test_dates = dates[split_index : split_index + test_days]
            train = group[group["signal_date"].isin(train_dates)].copy()
            test = group[group["signal_date"].isin(test_dates)].copy()
            train_stats = period_metrics(train)
            test_stats = period_metrics(test)
            test_closed = test[test["status"] == "CLOSED"]
            rows.append(
                WindowMetrics(
                    source_label=str(source_label),
                    run_id=str(run_id),
                    seed=int(seed) if pd.notna(seed) else None,
                    strategy_type=str(strategy_type),
                    window_id=window_id,
                    train_start=str(train_dates[0]),
                    train_end=str(train_dates[-1]),
                    test_start=str(test_dates[0]),
                    test_end=str(test_dates[-1]),
                    train_rows=train_stats["rows"],
                    train_closed=train_stats["closed"],
                    train_win_rate_pct=train_stats["win_rate_pct"],
                    train_net_pnl=train_stats["net_pnl"],
                    train_direction_accuracy_pct=train_stats["direction_accuracy_pct"],
                    test_rows=test_stats["rows"],
                    test_closed=test_stats["closed"],
                    test_win_rate_pct=test_stats["win_rate_pct"],
                    test_net_pnl=test_stats["net_pnl"],
                    test_direction_accuracy_pct=test_stats["direction_accuracy_pct"],
                    test_filtered_correct=int((test["learning_category"] == "filter_blocked_correct_signal").sum()),
                    test_traded_wrong_direction=int((test["learning_category"] == "traded_wrong_direction").sum()),
                    test_direction_right_but_lost=int((test_closed["learning_category"] == "direction_right_but_trade_lost").sum()),
                    test_model_missed_directional=int((test["learning_category"] == "model_missed_directional_move").sum()),
                )
            )
            marked = test.copy()
            marked["window_id"] = window_id
            marked["window_test_start"] = str(test_dates[0])
            marked["window_test_end"] = str(test_dates[-1])
            test_frames.append(marked)
            window_id += 1
    windows = pd.DataFrame([asdict(row) for row in rows])
    test_rows = pd.concat(test_frames, ignore_index=True) if test_frames else pd.DataFrame()
    return windows, test_rows


def summarize_walk_forward(windows: pd.DataFrame) -> pd.DataFrame:
    if windows.empty:
        return pd.DataFrame()
    return (
        windows.groupby(["source_label", "strategy_type"])
        .agg(
            window_count=("window_id", "size"),
            test_positive_windows=("test_net_pnl", lambda values: int((values > 0).sum())),
            test_positive_rate_pct=("test_net_pnl", lambda values: float((values > 0).mean() * 100)),
            mean_test_net_pnl=("test_net_pnl", "mean"),
            median_test_net_pnl=("test_net_pnl", "median"),
            min_test_net_pnl=("test_net_pnl", "min"),
            max_test_net_pnl=("test_net_pnl", "max"),
            total_test_net_pnl=("test_net_pnl", "sum"),
            mean_test_win_rate_pct=("test_win_rate_pct", "mean"),
            mean_train_net_pnl=("train_net_pnl", "mean"),
        )
        .reset_index()
    )


def add_train_test_stability(summary: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    if summary.empty or windows.empty:
        return summary
    both = (
        windows.assign(both_positive=(windows["train_net_pnl"] > 0) & (windows["test_net_pnl"] > 0))
        .groupby(["source_label", "strategy_type"])["both_positive"]
        .mean()
        .mul(100)
        .reset_index(name="train_test_both_positive_rate_pct")
    )
    out = summary.drop(columns=["train_test_both_positive_rate_pct"], errors="ignore")
    return out.merge(both, on=["source_label", "strategy_type"], how="left").sort_values(
        ["test_positive_rate_pct", "mean_test_net_pnl"],
        ascending=False,
    )


def summarize_failures(test_rows: pd.DataFrame) -> pd.DataFrame:
    if test_rows.empty:
        return pd.DataFrame()
    return (
        test_rows.groupby(["source_label", "strategy_type", "learning_category"])
        .agg(
            rows=("learning_category", "size"),
            closed=("status", lambda values: int((values == "CLOSED").sum())),
            net_pnl=("net_pnl", "sum"),
            avg_expected_move_pct=("expected_move_pct", "mean"),
            avg_actual_move_pct=("actual_move_pct", "mean"),
            avg_prediction_error_pct=("prediction_error_pct", "mean"),
        )
        .reset_index()
        .sort_values(["source_label", "rows"], ascending=[True, False])
    )


def summarize_feature_bins(test_rows: pd.DataFrame) -> pd.DataFrame:
    closed = test_rows[test_rows["status"] == "CLOSED"].copy() if not test_rows.empty else pd.DataFrame()
    if closed.empty:
        return pd.DataFrame()
    rows = []
    features = [
        "technical_score",
        "expected_move_pct",
        "atr_pct",
        "vwap_distance_pct",
        "best_ma_distance_pct",
        "rsi_14",
        "macd_hist_pct",
        "orderflow_proxy_score",
    ]
    for feature in features:
        work = closed.dropna(subset=[feature]).copy()
        if work[feature].nunique() < 2:
            continue
        work["bin"] = pd.qcut(work[feature], q=min(4, work[feature].nunique()), duplicates="drop").astype(str)
        grouped = (
            work.groupby(["source_label", "strategy_type", "bin"], observed=True)
            .agg(
                rows=("status", "size"),
                win_rate_pct=("net_pnl", lambda values: float((values > 0).mean() * 100)),
                net_pnl=("net_pnl", "sum"),
                avg_feature=(feature, "mean"),
            )
            .reset_index()
        )
        grouped["feature"] = feature
        rows.append(grouped[["source_label", "strategy_type", "feature", "bin", "rows", "win_rate_pct", "net_pnl", "avg_feature"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def render_report(
    run_dir: Path,
    title: str,
    summary: pd.DataFrame,
    windows: pd.DataFrame,
    failures: pd.DataFrame,
    feature_bins: pd.DataFrame,
) -> None:
    fig = go.Figure()
    if not summary.empty:
        fig.add_trace(go.Bar(x=summary["source_label"], y=summary["mean_test_net_pnl"], name="Mean test net P&L"))
        fig.add_trace(go.Scatter(x=summary["source_label"], y=summary["test_positive_rate_pct"], name="Positive test windows %", yaxis="y2", mode="lines+markers"))
    fig.update_layout(
        title="Rolling Fixed-Output Performance (Diagnostic Only)",
        template="plotly_white",
        height=440,
        yaxis_title="Mean test net P&L",
        yaxis2={"title": "Positive windows %", "overlaying": "y", "side": "right", "range": [0, 100]},
    )

    def table_html(table: pd.DataFrame) -> str:
        if table.empty:
            return "<p>No rows.</p>"
        return table.to_html(index=False, classes="data", float_format=lambda value: f"{value:.3f}")

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f6f7f9; color: #1f2933; }}
    header {{ padding: 24px 32px; background: #111827; color: white; }}
    main {{ padding: 24px 32px; }}
    section {{ background: white; border: 1px solid #d7dde5; border-radius: 8px; margin-bottom: 24px; padding: 16px; overflow-x: auto; }}
    table.data {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    table.data th, table.data td {{ border: 1px solid #d7dde5; padding: 6px 8px; text-align: right; }}
    table.data th {{ background: #eef2f7; }}
    table.data td:first-child, table.data th:first-child {{ text-align: left; }}
    .note {{ color: #52606d; line-height: 1.45; }}
  </style>
</head>
<body>
  <header>
    <h1>{title}</h1>
    <p>Generated {datetime.now(IST).isoformat()}</p>
  </header>
  <main>
    <section><p class="note"><strong>DIAGNOSTIC ONLY — NO REFIT.</strong> This report slices existing simulated trade rows into rolling windows. Candidate selection, feature fitting, and model inference are not rerun inside each training window, so these results are not untouched out-of-sample evidence. Use chronological_validation.rolling_refit_evaluation with a real fit callback for genuine walk-forward validation.</p></section>
    <section>{fig.to_html(full_html=False, include_plotlyjs=False)}</section>
    <section><h2>Summary</h2>{table_html(summary)}</section>
    <section><h2>Windows</h2>{table_html(windows)}</section>
    <section><h2>Failure Categories</h2>{table_html(failures)}</section>
    <section><h2>Feature Bins</h2>{table_html(feature_bins.head(80) if not feature_bins.empty else feature_bins)}</section>
  </main>
</body>
</html>"""
    (run_dir / "walk_forward_report.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_id = f"{datetime.now(IST).strftime('%Y%m%d_%H%M%S')}_walk_forward"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    trades = load_all_trades(args.run_dirs, args.labels)
    windows, test_rows = build_walk_forward_windows(trades, args.train_days, args.test_days, args.step_days)
    if windows.empty:
        raise RuntimeError("No rolling diagnostic windows were generated. Reduce --train-days/--test-days or use a longer run.")
    summary = add_train_test_stability(summarize_walk_forward(windows), windows)
    failures = summarize_failures(test_rows)
    feature_bins = summarize_feature_bins(test_rows)

    trades.to_csv(run_dir / "walk_forward_all_rows.csv", index=False)
    windows.to_csv(run_dir / "walk_forward_windows.csv", index=False)
    summary.to_csv(run_dir / "walk_forward_summary.csv", index=False)
    failures.to_csv(run_dir / "walk_forward_failure_summary.csv", index=False)
    feature_bins.to_csv(run_dir / "walk_forward_feature_bins.csv", index=False)
    test_rows.to_csv(run_dir / "walk_forward_test_rows.csv", index=False)
    render_report(run_dir, args.title, summary, windows, failures, feature_bins)

    manifest = {
        "run_id": run_dir.name,
        "created_at": datetime.now(IST).isoformat(),
        "strategy_type": "rolling_trade_diagnostics_no_refit",
        "evidence_status": "DIAGNOSTIC_ONLY",
        "refit_per_window": False,
        "train_days": args.train_days,
        "test_days": args.test_days,
        "step_days": args.step_days,
        "run_dirs": [str(path) for path in args.run_dirs],
        "labels": args.labels,
        "outputs": {
            "summary": "walk_forward_summary.csv",
            "windows": "walk_forward_windows.csv",
            "failures": "walk_forward_failure_summary.csv",
            "feature_bins": "walk_forward_feature_bins.csv",
            "test_rows": "walk_forward_test_rows.csv",
            "report": "walk_forward_report.html",
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Run directory: {run_dir}")
    print(f"Report: {run_dir / 'walk_forward_report.html'}")
    print(summary.to_string(index=False))
    if not failures.empty:
        print(failures.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
