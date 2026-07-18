from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from market_tests.kronos_market_test import IST


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create diagnostics that explain what the strategy learned or missed.")
    parser.add_argument("--validation-run-dir", type=Path, required=True)
    return parser.parse_args()


def load_child_runs(validation_run_dir: Path) -> list[tuple[str, Path]]:
    manifest_path = validation_run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing validation manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = []
    for strategy, key in [("equity", "equity_run_dir"), ("futures", "futures_run_dir")]:
        value = manifest.get(key)
        if value:
            path = Path(value)
            if not path.is_absolute():
                path = validation_run_dir.parents[2] / path
            runs.append((strategy, path))
    return runs


def load_trades(strategy: str, run_dir: Path) -> pd.DataFrame:
    trades_path = run_dir / "trade_instances.csv"
    if not trades_path.exists():
        raise FileNotFoundError(f"Missing trade instances: {trades_path}")
    df = pd.read_csv(trades_path)
    df["strategy"] = strategy
    df["run_dir"] = str(run_dir)
    if strategy == "equity":
        df["entity"] = df.get("symbol", "")
        df["net_pnl"] = pd.to_numeric(df.get("pnl_rupees", 0), errors="coerce")
        df["gross_pnl"] = pd.to_numeric(df.get("gross_return_pct", 0), errors="coerce") * 10
        df["cost_drag"] = df["gross_pnl"] - df["net_pnl"]
    else:
        df["entity"] = df.get("contract", "")
        df["net_pnl"] = pd.to_numeric(df.get("net_pnl_rupees", 0), errors="coerce")
        df["gross_pnl"] = pd.to_numeric(df.get("gross_pnl_rupees", 0), errors="coerce")
        df["cost_drag"] = pd.to_numeric(df.get("costs_rupees", 0), errors="coerce")

    df["net_pnl"] = df["net_pnl"].fillna(0.0)
    df["gross_pnl"] = df["gross_pnl"].fillna(0.0)
    df["cost_drag"] = df["cost_drag"].fillna(0.0)
    df["actual_move_pct"] = pd.to_numeric(df.get("actual_move_pct"), errors="coerce")
    df["predicted_move_pct"] = pd.to_numeric(df.get("predicted_move_pct"), errors="coerce")
    df["prediction_error_pct"] = pd.to_numeric(df.get("prediction_error_pct"), errors="coerce")
    df["expected_move_pct"] = pd.to_numeric(df.get("expected_move_pct"), errors="coerce")
    df["atr_pct"] = pd.to_numeric(df.get("atr_pct"), errors="coerce")
    df["vwap_distance_pct"] = pd.to_numeric(df.get("vwap_distance_pct"), errors="coerce")
    df["best_ma_distance_pct"] = pd.to_numeric(df.get("best_ma_distance_pct"), errors="coerce")
    df["direction_correct_bool"] = df.get("direction_correct").map(parse_bool) if "direction_correct" in df.columns else pd.NA
    signal_ts = pd.to_datetime(df["signal_time"], errors="coerce")
    df["signal_clock"] = signal_ts.dt.strftime("%H:%M")
    df["weekday"] = signal_ts.dt.day_name()
    return df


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


def summarize_strategy(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for strategy, group in df.groupby("strategy"):
        closed = group[group["status"] == "CLOSED"]
        directional = group[group["actual_direction"].isin(["LONG", "SHORT"])] if "actual_direction" in group else group.iloc[0:0]
        rows.append(
            {
                "strategy": strategy,
                "rows": int(len(group)),
                "closed": int(len(closed)),
                "filtered": int((group["status"] == "FILTERED").sum()),
                "skipped": int((group["status"] == "SKIPPED").sum()),
                "closed_win_rate_pct": float((closed["net_pnl"] > 0).mean() * 100) if not closed.empty else 0.0,
                "direction_accuracy_all_pct": float(group["direction_correct_bool"].dropna().mean() * 100) if group["direction_correct_bool"].notna().any() else 0.0,
                "directional_opportunity_rows": int(len(directional)),
                "gross_pnl": float(closed["gross_pnl"].sum()),
                "cost_drag": float(closed["cost_drag"].sum()),
                "net_pnl": float(closed["net_pnl"].sum()),
                "mean_abs_prediction_error_pct": float(group["prediction_error_pct"].abs().mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    closed = df[df["status"] == "CLOSED"].copy()
    if closed.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in closed.groupby(["strategy", "entity", "interval"]):
        strategy, entity, interval = keys
        rows.append(
            {
                "strategy": strategy,
                "entity": entity,
                "interval": interval,
                "closed": int(len(group)),
                "win_rate_pct": float((group["net_pnl"] > 0).mean() * 100),
                "gross_pnl": float(group["gross_pnl"].sum()),
                "cost_drag": float(group["cost_drag"].sum()),
                "net_pnl": float(group["net_pnl"].sum()),
                "direction_accuracy_pct": float(group["direction_correct_bool"].dropna().mean() * 100) if group["direction_correct_bool"].notna().any() else 0.0,
                "mean_abs_prediction_error_pct": float(group["prediction_error_pct"].abs().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("net_pnl", ascending=False)


def summarize_missed(df: pd.DataFrame) -> pd.DataFrame:
    directional = df[df["actual_direction"].isin(["LONG", "SHORT"])].copy()
    if directional.empty:
        return pd.DataFrame()

    conditions = []
    for _, row in directional.iterrows():
        status = row["status"]
        side = row.get("side", "NONE")
        correct = row.get("direction_correct_bool")
        if status == "SKIPPED" and side == "NONE":
            category = "model_missed_directional_move"
        elif status == "FILTERED" and correct is True:
            category = "filter_blocked_correct_signal"
        elif status == "FILTERED" and correct is False:
            category = "filter_blocked_wrong_signal"
        elif status == "CLOSED" and correct is False:
            category = "traded_wrong_direction"
        elif status == "CLOSED" and row.get("net_pnl", 0) <= 0:
            category = "direction_right_but_trade_lost"
        else:
            category = "captured_or_flat"
        conditions.append(category)
    directional["learning_category"] = conditions

    summary = (
        directional.groupby(["strategy", "learning_category"])
        .agg(
            rows=("status", "size"),
            avg_actual_move_pct=("actual_move_pct", "mean"),
            avg_expected_move_pct=("expected_move_pct", "mean"),
            avg_prediction_error_pct=("prediction_error_pct", "mean"),
            net_pnl=("net_pnl", "sum"),
        )
        .reset_index()
        .sort_values(["strategy", "rows"], ascending=[True, False])
    )
    return summary, directional


def summarize_time(df: pd.DataFrame) -> pd.DataFrame:
    closed = df[df["status"] == "CLOSED"].copy()
    if closed.empty:
        return pd.DataFrame()
    return (
        closed.groupby(["strategy", "signal_clock"])
        .agg(
            closed=("status", "size"),
            win_rate_pct=("net_pnl", lambda values: (values > 0).mean() * 100),
            net_pnl=("net_pnl", "sum"),
            direction_accuracy_pct=("direction_correct_bool", lambda values: values.dropna().mean() * 100 if values.notna().any() else 0.0),
            mean_abs_prediction_error_pct=("prediction_error_pct", lambda values: values.abs().mean()),
        )
        .reset_index()
        .sort_values(["strategy", "net_pnl"], ascending=[True, False])
    )


def summarize_feature_bins(df: pd.DataFrame) -> pd.DataFrame:
    closed = df[df["status"] == "CLOSED"].copy()
    if closed.empty:
        return pd.DataFrame()
    rows = []
    for feature in ["expected_move_pct", "atr_pct", "vwap_distance_pct", "best_ma_distance_pct"]:
        if feature not in closed or closed[feature].dropna().nunique() < 2:
            continue
        work = closed.dropna(subset=[feature]).copy()
        work[f"{feature}_bin"] = pd.qcut(work[feature], q=min(4, work[feature].nunique()), duplicates="drop")
        grouped = (
            work.groupby(["strategy", f"{feature}_bin"], observed=True)
            .agg(
                rows=("status", "size"),
                win_rate_pct=("net_pnl", lambda values: (values > 0).mean() * 100),
                net_pnl=("net_pnl", "sum"),
                avg_feature=(feature, "mean"),
            )
            .reset_index()
        )
        grouped["feature"] = feature
        grouped["bin"] = grouped[f"{feature}_bin"].astype(str)
        rows.append(grouped[["strategy", "feature", "bin", "rows", "win_rate_pct", "net_pnl", "avg_feature"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def render_report(run_dir: Path, tables: dict[str, pd.DataFrame]) -> None:
    overview = tables["overview"]
    fig = go.Figure()
    if not overview.empty:
        fig.add_trace(go.Bar(x=overview["strategy"], y=overview["net_pnl"], name="Net P&L"))
        fig.add_trace(go.Bar(x=overview["strategy"], y=overview["cost_drag"] * -1, name="Cost drag"))
        fig.add_hline(y=0, line_dash="dash", line_color="#666")
    fig.update_layout(title="Learning Diagnostics: P&L And Cost Drag", template="plotly_white", barmode="relative", height=420)

    def html_table(name: str) -> str:
        table = tables.get(name, pd.DataFrame())
        if table.empty:
            return "<p>No rows.</p>"
        return table.to_html(index=False, classes="data", float_format=lambda value: f"{value:.3f}")

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kronos Learning Diagnostics</title>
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
    <h1>Kronos Learning Diagnostics</h1>
    <p>Generated {datetime.now(IST).isoformat()}</p>
  </header>
  <main>
    <section><p class="note">This report explains what failed: wrong direction, filtered correct signals, skipped directional moves, thin edge after costs, weak symbols/contracts, and time-of-day behavior.</p></section>
    <section>{fig.to_html(full_html=False, include_plotlyjs=False)}</section>
    <section><h2>Overview</h2>{html_table("overview")}</section>
    <section><h2>Entity And Interval</h2>{html_table("dimension")}</section>
    <section><h2>Learning Categories</h2>{html_table("missed_summary")}</section>
    <section><h2>Time Of Day</h2>{html_table("time")}</section>
    <section><h2>Feature Bins</h2>{html_table("feature_bins")}</section>
  </main>
</body>
</html>"""
    (run_dir / "learning_report.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    validation_run_dir = args.validation_run_dir.resolve()
    runs = load_child_runs(validation_run_dir)
    frames = [load_trades(strategy, run_dir) for strategy, run_dir in runs]
    trades = pd.concat(frames, ignore_index=True)

    overview = summarize_strategy(trades)
    dimension = summarize_dimensions(trades)
    missed_summary, missed_rows = summarize_missed(trades)
    time = summarize_time(trades)
    feature_bins = summarize_feature_bins(trades)

    outputs = {
        "overview": overview,
        "dimension": dimension,
        "missed_summary": missed_summary,
        "time": time,
        "feature_bins": feature_bins,
    }
    for name, table in outputs.items():
        table.to_csv(validation_run_dir / f"learning_{name}.csv", index=False)
    missed_rows.to_csv(validation_run_dir / "learning_missed_rows.csv", index=False)
    trades.to_csv(validation_run_dir / "learning_all_rows.csv", index=False)
    render_report(validation_run_dir, outputs)
    manifest_path = validation_run_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("outputs", {})
        manifest["outputs"]["learning_report"] = "learning_report.html"
        manifest["outputs"]["learning_summary"] = "learning_overview.csv"
        manifest["outputs"]["learning_missed_rows"] = "learning_missed_rows.csv"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Learning report: {validation_run_dir / 'learning_report.html'}")
    print(overview.to_string(index=False))
    if not missed_summary.empty:
        print(missed_summary.to_string(index=False))


if __name__ == "__main__":
    main()
