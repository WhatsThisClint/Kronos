from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from itertools import product
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from market_tests.chronological_validation import (
    EvidenceGateConfig,
    SplitSpec,
    TrialLedger,
    chronological_split,
    evaluate_evidence_gate,
    evidence_metrics,
    select_on_validation_then_test_once,
)
from market_tests.execution_accounting import IndianChargeConfig, calculate_round_trip_costs

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select futures filters on validation, then open the untouched chronological test once."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Run directory containing trade_instances.csv.")
    parser.add_argument("--output-dir", type=Path, help="New validation run directory; source run is never modified.")
    parser.add_argument("--validation-days", type=int, default=10)
    parser.add_argument("--test-days", "--holdout-days", dest="test_days", type=int, default=10)
    parser.add_argument("--min-train-days", type=int, default=20)
    parser.add_argument("--purge-days", type=int, default=1)
    parser.add_argument("--min-train-trades", type=int, default=4)
    parser.add_argument("--min-validation-trades", "--min-test-trades", dest="min_validation_trades", type=int, default=1)
    parser.add_argument("--starting-cash", type=float, default=300000.0)
    parser.add_argument("--stt-sell-bps", type=float, default=5.0)
    parser.add_argument("--stamp-buy-bps", type=float, default=0.2)
    parser.add_argument("--exchange-bps", type=float, default=0.173)
    parser.add_argument("--brokerage-bps", type=float, default=3.0)
    parser.add_argument("--brokerage-cap-per-order", type=float, default=20.0)
    parser.add_argument("--sebi-bps", type=float, default=0.01)
    parser.add_argument("--gst-pct", type=float, default=18.0)
    parser.add_argument("--slippage-bps-per-side", type=float, default=1.0)
    parser.add_argument("--tick-size", type=float, default=0.05)
    parser.add_argument("--output-name", default="tuning_sweep")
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


def prepare_trades(
    run_dir: Path,
    charges: IndianChargeConfig | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(run_dir / "trade_instances.csv")
    df = df[df["status"] == "CLOSED"].copy()
    if df.empty:
        raise RuntimeError("No closed trades to sweep.")
    df["signal_ts"] = pd.to_datetime(df["signal_time"], errors="coerce")
    df["signal_date"] = df["signal_ts"].dt.date
    df["signal_clock"] = df["signal_ts"].dt.strftime("%H:%M")
    df["expected_move_pct"] = pd.to_numeric(df["expected_move_pct"], errors="coerce")
    df["net_pnl_rupees"] = pd.to_numeric(df["net_pnl_rupees"], errors="coerce").fillna(0.0)
    df["return_on_cash_pct"] = pd.to_numeric(df.get("return_on_cash_pct"), errors="coerce").fillna(0.0)
    df["vwap_aligned_bool"] = df["vwap_aligned"].map(parse_bool) if "vwap_aligned" in df else None
    df["best_ma_distance_pct"] = pd.to_numeric(df.get("best_ma_distance_pct"), errors="coerce")
    if "side" not in df:
        df["side"] = ""
    df["best_ma_inferred_aligned"] = (
        ((df["side"] == "LONG") & (df["best_ma_distance_pct"] >= 0))
        | ((df["side"] == "SHORT") & (df["best_ma_distance_pct"] <= 0))
    )
    charge_model = charges or IndianChargeConfig.futures(slippage_bps_per_side=1.0)
    recalculated = []
    for _, row in df.iterrows():
        quantity = int(float(row.get("lots", 0) or 0) * float(row.get("lot_size", 1) or 1))
        recalculated.append(
            calculate_round_trip_costs(
                side=str(row["side"]),
                quantity=quantity,
                entry_price=float(row["entry_price"]),
                exit_price=float(row["exit_price"]),
                config=charge_model,
            )
        )
    df["gross_pnl_rupees"] = [row["gross_pnl_rupees"] for row in recalculated]
    df["costs_rupees"] = [row["total_costs_rupees"] for row in recalculated]
    df["net_pnl_rupees"] = [row["net_pnl_rupees"] for row in recalculated]
    df["accounting_model"] = f"india_{charge_model.effective_from}_{charge_model.instrument_type}"
    df = df.sort_values("signal_ts").reset_index(drop=True)
    return df


def apply_config(
    df: pd.DataFrame,
    min_edge_pct: float,
    signal_scope: str,
    best_ma_mode: str,
    vwap_mode: str,
    side_scope: str,
    max_expected_move_pct: float | None,
) -> pd.DataFrame:
    out = df[df["expected_move_pct"] >= min_edge_pct].copy()
    if max_expected_move_pct is not None:
        out = out[out["expected_move_pct"] <= max_expected_move_pct]
    if signal_scope != "all":
        out = out[out["signal_clock"] == signal_scope]
    if side_scope != "all":
        out = out[out["side"] == side_scope]
    if best_ma_mode == "aligned":
        out = out[out["best_ma_inferred_aligned"]]
    elif best_ma_mode == "not_extended":
        out = out[out["best_ma_distance_pct"].abs() <= 0.75]
    if vwap_mode == "aligned":
        out = out[out["vwap_aligned_bool"] == True]
    elif vwap_mode == "near":
        out = out[pd.to_numeric(out.get("vwap_distance_pct"), errors="coerce").abs() <= 0.75]
    return out


def metrics(df: pd.DataFrame, starting_cash: float) -> dict:
    if df.empty:
        return {"trades": 0, "win_rate_pct": 0.0, "net_pnl": 0.0, "return_on_cash_pct": 0.0}
    net = float(df["net_pnl_rupees"].sum())
    return {
        "trades": int(len(df)),
        "win_rate_pct": float((df["net_pnl_rupees"] > 0).mean() * 100),
        "net_pnl": net,
        "return_on_cash_pct": (net / starting_cash) * 100 if starting_cash else 0.0,
    }


def build_grid() -> list[dict]:
    grid = product(
        [0.05, 0.10, 0.15, 0.20, 0.25],
        ["all", "10:30", "13:30"],
        ["none", "aligned", "not_extended"],
        ["none", "aligned", "near"],
        ["all", "LONG", "SHORT"],
        [None, 0.25, 0.35, 0.50],
    )
    return [
        {
            "min_edge_pct": min_edge,
            "signal_scope": signal_scope,
            "best_ma_mode": best_ma_mode,
            "vwap_mode": vwap_mode,
            "side_scope": side_scope,
            "max_expected_move_pct": max_expected,
        }
        for min_edge, signal_scope, best_ma_mode, vwap_mode, side_scope, max_expected in grid
    ]


def run_sweep(
    df: pd.DataFrame,
    args: argparse.Namespace,
    trial_ledger: TrialLedger | None = None,
) -> tuple[pd.DataFrame, dict, dict]:
    split = chronological_split(
        df,
        SplitSpec(
            validation_days=args.validation_days,
            test_days=args.test_days,
            min_train_days=args.min_train_days,
            purge_days=args.purge_days,
        ),
    )
    split.train["_evaluation_phase"] = "train"
    split.validation["_evaluation_phase"] = "validation"
    split.test["_evaluation_phase"] = "test"
    configs = build_grid()
    validation_dates = sorted(split.validation["signal_date"].dropna().unique())
    validation_performance = []
    for config in configs:
        selected = apply_config(split.validation, **config)
        daily = selected.groupby("signal_date")["net_pnl_rupees"].sum().reindex(validation_dates, fill_value=0.0)
        validation_performance.append(daily.to_numpy(dtype=float))
    performance_matrix = (
        pd.DataFrame(validation_performance).T
        if validation_performance
        else None
    )

    def evaluate(rows: pd.DataFrame, config: dict) -> dict:
        selected = apply_config(rows, **config)
        result = metrics(selected, args.starting_cash)
        result["selection_score"] = (
            result["net_pnl"] if result["trades"] >= args.min_validation_trades else None
        )
        if not rows.empty and rows["_evaluation_phase"].iat[0] == "test":
            evidence = evidence_metrics(
                selected,
                pnl_column="net_pnl_rupees",
                date_column="signal_date",
                starting_cash=args.starting_cash,
                bootstrap_samples=500,
                total_trials=len(configs),
                performance_matrix=performance_matrix,
            )
            gate = evaluate_evidence_gate(
                evidence,
                EvidenceGateConfig(require_dsr=True, require_pbo=True),
            )
            result.update({f"evidence_{key}": value for key, value in evidence.items()})
            result["evidence_status"] = gate["status"]
            result["evidence_reasons"] = "; ".join(gate["reasons"])
        return result

    selection = select_on_validation_then_test_once(
        configs=configs,
        split=split,
        evaluate=evaluate,
        score_key="selection_score",
        min_train_observations=args.min_train_trades,
        trial_ledger=trial_ledger,
    )
    result = selection.candidate_metrics.copy()
    config_frame = pd.json_normalize(result.pop("config"))
    result = pd.concat([config_frame, result], axis=1)
    return result, selection.selected_config, split.boundaries


def render_report(run_dir: Path, result: pd.DataFrame, args: argparse.Namespace) -> None:
    top = result.head(30).copy()
    fig = go.Figure()
    if not top.empty:
        labels = (
            top["signal_scope"].astype(str)
            + " edge "
            + top["min_edge_pct"].astype(str)
            + " "
            + top["best_ma_mode"].astype(str)
            + " "
            + top["vwap_mode"].astype(str)
            + " "
            + top["side_scope"].astype(str)
        )
        fig.add_trace(go.Bar(x=labels, y=top["validation_net_pnl"], name="Validation net P&L"))
        fig.add_trace(go.Bar(x=labels, y=top["train_net_pnl"], name="Train net P&L"))
        selected = top[top["selected"]]
        if not selected.empty:
            fig.add_trace(go.Scatter(x=["untouched test"], y=selected["test_net_pnl"], name="Selected test P&L"))
        fig.add_hline(y=0, line_dash="dash", line_color="#666")
    fig.update_layout(
        title="NIFTY 60m Futures Tuning Sweep",
        template="plotly_white",
        height=520,
        xaxis_tickangle=-45,
        yaxis_title="Net P&L",
    )
    table = top.to_html(index=False, classes="data", float_format=lambda value: f"{value:.3f}") if not top.empty else "<p>No qualifying configurations.</p>"
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>NIFTY Futures Tuning Sweep</title>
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
    <h1>NIFTY Futures Tuning Sweep</h1>
    <p>Base run: {args.run_dir} | validation days: {args.validation_days} | untouched test days: {args.test_days}</p>
  </header>
  <main>
    <section><p class="note">Configurations are ranked only on validation P&amp;L after minimum train evidence. Only the selected configuration is evaluated on the untouched test, once. The test result is reported, never ranked.</p></section>
    <section>{fig.to_html(full_html=False, include_plotlyjs=False)}</section>
    <section><h2>Top Configurations</h2>{table}</section>
  </main>
</body>
</html>"""
    (run_dir / f"{args.output_name}_report.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    source_run_dir = args.run_dir.resolve()
    run_id = f"{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}_{args.output_name}"
    output_dir = (args.output_dir or ROOT / "market_runs" / "futures_tuning_validation" / run_id).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    charges = IndianChargeConfig.futures(
        stt_sell_bps=args.stt_sell_bps,
        stamp_buy_bps=args.stamp_buy_bps,
        exchange_bps=args.exchange_bps,
        brokerage_bps=args.brokerage_bps,
        brokerage_cap_per_order=args.brokerage_cap_per_order,
        sebi_bps=args.sebi_bps,
        gst_pct=args.gst_pct,
        slippage_bps_per_side=args.slippage_bps_per_side,
        tick_size=args.tick_size,
    )
    trades = prepare_trades(source_run_dir, charges)
    trial_ledger = TrialLedger(output_dir / f"{args.output_name}_trial_ledger.jsonl")
    result, selected_config, boundaries = run_sweep(trades, args, trial_ledger)
    output_csv = output_dir / f"{args.output_name}.csv"
    result.to_csv(output_csv, index=False)
    render_report(output_dir, result, args)
    manifest = {
        "run_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_run_dir": str(source_run_dir),
        "source_trade_instances": str(source_run_dir / "trade_instances.csv"),
        "selected_config": selected_config,
        "split_boundaries": boundaries,
        "test_policy": "evaluated_once_after_validation_selection",
        "charge_model": asdict(charges),
        "outputs": {
            "sweep": output_csv.name,
            "report": f"{args.output_name}_report.html",
            "trial_ledger": f"{args.output_name}_trial_ledger.jsonl",
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Sweep CSV: {output_csv}")
    print(f"Sweep report: {output_dir / f'{args.output_name}_report.html'}")
    if not result.empty:
        print(result.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
