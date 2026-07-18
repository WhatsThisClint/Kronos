from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.kronos_market_test import IST, MODELS, MODES, filter_regular_session, load_model, normalize_ohlcv
from market_tests.weekly_strategy_backtest import (
    HORIZON_BARS,
    INTERVAL_FREQ,
    MIN_LOOKBACK,
    actual_prediction_stats,
    aggregate_forward_frame,
    base_execution_frame,
    causal_bar_split,
    choose_trade,
    context_filters,
    cutoff_datetimes,
    discover_best_moving_average,
    evaluate_actual,
    fetch_5m,
    orderflow_proxy_filter,
    predict_modes,
    resample_interval,
    set_inference_seed,
    stop_target_points,
    technical_confirmation_filter,
)


INSTRUMENTS_PATH = Path(__file__).with_name("futures_instruments.json")


@dataclass
class FuturesContract:
    key: str
    id: str
    instrument_token: int | None
    tradingsymbol: str
    name: str
    exchange: str
    expiry_date: str
    lot_size: int
    tick_size: float
    yfinance_proxy: str


@dataclass
class FuturesTradeResult:
    contract: str
    tradingsymbol: str
    name: str
    data_source: str
    interval: str
    signal_time: str
    side: str
    status: str
    reason: str
    agreement: int
    agreeing_modes: str
    lot_size: int
    lots: int
    context_close: float
    median_predicted_final_close: float
    expected_move_pct: float
    predicted_move_pct: float | None
    actual_final_close: float | None
    actual_move_pct: float | None
    actual_direction: str | None
    direction_correct: bool | None
    prediction_error_pct: float | None
    entry_price: float | None
    exit_price: float | None
    exit_time: str | None
    exit_reason: str | None
    gross_points: float | None
    gross_pnl_rupees: float | None
    costs_rupees: float | None
    net_pnl_rupees: float | None
    notional_rupees: float | None
    margin_required_rupees: float | None
    return_on_margin_pct: float | None
    return_on_cash_pct: float | None
    capital_ok: bool | None
    vwap_aligned: bool | None
    ma_aligned: bool | None
    baseline_side: str | None
    baseline_agreed: bool | None
    atr_pct: float | None
    vwap_distance_pct: float | None
    best_ma_window: int | None
    best_ma_distance_pct: float | None
    orderflow_proxy_score: float | None
    orderflow_proxy_agreed: bool | None
    rsi_14: float | None = None
    macd_hist_pct: float | None = None
    rvol_20: float | None = None
    technical_score: float | None = None
    technical_agreed: bool | None = None
    entry_time: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest Kronos futures strategy without placing orders.")
    parser.add_argument("--data-source", choices=["yfinance-proxy", "csv"], default="yfinance-proxy")
    parser.add_argument("--contracts", nargs="+", default=["NIFTY", "BANKNIFTY"])
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "market_tests" / "futures_csv")
    parser.add_argument("--intervals", nargs="+", default=["5m", "10m", "15m", "60m"], choices=sorted(INTERVAL_FREQ))
    parser.add_argument("--signal-times", nargs="+", default=["10:30", "13:30"])
    parser.add_argument("--modes", nargs="+", default=["conservative", "balanced", "exploratory"], choices=sorted(MODES))
    parser.add_argument("--model", default="kronos-small", choices=["kronos-mini", "kronos-small", "kronos-base"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--min-agreement", type=int, default=2)
    parser.add_argument("--min-edge-pct", type=float, default=0.10)
    parser.add_argument("--allowed-sides", nargs="+", default=["LONG", "SHORT"], choices=["LONG", "SHORT"])
    parser.add_argument("--risk-reward", type=float, default=2.0)
    parser.add_argument("--stop-mode", choices=["prediction", "atr"], default="atr")
    parser.add_argument("--atr-window", type=int, default=14)
    parser.add_argument("--atr-stop-multiplier", type=float, default=1.0)
    parser.add_argument("--atr-target-multiplier", type=float, default=2.0)
    parser.add_argument("--period", default="15d")
    parser.add_argument("--snapshot-dir", type=Path, default=None, help="Read immutable 5m proxy CSVs from this snapshot instead of the network.")
    parser.add_argument("--start-date", default="", help="Optional inclusive YYYY-MM-DD data bound.")
    parser.add_argument("--end-date", default="", help="Optional inclusive YYYY-MM-DD data bound.")
    parser.add_argument("--evaluation-start-date", default="", help="Optional inclusive YYYY-MM-DD signal-date bound.")
    parser.add_argument("--evaluation-end-date", default="", help="Optional inclusive YYYY-MM-DD signal-date bound.")
    parser.add_argument("--trading-days", type=int, default=5)
    parser.add_argument("--lots", type=int, default=1)
    parser.add_argument("--starting-cash", type=float, default=300000.0)
    parser.add_argument("--margin-pct", type=float, default=15.0)
    parser.add_argument("--round-trip-cost-rupees-per-lot", type=float, default=0.0)
    parser.add_argument("--require-vwap", action="store_true")
    parser.add_argument("--require-ma", action="store_true")
    parser.add_argument("--require-best-ma", action="store_true")
    parser.add_argument("--ma-windows", nargs="+", type=int, default=[9, 13, 17, 20, 21, 34, 50, 55, 89, 100, 144, 200])
    parser.add_argument("--ma-touch-tolerance-pct", type=float, default=0.35)
    parser.add_argument("--require-baseline", action="store_true")
    parser.add_argument("--require-orderflow-proxy", action="store_true")
    parser.add_argument("--orderflow-volume-window", type=int, default=20)
    parser.add_argument("--orderflow-volume-multiple", type=float, default=1.25)
    parser.add_argument("--orderflow-wick-ratio", type=float, default=0.45)
    parser.add_argument("--orderflow-min-score", type=float, default=1.25)
    parser.add_argument("--require-technical-confirmation", action="store_true")
    parser.add_argument("--technical-min-score", type=float, default=3.0)
    parser.add_argument("--technical-rsi-long-min", type=float, default=45.0)
    parser.add_argument("--technical-rsi-long-max", type=float, default=75.0)
    parser.add_argument("--technical-rsi-short-min", type=float, default=25.0)
    parser.add_argument("--technical-rsi-short-max", type=float, default=55.0)
    parser.add_argument("--technical-min-rvol", type=float, default=1.0)
    parser.add_argument("--technical-min-atr-pct", type=float, default=0.05)
    parser.add_argument("--technical-max-atr-pct", type=float, default=2.50)
    parser.add_argument("--technical-max-vwap-distance-pct", type=float, default=1.50)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "market_runs" / "futures_backtests")
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0"
    return device


def load_contracts(keys: list[str]) -> list[FuturesContract]:
    data = json.loads(INSTRUMENTS_PATH.read_text(encoding="utf-8"))
    raw_contracts = data["contracts"]
    contracts = []
    for key in keys:
        upper_key = key.upper()
        if upper_key not in raw_contracts:
            known = ", ".join(sorted(raw_contracts))
            raise ValueError(f"Unknown contract {key}. Known contracts: {known}")
        raw = raw_contracts[upper_key]
        contracts.append(
            FuturesContract(
                key=upper_key,
                id=raw.get("id", ""),
                instrument_token=raw.get("instrument_token"),
                tradingsymbol=raw.get("tradingsymbol", upper_key),
                name=raw.get("name", upper_key),
                exchange=raw.get("exchange", "NFO"),
                expiry_date=raw.get("expiry_date", ""),
                lot_size=int(raw.get("lot_size", 1)),
                tick_size=float(raw.get("tick_size", 0.05)),
                yfinance_proxy=raw.get("yfinance_proxy", ""),
            )
        )
    return contracts


def fetch_proxy_5m(contract: FuturesContract, period: str) -> pd.DataFrame:
    if not contract.yfinance_proxy:
        raise RuntimeError(f"{contract.key} has no yfinance proxy symbol. Use --data-source csv for this contract.")
    raw = yf.download(contract.yfinance_proxy, period=period, interval="5m", progress=False, auto_adjust=False)
    df = normalize_ohlcv(raw)
    df = filter_regular_session(df)
    if df.empty:
        raise RuntimeError(f"No 5m proxy candles returned for {contract.key} ({contract.yfinance_proxy}).")
    return df


def read_csv_5m(contract: FuturesContract, csv_dir: Path) -> pd.DataFrame:
    path = csv_dir / f"{contract.tradingsymbol}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV for {contract.tradingsymbol}: {path}")
    df = pd.read_csv(path)
    if "date" in df.columns and "timestamps" not in df.columns:
        df = df.rename(columns={"date": "timestamps"})
    required = ["timestamps", "open", "high", "low", "close"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["timestamps"] = pd.to_datetime(df["timestamps"])
    if df["timestamps"].dt.tz is None:
        df["timestamps"] = df["timestamps"].dt.tz_localize(IST)
    else:
        df["timestamps"] = df["timestamps"].dt.tz_convert(IST)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["amount"] = df["volume"].fillna(0) * df[["open", "high", "low", "close"]].mean(axis=1)
    return filter_regular_session(df[["timestamps", "open", "high", "low", "close", "volume", "amount"]].dropna(subset=["open", "high", "low", "close"]))


def load_candles(contract: FuturesContract, args: argparse.Namespace) -> pd.DataFrame:
    if args.snapshot_dir is not None:
        snapshot_symbol = contract.yfinance_proxy or contract.key
        return fetch_5m(
            snapshot_symbol,
            args.period,
            args.snapshot_dir,
            args.start_date,
            args.end_date,
        )
    if args.data_source == "yfinance-proxy":
        df = fetch_proxy_5m(contract, args.period)
    else:
        df = read_csv_5m(contract, args.csv_dir)
    if args.start_date:
        df = df[df["timestamps"].dt.date >= pd.Timestamp(args.start_date).date()]
    if args.end_date:
        df = df[df["timestamps"].dt.date <= pd.Timestamp(args.end_date).date()]
    return df.reset_index(drop=True)


def make_skip_row(
    contract: FuturesContract,
    args: argparse.Namespace,
    data_source: str,
    interval: str,
    cutoff: pd.Timestamp,
    side: str,
    status: str,
    reason: str,
    agreement: int,
    agreeing_modes: str,
    context_close: float,
    median_final: float,
    expected_move_pct: float,
    actual_stats: dict | None = None,
    filters: dict | None = None,
    orderflow_proxy: dict | None = None,
    technical: dict | None = None,
) -> FuturesTradeResult:
    filters = filters or {}
    orderflow_proxy = orderflow_proxy or {}
    technical = technical or {}
    actual_stats = actual_stats or {}
    return FuturesTradeResult(
        contract=contract.key,
        tradingsymbol=contract.tradingsymbol,
        name=contract.name,
        data_source=data_source,
        interval=interval,
        signal_time=str(cutoff),
        side=side,
        status=status,
        reason=reason,
        agreement=agreement,
        agreeing_modes=agreeing_modes,
        lot_size=contract.lot_size,
        lots=args.lots,
        context_close=context_close,
        median_predicted_final_close=median_final,
        expected_move_pct=expected_move_pct,
        predicted_move_pct=actual_stats.get("predicted_move_pct"),
        actual_final_close=actual_stats.get("actual_final_close"),
        actual_move_pct=actual_stats.get("actual_move_pct"),
        actual_direction=actual_stats.get("actual_direction"),
        direction_correct=actual_stats.get("direction_correct"),
        prediction_error_pct=actual_stats.get("prediction_error_pct"),
        entry_price=None,
        exit_price=None,
        exit_time=None,
        exit_reason=None,
        gross_points=None,
        gross_pnl_rupees=None,
        costs_rupees=None,
        net_pnl_rupees=None,
        notional_rupees=None,
        margin_required_rupees=None,
        return_on_margin_pct=None,
        return_on_cash_pct=None,
        capital_ok=None,
        vwap_aligned=filters.get("vwap_aligned"),
        ma_aligned=filters.get("ma_aligned"),
        baseline_side=filters.get("baseline_side"),
        baseline_agreed=filters.get("baseline_agreed"),
        atr_pct=filters.get("atr_pct"),
        vwap_distance_pct=filters.get("vwap_distance_pct"),
        best_ma_window=filters.get("best_ma_window"),
        best_ma_distance_pct=filters.get("best_ma_distance_pct"),
        orderflow_proxy_score=orderflow_proxy.get("score"),
        orderflow_proxy_agreed=orderflow_proxy.get("agreed"),
        rsi_14=technical.get("rsi_14", filters.get("rsi_14")),
        macd_hist_pct=technical.get("macd_hist_pct", filters.get("macd_hist_pct")),
        rvol_20=technical.get("rvol_20", filters.get("rvol_20")),
        technical_score=technical.get("score"),
        technical_agreed=technical.get("agreed"),
    )


def backtest_contract_interval(
    predictor,
    contract: FuturesContract,
    df_5m: pd.DataFrame,
    interval: str,
    args: argparse.Namespace,
) -> list[FuturesTradeResult]:
    df = resample_interval(df_5m, interval)
    execution_df = resample_interval(df_5m, "5m")
    cutoffs = cutoff_datetimes(
        df,
        args.signal_times,
        args.trading_days,
        getattr(args, "evaluation_start_date", ""),
        getattr(args, "evaluation_end_date", ""),
    )
    horizon = HORIZON_BARS[interval]
    rows = []

    for cutoff in cutoffs:
        current, _ = causal_bar_split(df, cutoff)
        execution_actual = base_execution_frame(execution_df, cutoff)
        forecast_actual = aggregate_forward_frame(execution_actual, interval)
        if (
            len(current) < MIN_LOOKBACK[interval]
            or len(execution_actual) < 12
            or len(forecast_actual) < horizon
        ):
            continue

        context = current.tail(min(args.lookback, len(current))).reset_index(drop=True)
        best_ma = discover_best_moving_average(context, args.ma_windows, args.ma_touch_tolerance_pct)
        context_close = float(context["close"].iloc[-1])
        set_inference_seed(args.seed, contract.key, interval, cutoff.isoformat())
        predictions = predict_modes(predictor, context, forecast_actual, args.modes)
        side, chosen, reason = choose_trade(predictions, context_close, args.min_edge_pct, args.min_agreement)
        median_final = float(np.median([row["final_close"] for row in chosen])) if chosen else float(np.median([row["final_close"] for row in predictions]))
        expected_move_pct = abs(((median_final - context_close) / context_close) * 100)
        actual_stats = actual_prediction_stats(context_close, median_final, forecast_actual, side, args.min_edge_pct)

        if side == "NONE":
            filters = context_filters(context, "NONE", best_ma["window"])
            rows.append(
                make_skip_row(
                    contract,
                    args,
                    args.data_source,
                    interval,
                    cutoff,
                    "NONE",
                    "SKIPPED",
                    reason,
                    len(chosen),
                    ", ".join(row["mode"] for row in chosen),
                    context_close,
                    median_final,
                    expected_move_pct,
                    actual_stats,
                    filters,
                )
            )
            continue

        filters = context_filters(context, side, best_ma["window"])
        orderflow_proxy = orderflow_proxy_filter(context, side, args)
        technical = technical_confirmation_filter(context, side, args, filters)
        failed_filters = []
        if side not in args.allowed_sides:
            failed_filters.append(f"SIDE_{side}_NOT_ALLOWED")
        if args.require_vwap and not filters["vwap_aligned"]:
            failed_filters.append("VWAP")
        if args.require_ma and not filters["ma_aligned"]:
            failed_filters.append("MA")
        if args.require_best_ma and filters["best_ma_aligned"] is not True:
            failed_filters.append(f"BEST_MA_{best_ma['window']}")
        if args.require_baseline and not filters["baseline_agreed"]:
            failed_filters.append("BASELINE")
        if args.require_orderflow_proxy and not orderflow_proxy["agreed"]:
            failed_filters.append(f"ORDERFLOW_PROXY_{orderflow_proxy['score']:.2f}_{orderflow_proxy['reason']}")
        if args.require_technical_confirmation and not technical["agreed"]:
            failed_filters.append(f"TECHNICAL_{technical['score']:.2f}_{technical['reason']}")

        if failed_filters:
            rows.append(
                make_skip_row(
                    contract,
                    args,
                    args.data_source,
                    interval,
                    cutoff,
                    side,
                    "FILTERED",
                    f"Failed filters: {', '.join(failed_filters)}",
                    len(chosen),
                    ", ".join(row["mode"] for row in chosen),
                    context_close,
                    median_final,
                    expected_move_pct,
                    actual_stats,
                    filters,
                    orderflow_proxy,
                    technical,
                )
            )
            continue

        entry = float(execution_actual["open"].iloc[0])
        target_points, stop_points, stop_model = stop_target_points(context, context_close, median_final, args)
        exit_price, exit_time, exit_reason = evaluate_actual(side, entry, target_points, stop_points, execution_actual)
        side_mult = 1 if side == "LONG" else -1
        gross_points = (exit_price - entry) * side_mult
        gross_pnl = gross_points * contract.lot_size * args.lots
        costs = args.round_trip_cost_rupees_per_lot * args.lots
        net_pnl = gross_pnl - costs
        notional = entry * contract.lot_size * args.lots
        margin_required = notional * (args.margin_pct / 100)
        return_on_margin = (net_pnl / margin_required) * 100 if margin_required else 0.0
        return_on_cash = (net_pnl / args.starting_cash) * 100 if args.starting_cash else 0.0

        rows.append(
            FuturesTradeResult(
                contract=contract.key,
                tradingsymbol=contract.tradingsymbol,
                name=contract.name,
                data_source=args.data_source,
                interval=interval,
                signal_time=str(cutoff),
                side=side,
                status="CLOSED",
                reason=stop_model,
                agreement=len(chosen),
                agreeing_modes=", ".join(row["mode"] for row in chosen),
                lot_size=contract.lot_size,
                lots=args.lots,
                context_close=context_close,
                median_predicted_final_close=median_final,
                expected_move_pct=expected_move_pct,
                predicted_move_pct=actual_stats["predicted_move_pct"],
                actual_final_close=actual_stats["actual_final_close"],
                actual_move_pct=actual_stats["actual_move_pct"],
                actual_direction=actual_stats["actual_direction"],
                direction_correct=actual_stats["direction_correct"],
                prediction_error_pct=actual_stats["prediction_error_pct"],
                entry_price=entry,
                entry_time=str(execution_actual["bar_start"].iloc[0]),
                exit_price=exit_price,
                exit_time=exit_time,
                exit_reason=exit_reason,
                gross_points=gross_points,
                gross_pnl_rupees=gross_pnl,
                costs_rupees=costs,
                net_pnl_rupees=net_pnl,
                notional_rupees=notional,
                margin_required_rupees=margin_required,
                return_on_margin_pct=return_on_margin,
                return_on_cash_pct=return_on_cash,
                capital_ok=args.starting_cash >= margin_required,
                vwap_aligned=filters["vwap_aligned"],
                ma_aligned=filters["ma_aligned"],
                baseline_side=filters["baseline_side"],
                baseline_agreed=filters["baseline_agreed"],
                atr_pct=filters["atr_pct"],
                vwap_distance_pct=filters["vwap_distance_pct"],
                best_ma_window=filters["best_ma_window"],
                best_ma_distance_pct=filters["best_ma_distance_pct"],
                orderflow_proxy_score=orderflow_proxy["score"],
                orderflow_proxy_agreed=orderflow_proxy["agreed"],
                rsi_14=technical["rsi_14"],
                macd_hist_pct=technical["macd_hist_pct"],
                rvol_20=technical["rvol_20"],
                technical_score=technical["score"],
                technical_agreed=technical["agreed"],
            )
        )
    return rows


def summarize_futures(trades: pd.DataFrame, starting_cash: float) -> pd.DataFrame:
    closed = trades[trades["status"] == "CLOSED"].copy()
    if closed.empty:
        return pd.DataFrame()

    rows = []
    for keys, group in closed.groupby(["contract", "tradingsymbol", "interval"]):
        contract, tradingsymbol, interval = keys
        wins = group[group["net_pnl_rupees"].astype(float) > 0]
        total_net = float(group["net_pnl_rupees"].astype(float).sum())
        total_gross = float(group["gross_pnl_rupees"].astype(float).sum())
        avg_margin = float(group["margin_required_rupees"].astype(float).mean())
        rows.append(
            {
                "contract": contract,
                "tradingsymbol": tradingsymbol,
                "interval": interval,
                "trades": int(len(group)),
                "wins": int(len(wins)),
                "win_rate_pct": float(len(wins) / len(group) * 100),
                "avg_gross_points": float(group["gross_points"].astype(float).mean()),
                "gross_pnl_rupees": total_gross,
                "net_pnl_rupees": total_net,
                "ending_cash": float(starting_cash + total_net),
                "avg_margin_required_rupees": avg_margin,
                "return_on_avg_margin_pct": float((total_net / avg_margin) * 100) if avg_margin else 0.0,
                "all_trades_capital_ok": bool(group["capital_ok"].map(lambda value: bool(value) if pd.notna(value) else False).all()),
            }
        )
    return pd.DataFrame(rows).sort_values(["net_pnl_rupees", "win_rate_pct"], ascending=False)


def render_report(run_dir: Path, contracts: pd.DataFrame, trades: pd.DataFrame, summary: pd.DataFrame, args: argparse.Namespace) -> None:
    closed = trades[trades["status"] == "CLOSED"].copy()
    top_summary = summary.head(20) if not summary.empty else pd.DataFrame()
    total_net = float(closed["net_pnl_rupees"].sum()) if not closed.empty else 0.0
    win_rate = float((closed["net_pnl_rupees"] > 0).mean() * 100) if not closed.empty else 0.0

    fig = go.Figure()
    if not top_summary.empty:
        labels = top_summary["contract"] + " " + top_summary["interval"]
        fig.add_trace(go.Bar(x=labels, y=top_summary["net_pnl_rupees"], name="Net P&L"))
        fig.add_hline(y=0, line_dash="dash", line_color="#666")
    fig.update_layout(
        title="Futures Strategy Buckets By Net P&L",
        template="plotly_white",
        height=460,
        xaxis_tickangle=-35,
        yaxis_title="Net P&L (rupees)",
    )

    contract_table = contracts.to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}")
    summary_table = top_summary.to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}") if not top_summary.empty else "<p>No closed trades.</p>"
    trades_table = closed.sort_values("net_pnl_rupees", ascending=False).head(60).to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}") if not closed.empty else "<p>No closed trades.</p>"

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kronos Futures Strategy Backtest</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f6f7f9; color: #1f2933; }}
    header {{ padding: 24px 32px; background: #111827; color: white; }}
    main {{ padding: 24px 32px; }}
    section {{ background: white; border: 1px solid #d7dde5; border-radius: 8px; margin-bottom: 24px; padding: 16px; overflow-x: auto; }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
    .metric {{ background: #eef2f7; border-radius: 6px; padding: 12px; }}
    .metric span {{ display: block; font-size: 12px; color: #52606d; }}
    .metric strong {{ font-size: 18px; }}
    table.data {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    table.data th, table.data td {{ border: 1px solid #d7dde5; padding: 6px 8px; text-align: right; }}
    table.data th {{ background: #eef2f7; }}
    table.data td:first-child, table.data th:first-child {{ text-align: left; }}
    .note {{ color: #52606d; line-height: 1.45; }}
  </style>
</head>
<body>
  <header>
    <h1>Kronos Futures Strategy Backtest</h1>
    <p>{args.data_source} | {args.model} | lots={args.lots} | margin estimate={args.margin_pct:.1f}% | costs={args.round_trip_cost_rupees_per_lot:.2f} per lot round trip</p>
  </header>
  <main>
    <section class="metric-grid">
      <div class="metric"><span>Closed trades</span><strong>{len(closed)}</strong></div>
      <div class="metric"><span>Win rate</span><strong>{win_rate:.1f}%</strong></div>
      <div class="metric"><span>Total net P&L</span><strong>Rs {total_net:,.2f}</strong></div>
      <div class="metric"><span>Ending cash estimate</span><strong>Rs {args.starting_cash + total_net:,.2f}</strong></div>
    </section>
    <section>
      <p class="note">No live orders were placed. yfinance-proxy uses index candles with futures lot sizing; use CSV mode with real NFO futures candles for broker-grade testing.</p>
    </section>
    <section>{fig.to_html(full_html=False, include_plotlyjs=False)}</section>
    <section><h2>Contracts</h2>{contract_table}</section>
    <section><h2>Top Buckets</h2>{summary_table}</section>
    <section><h2>Best Closed Trades</h2>{trades_table}</section>
  </main>
</body>
</html>"""
    (run_dir / "futures_backtest_report.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    contracts = load_contracts(args.contracts)
    run_id = f"{datetime.now(IST).strftime('%Y%m%d_%H%M%S_%f')}_{args.model}_seed{args.seed}_{args.data_source}"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    contract_rows = []
    data_by_contract = {}
    errors: list[dict] = []
    for contract in contracts:
        try:
            df = load_candles(contract, args)
            data_by_contract[contract.key] = df
            contract_rows.append({**asdict(contract), "rows_5m": len(df), "status": "loaded"})
            print(f"loaded {contract.tradingsymbol}: {len(df)} 5m candles from {args.data_source}")
        except Exception as exc:
            contract_rows.append({**asdict(contract), "rows_5m": 0, "status": f"skipped: {exc}"})
            print(f"skipped {contract.tradingsymbol}: {exc}")
            errors.append(
                {
                    "stage": "fetch",
                    "contract": contract.key,
                    "interval": "5m",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    predictor = None
    if data_by_contract:
        print(f"loading {args.model} on {device}")
        predictor = load_model(args.model, device)
    all_results: list[FuturesTradeResult] = []
    backtested_contract_intervals: set[tuple[str, str]] = set()
    for contract in contracts:
        if contract.key not in data_by_contract:
            continue
        print(f"backtesting {contract.tradingsymbol}")
        for interval in args.intervals:
            print(f"  interval {interval}")
            try:
                all_results.extend(backtest_contract_interval(predictor, contract, data_by_contract[contract.key], interval, args))
                backtested_contract_intervals.add((contract.key, interval))
            except Exception as exc:
                print(f"  skipped {contract.tradingsymbol} {interval}: {exc}")
                errors.append(
                    {
                        "stage": "backtest",
                        "contract": contract.key,
                        "interval": interval,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )

    contract_df = pd.DataFrame(contract_rows)
    trades_df = pd.DataFrame(
        [asdict(row) for row in all_results],
        columns=list(FuturesTradeResult.__dataclass_fields__),
    )
    summary_df = summarize_futures(trades_df, args.starting_cash)

    contract_df.to_csv(run_dir / "contracts.csv", index=False)
    trades_df.to_csv(run_dir / "trade_instances.csv", index=False)
    summary_df.to_csv(run_dir / "strategy_summary.csv", index=False)

    requested_contract_intervals = {
        (contract.key, interval)
        for contract in contracts
        for interval in args.intervals
    }
    missing_contracts = sorted({contract.key for contract in contracts} - set(data_by_contract))
    missing_contract_intervals = sorted(requested_contract_intervals - backtested_contract_intervals)
    if not data_by_contract or not backtested_contract_intervals:
        run_status = "failed"
    elif errors or missing_contracts or missing_contract_intervals:
        run_status = "partial"
    else:
        run_status = "completed"

    manifest = {
        "run_id": run_dir.name,
        "created_at": datetime.now(IST).isoformat(),
        "status": run_status,
        "errors": errors,
        "coverage": {
            "requested_contracts": [contract.key for contract in contracts],
            "loaded_contracts": sorted(data_by_contract),
            "missing_contracts": missing_contracts,
            "requested_contract_intervals": [
                {"contract": contract, "interval": interval}
                for contract, interval in sorted(requested_contract_intervals)
            ],
            "backtested_contract_intervals": [
                {"contract": contract, "interval": interval}
                for contract, interval in sorted(backtested_contract_intervals)
            ],
            "missing_contract_intervals": [
                {"contract": contract, "interval": interval}
                for contract, interval in missing_contract_intervals
            ],
        },
        "strategy_type": "futures",
        "data_source": args.data_source,
        "snapshot_dir": str(args.snapshot_dir.resolve()) if args.snapshot_dir else None,
        "start_date": args.start_date or None,
        "end_date": args.end_date or None,
        "evaluation_start_date": args.evaluation_start_date or None,
        "evaluation_end_date": args.evaluation_end_date or None,
        "model": args.model,
        "model_id": MODELS[args.model]["model_id"],
        "model_revision": MODELS[args.model]["model_revision"],
        "tokenizer_id": MODELS[args.model]["tokenizer_id"],
        "tokenizer_revision": MODELS[args.model]["tokenizer_revision"],
        "device": device,
        "seed": args.seed,
        "deterministic_signal_seed": True,
        "time_contract": {
            "timestamps": "bar_start",
            "context_rule": "available_at <= decision_at",
            "entry_rule": "first 5m bar_start strictly after decision_at",
            "execution_interval": "5m",
        },
        "contracts": [contract.key for contract in contracts],
        "intervals": args.intervals,
        "signal_times": args.signal_times,
        "trading_days": args.trading_days,
        "modes": args.modes,
        "lots": args.lots,
        "starting_cash": args.starting_cash,
        "margin_pct": args.margin_pct,
        "round_trip_cost_rupees_per_lot": args.round_trip_cost_rupees_per_lot,
        "min_agreement": args.min_agreement,
        "min_edge_pct": args.min_edge_pct,
        "allowed_sides": args.allowed_sides,
        "risk_reward": args.risk_reward,
        "stop_mode": args.stop_mode,
        "atr_window": args.atr_window,
        "atr_stop_multiplier": args.atr_stop_multiplier,
        "atr_target_multiplier": args.atr_target_multiplier,
        "filters": {
            "require_vwap": args.require_vwap,
            "require_ma": args.require_ma,
            "require_best_ma": args.require_best_ma,
            "require_baseline": args.require_baseline,
            "require_orderflow_proxy": args.require_orderflow_proxy,
            "ma_windows": args.ma_windows,
            "ma_touch_tolerance_pct": args.ma_touch_tolerance_pct,
            "orderflow_volume_window": args.orderflow_volume_window,
            "orderflow_volume_multiple": args.orderflow_volume_multiple,
            "orderflow_wick_ratio": args.orderflow_wick_ratio,
            "orderflow_min_score": args.orderflow_min_score,
            "require_technical_confirmation": args.require_technical_confirmation,
            "technical_min_score": args.technical_min_score,
            "technical_rsi_long_min": args.technical_rsi_long_min,
            "technical_rsi_long_max": args.technical_rsi_long_max,
            "technical_rsi_short_min": args.technical_rsi_short_min,
            "technical_rsi_short_max": args.technical_rsi_short_max,
            "technical_min_rvol": args.technical_min_rvol,
            "technical_min_atr_pct": args.technical_min_atr_pct,
            "technical_max_atr_pct": args.technical_max_atr_pct,
            "technical_max_vwap_distance_pct": args.technical_max_vwap_distance_pct,
        },
        "outputs": {
            "contracts": "contracts.csv",
            "trade_instances": "trade_instances.csv",
            "strategy_summary": "strategy_summary.csv",
            "report": "futures_backtest_report.html",
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    render_report(run_dir, contract_df, trades_df, summary_df, args)

    print(f"Run directory: {run_dir}")
    print(f"Report: {run_dir / 'futures_backtest_report.html'}")
    if not summary_df.empty:
        print(summary_df.head(12).to_string(index=False))
    if run_status == "failed" or (args.snapshot_dir and run_status != "completed"):
        raise RuntimeError(
            f"Futures run coverage is {run_status}; see {run_dir / 'manifest.json'} for structured errors."
        )


if __name__ == "__main__":
    main()
