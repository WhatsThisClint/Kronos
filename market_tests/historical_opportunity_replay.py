from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.kronos_market_test import IST, MODELS, MODES, load_model
from market_tests.opportunity_analysis import analyze_opportunity, opportunity_trade_fields
from market_tests.weekly_strategy_backtest import (
    HORIZON_BARS,
    INTERVAL_FREQ,
    LIQUID_NSE_UNIVERSE,
    MIN_LOOKBACK,
    actual_prediction_stats,
    aggregate_forward_frame,
    base_execution_frame,
    bars_available_at,
    causal_bar_split,
    choose_trade,
    context_filters,
    discover_best_moving_average,
    evaluate_actual,
    fetch_5m,
    inplay_direction_aligned,
    orderflow_proxy_filter,
    predict_modes,
    resample_interval,
    score_candidate,
    score_inplay_row,
    set_inference_seed,
    stop_target_points,
    technical_confirmation_filter,
)


@dataclass
class ReplayResult:
    symbol: str
    name: str
    interval: str
    signal_time: str
    side: str
    status: str
    reason: str
    agreement: int
    agreeing_modes: str
    context_close: float
    median_predicted_final_close: float
    expected_move_pct: float
    entry_price: float | None
    target_price: float | None
    stop_price: float | None
    reward_to_risk: float | None
    horizon_exit_price: float | None
    horizon_exit_time: str | None
    horizon_exit_reason: str | None
    forward_exit_price: float | None
    forward_exit_time: str | None
    forward_exit_reason: str | None
    forward_return_pct: float | None
    forward_pnl_rupees: float | None
    predicted_move_pct: float | None
    actual_final_close: float | None
    actual_move_pct: float | None
    actual_direction: str | None
    direction_correct: bool | None
    prediction_error_pct: float | None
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
    rsi_14: float | None
    macd_hist_pct: float | None
    rvol_20: float | None
    technical_score: float | None
    technical_agreed: bool | None
    inplay_score: float | None
    inplay_rank: int | None
    inplay_relative_volume: float | None
    inplay_relative_strength_pct: float | None
    inplay_opening_return_pct: float | None
    opportunity_score: float | None
    opportunity_grade: str | None
    opportunity_pathways: str | None
    opportunity_notes: str | None
    stop_distance_pct: float | None
    target_distance_pct: float | None
    entry_time: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay stock opportunity screening as of a historical date.")
    parser.add_argument("--as-of-date", required=True, help="Trading date to replay, e.g. 2026-06-08.")
    parser.add_argument("--screen-time", default="09:45", help="Cutoff time used for stock screening.")
    parser.add_argument("--candidate-count", type=int, default=10)
    parser.add_argument("--symbols", nargs="*", default=[], help="Optional explicit yfinance symbols.")
    parser.add_argument("--period", default="30d")
    parser.add_argument("--snapshot-dir", type=Path, default=None, help="Read immutable 5m CSVs from this snapshot instead of the network.")
    parser.add_argument("--start-date", default="", help="Optional inclusive YYYY-MM-DD data bound.")
    parser.add_argument("--end-date", default="", help="Optional inclusive YYYY-MM-DD data bound.")
    parser.add_argument("--candidate-score-days", type=int, default=10)
    parser.add_argument("--candidate-score-mode", choices=["legacy", "openbb"], default="openbb")
    parser.add_argument("--candidate-benchmark-symbol", default="^NSEI")
    parser.add_argument("--candidate-adx-window", type=int, default=14)
    parser.add_argument("--candidate-donchian-window", type=int, default=20)
    parser.add_argument("--candidate-keltner-window", type=int, default=20)
    parser.add_argument("--candidate-keltner-atr-multiplier", type=float, default=1.5)
    parser.add_argument("--candidate-min-adx", type=float, default=15.0)
    parser.add_argument("--candidate-max-atr-regime-pct", type=float, default=2.5)
    parser.add_argument("--intervals", nargs="+", default=["60m"], choices=sorted(INTERVAL_FREQ))
    parser.add_argument("--signal-times", nargs="+", default=["10:30", "13:30"])
    parser.add_argument("--modes", nargs="+", default=["conservative", "balanced", "exploratory"], choices=sorted(MODES))
    parser.add_argument("--model", default="kronos-small", choices=["kronos-mini", "kronos-small", "kronos-base"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--min-agreement", type=int, default=2)
    parser.add_argument("--min-edge-pct", type=float, default=0.15)
    parser.add_argument("--risk-reward", type=float, default=2.0)
    parser.add_argument("--stop-mode", choices=["prediction", "atr"], default="atr")
    parser.add_argument("--atr-window", type=int, default=14)
    parser.add_argument("--atr-stop-multiplier", type=float, default=1.0)
    parser.add_argument("--atr-target-multiplier", type=float, default=2.0)
    parser.add_argument("--starting-cash", type=float, default=1000.0)
    parser.add_argument("--round-trip-cost-bps", type=float, default=0.0)
    parser.add_argument("--forward-days", type=int, default=5, help="Calendar days after as-of date to test stop/target.")
    parser.add_argument("--require-best-ma", action="store_true")
    parser.add_argument("--require-vwap", action="store_true")
    parser.add_argument("--require-ma", action="store_true")
    parser.add_argument("--require-baseline", action="store_true")
    parser.add_argument("--require-orderflow-proxy", action="store_true")
    parser.add_argument("--require-technical-confirmation", action="store_true")
    parser.add_argument("--use-inplay-selector", action="store_true")
    parser.add_argument("--require-inplay-direction-alignment", action="store_true")
    parser.add_argument("--inplay-min-score", type=float, default=3.0)
    parser.add_argument("--inplay-volume-lookback-days", type=int, default=10)
    parser.add_argument("--inplay-min-turnover-lakh", type=float, default=25.0)
    parser.add_argument("--inplay-min-abs-relative-strength-pct", type=float, default=0.15)
    parser.add_argument("--inplay-min-abs-opening-return-pct", type=float, default=0.10)
    parser.add_argument("--ma-windows", nargs="+", type=int, default=[9, 13, 17, 20, 21, 34, 50, 55, 89, 100, 144, 200])
    parser.add_argument("--ma-touch-tolerance-pct", type=float, default=0.35)
    parser.add_argument("--orderflow-volume-window", type=int, default=20)
    parser.add_argument("--orderflow-volume-multiple", type=float, default=1.25)
    parser.add_argument("--orderflow-wick-ratio", type=float, default=0.45)
    parser.add_argument("--orderflow-min-score", type=float, default=1.25)
    parser.add_argument("--technical-min-score", type=float, default=3.0)
    parser.add_argument("--technical-rsi-long-min", type=float, default=45.0)
    parser.add_argument("--technical-rsi-long-max", type=float, default=75.0)
    parser.add_argument("--technical-rsi-short-min", type=float, default=25.0)
    parser.add_argument("--technical-rsi-short-max", type=float, default=55.0)
    parser.add_argument("--technical-min-rvol", type=float, default=1.0)
    parser.add_argument("--technical-min-atr-pct", type=float, default=0.05)
    parser.add_argument("--technical-max-atr-pct", type=float, default=2.50)
    parser.add_argument("--technical-max-vwap-distance-pct", type=float, default=1.50)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "market_runs" / "historical_opportunity_replays")
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0"
    return device


def parse_ist_datetime(date_text: str, time_text: str) -> pd.Timestamp:
    return pd.Timestamp(f"{date_text} {time_text}", tz=IST)


def day_window(df: pd.DataFrame, trading_date) -> pd.DataFrame:
    return df[df["timestamps"].dt.date == trading_date].copy()


def previous_day_close(df: pd.DataFrame, trading_date) -> float | None:
    previous = df[df["timestamps"].dt.date < trading_date].copy()
    if previous.empty:
        return None
    value = previous.sort_values("timestamps")["close"].iloc[-1]
    return float(value) if pd.notna(value) else None


def early_volume_baseline(df: pd.DataFrame, trading_date, cutoff_clock: time, lookback_days: int) -> float | None:
    dates = [date for date in pd.Series(df["timestamps"].dt.date).drop_duplicates().tolist() if date < trading_date]
    volumes = []
    for date in dates[-lookback_days:]:
        window = day_window(df, date)
        cutoff = pd.Timestamp(datetime.combine(date, cutoff_clock), tz=IST)
        window = bars_available_at(window, cutoff)
        if not window.empty:
            volumes.append(float(pd.to_numeric(window["volume"], errors="coerce").fillna(0.0).sum()))
    if not volumes:
        return None
    baseline = float(pd.Series(volumes).replace(0, pd.NA).dropna().mean())
    return baseline if math.isfinite(baseline) and baseline > 0 else None


def intraday_return(df: pd.DataFrame, trading_date, cutoff_clock: time) -> float | None:
    window = day_window(df, trading_date)
    cutoff = pd.Timestamp(datetime.combine(trading_date, cutoff_clock), tz=IST)
    window = bars_available_at(window, cutoff)
    if window.empty:
        return None
    open_price = float(window["open"].iloc[0])
    close_price = float(window["close"].iloc[-1])
    return ((close_price / open_price) - 1) * 100 if open_price else None


def inplay_for_symbol(
    symbol: str,
    df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None,
    trading_date,
    cutoff_clock: time,
    args: argparse.Namespace,
) -> dict:
    window = day_window(df, trading_date)
    cutoff = pd.Timestamp(datetime.combine(trading_date, cutoff_clock), tz=IST)
    window = bars_available_at(window, cutoff)
    if window.empty:
        return {}
    open_price = float(window["open"].iloc[0])
    close_price = float(window["close"].iloc[-1])
    high_price = float(window["high"].max())
    low_price = float(window["low"].min())
    if not open_price:
        return {}
    volume = float(pd.to_numeric(window["volume"], errors="coerce").fillna(0.0).sum())
    turnover_lakh = float((pd.to_numeric(window["close"], errors="coerce") * pd.to_numeric(window["volume"], errors="coerce")).fillna(0.0).sum() / 100000)
    baseline_volume = early_volume_baseline(df, trading_date, cutoff_clock, args.inplay_volume_lookback_days)
    relative_volume_value = (volume / baseline_volume) if baseline_volume else None
    opening_return_pct = ((close_price / open_price) - 1) * 100
    opening_range_pct = ((high_price - low_price) / open_price) * 100
    benchmark_return_pct = intraday_return(benchmark_df, trading_date, cutoff_clock) if benchmark_df is not None else None
    relative_strength_pct = opening_return_pct - benchmark_return_pct if benchmark_return_pct is not None else None
    previous_close = previous_day_close(df, trading_date)
    gap_pct = ((open_price / previous_close) - 1) * 100 if previous_close else None
    typical = (window["high"] + window["low"] + window["close"]) / 3
    vol = window["volume"].replace(0, pd.NA)
    vwap = float((typical * vol).sum() / vol.sum()) if vol.notna().sum() else float(typical.mean())
    vwap_distance_pct = ((close_price - vwap) / vwap) * 100 if vwap else 0.0
    direction = "UP" if opening_return_pct > args.inplay_min_abs_opening_return_pct else "DOWN" if opening_return_pct < -args.inplay_min_abs_opening_return_pct else "FLAT"
    score = score_inplay_row(
        opening_return_pct,
        relative_strength_pct,
        relative_volume_value,
        opening_range_pct,
        vwap_distance_pct,
        turnover_lakh,
        gap_pct,
        args,
    )
    if score < args.inplay_min_score:
        return {}
    return {
        "symbol": symbol,
        "direction": direction,
        "inplay_score": score,
        "relative_volume": relative_volume_value,
        "relative_strength_pct": relative_strength_pct,
        "opening_return_pct": opening_return_pct,
        "opening_range_pct": opening_range_pct,
        "turnover_lakh": turnover_lakh,
        "gap_pct": gap_pct,
        "vwap_distance_pct": vwap_distance_pct,
    }


def target_stop_prices(side: str, entry: float, target_points: float, stop_points: float) -> tuple[float, float]:
    side_mult = 1 if side == "LONG" else -1
    return entry + side_mult * target_points, entry - side_mult * stop_points


def replay_one_signal(
    predictor,
    symbol: str,
    name: str,
    interval: str,
    cutoff: pd.Timestamp,
    df_5m: pd.DataFrame,
    inplay_info: dict,
    args: argparse.Namespace,
) -> ReplayResult | None:
    df = resample_interval(df_5m, interval)
    execution_df = resample_interval(df_5m, "5m")
    current, _ = causal_bar_split(df, cutoff)
    _, future_all = causal_bar_split(execution_df, cutoff)
    horizon = HORIZON_BARS[interval]
    execution_actual = base_execution_frame(execution_df, cutoff)
    forecast_actual = aggregate_forward_frame(execution_actual, interval)
    if (
        len(current) < MIN_LOOKBACK[interval]
        or len(execution_actual) < 12
        or len(forecast_actual) < horizon
    ):
        return None

    context = current.tail(min(args.lookback, len(current))).reset_index(drop=True)
    context_close = float(context["close"].iloc[-1])
    best_ma = discover_best_moving_average(context, args.ma_windows, args.ma_touch_tolerance_pct)
    set_inference_seed(args.seed, symbol, interval, cutoff.isoformat())
    predictions = predict_modes(predictor, context, forecast_actual, args.modes)
    side, chosen, reason = choose_trade(predictions, context_close, args.min_edge_pct, args.min_agreement)
    median_final = float(np.median([row["final_close"] for row in chosen])) if chosen else float(np.median([row["final_close"] for row in predictions]))
    expected_move_pct = abs(((median_final - context_close) / context_close) * 100) if context_close else 0.0
    actual_stats = actual_prediction_stats(context_close, median_final, forecast_actual, side, args.min_edge_pct)

    filters = context_filters(context, side, best_ma["window"])
    orderflow_proxy = orderflow_proxy_filter(context, side, args) if side in {"LONG", "SHORT"} else {}
    technical = technical_confirmation_filter(context, side, args, filters) if side in {"LONG", "SHORT"} else {}
    failed_filters = []
    if side == "NONE":
        failed_filters.append(reason or "NO_DIRECTION")
    if args.require_vwap and not filters["vwap_aligned"]:
        failed_filters.append("VWAP")
    if args.require_ma and not filters["ma_aligned"]:
        failed_filters.append("MA")
    if args.require_best_ma and filters["best_ma_aligned"] is not True:
        failed_filters.append(f"BEST_MA_{best_ma['window']}")
    if args.require_baseline and not filters["baseline_agreed"]:
        failed_filters.append("BASELINE")
    if args.require_orderflow_proxy and not orderflow_proxy.get("agreed"):
        failed_filters.append(f"ORDERFLOW_PROXY_{orderflow_proxy.get('score', 0):.2f}_{orderflow_proxy.get('reason', '')}")
    if args.require_technical_confirmation and not technical.get("agreed"):
        failed_filters.append(f"TECHNICAL_{technical.get('score', 0):.2f}_{technical.get('reason', '')}")
    if args.require_inplay_direction_alignment and args.use_inplay_selector and not inplay_direction_aligned(side, inplay_info):
        failed_filters.append(f"INPLAY_DIRECTION_{inplay_info.get('direction', 'NONE')}")

    entry = float(execution_actual["open"].iloc[0]) if side in {"LONG", "SHORT"} else None
    target_points = stop_points = None
    target_price = stop_price = reward_to_risk = stop_distance_pct = target_distance_pct = None
    horizon_exit_price = horizon_exit_time = horizon_exit_reason = None
    forward_exit_price = forward_exit_time = forward_exit_reason = None
    forward_return_pct = forward_pnl = None

    if side in {"LONG", "SHORT"}:
        target_points, stop_points, _ = stop_target_points(context, context_close, median_final, args)
        target_price, stop_price = target_stop_prices(side, entry, target_points, stop_points)
        reward_to_risk = target_points / stop_points if stop_points else None
        stop_distance_pct = (stop_points / entry) * 100 if entry else None
        target_distance_pct = (target_points / entry) * 100 if entry else None

    analysis = analyze_opportunity(
        side=side,
        context_close=context_close,
        median_final=median_final,
        expected_move_pct=expected_move_pct,
        agreement=len(chosen),
        min_agreement=args.min_agreement,
        min_edge_pct=args.min_edge_pct,
        filters=filters,
        technical=technical,
        orderflow_proxy=orderflow_proxy,
        inplay_info=inplay_info,
        entry_price=entry or context_close,
        target_points=target_points,
        stop_points=stop_points,
    )
    opportunity = opportunity_trade_fields(analysis)

    if side in {"LONG", "SHORT"} and not failed_filters:
        horizon_exit_price, horizon_exit_time, horizon_exit_reason = evaluate_actual(
            side,
            entry,
            target_points,
            stop_points,
            execution_actual,
        )
        forward_end = cutoff + timedelta(days=args.forward_days)
        forward = bars_available_at(future_all, forward_end).reset_index(drop=True)
        if forward.empty:
            forward = execution_actual
        forward_exit_price, forward_exit_time, forward_exit_reason = evaluate_actual(side, entry, target_points, stop_points, forward)
        side_mult = 1 if side == "LONG" else -1
        gross_return_pct = ((forward_exit_price - entry) * side_mult / entry) * 100 if entry else 0.0
        forward_return_pct = gross_return_pct - (args.round_trip_cost_bps / 100)
        forward_pnl = args.starting_cash * forward_return_pct / 100

    status = "CLOSED" if side in {"LONG", "SHORT"} and not failed_filters else "FILTERED"
    return ReplayResult(
        symbol=symbol,
        name=name,
        interval=interval,
        signal_time=str(cutoff),
        side=side,
        status=status,
        reason=", ".join(failed_filters) if failed_filters else "passed",
        agreement=len(chosen),
        agreeing_modes=", ".join(row["mode"] for row in chosen),
        context_close=context_close,
        median_predicted_final_close=median_final,
        expected_move_pct=expected_move_pct,
        entry_price=entry if status == "CLOSED" else None,
        entry_time=str(execution_actual["bar_start"].iloc[0]) if status == "CLOSED" else None,
        target_price=target_price if status == "CLOSED" else None,
        stop_price=stop_price if status == "CLOSED" else None,
        reward_to_risk=reward_to_risk if status == "CLOSED" else None,
        horizon_exit_price=horizon_exit_price,
        horizon_exit_time=horizon_exit_time,
        horizon_exit_reason=horizon_exit_reason,
        forward_exit_price=forward_exit_price,
        forward_exit_time=forward_exit_time,
        forward_exit_reason=forward_exit_reason,
        forward_return_pct=forward_return_pct,
        forward_pnl_rupees=forward_pnl,
        predicted_move_pct=actual_stats["predicted_move_pct"],
        actual_final_close=actual_stats["actual_final_close"],
        actual_move_pct=actual_stats["actual_move_pct"],
        actual_direction=actual_stats["actual_direction"],
        direction_correct=actual_stats["direction_correct"],
        prediction_error_pct=actual_stats["prediction_error_pct"],
        vwap_aligned=filters["vwap_aligned"],
        ma_aligned=filters["ma_aligned"],
        baseline_side=filters["baseline_side"],
        baseline_agreed=filters["baseline_agreed"],
        atr_pct=filters["atr_pct"],
        vwap_distance_pct=filters["vwap_distance_pct"],
        best_ma_window=filters["best_ma_window"],
        best_ma_distance_pct=filters["best_ma_distance_pct"],
        orderflow_proxy_score=orderflow_proxy.get("score"),
        orderflow_proxy_agreed=orderflow_proxy.get("agreed"),
        rsi_14=technical.get("rsi_14", filters.get("rsi_14")),
        macd_hist_pct=technical.get("macd_hist_pct", filters.get("macd_hist_pct")),
        rvol_20=technical.get("rvol_20", filters.get("rvol_20")),
        technical_score=technical.get("score"),
        technical_agreed=technical.get("agreed"),
        inplay_score=inplay_info.get("inplay_score"),
        inplay_rank=inplay_info.get("rank"),
        inplay_relative_volume=inplay_info.get("relative_volume"),
        inplay_relative_strength_pct=inplay_info.get("relative_strength_pct"),
        inplay_opening_return_pct=inplay_info.get("opening_return_pct"),
        opportunity_score=opportunity["opportunity_score"],
        opportunity_grade=opportunity["opportunity_grade"],
        opportunity_pathways=opportunity["opportunity_pathways"],
        opportunity_notes=opportunity["opportunity_notes"],
        stop_distance_pct=opportunity["stop_distance_pct"],
        target_distance_pct=opportunity["target_distance_pct"],
    )


def render_report(run_dir: Path, candidates: pd.DataFrame, results: pd.DataFrame, args: argparse.Namespace) -> None:
    closed = results[results["status"] == "CLOSED"].copy() if not results.empty else pd.DataFrame()
    total_pnl = float(pd.to_numeric(closed.get("forward_pnl_rupees", pd.Series(dtype=float)), errors="coerce").fillna(0.0).sum()) if not closed.empty else 0.0
    target_hits = int((closed.get("forward_exit_reason", pd.Series(dtype=str)) == "TARGET").sum()) if not closed.empty else 0
    stop_hits = int(closed.get("forward_exit_reason", pd.Series(dtype=str)).astype(str).str.startswith("STOP").sum()) if not closed.empty else 0
    candidate_table = candidates.to_html(index=False, classes="data", float_format=lambda value: f"{value:.3f}")
    result_cols = [
        "symbol",
        "name",
        "interval",
        "signal_time",
        "side",
        "status",
        "reason",
        "entry_price",
        "target_price",
        "stop_price",
        "reward_to_risk",
        "forward_exit_reason",
        "forward_return_pct",
        "forward_pnl_rupees",
        "opportunity_score",
        "opportunity_grade",
        "opportunity_pathways",
        "opportunity_notes",
    ]
    present = [col for col in result_cols if col in results.columns]
    result_table = results[present].to_html(index=False, classes="data", float_format=lambda value: f"{value:.3f}") if present else "<p>No replay rows.</p>"
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kronos Historical Opportunity Replay</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f6f7f9; color: #1f2933; }}
    header {{ padding: 24px 32px; background: #111827; color: white; }}
    main {{ padding: 24px 32px; }}
    section {{ background: white; border: 1px solid #d7dde5; border-radius: 8px; margin-bottom: 24px; padding: 16px; overflow-x: auto; }}
    table.data {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    table.data th, table.data td {{ border-bottom: 1px solid #e5eaf0; padding: 7px 8px; text-align: left; vertical-align: top; }}
    table.data th {{ background: #eef2f7; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
    .metric {{ background: #eef2f7; border-radius: 6px; padding: 12px; }}
    .metric span {{ display: block; color: #52606d; font-size: 12px; }}
    .note {{ color: #52606d; line-height: 1.45; }}
  </style>
</head>
<body>
  <header>
    <h1>Kronos Historical Opportunity Replay</h1>
    <p>As of {args.as_of_date} {args.screen_time} IST. Historical paper reconstruction only.</p>
  </header>
  <main>
    <section class="grid">
      <div class="metric"><span>Closed hypothetical setups</span><strong>{len(closed)}</strong></div>
      <div class="metric"><span>Forward target hits</span><strong>{target_hits}</strong></div>
      <div class="metric"><span>Forward stop hits</span><strong>{stop_hits}</strong></div>
      <div class="metric"><span>Forward P&L per Rs {args.starting_cash:.0f} sizing</span><strong>Rs {total_pnl:.2f}</strong></div>
    </section>
    <section><p class="note">The screen uses candles available up to the historical cutoff, then checks later candles for stop/target outcomes. No orders were placed.</p></section>
    <section><h2>Screened Candidates</h2>{candidate_table}</section>
    <section><h2>Replay Results</h2>{result_table}</section>
  </main>
</body>
</html>"""
    (run_dir / "historical_opportunity_replay.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    screen_cutoff = parse_ist_datetime(args.as_of_date, args.screen_time)
    trading_date = screen_cutoff.date()
    cutoff_clock = screen_cutoff.time()
    symbols = args.symbols if args.symbols else list(LIQUID_NSE_UNIVERSE)
    run_id = f"{datetime.now(IST).strftime('%Y%m%d_%H%M%S_%f')}_{args.as_of_date}_{args.model}_seed{args.seed}"
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    errors: list[dict] = []
    benchmark_full = None
    benchmark_screen = None
    if args.candidate_score_mode == "openbb" or args.use_inplay_selector:
        try:
            benchmark_full = fetch_5m(
                args.candidate_benchmark_symbol,
                args.period,
                args.snapshot_dir,
                args.start_date,
                args.end_date,
            )
            benchmark_screen = bars_available_at(benchmark_full, screen_cutoff)
            print(f"loaded benchmark {args.candidate_benchmark_symbol}: {len(benchmark_full)} 5m candles")
        except Exception as exc:
            print(f"benchmark unavailable {args.candidate_benchmark_symbol}: {exc}")
            errors.append(
                {
                    "stage": "benchmark_fetch",
                    "symbol": args.candidate_benchmark_symbol,
                    "interval": "5m",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    data_full: dict[str, pd.DataFrame] = {}
    candidates = []
    for symbol in symbols:
        name = LIQUID_NSE_UNIVERSE.get(symbol, symbol)
        try:
            df = fetch_5m(symbol, args.period, args.snapshot_dir, args.start_date, args.end_date)
            screen_df = bars_available_at(df, screen_cutoff)
            if screen_df.empty:
                print(f"skipped {symbol}: no candles before {screen_cutoff}")
                errors.append(
                    {
                        "stage": "screen",
                        "symbol": symbol,
                        "interval": "5m",
                        "error_type": "InsufficientHistory",
                        "message": f"No complete candles available before {screen_cutoff}",
                    }
                )
                continue
            data_full[symbol] = df
            candidates.append(score_candidate(symbol, name, screen_df, args, benchmark_screen))
            print(f"screened {symbol}: {len(screen_df)} candles through {screen_cutoff}")
        except Exception as exc:
            print(f"skipped {symbol}: {exc}")
            errors.append(
                {
                    "stage": "fetch_or_screen",
                    "symbol": symbol,
                    "interval": "5m",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    candidates.sort(key=lambda item: item.score, reverse=True)
    selected = candidates[: args.candidate_count]
    selected_df = pd.DataFrame([asdict(item) for item in selected])
    selected_df.to_csv(run_dir / "screened_candidates.csv", index=False)

    inplay_by_symbol = {}
    if args.use_inplay_selector:
        scored = []
        for candidate in selected:
            info = inplay_for_symbol(candidate.symbol, data_full[candidate.symbol], benchmark_full, trading_date, cutoff_clock, args)
            if info:
                scored.append(info)
        scored.sort(key=lambda item: item["inplay_score"], reverse=True)
        for rank, item in enumerate(scored, start=1):
            item["rank"] = rank
            inplay_by_symbol[item["symbol"]] = item
        pd.DataFrame(scored).to_csv(run_dir / "inplay_scores.csv", index=False)

    device = resolve_device(args.device)
    predictor = None
    if selected:
        print(f"loading {args.model} on {device}")
        predictor = load_model(args.model, device)

    results = []
    replayed_signal_keys: set[tuple[str, str, str]] = set()
    requested_signal_keys: set[tuple[str, str, str]] = set()
    for candidate in selected:
        if args.use_inplay_selector and candidate.symbol not in inplay_by_symbol:
            print(f"skipped {candidate.symbol}: not in play at {args.screen_time}")
            continue
        for interval in args.intervals:
            for signal_time in args.signal_times:
                cutoff = parse_ist_datetime(args.as_of_date, signal_time)
                if cutoff < screen_cutoff:
                    continue
                signal_key = (candidate.symbol, interval, signal_time)
                requested_signal_keys.add(signal_key)
                print(f"replaying {candidate.symbol} {interval} {signal_time}")
                try:
                    row = replay_one_signal(
                        predictor,
                        candidate.symbol,
                        candidate.name,
                        interval,
                        cutoff,
                        data_full[candidate.symbol],
                        inplay_by_symbol.get(candidate.symbol, {}),
                        args,
                    )
                    if row is not None:
                        results.append(row)
                        replayed_signal_keys.add(signal_key)
                    else:
                        errors.append(
                            {
                                "stage": "replay",
                                "symbol": candidate.symbol,
                                "interval": interval,
                                "signal_time": signal_time,
                                "error_type": "InsufficientHistory",
                                "message": "No replay row generated.",
                            }
                        )
                except Exception as exc:
                    errors.append(
                        {
                            "stage": "replay",
                            "symbol": candidate.symbol,
                            "interval": interval,
                            "signal_time": signal_time,
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    )
                    print(f"replay failed {candidate.symbol} {interval} {signal_time}: {exc}")

    results_df = pd.DataFrame(
        [asdict(row) for row in results],
        columns=list(ReplayResult.__dataclass_fields__),
    )
    results_df.to_csv(run_dir / "replay_results.csv", index=False)
    missing_symbols = sorted(set(symbols) - set(data_full))
    missing_signal_keys = sorted(requested_signal_keys - replayed_signal_keys)
    if not data_full or not selected or not requested_signal_keys or not replayed_signal_keys:
        run_status = "failed"
    elif errors or missing_symbols or missing_signal_keys:
        run_status = "partial"
    else:
        run_status = "completed"
    manifest = {
        "run_id": run_dir.name,
        "created_at": datetime.now(IST).isoformat(),
        "status": run_status,
        "errors": errors,
        "coverage": {
            "requested_symbols": symbols,
            "loaded_symbols": sorted(data_full),
            "missing_symbols": missing_symbols,
            "requested_signals": [
                {"symbol": symbol, "interval": interval, "signal_time": signal_time}
                for symbol, interval, signal_time in sorted(requested_signal_keys)
            ],
            "replayed_signals": [
                {"symbol": symbol, "interval": interval, "signal_time": signal_time}
                for symbol, interval, signal_time in sorted(replayed_signal_keys)
            ],
            "missing_signals": [
                {"symbol": symbol, "interval": interval, "signal_time": signal_time}
                for symbol, interval, signal_time in missing_signal_keys
            ],
        },
        "strategy_type": "historical_opportunity_replay",
        "as_of_date": args.as_of_date,
        "screen_time": args.screen_time,
        "screen_cutoff": str(screen_cutoff),
        "snapshot_dir": str(args.snapshot_dir.resolve()) if args.snapshot_dir else None,
        "start_date": args.start_date or None,
        "end_date": args.end_date or None,
        "model": args.model,
        "model_id": MODELS[args.model]["model_id"],
        "model_revision": MODELS[args.model]["model_revision"],
        "tokenizer_id": MODELS[args.model]["tokenizer_id"],
        "tokenizer_revision": MODELS[args.model]["tokenizer_revision"],
        "device": device,
        "seed": args.seed,
        "time_contract": {
            "timestamps": "bar_start",
            "context_rule": "available_at <= decision_at",
            "entry_rule": "first 5m bar_start strictly after decision_at",
            "execution_interval": "5m",
        },
        "candidate_count": args.candidate_count,
        "candidate_score_mode": args.candidate_score_mode,
        "candidate_benchmark_symbol": args.candidate_benchmark_symbol,
        "intervals": args.intervals,
        "signal_times": args.signal_times,
        "modes": args.modes,
        "min_agreement": args.min_agreement,
        "min_edge_pct": args.min_edge_pct,
        "stop_mode": args.stop_mode,
        "atr_window": args.atr_window,
        "atr_stop_multiplier": args.atr_stop_multiplier,
        "atr_target_multiplier": args.atr_target_multiplier,
        "forward_days": args.forward_days,
        "paper_only": True,
        "outputs": {
            "screened_candidates": "screened_candidates.csv",
            "inplay_scores": "inplay_scores.csv" if args.use_inplay_selector else "",
            "replay_results": "replay_results.csv",
            "report": "historical_opportunity_replay.html",
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    render_report(run_dir, selected_df, results_df, args)
    print(f"Run directory: {run_dir}")
    print(f"Report: {run_dir / 'historical_opportunity_replay.html'}")
    if not results_df.empty:
        summary_cols = [
            "symbol",
            "interval",
            "signal_time",
            "side",
            "status",
            "entry_price",
            "target_price",
            "stop_price",
            "forward_exit_reason",
            "forward_pnl_rupees",
            "opportunity_score",
        ]
        print(results_df[[col for col in summary_cols if col in results_df.columns]].to_string(index=False))
    if run_status == "failed" or (args.snapshot_dir and run_status != "completed"):
        raise RuntimeError(
            f"Historical replay coverage is {run_status}; see {run_dir / 'manifest.json'} for structured errors."
        )


if __name__ == "__main__":
    main()
