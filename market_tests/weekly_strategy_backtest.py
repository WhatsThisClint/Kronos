from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.kronos_market_test import (
    IST,
    MODELS,
    MODES,
    filter_regular_session,
    load_model,
    normalize_ohlcv,
    with_bar_availability,
)
from market_tests.opportunity_analysis import analyze_opportunity, opportunity_trade_fields


MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)

LIQUID_NSE_UNIVERSE = {
    "RELIANCE.NS": "Reliance Industries",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "INFY.NS": "Infosys",
    "TCS.NS": "TCS",
    "BHARTIARTL.NS": "Bharti Airtel",
    "SBIN.NS": "State Bank of India",
    "LT.NS": "Larsen & Toubro",
    "AXISBANK.NS": "Axis Bank",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "ITC.NS": "ITC",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "BAJFINANCE.NS": "Bajaj Finance",
    "MARUTI.NS": "Maruti Suzuki",
    "SUNPHARMA.NS": "Sun Pharma",
    "TITAN.NS": "Titan",
    "ULTRACEMCO.NS": "UltraTech Cement",
    "NTPC.NS": "NTPC",
    "POWERGRID.NS": "Power Grid",
    "ONGC.NS": "ONGC",
    "M&M.NS": "Mahindra & Mahindra",
    "TMPV.NS": "Tata Motors Passenger Vehicles",
    "TMCV.NS": "Tata Motors Commercial Vehicles",
    "ADANIENT.NS": "Adani Enterprises",
    "ADANIPORTS.NS": "Adani Ports",
    "COALINDIA.NS": "Coal India",
    "JSWSTEEL.NS": "JSW Steel",
    "TATASTEEL.NS": "Tata Steel",
    "WIPRO.NS": "Wipro",
    "TECHM.NS": "Tech Mahindra",
    "HCLTECH.NS": "HCLTech",
    "GRASIM.NS": "Grasim",
    "ASIANPAINT.NS": "Asian Paints",
    "BAJAJFINSV.NS": "Bajaj Finserv",
    "NESTLEIND.NS": "Nestle India",
    "HINDALCO.NS": "Hindalco",
    "CIPLA.NS": "Cipla",
    "DRREDDY.NS": "Dr Reddy's",
    "EICHERMOT.NS": "Eicher Motors",
    "HEROMOTOCO.NS": "Hero MotoCorp",
    "APOLLOHOSP.NS": "Apollo Hospitals",
}

INTERVAL_FREQ = {
    "5m": "5min",
    "10m": "10min",
    "15m": "15min",
    "60m": "60min",
}

HORIZON_BARS = {
    "5m": 12,
    "10m": 6,
    "15m": 4,
    "60m": 1,
}

MIN_LOOKBACK = {
    "5m": 120,
    "10m": 80,
    "15m": 60,
    "60m": 20,
}


@dataclass
class Candidate:
    symbol: str
    name: str
    trend_direction: str
    weekly_return_pct: float
    trend_consistency_pct: float
    avg_turnover_lakh: float
    score: float
    best_ma_window: int | None = None
    best_ma_score: float | None = None
    best_ma_touch_count: int | None = None
    benchmark_symbol: str | None = None
    relative_return_pct: float | None = None
    adx_14: float | None = None
    plus_di_14: float | None = None
    minus_di_14: float | None = None
    donchian_position: float | None = None
    donchian_width_pct: float | None = None
    keltner_position: float | None = None
    keltner_width_pct: float | None = None
    atr_regime_pct: float | None = None
    volatility_regime_pct: float | None = None
    screening_score_mode: str = "legacy"


@dataclass
class TradeResult:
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
    gross_return_pct: float | None
    net_return_pct: float | None
    pnl_rupees: float | None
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
    inplay_score: float | None = None
    inplay_rank: int | None = None
    inplay_relative_volume: float | None = None
    inplay_relative_strength_pct: float | None = None
    inplay_opening_return_pct: float | None = None
    inplay_selected: bool | None = None
    stability_key: str | None = None
    stability_prior_trades: int | None = None
    stability_prior_wins: int | None = None
    stability_prior_win_rate_pct: float | None = None
    stability_prior_pnl_rupees: float | None = None
    stability_prior_avg_pnl_rupees: float | None = None
    stability_passed: bool | None = None
    stability_reason: str | None = None
    stability_virtual_return_pct: float | None = None
    stability_virtual_pnl_rupees: float | None = None
    exit_policy: str | None = None
    runner_activated: bool | None = None
    runner_trailing_stop_price: float | None = None
    opportunity_score: float | None = None
    opportunity_grade: str | None = None
    opportunity_pathways: str | None = None
    opportunity_notes: str | None = None
    target_price: float | None = None
    stop_price: float | None = None
    reward_to_risk: float | None = None
    stop_distance_pct: float | None = None
    target_distance_pct: float | None = None
    entry_time: str | None = None
    horizon_exit_price: float | None = None
    horizon_exit_time: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest Kronos paper strategy on recent NSE stock candles.")
    parser.add_argument("--candidate-count", type=int, default=5)
    parser.add_argument("--symbols", nargs="*", default=[], help="Optional explicit yfinance symbols, e.g. RELIANCE.NS INFY.NS")
    parser.add_argument("--intervals", nargs="+", default=["5m", "10m", "15m", "60m"], choices=sorted(INTERVAL_FREQ))
    parser.add_argument("--signal-times", nargs="+", default=["10:30", "13:30"])
    parser.add_argument("--modes", nargs="+", default=["conservative", "balanced", "exploratory"], choices=sorted(MODES))
    parser.add_argument("--model", default="kronos-small", choices=["kronos-mini", "kronos-small", "kronos-base"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lookback", type=int, default=400)
    parser.add_argument("--min-agreement", type=int, default=2)
    parser.add_argument("--min-edge-pct", type=float, default=0.15)
    parser.add_argument("--risk-reward", type=float, default=2.0)
    parser.add_argument("--stop-mode", choices=["prediction", "atr"], default="prediction")
    parser.add_argument("--atr-window", type=int, default=14)
    parser.add_argument("--atr-stop-multiplier", type=float, default=1.0)
    parser.add_argument("--atr-target-multiplier", type=float, default=2.0)
    parser.add_argument("--exit-policy", choices=["horizon", "day-runner"], default="horizon")
    parser.add_argument("--runner-activate-min-return-pct", type=float, default=0.0)
    parser.add_argument("--runner-trailing-stop-atr-multiplier", type=float, default=1.5)
    parser.add_argument("--runner-target-atr-multiplier", type=float, default=0.0)
    parser.add_argument("--runner-exit-time", default="15:15")
    parser.add_argument("--runner-protect-breakeven", action="store_true")
    parser.add_argument("--starting-cash", type=float, default=1000.0)
    parser.add_argument("--round-trip-cost-bps", type=float, default=0.0)
    parser.add_argument("--period", default="15d")
    parser.add_argument("--snapshot-dir", type=Path, default=None, help="Read immutable 5m CSVs from this snapshot instead of the network.")
    parser.add_argument("--start-date", default="", help="Optional inclusive YYYY-MM-DD data bound.")
    parser.add_argument("--end-date", default="", help="Optional inclusive YYYY-MM-DD data bound.")
    parser.add_argument("--evaluation-start-date", default="", help="Optional inclusive YYYY-MM-DD signal-date bound.")
    parser.add_argument("--evaluation-end-date", default="", help="Optional inclusive YYYY-MM-DD signal-date bound.")
    parser.add_argument("--trading-days", type=int, default=5)
    parser.add_argument("--candidate-score-days", type=int, default=5)
    parser.add_argument("--candidate-score-mode", choices=["legacy", "openbb"], default="legacy")
    parser.add_argument("--candidate-benchmark-symbol", default="^NSEI")
    parser.add_argument("--candidate-adx-window", type=int, default=14)
    parser.add_argument("--candidate-donchian-window", type=int, default=20)
    parser.add_argument("--candidate-keltner-window", type=int, default=20)
    parser.add_argument("--candidate-keltner-atr-multiplier", type=float, default=1.5)
    parser.add_argument("--candidate-min-adx", type=float, default=15.0)
    parser.add_argument("--candidate-max-atr-regime-pct", type=float, default=2.5)
    parser.add_argument("--use-inplay-selector", action="store_true")
    parser.add_argument("--inplay-cutoff-time", default="09:45")
    parser.add_argument("--inplay-top-per-day", type=int, default=5)
    parser.add_argument("--inplay-min-score", type=float, default=3.0)
    parser.add_argument("--inplay-volume-lookback-days", type=int, default=10)
    parser.add_argument("--inplay-min-turnover-lakh", type=float, default=25.0)
    parser.add_argument("--inplay-min-abs-relative-strength-pct", type=float, default=0.15)
    parser.add_argument("--inplay-min-abs-opening-return-pct", type=float, default=0.10)
    parser.add_argument("--require-inplay-direction-alignment", action="store_true")
    parser.add_argument("--use-stability-gate", action="store_true")
    parser.add_argument("--stability-lookback-days", type=int, default=15)
    parser.add_argument("--stability-min-trades", type=int, default=4)
    parser.add_argument("--stability-min-win-rate-pct", type=float, default=45.0)
    parser.add_argument("--stability-min-pnl-rupees", type=float, default=0.0)
    parser.add_argument("--stability-min-avg-pnl-rupees", type=float, default=0.0)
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
    parser.add_argument("--orderflow-min-score", type=float, default=2.0)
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
    parser.add_argument("--output-dir", type=Path, default=ROOT / "market_runs" / "weekly_backtests")
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0"
    return device


def set_inference_seed(base_seed: int, *parts: object) -> int:
    key = "|".join([str(base_seed), *(str(part) for part in parts)])
    signal_seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little")
    np.random.seed(signal_seed)
    torch.manual_seed(signal_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(signal_seed)
    return signal_seed


def _snapshot_csv_path(snapshot_dir: Path, symbol: str) -> Path:
    for manifest_name in ("snapshot_manifest.json", "manifest.json"):
        manifest_path = snapshot_dir / manifest_name
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            relative = manifest.get("files", {}).get(symbol)
            if relative:
                path = snapshot_dir / relative
                if path.exists():
                    return path
                raise FileNotFoundError(f"Snapshot manifest points to missing file for {symbol}: {path}")
    safe_name = re.sub(r"[^A-Za-z0-9]", "_", symbol)
    candidates = [snapshot_dir / f"{safe_name}.csv", snapshot_dir / f"{safe_name.strip('_')}.csv"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Snapshot has no CSV for {symbol} in {snapshot_dir}")


def _date_bounded(df: pd.DataFrame, start_date: str = "", end_date: str = "") -> pd.DataFrame:
    out = df
    if start_date:
        out = out[out["timestamps"].dt.date >= pd.Timestamp(start_date).date()]
    if end_date:
        out = out[out["timestamps"].dt.date <= pd.Timestamp(end_date).date()]
    return out.reset_index(drop=True)


def fetch_5m(
    symbol: str,
    period: str,
    snapshot_dir: Path | None = None,
    start_date: str = "",
    end_date: str = "",
) -> pd.DataFrame:
    if snapshot_dir is not None:
        raw = pd.read_csv(_snapshot_csv_path(Path(snapshot_dir), symbol))
    else:
        raw = yf.download(symbol, period=period, interval="5m", progress=False, auto_adjust=False)
    df = normalize_ohlcv(raw)
    df = filter_regular_session(df)
    df = _date_bounded(df, start_date, end_date)
    if df.empty:
        raise RuntimeError(f"No 5m candles returned for {symbol}.")
    return with_bar_availability(df, 5)


def resample_interval(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    source = with_bar_availability(df, 5)
    if interval == "5m":
        return source

    freq = INTERVAL_FREQ[interval]
    work = source.set_index("bar_start").sort_index()
    work["_source_rows"] = 1
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "amount": "sum",
        "bar_end": "max",
        "available_at": "max",
        "_source_rows": "sum",
    }
    out = (
        work.resample(freq, origin="start_day", offset="15min", label="left", closed="left")
        .agg(agg)
        .dropna(subset=["open", "high", "low", "close"])
        .reset_index()
    )
    expected_rows = int(pd.Timedelta(freq) / pd.Timedelta(minutes=5))
    out = out[out["_source_rows"] == expected_rows].drop(columns="_source_rows").reset_index(drop=True)
    out["timestamps"] = out["bar_start"]
    return filter_regular_session(out)


def bars_available_at(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Return only candles whose complete contents were observable at cutoff."""
    if "available_at" not in df.columns:
        df = with_bar_availability(df, 5)
    cutoff_ts = pd.Timestamp(cutoff)
    return df[pd.to_datetime(df["available_at"]) <= cutoff_ts].copy()


def causal_bar_split(
    df: pd.DataFrame,
    cutoff: pd.Timestamp,
    horizon: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split context and outcomes without treating a bar start as observable data."""
    current = bars_available_at(df, cutoff)
    start_col = "bar_start" if "bar_start" in df.columns else "timestamps"
    future = df[pd.to_datetime(df[start_col]) > pd.Timestamp(cutoff)].copy()
    if horizon is not None:
        future = future.head(horizon)
    return current, future


def base_execution_frame(
    df_5m: pd.DataFrame,
    cutoff: pd.Timestamp,
    horizon_minutes: int = 60,
) -> pd.DataFrame:
    """Return executable 5m candles, beginning strictly after the decision."""
    base = resample_interval(df_5m, "5m")
    _, future = causal_bar_split(base, cutoff)
    return future.head(max(horizon_minutes // 5, 1)).reset_index(drop=True)


def aggregate_forward_frame(base_actual: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Build forecast-evaluation bars from the post-decision 5m execution tape."""
    if interval == "5m":
        return base_actual.copy().reset_index(drop=True)
    bars_per_interval = int(pd.Timedelta(INTERVAL_FREQ[interval]) / pd.Timedelta(minutes=5))
    work = base_actual.copy().reset_index(drop=True)
    work["_forward_group"] = np.arange(len(work)) // bars_per_interval
    grouped = work.groupby("_forward_group", sort=True)
    out = grouped.agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "amount": "sum",
            "bar_start": "first",
            "bar_end": "max",
            "available_at": "max",
        }
    ).reset_index(drop=True)
    out["timestamps"] = out["bar_start"]
    return out


def last_trading_dates(df: pd.DataFrame, count: int = 5) -> list[pd.Timestamp]:
    dates = pd.Series(df["timestamps"].dt.date).drop_duplicates().tolist()
    return [pd.Timestamp(d).date() for d in dates[-count:]]


def finite_float(value, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def daily_return_pct(df: pd.DataFrame, dates: list[pd.Timestamp]) -> float | None:
    window = df[df["timestamps"].dt.date.isin(dates)].copy()
    if window.empty:
        return None
    first_open = finite_float(window["open"].iloc[0])
    last_close = finite_float(window["close"].iloc[-1])
    if not first_open or last_close is None:
        return None
    return ((last_close / first_open) - 1) * 100


def directional_movement_index(df: pd.DataFrame, window: int = 14) -> dict:
    if len(df) < window + 2:
        return {"adx": None, "plus_di": None, "minus_di": None}
    work = df[["high", "low", "close"]].apply(pd.to_numeric, errors="coerce").dropna().copy()
    if len(work) < window + 2:
        return {"adx": None, "plus_di": None, "minus_di": None}

    high = work["high"]
    low = work["low"]
    close = work["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=work.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=work.index)
    true_range = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / window, adjust=False, min_periods=window).mean() / atr.replace(0, np.nan)
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx = dx.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return {
        "adx": finite_float(adx.iloc[-1]),
        "plus_di": finite_float(plus_di.iloc[-1]),
        "minus_di": finite_float(minus_di.iloc[-1]),
    }


def donchian_context(df: pd.DataFrame, window: int = 20) -> dict:
    if len(df) < window + 1:
        return {"position": None, "width_pct": None, "breakout": None}
    work = df[["high", "low", "close"]].apply(pd.to_numeric, errors="coerce").dropna().copy()
    if len(work) < window + 1:
        return {"position": None, "width_pct": None, "breakout": None}
    upper = work["high"].rolling(window).max()
    lower = work["low"].rolling(window).min()
    close = float(work["close"].iloc[-1])
    latest_upper = finite_float(upper.iloc[-1])
    latest_lower = finite_float(lower.iloc[-1])
    previous_upper = finite_float(upper.shift(1).iloc[-1])
    previous_lower = finite_float(lower.shift(1).iloc[-1])
    if latest_upper is None or latest_lower is None or close == 0:
        return {"position": None, "width_pct": None, "breakout": None}
    channel = latest_upper - latest_lower
    position = ((close - latest_lower) / channel) if channel else None
    width_pct = (channel / close) * 100 if close else None
    breakout = None
    if previous_upper is not None and previous_lower is not None:
        if close >= previous_upper:
            breakout = "UP"
        elif close <= previous_lower:
            breakout = "DOWN"
    return {"position": finite_float(position), "width_pct": finite_float(width_pct), "breakout": breakout}


def keltner_context(df: pd.DataFrame, window: int = 20, atr_multiplier: float = 1.5) -> dict:
    if len(df) < window + 1:
        return {"position": None, "width_pct": None}
    work = df[["high", "low", "close"]].apply(pd.to_numeric, errors="coerce").dropna().copy()
    if len(work) < window + 1:
        return {"position": None, "width_pct": None}
    typical = (work["high"] + work["low"] + work["close"]) / 3
    center = typical.ewm(span=window, adjust=False, min_periods=window).mean()
    high = work["high"]
    low = work["low"]
    close = work["close"]
    true_range = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    latest_center = finite_float(center.iloc[-1])
    latest_atr = finite_float(atr.iloc[-1])
    latest_close = finite_float(close.iloc[-1])
    if latest_center is None or latest_atr is None or latest_close in {None, 0}:
        return {"position": None, "width_pct": None}
    upper = latest_center + atr_multiplier * latest_atr
    lower = latest_center - atr_multiplier * latest_atr
    width = upper - lower
    position = (latest_close - lower) / width if width else None
    width_pct = (width / latest_close) * 100 if latest_close else None
    return {"position": finite_float(position), "width_pct": finite_float(width_pct)}


def realized_volatility_pct(df: pd.DataFrame, rows: int = 78) -> float | None:
    returns = pd.to_numeric(df["close"], errors="coerce").pct_change().dropna().tail(rows)
    if len(returns) < 5:
        return None
    return finite_float(returns.std() * math.sqrt(len(returns)) * 100)


def score_openbb_candidate(
    weekly_return_pct: float,
    consistency: float,
    turnover_score: float,
    best_ma: dict,
    relative_return_pct: float | None,
    adx: float | None,
    plus_di: float | None,
    minus_di: float | None,
    donchian: dict,
    keltner: dict,
    atr_regime_pct: float | None,
    volatility_regime_pct: float | None,
    args: argparse.Namespace,
) -> float:
    direction = "UP" if weekly_return_pct >= 0 else "DOWN"
    score = 0.0
    score += min(abs(weekly_return_pct), 8.0) * (0.6 + consistency / 120)
    score += 0.15 * turnover_score

    if relative_return_pct is not None:
        score += min(abs(relative_return_pct), 6.0) * 1.25
        if (direction == "UP" and relative_return_pct > 0) or (direction == "DOWN" and relative_return_pct < 0):
            score += 0.75

    if adx is not None:
        score += min(adx / max(args.candidate_min_adx, 1.0), 2.0)
        if adx < args.candidate_min_adx:
            score -= 0.75
    if plus_di is not None and minus_di is not None:
        if (direction == "UP" and plus_di > minus_di) or (direction == "DOWN" and minus_di > plus_di):
            score += 0.75

    donchian_position = donchian.get("position")
    if donchian_position is not None:
        if direction == "UP":
            score += max(0.0, min(donchian_position, 1.25)) * 1.25
        else:
            score += max(0.0, min(1 - donchian_position, 1.25)) * 1.25
    if donchian.get("breakout") == direction:
        score += 0.75

    keltner_position = keltner.get("position")
    if keltner_position is not None:
        if direction == "UP":
            score += max(0.0, min(keltner_position, 1.25)) * 0.75
        else:
            score += max(0.0, min(1 - keltner_position, 1.25)) * 0.75

    if best_ma.get("score") is not None:
        score += min(float(best_ma.get("score", 0.0)), 4.0) * 0.25
    if best_ma.get("touch_count"):
        score += min(float(best_ma["touch_count"]), 8.0) * 0.05

    if atr_regime_pct is not None:
        if 0.10 <= atr_regime_pct <= args.candidate_max_atr_regime_pct:
            score += 0.75
        else:
            score -= 0.75
    if volatility_regime_pct is not None:
        if 0.15 <= volatility_regime_pct <= 3.5:
            score += 0.50
        elif volatility_regime_pct > 6.0:
            score -= 0.50
    return float(score)


def score_candidate(
    symbol: str,
    name: str,
    df: pd.DataFrame,
    args: argparse.Namespace,
    benchmark_df: pd.DataFrame | None = None,
) -> Candidate:
    dates = last_trading_dates(df, args.candidate_score_days)
    week = df[df["timestamps"].dt.date.isin(dates)].copy()
    first_open = float(week["open"].iloc[0])
    last_close = float(week["close"].iloc[-1])
    weekly_return_pct = ((last_close / first_open) - 1) * 100
    sign = 1 if weekly_return_pct >= 0 else -1
    close_moves = week["close"].diff().dropna()
    consistency = float((np.sign(close_moves) == sign).mean() * 100) if len(close_moves) else 0.0
    turnover = float((week["close"] * week["volume"]).replace([np.inf, -np.inf], np.nan).dropna().mean() / 100000)
    turnover_score = math.log1p(max(turnover, 0))
    score = abs(weekly_return_pct) * (0.5 + consistency / 100) + 0.05 * turnover_score
    best_ma = discover_best_moving_average(df, args.ma_windows, args.ma_touch_tolerance_pct)
    relative_return_pct = None
    if benchmark_df is not None:
        benchmark_return_pct = daily_return_pct(benchmark_df, dates)
        if benchmark_return_pct is not None:
            relative_return_pct = weekly_return_pct - benchmark_return_pct
    dmi = directional_movement_index(week, args.candidate_adx_window)
    donchian = donchian_context(week, args.candidate_donchian_window)
    keltner = keltner_context(week, args.candidate_keltner_window, args.candidate_keltner_atr_multiplier)
    atr = average_true_range(week, args.atr_window)
    atr_regime_pct = (atr / last_close) * 100 if last_close else None
    volatility_regime = realized_volatility_pct(week)
    if args.candidate_score_mode == "openbb":
        score = score_openbb_candidate(
            weekly_return_pct,
            consistency,
            turnover_score,
            best_ma,
            relative_return_pct,
            dmi["adx"],
            dmi["plus_di"],
            dmi["minus_di"],
            donchian,
            keltner,
            atr_regime_pct,
            volatility_regime,
            args,
        )
    return Candidate(
        symbol=symbol,
        name=name,
        trend_direction="UP" if weekly_return_pct >= 0 else "DOWN",
        weekly_return_pct=weekly_return_pct,
        trend_consistency_pct=consistency,
        avg_turnover_lakh=turnover,
        score=score,
        best_ma_window=best_ma["window"],
        best_ma_score=best_ma["score"],
        best_ma_touch_count=best_ma["touch_count"],
        benchmark_symbol=args.candidate_benchmark_symbol if benchmark_df is not None else None,
        relative_return_pct=relative_return_pct,
        adx_14=dmi["adx"],
        plus_di_14=dmi["plus_di"],
        minus_di_14=dmi["minus_di"],
        donchian_position=donchian["position"],
        donchian_width_pct=donchian["width_pct"],
        keltner_position=keltner["position"],
        keltner_width_pct=keltner["width_pct"],
        atr_regime_pct=atr_regime_pct,
        volatility_regime_pct=volatility_regime,
        screening_score_mode=args.candidate_score_mode,
    )


def fetch_candidate_data(
    symbols: list[str],
    period: str,
    args: argparse.Namespace,
    errors: list[dict] | None = None,
) -> dict[str, pd.DataFrame]:
    data: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            data[symbol] = fetch_5m(
                symbol,
                period,
                getattr(args, "snapshot_dir", None),
                getattr(args, "start_date", ""),
                getattr(args, "end_date", ""),
            )
            print(f"loaded {symbol}: {len(data[symbol])} 5m candles")
        except Exception as exc:
            print(f"skipped {symbol}: {exc}")
            if errors is not None:
                errors.append(
                    {
                        "stage": "fetch",
                        "symbol": symbol,
                        "interval": "5m",
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )
    return data


def screen_candidates(symbols: list[str], period: str, args: argparse.Namespace) -> tuple[list[Candidate], dict[str, pd.DataFrame]]:
    """Compatibility helper for a single present-time screen.

    Historical backtests use ``build_point_in_time_candidate_schedule`` instead.
    """
    data = fetch_candidate_data(symbols, period, args)
    candidates = []
    benchmark_df = None
    if args.candidate_score_mode == "openbb":
        try:
            benchmark_df = fetch_5m(
                args.candidate_benchmark_symbol,
                period,
                getattr(args, "snapshot_dir", None),
                getattr(args, "start_date", ""),
                getattr(args, "end_date", ""),
            )
            print(f"loaded benchmark {args.candidate_benchmark_symbol}: {len(benchmark_df)} 5m candles")
        except Exception as exc:
            print(f"benchmark unavailable {args.candidate_benchmark_symbol}: {exc}")
    for symbol, df in data.items():
        name = LIQUID_NSE_UNIVERSE.get(symbol, symbol)
        try:
            candidates.append(score_candidate(symbol, name, df, args, benchmark_df))
            print(f"screened {symbol}: {len(df)} 5m candles")
        except Exception as exc:
            print(f"skipped {symbol}: {exc}")
    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates, data


def rank_candidates_at(
    data: dict[str, pd.DataFrame],
    args: argparse.Namespace,
    cutoff: pd.Timestamp,
    benchmark_df: pd.DataFrame | None = None,
) -> list[Candidate]:
    """Score the universe using only candles available by a historical cutoff."""
    benchmark_context = bars_available_at(benchmark_df, cutoff) if benchmark_df is not None else None
    candidates: list[Candidate] = []
    for symbol, full_df in data.items():
        context = bars_available_at(full_df, cutoff)
        if context.empty:
            continue
        try:
            candidates.append(
                score_candidate(
                    symbol,
                    LIQUID_NSE_UNIVERSE.get(symbol, symbol),
                    context,
                    args,
                    benchmark_context,
                )
            )
        except (IndexError, ValueError):
            continue
    return sorted(candidates, key=lambda item: item.score, reverse=True)


def build_point_in_time_candidate_schedule(
    data: dict[str, pd.DataFrame],
    args: argparse.Namespace,
    benchmark_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[object, list[Candidate]]]:
    """Choose each day's candidates before the session opens.

    This prevents a final-period screen from deciding which symbols supposedly
    traded on earlier days.
    """
    trading_dates = sorted(
        {
            value
            for df in data.values()
            for value in pd.Series(df["timestamps"].dt.date).drop_duplicates().tolist()
        }
    )
    evaluation_start = getattr(args, "evaluation_start_date", "")
    evaluation_end = getattr(args, "evaluation_end_date", "")
    if evaluation_start:
        trading_dates = [value for value in trading_dates if value >= pd.Timestamp(evaluation_start).date()]
    if evaluation_end:
        trading_dates = [value for value in trading_dates if value <= pd.Timestamp(evaluation_end).date()]
    trading_dates = trading_dates[-args.trading_days :]
    rows: list[dict] = []
    schedule: dict[object, list[Candidate]] = {}
    for trading_date in trading_dates:
        cutoff = pd.Timestamp(datetime.combine(trading_date, MARKET_OPEN), tz=IST)
        ranked = rank_candidates_at(data, args, cutoff, benchmark_df)
        selected = ranked[: args.candidate_count]
        schedule[trading_date] = selected
        selected_symbols = {item.symbol for item in selected}
        for rank, candidate in enumerate(ranked, start=1):
            rows.append(
                {
                    "trading_date": str(trading_date),
                    "screen_cutoff": str(cutoff),
                    "rank": rank,
                    "selected": candidate.symbol in selected_symbols,
                    **asdict(candidate),
                }
            )
    return pd.DataFrame(rows), schedule


def early_window_for_date(df: pd.DataFrame, trading_date, cutoff_clock: time) -> pd.DataFrame:
    day = df[df["timestamps"].dt.date == trading_date].copy()
    if day.empty:
        return day
    cutoff = pd.Timestamp(datetime.combine(trading_date, cutoff_clock), tz=IST)
    return bars_available_at(day, cutoff)


def previous_day_close(df: pd.DataFrame, trading_date) -> float | None:
    previous = df[df["timestamps"].dt.date < trading_date].copy()
    if previous.empty:
        return None
    return finite_float(previous.sort_values("timestamps")["close"].iloc[-1])


def early_volume_baseline(df: pd.DataFrame, trading_date, cutoff_clock: time, lookback_days: int) -> float | None:
    dates = [date for date in pd.Series(df["timestamps"].dt.date).drop_duplicates().tolist() if date < trading_date]
    volumes = []
    for date in dates[-lookback_days:]:
        window = early_window_for_date(df, date, cutoff_clock)
        if not window.empty:
            volumes.append(float(pd.to_numeric(window["volume"], errors="coerce").fillna(0.0).sum()))
    if not volumes:
        return None
    baseline = float(pd.Series(volumes).replace(0, pd.NA).dropna().mean())
    return baseline if math.isfinite(baseline) and baseline > 0 else None


def intraday_benchmark_return(benchmark_df: pd.DataFrame | None, trading_date, cutoff_clock: time) -> float | None:
    if benchmark_df is None:
        return None
    window = early_window_for_date(benchmark_df, trading_date, cutoff_clock)
    if window.empty:
        return None
    open_price = finite_float(window["open"].iloc[0])
    close_price = finite_float(window["close"].iloc[-1])
    if not open_price or close_price is None:
        return None
    return ((close_price / open_price) - 1) * 100


def score_inplay_row(
    opening_return_pct: float,
    relative_strength_pct: float | None,
    relative_volume: float | None,
    opening_range_pct: float,
    vwap_distance_pct: float,
    turnover_lakh: float,
    gap_pct: float | None,
    args: argparse.Namespace,
) -> float:
    score = 0.0
    abs_opening_return = abs(opening_return_pct)
    score += min(abs_opening_return / max(args.inplay_min_abs_opening_return_pct, 1e-9), 3.0)

    if relative_strength_pct is not None:
        score += min(abs(relative_strength_pct) / max(args.inplay_min_abs_relative_strength_pct, 1e-9), 3.0)
        if opening_return_pct and relative_strength_pct and (opening_return_pct > 0) == (relative_strength_pct > 0):
            score += 0.75

    if relative_volume is not None:
        if relative_volume >= 2.0:
            score += 2.0
        elif relative_volume >= 1.5:
            score += 1.5
        elif relative_volume >= 1.0:
            score += 0.75

    if 0.20 <= opening_range_pct <= 2.50:
        score += 0.75
    elif opening_range_pct > 4.0:
        score -= 0.50

    if abs(vwap_distance_pct) >= 0.10 and (opening_return_pct > 0) == (vwap_distance_pct > 0):
        score += 0.75
    if turnover_lakh >= args.inplay_min_turnover_lakh:
        score += min(math.log1p(turnover_lakh / max(args.inplay_min_turnover_lakh, 1e-9)), 1.5)
    if gap_pct is not None and abs(gap_pct) >= 0.10 and (opening_return_pct > 0) == (gap_pct > 0):
        score += 0.50
    return float(score)


def build_inplay_selector(
    selected: list[Candidate],
    data: dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame | None,
    args: argparse.Namespace,
    candidate_schedule: dict[object, list[Candidate]] | None = None,
) -> tuple[pd.DataFrame, dict[tuple[str, object], dict]]:
    cutoff_clock = datetime.strptime(args.inplay_cutoff_time, "%H:%M").time()
    rows = []
    all_dates = (
        sorted(candidate_schedule)
        if candidate_schedule is not None
        else sorted(
            {
                date
                for candidate in selected
                for date in pd.Series(data[candidate.symbol]["timestamps"].dt.date).drop_duplicates().tolist()[-args.trading_days :]
            }
        )
    )
    for trading_date in all_dates:
        benchmark_return_pct = intraday_benchmark_return(benchmark_df, trading_date, cutoff_clock)
        day_candidates = candidate_schedule.get(trading_date, []) if candidate_schedule is not None else selected
        for candidate in day_candidates:
            df = data[candidate.symbol]
            window = early_window_for_date(df, trading_date, cutoff_clock)
            if window.empty:
                continue
            open_price = finite_float(window["open"].iloc[0])
            close_price = finite_float(window["close"].iloc[-1])
            high_price = finite_float(window["high"].max())
            low_price = finite_float(window["low"].min())
            if not open_price or close_price is None or high_price is None or low_price is None:
                continue
            volume = float(pd.to_numeric(window["volume"], errors="coerce").fillna(0.0).sum())
            turnover_lakh = float((pd.to_numeric(window["close"], errors="coerce") * pd.to_numeric(window["volume"], errors="coerce")).fillna(0.0).sum() / 100000)
            baseline_volume = early_volume_baseline(df, trading_date, cutoff_clock, args.inplay_volume_lookback_days)
            relative_volume_value = (volume / baseline_volume) if baseline_volume else None
            opening_return_pct = ((close_price / open_price) - 1) * 100
            opening_range_pct = ((high_price - low_price) / open_price) * 100 if open_price else 0.0
            previous_close = previous_day_close(df, trading_date)
            gap_pct = ((open_price / previous_close) - 1) * 100 if previous_close else None
            typical = (window["high"] + window["low"] + window["close"]) / 3
            vol = window["volume"].replace(0, pd.NA)
            if vol.notna().sum() > 0:
                vwap = finite_float((typical * vol).sum() / vol.sum())
            else:
                vwap = finite_float(typical.mean())
            vwap_distance_pct = ((close_price - vwap) / vwap) * 100 if vwap else 0.0
            relative_strength_pct = opening_return_pct - benchmark_return_pct if benchmark_return_pct is not None else None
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
            rows.append(
                {
                    "trading_date": str(trading_date),
                    "symbol": candidate.symbol,
                    "name": candidate.name,
                    "cutoff_time": args.inplay_cutoff_time,
                    "direction": direction,
                    "inplay_score": score,
                    "opening_return_pct": opening_return_pct,
                    "benchmark_return_pct": benchmark_return_pct,
                    "relative_strength_pct": relative_strength_pct,
                    "early_volume": volume,
                    "baseline_early_volume": baseline_volume,
                    "relative_volume": relative_volume_value,
                    "opening_range_pct": opening_range_pct,
                    "vwap_distance_pct": vwap_distance_pct,
                    "turnover_lakh": turnover_lakh,
                    "gap_pct": gap_pct,
                    "selected": False,
                    "rank": None,
                }
            )

    scores = pd.DataFrame(rows)
    if scores.empty:
        return scores, {}
    selected_map: dict[tuple[str, object], dict] = {}
    ranked_frames = []
    for trading_date, group in scores.groupby("trading_date"):
        ranked = group.sort_values(["inplay_score", "turnover_lakh"], ascending=False).copy()
        eligible = ranked[ranked["inplay_score"] >= args.inplay_min_score].head(args.inplay_top_per_day).copy()
        ranked.loc[:, "rank"] = range(1, len(ranked) + 1)
        ranked.loc[:, "selected"] = ranked["symbol"].isin(set(eligible["symbol"]))
        ranked_frames.append(ranked)
        for _, row in ranked[ranked["selected"]].iterrows():
            selected_map[(row["symbol"], pd.Timestamp(row["trading_date"]).date())] = row.to_dict()
    return pd.concat(ranked_frames, ignore_index=True), selected_map


def inplay_direction_aligned(side: str, inplay_info: dict) -> bool:
    direction = inplay_info.get("direction")
    if direction == "UP":
        return side == "LONG"
    if direction == "DOWN":
        return side == "SHORT"
    return False


def stability_gate_key(symbol: str, interval: str) -> str:
    return f"{symbol}|{interval}"


def evaluate_stability_gate(
    history: dict[str, list[dict]],
    key: str,
    cutoff: pd.Timestamp,
    args: argparse.Namespace,
) -> dict:
    if not getattr(args, "use_stability_gate", False):
        return {
            "key": key,
            "passed": True,
            "reason": "DISABLED",
            "prior_trades": None,
            "prior_wins": None,
            "prior_win_rate_pct": None,
            "prior_pnl_rupees": None,
            "prior_avg_pnl_rupees": None,
        }

    cutoff_ts = pd.Timestamp(cutoff)
    lookback_days = max(int(getattr(args, "stability_lookback_days", 0)), 0)
    start_ts = cutoff_ts - pd.Timedelta(days=lookback_days) if lookback_days else None
    prior = []
    for row in history.get(key, []):
        signal_time = pd.Timestamp(row["signal_time"])
        outcome_available_at = pd.Timestamp(row.get("outcome_available_at", signal_time))
        if outcome_available_at >= cutoff_ts:
            continue
        if start_ts is not None and outcome_available_at < start_ts:
            continue
        prior.append(row)

    prior_trades = len(prior)
    prior_wins = int(sum(float(row["pnl_rupees"]) > 0 for row in prior))
    prior_pnl = float(sum(float(row["pnl_rupees"]) for row in prior))
    prior_win_rate = (prior_wins / prior_trades * 100) if prior_trades else None
    prior_avg = (prior_pnl / prior_trades) if prior_trades else None

    reasons = []
    min_trades = int(getattr(args, "stability_min_trades", 0))
    min_win_rate = float(getattr(args, "stability_min_win_rate_pct", 0.0))
    min_pnl = float(getattr(args, "stability_min_pnl_rupees", 0.0))
    min_avg = float(getattr(args, "stability_min_avg_pnl_rupees", 0.0))

    if prior_trades < min_trades:
        reasons.append(f"WARMUP_{prior_trades}_OF_{min_trades}")
    if prior_trades and prior_win_rate is not None and prior_win_rate < min_win_rate:
        reasons.append(f"WINRATE_{prior_win_rate:.1f}_LT_{min_win_rate:.1f}")
    if prior_trades and prior_pnl < min_pnl:
        reasons.append(f"PNL_{prior_pnl:.2f}_LT_{min_pnl:.2f}")
    if prior_trades and prior_avg is not None and prior_avg < min_avg:
        reasons.append(f"AVG_{prior_avg:.2f}_LT_{min_avg:.2f}")

    return {
        "key": key,
        "passed": not reasons,
        "reason": "PASS" if not reasons else "+".join(reasons),
        "prior_trades": prior_trades,
        "prior_wins": prior_wins,
        "prior_win_rate_pct": prior_win_rate,
        "prior_pnl_rupees": prior_pnl,
        "prior_avg_pnl_rupees": prior_avg,
    }


def record_stability_observation(
    history: dict[str, list[dict]],
    key: str,
    cutoff: pd.Timestamp,
    pnl_rupees: float,
    outcome_available_at: pd.Timestamp | str | None = None,
) -> None:
    available_at = pd.Timestamp(outcome_available_at) if outcome_available_at is not None else pd.Timestamp(cutoff)
    history.setdefault(key, []).append(
        {
            "signal_time": pd.Timestamp(cutoff),
            "outcome_available_at": available_at,
            "pnl_rupees": float(pnl_rupees),
        }
    )


def cutoff_datetimes(
    df: pd.DataFrame,
    signal_times: list[str],
    trading_days: int = 5,
    evaluation_start_date: str = "",
    evaluation_end_date: str = "",
) -> list[pd.Timestamp]:
    dates = last_trading_dates(df, trading_days)
    if evaluation_start_date or evaluation_end_date:
        dates = sorted(pd.Series(df["timestamps"].dt.date).drop_duplicates().tolist())
        if evaluation_start_date:
            dates = [value for value in dates if value >= pd.Timestamp(evaluation_start_date).date()]
        if evaluation_end_date:
            dates = [value for value in dates if value <= pd.Timestamp(evaluation_end_date).date()]
        dates = dates[-trading_days:]
    times = [datetime.strptime(item, "%H:%M").time() for item in signal_times]
    cutoffs = []
    for date in dates:
        for signal_time in times:
            cutoffs.append(pd.Timestamp(datetime.combine(date, signal_time), tz=IST))
    return sorted(cutoffs)


def candle_observable_time(row: pd.Series) -> pd.Timestamp:
    for column in ("available_at", "bar_end", "timestamps"):
        value = row.get(column)
        if value is not None and not pd.isna(value):
            return pd.Timestamp(value)
    raise ValueError("Candle has no observable timestamp.")


def evaluate_actual(side: str, entry: float, target_points: float, stop_points: float, actual: pd.DataFrame) -> tuple[float, str, str]:
    side_mult = 1 if side == "LONG" else -1
    target = entry + side_mult * target_points
    stop = entry - side_mult * stop_points
    exit_price = float(actual["close"].iloc[-1])
    exit_time = str(candle_observable_time(actual.iloc[-1]))
    exit_reason = "HORIZON"

    for _, row in actual.iterrows():
        open_price = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        if side == "LONG":
            stop_hit = low <= stop
            target_hit = high >= target
            stop_fill = min(open_price, stop)
        else:
            stop_hit = high >= stop
            target_hit = low <= target
            stop_fill = max(open_price, stop)

        if stop_hit and target_hit:
            return stop_fill, str(candle_observable_time(row)), "STOP_AND_TARGET_SAME_CANDLE_STOP_FIRST"
        if stop_hit:
            return stop_fill, str(candle_observable_time(row)), "STOP"
        if target_hit:
            return target, str(candle_observable_time(row)), "TARGET"
    return exit_price, exit_time, exit_reason


def filter_runner_actual(df: pd.DataFrame, cutoff: pd.Timestamp, runner_exit_time: str) -> pd.DataFrame:
    exit_clock = datetime.strptime(runner_exit_time, "%H:%M").time()
    exit_at = pd.Timestamp(datetime.combine(cutoff.date(), exit_clock), tz=IST)
    start_col = "bar_start" if "bar_start" in df.columns else "timestamps"
    same_day = df[(df[start_col] > cutoff) & (df[start_col].dt.date == cutoff.date())].copy()
    if same_day.empty:
        return same_day
    availability = same_day["available_at"] if "available_at" in same_day.columns else same_day["timestamps"]
    return same_day[pd.to_datetime(availability) <= exit_at].copy()


def outcome_availability(actual: pd.DataFrame, exit_time: str | pd.Timestamp) -> pd.Timestamp:
    """Conservatively mark a candle-derived outcome known at that candle's close."""
    exit_ts = pd.Timestamp(exit_time)
    if "available_at" not in actual.columns:
        return exit_ts
    available = pd.to_datetime(actual["available_at"])
    if bool((available == exit_ts).any()):
        return exit_ts
    matching = actual[pd.to_datetime(actual["timestamps"]) == exit_ts]
    if not matching.empty:
        return pd.Timestamp(matching["available_at"].iloc[-1])
    return pd.Timestamp(actual["available_at"].max())


def evaluate_day_runner(
    side: str,
    entry: float,
    target_points: float,
    stop_points: float,
    initial_actual: pd.DataFrame,
    runner_actual: pd.DataFrame,
    context: pd.DataFrame,
    args: argparse.Namespace,
) -> dict:
    side_mult = 1 if side == "LONG" else -1
    initial_exit_price, initial_exit_time, initial_exit_reason = evaluate_actual(
        side,
        entry,
        target_points,
        stop_points,
        initial_actual,
    )
    if initial_exit_reason.startswith("STOP"):
        return {
            "exit_price": initial_exit_price,
            "exit_time": initial_exit_time,
            "exit_reason": initial_exit_reason,
            "runner_activated": False,
            "runner_trailing_stop_price": None,
        }

    initial_return_pct = ((initial_exit_price - entry) * side_mult / entry) * 100
    if initial_return_pct < args.runner_activate_min_return_pct:
        return {
            "exit_price": initial_exit_price,
            "exit_time": initial_exit_time,
            "exit_reason": "HORIZON_NOT_RUNNER_PROFIT",
            "runner_activated": False,
            "runner_trailing_stop_price": None,
        }

    initial_exit_ts = pd.Timestamp(initial_exit_time)
    runner_availability = (
        pd.to_datetime(runner_actual["available_at"])
        if "available_at" in runner_actual
        else (
            pd.to_datetime(runner_actual["bar_end"])
            if "bar_end" in runner_actual
            else pd.to_datetime(runner_actual["timestamps"])
        )
    )
    remaining = runner_actual[runner_availability > initial_exit_ts].copy()
    if remaining.empty:
        return {
            "exit_price": initial_exit_price,
            "exit_time": initial_exit_time,
            "exit_reason": "RUNNER_NO_REMAINING_BARS",
            "runner_activated": True,
            "runner_trailing_stop_price": None,
        }

    atr = average_true_range(context, args.atr_window)
    trailing_points = atr * args.runner_trailing_stop_atr_multiplier if atr > 0 else stop_points
    runner_target_points = atr * args.runner_target_atr_multiplier if atr > 0 and args.runner_target_atr_multiplier > 0 else None
    runner_target = entry + side_mult * runner_target_points if runner_target_points else None

    best_favorable = float(initial_exit_price)
    if side == "LONG":
        trailing_stop = best_favorable - trailing_points
        if args.runner_protect_breakeven:
            trailing_stop = max(entry, trailing_stop)
    else:
        trailing_stop = best_favorable + trailing_points
        if args.runner_protect_breakeven:
            trailing_stop = min(entry, trailing_stop)

    for _, row in remaining.iterrows():
        open_price = float(row["open"])
        high = float(row["high"])
        low = float(row["low"])
        timestamp = str(candle_observable_time(row))
        if side == "LONG":
            stop_hit = low <= trailing_stop
            target_hit = runner_target is not None and high >= runner_target
            stop_fill = min(open_price, trailing_stop)
        else:
            stop_hit = high >= trailing_stop
            target_hit = runner_target is not None and low <= runner_target
            stop_fill = max(open_price, trailing_stop)

        if stop_hit and target_hit:
            return {
                "exit_price": stop_fill,
                "exit_time": timestamp,
                "exit_reason": "RUNNER_STOP_AND_TARGET_SAME_CANDLE_STOP_FIRST",
                "runner_activated": True,
                "runner_trailing_stop_price": trailing_stop,
            }
        if stop_hit:
            return {
                "exit_price": stop_fill,
                "exit_time": timestamp,
                "exit_reason": "RUNNER_TRAILING_STOP",
                "runner_activated": True,
                "runner_trailing_stop_price": trailing_stop,
            }
        if target_hit:
            return {
                "exit_price": runner_target,
                "exit_time": timestamp,
                "exit_reason": "RUNNER_TARGET",
                "runner_activated": True,
                "runner_trailing_stop_price": trailing_stop,
            }

        if side == "LONG":
            best_favorable = max(best_favorable, high)
            trailing_stop = best_favorable - trailing_points
            if args.runner_protect_breakeven:
                trailing_stop = max(entry, trailing_stop)
        else:
            best_favorable = min(best_favorable, low)
            trailing_stop = best_favorable + trailing_points
            if args.runner_protect_breakeven:
                trailing_stop = min(entry, trailing_stop)

    last = remaining.iloc[-1]
    return {
        "exit_price": float(last["close"]),
        "exit_time": str(candle_observable_time(last)),
        "exit_reason": "RUNNER_DAY_CLOSE",
        "runner_activated": True,
        "runner_trailing_stop_price": trailing_stop,
    }


def average_true_range(df: pd.DataFrame, window: int) -> float:
    if len(df) < 2:
        return 0.0
    high_low = df["high"] - df["low"]
    high_prev_close = (df["high"] - df["close"].shift(1)).abs()
    low_prev_close = (df["low"] - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    atr = true_range.rolling(window).mean().iloc[-1]
    if pd.isna(atr):
        atr = true_range.tail(min(window, len(true_range))).mean()
    return float(atr) if not pd.isna(atr) else 0.0


def relative_strength_index(values: pd.Series, window: int = 14) -> float | None:
    series = pd.to_numeric(values, errors="coerce").dropna()
    if len(series) < window + 1:
        return None
    delta = series.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / window, adjust=False, min_periods=window).mean().iloc[-1]
    avg_loss = losses.ewm(alpha=1 / window, adjust=False, min_periods=window).mean().iloc[-1]
    if pd.isna(avg_gain) or pd.isna(avg_loss):
        return None
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100 - (100 / (1 + rs)))


def macd_histogram_pct(values: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> float | None:
    series = pd.to_numeric(values, errors="coerce").dropna()
    if len(series) < slow + signal:
        return None
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    close = float(series.iloc[-1])
    if close == 0 or pd.isna(hist.iloc[-1]):
        return None
    return float((hist.iloc[-1] / close) * 100)


def relative_volume(values: pd.Series, window: int = 20) -> float | None:
    series = pd.to_numeric(values, errors="coerce").replace(0, np.nan).dropna()
    if len(series) < window + 1:
        return None
    latest = float(series.iloc[-1])
    baseline = float(series.iloc[-window - 1 : -1].mean())
    if baseline <= 0 or pd.isna(baseline):
        return None
    return float(latest / baseline)


def stop_target_points(context: pd.DataFrame, context_close: float, median_final: float, args: argparse.Namespace) -> tuple[float, float, str]:
    predicted_distance = abs(median_final - context_close)
    if args.stop_mode == "prediction":
        target_points = predicted_distance
        stop_points = target_points / args.risk_reward if args.risk_reward else target_points
        return target_points, stop_points, "prediction"

    atr = average_true_range(context, args.atr_window)
    if atr <= 0:
        target_points = predicted_distance
        stop_points = target_points / args.risk_reward if args.risk_reward else target_points
        return target_points, stop_points, "prediction_fallback_no_atr"

    stop_points = atr * args.atr_stop_multiplier
    target_points = atr * args.atr_target_multiplier
    return target_points, stop_points, f"atr_{args.atr_window}"


def classify_move(move_pct: float, min_edge_pct: float) -> str:
    if move_pct >= min_edge_pct:
        return "LONG"
    if move_pct <= -min_edge_pct:
        return "SHORT"
    return "FLAT"


def actual_prediction_stats(
    context_close: float,
    median_final: float,
    actual: pd.DataFrame,
    side: str,
    min_edge_pct: float,
) -> dict:
    predicted_move_pct = ((median_final - context_close) / context_close) * 100 if context_close else 0.0
    actual_final = float(actual["close"].iloc[-1]) if not actual.empty else None
    actual_move_pct = ((actual_final - context_close) / context_close) * 100 if actual_final is not None and context_close else None
    actual_direction = classify_move(actual_move_pct, min_edge_pct) if actual_move_pct is not None else None
    direction_correct = None
    if actual_direction is not None:
        direction_correct = (actual_direction == "FLAT") if side == "NONE" else side == actual_direction
    prediction_error_pct = predicted_move_pct - actual_move_pct if actual_move_pct is not None else None
    return {
        "predicted_move_pct": float(predicted_move_pct),
        "actual_final_close": actual_final,
        "actual_move_pct": actual_move_pct,
        "actual_direction": actual_direction,
        "direction_correct": direction_correct,
        "prediction_error_pct": prediction_error_pct,
    }


def predict_modes(predictor, context: pd.DataFrame, actual: pd.DataFrame, modes: list[str]) -> list[dict]:
    x_df = context[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
    x_timestamp = pd.Series(context["timestamps"].reset_index(drop=True), name="timestamps")
    y_timestamp = pd.Series(actual["timestamps"].reset_index(drop=True), name="timestamps")
    pred_len = len(actual)
    rows = []

    for mode in modes:
        params = MODES[mode]
        with torch.no_grad():
            pred_df = predictor.predict(
                df=x_df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=params["T"],
                top_k=params["top_k"],
                top_p=params["top_p"],
                sample_count=params["sample_count"],
                verbose=False,
            )
        rows.append({"mode": mode, "final_close": float(pred_df["close"].iloc[-1])})
    return rows


def choose_trade(predictions: list[dict], context_close: float, min_edge_pct: float, min_agreement: int) -> tuple[str, list[dict], str]:
    for row in predictions:
        move_pct = ((row["final_close"] - context_close) / context_close) * 100
        row["move_pct"] = move_pct
        if move_pct >= min_edge_pct:
            row["direction"] = "LONG"
        elif move_pct <= -min_edge_pct:
            row["direction"] = "SHORT"
        else:
            row["direction"] = "FLAT"

    long_rows = [row for row in predictions if row["direction"] == "LONG"]
    short_rows = [row for row in predictions if row["direction"] == "SHORT"]
    chosen = long_rows if len(long_rows) >= len(short_rows) else short_rows
    side = "LONG" if chosen is long_rows else "SHORT"
    if len(chosen) < min_agreement:
        return "NONE", chosen, f"Only {len(chosen)} modes agreed; need {min_agreement}."
    return side, chosen, ""


def discover_best_moving_average(
    df: pd.DataFrame,
    windows: list[int] | None = None,
    tolerance_pct: float = 0.35,
    min_touches: int = 4,
) -> dict:
    if windows is None:
        windows = [9, 13, 17, 20, 21, 34, 50, 55, 89, 100, 144, 200]

    work = df.sort_values("timestamps").reset_index(drop=True).copy()
    rows = []
    for window in windows:
        if len(work) < window + 5:
            continue
        ma = work["close"].rolling(window).mean()
        dist_pct = ((work["close"] - ma).abs() / ma.replace(0, np.nan)) * 100
        touches = dist_pct <= tolerance_pct
        touch_idx = np.flatnonzero(touches.fillna(False).to_numpy())
        if len(touch_idx) < min_touches:
            continue

        respected = 0
        rejected = 0
        bounce_returns = []
        for idx in touch_idx:
            if idx < 2 or idx + 3 >= len(work) or pd.isna(ma.iloc[idx]):
                continue
            before_close = float(work["close"].iloc[idx - 2])
            touch_close = float(work["close"].iloc[idx])
            after_close = float(work["close"].iloc[idx + 3])
            ma_value = float(ma.iloc[idx])

            came_from_above = before_close > ma_value and touch_close >= ma_value * (1 - tolerance_pct / 100)
            came_from_below = before_close < ma_value and touch_close <= ma_value * (1 + tolerance_pct / 100)

            if came_from_above:
                ok = after_close > touch_close
                respected += int(ok)
                rejected += int(not ok)
                bounce_returns.append(((after_close / touch_close) - 1) * 100)
            elif came_from_below:
                ok = after_close < touch_close
                respected += int(ok)
                rejected += int(not ok)
                bounce_returns.append(((touch_close / after_close) - 1) * 100)

        evaluated = respected + rejected
        if evaluated < min_touches:
            continue
        respect_rate = respected / evaluated
        avg_bounce = float(np.nanmean(bounce_returns)) if bounce_returns else 0.0
        score = respect_rate * math.log1p(evaluated) + max(avg_bounce, -1.0)
        rows.append(
            {
                "window": window,
                "score": score,
                "touch_count": int(evaluated),
                "respect_rate_pct": respect_rate * 100,
                "avg_bounce_pct": avg_bounce,
            }
        )

    if not rows:
        return {"window": None, "score": 0.0, "touch_count": 0, "respect_rate_pct": 0.0, "avg_bounce_pct": 0.0}
    rows.sort(key=lambda item: (item["score"], item["touch_count"]), reverse=True)
    return rows[0]


def context_filters(context: pd.DataFrame, side: str, best_ma_window: int | None = None) -> dict:
    work = context.copy()
    typical = (work["high"] + work["low"] + work["close"]) / 3
    volume = work["volume"].replace(0, np.nan)
    if volume.notna().sum() > 0:
        vwap = float((typical * volume).sum() / volume.sum())
    else:
        vwap = float(typical.tail(20).mean())

    close = float(work["close"].iloc[-1])
    ma_fast = float(work["close"].tail(min(20, len(work))).mean())
    ma_slow = float(work["close"].tail(min(60, len(work))).mean())
    atr = average_true_range(work, 14)
    atr_pct = (atr / close) * 100 if close else 0.0
    best_ma_value = None
    best_ma_aligned = None
    best_ma_distance_pct = None
    if best_ma_window and len(work) >= best_ma_window:
        best_ma_value = float(work["close"].rolling(best_ma_window).mean().iloc[-1])
        best_ma_distance_pct = ((close - best_ma_value) / best_ma_value) * 100 if best_ma_value else None
    recent_move = float(work["close"].iloc[-1] - work["close"].iloc[max(0, len(work) - 13)])
    recent_move_pct = (recent_move / float(work["close"].iloc[max(0, len(work) - 13)])) * 100 if len(work) else 0.0
    vwap_distance_pct = ((close - vwap) / vwap) * 100 if vwap else 0.0
    rsi_14 = relative_strength_index(work["close"], 14)
    macd_hist_pct = macd_histogram_pct(work["close"], 12, 26, 9)
    rvol_20 = relative_volume(work["volume"], 20) if "volume" in work else None

    if side == "LONG":
        vwap_aligned = close >= vwap
        ma_aligned = ma_fast >= ma_slow
        best_ma_aligned = close >= best_ma_value if best_ma_value is not None else None
        baseline_side = "LONG" if recent_move > 0 else "SHORT"
    elif side == "SHORT":
        vwap_aligned = close <= vwap
        ma_aligned = ma_fast <= ma_slow
        best_ma_aligned = close <= best_ma_value if best_ma_value is not None else None
        baseline_side = "SHORT" if recent_move < 0 else "LONG"
    else:
        vwap_aligned = None
        ma_aligned = None
        baseline_side = "NONE"

    return {
        "vwap": vwap,
        "ma_fast": ma_fast,
        "ma_slow": ma_slow,
        "best_ma_window": best_ma_window,
        "best_ma_value": best_ma_value,
        "best_ma_distance_pct": best_ma_distance_pct,
        "atr_pct": atr_pct,
        "vwap_distance_pct": vwap_distance_pct,
        "recent_move_pct": recent_move_pct,
        "best_ma_aligned": best_ma_aligned,
        "vwap_aligned": vwap_aligned,
        "ma_aligned": ma_aligned,
        "baseline_side": baseline_side,
        "baseline_agreed": baseline_side == side,
        "rsi_14": rsi_14,
        "macd_hist_pct": macd_hist_pct,
        "rvol_20": rvol_20,
    }


def technical_confirmation_filter(context: pd.DataFrame, side: str, args: argparse.Namespace, filters: dict | None = None) -> dict:
    """OpenAlice-inspired technical confirmation from OHLCV-only indicators."""
    if side not in {"LONG", "SHORT"}:
        return {"score": 0.0, "agreed": False, "reason": "no_trade_side"}

    filters = filters or context_filters(context, side)
    score = 0.0
    reasons: list[str] = []

    if filters.get("ma_aligned"):
        score += 1.0
        reasons.append("ma")
    if filters.get("vwap_aligned"):
        score += 0.75
        reasons.append("vwap")
    if filters.get("best_ma_aligned") is True:
        score += 0.50
        reasons.append("best_ma")

    macd_hist = filters.get("macd_hist_pct")
    if macd_hist is not None:
        if (side == "LONG" and macd_hist > 0) or (side == "SHORT" and macd_hist < 0):
            score += 1.0
            reasons.append("macd")

    rsi = filters.get("rsi_14")
    if rsi is not None:
        if side == "LONG" and args.technical_rsi_long_min <= rsi <= args.technical_rsi_long_max:
            score += 1.0
            reasons.append("rsi")
        elif side == "SHORT" and args.technical_rsi_short_min <= rsi <= args.technical_rsi_short_max:
            score += 1.0
            reasons.append("rsi")

    atr_pct = filters.get("atr_pct")
    if atr_pct is not None and args.technical_min_atr_pct <= atr_pct <= args.technical_max_atr_pct:
        score += 0.50
        reasons.append("atr_band")

    vwap_distance_pct = filters.get("vwap_distance_pct")
    if vwap_distance_pct is not None and abs(vwap_distance_pct) <= args.technical_max_vwap_distance_pct:
        score += 0.50
        reasons.append("not_chasing_vwap")

    rvol = filters.get("rvol_20")
    if rvol is not None and rvol >= args.technical_min_rvol:
        score += 0.50
        reasons.append("rvol")

    return {
        "score": float(score),
        "agreed": score >= args.technical_min_score,
        "reason": "+".join(reasons) if reasons else "no_technical_confirmation",
        "rsi_14": filters.get("rsi_14"),
        "macd_hist_pct": filters.get("macd_hist_pct"),
        "rvol_20": filters.get("rvol_20"),
    }


def orderflow_proxy_filter(context: pd.DataFrame, side: str, args: argparse.Namespace) -> dict:
    """Approximate order-flow absorption using only OHLCV candle data."""
    work = context.sort_values("timestamps").reset_index(drop=True).copy()
    if len(work) < max(8, args.orderflow_volume_window):
        return {"score": 0.0, "agreed": False, "reason": "too_little_context"}

    last = work.iloc[-1]
    close = float(last["close"])
    open_ = float(last["open"])
    high = float(last["high"])
    low = float(last["low"])
    volume = float(last["volume"])
    candle_range = max(high - low, 1e-9)
    body = abs(close - open_)
    upper_wick = high - max(open_, close)
    lower_wick = min(open_, close) - low
    body_ratio = body / candle_range
    lower_wick_ratio = lower_wick / candle_range
    upper_wick_ratio = upper_wick / candle_range

    volume_ma = float(work["volume"].tail(args.orderflow_volume_window).mean())
    high_volume = volume_ma > 0 and volume >= volume_ma * args.orderflow_volume_multiple

    session = work[work["timestamps"].dt.date == work["timestamps"].iloc[-1].date()]
    recent = work.tail(min(24, len(work)))
    session_low = float(session["low"].min())
    session_high = float(session["high"].max())
    recent_low = float(recent["low"].min())
    recent_high = float(recent["high"].max())
    session_range = max(session_high - session_low, 1e-9)
    recent_range = max(recent_high - recent_low, 1e-9)
    location_from_low = (close - session_low) / session_range
    location_from_high = (session_high - close) / session_range

    typical = (work["high"] + work["low"] + work["close"]) / 3
    vol = work["volume"].replace(0, np.nan)
    vwap = float((typical * vol).sum() / vol.sum()) if vol.notna().sum() else float(typical.tail(20).mean())

    score = 0.0
    reasons = []
    if high_volume:
        score += 1.0
        reasons.append("high_volume")

    if side == "LONG":
        if lower_wick_ratio >= args.orderflow_wick_ratio and body_ratio <= 0.65:
            score += 1.0
            reasons.append("lower_wick_rejection")
        if low <= recent_low + recent_range * 0.20:
            score += 0.75
            reasons.append("near_recent_low")
        if location_from_low <= 0.35:
            score += 0.5
            reasons.append("low_on_session_curve")
        if close >= vwap:
            score += 0.5
            reasons.append("reclaimed_or_above_vwap")
    elif side == "SHORT":
        if upper_wick_ratio >= args.orderflow_wick_ratio and body_ratio <= 0.65:
            score += 1.0
            reasons.append("upper_wick_rejection")
        if high >= recent_high - recent_range * 0.20:
            score += 0.75
            reasons.append("near_recent_high")
        if location_from_high <= 0.35:
            score += 0.5
            reasons.append("high_on_session_curve")
        if close <= vwap:
            score += 0.5
            reasons.append("lost_or_below_vwap")

    return {
        "score": float(score),
        "agreed": score >= args.orderflow_min_score,
        "reason": "+".join(reasons) if reasons else "no_absorption_proxy",
    }


def backtest_symbol_interval(
    predictor,
    symbol: str,
    name: str,
    interval: str,
    df_5m: pd.DataFrame,
    args: argparse.Namespace,
    inplay_by_day: dict[tuple[str, object], dict] | None = None,
    eligible_dates: set[object] | None = None,
) -> list[TradeResult]:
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
    stability_history: dict[str, list[dict]] = {}
    stability_key_value = stability_gate_key(symbol, interval)

    for cutoff in cutoffs:
        if eligible_dates is not None and cutoff.date() not in eligible_dates:
            continue
        current, _ = causal_bar_split(df, cutoff)
        execution_actual = base_execution_frame(execution_df, cutoff)
        forecast_actual = aggregate_forward_frame(execution_actual, interval)
        runner_future = filter_runner_actual(execution_df, cutoff, args.runner_exit_time)
        if (
            len(current) < MIN_LOOKBACK[interval]
            or len(execution_actual) < 12
            or len(forecast_actual) < horizon
        ):
            continue

        context = current.tail(min(args.lookback, len(current))).reset_index(drop=True)
        best_ma = discover_best_moving_average(context, args.ma_windows, args.ma_touch_tolerance_pct)
        context_close = float(context["close"].iloc[-1])
        inplay_info = {}
        if args.use_inplay_selector:
            inplay_info = (inplay_by_day or {}).get((symbol, cutoff.date()), {})
            if not inplay_info:
                continue
        set_inference_seed(args.seed, symbol, interval, cutoff.isoformat())
        predictions = predict_modes(predictor, context, forecast_actual, args.modes)
        side, chosen, reason = choose_trade(predictions, context_close, args.min_edge_pct, args.min_agreement)

        median_final = float(np.median([row["final_close"] for row in chosen])) if chosen else float(np.median([row["final_close"] for row in predictions]))
        expected_move_pct = abs(((median_final - context_close) / context_close) * 100)
        actual_stats = actual_prediction_stats(context_close, median_final, forecast_actual, side, args.min_edge_pct)

        if side == "NONE":
            filters = context_filters(context, "NONE", best_ma["window"])
            opportunity = analyze_opportunity(
                side="NONE",
                context_close=context_close,
                median_final=median_final,
                expected_move_pct=expected_move_pct,
                agreement=len(chosen),
                min_agreement=args.min_agreement,
                min_edge_pct=args.min_edge_pct,
                filters=filters,
            )
            rows.append(
                TradeResult(
                    symbol=symbol,
                    name=name,
                    interval=interval,
                    signal_time=str(cutoff),
                    side="NONE",
                    status="SKIPPED",
                    reason=reason,
                    agreement=len(chosen),
                    agreeing_modes=", ".join(row["mode"] for row in chosen),
                    context_close=context_close,
                    median_predicted_final_close=median_final,
                    expected_move_pct=expected_move_pct,
                    predicted_move_pct=actual_stats["predicted_move_pct"],
                    actual_final_close=actual_stats["actual_final_close"],
                    actual_move_pct=actual_stats["actual_move_pct"],
                    actual_direction=actual_stats["actual_direction"],
                    direction_correct=actual_stats["direction_correct"],
                    prediction_error_pct=actual_stats["prediction_error_pct"],
                    entry_price=None,
                    exit_price=None,
                    exit_time=None,
                    exit_reason=None,
                    gross_return_pct=None,
                    net_return_pct=None,
                    pnl_rupees=None,
                    vwap_aligned=filters["vwap_aligned"],
                    ma_aligned=filters["ma_aligned"],
                    baseline_side=filters["baseline_side"],
                    baseline_agreed=filters["baseline_agreed"],
                    atr_pct=filters["atr_pct"],
                    vwap_distance_pct=filters["vwap_distance_pct"],
                    best_ma_window=filters["best_ma_window"],
                    best_ma_distance_pct=filters["best_ma_distance_pct"],
                    orderflow_proxy_score=None,
                    orderflow_proxy_agreed=None,
                    inplay_score=inplay_info.get("inplay_score"),
                    inplay_rank=inplay_info.get("rank"),
                    inplay_relative_volume=inplay_info.get("relative_volume"),
                    inplay_relative_strength_pct=inplay_info.get("relative_strength_pct"),
                    inplay_opening_return_pct=inplay_info.get("opening_return_pct"),
                    inplay_selected=bool(inplay_info) if args.use_inplay_selector else None,
                    **opportunity_trade_fields(opportunity),
                )
            )
            continue

        filters = context_filters(context, side, best_ma["window"])
        orderflow_proxy = orderflow_proxy_filter(context, side, args)
        technical = technical_confirmation_filter(context, side, args, filters)
        target_points, stop_points, stop_model = stop_target_points(context, context_close, median_final, args)
        setup_opportunity = analyze_opportunity(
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
            entry_price=context_close,
            target_points=target_points,
            stop_points=stop_points,
        )
        failed_filters = []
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
        if args.require_inplay_direction_alignment and args.use_inplay_selector and not inplay_direction_aligned(side, inplay_info):
            failed_filters.append(f"INPLAY_DIRECTION_{inplay_info.get('direction', 'NONE')}")

        if failed_filters:
            rows.append(
                TradeResult(
                    symbol=symbol,
                    name=name,
                    interval=interval,
                    signal_time=str(cutoff),
                    side=side,
                    status="FILTERED",
                    reason=f"Failed filters: {', '.join(failed_filters)}",
                    agreement=len(chosen),
                    agreeing_modes=", ".join(row["mode"] for row in chosen),
                    context_close=context_close,
                    median_predicted_final_close=median_final,
                    expected_move_pct=expected_move_pct,
                    predicted_move_pct=actual_stats["predicted_move_pct"],
                    actual_final_close=actual_stats["actual_final_close"],
                    actual_move_pct=actual_stats["actual_move_pct"],
                    actual_direction=actual_stats["actual_direction"],
                    direction_correct=actual_stats["direction_correct"],
                    prediction_error_pct=actual_stats["prediction_error_pct"],
                    entry_price=None,
                    exit_price=None,
                    exit_time=None,
                    exit_reason=None,
                    gross_return_pct=None,
                    net_return_pct=None,
                    pnl_rupees=None,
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
                    inplay_score=inplay_info.get("inplay_score"),
                    inplay_rank=inplay_info.get("rank"),
                    inplay_relative_volume=inplay_info.get("relative_volume"),
                    inplay_relative_strength_pct=inplay_info.get("relative_strength_pct"),
                    inplay_opening_return_pct=inplay_info.get("opening_return_pct"),
                    inplay_selected=bool(inplay_info) if args.use_inplay_selector else None,
                    **opportunity_trade_fields(setup_opportunity),
                )
            )
            continue

        entry = float(execution_actual["open"].iloc[0])
        horizon_last = execution_actual.iloc[-1]
        horizon_exit_price = float(horizon_last["close"])
        horizon_exit_time = str(candle_observable_time(horizon_last))
        executed_opportunity = analyze_opportunity(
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
            entry_price=entry,
            target_points=target_points,
            stop_points=stop_points,
        )
        if args.exit_policy == "day-runner":
            exit_details = evaluate_day_runner(
                side,
                entry,
                target_points,
                stop_points,
                execution_actual,
                runner_future.reset_index(drop=True),
                context,
                args,
            )
            exit_price = exit_details["exit_price"]
            exit_time = exit_details["exit_time"]
            exit_reason = exit_details["exit_reason"]
            runner_activated = exit_details["runner_activated"]
            runner_trailing_stop_price = exit_details["runner_trailing_stop_price"]
        else:
            exit_price, exit_time, exit_reason = evaluate_actual(side, entry, target_points, stop_points, execution_actual)
            runner_activated = False
            runner_trailing_stop_price = None
        side_mult = 1 if side == "LONG" else -1
        gross_return_pct = ((exit_price - entry) * side_mult / entry) * 100
        net_return_pct = gross_return_pct - (args.round_trip_cost_bps / 100)
        pnl_rupees = args.starting_cash * net_return_pct / 100
        stability = evaluate_stability_gate(stability_history, stability_key_value, cutoff, args)
        if args.use_stability_gate:
            outcome_rows = runner_future if args.exit_policy == "day-runner" else execution_actual
            record_stability_observation(
                stability_history,
                stability_key_value,
                cutoff,
                pnl_rupees,
                outcome_availability(outcome_rows, exit_time),
            )
            if not stability["passed"]:
                rows.append(
                    TradeResult(
                        symbol=symbol,
                        name=name,
                        interval=interval,
                        signal_time=str(cutoff),
                        side=side,
                        status="FILTERED",
                        reason=f"Failed filters: STABILITY_{stability['reason']}",
                        agreement=len(chosen),
                        agreeing_modes=", ".join(row["mode"] for row in chosen),
                        context_close=context_close,
                        median_predicted_final_close=median_final,
                        expected_move_pct=expected_move_pct,
                        predicted_move_pct=actual_stats["predicted_move_pct"],
                        actual_final_close=actual_stats["actual_final_close"],
                        actual_move_pct=actual_stats["actual_move_pct"],
                        actual_direction=actual_stats["actual_direction"],
                        direction_correct=actual_stats["direction_correct"],
                        prediction_error_pct=actual_stats["prediction_error_pct"],
                        entry_price=None,
                        exit_price=None,
                        exit_time=None,
                        exit_reason=None,
                        gross_return_pct=None,
                        net_return_pct=None,
                        pnl_rupees=None,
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
                        inplay_score=inplay_info.get("inplay_score"),
                        inplay_rank=inplay_info.get("rank"),
                        inplay_relative_volume=inplay_info.get("relative_volume"),
                        inplay_relative_strength_pct=inplay_info.get("relative_strength_pct"),
                        inplay_opening_return_pct=inplay_info.get("opening_return_pct"),
                        inplay_selected=bool(inplay_info) if args.use_inplay_selector else None,
                        stability_key=stability["key"],
                        stability_prior_trades=stability["prior_trades"],
                        stability_prior_wins=stability["prior_wins"],
                        stability_prior_win_rate_pct=stability["prior_win_rate_pct"],
                        stability_prior_pnl_rupees=stability["prior_pnl_rupees"],
                        stability_prior_avg_pnl_rupees=stability["prior_avg_pnl_rupees"],
                        stability_passed=stability["passed"],
                        stability_reason=stability["reason"],
                        stability_virtual_return_pct=net_return_pct,
                        stability_virtual_pnl_rupees=pnl_rupees,
                        exit_policy=args.exit_policy,
                        runner_activated=runner_activated,
                        runner_trailing_stop_price=runner_trailing_stop_price,
                        **opportunity_trade_fields(executed_opportunity),
                    )
                )
                continue

        rows.append(
            TradeResult(
                symbol=symbol,
                name=name,
                interval=interval,
                signal_time=str(cutoff),
                side=side,
                status="CLOSED",
                reason=stop_model,
                agreement=len(chosen),
                agreeing_modes=", ".join(row["mode"] for row in chosen),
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
                gross_return_pct=gross_return_pct,
                net_return_pct=net_return_pct,
                pnl_rupees=pnl_rupees,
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
                inplay_score=inplay_info.get("inplay_score"),
                inplay_rank=inplay_info.get("rank"),
                inplay_relative_volume=inplay_info.get("relative_volume"),
                inplay_relative_strength_pct=inplay_info.get("relative_strength_pct"),
                inplay_opening_return_pct=inplay_info.get("opening_return_pct"),
                inplay_selected=bool(inplay_info) if args.use_inplay_selector else None,
                stability_key=stability["key"] if args.use_stability_gate else None,
                stability_prior_trades=stability["prior_trades"],
                stability_prior_wins=stability["prior_wins"],
                stability_prior_win_rate_pct=stability["prior_win_rate_pct"],
                stability_prior_pnl_rupees=stability["prior_pnl_rupees"],
                stability_prior_avg_pnl_rupees=stability["prior_avg_pnl_rupees"],
                stability_passed=stability["passed"] if args.use_stability_gate else None,
                stability_reason=stability["reason"] if args.use_stability_gate else None,
                stability_virtual_return_pct=net_return_pct if args.use_stability_gate else None,
                stability_virtual_pnl_rupees=pnl_rupees if args.use_stability_gate else None,
                exit_policy=args.exit_policy,
                runner_activated=runner_activated,
                runner_trailing_stop_price=runner_trailing_stop_price,
                horizon_exit_price=horizon_exit_price,
                horizon_exit_time=horizon_exit_time,
                **opportunity_trade_fields(executed_opportunity),
            )
        )
    return rows


def summarize_trades(trades: pd.DataFrame, starting_cash: float) -> pd.DataFrame:
    closed = trades[trades["status"] == "CLOSED"].copy()
    if closed.empty:
        return pd.DataFrame()

    rows = []
    for keys, group in closed.groupby(["symbol", "name", "interval"]):
        symbol, name, interval = keys
        returns = group.sort_values("signal_time")["net_return_pct"].astype(float) / 100
        equity = starting_cash * float(np.prod(1 + returns))
        wins = group[group["net_return_pct"].astype(float) > 0]
        rows.append(
            {
                "symbol": symbol,
                "name": name,
                "interval": interval,
                "trades": int(len(group)),
                "wins": int(len(wins)),
                "win_rate_pct": float(len(wins) / len(group) * 100),
                "avg_return_pct": float(group["net_return_pct"].astype(float).mean()),
                "total_return_pct_compounded": float((equity / starting_cash - 1) * 100),
                "ending_cash_from_1000": float(equity),
                "total_pnl_rupees_per_1000_trades": float(group["pnl_rupees"].astype(float).sum()),
            }
        )
    return pd.DataFrame(rows).sort_values(["ending_cash_from_1000", "win_rate_pct"], ascending=False)


def summarize_stability_gate(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty or "stability_key" not in trades.columns:
        return pd.DataFrame()
    gate_rows = trades[trades["stability_key"].notna()].copy()
    if gate_rows.empty:
        return pd.DataFrame()

    gate_rows["stability_virtual_pnl_rupees"] = pd.to_numeric(gate_rows["stability_virtual_pnl_rupees"], errors="coerce")
    gate_rows["pnl_rupees"] = pd.to_numeric(gate_rows["pnl_rupees"], errors="coerce")
    rows = []
    for keys, group in gate_rows.groupby(["stability_key", "symbol", "name", "interval"], dropna=False):
        key, symbol, name, interval = keys
        virtual = group["stability_virtual_pnl_rupees"].dropna()
        closed = group[group["status"] == "CLOSED"]
        blocked = group[(group["status"] == "FILTERED") & group["reason"].astype(str).str.contains("STABILITY_", na=False)]
        rows.append(
            {
                "stability_key": key,
                "symbol": symbol,
                "name": name,
                "interval": interval,
                "evaluated_signals": int(len(group)),
                "closed_after_gate": int(len(closed)),
                "blocked_by_gate": int(len(blocked)),
                "gate_pass_rate_pct": float(len(closed) / len(group) * 100) if len(group) else 0.0,
                "virtual_win_rate_pct": float((virtual > 0).sum() / len(virtual) * 100) if len(virtual) else None,
                "virtual_pnl_rupees": float(virtual.sum()) if len(virtual) else 0.0,
                "executed_pnl_rupees": float(closed["pnl_rupees"].sum()) if not closed.empty else 0.0,
                "blocked_virtual_pnl_rupees": float(blocked["stability_virtual_pnl_rupees"].sum()) if not blocked.empty else 0.0,
                "last_prior_trades": finite_float(group["stability_prior_trades"].dropna().iloc[-1]) if group["stability_prior_trades"].notna().any() else None,
                "last_prior_win_rate_pct": finite_float(group["stability_prior_win_rate_pct"].dropna().iloc[-1]) if group["stability_prior_win_rate_pct"].notna().any() else None,
                "last_prior_pnl_rupees": finite_float(group["stability_prior_pnl_rupees"].dropna().iloc[-1]) if group["stability_prior_pnl_rupees"].notna().any() else None,
            }
        )
    return pd.DataFrame(rows).sort_values(["executed_pnl_rupees", "virtual_pnl_rupees"], ascending=False)


def render_report(run_dir: Path, candidates: pd.DataFrame, trades: pd.DataFrame, summary: pd.DataFrame, args: argparse.Namespace) -> None:
    top_summary = summary.head(20) if not summary.empty else pd.DataFrame()
    trade_closed = trades[trades["status"] == "CLOSED"].copy()

    fig = go.Figure()
    if not top_summary.empty:
        labels = top_summary["symbol"] + " " + top_summary["interval"]
        fig.add_trace(go.Bar(x=labels, y=top_summary["ending_cash_from_1000"], name="Ending cash"))
        fig.add_hline(y=args.starting_cash, line_dash="dash", line_color="#666", annotation_text="Starting cash")
    fig.update_layout(
        title="Best Strategy Buckets By Compounded Ending Cash",
        template="plotly_white",
        height=460,
        xaxis_tickangle=-35,
        yaxis_title="Ending cash",
    )

    candidate_table = candidates.to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}")
    summary_table = top_summary.to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}") if not top_summary.empty else "<p>No closed trades.</p>"
    trades_table = trade_closed.sort_values("net_return_pct", ascending=False).head(50).to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}") if not trade_closed.empty else "<p>No closed trades.</p>"
    opportunity_cols = [
        "symbol",
        "name",
        "interval",
        "signal_time",
        "side",
        "status",
        "opportunity_grade",
        "opportunity_score",
        "opportunity_pathways",
        "entry_price",
        "target_price",
        "stop_price",
        "reward_to_risk",
        "expected_move_pct",
        "technical_score",
        "inplay_score",
        "net_return_pct",
        "opportunity_notes",
    ]
    opportunity_table = "<p>No opportunity explanations.</p>"
    if "opportunity_score" in trades.columns:
        present_cols = [col for col in opportunity_cols if col in trades.columns]
        opportunity_rows = trades[present_cols].copy()
        opportunity_rows["opportunity_score"] = pd.to_numeric(opportunity_rows["opportunity_score"], errors="coerce").fillna(0.0)
        opportunity_rows = opportunity_rows.sort_values(["opportunity_score", "expected_move_pct"], ascending=False).head(30)
        opportunity_table = opportunity_rows.to_html(index=False, classes="data", float_format=lambda x: f"{x:.3f}")

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kronos Weekly Strategy Backtest</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f6f7f9; color: #1f2933; }}
    header {{ padding: 24px 32px; background: #0f172a; color: white; }}
    main {{ padding: 24px 32px; }}
    section {{ background: white; border: 1px solid #d7dde5; border-radius: 8px; margin-bottom: 24px; padding: 16px; overflow-x: auto; }}
    table.data {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    table.data th, table.data td {{ border-bottom: 1px solid #e5eaf0; padding: 7px 8px; text-align: left; }}
    table.data th {{ background: #eef2f7; }}
    .note {{ color: #52606d; }}
  </style>
</head>
<body>
  <header>
    <h1>Kronos Weekly Strategy Backtest</h1>
    <p>Historical paper simulation only. No broker orders, no live trades.</p>
  </header>
  <main>
    <section>
      <h2>Assumptions</h2>
      <p>Universe screened from liquid NSE large-cap stocks. Candidate count: {args.candidate_count}. Backtest trading days: {args.trading_days}. Candidate score days: {args.candidate_score_days}. Intervals: {', '.join(args.intervals)}. Signal times: {', '.join(args.signal_times)} IST. Horizon: approximately one hour per trade. Exit policy: {args.exit_policy}. Starting cash per strategy bucket: Rs {args.starting_cash:.2f}. Round-trip cost: {args.round_trip_cost_bps:.2f} bps.</p>
      <p class="note">This is a screen-grade backtest. It uses yfinance candles, fractional notional math, and no exchange execution constraints. It is not implementation-ready for live trading.</p>
    </section>
    <section>
      <h2>Trend Candidates</h2>
      {candidate_table}
    </section>
    <section>
      <h2>Strategy Ranking</h2>
      {fig.to_html(full_html=False, include_plotlyjs=False)}
      {summary_table}
    </section>
    <section>
      <h2>Best Explained Opportunities</h2>
      <p class="note">This ranks simulated setups by pathway evidence: Kronos time-series agreement, trend structure, VWAP/MA context, technical confirmation, participation, in-play behavior, and stop/target math. It is explanatory research only, not a live-trade approval.</p>
      {opportunity_table}
    </section>
    <section>
      <h2>Best Individual Trade Instances</h2>
      {trades_table}
    </section>
  </main>
</body>
</html>
"""
    (run_dir / "weekly_backtest_report.html").write_text(html, encoding="utf-8")


def assess_run_coverage(
    requested_symbols: list[str],
    loaded_symbols: set[str],
    requested_symbol_intervals: set[tuple[str, str]],
    backtested_symbol_intervals: set[tuple[str, str]],
    errors: list[dict],
) -> tuple[str, dict]:
    missing_symbols = sorted(set(requested_symbols) - loaded_symbols)
    missing_symbol_intervals = sorted(requested_symbol_intervals - backtested_symbol_intervals)
    if not loaded_symbols or not requested_symbol_intervals or not backtested_symbol_intervals:
        status = "failed"
    elif errors or missing_symbols or missing_symbol_intervals:
        status = "partial"
    else:
        status = "completed"
    coverage = {
        "requested_symbols": requested_symbols,
        "loaded_symbols": sorted(loaded_symbols),
        "missing_symbols": missing_symbols,
        "requested_symbol_intervals": [
            {"symbol": symbol, "interval": interval}
            for symbol, interval in sorted(requested_symbol_intervals)
        ],
        "backtested_symbol_intervals": [
            {"symbol": symbol, "interval": interval}
            for symbol, interval in sorted(backtested_symbol_intervals)
        ],
        "missing_symbol_intervals": [
            {"symbol": symbol, "interval": interval}
            for symbol, interval in missing_symbol_intervals
        ],
    }
    return status, coverage


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    symbols = args.symbols if args.symbols else list(LIQUID_NSE_UNIVERSE)
    run_id = datetime.now(IST).strftime("%Y%m%d_%H%M%S_%f")
    run_dir = args.output_dir / f"{run_id}_{args.model}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    errors: list[dict] = []
    data = fetch_candidate_data(symbols, args.period, args, errors)
    benchmark_df = None
    if args.candidate_score_mode == "openbb" or args.use_inplay_selector:
        try:
            benchmark_df = fetch_5m(
                args.candidate_benchmark_symbol,
                args.period,
                args.snapshot_dir,
                args.start_date,
                args.end_date,
            )
            print(f"loaded point-in-time benchmark {args.candidate_benchmark_symbol}: {len(benchmark_df)} 5m candles")
        except Exception as exc:
            print(f"point-in-time benchmark unavailable {args.candidate_benchmark_symbol}: {exc}")
            errors.append(
                {
                    "stage": "benchmark_fetch",
                    "symbol": args.candidate_benchmark_symbol,
                    "interval": "5m",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )

    candidate_scores, candidate_schedule = build_point_in_time_candidate_schedule(data, args, benchmark_df)
    selected_df = (
        candidate_scores[candidate_scores["selected"]].reset_index(drop=True)
        if not candidate_scores.empty
        else candidate_scores
    )
    selected_df.to_csv(run_dir / "trend_candidates.csv", index=False)
    latest_by_symbol: dict[str, Candidate] = {}
    eligible_dates_by_symbol: dict[str, set[object]] = {}
    for trading_date, day_candidates in candidate_schedule.items():
        for candidate in day_candidates:
            latest_by_symbol[candidate.symbol] = candidate
            eligible_dates_by_symbol.setdefault(candidate.symbol, set()).add(trading_date)
    selected = list(latest_by_symbol.values())
    inplay_scores = pd.DataFrame()
    inplay_by_day: dict[tuple[str, object], dict] = {}
    if args.use_inplay_selector:
        inplay_scores, inplay_by_day = build_inplay_selector(
            selected,
            data,
            benchmark_df,
            args,
            candidate_schedule,
        )
        inplay_scores.to_csv(run_dir / "inplay_scores.csv", index=False)
        print(f"in-play selected signal days: {len(inplay_by_day)}")

    device = resolve_device(args.device)
    predictor = None
    if selected:
        print(f"loading {args.model} on {device}")
        predictor = load_model(args.model, device)

    all_results: list[TradeResult] = []
    backtested_symbol_intervals: set[tuple[str, str]] = set()
    for candidate in selected:
        print(f"backtesting {candidate.symbol} ({candidate.name})")
        for interval in args.intervals:
            print(f"  interval {interval}")
            try:
                interval_results = backtest_symbol_interval(
                    predictor,
                    candidate.symbol,
                    candidate.name,
                    interval,
                    data[candidate.symbol],
                    args,
                    inplay_by_day,
                    eligible_dates_by_symbol.get(candidate.symbol, set()),
                )
                all_results.extend(interval_results)
                backtested_symbol_intervals.add((candidate.symbol, interval))
            except Exception as exc:
                print(f"  skipped {candidate.symbol} {interval}: {exc}")
                errors.append(
                    {
                        "stage": "backtest",
                        "symbol": candidate.symbol,
                        "interval": interval,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )

    trades_df = pd.DataFrame(
        [asdict(item) for item in all_results],
        columns=list(TradeResult.__dataclass_fields__),
    )
    trades_df.to_csv(run_dir / "trade_instances.csv", index=False)
    summary_df = summarize_trades(trades_df, args.starting_cash)
    summary_df.to_csv(run_dir / "strategy_summary.csv", index=False)
    stability_df = summarize_stability_gate(trades_df)
    if not stability_df.empty:
        stability_df.to_csv(run_dir / "stability_gate_summary.csv", index=False)

    requested_symbol_intervals = {
        (candidate.symbol, interval)
        for candidate in selected
        for interval in args.intervals
    }
    run_status, coverage = assess_run_coverage(
        symbols,
        set(data),
        requested_symbol_intervals,
        backtested_symbol_intervals,
        errors,
    )

    manifest = {
        "run_id": run_dir.name,
        "created_at": datetime.now(IST).isoformat(),
        "status": run_status,
        "errors": errors,
        "coverage": coverage,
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
        "starting_cash": args.starting_cash,
        "round_trip_cost_bps": args.round_trip_cost_bps,
        "snapshot_dir": str(args.snapshot_dir.resolve()) if args.snapshot_dir else None,
        "start_date": args.start_date or None,
        "end_date": args.end_date or None,
        "evaluation_start_date": args.evaluation_start_date or None,
        "evaluation_end_date": args.evaluation_end_date or None,
        "candidate_count": args.candidate_count,
        "trading_days": args.trading_days,
        "candidate_score_days": args.candidate_score_days,
        "candidate_score_mode": args.candidate_score_mode,
        "candidate_benchmark_symbol": args.candidate_benchmark_symbol,
        "use_inplay_selector": args.use_inplay_selector,
        "inplay_cutoff_time": args.inplay_cutoff_time,
        "inplay_top_per_day": args.inplay_top_per_day,
        "inplay_min_score": args.inplay_min_score,
        "require_inplay_direction_alignment": args.require_inplay_direction_alignment,
        "use_stability_gate": args.use_stability_gate,
        "stability_lookback_days": args.stability_lookback_days,
        "stability_min_trades": args.stability_min_trades,
        "stability_min_win_rate_pct": args.stability_min_win_rate_pct,
        "stability_min_pnl_rupees": args.stability_min_pnl_rupees,
        "stability_min_avg_pnl_rupees": args.stability_min_avg_pnl_rupees,
        "intervals": args.intervals,
        "signal_times": args.signal_times,
        "modes": args.modes,
        "min_agreement": args.min_agreement,
        "min_edge_pct": args.min_edge_pct,
        "risk_reward": args.risk_reward,
        "stop_mode": args.stop_mode,
        "atr_window": args.atr_window,
        "atr_stop_multiplier": args.atr_stop_multiplier,
        "atr_target_multiplier": args.atr_target_multiplier,
        "exit_policy": args.exit_policy,
        "runner_activate_min_return_pct": args.runner_activate_min_return_pct,
        "runner_trailing_stop_atr_multiplier": args.runner_trailing_stop_atr_multiplier,
        "runner_target_atr_multiplier": args.runner_target_atr_multiplier,
        "runner_exit_time": args.runner_exit_time,
        "runner_protect_breakeven": args.runner_protect_breakeven,
        "filters": {
            "require_vwap": args.require_vwap,
            "require_ma": args.require_ma,
            "require_best_ma": args.require_best_ma,
            "require_baseline": args.require_baseline,
            "require_orderflow_proxy": args.require_orderflow_proxy,
            "require_technical_confirmation": args.require_technical_confirmation,
            "ma_windows": args.ma_windows,
            "ma_touch_tolerance_pct": args.ma_touch_tolerance_pct,
            "orderflow_volume_window": args.orderflow_volume_window,
            "orderflow_volume_multiple": args.orderflow_volume_multiple,
            "orderflow_wick_ratio": args.orderflow_wick_ratio,
            "orderflow_min_score": args.orderflow_min_score,
            "technical_min_score": args.technical_min_score,
            "technical_rsi_long_min": args.technical_rsi_long_min,
            "technical_rsi_long_max": args.technical_rsi_long_max,
            "technical_rsi_short_min": args.technical_rsi_short_min,
            "technical_rsi_short_max": args.technical_rsi_short_max,
            "technical_min_rvol": args.technical_min_rvol,
            "technical_min_atr_pct": args.technical_min_atr_pct,
            "technical_max_atr_pct": args.technical_max_atr_pct,
            "technical_max_vwap_distance_pct": args.technical_max_vwap_distance_pct,
            "candidate_adx_window": args.candidate_adx_window,
            "candidate_donchian_window": args.candidate_donchian_window,
            "candidate_keltner_window": args.candidate_keltner_window,
            "candidate_keltner_atr_multiplier": args.candidate_keltner_atr_multiplier,
            "candidate_min_adx": args.candidate_min_adx,
            "candidate_max_atr_regime_pct": args.candidate_max_atr_regime_pct,
            "inplay_volume_lookback_days": args.inplay_volume_lookback_days,
            "inplay_min_turnover_lakh": args.inplay_min_turnover_lakh,
            "inplay_min_abs_relative_strength_pct": args.inplay_min_abs_relative_strength_pct,
            "inplay_min_abs_opening_return_pct": args.inplay_min_abs_opening_return_pct,
            "require_inplay_direction_alignment": args.require_inplay_direction_alignment,
            "use_stability_gate": args.use_stability_gate,
            "stability_lookback_days": args.stability_lookback_days,
            "stability_min_trades": args.stability_min_trades,
            "stability_min_win_rate_pct": args.stability_min_win_rate_pct,
            "stability_min_pnl_rupees": args.stability_min_pnl_rupees,
            "stability_min_avg_pnl_rupees": args.stability_min_avg_pnl_rupees,
        },
        "outputs": {
            "trend_candidates": "trend_candidates.csv",
            "inplay_scores": "inplay_scores.csv" if args.use_inplay_selector else "",
            "trade_instances": "trade_instances.csv",
            "strategy_summary": "strategy_summary.csv",
            "stability_gate_summary": "stability_gate_summary.csv" if not stability_df.empty else "",
            "report": "weekly_backtest_report.html",
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    render_report(run_dir, selected_df, trades_df, summary_df, args)
    print(f"Run directory: {run_dir}")
    print(f"Report: {run_dir / 'weekly_backtest_report.html'}")
    if not summary_df.empty:
        print(summary_df.head(10).to_string(index=False))
    if args.snapshot_dir and run_status != "completed":
        raise RuntimeError(
            f"Snapshot run coverage is {run_status}; see {run_dir / 'manifest.json'} for structured errors."
        )


if __name__ == "__main__":
    main()
