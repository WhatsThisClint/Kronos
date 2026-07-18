from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import Kronos, KronosPredictor, KronosTokenizer

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - argparse path reports this clearly.
    yf = None


IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)

SYMBOLS = {
    "nifty50": {
        "display_name": "NIFTY 50",
        "yfinance": "^NSEI",
        "kite_symbol": "NSE:NIFTY 50",
        "kite_token": 256265,
    },
    "banknifty": {
        "display_name": "BANKNIFTY",
        "yfinance": "^NSEBANK",
        "kite_symbol": "NSE:NIFTY BANK",
        "kite_token": 260105,
    },
}

INTERVALS = {
    "5m": {"yf": "5m", "minutes": 5, "period": "10d"},
    "15m": {"yf": "15m", "minutes": 15, "period": "30d"},
    "60m": {"yf": "60m", "minutes": 60, "period": "90d"},
    "1d": {"yf": "1d", "minutes": 24 * 60, "period": "2y"},
}

MODES = {
    "conservative": {"T": 0.7, "top_p": 0.85, "top_k": 0, "sample_count": 1},
    "balanced": {"T": 1.0, "top_p": 0.9, "top_k": 0, "sample_count": 3},
    "exploratory": {"T": 1.25, "top_p": 0.95, "top_k": 0, "sample_count": 5},
}

MODELS = {
    "kronos-mini": {
        "model_id": "NeoQuasar/Kronos-mini",
        "model_revision": "f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
        "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-2k",
        "tokenizer_revision": "26966d0035065a0cae0ebad7af8ece35bc1fb51c",
        "max_context": 2048,
    },
    "kronos-small": {
        "model_id": "NeoQuasar/Kronos-small",
        "model_revision": "901c26c1332695a2a8f243eb2f37243a37bea320",
        "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
        "tokenizer_revision": "0e0117387f39004a9016484a186a908917e22426",
        "max_context": 512,
    },
    "kronos-base": {
        "model_id": "NeoQuasar/Kronos-base",
        "model_revision": "2b554741eca47781b64468546e77fef3e85130e6",
        "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
        "tokenizer_revision": "0e0117387f39004a9016484a186a908917e22426",
        "max_context": 512,
    },
}


@dataclass
class PredictionArtifact:
    symbol: str
    display_name: str
    interval: str
    mode: str
    context_path: str
    prediction_path: str
    actual_path: str | None
    start_context: str
    end_context: str
    prediction_start: str
    prediction_end: str
    lookback_rows: int
    pred_len: int
    mode_params: dict
    provider: str
    model_name: str
    device: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and evaluate Kronos market experiments.")
    sub = parser.add_subparsers(dest="command", required=True)

    predict = sub.add_parser("predict", help="Create prediction artifacts for live or recent market candles.")
    predict.add_argument("--provider", choices=["yfinance"], default="yfinance")
    predict.add_argument("--symbols", nargs="+", default=["nifty50", "banknifty"], choices=sorted(SYMBOLS))
    predict.add_argument("--intervals", nargs="+", default=["5m", "15m", "60m"], choices=sorted(INTERVALS))
    predict.add_argument("--modes", nargs="+", default=["conservative", "balanced", "exploratory"], choices=sorted(MODES))
    predict.add_argument("--model", choices=sorted(MODELS), default="kronos-small")
    predict.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or another torch device.")
    predict.add_argument("--lookback", type=int, default=400)
    predict.add_argument("--min-lookback", type=int, default=32)
    predict.add_argument("--pred-len", type=int, default=0, help="0 means predict until today's regular market close.")
    predict.add_argument("--output-dir", type=Path, default=ROOT / "market_runs")
    predict.add_argument("--as-of", default="", help="Optional ISO timestamp, e.g. 2026-06-05T11:45:00+05:30.")
    predict.add_argument("--dry-run", action="store_true")

    evaluate = sub.add_parser("evaluate", help="Compare saved predictions against actual candles.")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--provider", choices=["yfinance"], default="yfinance")

    return parser.parse_args()


def now_ist() -> datetime:
    return datetime.now(IST)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        return "cuda:0"
    return device


def flatten_yfinance_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(col[0]).lower().replace(" ", "_") for col in df.columns]
    else:
        df.columns = [str(col).lower().replace(" ", "_") for col in df.columns]
    return df


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = flatten_yfinance_columns(df.copy())
    if df.empty:
        return df

    df = df.reset_index()
    timestamp_col = next(
        (c for c in df.columns if c.lower() in {"datetime", "date", "timestamp", "timestamps"}),
        df.columns[0],
    )
    df = df.rename(columns={timestamp_col: "timestamps"})

    rename = {
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "adj_close": "adj_close",
        "volume": "volume",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    required = ["timestamps", "open", "high", "low", "close"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after normalization: {missing}")

    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["amount"] = df["volume"].fillna(0) * df[["open", "high", "low", "close"]].mean(axis=1)

    df["timestamps"] = pd.to_datetime(df["timestamps"])
    if df["timestamps"].dt.tz is None:
        df["timestamps"] = df["timestamps"].dt.tz_localize(IST)
    else:
        df["timestamps"] = df["timestamps"].dt.tz_convert(IST)

    numeric_cols = ["open", "high", "low", "close", "volume", "amount"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[["timestamps", "open", "high", "low", "close", "volume", "amount"]]
    return df.dropna(subset=["open", "high", "low", "close"]).sort_values("timestamps").reset_index(drop=True)


def with_bar_availability(
    df: pd.DataFrame,
    interval_minutes: int,
    *,
    daily: bool = False,
) -> pd.DataFrame:
    """Attach causal candle times while preserving ``timestamps`` as bar start.

    Market-data providers label intraday candles by their opening time.  A candle
    is not observable until its closing time, so decisions must filter on
    ``available_at`` rather than ``timestamps``.
    """
    if df.empty:
        return df.copy()
    out = df.copy()
    starts = pd.to_datetime(out["timestamps"])
    if starts.dt.tz is None:
        starts = starts.dt.tz_localize(IST)
    else:
        starts = starts.dt.tz_convert(IST)
    if daily:
        session_dates = starts.dt.date
        starts = pd.Series(
            [pd.Timestamp(datetime.combine(value, MARKET_OPEN), tz=IST) for value in session_dates],
            index=out.index,
        )
        ends = pd.Series(
            [pd.Timestamp(datetime.combine(value, MARKET_CLOSE), tz=IST) for value in session_dates],
            index=out.index,
        )
    else:
        ends = starts + pd.Timedelta(minutes=interval_minutes)
    out["timestamps"] = starts
    out["bar_start"] = starts
    out["bar_end"] = ends
    out["available_at"] = ends
    return out


def fetch_yfinance(symbol_key: str, interval: str) -> pd.DataFrame:
    if yf is None:
        raise RuntimeError("yfinance is not installed. Run pip install yfinance first.")

    symbol = SYMBOLS[symbol_key]["yfinance"]
    cfg = INTERVALS[interval]
    raw = yf.download(symbol, period=cfg["period"], interval=cfg["yf"], progress=False, auto_adjust=False)
    df = normalize_ohlcv(raw)
    if df.empty:
        raise RuntimeError(f"No {interval} candles returned for {symbol_key} ({symbol}).")
    return with_bar_availability(df, cfg["minutes"], daily=interval == "1d")


def filter_regular_session(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    ts = df["timestamps"].dt.tz_convert(IST)
    is_weekday = ts.dt.weekday < 5
    intraday = (ts.dt.time >= MARKET_OPEN) & (ts.dt.time < MARKET_CLOSE)
    return df[is_weekday & intraday].reset_index(drop=True)


def make_future_timestamps(last_ts: pd.Timestamp, interval: str, pred_len: int) -> pd.Series:
    if interval == "1d":
        dates = []
        current = last_ts.to_pydatetime().astimezone(IST) + timedelta(days=1)
        while len(dates) < pred_len:
            if current.weekday() < 5:
                dates.append(pd.Timestamp(current))
            current += timedelta(days=1)
        return pd.Series(dates, name="timestamps")

    step = timedelta(minutes=INTERVALS[interval]["minutes"])
    if pred_len <= 0:
        close_dt = datetime.combine(last_ts.date(), MARKET_CLOSE, tzinfo=IST)
        current = last_ts.to_pydatetime().astimezone(IST) + step
        dates = []
        while current < close_dt:
            dates.append(pd.Timestamp(current))
            current += step
        if not dates:
            dates = [pd.Timestamp(last_ts.to_pydatetime().astimezone(IST) + step)]
        return pd.Series(dates, name="timestamps")

    return pd.Series([pd.Timestamp(last_ts.to_pydatetime().astimezone(IST) + step * i) for i in range(1, pred_len + 1)], name="timestamps")


def trim_context(df: pd.DataFrame, as_of: datetime | None, lookback: int, min_lookback: int) -> pd.DataFrame:
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).tz_convert(IST)
        if "available_at" not in df.columns:
            raise RuntimeError("Causal as-of filtering requires an available_at column.")
        df = df[pd.to_datetime(df["available_at"]) <= cutoff].reset_index(drop=True)
    if len(df) < min_lookback:
        raise RuntimeError(f"Need at least {min_lookback} candles, only found {len(df)}.")
    return df.tail(min(lookback, len(df))).reset_index(drop=True)


def load_model(model_name: str, device: str) -> KronosPredictor:
    cfg = MODELS[model_name]
    tokenizer = KronosTokenizer.from_pretrained(cfg["tokenizer_id"], revision=cfg["tokenizer_revision"])
    model = Kronos.from_pretrained(cfg["model_id"], revision=cfg["model_revision"])
    tokenizer.eval()
    model.eval()
    return KronosPredictor(model, tokenizer, device=device, max_context=cfg["max_context"])


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def write_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    if "timestamps" in out.columns:
        out["timestamps"] = out["timestamps"].astype(str)
    else:
        out.index = out.index.astype(str)
    out.to_csv(path, index=False)


def prediction_to_csv(pred_df: pd.DataFrame, path: Path) -> None:
    out = pred_df.reset_index().rename(columns={"index": "timestamps"})
    if "timestamps" not in out.columns:
        out = out.rename(columns={out.columns[0]: "timestamps"})
    out["timestamps"] = out["timestamps"].astype(str)
    out.to_csv(path, index=False)


def run_predict(args: argparse.Namespace) -> Path:
    as_of = pd.Timestamp(args.as_of).to_pydatetime() if args.as_of else None
    device = resolve_device(args.device)
    run_id = now_ist().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"{run_id}_{args.model}_{args.provider}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run directory: {run_dir}")
    print(f"Device: {device}")

    fetched: dict[tuple[str, str], pd.DataFrame] = {}
    for symbol in args.symbols:
        for interval in args.intervals:
            df = fetch_yfinance(symbol, interval)
            if interval != "1d":
                df = filter_regular_session(df)
            fetched[(symbol, interval)] = df
            print(f"{symbol} {interval}: fetched {len(df)} candles through {df['timestamps'].iloc[-1]}")

    if args.dry_run:
        return run_dir

    predictor = load_model(args.model, device)
    artifacts: list[PredictionArtifact] = []

    for symbol in args.symbols:
        meta = SYMBOLS[symbol]
        for interval in args.intervals:
            context = trim_context(fetched[(symbol, interval)], as_of, args.lookback, args.min_lookback)
            last_ts = context["timestamps"].iloc[-1]
            y_timestamp = make_future_timestamps(last_ts, interval, args.pred_len)
            pred_len = len(y_timestamp)

            context_path = run_dir / f"{symbol}_{interval}_context.csv"
            write_csv(context, context_path)

            x_df = context[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
            x_timestamp = pd.Series(context["timestamps"].reset_index(drop=True), name="timestamps")

            for mode in args.modes:
                params = MODES[mode]
                print(f"Predicting {symbol} {interval} {mode}: {pred_len} bars")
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

                pred_path = run_dir / f"{symbol}_{interval}_{mode}_prediction.csv"
                prediction_to_csv(pred_df, pred_path)
                artifacts.append(
                    PredictionArtifact(
                        symbol=symbol,
                        display_name=meta["display_name"],
                        interval=interval,
                        mode=mode,
                        context_path=relative_path(context_path),
                        prediction_path=relative_path(pred_path),
                        actual_path=None,
                        start_context=str(context["timestamps"].iloc[0]),
                        end_context=str(context["timestamps"].iloc[-1]),
                        prediction_start=str(y_timestamp.iloc[0]),
                        prediction_end=str(y_timestamp.iloc[-1]),
                        lookback_rows=len(context),
                        pred_len=pred_len,
                        mode_params=params,
                        provider=args.provider,
                        model_name=args.model,
                        device=device,
                    )
                )

    manifest = {
        "run_id": run_dir.name,
        "created_at": now_ist().isoformat(),
        "market": "India NSE indices",
        "provider": args.provider,
        "model": args.model,
        "model_id": MODELS[args.model]["model_id"],
        "model_revision": MODELS[args.model]["model_revision"],
        "tokenizer_id": MODELS[args.model]["tokenizer_id"],
        "tokenizer_revision": MODELS[args.model]["tokenizer_revision"],
        "time_contract": {
            "timestamps": "bar_start",
            "context_rule": "available_at <= as_of",
        },
        "device": device,
        "symbols": args.symbols,
        "intervals": args.intervals,
        "modes": args.modes,
        "note": "Analysis-only experiment. Do not use as a trading signal without separate validation.",
        "kite": {
            "status": "MCP verified in chat; local script currently uses yfinance fallback.",
            "tokens": {key: SYMBOLS[key]["kite_token"] for key in args.symbols},
        },
        "artifacts": [asdict(item) for item in artifacts],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    render_report(run_dir)
    print(f"Report: {run_dir / 'report.html'}")
    return run_dir


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "timestamps" in df.columns:
        df["timestamps"] = pd.to_datetime(df["timestamps"])
        if df["timestamps"].dt.tz is None:
            df["timestamps"] = df["timestamps"].dt.tz_localize(IST)
        else:
            df["timestamps"] = df["timestamps"].dt.tz_convert(IST)
    return df


def fetch_actual_for_artifact(artifact: dict, provider: str) -> pd.DataFrame:
    symbol = artifact["symbol"]
    interval = artifact["interval"]
    df = fetch_yfinance(symbol, interval)
    if interval != "1d":
        df = filter_regular_session(df)

    start = pd.Timestamp(artifact["prediction_start"]).tz_convert(IST)
    end = pd.Timestamp(artifact["prediction_end"]).tz_convert(IST)
    actual = df[(df["timestamps"] >= start) & (df["timestamps"] <= end)].copy()
    return actual.reset_index(drop=True)


def compute_metrics(pred: pd.DataFrame, actual: pd.DataFrame, last_context_close: float) -> dict:
    merged = pred.merge(actual, on="timestamps", suffixes=("_pred", "_actual"))
    if merged.empty:
        return {"matched_bars": 0}

    close_error = merged["close_pred"] - merged["close_actual"]
    close_actual = merged["close_actual"].replace(0, np.nan)
    pred_moves = merged["close_pred"].diff()
    actual_moves = merged["close_actual"].diff()
    pred_moves.iloc[0] = merged["close_pred"].iloc[0] - last_context_close
    actual_moves.iloc[0] = merged["close_actual"].iloc[0] - last_context_close

    direction_hits = np.sign(pred_moves) == np.sign(actual_moves)
    pred_range = merged["high_pred"] - merged["low_pred"]
    actual_range = merged["high_actual"] - merged["low_actual"]

    return {
        "matched_bars": int(len(merged)),
        "close_mae": float(np.mean(np.abs(close_error))),
        "close_rmse": float(math.sqrt(np.mean(np.square(close_error)))),
        "close_mape_pct": float(np.nanmean(np.abs(close_error / close_actual)) * 100),
        "final_close_error": float(close_error.iloc[-1]),
        "direction_accuracy_pct": float(np.mean(direction_hits) * 100),
        "range_mae": float(np.mean(np.abs(pred_range - actual_range))),
    }


def run_evaluate(args: argparse.Namespace) -> None:
    manifest_path = args.run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []

    for artifact in manifest["artifacts"]:
        actual = fetch_actual_for_artifact(artifact, args.provider)
        actual_path = args.run_dir / f"{artifact['symbol']}_{artifact['interval']}_actual.csv"
        write_csv(actual, actual_path)
        artifact["actual_path"] = relative_path(actual_path)

        pred = load_csv(ROOT / artifact["prediction_path"])
        context = load_csv(ROOT / artifact["context_path"])
        last_context_close = float(context["close"].iloc[-1])
        metrics = compute_metrics(pred, actual, last_context_close)
        artifact["metrics"] = metrics
        rows.append(
            {
                "symbol": artifact["symbol"],
                "interval": artifact["interval"],
                "mode": artifact["mode"],
                **metrics,
            }
        )
        print(f"{artifact['symbol']} {artifact['interval']} {artifact['mode']}: {metrics}")

    summary = pd.DataFrame(rows)
    summary_path = args.run_dir / "evaluation_summary.csv"
    summary.to_csv(summary_path, index=False)
    manifest["evaluated_at"] = now_ist().isoformat()
    manifest["evaluation_summary_path"] = relative_path(summary_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    render_report(args.run_dir)
    print(f"Updated report: {args.run_dir / 'report.html'}")


def make_chart(artifact: dict) -> str:
    context = load_csv(ROOT / artifact["context_path"])
    pred = load_csv(ROOT / artifact["prediction_path"])
    actual = load_csv(ROOT / artifact["actual_path"]) if artifact.get("actual_path") else pd.DataFrame()
    context_tail = context.tail(min(len(context), 160))

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=context_tail["timestamps"],
            open=context_tail["open"],
            high=context_tail["high"],
            low=context_tail["low"],
            close=context_tail["close"],
            name="Context",
            increasing_line_color="#1f9d8a",
            decreasing_line_color="#d94f4f",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred["timestamps"],
            y=pred["close"],
            mode="lines+markers",
            name=f"Prediction: {artifact['mode']}",
            line={"color": "#3366cc", "width": 2},
        )
    )
    if not actual.empty:
        fig.add_trace(
            go.Scatter(
                x=actual["timestamps"],
                y=actual["close"],
                mode="lines+markers",
                name="Actual close",
                line={"color": "#111111", "width": 2},
            )
        )

    title = f"{artifact['display_name']} {artifact['interval']} {artifact['mode']}"
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=460,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        xaxis_rangeslider_visible=False,
        yaxis_title="Price",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def render_report(run_dir: Path) -> None:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    charts = []
    for artifact in manifest["artifacts"]:
        metrics = artifact.get("metrics", {})
        metric_html = ""
        if metrics:
            metric_html = "<dl>" + "".join(
                f"<dt>{key}</dt><dd>{value:.4f}</dd>" if isinstance(value, float) else f"<dt>{key}</dt><dd>{value}</dd>"
                for key, value in metrics.items()
            ) + "</dl>"
        charts.append(f"<section><div class='meta'>{metric_html}</div>{make_chart(artifact)}</section>")

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kronos Market Test - {manifest['run_id']}</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f6f7f9; color: #1f2933; }}
    header {{ padding: 24px 32px; background: #0f172a; color: white; }}
    main {{ padding: 24px 32px; }}
    section {{ background: white; border: 1px solid #d7dde5; border-radius: 8px; margin-bottom: 24px; padding: 16px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-top: 14px; }}
    .pill {{ background: #eef2f7; border-radius: 6px; padding: 10px 12px; }}
    .meta dl {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 8px 18px; margin: 0 0 10px; }}
    .meta dt {{ font-size: 12px; color: #52606d; }}
    .meta dd {{ margin: 2px 0 8px; font-weight: 600; }}
    a {{ color: #2563eb; }}
  </style>
</head>
<body>
  <header>
    <h1>Kronos Market Test</h1>
    <p>{manifest['run_id']}</p>
  </header>
  <main>
    <section>
      <h2>Run Summary</h2>
      <div class="grid">
        <div class="pill"><strong>Created</strong><br>{manifest.get('created_at', '')}</div>
        <div class="pill"><strong>Provider</strong><br>{manifest.get('provider', '')}</div>
        <div class="pill"><strong>Model</strong><br>{manifest.get('model', '')}</div>
        <div class="pill"><strong>Device</strong><br>{manifest.get('device', '')}</div>
      </div>
      <p>{manifest.get('note', '')}</p>
    </section>
    {''.join(charts)}
  </main>
</body>
</html>
"""
    (run_dir / "report.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.command == "predict":
        run_predict(args)
    elif args.command == "evaluate":
        run_evaluate(args)
    else:  # pragma: no cover
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
