from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.kronos_market_test import fetch_yfinance, filter_regular_session, load_csv, relative_path


IST = ZoneInfo("Asia/Kolkata")


@dataclass
class PaperTrade:
    trade_id: str
    symbol: str
    display_name: str
    interval: str
    side: str
    planned_entry_ts: str
    planned_exit_ts: str
    reference_close: float
    median_predicted_final_close: float
    expected_move_points: float
    expected_move_pct: float
    target_points: float
    stop_points: float
    agreement: int
    agreeing_modes: list[str]
    skipped: bool = False
    skip_reason: str = ""
    status: str = "PLANNED"
    entry_price: float | None = None
    exit_price: float | None = None
    exit_ts: str | None = None
    exit_reason: str | None = None
    pnl_points: float | None = None
    pnl_pct: float | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create and evaluate synthetic paper trades from Kronos predictions.")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create", help="Create a paper-trading session from a prediction run.")
    create.add_argument("--run-dir", type=Path, required=True)
    create.add_argument("--min-agreement", type=int, default=2)
    create.add_argument("--min-edge-pct", type=float, default=0.10, help="Minimum predicted move percentage required to plan a trade.")
    create.add_argument("--risk-reward", type=float, default=2.0, help="Target distance divided by stop distance.")
    create.add_argument("--quantity", type=float, default=1.0, help="Synthetic quantity/lot multiplier.")

    evaluate = sub.add_parser("evaluate", help="Evaluate planned paper trades against actual candles.")
    evaluate.add_argument("--session-dir", type=Path, required=True)
    evaluate.add_argument("--provider", choices=["yfinance"], default="yfinance")

    return parser.parse_args()


def now_ist() -> datetime:
    return datetime.now(IST)


def read_manifest(run_dir: Path) -> dict:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def direction(value: float, threshold_pct: float, reference: float) -> str:
    pct = (value / reference) * 100 if reference else 0
    if pct >= threshold_pct:
        return "LONG"
    if pct <= -threshold_pct:
        return "SHORT"
    return "FLAT"


def create_trades(args: argparse.Namespace) -> Path:
    manifest = read_manifest(args.run_dir)
    session_id = now_ist().strftime("%Y%m%d_%H%M%S")
    session_dir = args.run_dir / "paper_trades" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, str], list[dict]] = {}
    for artifact in manifest["artifacts"]:
        grouped.setdefault((artifact["symbol"], artifact["interval"]), []).append(artifact)

    trades: list[PaperTrade] = []
    skipped: list[PaperTrade] = []

    for (symbol, interval), artifacts in sorted(grouped.items()):
        rows = []
        context = load_csv(ROOT / artifacts[0]["context_path"])
        reference_close = float(context["close"].iloc[-1])

        for artifact in artifacts:
            pred = load_csv(ROOT / artifact["prediction_path"])
            final_close = float(pred["close"].iloc[-1])
            move = final_close - reference_close
            rows.append(
                {
                    "mode": artifact["mode"],
                    "artifact": artifact,
                    "final_close": final_close,
                    "move": move,
                    "direction": direction(move, args.min_edge_pct, reference_close),
                }
            )

        long_modes = [row for row in rows if row["direction"] == "LONG"]
        short_modes = [row for row in rows if row["direction"] == "SHORT"]
        chosen = long_modes if len(long_modes) >= len(short_modes) else short_modes
        side = "LONG" if chosen is long_modes else "SHORT"

        if len(chosen) < args.min_agreement:
            skipped.append(
                PaperTrade(
                    trade_id=f"{symbol}_{interval}",
                    symbol=symbol,
                    display_name=artifacts[0]["display_name"],
                    interval=interval,
                    side="NONE",
                    planned_entry_ts=artifacts[0]["prediction_start"],
                    planned_exit_ts=artifacts[0]["prediction_end"],
                    reference_close=reference_close,
                    median_predicted_final_close=float(np.median([row["final_close"] for row in rows])),
                    expected_move_points=0.0,
                    expected_move_pct=0.0,
                    target_points=0.0,
                    stop_points=0.0,
                    agreement=max(len(long_modes), len(short_modes)),
                    agreeing_modes=[row["mode"] for row in chosen],
                    skipped=True,
                    skip_reason=f"Only {len(chosen)} modes agreed; need {args.min_agreement}.",
                    status="SKIPPED",
                )
            )
            continue

        median_final = float(np.median([row["final_close"] for row in chosen]))
        expected_move = median_final - reference_close
        signed_expected = expected_move if side == "LONG" else -expected_move
        expected_pct = (signed_expected / reference_close) * 100
        target_points = abs(signed_expected)
        stop_points = target_points / args.risk_reward if args.risk_reward else target_points

        if expected_pct < args.min_edge_pct:
            skipped.append(
                PaperTrade(
                    trade_id=f"{symbol}_{interval}",
                    symbol=symbol,
                    display_name=artifacts[0]["display_name"],
                    interval=interval,
                    side=side,
                    planned_entry_ts=artifacts[0]["prediction_start"],
                    planned_exit_ts=artifacts[0]["prediction_end"],
                    reference_close=reference_close,
                    median_predicted_final_close=median_final,
                    expected_move_points=signed_expected,
                    expected_move_pct=expected_pct,
                    target_points=target_points,
                    stop_points=stop_points,
                    agreement=len(chosen),
                    agreeing_modes=[row["mode"] for row in chosen],
                    skipped=True,
                    skip_reason=f"Expected edge {expected_pct:.3f}% below threshold {args.min_edge_pct:.3f}%.",
                    status="SKIPPED",
                )
            )
            continue

        trades.append(
            PaperTrade(
                trade_id=f"{symbol}_{interval}_{side.lower()}",
                symbol=symbol,
                display_name=artifacts[0]["display_name"],
                interval=interval,
                side=side,
                planned_entry_ts=artifacts[0]["prediction_start"],
                planned_exit_ts=artifacts[0]["prediction_end"],
                reference_close=reference_close,
                median_predicted_final_close=median_final,
                expected_move_points=signed_expected,
                expected_move_pct=expected_pct,
                target_points=target_points,
                stop_points=stop_points,
                agreement=len(chosen),
                agreeing_modes=[row["mode"] for row in chosen],
            )
        )

    payload = {
        "session_id": session_dir.name,
        "created_at": now_ist().isoformat(),
        "source_run": str(args.run_dir.resolve()),
        "source_run_id": manifest["run_id"],
        "quantity": args.quantity,
        "rules": {
            "min_agreement": args.min_agreement,
            "min_edge_pct": args.min_edge_pct,
            "risk_reward": args.risk_reward,
            "entry": "first actual candle open at planned_entry_ts when evaluated",
            "exit": "target, stop, or planned horizon close; stop wins if stop and target touch in same candle",
            "note": "Synthetic index paper trades only. No broker orders are placed.",
        },
        "trades": [asdict(trade) for trade in trades],
        "skipped": [asdict(trade) for trade in skipped],
    }
    (session_dir / "paper_session.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(payload["trades"]).to_csv(session_dir / "planned_trades.csv", index=False)
    pd.DataFrame(payload["skipped"]).to_csv(session_dir / "skipped_trades.csv", index=False)
    render_report(session_dir)

    print(f"Paper session: {session_dir}")
    print(f"Planned trades: {len(trades)}")
    print(f"Skipped setups: {len(skipped)}")
    return session_dir


def fetch_actual(symbol: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = fetch_yfinance(symbol, interval)
    if interval != "1d":
        df = filter_regular_session(df)
    actual = df[(df["timestamps"] >= start) & (df["timestamps"] <= end)].copy()
    return actual.reset_index(drop=True)


def evaluate_trade(trade: dict, actual: pd.DataFrame, quantity: float) -> dict:
    if actual.empty:
        trade.update({"status": "PENDING", "exit_reason": "No actual candles available yet."})
        return trade

    entry = float(actual["open"].iloc[0])
    side_mult = 1 if trade["side"] == "LONG" else -1
    target = entry + side_mult * float(trade["target_points"])
    stop = entry - side_mult * float(trade["stop_points"])

    exit_price = float(actual["close"].iloc[-1])
    exit_ts = str(actual["timestamps"].iloc[-1])
    planned_exit = pd.Timestamp(trade["planned_exit_ts"]).tz_convert(IST)
    exit_reason = "HORIZON"

    for _, row in actual.iterrows():
        high = float(row["high"])
        low = float(row["low"])
        if trade["side"] == "LONG":
            stop_hit = low <= stop
            target_hit = high >= target
        else:
            stop_hit = high >= stop
            target_hit = low <= target

        if stop_hit and target_hit:
            exit_price = stop
            exit_ts = str(row["timestamps"])
            exit_reason = "STOP_AND_TARGET_SAME_CANDLE_STOP_FIRST"
            break
        if stop_hit:
            exit_price = stop
            exit_ts = str(row["timestamps"])
            exit_reason = "STOP"
            break
        if target_hit:
            exit_price = target
            exit_ts = str(row["timestamps"])
            exit_reason = "TARGET"
            break

    if exit_reason == "HORIZON" and actual["timestamps"].iloc[-1] < planned_exit:
        exit_reason = "OPEN_MARK_TO_MARKET"
        status = "OPEN"
    else:
        status = "CLOSED"

    pnl_points = (exit_price - entry) * side_mult
    trade.update(
        {
            "status": status,
            "entry_price": entry,
            "exit_price": exit_price,
            "exit_ts": exit_ts,
            "exit_reason": exit_reason,
            "pnl_points": pnl_points * quantity,
            "pnl_pct": (pnl_points / entry) * 100 if entry else None,
        }
    )
    return trade


def evaluate_session(args: argparse.Namespace) -> None:
    session_path = args.session_dir / "paper_session.json"
    payload = json.loads(session_path.read_text(encoding="utf-8"))
    quantity = float(payload.get("quantity", 1.0))
    evaluated = []

    for trade in payload["trades"]:
        start = pd.Timestamp(trade["planned_entry_ts"]).tz_convert(IST)
        end = pd.Timestamp(trade["planned_exit_ts"]).tz_convert(IST)
        actual = fetch_actual(trade["symbol"], trade["interval"], start, end)
        actual_path = args.session_dir / f"{trade['trade_id']}_actual.csv"
        if not actual.empty:
            out = actual.copy()
            out["timestamps"] = out["timestamps"].astype(str)
            out.to_csv(actual_path, index=False)
            trade["actual_path"] = relative_path(actual_path)
        evaluated.append(evaluate_trade(trade, actual, quantity))

    payload["trades"] = evaluated
    payload["evaluated_at"] = now_ist().isoformat()
    session_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(evaluated).to_csv(args.session_dir / "evaluated_trades.csv", index=False)
    render_report(args.session_dir)

    summary = pd.DataFrame(evaluated)
    if not summary.empty and "pnl_points" in summary:
        print(summary[["trade_id", "side", "status", "exit_reason", "pnl_points", "pnl_pct"]].to_string(index=False))
        closed = summary[summary["status"] == "CLOSED"]
        if not closed.empty:
            print(f"Total synthetic P&L points: {closed['pnl_points'].sum():.2f}")
    print(f"Updated paper report: {args.session_dir / 'paper_report.html'}")


def render_report(session_dir: Path) -> None:
    payload = json.loads((session_dir / "paper_session.json").read_text(encoding="utf-8"))
    trades = payload.get("trades", [])
    skipped = payload.get("skipped", [])

    summary_rows = []
    for trade in trades:
        summary_rows.append(
            f"<tr><td>{trade['trade_id']}</td><td>{trade['side']}</td><td>{trade['interval']}</td>"
            f"<td>{trade['agreement']}</td><td>{trade['expected_move_pct']:.3f}%</td>"
            f"<td>{trade.get('status', '')}</td><td>{trade.get('exit_reason') or ''}</td>"
            f"<td>{format_number(trade.get('pnl_points'))}</td><td>{format_percent(trade.get('pnl_pct'))}</td></tr>"
        )

    skipped_rows = []
    for item in skipped:
        skipped_rows.append(
            f"<tr><td>{item['trade_id']}</td><td>{item['interval']}</td><td>{item['agreement']}</td>"
            f"<td>{item['skip_reason']}</td></tr>"
        )

    charts = []
    for trade in trades:
        if trade.get("actual_path"):
            charts.append(make_trade_chart(trade))

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Kronos Paper Trading - {payload['session_id']}</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 0; background: #f6f7f9; color: #1f2933; }}
    header {{ padding: 24px 32px; background: #0f172a; color: white; }}
    main {{ padding: 24px 32px; }}
    section {{ background: white; border: 1px solid #d7dde5; border-radius: 8px; margin-bottom: 24px; padding: 16px; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-bottom: 1px solid #e5eaf0; padding: 9px 8px; text-align: left; font-size: 14px; }}
    th {{ background: #eef2f7; }}
    .note {{ color: #52606d; }}
  </style>
</head>
<body>
  <header>
    <h1>Kronos Paper Trading</h1>
    <p>{payload['session_id']}</p>
  </header>
  <main>
    <section>
      <h2>Rules</h2>
      <p class="note">{payload['rules']['note']}</p>
      <p>Minimum agreement: {payload['rules']['min_agreement']} modes. Minimum edge: {payload['rules']['min_edge_pct']}%. Risk/reward: {payload['rules']['risk_reward']}.</p>
      <p>Source run: {payload['source_run_id']}</p>
    </section>
    <section>
      <h2>Planned / Evaluated Trades</h2>
      <table>
        <thead><tr><th>Trade</th><th>Side</th><th>Interval</th><th>Agreement</th><th>Expected Move</th><th>Status</th><th>Exit</th><th>P&L Points</th><th>P&L %</th></tr></thead>
        <tbody>{''.join(summary_rows) if summary_rows else '<tr><td colspan="9">No planned trades.</td></tr>'}</tbody>
      </table>
    </section>
    <section>
      <h2>Skipped Setups</h2>
      <table>
        <thead><tr><th>Setup</th><th>Interval</th><th>Agreement</th><th>Reason</th></tr></thead>
        <tbody>{''.join(skipped_rows) if skipped_rows else '<tr><td colspan="4">No skipped setups.</td></tr>'}</tbody>
      </table>
    </section>
    {''.join(charts)}
  </main>
</body>
</html>
"""
    (session_dir / "paper_report.html").write_text(html, encoding="utf-8")


def format_number(value: object) -> str:
    if value is None:
        return ""
    try:
        if math.isnan(float(value)):
            return ""
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def format_percent(value: object) -> str:
    if value is None:
        return ""
    try:
        if math.isnan(float(value)):
            return ""
        return f"{float(value):.3f}%"
    except (TypeError, ValueError):
        return str(value)


def make_trade_chart(trade: dict) -> str:
    actual = load_csv(ROOT / trade["actual_path"])
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=actual["timestamps"],
            open=actual["open"],
            high=actual["high"],
            low=actual["low"],
            close=actual["close"],
            name="Actual candles",
            increasing_line_color="#1f9d8a",
            decreasing_line_color="#d94f4f",
        )
    )
    if trade.get("entry_price") is not None:
        fig.add_hline(y=trade["entry_price"], line_dash="dot", line_color="#2563eb", annotation_text="Entry")
    if trade.get("exit_price") is not None:
        fig.add_hline(y=trade["exit_price"], line_dash="dash", line_color="#111827", annotation_text="Exit")
    fig.update_layout(
        title=f"{trade['display_name']} {trade['interval']} {trade['side']} paper trade",
        template="plotly_white",
        height=420,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
        xaxis_rangeslider_visible=False,
    )
    return f"<section>{fig.to_html(full_html=False, include_plotlyjs=False)}</section>"


def main() -> None:
    args = parse_args()
    if args.command == "create":
        create_trades(args)
    elif args.command == "evaluate":
        evaluate_session(args)
    else:  # pragma: no cover
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
