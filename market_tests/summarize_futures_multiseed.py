from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize futures backtest runs stored under one multi-seed directory.")
    parser.add_argument("--run-root", type=Path, required=True, help="Directory containing one run directory per seed.")
    parser.add_argument("--title", default="Futures Multi-seed Summary")
    return parser.parse_args()


def load_run_rows(run_root: Path) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(path for path in run_root.iterdir() if path.is_dir()):
        manifest_path = run_dir / "manifest.json"
        summary_path = run_dir / "strategy_summary.csv"
        if not manifest_path.exists() or not summary_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary = pd.read_csv(summary_path)
        if summary.empty:
            continue
        row = summary.iloc[0].to_dict()
        rows.append(
            {
                "run_id": run_dir.name,
                "seed": manifest.get("seed"),
                "contract": row.get("contract"),
                "interval": row.get("interval"),
                "signal_times": " ".join(manifest.get("signal_times", [])),
                "min_edge_pct": manifest.get("min_edge_pct"),
                "allowed_sides": " ".join(manifest.get("allowed_sides", [])),
                "trades": int(row.get("trades", 0)),
                "wins": int(row.get("wins", 0)),
                "win_rate_pct": float(row.get("win_rate_pct", 0.0)),
                "gross_pnl_rupees": float(row.get("gross_pnl_rupees", 0.0)),
                "net_pnl_rupees": float(row.get("net_pnl_rupees", 0.0)),
                "ending_cash": float(row.get("ending_cash", manifest.get("starting_cash", 0.0))),
                "return_on_avg_margin_pct": float(row.get("return_on_avg_margin_pct", 0.0)),
                "report": str(run_dir / "futures_backtest_report.html"),
            }
        )
    if not rows:
        raise RuntimeError(f"No futures run summaries found under {run_root}")
    return pd.DataFrame(rows).sort_values("seed")


def aggregate(rows: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "evidence_unit": "seed_sensitivity_on_shared_market_path",
                "pooled_inference_allowed": False,
                "independent_market_samples": 1,
                "seeds": int(len(rows)),
                # Retained for compatibility; never interpret this sum as independent observations.
                "total_trades": int(rows["trades"].sum()),
                "all_seeds_positive": bool((rows["net_pnl_rupees"] > 0).all()),
                "positive_seed_rate_pct": float((rows["net_pnl_rupees"] > 0).mean() * 100),
                "mean_trades_per_seed": float(rows["trades"].mean()),
                "mean_net_pnl_rupees": float(rows["net_pnl_rupees"].mean()),
                "median_net_pnl_rupees": float(rows["net_pnl_rupees"].median()),
                "min_net_pnl_rupees": float(rows["net_pnl_rupees"].min()),
                "max_net_pnl_rupees": float(rows["net_pnl_rupees"].max()),
                "seed_pnl_std_rupees": float(rows["net_pnl_rupees"].std(ddof=0)),
                "mean_win_rate_pct": float(rows["win_rate_pct"].mean()),
                "mean_return_on_avg_margin_pct": float(rows["return_on_avg_margin_pct"].mean()),
            }
        ]
    )


def render_html(run_root: Path, title: str, rows: pd.DataFrame, stats: pd.DataFrame) -> None:
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px; color: #1f2933; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
    th, td {{ border: 1px solid #d7dde5; padding: 6px 8px; text-align: right; }}
    th {{ background: #eef2f7; }}
    td:first-child, th:first-child {{ text-align: left; }}
    .note {{ color: #52606d; line-height: 1.45; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p class="note"><strong>Sensitivity analysis, not independent evidence.</strong> Seeds reuse the same market dates and opportunities. Do not pool their trades, multiply sample size, or compute market-confidence claims from seed count. Futures proxy mode uses index candles with futures lot sizing. No live orders placed.</p>
  <h2>Aggregate</h2>
  {stats.to_html(index=False, float_format=lambda value: f"{value:,.3f}")}
  <h2>Seeds</h2>
  {rows.to_html(index=False, float_format=lambda value: f"{value:,.3f}")}
</body>
</html>"""
    (run_root / "multi_seed_report.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    rows = load_run_rows(run_root)
    stats = aggregate(rows)
    rows.to_csv(run_root / "multi_seed_summary.csv", index=False)
    stats.to_csv(run_root / "multi_seed_stats.csv", index=False)
    render_html(run_root, args.title, rows, stats)
    print(f"Summary CSV: {run_root / 'multi_seed_summary.csv'}")
    print(f"Stats CSV: {run_root / 'multi_seed_stats.csv'}")
    print(f"Report: {run_root / 'multi_seed_report.html'}")
    print(stats.to_string(index=False))
    print(rows[["seed", "trades", "wins", "win_rate_pct", "net_pnl_rupees", "ending_cash"]].to_string(index=False))


if __name__ == "__main__":
    main()
