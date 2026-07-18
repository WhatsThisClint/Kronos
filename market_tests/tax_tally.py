from __future__ import annotations

import argparse
import html
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


BUCKET_ALIASES = {
    "equity_intraday": "speculative_business",
    "intraday": "speculative_business",
    "intraday_equity": "speculative_business",
    "speculative": "speculative_business",
    "speculative_business": "speculative_business",
    "fno": "non_spec_business",
    "f&o": "non_spec_business",
    "fo": "non_spec_business",
    "futures": "non_spec_business",
    "future": "non_spec_business",
    "options": "non_spec_business",
    "option": "non_spec_business",
    "derivatives": "non_spec_business",
    "non_spec": "non_spec_business",
    "non_speculative": "non_spec_business",
    "non_spec_business": "non_spec_business",
    "delivery_stcg": "stcg_111a",
    "equity_delivery_stcg": "stcg_111a",
    "stcg": "stcg_111a",
    "stcg_111a": "stcg_111a",
    "delivery_ltcg": "ltcg_112a",
    "equity_delivery_ltcg": "ltcg_112a",
    "ltcg": "ltcg_112a",
    "ltcg_112a": "ltcg_112a",
}

BUCKET_LABELS = {
    "speculative_business": "Equity intraday / speculative business",
    "non_spec_business": "F&O / non-speculative business",
    "stcg_111a": "Delivery equity STCG 111A",
    "ltcg_112a": "Delivery equity LTCG 112A",
}

PNL_COLUMNS = (
    "net_pnl_rupees",
    "pnl_rupees",
    "net_pnl",
    "pnl",
    "realized_pnl_rupees",
    "realised_pnl_rupees",
    "realized_pnl",
    "realised_pnl",
)

GROSS_PNL_COLUMNS = ("gross_pnl_rupees", "gross_pnl")

DATE_COLUMNS = ("trade_date", "date", "signal_date", "exit_date", "order_date")

DATETIME_COLUMNS = (
    "exit_time",
    "signal_time",
    "entry_time",
    "timestamp",
    "timestamps",
    "datetime",
)

CHARGE_COLUMNS = (
    "charges_rupees",
    "costs_rupees",
    "brokerage",
    "stt",
    "ctt",
    "exchange_charges",
    "transaction_charges",
    "gst",
    "sebi_charges",
    "stamp_duty",
    "dp_charges",
    "other_charges",
)

BUSINESS_BUCKETS = {"speculative_business", "non_spec_business"}
CAPITAL_BUCKETS = {"stcg_111a", "ltcg_112a"}


@dataclass(frozen=True)
class TaxConfig:
    business_tax_rate_pct: float = 30.0
    stcg_rate_pct: float = 20.0
    ltcg_rate_pct: float = 12.5
    cess_rate_pct: float = 4.0
    ltcg_exemption_rupees: float = 125000.0
    fiscal_year_start_month: int = 4

    @property
    def business_rate(self) -> float:
        return self.business_tax_rate_pct / 100.0

    @property
    def stcg_rate(self) -> float:
        return self.stcg_rate_pct / 100.0

    @property
    def ltcg_rate(self) -> float:
        return self.ltcg_rate_pct / 100.0

    @property
    def cess_multiplier(self) -> float:
        return 1.0 + (self.cess_rate_pct / 100.0)


def _first_present(columns: Iterable[str], df: pd.DataFrame) -> str | None:
    lower_map = {str(column).lower(): column for column in df.columns}
    for column in columns:
        if column.lower() in lower_map:
            return lower_map[column.lower()]
    return None


def _numeric_series(df: pd.DataFrame, column: str | None) -> pd.Series:
    if column is None:
        return pd.Series(0.0, index=df.index)
    return pd.to_numeric(df[column], errors="coerce").fillna(0.0)


def normalize_tax_bucket(value: object, default_tax_bucket: str = "equity_intraday") -> str:
    raw = str(value if value not in (None, "") else default_tax_bucket).strip().lower()
    raw = raw.replace("-", "_").replace(" ", "_")
    if raw not in BUCKET_ALIASES:
        valid = ", ".join(sorted(set(BUCKET_ALIASES)))
        raise ValueError(f"Unsupported tax bucket '{value}'. Use one of: {valid}")
    return BUCKET_ALIASES[raw]


def infer_trade_dates(df: pd.DataFrame) -> pd.Series:
    date_column = _first_present(DATE_COLUMNS, df)
    if date_column:
        parsed = pd.to_datetime(df[date_column], errors="coerce")
        if parsed.notna().any():
            return parsed.dt.date.astype("string")

    datetime_column = _first_present(DATETIME_COLUMNS, df)
    if not datetime_column:
        raise ValueError(
            "Could not infer trade date. Provide trade_date/date/signal_date, "
            "or a datetime column such as signal_time/exit_time."
        )
    parsed = pd.to_datetime(df[datetime_column], errors="coerce")
    if not parsed.notna().any():
        raise ValueError(f"Could not parse any dates from column '{datetime_column}'.")
    return parsed.dt.date.astype("string")


def fiscal_year_label(trade_date: pd.Timestamp, fiscal_year_start_month: int = 4) -> str:
    start_year = trade_date.year if trade_date.month >= fiscal_year_start_month else trade_date.year - 1
    return f"FY{start_year}-{(start_year + 1) % 100:02d}"


def normalize_trades(
    trades: pd.DataFrame,
    *,
    default_tax_bucket: str = "equity_intraday",
    include_statuses: Iterable[str] = ("CLOSED",),
    fiscal_year_start_month: int = 4,
) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            columns=[
                "trade_date",
                "month",
                "fiscal_year",
                "tax_bucket",
                "tax_bucket_label",
                "realized_pnl_rupees",
                "gross_pnl_rupees",
                "deducted_charges_rupees",
                "source_status",
                "source_symbol",
                "source_interval",
                "source_side",
            ]
        )

    df = trades.copy()
    status_column = _first_present(("status", "trade_status"), df)
    if status_column and include_statuses:
        keep = {status.upper() for status in include_statuses}
        df = df[df[status_column].astype(str).str.upper().isin(keep)].copy()

    if df.empty:
        return normalize_trades(pd.DataFrame(), default_tax_bucket=default_tax_bucket)

    bucket_column = _first_present(("tax_bucket", "segment", "tax_segment", "instrument_type"), df)
    if bucket_column:
        buckets = df[bucket_column].map(lambda value: normalize_tax_bucket(value, default_tax_bucket))
    else:
        buckets = pd.Series(
            normalize_tax_bucket(default_tax_bucket, default_tax_bucket),
            index=df.index,
        )

    pnl_column = _first_present(PNL_COLUMNS, df)
    gross_column = _first_present(GROSS_PNL_COLUMNS, df)
    charge_total = sum((_numeric_series(df, column) for column in CHARGE_COLUMNS if column in df.columns), pd.Series(0.0, index=df.index))

    if pnl_column:
        realized_pnl = _numeric_series(df, pnl_column)
        gross_pnl = _numeric_series(df, gross_column) if gross_column else realized_pnl + charge_total
    elif gross_column:
        gross_pnl = _numeric_series(df, gross_column)
        realized_pnl = gross_pnl - charge_total
    else:
        raise ValueError(
            "Could not infer realized P&L. Provide pnl_rupees/net_pnl_rupees, "
            "or gross_pnl_rupees plus charge columns."
        )

    trade_dates = infer_trade_dates(df)
    parsed_dates = pd.to_datetime(trade_dates, errors="coerce")
    if parsed_dates.isna().any():
        bad_count = int(parsed_dates.isna().sum())
        raise ValueError(f"{bad_count} trade rows have invalid dates.")

    def source_column(name: str) -> pd.Series:
        column = _first_present((name,), df)
        return df[column].astype("string") if column else pd.Series("", index=df.index, dtype="string")

    normalized = pd.DataFrame(
        {
            "trade_date": parsed_dates.dt.strftime("%Y-%m-%d"),
            "month": parsed_dates.dt.strftime("%Y-%m"),
            "fiscal_year": parsed_dates.map(lambda value: fiscal_year_label(value, fiscal_year_start_month)),
            "tax_bucket": buckets.values,
            "realized_pnl_rupees": realized_pnl.round(6).values,
            "gross_pnl_rupees": gross_pnl.round(6).values,
            "deducted_charges_rupees": charge_total.round(6).values,
            "source_status": df[status_column].astype("string").values if status_column else "CLOSED",
            "source_symbol": source_column("symbol").values,
            "source_interval": source_column("interval").values,
            "source_side": source_column("side").values,
        },
        index=df.index,
    )
    normalized["tax_bucket_label"] = normalized["tax_bucket"].map(BUCKET_LABELS)
    return normalized.sort_values(["trade_date", "tax_bucket", "source_symbol"]).reset_index(drop=True)


def _period_reserve(amount: float, bucket: str, config: TaxConfig) -> float:
    taxable = max(float(amount), 0.0)
    if bucket in BUSINESS_BUCKETS:
        return taxable * config.business_rate * config.cess_multiplier
    if bucket == "stcg_111a":
        return taxable * config.stcg_rate * config.cess_multiplier
    if bucket == "ltcg_112a":
        return taxable * config.ltcg_rate * config.cess_multiplier
    return 0.0


def aggregate_period(trades: pd.DataFrame, period_column: str, config: TaxConfig) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            columns=[
                period_column,
                "tax_bucket",
                "tax_bucket_label",
                "closed_trades",
                "winning_trades",
                "losing_trades",
                "realized_pnl_rupees",
                "deducted_charges_rupees",
                "estimated_tax_reserve_rupees",
                "after_reserve_pnl_rupees",
            ]
        )

    grouped = (
        trades.groupby([period_column, "tax_bucket", "tax_bucket_label"], dropna=False)
        .agg(
            closed_trades=("realized_pnl_rupees", "size"),
            winning_trades=("realized_pnl_rupees", lambda values: int((values > 0).sum())),
            losing_trades=("realized_pnl_rupees", lambda values: int((values < 0).sum())),
            realized_pnl_rupees=("realized_pnl_rupees", "sum"),
            deducted_charges_rupees=("deducted_charges_rupees", "sum"),
        )
        .reset_index()
    )
    grouped["estimated_tax_reserve_rupees"] = grouped.apply(
        lambda row: _period_reserve(row["realized_pnl_rupees"], row["tax_bucket"], config),
        axis=1,
    )
    grouped["after_reserve_pnl_rupees"] = grouped["realized_pnl_rupees"] - grouped["estimated_tax_reserve_rupees"]
    money_columns = [
        "realized_pnl_rupees",
        "deducted_charges_rupees",
        "estimated_tax_reserve_rupees",
        "after_reserve_pnl_rupees",
    ]
    grouped[money_columns] = grouped[money_columns].round(2)
    return grouped.sort_values([period_column, "tax_bucket"]).reset_index(drop=True)


def aggregate_yearly(trades: pd.DataFrame, config: TaxConfig) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            columns=[
                "fiscal_year",
                "speculative_business_pnl_rupees",
                "non_spec_business_pnl_rupees",
                "stcg_111a_pnl_rupees",
                "ltcg_112a_pnl_rupees",
                "taxable_speculative_business_rupees",
                "speculative_loss_carryforward_rupees",
                "taxable_non_spec_business_rupees",
                "non_spec_loss_tracking_rupees",
                "taxable_stcg_111a_rupees",
                "taxable_ltcg_112a_rupees",
                "capital_loss_tracking_rupees",
                "estimated_tax_reserve_rupees",
                "after_reserve_pnl_rupees",
            ]
        )

    rows = []
    for fiscal_year, year_df in trades.groupby("fiscal_year", dropna=False):
        by_bucket = year_df.groupby("tax_bucket")["realized_pnl_rupees"].sum().to_dict()
        speculative = float(by_bucket.get("speculative_business", 0.0))
        non_spec = float(by_bucket.get("non_spec_business", 0.0))
        stcg = float(by_bucket.get("stcg_111a", 0.0))
        ltcg = float(by_bucket.get("ltcg_112a", 0.0))

        taxable_speculative = max(speculative, 0.0)
        speculative_loss = max(-speculative, 0.0)
        taxable_non_spec = max(non_spec, 0.0)
        non_spec_loss = max(-non_spec, 0.0)

        stcl = max(-stcg, 0.0)
        ltcl = max(-ltcg, 0.0)
        taxable_stcg = max(stcg, 0.0)
        ltcg_after_stcl = max(ltcg - stcl, 0.0)
        taxable_ltcg = max(ltcg_after_stcl - config.ltcg_exemption_rupees, 0.0)
        capital_loss_tracking = stcl + ltcl

        reserve = (
            taxable_speculative * config.business_rate
            + taxable_non_spec * config.business_rate
            + taxable_stcg * config.stcg_rate
            + taxable_ltcg * config.ltcg_rate
        ) * config.cess_multiplier
        total_pnl = speculative + non_spec + stcg + ltcg
        rows.append(
            {
                "fiscal_year": fiscal_year,
                "speculative_business_pnl_rupees": speculative,
                "non_spec_business_pnl_rupees": non_spec,
                "stcg_111a_pnl_rupees": stcg,
                "ltcg_112a_pnl_rupees": ltcg,
                "taxable_speculative_business_rupees": taxable_speculative,
                "speculative_loss_carryforward_rupees": speculative_loss,
                "taxable_non_spec_business_rupees": taxable_non_spec,
                "non_spec_loss_tracking_rupees": non_spec_loss,
                "taxable_stcg_111a_rupees": taxable_stcg,
                "taxable_ltcg_112a_rupees": taxable_ltcg,
                "capital_loss_tracking_rupees": capital_loss_tracking,
                "estimated_tax_reserve_rupees": reserve,
                "after_reserve_pnl_rupees": total_pnl - reserve,
            }
        )

    yearly = pd.DataFrame(rows)
    money_columns = [column for column in yearly.columns if column.endswith("_rupees")]
    yearly[money_columns] = yearly[money_columns].round(2)
    return yearly.sort_values("fiscal_year").reset_index(drop=True)


def render_html_report(
    *,
    output_path: Path,
    trades_csv: Path,
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
    yearly: pd.DataFrame,
    config: TaxConfig,
) -> None:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    style = """
    body { font-family: Arial, sans-serif; margin: 24px; color: #1f2937; }
    h1 { margin-bottom: 4px; }
    h2 { margin-top: 28px; }
    table { border-collapse: collapse; width: 100%; margin-top: 8px; font-size: 13px; }
    th, td { border: 1px solid #d1d5db; padding: 6px 8px; text-align: right; }
    th:first-child, td:first-child, td:nth-child(2), th:nth-child(2) { text-align: left; }
    th { background: #f3f4f6; }
    .note { color: #4b5563; max-width: 980px; line-height: 1.45; }
    """
    assumptions = (
        f"Business-income reserve rate: {config.business_tax_rate_pct:.2f}% plus "
        f"{config.cess_rate_pct:.2f}% cess. STCG 111A: {config.stcg_rate_pct:.2f}% plus cess. "
        f"LTCG 112A: {config.ltcg_rate_pct:.2f}% plus cess after annual exemption of "
        f"Rs {config.ltcg_exemption_rupees:,.0f}. This is an estimate for reserve planning, "
        "not an income-tax return computation."
    )
    body = f"""
    <!doctype html>
    <html>
      <head><meta charset="utf-8"><title>Kronos Tax Tally</title><style>{style}</style></head>
      <body>
        <h1>Kronos Tax Tally</h1>
        <p class="note">Generated {html.escape(generated_at)} from {html.escape(str(trades_csv))}.</p>
        <p class="note">{html.escape(assumptions)}</p>
        <h2>Yearly Reserve Estimate</h2>
        {yearly.to_html(index=False, escape=True)}
        <h2>Monthly Keep-Aside View</h2>
        {monthly.to_html(index=False, escape=True)}
        <h2>Daily Keep-Aside View</h2>
        {daily.to_html(index=False, escape=True)}
      </body>
    </html>
    """
    output_path.write_text(body, encoding="utf-8")


def build_tally(
    trades_csv: Path,
    output_dir: Path,
    *,
    default_tax_bucket: str = "equity_intraday",
    config: TaxConfig | None = None,
) -> dict[str, Path]:
    config = config or TaxConfig()
    raw = pd.read_csv(trades_csv)
    trades = normalize_trades(
        raw,
        default_tax_bucket=default_tax_bucket,
        fiscal_year_start_month=config.fiscal_year_start_month,
    )
    daily = aggregate_period(trades, "trade_date", config)
    monthly = aggregate_period(trades, "month", config)
    yearly = aggregate_yearly(trades, config)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "trades": output_dir / "tax_tally_trades.csv",
        "daily": output_dir / "tax_tally_daily.csv",
        "monthly": output_dir / "tax_tally_monthly.csv",
        "yearly": output_dir / "tax_tally_yearly.csv",
        "report": output_dir / "tax_tally_report.html",
    }
    trades.to_csv(paths["trades"], index=False)
    daily.to_csv(paths["daily"], index=False)
    monthly.to_csv(paths["monthly"], index=False)
    yearly.to_csv(paths["yearly"], index=False)
    render_html_report(
        output_path=paths["report"],
        trades_csv=trades_csv,
        daily=daily,
        monthly=monthly,
        yearly=yearly,
        config=config,
    )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a tax reserve tally from realized Kronos/trading P&L CSV rows.")
    parser.add_argument("--trades-csv", required=True, type=Path, help="CSV containing realized trades or Kronos trade_instances.csv rows.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for tax tally CSVs and HTML report.")
    parser.add_argument(
        "--default-tax-bucket",
        default="equity_intraday",
        help="Tax bucket to use when the CSV lacks tax_bucket/segment. Examples: equity_intraday, fno, stcg, ltcg.",
    )
    parser.add_argument("--business-tax-rate-pct", type=float, default=30.0, help="Your marginal slab estimate for intraday/F&O business income.")
    parser.add_argument("--stcg-rate-pct", type=float, default=20.0, help="Listed equity STCG 111A rate.")
    parser.add_argument("--ltcg-rate-pct", type=float, default=12.5, help="Listed equity LTCG 112A rate.")
    parser.add_argument("--cess-rate-pct", type=float, default=4.0, help="Health and education cess estimate.")
    parser.add_argument("--ltcg-exemption-rupees", type=float, default=125000.0, help="Annual listed-equity LTCG exemption threshold.")
    parser.add_argument("--fiscal-year-start-month", type=int, default=4, help="Fiscal-year start month. India defaults to April.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.trades_csv.parent / "tax_tally"
    config = TaxConfig(
        business_tax_rate_pct=args.business_tax_rate_pct,
        stcg_rate_pct=args.stcg_rate_pct,
        ltcg_rate_pct=args.ltcg_rate_pct,
        cess_rate_pct=args.cess_rate_pct,
        ltcg_exemption_rupees=args.ltcg_exemption_rupees,
        fiscal_year_start_month=args.fiscal_year_start_month,
    )
    paths = build_tally(
        args.trades_csv,
        output_dir,
        default_tax_bucket=args.default_tax_bucket,
        config=config,
    )
    print("Tax tally written:")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
