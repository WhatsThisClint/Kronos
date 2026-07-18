from __future__ import annotations

import pandas as pd

from market_tests.tax_tally import (
    TaxConfig,
    aggregate_period,
    aggregate_yearly,
    normalize_tax_bucket,
    normalize_trades,
)


def test_bucket_aliases_normalize_common_segments() -> None:
    assert normalize_tax_bucket("equity intraday") == "speculative_business"
    assert normalize_tax_bucket("F&O") == "non_spec_business"
    assert normalize_tax_bucket("stcg") == "stcg_111a"
    assert normalize_tax_bucket("delivery-ltcg") == "ltcg_112a"


def test_normalize_kronos_trade_instances_uses_closed_pnl_and_signal_date() -> None:
    raw = pd.DataFrame(
        [
            {"signal_time": "2026-06-01 10:30:00+05:30", "status": "CLOSED", "symbol": "A.NS", "pnl_rupees": 100.0},
            {"signal_time": "2026-06-01 13:30:00+05:30", "status": "FILTERED", "symbol": "A.NS", "pnl_rupees": 500.0},
            {"signal_time": "2026-06-02 10:30:00+05:30", "status": "CLOSED", "symbol": "B.NS", "pnl_rupees": -40.0},
        ]
    )

    trades = normalize_trades(raw, default_tax_bucket="equity_intraday")

    assert len(trades) == 2
    assert trades["realized_pnl_rupees"].sum() == 60.0
    assert set(trades["trade_date"]) == {"2026-06-01", "2026-06-02"}
    assert set(trades["tax_bucket"]) == {"speculative_business"}


def test_period_reserve_uses_positive_bucket_profit_only() -> None:
    raw = pd.DataFrame(
        [
            {"trade_date": "2026-06-01", "tax_bucket": "equity_intraday", "pnl_rupees": 100.0},
            {"trade_date": "2026-06-02", "tax_bucket": "equity_intraday", "pnl_rupees": -40.0},
            {"trade_date": "2026-06-02", "tax_bucket": "fno", "pnl_rupees": 200.0},
        ]
    )
    config = TaxConfig(business_tax_rate_pct=30.0, cess_rate_pct=4.0)

    trades = normalize_trades(raw, default_tax_bucket="equity_intraday", include_statuses=())
    monthly = aggregate_period(trades, "month", config)

    spec_row = monthly[monthly["tax_bucket"] == "speculative_business"].iloc[0]
    fno_row = monthly[monthly["tax_bucket"] == "non_spec_business"].iloc[0]
    assert spec_row["realized_pnl_rupees"] == 60.0
    assert spec_row["estimated_tax_reserve_rupees"] == 18.72
    assert fno_row["estimated_tax_reserve_rupees"] == 62.4


def test_yearly_summary_applies_ltcg_exemption_and_capital_loss_offset() -> None:
    raw = pd.DataFrame(
        [
            {"trade_date": "2026-04-01", "tax_bucket": "stcg", "pnl_rupees": -10000.0},
            {"trade_date": "2026-04-02", "tax_bucket": "ltcg", "pnl_rupees": 150000.0},
            {"trade_date": "2026-04-03", "tax_bucket": "fno", "pnl_rupees": -3000.0},
        ]
    )
    config = TaxConfig(ltcg_exemption_rupees=125000.0, ltcg_rate_pct=12.5, cess_rate_pct=4.0)

    trades = normalize_trades(raw, include_statuses=())
    yearly = aggregate_yearly(trades, config)

    row = yearly.iloc[0]
    assert row["taxable_ltcg_112a_rupees"] == 15000.0
    assert row["estimated_tax_reserve_rupees"] == 1950.0
    assert row["non_spec_loss_tracking_rupees"] == 3000.0
