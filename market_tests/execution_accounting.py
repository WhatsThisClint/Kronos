from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal

import pandas as pd
import numpy as np


InstrumentType = Literal["equity_intraday", "futures"]


@dataclass(frozen=True)
class IndianChargeConfig:
    """Round-trip Indian market charges expressed in basis points of notional."""

    instrument_type: InstrumentType
    stt_sell_bps: float
    stamp_buy_bps: float
    exchange_bps: float
    brokerage_bps: float = 3.0
    brokerage_cap_per_order: float = 20.0
    sebi_bps: float = 0.01
    gst_pct: float = 18.0
    slippage_bps_per_side: float = 0.0
    tick_size: float = 0.05
    effective_from: str = "2026-04-01"

    def __post_init__(self) -> None:
        rates = (
            self.stt_sell_bps,
            self.stamp_buy_bps,
            self.exchange_bps,
            self.brokerage_bps,
            self.brokerage_cap_per_order,
            self.sebi_bps,
            self.gst_pct,
            self.slippage_bps_per_side,
            self.tick_size,
        )
        if any(value < 0 for value in rates):
            raise ValueError("Charge, slippage, and tick values cannot be negative.")

    @classmethod
    def equity_intraday(cls, **overrides: float) -> "IndianChargeConfig":
        # STT 0.025% sell; stamp 0.003% buy; NSE cash exchange Rs 2.97/lakh/side.
        values = {
            "instrument_type": "equity_intraday",
            "stt_sell_bps": 2.5,
            "stamp_buy_bps": 0.3,
            "exchange_bps": 0.297,
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def futures(cls, **overrides: float) -> "IndianChargeConfig":
        # Futures STT 0.05% sell from 1 Apr 2026; NSE exchange Rs 1.73/lakh/side.
        values = {
            "instrument_type": "futures",
            "stt_sell_bps": 5.0,
            "stamp_buy_bps": 0.2,
            "exchange_bps": 0.173,
        }
        values.update(overrides)
        return cls(**values)


@dataclass(frozen=True)
class LedgerConfig:
    starting_cash: float
    instrument_type: InstrumentType
    max_concurrent_positions: int = 3
    max_allocation_pct: float = 33.0
    margin_rate: float = 0.15
    charges: IndianChargeConfig | None = None
    risk_per_trade_pct: float | None = None
    daily_loss_limit_pct: float | None = None
    weekly_loss_limit_pct: float | None = None
    max_drawdown_stop_pct: float | None = None
    stop_gap_stress_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.charges is None:
            default_charges = (
                IndianChargeConfig.futures()
                if self.instrument_type == "futures"
                else IndianChargeConfig.equity_intraday()
            )
            object.__setattr__(self, "charges", default_charges)
        if self.starting_cash <= 0:
            raise ValueError("starting_cash must be positive.")
        if self.max_concurrent_positions < 1:
            raise ValueError("max_concurrent_positions must be at least 1.")
        if not 0 < self.max_allocation_pct <= 100:
            raise ValueError("max_allocation_pct must be in (0, 100].")
        if self.instrument_type == "futures" and not 0 < self.margin_rate <= 1:
            raise ValueError("margin_rate must be in (0, 1] for futures.")
        if self.charges is None or self.charges.instrument_type != self.instrument_type:
            raise ValueError("Ledger and charge instrument types must match.")
        if not 0 <= self.stop_gap_stress_bps < 10_000:
            raise ValueError("stop_gap_stress_bps must be in [0, 10000).")
        for name in (
            "risk_per_trade_pct",
            "daily_loss_limit_pct",
            "weekly_loss_limit_pct",
            "max_drawdown_stop_pct",
        ):
            value = getattr(self, name)
            if value is not None and not 0 < value <= 100:
                raise ValueError(f"{name} must be in (0, 100] when set.")


@dataclass
class LedgerRun:
    trades: pd.DataFrame
    equity_curve: pd.DataFrame
    daily_returns: pd.DataFrame
    summary: dict


def _round_tick(price: float, tick_size: float, upward: bool) -> float:
    if tick_size <= 0:
        return price
    scaled = price / tick_size
    ticks = math.ceil(scaled - 1e-10) if upward else math.floor(scaled + 1e-10)
    return ticks * tick_size


def calculate_round_trip_costs(
    *,
    side: str,
    quantity: int,
    entry_price: float,
    exit_price: float,
    config: IndianChargeConfig,
) -> dict[str, float]:
    """Apply adverse slippage/tick rounding, then current configurable charges."""

    side = str(side).upper()
    if side not in {"LONG", "SHORT"}:
        raise ValueError("side must be LONG or SHORT.")
    if quantity < 1 or int(quantity) != quantity:
        raise ValueError("quantity must be a positive integer.")
    if entry_price <= 0 or exit_price <= 0:
        raise ValueError("entry_price and exit_price must be positive.")

    slip = config.slippage_bps_per_side / 10_000
    if side == "LONG":
        slipped_entry = entry_price * (1 + slip)
        slipped_exit = exit_price * (1 - slip)
        fill_entry = _round_tick(slipped_entry, config.tick_size, upward=True)
        fill_exit = _round_tick(slipped_exit, config.tick_size, upward=False)
        raw_gross = (exit_price - entry_price) * quantity
        fill_gross = (fill_exit - fill_entry) * quantity
    else:
        slipped_entry = entry_price * (1 - slip)
        slipped_exit = exit_price * (1 + slip)
        fill_entry = _round_tick(slipped_entry, config.tick_size, upward=False)
        fill_exit = _round_tick(slipped_exit, config.tick_size, upward=True)
        raw_gross = (entry_price - exit_price) * quantity
        fill_gross = (fill_entry - fill_exit) * quantity

    buy_notional = (fill_entry if side == "LONG" else fill_exit) * quantity
    sell_notional = (fill_exit if side == "LONG" else fill_entry) * quantity
    turnover = buy_notional + sell_notional
    brokerage = sum(
        min(notional * config.brokerage_bps / 10_000, config.brokerage_cap_per_order)
        for notional in (buy_notional, sell_notional)
    )
    exchange = turnover * config.exchange_bps / 10_000
    sebi = turnover * config.sebi_bps / 10_000
    stt = sell_notional * config.stt_sell_bps / 10_000
    stamp = buy_notional * config.stamp_buy_bps / 10_000
    gst = (brokerage + exchange + sebi) * config.gst_pct / 100
    statutory_and_broker = brokerage + exchange + sebi + stt + stamp + gst
    slippage_and_ticks = raw_gross - fill_gross

    return {
        "quantity": int(quantity),
        "entry_fill_price": float(fill_entry),
        "exit_fill_price": float(fill_exit),
        "buy_notional_rupees": float(buy_notional),
        "sell_notional_rupees": float(sell_notional),
        "turnover_rupees": float(turnover),
        "brokerage_rupees": float(brokerage),
        "exchange_charges_rupees": float(exchange),
        "sebi_charges_rupees": float(sebi),
        "stt_rupees": float(stt),
        "stamp_duty_rupees": float(stamp),
        "gst_rupees": float(gst),
        "statutory_and_broker_costs_rupees": float(statutory_and_broker),
        "slippage_and_tick_cost_rupees": float(slippage_and_ticks),
        "total_costs_rupees": float(statutory_and_broker + slippage_and_ticks),
        "gross_pnl_rupees": float(raw_gross),
        "fill_pnl_rupees": float(fill_gross),
        "net_pnl_rupees": float(fill_gross - statutory_and_broker),
    }


def _first_number(row: pd.Series, columns: tuple[str, ...]) -> float | None:
    for column in columns:
        if column not in row or pd.isna(row[column]):
            continue
        try:
            return float(row[column])
        except (TypeError, ValueError):
            continue
    return None


def _entity(row: pd.Series) -> str:
    for column in ("symbol", "tradingsymbol", "contract", "name"):
        value = row.get(column)
        if value is not None and not pd.isna(value) and str(value):
            return str(value)
    return "UNKNOWN"


def _empty_costs() -> dict[str, float]:
    return {
        key: 0.0
        for key in (
            "brokerage_rupees",
            "exchange_charges_rupees",
            "sebi_charges_rupees",
            "stt_rupees",
            "stamp_duty_rupees",
            "gst_rupees",
            "statutory_and_broker_costs_rupees",
            "slippage_and_tick_cost_rupees",
            "total_costs_rupees",
            "gross_pnl_rupees",
            "fill_pnl_rupees",
            "net_pnl_rupees",
        )
    }


def simulate_chronological_ledger(trades: pd.DataFrame, config: LedgerConfig) -> LedgerRun:
    """Execute one shared-capital ledger in entry-time order."""

    if trades.empty:
        empty = pd.DataFrame()
        return LedgerRun(empty, empty, empty, _portfolio_summary(empty, empty, config.starting_cash))

    work = trades.copy().reset_index(drop=False).rename(columns={"index": "source_row"})
    entry_time_column = "entry_time" if "entry_time" in work.columns else "signal_time"
    required = {entry_time_column, "exit_time", "entry_price", "exit_price", "side"}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"Missing ledger columns: {', '.join(sorted(missing))}")
    work["entry_time_ts"] = pd.to_datetime(work[entry_time_column], errors="coerce", utc=True)
    work["exit_time_ts"] = pd.to_datetime(work["exit_time"], errors="coerce", utc=True)
    work = work.sort_values(["entry_time_ts", "source_row"], na_position="last").reset_index(drop=True)

    equity = float(config.starting_cash)
    peak_equity = equity
    reserved = 0.0
    active: list[dict] = []
    records: list[dict] = []
    daily_realized: dict[object, float] = {}
    weekly_realized: dict[tuple[int, int], float] = {}
    daily_start_equity: dict[object, float] = {}
    weekly_start_equity: dict[tuple[int, int], float] = {}
    curve = [{"timestamp": pd.NaT, "equity": equity, "realized_pnl": 0.0, "event": "START"}]

    def close_due(timestamp: pd.Timestamp | None, close_all: bool = False) -> None:
        nonlocal equity, peak_equity, reserved, active
        due = [
            position
            for position in active
            if close_all or (timestamp is not None and position["exit_time_ts"] <= timestamp)
        ]
        for position in sorted(due, key=lambda value: (value["exit_time_ts"], value["record_index"])):
            exit_local = position["exit_time_ts"].tz_convert("Asia/Kolkata")
            session_date = exit_local.date()
            week_key = (exit_local.isocalendar().year, exit_local.isocalendar().week)
            daily_start_equity.setdefault(session_date, equity)
            weekly_start_equity.setdefault(week_key, equity)
            equity += position["net_pnl_rupees"]
            daily_realized[session_date] = daily_realized.get(session_date, 0.0) + position["net_pnl_rupees"]
            weekly_realized[week_key] = weekly_realized.get(week_key, 0.0) + position["net_pnl_rupees"]
            peak_equity = max(peak_equity, equity)
            reserved -= position["reserved_capital_rupees"]
            records[position["record_index"]]["equity_after_exit"] = equity
            records[position["record_index"]]["available_capital_after_exit"] = equity - reserved
            curve.append(
                {
                    "timestamp": position["exit_time_ts"],
                    "equity": equity,
                    "realized_pnl": position["net_pnl_rupees"],
                    "event": f"EXIT:{position['entity']}",
                }
            )
            active.remove(position)

    for _, row in work.iterrows():
        entry_ts = row["entry_time_ts"]
        exit_ts = row["exit_time_ts"]
        close_due(entry_ts if pd.notna(entry_ts) else None)
        base = {
            "source_row": int(row["source_row"]),
            "entity": _entity(row),
            "side": str(row.get("side", "")).upper(),
            "entry_time": entry_ts,
            "exit_time": exit_ts,
            "ledger_status": "REJECTED",
            "rejection_reason": "",
            "requested_quantity": 0,
            "quantity": 0,
            "lots": 0,
            "reserved_capital_rupees": 0.0,
            "equity_before_entry": equity,
            "available_capital_before_entry": equity - reserved,
            "equity_after_exit": float("nan"),
            "available_capital_after_exit": float("nan"),
            "risk_budget_rupees": 0.0,
            "planned_risk_rupees": 0.0,
            "risk_sizing_status": "NOT_CONFIGURED",
            "stressed_stop_price": float("nan"),
            "stop_risk_per_unit_rupees": 0.0,
            **_empty_costs(),
        }
        records.append(base)
        record_index = len(records) - 1

        source_status = str(row.get("status", "CLOSED")).upper()
        if source_status != "CLOSED":
            base["rejection_reason"] = "SOURCE_NOT_CLOSED"
            continue
        if pd.isna(entry_ts) or pd.isna(exit_ts) or exit_ts <= entry_ts:
            base["rejection_reason"] = "INVALID_TIMESTAMPS"
            continue
        if base["side"] not in {"LONG", "SHORT"}:
            base["rejection_reason"] = "INVALID_SIDE"
            continue
        entry_price = _first_number(row, ("entry_price",))
        exit_price = _first_number(row, ("exit_price",))
        if entry_price is None or exit_price is None or entry_price <= 0 or exit_price <= 0:
            base["rejection_reason"] = "INVALID_PRICES"
            continue

        entry_local = entry_ts.tz_convert("Asia/Kolkata")
        session_date = entry_local.date()
        week_key = (entry_local.isocalendar().year, entry_local.isocalendar().week)
        daily_start_equity.setdefault(session_date, equity)
        weekly_start_equity.setdefault(week_key, equity)
        if (
            config.daily_loss_limit_pct is not None
            and daily_realized.get(session_date, 0.0)
            <= -daily_start_equity[session_date] * config.daily_loss_limit_pct / 100
        ):
            base["rejection_reason"] = "DAILY_LOSS_LIMIT"
            continue
        if (
            config.weekly_loss_limit_pct is not None
            and weekly_realized.get(week_key, 0.0)
            <= -weekly_start_equity[week_key] * config.weekly_loss_limit_pct / 100
        ):
            base["rejection_reason"] = "WEEKLY_LOSS_LIMIT"
            continue
        realized_drawdown_pct = (peak_equity - equity) / peak_equity * 100 if peak_equity else 0.0
        if (
            config.max_drawdown_stop_pct is not None
            and realized_drawdown_pct >= config.max_drawdown_stop_pct
        ):
            base["rejection_reason"] = "MAX_DRAWDOWN_STOP"
            continue
        if len(active) >= config.max_concurrent_positions:
            base["rejection_reason"] = "MAX_CONCURRENCY"
            continue

        lot_size = max(1, int(_first_number(row, ("lot_size",)) or 1))
        if config.instrument_type == "futures":
            requested_lots = int(_first_number(row, ("lots",)) or 0)
            requested_quantity = requested_lots * lot_size if requested_lots > 0 else 0
            reserve_per_unit = entry_price * config.margin_rate
            quantity_step = lot_size
        else:
            requested_quantity = int(_first_number(row, ("quantity", "shares")) or 0)
            reserve_per_unit = entry_price
            quantity_step = 1

        available = max(0.0, equity - reserved)
        allocation_limit = min(available, equity * config.max_allocation_pct / 100)
        affordable_steps = math.floor(allocation_limit / (reserve_per_unit * quantity_step))
        if requested_quantity > 0:
            requested_steps = requested_quantity // quantity_step
            steps = min(requested_steps, affordable_steps)
        else:
            steps = affordable_steps
            requested_quantity = steps * quantity_step

        stop_price = _first_number(row, ("stop_price", "initial_stop_price"))
        if config.risk_per_trade_pct is not None and stop_price is None:
            base["risk_sizing_status"] = "MISSING_STOP_PRICE"
        elif config.risk_per_trade_pct is not None and stop_price is not None:
            valid_stop = (
                base["side"] == "LONG" and 0 < stop_price < entry_price
            ) or (
                base["side"] == "SHORT" and stop_price > entry_price
            )
            if not valid_stop:
                base["rejection_reason"] = "INVALID_STOP_PRICE"
                continue
            gap = config.stop_gap_stress_bps / 10_000
            stressed_stop = (
                stop_price * (1 - gap)
                if base["side"] == "LONG"
                else stop_price * (1 + gap)
            )
            stop_costs = calculate_round_trip_costs(
                side=base["side"],
                quantity=1,
                entry_price=entry_price,
                exit_price=stressed_stop,
                config=config.charges,
            )
            risk_per_unit = max(-float(stop_costs["net_pnl_rupees"]), 0.0)
            if risk_per_unit <= 0:
                base["rejection_reason"] = "INVALID_STOP_RISK"
                continue
            risk_budget = equity * config.risk_per_trade_pct / 100
            risk_steps = math.floor(risk_budget / (risk_per_unit * quantity_step))
            steps = min(steps, risk_steps)
            base["risk_budget_rupees"] = risk_budget
            base["planned_risk_rupees"] = steps * quantity_step * risk_per_unit
            base["risk_sizing_status"] = "APPLIED"
            base["stressed_stop_price"] = stressed_stop
            base["stop_risk_per_unit_rupees"] = risk_per_unit
        quantity = int(steps * quantity_step)
        base["requested_quantity"] = int(requested_quantity)
        if quantity < quantity_step:
            base["rejection_reason"] = "INSUFFICIENT_CAPITAL"
            continue

        costs = calculate_round_trip_costs(
            side=base["side"],
            quantity=quantity,
            entry_price=entry_price,
            exit_price=exit_price,
            config=config.charges,
        )
        reservation = costs["entry_fill_price"] * quantity
        if config.instrument_type == "futures":
            reservation *= config.margin_rate
        if reservation > available + 1e-9:
            base["rejection_reason"] = "INSUFFICIENT_CAPITAL_AFTER_FILL"
            continue

        base.update(costs)
        base.update(
            {
                "ledger_status": "ACCEPTED",
                "rejection_reason": "",
                "quantity": quantity,
                "lots": quantity // lot_size if config.instrument_type == "futures" else 0,
                "reserved_capital_rupees": reservation,
            }
        )
        reserved += reservation
        active.append(
            {
                "record_index": record_index,
                "entity": base["entity"],
                "exit_time_ts": exit_ts,
                "reserved_capital_rupees": reservation,
                "net_pnl_rupees": costs["net_pnl_rupees"],
            }
        )

    close_due(None, close_all=True)
    ledger = pd.DataFrame(records).sort_values("source_row").reset_index(drop=True)
    equity_curve = pd.DataFrame(curve)
    if not equity_curve.empty:
        equity_curve = equity_curve.sort_values("timestamp", na_position="first").reset_index(drop=True)
    daily = _daily_returns(ledger, config.starting_cash)
    return LedgerRun(
        trades=ledger,
        equity_curve=equity_curve,
        daily_returns=daily,
        summary=_portfolio_summary(ledger, equity_curve, config.starting_cash),
    )


def _daily_returns(ledger: pd.DataFrame, starting_cash: float) -> pd.DataFrame:
    if ledger.empty or "ledger_status" not in ledger:
        return pd.DataFrame(columns=["date", "net_pnl_rupees", "start_equity", "end_equity", "return_pct"])
    accepted = ledger[ledger["ledger_status"] == "ACCEPTED"].copy()
    if accepted.empty:
        return pd.DataFrame(columns=["date", "net_pnl_rupees", "start_equity", "end_equity", "return_pct"])
    accepted["date"] = pd.to_datetime(accepted["exit_time"], utc=True).dt.date
    daily = accepted.groupby("date", as_index=False)["net_pnl_rupees"].sum().sort_values("date")
    daily["start_equity"] = starting_cash + daily["net_pnl_rupees"].cumsum().shift(fill_value=0.0)
    daily["end_equity"] = daily["start_equity"] + daily["net_pnl_rupees"]
    daily["return_pct"] = daily["net_pnl_rupees"] / daily["start_equity"] * 100
    return daily


def _portfolio_summary(ledger: pd.DataFrame, curve: pd.DataFrame, starting_cash: float) -> dict:
    if ledger.empty or "ledger_status" not in ledger:
        return {
            "starting_cash": starting_cash,
            "ending_cash": starting_cash,
            "accepted_trades": 0,
            "rejected_trades": 0,
            "net_pnl_rupees": 0.0,
            "return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "largest_trade_concentration_pct": 0.0,
            "largest_entity_concentration_pct": 0.0,
            "total_costs_rupees": 0.0,
            "max_realized_drawdown_pct": 0.0,
            "max_drawdown_is_realized_only": True,
            "drawdown_basis": "realized_exit_equity_only",
            "risk_sized_trades": 0,
            "accepted_without_stop_risk_sizing": 0,
        }
    accepted = ledger[ledger["ledger_status"] == "ACCEPTED"].copy()
    net = float(accepted["net_pnl_rupees"].sum()) if not accepted.empty else 0.0
    if curve.empty:
        max_drawdown = 0.0
    else:
        equity = pd.to_numeric(curve["equity"], errors="coerce").dropna()
        peaks = equity.cummax()
        max_drawdown = float(((peaks - equity) / peaks.replace(0, float("nan")) * 100).max() or 0.0)
    abs_total = float(accepted["net_pnl_rupees"].abs().sum()) if not accepted.empty else 0.0
    trade_concentration = float(accepted["net_pnl_rupees"].abs().max() / abs_total * 100) if abs_total else 0.0
    by_entity = (
        accepted.assign(_absolute_pnl=accepted["net_pnl_rupees"].abs())
        .groupby("entity")["_absolute_pnl"]
        .sum()
        if not accepted.empty
        else pd.Series(dtype=float)
    )
    entity_concentration = float(by_entity.max() / by_entity.sum() * 100) if not by_entity.empty and by_entity.sum() else 0.0
    return {
        "starting_cash": float(starting_cash),
        "ending_cash": float(starting_cash + net),
        "accepted_trades": int(len(accepted)),
        "rejected_trades": int((ledger["ledger_status"] == "REJECTED").sum()),
        "net_pnl_rupees": net,
        "return_pct": net / starting_cash * 100,
        "max_drawdown_pct": max_drawdown,
        "max_realized_drawdown_pct": max_drawdown,
        "max_drawdown_is_realized_only": True,
        "drawdown_basis": "realized_exit_equity_only",
        "largest_trade_concentration_pct": trade_concentration,
        "largest_entity_concentration_pct": entity_concentration,
        "total_costs_rupees": float(accepted["total_costs_rupees"].sum()) if not accepted.empty else 0.0,
        "risk_sized_trades": int((accepted["risk_sizing_status"] == "APPLIED").sum()) if not accepted.empty else 0,
        "accepted_without_stop_risk_sizing": int(
            (accepted["risk_sizing_status"] == "MISSING_STOP_PRICE").sum()
        ) if not accepted.empty else 0,
    }


def build_ablation_inputs(trades: pd.DataFrame, random_seed: int = 42) -> dict[str, pd.DataFrame]:
    """Matched opportunities with one side-neutral horizon and symmetric stop risk."""

    required = {
        "entry_price",
        "entry_time",
        "horizon_exit_price",
        "horizon_exit_time",
        "stop_price",
        "side",
    }
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"Matched attribution is missing columns: {', '.join(sorted(missing))}")
    base = trades.copy().reset_index(drop=True)
    numeric = base[["entry_price", "horizon_exit_price", "stop_price"]].apply(
        pd.to_numeric,
        errors="coerce",
    )
    stop_distance = (numeric["entry_price"] - numeric["stop_price"]).abs()
    invalid = (
        numeric.isna().any(axis=1)
        | (numeric["entry_price"] <= 0)
        | (numeric["horizon_exit_price"] <= 0)
        | (stop_distance <= 0)
        | pd.to_datetime(base["entry_time"], errors="coerce", utc=True).isna()
        | pd.to_datetime(base["horizon_exit_time"], errors="coerce", utc=True).isna()
    )
    if bool(invalid.any()):
        raise ValueError("Matched attribution requires finite entry/horizon prices, times, and stop distance.")

    base["exit_price"] = numeric["horizon_exit_price"]
    base["exit_time"] = base["horizon_exit_time"]
    base["exit_reason"] = "MATCHED_NEUTRAL_HORIZON"
    base["_matched_stop_distance"] = stop_distance

    def with_side(side_values) -> pd.DataFrame:
        arm = base.copy()
        arm["side"] = side_values
        long_mask = arm["side"] == "LONG"
        short_mask = arm["side"] == "SHORT"
        arm.loc[long_mask, "stop_price"] = (
            numeric.loc[long_mask, "entry_price"] - stop_distance.loc[long_mask]
        )
        arm.loc[short_mask, "stop_price"] = (
            numeric.loc[short_mask, "entry_price"] + stop_distance.loc[short_mask]
        )
        arm.loc[~(long_mask | short_mask), "stop_price"] = float("nan")
        return arm.drop(columns="_matched_stop_distance")

    kronos = with_side(base["side"])
    always_short = with_side(pd.Series("SHORT", index=base.index))

    rng = random.Random(random_seed)
    matched_random = with_side(
        pd.Series([rng.choice(("LONG", "SHORT")) for _ in range(len(base))], index=base.index)
    )

    if "baseline_side" in base:
        technical_side = base["baseline_side"].where(
            base["baseline_side"].isin(["LONG", "SHORT"]), "NONE"
        )
    elif "technical_score" in base:
        score = pd.to_numeric(base["technical_score"], errors="coerce").fillna(0.0)
        technical_side = score.map(
            lambda value: "LONG" if value > 0 else ("SHORT" if value < 0 else "NONE")
        )
    else:
        technical_side = pd.Series("NONE", index=base.index)
    technical = with_side(technical_side)

    flat = with_side(pd.Series("NONE", index=base.index))
    return {
        "matched_flat": flat,
        "matched_always_short": always_short,
        "matched_random_direction": matched_random,
        "matched_recent_momentum": technical,
        "kronos_signal": kronos,
    }


def run_ablations(
    trades: pd.DataFrame,
    config: LedgerConfig,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, LedgerRun]]:
    runs: dict[str, LedgerRun] = {}
    rows = []
    opportunity_count = int(len(trades))
    arms = build_ablation_inputs(trades, random_seed)
    malformed_reasons = {"INVALID_TIMESTAMPS", "INVALID_PRICES", "INVALID_STOP_PRICE"}
    for name, ablation_trades in arms.items():
        if len(ablation_trades) != opportunity_count:
            raise RuntimeError(f"{name} changed matched opportunity count.")
        run = simulate_chronological_ledger(ablation_trades, config)
        runs[name] = run
        invalid_count = int(run.trades["rejection_reason"].isin(malformed_reasons).sum())
        rows.append(
            {
                "ablation": name,
                "source_opportunity_count": opportunity_count,
                "matched_opportunity_count": opportunity_count,
                "opportunity_count_matches": True,
                "active_opportunity_count": int(ablation_trades["side"].isin(["LONG", "SHORT"]).sum()),
                "invalid_input_rejection_count": invalid_count,
                **run.summary,
            }
        )
    summary = pd.DataFrame(rows)
    summary["attribution_arm_set"] = ",".join(arms)
    summary["required_attribution_arms_present"] = set(arms) == {
        "matched_flat",
        "matched_always_short",
        "matched_random_direction",
        "matched_recent_momentum",
        "kronos_signal",
    }
    summary["paired_uplift_available"] = False
    summary["paired_opportunity_count"] = 0
    summary["kronos_minus_baseline_mean_rupees"] = float("nan")
    summary["kronos_minus_baseline_ci_low_rupees"] = float("nan")
    summary["kronos_minus_baseline_ci_high_rupees"] = float("nan")

    kronos = runs["kronos_signal"].trades.sort_values("source_row")
    kronos_pnl = pd.to_numeric(kronos["net_pnl_rupees"], errors="coerce")
    rng = np.random.default_rng(random_seed)
    for baseline_name, baseline_run in runs.items():
        if baseline_name == "kronos_signal":
            continue
        row_index = summary.index[summary["ablation"] == baseline_name][0]
        if (
            opportunity_count == 0
            or (
                baseline_name != "matched_flat"
                and int(summary.loc[row_index, "active_opportunity_count"]) == 0
            )
            or int(summary.loc[row_index, "invalid_input_rejection_count"]) > 0
        ):
            continue
        baseline = baseline_run.trades.sort_values("source_row")
        if not np.array_equal(
            baseline["source_row"].to_numpy(),
            kronos["source_row"].to_numpy(),
        ):
            continue
        baseline_pnl = pd.to_numeric(baseline["net_pnl_rupees"], errors="coerce")
        differences = (
            kronos_pnl.to_numpy(dtype=float) - baseline_pnl.to_numpy(dtype=float)
        )
        if not np.isfinite(differences).all():
            continue
        bootstrap = np.empty(2_000)
        for sample in range(len(bootstrap)):
            indices = rng.integers(0, len(differences), size=len(differences))
            bootstrap[sample] = float(differences[indices].mean())
        summary.loc[row_index, "paired_uplift_available"] = True
        summary.loc[row_index, "paired_opportunity_count"] = len(differences)
        summary.loc[row_index, "kronos_minus_baseline_mean_rupees"] = float(differences.mean())
        summary.loc[row_index, "kronos_minus_baseline_ci_low_rupees"] = float(
            np.quantile(bootstrap, 0.025)
        )
        summary.loc[row_index, "kronos_minus_baseline_ci_high_rupees"] = float(
            np.quantile(bootstrap, 0.975)
        )
    return summary, runs
