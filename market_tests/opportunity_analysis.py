from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class OpportunityAnalysis:
    opportunity_score: float
    opportunity_grade: str
    opportunity_pathways: str
    opportunity_notes: str
    target_price: float | None
    stop_price: float | None
    reward_to_risk: float | None
    stop_distance_pct: float | None
    target_distance_pct: float | None


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number


def _fmt_pct(value: Any) -> str:
    number = _finite_float(value)
    return "n/a" if number is None else f"{number:.2f}%"


def _fmt_number(value: Any) -> str:
    number = _finite_float(value)
    return "n/a" if number is None else f"{number:.2f}"


def _risk_plan(
    side: str,
    entry_price: float | None,
    target_points: float | None,
    stop_points: float | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None]:
    if side not in {"LONG", "SHORT"} or entry_price is None or target_points is None or stop_points is None:
        return None, None, None, None, None
    side_mult = 1 if side == "LONG" else -1
    target_price = entry_price + side_mult * target_points
    stop_price = entry_price - side_mult * stop_points
    reward_to_risk = target_points / stop_points if stop_points else None
    target_distance_pct = (target_points / entry_price) * 100 if entry_price else None
    stop_distance_pct = (stop_points / entry_price) * 100 if entry_price else None
    return target_price, stop_price, reward_to_risk, stop_distance_pct, target_distance_pct


def _grade(score: float, side: str) -> str:
    if side not in {"LONG", "SHORT"}:
        return "no_trade"
    if score >= 7.0:
        return "strong"
    if score >= 5.0:
        return "constructive"
    if score >= 3.0:
        return "tentative"
    return "weak"


def analyze_opportunity(
    *,
    side: str,
    context_close: float,
    median_final: float,
    expected_move_pct: float,
    agreement: int,
    min_agreement: int,
    min_edge_pct: float,
    filters: dict[str, Any] | None = None,
    technical: dict[str, Any] | None = None,
    orderflow_proxy: dict[str, Any] | None = None,
    inplay_info: dict[str, Any] | None = None,
    entry_price: float | None = None,
    target_points: float | None = None,
    stop_points: float | None = None,
) -> OpportunityAnalysis:
    """Explain why a simulated stock setup may exist.

    The scoring is deliberately transparent and OHLCV-only. It is meant to
    rank research candidates and describe pathways, not to approve live orders.
    """

    filters = filters or {}
    technical = technical or {}
    orderflow_proxy = orderflow_proxy or {}
    inplay_info = inplay_info or {}
    entry_price = _finite_float(entry_price) or context_close
    score = 0.0
    pathways: list[str] = []
    notes: list[str] = []

    if side not in {"LONG", "SHORT"}:
        notes.append(f"No directional setup: {agreement} modes agreed; need {min_agreement}.")
        return OpportunityAnalysis(
            opportunity_score=0.0,
            opportunity_grade="no_trade",
            opportunity_pathways="",
            opportunity_notes=" ".join(notes),
            target_price=None,
            stop_price=None,
            reward_to_risk=None,
            stop_distance_pct=None,
            target_distance_pct=None,
        )

    predicted_move_pct = ((median_final - context_close) / context_close) * 100 if context_close else 0.0
    if agreement >= min_agreement and abs(predicted_move_pct) >= min_edge_pct:
        score += 2.0
        pathways.append("time_series")
        notes.append(
            f"Kronos agreement {agreement}/{max(min_agreement, agreement)} with predicted move {_fmt_pct(predicted_move_pct)}."
        )
    elif agreement >= min_agreement:
        score += 0.75
        notes.append(f"Kronos agreement passed, but edge is thin at {_fmt_pct(predicted_move_pct)}.")

    trend_score = 0.0
    if filters.get("ma_aligned"):
        trend_score += 1.0
    if filters.get("best_ma_aligned") is True:
        trend_score += 0.75
    if filters.get("baseline_agreed"):
        trend_score += 0.50
    if trend_score:
        score += trend_score
        pathways.append("trend_structure")
        notes.append(
            "Trend structure agrees"
            f" (MA={filters.get('ma_aligned')}, best_MA={filters.get('best_ma_window')},"
            f" recent={filters.get('baseline_side')})."
        )

    if filters.get("vwap_aligned"):
        score += 0.75
        pathways.append("intraday_position")
        notes.append(f"Price is aligned with VWAP; distance {_fmt_pct(filters.get('vwap_distance_pct'))}.")
    elif filters.get("vwap_distance_pct") is not None:
        notes.append(f"VWAP is not aligned; distance {_fmt_pct(filters.get('vwap_distance_pct'))}.")

    technical_score = _finite_float(technical.get("score"))
    if technical_score is not None and technical_score > 0:
        score += min(technical_score, 4.0) * 0.55
        pathways.append("technical_confirmation")
        notes.append(
            f"Technical score {_fmt_number(technical_score)} from {technical.get('reason', 'indicators')}"
            f" (RSI {_fmt_number(technical.get('rsi_14'))}, MACD hist {_fmt_pct(technical.get('macd_hist_pct'))})."
        )

    rvol = _finite_float(technical.get("rvol_20") or filters.get("rvol_20"))
    if rvol is not None and rvol >= 1.0:
        score += 0.50
        pathways.append("participation")
        notes.append(f"Relative volume is active at {rvol:.2f}x.")

    orderflow_score = _finite_float(orderflow_proxy.get("score"))
    if orderflow_proxy.get("agreed"):
        score += 0.75
        pathways.append("absorption_proxy")
        notes.append(f"OHLCV order-flow proxy agrees: {orderflow_proxy.get('reason', 'confirmed')}.")
    elif orderflow_score is not None and orderflow_score > 0:
        notes.append(f"Order-flow proxy is partial at {orderflow_score:.2f}: {orderflow_proxy.get('reason', '')}.")

    inplay_score = _finite_float(inplay_info.get("inplay_score"))
    if inplay_score is not None and inplay_score >= 3.0:
        score += 0.75
        pathways.append("day_in_play")
        notes.append(
            "Stock is in play"
            f" (score {inplay_score:.2f}, rvol {_fmt_number(inplay_info.get('relative_volume'))},"
            f" opening move {_fmt_pct(inplay_info.get('opening_return_pct'))})."
        )

    target_price, stop_price, reward_to_risk, stop_distance_pct, target_distance_pct = _risk_plan(
        side,
        entry_price,
        _finite_float(target_points),
        _finite_float(stop_points),
    )
    if reward_to_risk is not None:
        if reward_to_risk >= 2.0:
            score += 1.0
            pathways.append("risk_reward")
        elif reward_to_risk >= 1.5:
            score += 0.50
        notes.append(
            f"Risk plan entry {_fmt_number(entry_price)}, target {_fmt_number(target_price)},"
            f" stop {_fmt_number(stop_price)}, R:R {_fmt_number(reward_to_risk)}."
        )

    atr_pct = _finite_float(filters.get("atr_pct"))
    if atr_pct is not None:
        if 0.05 <= atr_pct <= 2.5:
            score += 0.25
            notes.append(f"ATR regime is tradable at {_fmt_pct(atr_pct)}.")
        else:
            notes.append(f"ATR regime is unusual at {_fmt_pct(atr_pct)}.")

    unique_pathways = []
    for pathway in pathways:
        if pathway not in unique_pathways:
            unique_pathways.append(pathway)

    return OpportunityAnalysis(
        opportunity_score=round(float(score), 3),
        opportunity_grade=_grade(score, side),
        opportunity_pathways=", ".join(unique_pathways),
        opportunity_notes=" ".join(notes),
        target_price=target_price,
        stop_price=stop_price,
        reward_to_risk=reward_to_risk,
        stop_distance_pct=stop_distance_pct,
        target_distance_pct=target_distance_pct,
    )


def opportunity_trade_fields(analysis: OpportunityAnalysis) -> dict[str, Any]:
    return asdict(analysis)
