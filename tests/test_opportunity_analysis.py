from __future__ import annotations

from market_tests.opportunity_analysis import analyze_opportunity, opportunity_trade_fields


def test_opportunity_analysis_scores_multi_pathway_long_setup() -> None:
    analysis = analyze_opportunity(
        side="LONG",
        context_close=100.0,
        median_final=104.0,
        expected_move_pct=4.0,
        agreement=3,
        min_agreement=2,
        min_edge_pct=0.5,
        filters={
            "ma_aligned": True,
            "best_ma_aligned": True,
            "best_ma_window": 20,
            "baseline_agreed": True,
            "baseline_side": "LONG",
            "vwap_aligned": True,
            "vwap_distance_pct": 0.4,
            "atr_pct": 1.2,
            "rvol_20": 1.4,
        },
        technical={
            "score": 3.5,
            "reason": "ma+vwap+macd+rsi",
            "rsi_14": 61.0,
            "macd_hist_pct": 0.2,
            "rvol_20": 1.4,
        },
        orderflow_proxy={"agreed": True, "score": 2.0, "reason": "high_volume+reclaimed_or_above_vwap"},
        inplay_info={"inplay_score": 4.0, "relative_volume": 2.1, "opening_return_pct": 1.1},
        entry_price=101.0,
        target_points=8.0,
        stop_points=3.0,
    )

    fields = opportunity_trade_fields(analysis)

    assert analysis.opportunity_grade == "strong"
    assert "time_series" in analysis.opportunity_pathways
    assert "risk_reward" in analysis.opportunity_pathways
    assert analysis.target_price == 109.0
    assert analysis.stop_price == 98.0
    assert round(analysis.reward_to_risk, 2) == 2.67
    assert fields["opportunity_score"] == analysis.opportunity_score
    assert "Kronos agreement" in analysis.opportunity_notes


def test_opportunity_analysis_marks_no_trade_when_agreement_fails() -> None:
    analysis = analyze_opportunity(
        side="NONE",
        context_close=100.0,
        median_final=100.2,
        expected_move_pct=0.2,
        agreement=1,
        min_agreement=2,
        min_edge_pct=0.5,
    )

    assert analysis.opportunity_grade == "no_trade"
    assert analysis.opportunity_score == 0.0
    assert analysis.target_price is None
    assert "No directional setup" in analysis.opportunity_notes
