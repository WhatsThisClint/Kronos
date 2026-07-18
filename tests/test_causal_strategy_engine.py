from __future__ import annotations

import json
import sys
from argparse import Namespace
from dataclasses import asdict

import numpy as np
import pandas as pd

import market_tests.kronos_market_test as market_module
from market_tests.execution_accounting import (
    IndianChargeConfig,
    LedgerConfig,
    simulate_chronological_ledger,
)
from market_tests.kronos_market_test import IST, MODELS, trim_context, with_bar_availability
from market_tests.weekly_strategy_backtest import (
    aggregate_forward_frame,
    assess_run_coverage,
    backtest_symbol_interval,
    bars_available_at,
    base_execution_frame,
    build_point_in_time_candidate_schedule,
    causal_bar_split,
    context_filters,
    cutoff_datetimes,
    discover_best_moving_average,
    evaluate_stability_gate,
    evaluate_actual,
    evaluate_day_runner,
    fetch_5m,
    filter_runner_actual,
    parse_args,
    record_stability_observation,
    resample_interval,
)


def _candles(timestamps: pd.DatetimeIndex, start: float = 100.0, drift: float = 0.1) -> pd.DataFrame:
    close = start + np.arange(len(timestamps)) * drift
    out = pd.DataFrame(
        {
            "timestamps": timestamps,
            "open": close - 0.02,
            "high": close + 0.20,
            "low": close - 0.20,
            "close": close,
            "volume": np.full(len(timestamps), 1000.0),
        }
    )
    out["amount"] = out["volume"] * out[["open", "high", "low", "close"]].mean(axis=1)
    return out


def _multi_day(start: float, drift: float, days: int = 10) -> pd.DataFrame:
    frames = []
    for trading_date in pd.bdate_range("2026-06-01", periods=days):
        timestamps = pd.date_range(
            f"{trading_date.date()} 09:15",
            periods=24,
            freq="5min",
            tz=IST,
        )
        frames.append(_candles(timestamps, start=start, drift=drift))
        start = float(frames[-1]["close"].iloc[-1])
    return pd.concat(frames, ignore_index=True)


def _candidate_args(**overrides) -> Namespace:
    values = {
        "candidate_score_days": 5,
        "candidate_count": 1,
        "candidate_score_mode": "openbb",
        "candidate_benchmark_symbol": "^NSEI",
        "candidate_adx_window": 14,
        "candidate_donchian_window": 20,
        "candidate_keltner_window": 20,
        "candidate_keltner_atr_multiplier": 1.5,
        "candidate_min_adx": 15.0,
        "candidate_max_atr_regime_pct": 2.5,
        "atr_window": 14,
        "ma_windows": [9, 13, 20],
        "ma_touch_tolerance_pct": 0.35,
        "trading_days": 1,
    }
    values.update(overrides)
    return Namespace(**values)


def test_1030_decision_cannot_see_1015_to_1115_bar() -> None:
    raw = _candles(pd.date_range("2026-06-01 09:15", periods=48, freq="5min", tz=IST))
    hourly = resample_interval(raw, "60m")
    cutoff = pd.Timestamp("2026-06-01 10:30", tz=IST)

    current, future = causal_bar_split(hourly, cutoff)

    assert list(current["bar_start"]) == [pd.Timestamp("2026-06-01 09:15", tz=IST)]
    assert current["available_at"].max() == pd.Timestamp("2026-06-01 10:15", tz=IST)
    assert pd.Timestamp("2026-06-01 10:15", tz=IST) not in set(future["bar_start"])
    assert future["bar_start"].min() == pd.Timestamp("2026-06-01 11:15", tz=IST)


def test_raw_entry_starts_strictly_after_decision_and_uses_base_frame() -> None:
    raw = _candles(pd.date_range("2026-06-01 09:15", periods=72, freq="5min", tz=IST))
    cutoff = pd.Timestamp("2026-06-01 10:30", tz=IST)

    available = bars_available_at(resample_interval(raw, "5m"), cutoff)
    execution = base_execution_frame(raw, cutoff)
    hourly_forecast = aggregate_forward_frame(execution, "60m")

    assert available["bar_start"].max() == pd.Timestamp("2026-06-01 10:25", tz=IST)
    assert available["available_at"].max() == cutoff
    assert execution["bar_start"].iloc[0] == pd.Timestamp("2026-06-01 10:35", tz=IST)
    assert execution["bar_start"].iloc[0] > cutoff
    assert len(execution) == 12
    assert len(hourly_forecast) == 1
    assert hourly_forecast["bar_start"].iloc[0] == execution["bar_start"].iloc[0]
    assert hourly_forecast["bar_end"].iloc[0] == execution["bar_end"].iloc[-1]


def test_runner_exit_cutoff_excludes_bar_that_starts_at_exit_time() -> None:
    raw = _candles(pd.date_range("2026-06-01 09:15", periods=75, freq="5min", tz=IST))
    enriched = resample_interval(raw, "5m")
    actual = filter_runner_actual(
        enriched,
        pd.Timestamp("2026-06-01 10:30", tz=IST),
        "15:15",
    )
    assert actual["bar_start"].max() == pd.Timestamp("2026-06-01 15:10", tz=IST)
    assert actual["available_at"].max() == pd.Timestamp("2026-06-01 15:15", tz=IST)


def test_stop_fill_is_gap_aware_and_remains_stop_first() -> None:
    long_actual = pd.DataFrame(
        [
            {
                "timestamps": pd.Timestamp("2026-06-01 10:35", tz=IST),
                "open": 95.0,
                "high": 106.0,
                "low": 94.0,
                "close": 100.0,
            }
        ]
    )
    short_actual = long_actual.assign(open=105.0, high=106.0, low=94.0)

    long_exit = evaluate_actual("LONG", 100.0, 5.0, 2.0, long_actual)
    short_exit = evaluate_actual("SHORT", 100.0, 5.0, 2.0, short_actual)

    assert long_exit[0] == 95.0
    assert short_exit[0] == 105.0
    assert long_exit[2] == "STOP_AND_TARGET_SAME_CANDLE_STOP_FIRST"
    assert short_exit[2] == "STOP_AND_TARGET_SAME_CANDLE_STOP_FIRST"


def test_ledger_does_not_release_position_before_exit_candle_is_observable() -> None:
    actual = pd.DataFrame(
        [
            {
                "timestamps": pd.Timestamp("2026-06-01 10:35", tz=IST),
                "bar_start": pd.Timestamp("2026-06-01 10:35", tz=IST),
                "bar_end": pd.Timestamp("2026-06-01 10:40", tz=IST),
                "available_at": pd.Timestamp("2026-06-01 10:40", tz=IST),
                "open": 100.0,
                "high": 106.0,
                "low": 99.0,
                "close": 105.0,
            }
        ]
    )
    exit_price, exit_time, _ = evaluate_actual("LONG", 100.0, 5.0, 10.0, actual)
    trades = pd.DataFrame(
        [
            {
                "symbol": "A",
                "status": "CLOSED",
                "entry_time": "2026-06-01 10:35:00+05:30",
                "exit_time": exit_time,
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": exit_price,
                "shares": 1,
            },
            {
                "symbol": "B",
                "status": "CLOSED",
                "entry_time": "2026-06-01 10:38:00+05:30",
                "exit_time": "2026-06-01 10:45:00+05:30",
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "shares": 1,
            },
        ]
    )
    charges = IndianChargeConfig.equity_intraday(
        stt_sell_bps=0.0,
        stamp_buy_bps=0.0,
        exchange_bps=0.0,
        brokerage_bps=0.0,
        brokerage_cap_per_order=0.0,
        sebi_bps=0.0,
        gst_pct=0.0,
        tick_size=0.0,
    )
    run = simulate_chronological_ledger(
        trades,
        LedgerConfig(
            starting_cash=10_000.0,
            instrument_type="equity_intraday",
            max_concurrent_positions=1,
            charges=charges,
        ),
    )

    assert pd.Timestamp(exit_time) == pd.Timestamp("2026-06-01 10:40", tz=IST)
    assert run.trades["ledger_status"].tolist() == ["ACCEPTED", "REJECTED"]
    assert run.trades.loc[1, "rejection_reason"] == "MAX_CONCURRENCY"


def test_runner_trailing_stop_uses_gap_open() -> None:
    context = _candles(pd.date_range("2026-06-01 09:15", periods=20, freq="5min", tz=IST))
    initial = pd.DataFrame(
        [
            {
                "timestamps": pd.Timestamp("2026-06-01 10:35", tz=IST),
                "open": 100.0,
                "high": 100.5,
                "low": 98.0,
                "close": 99.0,
            }
        ]
    )
    runner = pd.concat(
        [
            initial,
            pd.DataFrame(
                [
                    {
                        "timestamps": pd.Timestamp("2026-06-01 10:40", tz=IST),
                        "open": 105.0,
                        "high": 106.0,
                        "low": 104.0,
                        "close": 105.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    args = Namespace(
        runner_activate_min_return_pct=0.0,
        runner_trailing_stop_atr_multiplier=1.0,
        runner_target_atr_multiplier=0.0,
        runner_protect_breakeven=False,
        atr_window=14,
    )

    result = evaluate_day_runner("SHORT", 100.0, 10.0, 2.0, initial, runner, context, args)

    assert result["exit_reason"] == "RUNNER_TRAILING_STOP"
    assert result["exit_price"] == 105.0


def test_future_mutation_cannot_change_context_ma_or_features() -> None:
    raw = _candles(pd.date_range("2026-06-01 09:15", periods=72, freq="5min", tz=IST))
    cutoff = pd.Timestamp("2026-06-01 10:30", tz=IST)

    original_context, _ = causal_bar_split(resample_interval(raw, "10m"), cutoff)
    truncated = raw[raw["timestamps"] < cutoff].copy()
    truncated_context, _ = causal_bar_split(resample_interval(truncated, "10m"), cutoff)
    mutated = raw.copy()
    mutated.loc[mutated["timestamps"] >= cutoff, ["open", "high", "low", "close"]] = 100000.0
    mutated_context, _ = causal_bar_split(resample_interval(mutated, "10m"), cutoff)

    pd.testing.assert_frame_equal(original_context, mutated_context)
    pd.testing.assert_frame_equal(original_context, truncated_context)
    original_ma = discover_best_moving_average(original_context, [3, 5, 7], 0.35)
    mutated_ma = discover_best_moving_average(mutated_context, [3, 5, 7], 0.35)
    assert original_ma == mutated_ma
    assert context_filters(original_context, "LONG", original_ma["window"]) == context_filters(
        mutated_context,
        "LONG",
        mutated_ma["window"],
    )


def test_candidate_schedule_is_invariant_to_post_cutoff_mutation() -> None:
    data = {
        "FAST.NS": _multi_day(100.0, 0.15),
        "SLOW.NS": _multi_day(100.0, 0.03),
    }
    benchmark = _multi_day(100.0, 0.02)
    args = _candidate_args()
    schedule_rows, schedule = build_point_in_time_candidate_schedule(data, args, benchmark)
    trading_date = max(schedule)
    cutoff = pd.Timestamp(f"{trading_date} 09:15", tz=IST)

    mutated = {symbol: frame.copy() for symbol, frame in data.items()}
    for frame in mutated.values():
        frame.loc[frame["timestamps"] >= cutoff, ["open", "high", "low", "close", "volume"]] = 999999.0
    mutated_benchmark = benchmark.copy()
    mutated_benchmark.loc[mutated_benchmark["timestamps"] >= cutoff, "close"] = 1.0
    mutated_rows, mutated_schedule = build_point_in_time_candidate_schedule(mutated, args, mutated_benchmark)

    assert [item.symbol for item in schedule[trading_date]] == [
        item.symbol for item in mutated_schedule[trading_date]
    ]
    original_selected = schedule_rows[schedule_rows["selected"]].reset_index(drop=True)
    changed_selected = mutated_rows[mutated_rows["selected"]].reset_index(drop=True)
    assert [asdict(item) for item in schedule[trading_date]] == [
        asdict(item) for item in mutated_schedule[trading_date]
    ]
    pd.testing.assert_frame_equal(original_selected, changed_selected)


def test_evaluation_bounds_preserve_warmup_but_limit_signal_dates() -> None:
    raw = _multi_day(100.0, 0.05, days=20)
    bounded = cutoff_datetimes(
        raw,
        ["10:30"],
        trading_days=20,
        evaluation_start_date="2026-06-22",
        evaluation_end_date="2026-06-26",
    )

    assert [cutoff.date() for cutoff in bounded] == list(
        pd.bdate_range("2026-06-22", "2026-06-26").date
    )
    assert raw["timestamps"].dt.date.min() < bounded[0].date()


def test_stability_outcome_is_hidden_until_exit_is_known() -> None:
    args = Namespace(
        use_stability_gate=True,
        stability_lookback_days=15,
        stability_min_trades=1,
        stability_min_win_rate_pct=0.0,
        stability_min_pnl_rupees=-1000.0,
        stability_min_avg_pnl_rupees=-1000.0,
    )
    history: dict[str, list[dict]] = {}
    signal = pd.Timestamp("2026-06-01 10:30", tz=IST)
    exit_available = pd.Timestamp("2026-06-01 15:30", tz=IST)
    record_stability_observation(history, "AAA|5m", signal, 10.0, exit_available)

    midday = evaluate_stability_gate(
        history,
        "AAA|5m",
        pd.Timestamp("2026-06-01 13:30", tz=IST),
        args,
    )
    next_day = evaluate_stability_gate(
        history,
        "AAA|5m",
        pd.Timestamp("2026-06-02 10:30", tz=IST),
        args,
    )

    assert midday["prior_trades"] == 0
    assert next_day["prior_trades"] == 1


def test_trim_context_filters_by_availability_not_bar_start() -> None:
    raw = _candles(pd.date_range("2026-06-01 09:15", periods=20, freq="5min", tz=IST))
    enriched = with_bar_availability(raw, 5)
    context = trim_context(
        enriched,
        pd.Timestamp("2026-06-01 10:30", tz=IST).to_pydatetime(),
        lookback=100,
        min_lookback=1,
    )
    assert context["bar_start"].max() == pd.Timestamp("2026-06-01 10:25", tz=IST)
    assert context["available_at"].max() == pd.Timestamp("2026-06-01 10:30", tz=IST)


def test_snapshot_loader_uses_manifest_and_date_bounds(tmp_path, monkeypatch) -> None:
    snapshot_dir = tmp_path / "snapshot"
    snapshot_dir.mkdir()
    raw = pd.concat(
        [
            _candles(pd.date_range("2026-06-01 09:15", periods=3, freq="5min", tz=IST)),
            _candles(pd.date_range("2026-06-02 09:15", periods=3, freq="5min", tz=IST), start=110.0),
        ],
        ignore_index=True,
    )
    columns = ["timestamps", "open", "high", "low", "close", "volume"]
    raw[columns].to_csv(snapshot_dir / "custom.csv", index=False)
    (snapshot_dir / "snapshot_manifest.json").write_text(
        json.dumps({"symbols": ["AAA.NS"], "files": {"AAA.NS": "custom.csv"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "market_tests.weekly_strategy_backtest.yf.download",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("network should not be used")),
    )

    loaded = fetch_5m(
        "AAA.NS",
        "15d",
        snapshot_dir=snapshot_dir,
        start_date="2026-06-02",
        end_date="2026-06-02",
    )

    assert len(loaded) == 3
    assert set(loaded["timestamps"].dt.date) == {pd.Timestamp("2026-06-02").date()}
    assert {"bar_start", "bar_end", "available_at"}.issubset(loaded.columns)


def test_coverage_status_marks_missing_requested_interval_partial() -> None:
    status, coverage = assess_run_coverage(
        requested_symbols=["AAA.NS", "BBB.NS"],
        loaded_symbols={"AAA.NS", "BBB.NS"},
        requested_symbol_intervals={("AAA.NS", "60m"), ("BBB.NS", "60m")},
        backtested_symbol_intervals={("AAA.NS", "60m")},
        errors=[
            {
                "stage": "backtest",
                "symbol": "BBB.NS",
                "interval": "60m",
                "error_type": "RuntimeError",
                "message": "failed",
            }
        ],
    )

    assert status == "partial"
    assert coverage["missing_symbol_intervals"] == [{"symbol": "BBB.NS", "interval": "60m"}]


def test_production_model_revisions_are_pinned() -> None:
    assert MODELS["kronos-mini"]["model_revision"] == "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"
    assert MODELS["kronos-small"]["model_revision"] == "901c26c1332695a2a8f243eb2f37243a37bea320"
    assert MODELS["kronos-base"]["model_revision"] == "2b554741eca47781b64468546e77fef3e85130e6"
    assert all(config["tokenizer_revision"] for config in MODELS.values())


def test_closed_trade_records_the_post_decision_entry_time(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["strategy-smoke"])
    args = parse_args()
    args.signal_times = ["10:30"]
    args.trading_days = 1
    args.modes = ["balanced"]
    args.min_agreement = 1
    args.min_edge_pct = 0.01
    frames = []
    start = 100.0
    for trading_date in pd.bdate_range("2026-06-01", periods=8):
        timestamps = pd.date_range(
            f"{trading_date.date()} 09:15",
            periods=75,
            freq="5min",
            tz=IST,
        )
        frame = _candles(timestamps, start=start, drift=0.01)
        frames.append(frame)
        start = float(frame["close"].iloc[-1])
    raw = pd.concat(frames, ignore_index=True)

    class _Predictor:
        def predict(self, df, pred_len, **kwargs):
            return pd.DataFrame({"close": [float(df["close"].iloc[-1]) * 0.99] * pred_len})

    results = backtest_symbol_interval(_Predictor(), "AAA.NS", "AAA", "60m", raw, args)

    assert len(results) == 1
    assert results[0].status == "CLOSED"
    assert pd.Timestamp(results[0].entry_time) == pd.Timestamp("2026-06-10 10:35", tz=IST)
    expected_execution = base_execution_frame(
        raw,
        pd.Timestamp("2026-06-10 10:30", tz=IST),
    )
    assert results[0].horizon_exit_price == float(expected_execution["close"].iloc[-1])
    assert pd.Timestamp(results[0].horizon_exit_time) == expected_execution["available_at"].iloc[-1]
    assert pd.Timestamp(results[0].exit_time) in set(expected_execution["available_at"])


def test_load_model_passes_pinned_revisions(monkeypatch) -> None:
    calls: dict[str, tuple[str, str]] = {}

    class _FakeComponent:
        def eval(self) -> None:
            return None

    monkeypatch.setattr(
        market_module.KronosTokenizer,
        "from_pretrained",
        lambda repo_id, revision: calls.setdefault("tokenizer", (repo_id, revision)) and _FakeComponent(),
    )
    monkeypatch.setattr(
        market_module.Kronos,
        "from_pretrained",
        lambda repo_id, revision: calls.setdefault("model", (repo_id, revision)) and _FakeComponent(),
    )
    monkeypatch.setattr(
        market_module,
        "KronosPredictor",
        lambda model, tokenizer, device, max_context: (model, tokenizer, device, max_context),
    )

    market_module.load_model("kronos-small", "cpu")

    assert calls["model"] == (
        MODELS["kronos-small"]["model_id"],
        MODELS["kronos-small"]["model_revision"],
    )
    assert calls["tokenizer"] == (
        MODELS["kronos-small"]["tokenizer_id"],
        MODELS["kronos-small"]["tokenizer_revision"],
    )
