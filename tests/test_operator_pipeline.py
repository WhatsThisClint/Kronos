from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from market_tests import strategy_pipeline
from market_tests.data_snapshot import create_yfinance_snapshot, safe_symbol_filename
from market_tests.run_bundle import RunBundle, atomic_write_json, run_command
from market_tests.validation_runner import (
    build_run_summary,
    validate_quantitative_evaluation,
    validate_snapshot,
)


def _fake_download(symbol, **_kwargs):
    index = pd.date_range(
        "2026-07-13T09:15:00+05:30",
        periods=75,
        freq="5min",
        name="Datetime",
    )
    opens = [100.0 + index / 100 for index in range(75)]
    return pd.DataFrame(
        {
            "Open": opens,
            "High": [value + 1.0 for value in opens],
            "Low": [value - 1.0 for value in opens],
            "Close": [value + 0.25 for value in opens],
            "Volume": [1000 + index for index in range(75)],
        },
        index=index,
    )


def test_snapshot_contract_hashes_and_detects_tampering(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    manifest = create_yfinance_snapshot(
        snapshot_dir,
        start_date=date(2026, 7, 13),
        end_date=date(2026, 7, 17),
        symbols=["RELIANCE.NS", "^NSEI"],
        downloader=_fake_download,
    )

    assert manifest["files"] == {
        "RELIANCE.NS": "RELIANCE_NS.csv",
        "^NSEI": "NSEI.csv",
    }
    assert manifest["coverage"]["ratio"] == 1.0
    assert validate_snapshot(
        snapshot_dir,
        minimum_common_sessions=1,
        minimum_evaluation_sessions=1,
    )["status"] == "PASS"

    with (snapshot_dir / "RELIANCE_NS.csv").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    tampered = validate_snapshot(
        snapshot_dir,
        minimum_common_sessions=1,
        minimum_evaluation_sessions=1,
    )
    assert tampered["status"] == "FAIL"
    assert any("SHA256 mismatch" in error for error in tampered["errors"])


def test_safe_symbol_filename_is_deterministic():
    assert safe_symbol_filename("RELIANCE.NS") == "RELIANCE_NS.csv"
    assert safe_symbol_filename("^NSEI") == "NSEI.csv"
    assert safe_symbol_filename("M&M.NS") == "M_M_NS.csv"


def test_snapshot_warmup_gate_is_insufficient_with_one_common_session(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    create_yfinance_snapshot(
        snapshot_dir,
        start_date=date(2026, 7, 13),
        end_date=date(2026, 7, 17),
        symbols=["RELIANCE.NS", "^NSEI"],
        downloader=_fake_download,
    )

    validation = validate_snapshot(
        snapshot_dir,
        minimum_common_sessions=30,
        minimum_evaluation_sessions=5,
    )

    assert validation["status"] == "INSUFFICIENT"
    assert any("common sessions 1" in warning for warning in validation["warnings"])


def test_screen_grade_pass_remains_invalidated_research_only(tmp_path, monkeypatch):
    from market_tests import validation_runner

    snapshot_dir = tmp_path / "snapshot"
    create_yfinance_snapshot(
        snapshot_dir,
        start_date=date(2026, 7, 13),
        end_date=date(2026, 7, 17),
        symbols=["RELIANCE.NS"],
        downloader=_fake_download,
    )
    strategy_dir = tmp_path / "strategy"
    strategy_dir.mkdir()
    pd.DataFrame(
        {
            "status": ["CLOSED", "CLOSED"],
            "pnl_rupees": [12.0, -3.0],
        }
    ).to_csv(strategy_dir / "trade_instances.csv", index=False)
    (strategy_dir / "manifest.json").write_text(
        json.dumps({"outputs": {"trade_instances": "trade_instances.csv"}}),
        encoding="utf-8",
    )
    quantitative_dir = tmp_path / "quantitative"
    monkeypatch.setattr(
        validation_runner,
        "validate_quantitative_evaluation",
        lambda _output_dir: {
            "status": "PASS",
            "errors": [],
            "warnings": [],
            "metrics": {
                "accepted_trades": 2,
                "closed_trades": 2,
                "net_pnl_rupees": 9.0,
                "max_drawdown_pct": 0.03,
            },
            "outputs": {},
        },
    )

    summary = build_run_summary(
        snapshot_dir,
        strategy_run_dir=strategy_dir,
        quantitative_output_dir=quantitative_dir,
        minimum_coverage=1.0,
        minimum_closed_trades=2,
        minimum_common_sessions=1,
        minimum_evaluation_sessions=1,
    )

    assert summary["evidence_status"] == "PASS"
    assert summary["status"] == "INVALIDATED_RESEARCH_ONLY"
    assert summary["metrics"]["net_pnl_rupees"] == 9.0


def test_attempted_strategy_failure_is_not_downgraded_to_insufficient(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    create_yfinance_snapshot(
        snapshot_dir,
        start_date=date(2026, 7, 13),
        end_date=date(2026, 7, 17),
        symbols=["RELIANCE.NS"],
        downloader=_fake_download,
    )

    summary = build_run_summary(
        snapshot_dir,
        strategy_run_dir=None,
        quantitative_output_dir=None,
        strategy_execution_attempted=True,
        strategy_execution_failed=True,
        strategy_execution_error="strategy command returned 7",
        minimum_coverage=1.0,
        minimum_closed_trades=2,
        minimum_common_sessions=1,
        minimum_evaluation_sessions=1,
    )

    assert summary["evidence_status"] == "FAIL"
    assert summary["status"] == "FAIL"
    assert "strategy command returned 7" in summary["reasons"]


def test_pipeline_dry_run_does_not_write_or_call_network(tmp_path, monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run attempted a write or network operation")

    monkeypatch.setattr(strategy_pipeline, "create_yfinance_snapshot", forbidden)
    monkeypatch.setattr(strategy_pipeline, "RunBundle", forbidden)
    run_root = tmp_path / "must_not_exist"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "strategy_pipeline",
            "--start-date",
            "2026-07-13",
            "--end-date",
            "2026-07-17",
            "--run-root",
            str(run_root),
            "--dry-run",
        ],
    )

    strategy_pipeline.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["no_network"] is True
    assert payload["no_writes"] is True
    assert payload["plan"]["snapshot"]["data_window"]["start_date"] == "2026-05-20"
    assert payload["plan"]["snapshot"]["evaluation_window"]["start_date"] == "2026-07-13"
    strategy_argv = payload["plan"]["strategy_argv"]
    assert strategy_argv[strategy_argv.index("--round-trip-cost-bps") + 1] == "0.0"
    assert strategy_argv[strategy_argv.index("--intervals") + 1] == "60m"
    assert strategy_argv[strategy_argv.index("--evaluation-start-date") + 1] == "2026-07-13"
    assert not run_root.exists()


def test_pipeline_cannot_weaken_frozen_slippage_assumption(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "strategy_pipeline",
            "--start-date",
            "2026-07-13",
            "--end-date",
            "2026-07-17",
            "--slippage-bps-per-side",
            "0",
            "--dry-run",
        ],
    )

    with pytest.raises(ValueError, match="frozen charter minimum"):
        strategy_pipeline.main()


def test_run_bundle_transitions_atomically_to_terminal_summary(tmp_path):
    run_dir = tmp_path / "runs" / "run-1"
    bundle = RunBundle(
        run_dir,
        root=tmp_path,
        argv=["python", "-m", "example"],
        charter={"scope": {"live_orders_allowed": False}},
        model={"name": "test", "revision": "abc"},
        runner={"timeout_seconds": 10, "retries": 0},
    )
    initial = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert initial["state"] == "running"
    assert initial["live_orders_allowed"] is False

    bundle.finish(
        state="completed",
        decision_status="INVALIDATED_RESEARCH_ONLY",
        evidence_status="PASS",
        reasons=["screen-grade only"],
        coverage={"ratio": 1.0},
        metrics={"closed_trades": 30},
        data_sha256="deadbeef",
    )
    terminal = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert terminal["state"] == "completed"
    assert summary["status"] == "INVALIDATED_RESEARCH_ONLY"
    assert not list(run_dir.glob("*.tmp"))


def test_run_bundle_terminalizes_a_still_running_stage(tmp_path):
    run_dir = tmp_path / "runs" / "failed-run"
    bundle = RunBundle(
        run_dir,
        root=tmp_path,
        argv=["python", "-m", "example"],
        charter={"scope": {"live_orders_allowed": False}},
        model={"name": "test", "revision": "abc"},
        runner={"timeout_seconds": 10, "retries": 0},
    )
    bundle.start_stage("strategy_validation")

    bundle.finish(
        state="failed",
        decision_status="FAIL",
        evidence_status="FAIL",
        reasons=["subprocess failed"],
        coverage={},
        metrics={},
        data_sha256="",
    )

    terminal = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert terminal["state"] == "failed"
    assert terminal["stages"][0]["state"] == "failed"
    assert terminal["stages"][0]["terminalization_reason"]
    assert all(stage["state"] != "running" for stage in terminal["stages"])


def test_atomic_json_replaces_non_finite_numbers_with_null(tmp_path):
    path = tmp_path / "strict.json"

    atomic_write_json(path, {"nan": float("nan"), "positive_infinity": float("inf")})

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "nan": None,
        "positive_infinity": None,
    }
    assert "NaN" not in path.read_text(encoding="utf-8")
    assert "Infinity" not in path.read_text(encoding="utf-8")


def test_command_runner_streams_to_declared_logs(tmp_path):
    result = run_command(
        [sys.executable, "-c", "print('progress-line', flush=True)"],
        cwd=tmp_path,
        logs_dir=tmp_path / "logs",
        name="smoke",
        timeout_seconds=10,
        retries=0,
    )

    assert result.returncode == 0
    assert "progress-line" in Path(result.stdout_log).read_text(encoding="utf-8")
    assert Path(result.stderr_log).is_file()


def test_quantitative_stage_uses_shared_capital_and_keeps_short_sample_insufficient(tmp_path):
    strategy_dir = tmp_path / "strategy"
    strategy_dir.mkdir()
    pd.DataFrame(
        {
            "symbol": ["RELIANCE.NS", "TCS.NS"],
            "status": ["CLOSED", "CLOSED"],
            "signal_time": ["2026-07-13T10:30:00+05:30", "2026-07-14T10:30:00+05:30"],
            "entry_time": ["2026-07-13T10:35:00+05:30", "2026-07-14T10:35:00+05:30"],
            "exit_time": ["2026-07-13T11:30:00+05:30", "2026-07-14T11:30:00+05:30"],
            "horizon_exit_time": [
                "2026-07-13T11:35:00+05:30",
                "2026-07-14T11:35:00+05:30",
            ],
            "side": ["LONG", "SHORT"],
            "entry_price": [100.0, 200.0],
            "exit_price": [101.0, 199.0],
            "horizon_exit_price": [101.0, 199.0],
            "stop_price": [99.0, 202.0],
            "baseline_side": ["LONG", "LONG"],
        }
    ).to_csv(strategy_dir / "trade_instances.csv", index=False)

    result = strategy_pipeline.run_quantitative_evaluation(
        strategy_dir,
        tmp_path / "quantitative",
        charter=strategy_pipeline.load_charter(),
        seed=42,
        slippage_bps_per_side=1.0,
    )

    assert result["status"] == "INSUFFICIENT"
    assert result["portfolio_summary"]["accepted_trades"] >= 1
    assert result["portfolio_summary"]["risk_sized_trades"] == result["portfolio_summary"]["accepted_trades"]
    assert result["portfolio_summary"]["accepted_without_stop_risk_sizing"] == 0
    assert (tmp_path / "quantitative" / "promotion_gate.json").is_file()
    assert (tmp_path / "quantitative" / "cost_stress.csv").is_file()
    validation = validate_quantitative_evaluation(tmp_path / "quantitative")
    assert validation["status"] == "INSUFFICIENT"

    with (tmp_path / "quantitative" / "ledger_trades.csv").open(
        "a",
        encoding="utf-8",
    ) as handle:
        handle.write("\n")
    tampered = validate_quantitative_evaluation(tmp_path / "quantitative")
    assert tampered["status"] == "FAIL"
    assert any("SHA256 mismatch" in error for error in tampered["errors"])


def test_webui_discovers_nested_manifest_and_blocks_undeclared_file(tmp_path, monkeypatch):
    from webui import app as web_app

    run_dir = tmp_path / "research_pipeline" / "run-1"
    run_dir.mkdir(parents=True)
    (run_dir / "run_summary.json").write_text('{"status":"INVALIDATED_RESEARCH_ONLY"}', encoding="utf-8")
    (run_dir / "secret.txt").write_text("not declared", encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "run-1",
                "state": "completed",
                "decision": {"status": "INVALIDATED_RESEARCH_ONLY", "evidence_status": "PASS"},
                "coverage": {"ratio": 1.0},
                "metrics": {"closed_trades": 20, "net_pnl_rupees": 15.0},
                "outputs": {"run_summary": "run_summary.json"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(web_app, "MARKET_RUNS_ROOT", tmp_path)

    cards = web_app.discover_market_runs()
    assert cards[0]["status"] == "INVALIDATED_RESEARCH_ONLY"
    assert cards[0]["outputs_present"] == 1

    client = web_app.app.test_client()
    allowed = client.get("/market-tests/artifact/research_pipeline/run-1/run_summary.json")
    forbidden = client.get("/market-tests/artifact/research_pipeline/run-1/secret.txt")
    assert allowed.status_code == 200
    assert forbidden.status_code == 404


def test_webui_rejects_arbitrary_prediction_data_path(tmp_path, monkeypatch):
    from webui import app as web_app

    allowed_root = tmp_path / "data"
    allowed_root.mkdir()
    outside = tmp_path / "outside.csv"
    outside.write_text("open,high,low,close\n1,1,1,1\n", encoding="utf-8")
    monkeypatch.setattr(web_app, "DATA_ROOT", allowed_root)

    frame, error = web_app.load_data_file(str(outside))

    assert frame is None
    assert "outside the allowed" in error
