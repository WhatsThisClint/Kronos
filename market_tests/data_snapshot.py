from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_tests.run_bundle import atomic_write_json, atomic_write_text, sha256_file, sha256_json, structured_error


REQUIRED_COLUMNS = ["timestamps", "open", "high", "low", "close", "volume"]
KITE_INSTRUMENTS_URL = "https://api.kite.trade/instruments"


def safe_symbol_filename(symbol: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9]+", "_", symbol).strip("_")
    if not stem:
        raise ValueError(f"symbol does not produce a safe filename: {symbol!r}")
    return f"{stem}.csv"


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected YYYY-MM-DD, got {value!r}") from exc


def snapshot_plan(
    *,
    start_date: date,
    end_date: date,
    symbols: list[str],
    interval: str,
    source: str,
    output_dir: Path,
    retries: int,
    timeout_seconds: int,
    evaluation_start_date: date | None = None,
    evaluation_end_date: date | None = None,
) -> dict[str, Any]:
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")
    evaluation_start = evaluation_start_date or start_date
    evaluation_end = evaluation_end_date or end_date
    if evaluation_end < evaluation_start:
        raise ValueError("evaluation_end_date must be on or after evaluation_start_date")
    if evaluation_start < start_date or evaluation_end > end_date:
        raise ValueError("evaluation window must be contained by the data window")
    if not symbols:
        raise ValueError("at least one symbol is required")
    if retries < 0 or timeout_seconds <= 0:
        raise ValueError("retries must be non-negative and timeout must be positive")
    return {
        "operation": "create_immutable_market_snapshot",
        "source": source,
        "broker_grade": False,
        "broker_grade_required": source == "kite",
        "start_date_inclusive": start_date.isoformat(),
        "end_date_inclusive": end_date.isoformat(),
        "data_window": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "semantics": "inclusive",
        },
        "evaluation_window": {
            "start_date": evaluation_start.isoformat(),
            "end_date": evaluation_end.isoformat(),
            "semantics": "inclusive",
        },
        "interval": interval,
        "symbols": symbols,
        "output_dir": str(output_dir),
        "retries": retries,
        "timeout_seconds": timeout_seconds,
        "network_required": True,
        "writes_required": True,
    }


def _normalise_yfinance_frame(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    index_name = frame.index.name or "timestamps"
    frame = frame.reset_index().rename(columns={index_name: "timestamps", "Datetime": "timestamps", "Date": "timestamps"})
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if "timestamps" not in frame.columns and "index" in frame.columns:
        frame = frame.rename(columns={"index": "timestamps"})
    if "volume" not in frame.columns:
        frame["volume"] = 0.0
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"download is missing columns: {missing}")
    frame = frame[REQUIRED_COLUMNS].copy()
    frame["timestamps"] = pd.to_datetime(frame["timestamps"], errors="coerce")
    for column in REQUIRED_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=REQUIRED_COLUMNS[:5])
    frame = frame.sort_values("timestamps").drop_duplicates("timestamps", keep="last")
    frame["timestamps"] = frame["timestamps"].map(lambda value: value.isoformat())
    return frame.reset_index(drop=True)


def _default_yfinance_download(
    symbol: str,
    *,
    start_date: date,
    end_date: date,
    interval: str,
    timeout_seconds: int,
) -> pd.DataFrame:
    import yfinance as yf

    return yf.download(
        symbol,
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
        timeout=timeout_seconds,
    )


def create_yfinance_snapshot(
    output_dir: Path,
    *,
    start_date: date,
    end_date: date,
    symbols: list[str],
    interval: str = "5m",
    retries: int = 2,
    timeout_seconds: int = 30,
    downloader: Callable[..., pd.DataFrame] | None = None,
    evaluation_start_date: date | None = None,
    evaluation_end_date: date | None = None,
) -> dict[str, Any]:
    """Download once, write immutable CSVs, and hash every byte used by a run."""

    plan = snapshot_plan(
        start_date=start_date,
        end_date=end_date,
        symbols=symbols,
        interval=interval,
        source="yfinance",
        output_dir=output_dir,
        retries=retries,
        timeout_seconds=timeout_seconds,
        evaluation_start_date=evaluation_start_date,
        evaluation_end_date=evaluation_end_date,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    download = downloader or _default_yfinance_download
    files: dict[str, str] = {}
    file_metadata: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []

    for symbol in symbols:
        last_error: Exception | None = None
        for attempt in range(1, retries + 2):
            try:
                raw = download(
                    symbol,
                    start_date=start_date,
                    end_date=end_date,
                    interval=interval,
                    timeout_seconds=timeout_seconds,
                )
                frame = _normalise_yfinance_frame(raw)
                if frame.empty:
                    raise ValueError("provider returned no usable rows")
                filename = safe_symbol_filename(symbol)
                csv_path = output_dir / filename
                atomic_write_text(csv_path, frame.to_csv(index=False, lineterminator="\n"))
                digest = sha256_file(csv_path)
                files[symbol] = filename
                file_metadata[symbol] = {
                    "path": filename,
                    "rows": int(len(frame)),
                    "first_timestamp": str(frame["timestamps"].iloc[0]),
                    "last_timestamp": str(frame["timestamps"].iloc[-1]),
                    "sha256": digest,
                    "bytes": csv_path.stat().st_size,
                }
                last_error = None
                break
            except Exception as exc:
                last_error = exc
                if attempt <= retries:
                    time.sleep(min(attempt, 3))
        if last_error is not None:
            errors.append(structured_error(last_error, stage=f"snapshot:{symbol}", attempt=retries + 1))

    requested = len(symbols)
    successful = len(files)
    coverage_ratio = successful / requested if requested else 0.0
    state = "completed" if successful == requested else ("partial" if successful else "failed")
    hashes = {symbol: file_metadata[symbol]["sha256"] for symbol in sorted(file_metadata)}
    manifest = {
        "schema_version": 1,
        "snapshot_id": output_dir.name,
        "state": state,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "yfinance",
        "source_grade": "screen_grade",
        "broker_grade": False,
        "research_only": True,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "data_window": plan["data_window"],
        "evaluation_window": plan["evaluation_window"],
        "date_window_semantics": "inclusive",
        "interval": interval,
        "columns": REQUIRED_COLUMNS,
        "symbols": list(symbols),
        "files": files,
        "file_metadata": file_metadata,
        "coverage": {
            "requested_symbols": requested,
            "successful_symbols": successful,
            "failed_symbols": requested - successful,
            "ratio": coverage_ratio,
        },
        "errors": errors,
        "data_sha256": sha256_json(hashes),
        "request": plan,
    }
    atomic_write_json(output_dir / "snapshot_manifest.json", manifest)
    return manifest


def cache_kite_instrument_master(
    cache_root: Path,
    *,
    as_of: date | None = None,
    timeout_seconds: int = 30,
    retries: int = 2,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Cache Kite's daily instrument master without implying candle readiness."""

    current_date = as_of or datetime.now(timezone.utc).date()
    day_dir = cache_root / current_date.isoformat()
    csv_path = day_dir / "instruments.csv"
    manifest_path = day_dir / "instrument_master_manifest.json"
    if csv_path.exists() and manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    day_dir.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    payload = b""
    for attempt in range(1, retries + 2):
        try:
            request = urllib.request.Request(KITE_INSTRUMENTS_URL, headers={"User-Agent": "KronosResearch/1.0"})
            with opener(request, timeout=timeout_seconds) as response:
                payload = response.read()
            if not payload:
                raise ValueError("empty Kite instrument master")
            text = payload.decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text))
            rows = list(reader)
            if not rows or "instrument_token" not in (reader.fieldnames or []):
                raise ValueError("unexpected Kite instrument-master schema")
            atomic_write_text(csv_path, payload.decode("utf-8-sig"))
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            if attempt <= retries:
                time.sleep(min(attempt, 3))
    if last_error is not None:
        raise RuntimeError(f"Kite instrument-master download failed: {last_error}") from last_error

    manifest = {
        "schema_version": 1,
        "as_of": current_date.isoformat(),
        "source": KITE_INSTRUMENTS_URL,
        "path": csv_path.name,
        "sha256": sha256_file(csv_path),
        "bytes": csv_path.stat().st_size,
        "cached_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def broker_grade_readiness(cache_root: Path, *, as_of: date | None = None) -> dict[str, Any]:
    current_date = as_of or datetime.now(timezone.utc).date()
    required_env = ["KITE_API_KEY", "KITE_ACCESS_TOKEN"]
    missing = [name for name in required_env if not os.getenv(name)]
    master = cache_root / current_date.isoformat() / "instrument_master_manifest.json"
    reasons = []
    if missing:
        reasons.append(f"missing credentials: {', '.join(missing)}")
    if not master.exists():
        reasons.append(f"current instrument master missing for {current_date.isoformat()}")
    return {
        "ready": not reasons,
        "as_of": current_date.isoformat(),
        "credentials_present": not missing,
        "instrument_master_current": master.exists(),
        "reasons": reasons,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a hashed, immutable research candle snapshot.")
    parser.add_argument("--start-date", required=True, type=parse_date)
    parser.add_argument("--end-date", required=True, type=parse_date)
    parser.add_argument("--evaluation-start-date", type=parse_date)
    parser.add_argument("--evaluation-end-date", type=parse_date)
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--source", choices=["yfinance"], default="yfinance")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = snapshot_plan(
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
        interval=args.interval,
        source=args.source,
        output_dir=args.output_dir,
        retries=args.retries,
        timeout_seconds=args.timeout_seconds,
        evaluation_start_date=args.evaluation_start_date,
        evaluation_end_date=args.evaluation_end_date,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "no_network": True, "no_writes": True, "plan": plan}, indent=2))
        return
    manifest = create_yfinance_snapshot(
        args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
        interval=args.interval,
        retries=args.retries,
        timeout_seconds=args.timeout_seconds,
        evaluation_start_date=args.evaluation_start_date,
        evaluation_end_date=args.evaluation_end_date,
    )
    print(f"Snapshot directory: {args.output_dir}")
    print(json.dumps(manifest["coverage"], indent=2))


if __name__ == "__main__":
    main()
