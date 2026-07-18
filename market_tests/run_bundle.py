from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


RUN_STATES = {"running", "completed", "partial", "failed"}
DECISION_STATUSES = {"PASS", "FAIL", "INSUFFICIENT", "INVALIDATED_RESEARCH_ONLY"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _strict_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_strict_json_value(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if not isinstance(value, (str, bytes)) and hasattr(value, "item"):
        try:
            return _strict_json_value(value.item())
        except (TypeError, ValueError):
            pass
    return value


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                _strict_json_value(value),
                handle,
                indent=2,
                sort_keys=True,
                default=str,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def git_provenance(root: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return completed.stdout.strip()

    try:
        sha = git("rev-parse", "HEAD")
        branch = git("branch", "--show-current")
        porcelain = git("status", "--porcelain", "--untracked-files=normal")
        return {
            "available": True,
            "sha": sha,
            "branch": branch,
            "dirty": bool(porcelain),
            "dirty_paths_hash": sha256_json(porcelain.splitlines()),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "error_type": type(exc).__name__, "error": str(exc)}


def dependency_provenance(root: Path) -> dict[str, Any]:
    packages = sorted(
        f"{distribution.metadata.get('Name', distribution.name).lower()}=={distribution.version}"
        for distribution in importlib.metadata.distributions()
    )
    requirements = root / "requirements.txt"
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "installed_count": len(packages),
        "installed_hash": sha256_json(packages),
        "requirements_path": str(requirements) if requirements.exists() else "",
        "requirements_sha256": sha256_file(requirements) if requirements.exists() else "",
    }


def structured_error(exc: BaseException, *, stage: str, attempt: int | None = None) -> dict[str, Any]:
    error = {
        "at": utc_now(),
        "stage": stage,
        "type": type(exc).__name__,
        "message": str(exc),
    }
    if attempt is not None:
        error["attempt"] = attempt
    return error


@dataclass
class CommandResult:
    argv: list[str]
    returncode: int
    duration_seconds: float
    attempts: int
    stdout_log: str
    stderr_log: str


def run_command(
    argv: list[str],
    *,
    cwd: Path,
    logs_dir: Path,
    name: str,
    timeout_seconds: int,
    retries: int,
    on_attempt_error: Callable[[dict[str, Any]], None] | None = None,
) -> CommandResult:
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if retries < 0:
        raise ValueError("retries cannot be negative")

    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = logs_dir / f"{name}.stdout.log"
    stderr_path = logs_dir / f"{name}.stderr.log"
    start = time.monotonic()
    returncode = 1
    attempts = 0
    with stdout_path.open("w", encoding="utf-8", buffering=1) as stdout_handle, stderr_path.open(
        "w", encoding="utf-8", buffering=1
    ) as stderr_handle:
        for attempt in range(1, retries + 2):
            attempts = attempt
            stdout_handle.write(f"[runner] attempt {attempt}/{retries + 1}\n")
            stdout_handle.flush()
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    text=True,
                )
                try:
                    returncode = process.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired as exc:
                    process.kill()
                    process.wait(timeout=15)
                    returncode = 124
                    raise TimeoutError(f"command timed out after {timeout_seconds}s") from exc
                if returncode == 0:
                    break
                error: BaseException = RuntimeError(f"command returned {returncode}")
            except (OSError, subprocess.SubprocessError, TimeoutError) as exc:
                error = exc

            stderr_handle.write(f"[runner] attempt {attempt}: {type(error).__name__}: {error}\n")
            stderr_handle.flush()
            if on_attempt_error:
                on_attempt_error(structured_error(error, stage=name, attempt=attempt))
            if attempt > retries:
                break

    duration = time.monotonic() - start
    return CommandResult(
        argv=list(argv),
        returncode=returncode,
        duration_seconds=duration,
        attempts=attempts,
        stdout_log=str(stdout_path),
        stderr_log=str(stderr_path),
    )


class RunBundle:
    """Atomically maintained provenance manifest for one research pipeline run."""

    def __init__(
        self,
        run_dir: Path,
        *,
        root: Path,
        argv: list[str],
        charter: dict[str, Any],
        model: dict[str, Any],
        runner: dict[str, Any],
    ) -> None:
        self.run_dir = run_dir
        self.manifest_path = run_dir / "manifest.json"
        self.summary_path = run_dir / "run_summary.json"
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "logs").mkdir()
        self.manifest: dict[str, Any] = {
            "schema_version": 1,
            "run_id": run_dir.name,
            "strategy_type": "causal_stock_research_pipeline",
            "state": "running",
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "research_only": True,
            "live_orders_allowed": False,
            "argv": list(argv),
            "cwd": str(Path.cwd()),
            "charter": charter,
            "charter_sha256": sha256_json(charter),
            "model": model,
            "model_config_sha256": sha256_json(model),
            "runner": runner,
            "provenance": {
                "git": git_provenance(root),
                "dependencies": dependency_provenance(root),
            },
            "stages": [],
            "errors": [],
            "coverage": {},
            "metrics": {},
            "outputs": {"run_summary": "run_summary.json"},
            "decision": {"status": "INSUFFICIENT", "reasons": ["run is still in progress"]},
        }
        self._write()

    def _write(self) -> None:
        self.manifest["updated_at"] = utc_now()
        atomic_write_json(self.manifest_path, self.manifest)

    def start_stage(self, name: str) -> int:
        stage = {"name": name, "state": "running", "started_at": utc_now()}
        self.manifest["stages"].append(stage)
        self._write()
        return len(self.manifest["stages"]) - 1

    def finish_stage(self, index: int, *, state: str, started_monotonic: float, details: dict[str, Any] | None = None) -> None:
        if state not in {"completed", "partial", "failed"}:
            raise ValueError(f"invalid stage state: {state}")
        stage = self.manifest["stages"][index]
        stage.update(
            {
                "state": state,
                "finished_at": utc_now(),
                "duration_seconds": round(time.monotonic() - started_monotonic, 6),
            }
        )
        if details:
            stage["details"] = details
        self._write()

    def add_error(self, error: dict[str, Any]) -> None:
        self.manifest["errors"].append(error)
        self._write()

    def set_output(self, name: str, path: Path) -> None:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(self.run_dir.resolve())
        except ValueError as exc:
            raise ValueError("bundle outputs must be inside the run directory") from exc
        self.manifest["outputs"][name] = relative.as_posix()
        self._write()

    def finish(
        self,
        *,
        state: str,
        decision_status: str,
        reasons: list[str],
        evidence_status: str,
        coverage: dict[str, Any],
        metrics: dict[str, Any],
        data_sha256: str,
    ) -> None:
        if state not in RUN_STATES - {"running"}:
            raise ValueError(f"invalid terminal state: {state}")
        if decision_status not in DECISION_STATUSES or evidence_status not in DECISION_STATUSES:
            raise ValueError("invalid decision status")
        terminalized_at = utc_now()
        for stage in self.manifest["stages"]:
            if stage.get("state") == "running":
                stage.update(
                    {
                        "state": "failed",
                        "finished_at": terminalized_at,
                        "duration_seconds": None,
                        "terminalization_reason": "bundle finished while stage was still running",
                    }
                )
        self.manifest.update(
            {
                "state": state,
                "finished_at": terminalized_at,
                "coverage": coverage,
                "metrics": metrics,
                "data_sha256": data_sha256,
                "decision": {
                    "status": decision_status,
                    "evidence_status": evidence_status,
                    "reasons": reasons,
                },
            }
        )
        summary = {
            "schema_version": 1,
            "run_id": self.manifest["run_id"],
            "state": state,
            "status": decision_status,
            "evidence_status": evidence_status,
            "research_only": True,
            "live_orders_allowed": False,
            "reasons": reasons,
            "coverage": coverage,
            "metrics": metrics,
            "data_sha256": data_sha256,
            "manifest": "manifest.json",
        }
        atomic_write_json(self.summary_path, summary)
        self._write()
