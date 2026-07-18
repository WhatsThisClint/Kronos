from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from market_tests.kronos_market_test import IST

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WATCHLIST = ROOT / "market_tests" / "external_repos.json"
DEFAULT_OUTPUT_ROOT = ROOT / "market_runs" / "repo_watch"
FetchJson = Callable[[str], dict[str, Any] | list[Any] | None]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Snapshot external trading repos for clean-room weekly learning.")
    parser.add_argument("--watchlist", type=Path, default=DEFAULT_WATCHLIST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--baseline", type=Path, default=None, help="Optional prior repo_watch_summary.json to compare against.")
    parser.add_argument("--timeout", type=float, default=20.0)
    return parser.parse_args()


def now_ist() -> datetime:
    return datetime.now(IST)


def load_watchlist(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing external repo watchlist: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Watchlist must be a JSON list.")
    for row in data:
        if not isinstance(row, dict) or not row.get("slug") or not row.get("repo"):
            raise ValueError("Each watchlist row must include slug and repo.")
    return data


def github_fetch_json(url: str, timeout: float = 20.0) -> dict[str, Any] | list[Any] | None:
    request = Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "kronos-external-repo-watch",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise RuntimeError(f"GitHub request failed {exc.code}: {url}") from exc
    except URLError as exc:
        raise RuntimeError(f"GitHub request failed: {url}") from exc


def snapshot_repo(spec: dict[str, Any], fetch_json: FetchJson) -> dict[str, Any]:
    repo = spec["repo"]
    api_base = f"https://api.github.com/repos/{repo}"
    repo_meta = fetch_json(api_base)
    if not isinstance(repo_meta, dict):
        return {
            **clean_spec(spec),
            "ok": False,
            "error": "Repository metadata was unavailable.",
        }

    default_branch = str(repo_meta.get("default_branch") or "main")
    commit_meta = fetch_json(f"{api_base}/commits/{default_branch}")
    release_meta = fetch_json(f"{api_base}/releases/latest")

    latest_commit = {}
    if isinstance(commit_meta, dict):
        commit = commit_meta.get("commit") or {}
        author = commit.get("author") or {}
        latest_commit = {
            "sha": commit_meta.get("sha"),
            "short_sha": str(commit_meta.get("sha") or "")[:12],
            "date": author.get("date"),
            "message": first_line(commit.get("message")),
            "url": commit_meta.get("html_url"),
        }

    latest_release = None
    if isinstance(release_meta, dict):
        latest_release = {
            "tag": release_meta.get("tag_name"),
            "name": release_meta.get("name"),
            "published_at": release_meta.get("published_at"),
            "url": release_meta.get("html_url"),
        }

    license_meta = repo_meta.get("license") if isinstance(repo_meta.get("license"), dict) else {}
    return {
        **clean_spec(spec),
        "ok": True,
        "description": repo_meta.get("description"),
        "default_branch": default_branch,
        "html_url": repo_meta.get("html_url") or spec.get("url"),
        "stars": repo_meta.get("stargazers_count"),
        "forks": repo_meta.get("forks_count"),
        "open_issues": repo_meta.get("open_issues_count"),
        "pushed_at": repo_meta.get("pushed_at"),
        "updated_at": repo_meta.get("updated_at"),
        "license": license_meta.get("spdx_id") or license_meta.get("name"),
        "latest_commit": latest_commit,
        "latest_release": latest_release,
    }


def clean_spec(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "slug": spec.get("slug"),
        "repo": spec.get("repo"),
        "url": spec.get("url"),
        "status": spec.get("status"),
        "review_cadence": spec.get("review_cadence"),
        "learning_focus": list(spec.get("learning_focus") or []),
        "clean_room_rule": spec.get("clean_room_rule"),
    }


def first_line(value: Any) -> str:
    return str(value or "").splitlines()[0].strip()


def load_previous_summary(path: Path | None, output_root: Path) -> dict[str, Any] | None:
    candidate = path or find_latest_summary(output_root)
    if not candidate or not candidate.exists():
        return None
    return json.loads(candidate.read_text(encoding="utf-8"))


def find_latest_summary(output_root: Path) -> Path | None:
    if not output_root.exists():
        return None
    summaries = sorted(output_root.glob("*/repo_watch_summary.json"), key=lambda p: p.parent.name)
    return summaries[-1] if summaries else None


def compare_with_previous(current: list[dict[str, Any]], previous: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not previous:
        return [{"slug": row["slug"], "change": "new_snapshot"} for row in current]

    previous_by_slug = {row.get("slug"): row for row in previous.get("repos", [])}
    changes = []
    for row in current:
        old = previous_by_slug.get(row.get("slug"))
        if not old:
            changes.append({"slug": row["slug"], "change": "new_repo"})
            continue
        current_commit = (row.get("latest_commit") or {}).get("sha")
        previous_commit = (old.get("latest_commit") or {}).get("sha")
        current_release = (row.get("latest_release") or {}).get("tag")
        previous_release = (old.get("latest_release") or {}).get("tag")
        notes = []
        if current_commit and current_commit != previous_commit:
            notes.append("commit_changed")
        if current_release and current_release != previous_release:
            notes.append("release_changed")
        if not notes:
            notes.append("no_material_change")
        changes.append({"slug": row["slug"], "change": ", ".join(notes)})
    return changes


def build_summary(
    watchlist: list[dict[str, Any]],
    fetch_json: FetchJson,
    output_root: Path,
    baseline: Path | None = None,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    generated = generated_at or now_ist()
    repos = [snapshot_repo(spec, fetch_json) for spec in watchlist]
    previous = load_previous_summary(baseline, output_root)
    return {
        "generated_at": generated.isoformat(),
        "clean_room_policy": "Observe public metadata and high-level concepts only. Do not copy external source code, schemas, UI conventions, broker logic, or trading workflows into Kronos.",
        "repos": repos,
        "changes": compare_with_previous(repos, previous),
    }


def write_outputs(summary: dict[str, Any], output_root: Path, generated_at: datetime | None = None) -> Path:
    generated = generated_at or datetime.fromisoformat(summary["generated_at"])
    run_dir = output_root / generated.strftime("%Y%m%d_%H%M%S_repo_watch")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "repo_watch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "repo_watch_summary.md").write_text(render_markdown(summary), encoding="utf-8")
    return run_dir


def render_markdown(summary: dict[str, Any]) -> str:
    changes_by_slug = {row["slug"]: row["change"] for row in summary.get("changes", [])}
    lines = [
        "# External Repo Watch",
        "",
        f"Generated: {summary.get('generated_at')}",
        "",
        "Clean-room policy: observe public metadata and high-level concepts only. Do not copy external source code, schemas, UI conventions, broker logic, or trading workflows into Kronos.",
        "",
        "| Repo | Status | Latest commit | Latest release | License | Change | Learning focus |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary.get("repos", []):
        commit = row.get("latest_commit") or {}
        release = row.get("latest_release") or {}
        focus = ", ".join(row.get("learning_focus") or [])
        lines.append(
            "| {repo} | {status} | {commit} | {release} | {license} | {change} | {focus} |".format(
                repo=markdown_link(row.get("repo"), row.get("html_url") or row.get("url")),
                status=row.get("status") or "",
                commit=markdown_link(commit.get("short_sha") or "unavailable", commit.get("url")),
                release=markdown_link(release.get("tag") or "none", release.get("url")),
                license=row.get("license") or "unknown",
                change=changes_by_slug.get(row.get("slug"), ""),
                focus=focus,
            )
        )
    lines.extend(
        [
            "",
            "## Review Notes",
            "",
            "- Treat FinceptTerminal as observe-only because its published license language is restrictive for derivative or internal/commercial use.",
            "- Treat OpenBB and OpenAlice as clean-room references for ideas such as connector design, indicators, screening factors, and research workflow separation.",
            "- Any promising idea should be reimplemented independently, tested against Kronos backtests, and kept paper/backtest-only until explicitly promoted.",
        ]
    )
    return "\n".join(lines) + "\n"


def markdown_link(label: Any, url: Any) -> str:
    text = str(label or "")
    if not url:
        return text
    return f"[{text}]({url})"


def main() -> None:
    args = parse_args()
    watchlist = load_watchlist(args.watchlist)
    fetcher = lambda url: github_fetch_json(url, timeout=args.timeout)
    generated = now_ist()
    summary = build_summary(watchlist, fetcher, args.output_root, args.baseline, generated)
    run_dir = write_outputs(summary, args.output_root, generated)
    print(f"Wrote external repo watch report: {run_dir}")


if __name__ == "__main__":
    main()
