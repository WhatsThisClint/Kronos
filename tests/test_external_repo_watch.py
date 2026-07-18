from __future__ import annotations

from datetime import datetime
from pathlib import Path

from market_tests.external_repo_watch import build_summary, load_watchlist, render_markdown, write_outputs
from market_tests.kronos_market_test import IST


def test_external_repo_watch_summarizes_repo_metadata(tmp_path: Path) -> None:
    watchlist = [
        {
            "slug": "sample",
            "repo": "Example/Sample",
            "url": "https://github.com/Example/Sample",
            "status": "clean_room_reference",
            "review_cadence": "weekly",
            "learning_focus": ["indicators", "screening"],
            "clean_room_rule": "No code copy.",
        }
    ]

    def fake_fetch(url: str):
        if url.endswith("/Example/Sample"):
            return {
                "description": "Sample repo",
                "default_branch": "main",
                "html_url": "https://github.com/Example/Sample",
                "stargazers_count": 10,
                "forks_count": 2,
                "open_issues_count": 1,
                "pushed_at": "2026-06-06T00:00:00Z",
                "updated_at": "2026-06-06T00:00:00Z",
                "license": {"spdx_id": "MIT"},
            }
        if url.endswith("/commits/main"):
            return {
                "sha": "abcdef1234567890",
                "html_url": "https://github.com/Example/Sample/commit/abcdef",
                "commit": {
                    "author": {"date": "2026-06-06T00:00:00Z"},
                    "message": "Improve screening\n\nDetails",
                },
            }
        if url.endswith("/releases/latest"):
            return {
                "tag_name": "v1.2.3",
                "name": "Release",
                "published_at": "2026-06-06T00:00:00Z",
                "html_url": "https://github.com/Example/Sample/releases/tag/v1.2.3",
            }
        raise AssertionError(url)

    summary = build_summary(
        watchlist,
        fake_fetch,
        tmp_path,
        generated_at=datetime(2026, 6, 6, 12, 0, tzinfo=IST),
    )

    repo = summary["repos"][0]
    assert repo["ok"] is True
    assert repo["latest_commit"]["short_sha"] == "abcdef123456"
    assert repo["latest_commit"]["message"] == "Improve screening"
    assert repo["latest_release"]["tag"] == "v1.2.3"
    assert summary["changes"][0]["change"] == "new_snapshot"


def test_external_repo_watch_compares_against_previous(tmp_path: Path) -> None:
    previous_dir = tmp_path / "20260601_120000_repo_watch"
    previous_dir.mkdir(parents=True)
    previous_dir.joinpath("repo_watch_summary.json").write_text(
        """
{
  "repos": [
    {
      "slug": "sample",
      "latest_commit": {"sha": "old"},
      "latest_release": {"tag": "v1.0.0"}
    }
  ]
}
""".strip(),
        encoding="utf-8",
    )
    watchlist = [{"slug": "sample", "repo": "Example/Sample"}]

    def fake_fetch(url: str):
        if url.endswith("/Example/Sample"):
            return {"default_branch": "main", "license": {"spdx_id": "MIT"}}
        if url.endswith("/commits/main"):
            return {"sha": "new", "commit": {"author": {}, "message": "New commit"}}
        if url.endswith("/releases/latest"):
            return {"tag_name": "v1.1.0"}
        raise AssertionError(url)

    summary = build_summary(
        watchlist,
        fake_fetch,
        tmp_path,
        generated_at=datetime(2026, 6, 6, 12, 0, tzinfo=IST),
    )

    assert summary["changes"][0]["change"] == "commit_changed, release_changed"


def test_external_repo_watch_writes_json_and_markdown(tmp_path: Path) -> None:
    summary = {
        "generated_at": datetime(2026, 6, 6, 12, 0, tzinfo=IST).isoformat(),
        "repos": [
            {
                "slug": "finceptterminal",
                "repo": "Fincept-Corporation/FinceptTerminal",
                "status": "observe_only_no_code_copy",
                "html_url": "https://github.com/Fincept-Corporation/FinceptTerminal",
                "license": "AGPL-3.0",
                "learning_focus": ["paper trading"],
                "latest_commit": {"short_sha": "abc", "url": "https://example.com/commit"},
                "latest_release": None,
            }
        ],
        "changes": [{"slug": "finceptterminal", "change": "new_snapshot"}],
    }

    run_dir = write_outputs(summary, tmp_path, datetime(2026, 6, 6, 12, 0, tzinfo=IST))
    markdown = render_markdown(summary)

    assert run_dir.joinpath("repo_watch_summary.json").exists()
    assert run_dir.joinpath("repo_watch_summary.md").exists()
    assert "Clean-room policy" in markdown
    assert "observe_only_no_code_copy" in markdown


def test_external_repo_watch_loads_watchlist(tmp_path: Path) -> None:
    watchlist_path = tmp_path / "watchlist.json"
    watchlist_path.write_text('[{"slug": "openbb", "repo": "OpenBB-finance/OpenBB"}]', encoding="utf-8")

    assert load_watchlist(watchlist_path)[0]["slug"] == "openbb"
