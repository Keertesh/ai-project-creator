"""
Repo Builder — creates a new git repository for a generated AI project.

Creates the project folder at WATCH_DIR/<topic-id>/, writes all files,
runs git init + initial commit. The ai-daily-poster at 09:00 will then
scan the folder, auto-create the GitHub remote via `gh`, and post to LinkedIn.
"""
import logging
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict

# Must match the watch dir in ai-daily-poster/daily_runner.py
WATCH_DIR = Path.home() / "Documents" / "AI" / "Claude"

log = logging.getLogger(__name__)

# Git identity for the auto-generated commits
GIT_AUTHOR_NAME  = "AI Project Creator"
GIT_AUTHOR_EMAIL = "ai@project.creator"


class RepoBuilder:
    def build(self, topic: dict, files: Dict[str, str]) -> Path:
        """
        Create the project directory, write files, and make the initial commit.
        Returns the path to the newly created repo.
        """
        repo_path = self._resolve_path(topic["id"])
        repo_path.mkdir(parents=True, exist_ok=True)

        log.info("Writing %d file(s) to %s", len(files), repo_path)
        for filename, content in files.items():
            fpath = repo_path / filename
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")
            log.info("  ✓ %s (%d bytes)", filename, len(content))

        self._git_init_and_commit(repo_path, topic)
        return repo_path

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _resolve_path(self, topic_id: str) -> Path:
        """Return a unique path, appending a date suffix if folder exists."""
        base = WATCH_DIR / topic_id
        if not base.exists():
            return base
        # Avoid overwriting an existing project
        dated = WATCH_DIR / f"{topic_id}-{datetime.now().strftime('%Y%m%d')}"
        if not dated.exists():
            log.warning("Folder exists, using dated variant: %s", dated.name)
            return dated
        # Last resort: add a counter
        for i in range(2, 100):
            alt = WATCH_DIR / f"{topic_id}-{datetime.now().strftime('%Y%m%d')}-{i}"
            if not alt.exists():
                log.warning("Using counter variant: %s", alt.name)
                return alt
        raise RuntimeError(f"Cannot find a free folder name for topic: {topic_id}")

    def _git_init_and_commit(self, repo_path: Path, topic: dict):
        """Run git init -b main, add all files, and make the initial commit."""
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME":     GIT_AUTHOR_NAME,
            "GIT_AUTHOR_EMAIL":    GIT_AUTHOR_EMAIL,
            "GIT_COMMITTER_NAME":  GIT_AUTHOR_NAME,
            "GIT_COMMITTER_EMAIL": GIT_AUTHOR_EMAIL,
        }

        def run(*cmd):
            result = subprocess.run(
                cmd, cwd=repo_path, env=env,
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"Command failed: {' '.join(cmd)}\n"
                    f"stdout: {result.stdout}\nstderr: {result.stderr}"
                )
            return result

        run("git", "init", "-b", "main")
        run("git", "add", ".")

        commit_msg = (
            f"Initial: {topic['description']}\n\n"
            f"Keywords: {', '.join(topic.get('keywords', []))}"
        )
        run("git", "commit", "-m", commit_msg)
        log.info("Git init + commit done for: %s", repo_path.name)
