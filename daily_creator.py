#!/usr/bin/env python3
"""
AI Project Creator — generates a brand-new AI project every day.

Runs at 08:30 via launchd, 30 minutes before the LinkedIn poster (09:00).
Picks the next unused topic from topics.json, calls Claude API to generate
complete Python code, and commits it as a new git repo under ~/Documents/AI/Claude/.

The ai-daily-poster then detects the new repo, pushes it to GitHub,
and posts about it on LinkedIn — all automatically.

Usage:
  python3 daily_creator.py              # create today's project
  python3 daily_creator.py --dry-run   # preview without writing files
  python3 daily_creator.py --topic sentiment-analyzer  # force a topic
  python3 daily_creator.py --list      # show all topics + used status
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
STATE_DIR  = Path.home() / ".ai_project_creator"
LOG_FILE   = STATE_DIR / "creator.log"

# Make lib.* importable when run via launchd
sys.path.insert(0, str(Path(__file__).resolve().parent))


# ── Logging ───────────────────────────────────────────────────────────────────
def _setup_logging():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    fmt     = "[%(asctime)s] %(message)s"
    datefmt = "%Y-%m-%dT%H:%M:%S"
    handlers = [logging.StreamHandler(sys.stdout)]
    try:
        handlers.append(logging.FileHandler(LOG_FILE))
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, format=fmt,
                        datefmt=datefmt, handlers=handlers)


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Daily AI Project Creator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview without writing any files")
    parser.add_argument("--topic", metavar="ID",
                        help="Force a specific topic (e.g. sentiment-analyzer)")
    parser.add_argument("--list", action="store_true",
                        help="List all topics with used/unused status and exit")
    parser.add_argument("--remaining", action="store_true",
                        help="Show how many topics are left")
    args = parser.parse_args()

    _setup_logging()
    log = logging.getLogger(__name__)

    from lib.topic_picker   import TopicPicker
    from lib.code_generator import CodeGenerator
    from lib.repo_builder   import RepoBuilder

    picker = TopicPicker(STATE_DIR / "state.json")

    # ── List mode ─────────────────────────────────────────────────────────────
    if args.list:
        used = picker.used_ids()
        print(f"\n{'ID':<40} {'STATUS':<10} DESCRIPTION")
        print("─" * 95)
        for t in picker.all_topics():
            status = "✓ used" if t["id"] in used else "  next"
            print(f"{t['id']:<40} {status:<10} {t['description'][:50]}")
        print(f"\n{picker.remaining_count()} topic(s) remaining.\n")
        return 0

    if args.remaining:
        print(f"{picker.remaining_count()} topics remaining "
              f"out of {len(picker.all_topics())} total.")
        return 0

    # ── Pick topic ────────────────────────────────────────────────────────────
    log.info("=== AI Project Creator start ===  dry_run=%s", args.dry_run)

    try:
        topic = picker.pick(force_id=args.topic)
    except ValueError as e:
        log.error("%s", e)
        return 1

    if topic is None:
        log.info("All %d topics exhausted! Add more to topics.json to continue.",
                 len(picker.all_topics()))
        return 0

    log.info("Topic [%d remaining]: %s — %s",
             picker.remaining_count(), topic["id"], topic["description"])

    # ── Generate code ─────────────────────────────────────────────────────────
    try:
        generator = CodeGenerator()
        files = generator.generate(topic, dry_run=args.dry_run)
    except RuntimeError as e:
        log.error("Setup error: %s", e)
        return 1
    except Exception as e:
        log.error("Code generation failed: %s", e)
        return 1

    # ── Dry run preview ───────────────────────────────────────────────────────
    if args.dry_run:
        log.info("DRY RUN — files that would be created under ~/Documents/AI/Claude/%s/:",
                 topic["id"])
        for fname, content in files.items():
            preview = content[:400].replace("\n", "\n    ")
            log.info("  ── %s (%d chars) ──\n    %s\n  ...\n",
                     fname, len(content), preview)
        return 0

    # ── Build repo ────────────────────────────────────────────────────────────
    try:
        builder   = RepoBuilder()
        repo_path = builder.build(topic, files)
    except Exception as e:
        log.error("Repo build failed: %s", e)
        return 1

    picker.mark_used(topic["id"])
    log.info("✓ Created repo: %s", repo_path)
    log.info("  → ai-daily-poster will pick this up at 09:00 and post to LinkedIn.")
    log.info("=== AI Project Creator end ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
