"""
Code Generator — uses Claude claude-3-5-haiku to generate complete, runnable
Python AI projects from a topic definition.

Each generated project contains:
  main.py          — the runnable script with demo mode
  requirements.txt — pip-installable dependencies
  README.md        — comprehensive project documentation
"""
import json
import logging
import os
import re
from typing import Dict

log = logging.getLogger(__name__)

MODEL = "claude-3-5-haiku-20241022"
MAX_TOKENS = 8192

SYSTEM_PROMPT = """You are an expert Python developer creating self-contained, educational AI projects for a public "build-in-public" series.

For each project topic, generate COMPLETE and RUNNABLE Python code that:
1. Uses ONLY pip-installable packages — no system binaries required (avoid pytesseract, etc.)
2. Requires ZERO external API keys (fully self-contained, offline-capable)
3. Runs immediately with: pip install -r requirements.txt && python3 main.py --demo
4. Has excellent inline comments explaining the AI/ML concepts
5. Produces rich, visible output (tables, charts saved as PNG, progress bars, etc.)
6. Includes realistic built-in sample data so --demo works without any input files

Package preferences (use these, they install cleanly):
- NLP: nltk, textblob, scikit-learn, spacy (small en_core_web_sm model)
- ML:  scikit-learn, numpy, pandas
- CV:  opencv-python-headless, Pillow
- Audio: librosa, soundfile
- Viz: matplotlib, rich (for beautiful terminal output)
- Utils: requests, beautifulsoup4, tqdm

Avoid: torch, tensorflow, transformers (too large/slow to install)
Avoid: pytesseract, pyzbar (require system binaries)

Respond with ONLY a JSON object — no markdown, no explanation, no code fences.
Use this exact structure:
{
  "files": {
    "main.py": "<complete python script, escaped properly>",
    "requirements.txt": "<one package>=version per line>",
    "README.md": "<comprehensive markdown readme>"
  }
}

The README must have these exact sections:
# {Project Name}
One clear paragraph describing what it does and the AI technique used.
## Quick Start
## How It Works
## Features
## Sample Output
## License
MIT"""

USER_TEMPLATE = """Create a complete Python AI project for the following topic:

Topic ID:    {project_id}
Name:        {name}
Description: {description}
Keywords:    {keywords}

Requirements:
- Project folder name: {project_id}
- Use `rich` library for beautiful terminal output (tables, panels, progress bars)
- Built-in demo data must showcase the AI capability meaningfully
- --demo flag runs a full automated demonstration
- Save any charts/visualizations as PNG files (matplotlib, non-interactive backend)
- main.py must run cleanly with: python3 main.py --demo
"""


class CodeGenerator:
    def __init__(self):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        self._use_api = bool(api_key)

        if api_key:
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=api_key)
                log.info("Using Claude API (%s) for code generation", MODEL)
            except ImportError:
                log.warning("anthropic package not installed — falling back to smart templates. "
                            "Run: pip3 install anthropic")
                self._use_api = False
        else:
            log.info("ANTHROPIC_API_KEY not set — using smart template generator (no API needed)")

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self, topic: dict, dry_run: bool = False) -> Dict[str, str]:
        """Generate project files for the given topic. Returns {filename: content}."""
        if dry_run:
            from lib.template_generator import generate as tmpl_generate
            return tmpl_generate(topic)

        # Use smart templates when no API key is available
        if not self._use_api:
            from lib.template_generator import generate as tmpl_generate, detect_category
            category = detect_category(topic)
            log.info("Template generator: topic=%s category=%s", topic["id"], category)
            return tmpl_generate(topic)

        log.info("Calling Claude API (%s) for topic: %s", MODEL, topic["id"])

        user_msg = USER_TEMPLATE.format(
            project_id=topic["id"],
            name=topic["name"],
            description=topic["description"],
            keywords=", ".join(topic.get("keywords", [])),
        )

        import anthropic
        message = self._client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )

        raw = message.content[0].text
        log.info("Claude response: %d chars", len(raw))
        return self._parse_response(raw, topic)

    # ── Parsing ───────────────────────────────────────────────────────────────

    def _parse_response(self, raw: str, topic: dict) -> Dict[str, str]:
        # 1. Direct JSON parse (ideal case)
        try:
            data = json.loads(raw)
            if "files" in data:
                log.info("Parsed response as direct JSON")
                return data["files"]
        except (json.JSONDecodeError, KeyError):
            pass

        # 2. JSON inside a ```json ... ``` block
        m = re.search(r"```(?:json)?\s*(\{.+?\})\s*```", raw, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(1))
                if "files" in data:
                    log.info("Parsed response from markdown code block")
                    return data["files"]
            except (json.JSONDecodeError, KeyError):
                pass

        # 3. Find outermost JSON object in the response
        m = re.search(r"\{.+\}", raw, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
                if "files" in data:
                    log.info("Parsed response via regex JSON extraction")
                    return data["files"]
            except (json.JSONDecodeError, KeyError):
                pass

        log.warning("Could not parse Claude response as JSON — using stub files")
        return self._stub_files(topic)

    # ── Fallback ──────────────────────────────────────────────────────────────

    def _stub_files(self, topic: dict) -> Dict[str, str]:
        """Fallback when generation fails or in dry-run mode."""
        name     = topic["name"]
        desc     = topic["description"]
        pid      = topic["id"]
        keywords = topic.get("keywords", [])

        main_py = f'''#!/usr/bin/env python3
"""
{name}
{"-" * len(name)}
{desc}

This project demonstrates: {", ".join(keywords)}

Usage:
  python3 main.py --demo      # run automated demonstration
  python3 main.py --help      # show all options
"""

import argparse
import sys

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    console = Console()
except ImportError:
    class Console:
        def print(self, *a, **kw): print(*a)
    console = Console()
    Panel = Table = None


def demo():
    """Run a demonstration of {name}."""
    console.print(f"\\n[bold blue]{name}[/bold blue]")
    console.print(f"[dim]{desc}[/dim]\\n")
    console.print("[yellow]Install requirements and run for full functionality:[/yellow]")
    console.print("  pip install -r requirements.txt")
    console.print("  python3 main.py --demo\\n")
    console.print(f"[green]AI Concepts:[/green] {", ".join(keywords)}")


def main():
    parser = argparse.ArgumentParser(description="{desc}")
    parser.add_argument("--demo", action="store_true",
                        help="Run automated demonstration")
    args = parser.parse_args()
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

        readme = f"""# {name}

{desc}

Built as part of a daily AI build-in-public series.

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py --demo
```

## How It Works

This project demonstrates the following AI/ML concepts:

{chr(10).join(f"- **{k}**" for k in keywords)}

## Features

- Zero external API keys required — fully self-contained
- Built-in demo mode with realistic sample data
- Beginner-friendly, well-commented code

## License

MIT — fork it and build on it.
"""

        return {
            "main.py": main_py,
            "requirements.txt": "rich>=13.0.0\n",
            "README.md": readme,
        }
