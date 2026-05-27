# AI Project Creator

Automated daily AI project generator — the engine behind the LinkedIn build-in-public series.

Every day at **08:30** it:

1. Picks the next unused topic from a queue of 60+ AI project ideas
2. Calls the **Claude API** to generate complete, runnable Python code
3. Creates a new git repo at `~/Documents/AI/Claude/<project-name>/`
4. Makes an initial commit with the generated project

The **AI Daily Poster** then picks it up 30 minutes later at 09:00, auto-creates the GitHub repo via `gh`, and posts about it on LinkedIn.

---

## Quick Start

```bash
cd ai-project-creator
pip3 install -r requirements.txt

# One-time setup: install the 08:30 launchd job
./schedule/install.sh     # will prompt for your Anthropic API key

# Test with a dry run (no files written)
python3 daily_creator.py --dry-run

# Run for real (creates today's project)
python3 daily_creator.py
```

---

## Topic Queue

60+ AI project ideas across these domains:

| Domain | Examples |
|---|---|
| NLP | Sentiment analyzer, text summarizer, keyword extractor, FAQ chatbot |
| Computer Vision | Object counter, background remover, image enhancer, face blur |
| ML | Anomaly detector, price predictor, spam classifier, clustering |
| Audio | BPM detector, audio visualizer, sound classifier |
| Data Science | CSV auto-analyst, correlation finder, trend forecaster |
| Security | Phishing detector, password strength analyzer |
| Education | Quiz generator, flashcard creator, readability analyzer |
| Developer Tools | Code bug finder, GitHub repo analyzer, SQL generator |

```bash
# See all topics and which have been used
python3 daily_creator.py --list

# How many topics remain
python3 daily_creator.py --remaining

# Force a specific topic
python3 daily_creator.py --topic sentiment-analyzer
```

---

## How It Works

```
08:30  daily_creator.py runs
       ├── picks next topic from topics.json
       ├── calls Claude claude-3-5-haiku API
       │     → generates main.py + requirements.txt + README.md
       └── git init + commit → ~/Documents/AI/Claude/<topic-id>/

09:00  ai-daily-poster/daily_runner.py runs
       ├── scans ~/Documents/AI/Claude/ for new local repos
       ├── gh repo create → pushes to GitHub
       └── posts to LinkedIn via official API
```

---

## File Layout

```
ai-project-creator/
├── daily_creator.py          main entry point
├── requirements.txt          anthropic SDK
├── topics.json               60+ project ideas
├── lib/
│   ├── topic_picker.py       manages topic queue + state
│   ├── code_generator.py     Claude API integration
│   └── repo_builder.py       git init + commit
└── schedule/
    ├── com.keertesh.aiprojectcreator.plist.template
    └── install.sh            renders plist + launchctl load
```

State in `~/.ai_project_creator/`:
```
state.json          used topic IDs + day counter
creator.log         stdout from launchd
creator.error.log   stderr from launchd
```

---

## Controls

| Command | What it does |
|---|---|
| `python3 daily_creator.py --dry-run` | Preview without creating files |
| `python3 daily_creator.py --list` | Show all topics + used status |
| `python3 daily_creator.py --topic <id>` | Force a specific topic |
| `launchctl start com.keertesh.aiprojectcreator` | Trigger the job now |
| `tail -f ~/.ai_project_creator/creator.log` | Watch the log |

---

## Requirements

- Python 3.10+
- `anthropic` Python SDK (`pip3 install anthropic`)
- `ANTHROPIC_API_KEY` environment variable
- `ai-daily-poster` running alongside (handles GitHub + LinkedIn)

---

## License

MIT — fork it, extend the topic list, build your own AI streak.
