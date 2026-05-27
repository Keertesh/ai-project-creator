#!/usr/bin/env bash
# Install the AI Project Creator launchd job.
# Runs every day at 08:30 (30 min before the LinkedIn poster).
#
# Usage:
#   ./schedule/install.sh
#   ./schedule/install.sh uninstall

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_DIR="$(  cd "$SCRIPT_DIR/.." && pwd )"
PLIST_NAME="com.keertesh.aiprojectcreator.plist"
TARGET="$HOME/Library/LaunchAgents/$PLIST_NAME"

# ── Uninstall ─────────────────────────────────────────────────────────────────
if [ "${1:-}" = "uninstall" ]; then
    if [ -f "$TARGET" ]; then
        launchctl unload "$TARGET" 2>/dev/null || true
        rm -f "$TARGET"
        echo "Uninstalled $PLIST_NAME"
    else
        echo "$PLIST_NAME not installed."
    fi
    exit 0
fi

# ── Python check ──────────────────────────────────────────────────────────────
PYTHON="$(command -v python3 || true)"
if [ -z "$PYTHON" ]; then
    echo "ERROR: python3 not found in PATH."
    exit 1
fi
echo "Using Python: $PYTHON"

# ── Anthropic API key ─────────────────────────────────────────────────────────
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo ""
    echo "ANTHROPIC_API_KEY is not set in your current environment."
    echo "Get your key at: https://console.anthropic.com/"
    echo ""
    read -r -p "Paste your Anthropic API key (sk-ant-...): " ANTHROPIC_API_KEY
    if [ -z "$ANTHROPIC_API_KEY" ]; then
        echo "ERROR: API key is required."
        exit 1
    fi
fi
echo "Anthropic API key: ${ANTHROPIC_API_KEY:0:12}..."

# ── Install dependencies ──────────────────────────────────────────────────────
echo "Installing Python dependencies..."
"$PYTHON" -m pip install -r "$REPO_DIR/requirements.txt" -q

# ── Create state directory ────────────────────────────────────────────────────
mkdir -p "$HOME/.ai_project_creator"
mkdir -p "$HOME/Library/LaunchAgents"

# ── Render plist template ─────────────────────────────────────────────────────
sed -e "s|__PYTHON__|$PYTHON|g"                                          \
    -e "s|__SCRIPT__|$REPO_DIR/daily_creator.py|g"                      \
    -e "s|__LOG__|$HOME/.ai_project_creator/creator.log|g"              \
    -e "s|__ERR__|$HOME/.ai_project_creator/creator.error.log|g"        \
    -e "s|__WORKDIR__|$REPO_DIR|g"                                       \
    -e "s|__HOME__|$HOME|g"                                              \
    -e "s|__ANTHROPIC_API_KEY__|$ANTHROPIC_API_KEY|g"                   \
    "$SCRIPT_DIR/$PLIST_NAME.template" > "$TARGET"

# ── Load job ──────────────────────────────────────────────────────────────────
launchctl unload "$TARGET" 2>/dev/null || true
launchctl load   "$TARGET"

echo ""
echo "✓ Installed: $TARGET"
echo "  Runs daily at 08:30 (30 min before the LinkedIn poster at 09:00)"
echo ""
echo "Commands:"
echo "  Inspect job:   launchctl list | grep aiprojectcreator"
echo "  Trigger now:   launchctl start com.keertesh.aiprojectcreator"
echo "  Tail log:      tail -f ~/.ai_project_creator/creator.log"
echo "  Dry run:       python3 $REPO_DIR/daily_creator.py --dry-run"
echo "  List topics:   python3 $REPO_DIR/daily_creator.py --list"
echo "  Uninstall:     $0 uninstall"
