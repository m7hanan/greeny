#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"
MCP_SCRIPT="$PROJECT_DIR/desktop_mcp_server.py"
CUR_DISPLAY="${DISPLAY:-:0}"

echo "=== Greeny — Antigravity Setup ==="

# 1. Install official Antigravity CLI (`agy`) if not already present
if ! command -v agy >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/agy" ]; then
    echo "[1/3] Installing official Google Antigravity CLI (agy)..."
    curl -fsSL https://antigravity.google/cli/install.sh | bash
    export PATH="$HOME/.local/bin:$PATH"
else
    echo "[1/3] Antigravity CLI (agy) already installed."
fi

# 2. Register greeny-desktop MCP server in BOTH Antigravity CLI (`agy mcp add`) and Antigravity App
echo "[2/3] Registering greeny-desktop MCP server with Antigravity (DISPLAY=$CUR_DISPLAY)..."
AGY_BIN="$(command -v agy || echo "$HOME/.local/bin/agy")"
if [ -x "$AGY_BIN" ]; then
    "$AGY_BIN" mcp remove greeny-desktop >/dev/null 2>&1 || true
    "$AGY_BIN" mcp add --env "DISPLAY=$CUR_DISPLAY" greeny-desktop "$PYTHON_BIN" "$MCP_SCRIPT" || true
fi

"$PYTHON_BIN" - <<PY
import json
from pathlib import Path

mcp_entry = {
    "command": "$PYTHON_BIN",
    "args": ["$MCP_SCRIPT"],
    "env": {"DISPLAY": "$CUR_DISPLAY"},
}

app_cfg_path = Path.home() / ".gemini" / "antigravity" / "mcp_config.json"
app_cfg_path.parent.mkdir(parents=True, exist_ok=True)
app_cfg = json.loads(app_cfg_path.read_text()) if app_cfg_path.exists() else {}
servers = app_cfg.setdefault("mcpServers", {})
servers["greeny-desktop"] = mcp_entry
app_cfg_path.write_text(json.dumps(app_cfg, indent=2))
print("  Updated:", app_cfg_path)
PY

echo ""
echo "[3/3] Setup complete!"
echo ""
echo "If you haven't signed in to Antigravity CLI yet (one-time login, zero API key needed):"
echo "  1. Run:  agy"
echo "  2. Sign in with your Google account, then exit with /exit"
echo "  3. Launch Greeny:  $PROJECT_DIR/greeny.sh"
