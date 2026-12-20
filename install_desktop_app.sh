#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="$PROJECT_DIR/greeny.sh"
ICON_PATH="$PROJECT_DIR/assets/greeny-icon.svg"
APP_DESKTOP="$HOME/.local/share/applications/greeny.desktop"
DESKTOP_SHORTCUT="$HOME/Desktop/Greeny.desktop"

chmod +x "$LAUNCHER"
mkdir -p "$HOME/.local/share/applications"

cat > "$APP_DESKTOP" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Greeny
GenericName=AI Voice Desktop Assistant
Comment=Real-Time Linux Voice & Cursor Assistant (English, Tamil & Tanglish)
Exec=$LAUNCHER --activate
Icon=$ICON_PATH
Terminal=false
Categories=Utility;Accessibility;Audio;
StartupNotify=false
EOF

chmod +x "$APP_DESKTOP"
if [ -d "$HOME/Desktop" ]; then
    cp "$APP_DESKTOP" "$DESKTOP_SHORTCUT"
    chmod +x "$DESKTOP_SHORTCUT"
    if command -v gio >/dev/null 2>&1; then
        gio set "$DESKTOP_SHORTCUT" metadata::trusted true 2>/dev/null || true
    fi
fi

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
fi

# Register global keyboard shortcut on GNOME (Ctrl+Alt+Space -> Launch / Toggle Greeny)
if command -v gsettings >/dev/null 2>&1 && [[ "${XDG_CURRENT_DESKTOP:-}" == *GNOME* || "${XDG_CURRENT_DESKTOP:-}" == *ubuntu* ]]; then
    SCHEMA="org.gnome.settings-daemon.plugins.media-keys"
    KEY_PATH="/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/greeny/"

    python3 - <<PY
import ast, subprocess
raw = subprocess.check_output(["gsettings", "get", "$SCHEMA", "custom-keybindings"], text=True).strip()
if raw.startswith("@as"):
    items = []
else:
    items = ast.literal_eval(raw)
if "$KEY_PATH" not in items:
    items.append("$KEY_PATH")
subprocess.run(["gsettings", "set", "$SCHEMA", "custom-keybindings", str(items)], check=True)
PY

    ITEM_SCHEMA="org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:$KEY_PATH"
    gsettings set "$ITEM_SCHEMA" name "Greeny Voice Assistant"
    gsettings set "$ITEM_SCHEMA" command "$LAUNCHER --toggle"
    gsettings set "$ITEM_SCHEMA" binding "<Control><Alt>space"
    echo "✅ GNOME Shortcut bound   : Ctrl + Alt + Space -> $LAUNCHER --toggle"
else
    echo "ℹ️  Non-GNOME desktop detected (${XDG_CURRENT_DESKTOP:-unknown})."
    echo "   Bind your preferred shortcut (e.g. Ctrl+Alt+Space) to: $LAUNCHER --toggle"
fi

echo "✅ App menu entry         : $APP_DESKTOP"
[ -f "$DESKTOP_SHORTCUT" ] && echo "✅ Desktop icon installed : $DESKTOP_SHORTCUT"
