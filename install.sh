#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "============================================="
echo "  Greeny — Linux Voice Desktop Installer"
echo "============================================="
echo ""

# 0. Display session check
if [ "${XDG_SESSION_TYPE:-}" = "wayland" ]; then
    echo "⚠️  Note: Wayland session detected."
    echo "   Greeny v1.0 currently requires an X11 session for cursor & window automation."
    echo "   (You can still install now, then select 'Ubuntu on Xorg' / 'Plasma (X11)' at login.)"
    echo ""
fi

# 1. Install system dependencies (auto-detect apt / dnf / pacman)
echo "[1/5] Installing Linux system dependencies..."
if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y \
        python3 python3-venv python3-pip python3-pyqt5 python3-tk python3-dev \
        python3-gi gir1.2-atspi-2.0 at-spi2-core \
        ffmpeg xclip pulseaudio-utils alsa-utils libnotify-bin xdg-utils curl
elif command -v dnf >/dev/null 2>&1; then
    sudo dnf install -y \
        python3 python3-pip python3-qt5 python3-tkinter python3-devel \
        python3-gobject at-spi2-core \
        ffmpeg xclip pulseaudio-utils alsa-utils libnotify xdg-utils curl
elif command -v pacman >/dev/null 2>&1; then
    sudo pacman -S --needed --noconfirm \
        python python-pip python-pyqt5 tk \
        python-gobject at-spi2-core \
        ffmpeg xclip libpulse alsa-utils libnotify xdg-utils curl
else
    echo "⚠️  Unsupported package manager. Please install manually:"
    echo "   python3, PyQt5, python3-tk, ffmpeg, xclip, pulseaudio-utils (parec/pactl), at-spi2-core"
fi

# 2. Create Python virtualenv inheriting system PyQt5 & AT-SPI2 bindings
echo "[2/5] Creating Python virtual environment (.venv)..."
if [ ! -d "$PROJECT_DIR/.venv" ]; then
    python3 -m venv --system-site-packages "$PROJECT_DIR/.venv"
fi
"$PROJECT_DIR/.venv/bin/pip" install --upgrade pip wheel
"$PROJECT_DIR/.venv/bin/pip" install -r "$PROJECT_DIR/requirements.txt"

# Optional: Install NVIDIA CUDA 12 runtime libraries automatically if an NVIDIA GPU is present
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "   NVIDIA GPU detected! Installing CUDA 12 cuBLAS/cuDNN runtime libs for fast GPU Whisper..."
    "$PROJECT_DIR/.venv/bin/pip" install nvidia-cublas-cu12 nvidia-cudnn-cu12 || true
else
    echo "   No NVIDIA GPU detected — Greeny will automatically use fast CPU INT8 Whisper ('base')."
fi

# 3. Make scripts executable
chmod +x "$PROJECT_DIR/greeny.sh" "$PROJECT_DIR/setup_antigravity.sh" "$PROJECT_DIR/install_desktop_app.sh"

# 4. Register Antigravity CLI & greeny-desktop MCP server
echo "[3/5] Configuring Antigravity CLI & greeny-desktop MCP server..."
"$PROJECT_DIR/setup_antigravity.sh"

# 5. Install Desktop Icon & Global Shortcut
echo "[4/5] Installing Greeny Desktop icon & global shortcut..."
"$PROJECT_DIR/install_desktop_app.sh"

# 6. Run diagnostics
echo "[5/5] Running Greeny diagnostics..."
"$PROJECT_DIR/greeny.sh" --doctor || true

echo ""
echo "✅ Greeny installation complete!"
echo "   Launch anytime via:"
echo "   • Desktop icon: Greeny"
echo "   • Shortcut:     Ctrl + Alt + Space (on GNOME)"
echo "   • Terminal:     $PROJECT_DIR/greeny.sh"
