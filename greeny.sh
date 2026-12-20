#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DISPLAY="${DISPLAY:-:0}"
export PATH="$HOME/.local/bin:$PATH"
# Enable Linux AT-SPI2 accessibility for browsers & apps launched by Greeny
export ACCESSIBILITY_ENABLED=1

# Prevent OpenCV's bundled Qt plugins from conflicting with system PyQt5 across distros
for qt_dir in \
    "/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms" \
    "/usr/lib/aarch64-linux-gnu/qt5/plugins/platforms" \
    "/usr/lib64/qt5/plugins/platforms" \
    "/usr/lib/qt/plugins/platforms" \
    "/usr/lib/qt5/plugins/platforms"
do
    if [ -d "$qt_dir" ]; then
        export QT_QPA_PLATFORM_PLUGIN_PATH="$qt_dir"
        break
    fi
done

# Auto-detect NVIDIA CUDA 12 cuBLAS & cuDNN shared libs (for GPU Whisper acceleration if present)
CUDA_LIBS=""
for pyver in python3.10 python3.11 python3.12 python3.13; do
    for base in "$PROJECT_DIR/.venv/lib/$pyver/site-packages" "$HOME/.local/lib/$pyver/site-packages"; do
        for sub in "nvidia/cublas/lib" "nvidia/cudnn/lib"; do
            if [ -d "$base/$sub" ]; then
                CUDA_LIBS="${CUDA_LIBS:+$CUDA_LIBS:}$base/$sub"
            fi
        done
    done
done
if [ -n "$CUDA_LIBS" ]; then
    export LD_LIBRARY_PATH="$CUDA_LIBS:${LD_LIBRARY_PATH:-}"
fi

exec "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/main.py" "$@"
