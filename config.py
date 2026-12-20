"""Configuration & platform auto-detection for Greeny — Linux Voice Desktop Assistant."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path.home() / ".config" / "greeny"
SCREENSHOT_DIR = DATA_DIR / "screenshots"
AUDIO_DIR = DATA_DIR / "audio"
CONFIG_FILE = DATA_DIR / "config.json"

_UID = os.getuid()
IPC_SOCKET_PATH = Path(f"/tmp/greeny-{_UID}.sock")
CURSOR_EVENT_SOCKET = Path(f"/tmp/greeny-cursor-{_UID}.sock")
ACTOR_SOCKET_PATH = f"/tmp/greeny-actor-{_UID}.sock"
LOCK_FILE_PATH = f"/tmp/greeny-{_UID}.lock"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def detect_qt_platform_plugins() -> str | None:
    """Locate system PyQt5 platform plugins across Ubuntu/Debian, Fedora, Arch, and ARM64."""
    candidates = (
        "/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms",
        "/usr/lib/aarch64-linux-gnu/qt5/plugins/platforms",
        "/usr/lib64/qt5/plugins/platforms",
        "/usr/lib/qt/plugins/platforms",
        "/usr/lib/qt5/plugins/platforms",
    )
    for path in candidates:
        if Path(path).is_dir():
            return path
    return None


def configure_qt_plugin_path() -> None:
    """Protect PyQt5 from OpenCV's bundled Qt plugin path override."""
    qt_dir = detect_qt_platform_plugins()
    if qt_dir:
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = qt_dir


def is_wayland_session() -> bool:
    """Return True when the current desktop session is Wayland."""
    return os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"


@dataclass
class GreenyConfig:
    """User-configurable settings for Greeny v1.0."""

    # AI Backend (Google Antigravity CLI)
    backend: Literal["auto", "agy_cli"] = "auto"
    model: str = "gemini-4-hydrogen-low"
    effort: Literal["low", "medium", "high"] = "low"
    custom_agent_name: str = "greeny-desktop"
    gemini_api_key: str = ""

    # Real-Time Streaming, Wake-Word, & Prediction
    always_live: bool = True
    wake_word_only: bool = False          # True = require "Hey Greeny" prefix (STOP always works!)
    fast_path_enabled: bool = True
    predict_while_speaking: bool = True   # Speculatively resolve target on partials before speech ends
    cursor_halo_enabled: bool = True
    sound_chime: bool = True

    # Language Settings (Default: English! Reply Voice supports English, Tamil, & Tanglish)
    language: str = "en-IN"               # "en-IN" (English default) or "ta-IN" (Tamil + Tanglish)
    reply_style: Literal["english", "tamil", "tanglish"] = "english"

    # Streaming Local STT (auto = "small" on NVIDIA CUDA GPU, fast "base" on CPU-only laptops)
    stt_engine: Literal["hybrid_cuda", "whisper_cuda", "google", "auto"] = "hybrid_cuda"
    whisper_model: str = "auto"           # "auto" | "small" | "base" | "tiny"
    whisper_language: str = "en"          # "en" (English default), "ta" (Tamil+Tanglish), or "" (Auto)
    allow_online_stt_fallback: bool = True

    # Silero VAD (CPU ONNX, 512 samples = 32ms/frame) & Adaptive Endpoint Silence
    sample_rate: int = 16000
    vad_threshold: float = 0.50
    fast_silence_ms: int = 220            # Complete short reversible command endpoint (~7 frames)
    ambiguous_silence_ms: int = 620       # Natural pause allowance for multi-word sentences
    partial_interval_ms: int = 260        # Streaming partial decode cadence while speaking
    min_speech_ms: int = 220              # Ignore brief clicks / pops
    max_record_sec: float = 14.0

    # Optional Voice Reply (OFF by default; toggleable ON/OFF in Orb menu or by voice)
    tts_enabled: bool = False
    tts_mode: Literal["off", "smart", "always"] = "off"
    tts_voice_tamil: str = "ta-IN-ValluvarNeural"
    tts_voice_english: str = "en-IN-PrabhatNeural"
    tts_pitch: str = "-8Hz"
    tts_rate: str = "+10%"

    # Minimal 52px Top-Center Luminous Orb Position Persistence (-1 = auto top-center)
    orb_x: int = -1
    orb_y: int = -1

    # Global hotkey
    hotkey: str = "<ctrl>+<alt>+<space>"

    # Safety Guard (confirmation required before destructive shell commands)
    confirm_dangerous_actions: bool = True
    dangerous_patterns: list[str] = field(
        default_factory=lambda: [
            "rm -rf",
            "rm -r",
            "sudo ",
            "mkfs",
            "dd if=",
            "shutdown",
            "reboot",
            "poweroff",
            "halt",
            "chmod -R 777",
            ":(){",
            "mv /",
            "kill -9 1",
            "apt remove",
            "apt purge",
            "dpkg --remove",
            "dnf remove",
            "pacman -R",
        ]
    )

    # Vision Capture
    screenshot_grid: bool = True
    screenshot_max_width: int = 1920

    def save(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls) -> "GreenyConfig":
        if CONFIG_FILE.exists():
            try:
                raw = json.loads(CONFIG_FILE.read_text())
                valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
                filtered = {k: v for k, v in raw.items() if k in valid_keys}
                cfg = cls(**filtered)
            except Exception:
                cfg = cls()
        else:
            cfg = cls()

        if not cfg.gemini_api_key and os.environ.get("GEMINI_API_KEY"):
            cfg.gemini_api_key = os.environ["GEMINI_API_KEY"]
        return cfg
