<p align="center">
  <img src="assets/greeny-icon.svg" width="96" height="96" alt="Greeny Logo" />
</p>

<h1 align="center">Greeny</h1>

<p align="center">
  <strong>Real-time Linux voice & live-cursor AI desktop assistant powered by Google Antigravity, local Whisper STT, and a minimal luminous orb.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Platform-Linux%20(X11)-34d399.svg" alt="Linux X11" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3b82f6.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Languages-English%20%7C%20Tamil%20%7C%20Tanglish-059669.svg" alt="Languages" />
  <a href="https://lnkd.in/p/gba9muTC"><img src="https://img.shields.io/badge/Demo-Watch%20Video-0a66c2.svg?logo=linkedin" alt="Watch Demo Video" /></a>
</p>

---

**Greeny** lets you control your entire Linux desktop hands-free by voice — gliding your real mouse cursor smoothly across tabs, buttons, terminals, and browsers while seeing your live screen in real time.

## 🎥 Live Demo

[![Watch Greeny Live Demo on LinkedIn](https://img.shields.io/badge/%E2%96%B6%EF%B8%8F%20Watch%20Greeny%20Live%20Demo-LinkedIn%20Video-0a66c2?style=for-the-badge&logo=linkedin)](https://lnkd.in/p/gba9muTC)

👉 **[Watch Greeny controlling a real Linux desktop by voice (Demo Video)](https://lnkd.in/p/gba9muTC)**

## ✨ Highlights

- **🟢 Minimal 52px Luminous Orb:** Floats unobtrusively at top-center, freely draggable anywhere, brightening smoothly with your voice and pulsing while acting — click the orb for a clean dark-glass menu.
- **⚡ Sub-350ms Local Reflexes + Predict-While-Speaking:** Deterministic grammar + Silero VAD + speculative target resolution execute simple actions (`open`, `close tab`, `scroll`, `volume`, `play/pause`, `click <tab>`) locally without waiting for cloud AI.
- **👁️ Always-On Live Screen Engine (v1.1):** 350ms lightweight pixel-diff keeps `1280p` & `1920p` ruled frames fresh (<0.45s old), deep active-window AT-SPI2 indexes toolbar icons/menus, and post-action tools (`perform_gui_actions`, `click_and_check`, `open_url`, `search_web_in_browser`) automatically run local **delta regional OCR + HSV color-swatch detection** + dynamic `wait_for_change` — eliminating extra `wait_seconds` and redundant vision round-trips!
- **🎙️ Auto GPU/CPU Local Speech + Studio-Clean PipeWire Capture:** Uses NVIDIA CUDA `faster-whisper` (`small`, `int8_float16`, ~150ms) when an NVIDIA GPU is detected, automatically falling back to fast CPU `int8` (`base`) on CPU-only laptops — with hardware DC-offset filtering via `parec`.
- **👂 Always-Live OR `"Hey Greeny"` Wake-Word Mode:** Toggle 1-click from the orb menu (or by voice) to require `"Hey Greeny"` in noisy rooms or while watching videos. `"STOP"` always interrupts immediately.
- **🗣️ English Default + Tamil & Tanglish Options:** Speak in English by default (or switch to Tamil + Tanglish), with optional deep neural voice replies in **English**, **Tamil (தமிழ்)**, or **Tanglish** (OFF by default).
- **🐧 Distro & Desktop Agnostic:** Auto-detects `apt` (Ubuntu/Debian/Mint/Pop!_OS), `dnf` (Fedora), and `pacman` (Arch/Manjaro), plus your installed terminal, file manager, browser, settings app, and audio backend (`pactl` / `wpctl` / `amixer`).
- **🛡️ Safety First:** Single-owner `ExecutionController` with monotonic `task_id` cancellation, negation safety (`"don't click"` / `"click pannaadha"`), duplicate-tab disambiguation, and confirmation prompts before destructive shell commands.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    MIC["PipeWire parec + DC Blocker"] --> VAD["CPU Silero VAD (32ms)"]
    VAD --> STT["Whisper GPU/CPU (Streaming Partials + Final)"]
    STT --> GRAM["Intent Grammar & Wake-Word Filter"]
    GRAM -->|"< 30ms Local Reflex"| ACT["Single-Owner ExecutionController"]
    GRAM -->|"Complex / Visual Task"| AGY["Warm Antigravity CLI (greeny-desktop)"]
    SW["Live Screen Watcher (Dirty-Rect OCR + AT-SPI2 + JPEG)"] --> GRAM
    SW --> AGY
    AGY -->|"greeny-desktop MCP"| ACT
    ACT --> X11["Linux X11 Cursor + Halo FX + Windows"]
```

---

## 🚀 Quick Start (1 Command)

### Prerequisites
- **Linux with X11 session** (Ubuntu/Debian, Fedora, Arch, Mint, Pop!_OS — Python 3.10–3.12).
  > **Wayland users:** Greeny v1.0 requires an X11 session (`Ubuntu on Xorg` / `Plasma (X11)` at login) for cursor & window automation. Native Wayland support (`ydotool` + `xdg-desktop-portal`) is on the v1.1 roadmap.
- **Google Antigravity CLI (`agy`)** — installed automatically by `./install.sh` (one-time Google sign-in, zero API key required).
- Working microphone (NVIDIA GPU optional; CPU-only laptops work automatically).

### Install

```bash
git clone https://github.com/m7hanan/greeny.git
cd greeny
./install.sh
```

Then complete the one-time Antigravity sign-in (if not already logged in):

```bash
agy
# Sign in with your Google account, then type /exit
```

### Launch Greeny

- **Desktop Icon:** Double-click **Greeny** on your Desktop or Application Menu
- **Global Shortcut (GNOME):** Press `Ctrl + Alt + Space` to launch or toggle mic
- **Terminal:**
  ```bash
  ./greeny.sh
  ```

---

## 🎙️ Example Voice Commands

| Category | Example Commands |
|---|---|
| **Apps & Web** | `"Open YouTube"` · `"Hey Greeny, open Terminal"` · `"Open Files"` · `"Open Settings"` |
| **Search & Media** | `"Play lofi beats on YouTube"` · `"Search Google for Linux shortcuts"` · `"Stop that song"` · `"Pause"` |
| **Tabs & Cursor** | `"Close tab"` · `"New tab"` · `"Click Plugins tab"` · `"Scroll down"` · `"Cursor left"` |
| **System & Audio** | `"Volume 50"` · `"Volume up"` · `"Mute"` · `"Take screenshot"` · `"What time is it?"` · `"Battery status"` |
| **Safety & Control** | `"STOP"` · `"Don't click"` · `"Wake word on"` · `"Always listen"` |
| **Reply Voice & Language** | `"Voice reply on"` · `"Voice reply off"` · `"Reply in English"` · `"Reply in Tamil"` · `"Reply in Tanglish"` |
| **Tamil / Tanglish** | `"YouTube open pannu"` · `"Tabs close pannu"` · `"டெர்மினல் ஓப்பன் பண்ணு"` · `"நிறுத்து"` |
| **Complex Visual AI** | `"Open Terminal, go to Desktop, and list all files"` · `"Look at my screen and summarize this error"` |

---

## ⚙️ Orb Menu & CLI Commands

Click the glowing **Greeny** orb at top-center to access:
- **Mic ON / Mute** (`Ctrl + Alt + Space`)
- **Wake Word Mode** (`"Hey Greeny"` Only vs Always-Live)
- **Voice Reply** (`OFF` / `Smart` / `Always`)
- **Reply Language** (`English` / `Tamil` / `Tanglish`)
- **Speak In** (`English` / `Tamil + Tanglish` / `Auto`)
- **Type Command...**, **Live Log & Latency (p50/p95)**, **Settings**, **Reset Position**, **Quit**

Useful CLI flags:
```bash
./greeny.sh --doctor      # Check X11, GPU/CPU, audio capture, Qt5, and Antigravity CLI
./greeny.sh --toggle      # Launch or toggle live microphone
./greeny.sh --cli         # Interactive terminal voice mode
./greeny.sh --say "Hello" # Test neural voice output
```

---

## 🧪 Running Tests

```bash
.venv/bin/python -m pytest -v
```

---

## 🗺️ Roadmap

- **v1.1:** Native Wayland support (`ydotool` + `xdg-desktop-portal` / `grim`), pluggable local Ollama & direct Gemini API backends.
- **v1.2:** Browser extension bridge (Chrome/Firefox Tabs API) & custom user macros.

---

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

Released under the [MIT License](LICENSE).
