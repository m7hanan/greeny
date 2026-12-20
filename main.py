"""Main entry point for Greeny — Real-Time Linux Voice Desktop Assistant."""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import GreenyConfig, configure_qt_plugin_path, detect_qt_platform_plugins, is_wayland_session

configure_qt_plugin_path()


def run_doctor() -> int:
    from agent_engine import GreenyAgentOrchestrator
    from desktop_control import LinuxDesktopController

    cfg = GreenyConfig.load()
    desktop = LinuxDesktopController(cfg)
    agent = GreenyAgentOrchestrator(cfg, desktop)

    print("=== Greeny Voice Desktop Assistant Diagnostics ===")
    session_type = os.environ.get("XDG_SESSION_TYPE", "unknown")
    if is_wayland_session():
        print(f"[WARN] Display Session  : {session_type} (Wayland detected — switch to an X11 session for full cursor/window control)")
    else:
        print(f"[OK] Display Session    : {session_type} (DISPLAY={os.environ.get('DISPLAY', ':0')})")

    try:
        sw, sh = desktop.get_screen_size()
        print(f"[OK] Screen Resolution  : {sw}x{sh}")
    except Exception as exc:
        print(f"[WARN] Screen Check     : {exc}")

    sys_info = desktop.get_system_info()
    print(
        f"[OK] System Telemetry   : CPU {sys_info['cpu_percent']}% | "
        f"RAM {sys_info['ram_percent']}% | Vol {sys_info['volume']} | "
        f"Battery {sys_info['battery_percent']}%"
    )
    print(f"[OK] Qt5 Platform Path  : {detect_qt_platform_plugins() or 'default'}")
    print(f"[OK] Audio Capture      : {'parec (PipeWire/PulseAudio)' if shutil.which('parec') else 'arecord (ALSA)'}")
    try:
        import ctranslate2

        cuda_cnt = ctranslate2.get_cuda_device_count()
        hw = f"NVIDIA CUDA x{cuda_cnt} (int8_float16)" if cuda_cnt > 0 else "CPU-only (int8 — auto uses fast 'base' model)"
        print(f"[OK] Speech Compute     : {hw}")
    except Exception as exc:
        print(f"[WARN] Speech Compute   : {exc}")

    agy_bin = agent._find_agy_binary()
    status_agy = "[OK]" if agy_bin else "[WARN]"
    print(f"{status_agy} Antigravity CLI    : {agy_bin or 'NOT FOUND (run ./setup_antigravity.sh)'} (agent={cfg.custom_agent_name}, model={cfg.model})")
    print(f"[INFO] Streaming STT    : {cfg.stt_engine} (model={cfg.whisper_model}, lang={cfg.whisper_language or 'auto'})")
    print(f"[INFO] Mode             : {'Wake Word (Hey Greeny)' if cfg.wake_word_only else 'Always-Live'} | Predict={cfg.predict_while_speaking}")
    print(f"[INFO] Reply & Voice    : lang={cfg.reply_style} | voice_enabled={cfg.tts_enabled} (mode={cfg.tts_mode})")
    return 0


async def run_cli_mode() -> None:
    from agent_engine import AgentEvent, GreenyAgentOrchestrator
    from desktop_control import LinuxDesktopController
    from execution_controller import ExecutionController
    from screen_watcher import LiveScreenWatcher
    from voice_engine import VoiceEngine

    cfg = GreenyConfig.load()

    def _confirm(title: str, msg: str) -> bool:
        ans = input(f"\n[SAFETY CONFIRM] {title}\n{msg}\nApprove? (y/N): ").strip().lower()
        return ans in ("y", "yes")

    desktop = LinuxDesktopController(cfg, confirm_callback=_confirm)
    actor = ExecutionController(desktop, cfg)
    watcher = LiveScreenWatcher(on_revision_bump=actor.bump_screen_revision)
    watcher.start()
    voice = VoiceEngine(cfg, dynamic_labels_provider=lambda: watcher.get_top_tab_labels(8))
    print("Warming Greeny Voice + Silero VAD...")
    print("Ready:", voice.warmup_models())

    def _on_event(ev: AgentEvent) -> None:
        if ev.kind == "tool":
            print(f"  🖱️  {ev.text}")
        elif ev.kind == "error":
            print(f"  ⚠️  {ev.text}")

    agent = GreenyAgentOrchestrator(cfg, desktop, actor=actor, screen_watcher=watcher, on_event=_on_event)
    await agent.prewarm()
    print("Press ENTER to speak, type command, or 'q' to quit.\n")

    try:
        while True:
            raw = input("🎙 [ENTER=Speak | type | q]> ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                break
            if not raw:
                print("🔴 Listening...")
                audio = voice.record_once_f32()
                if audio is None:
                    continue
                user_text, ms = voice.decode_float32_fast(audio)
                if not user_text:
                    continue
                print(f"🗣️  ({ms:.0f}ms) {user_text}")
            else:
                user_text = raw

            res = await agent.execute_command(user_text=user_text)
            print(f"✦ ({res.elapsed_sec * 1000:.0f}ms): {res.reply_text}\n")
            if res.should_speak and res.reply_text:
                await voice.speak_async(res.reply_text)
    finally:
        watcher.stop()
        await agent.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Greeny — Real-Time Linux Voice Desktop Assistant"
    )
    parser.add_argument("--toggle", action="store_true", help="Launch or toggle live mic if running")
    parser.add_argument("--activate", action="store_true", help="Launch or wake live orb")
    parser.add_argument("--cli", action="store_true", help="Interactive terminal voice loop")
    parser.add_argument("--mcp", action="store_true", help="Run Greeny Linux Desktop MCP server")
    parser.add_argument("--doctor", action="store_true", help="Run system diagnostics")
    parser.add_argument("--say", type=str, default="", help="Test voice reply")
    args = parser.parse_args()

    if args.doctor:
        return run_doctor()
    if args.say:
        from voice_engine import VoiceEngine

        cfg = GreenyConfig.load()
        cfg.tts_enabled = True
        cfg.tts_mode = "always"
        VoiceEngine(cfg).speak(args.say)
        return 0
    if args.mcp:
        import desktop_mcp_server

        desktop_mcp_server.mcp.run(transport="stdio")
        return 0
    if args.cli:
        asyncio.run(run_cli_mode())
        return 0

    from overlay_ui import launch_overlay

    launch_overlay(ipc_mode="toggle" if args.toggle else "activate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
