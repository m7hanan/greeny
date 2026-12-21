"""Low-Latency Greeny Agent Orchestrator (Minimal Desktop Agent + Single Actor).

Integrates:
1. Tier 1 (<30ms): `FastCommandRouter` + `SpeculativePredictor` (Predict-While-Speaking) +
   Single-Owner `ExecutionController` (atomic task_id & focus validation).
2. Tier 2: Pre-warmed persistent streaming `agy` CLI (`--agent greeny-desktop`,
   `--model gemini-4-hydrogen-low`) with pruned built-in tool allowlist,
   compact screen element shortlist (max 38 items), and crisp 1920p `view_file` vision.
3. Clean Session Management: unbuffered binary pipe + background stderr drainer + 35s watchdog.
"""

from __future__ import annotations

import asyncio
from collections import deque
import json
import os
import re
import select
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from config import APP_DIR, SCREENSHOT_DIR, GreenyConfig
from desktop_control import LinuxDesktopController
from execution_controller import ExecutionController
from fast_router import FastCommandRouter
from intent_grammar import SpeculativePredictor
from screen_watcher import LIVE_SCREEN_JPG
from voice_engine import should_speak_reply

if TYPE_CHECKING:
    from screen_watcher import LiveScreenWatcher


@dataclass
class AgentEvent:
    kind: str  # "status" | "thought" | "tool" | "token" | "final" | "error"
    text: str
    data: dict[str, Any] | None = None


@dataclass
class CommandResult:
    reply_text: str
    should_speak: bool
    elapsed_sec: float
    used_fast_path: bool = False
    predicted_hit: bool = False
    target_ready_ts: float = 0.0
    control_signal: str = ""  # "" | "stop" | "tts_on" | "tts_off" | "negated" | "ambiguous"
    is_error: bool = False


def _parse_voice_tag(raw_reply: str) -> tuple[str, bool | None]:
    m = re.match(r"^\s*\[(SPEAK|SILENT)\]\s*", raw_reply, flags=re.IGNORECASE)
    if not m:
        return raw_reply.strip(), None
    return raw_reply[m.end() :].strip(), (m.group(1).upper() == "SPEAK")


class PersistentAgySession:
    """Keeps ONE warm persistent streaming `agy` process alive using the minimal `greeny-desktop` agent."""

    MAX_WARM_TURNS = 12  # Recycle warm session cleanly after 12 turns to prevent 25k-token slowdown!

    def __init__(self, agy_bin: str, config: GreenyConfig) -> None:
        self.agy_bin = agy_bin
        self.config = config
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._primed = False
        self._cancelled = False
        self._turn_count = 0
        self._stdout_buf = b""
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self.conversation_id: str | None = None
        self._use_custom_agent = (APP_DIR / ".agents" / "agents" / f"{config.custom_agent_name}.md").exists()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ensure_started(self) -> None:
        with self._lock:
            if self.is_alive():
                return
            self._start_locked()

    def _drain_stderr(self, pipe) -> None:
        """Continuously drain agy stderr so the 64KB OS pipe buffer can NEVER fill up and deadlock agy!"""
        try:
            for raw in iter(pipe.readline, b""):
                line = raw.decode("utf-8", errors="ignore").strip()
                if line:
                    self._stderr_tail.append(line)
        except Exception:
            pass

    def _read_line_locked(self, proc: subprocess.Popen, timeout_sec: float) -> str | None:
        """Unbuffered raw-FD line reader with exact timeout (ZERO TextIOWrapper/select buffering bugs!)."""
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + timeout_sec
        while True:
            if b"\n" in self._stdout_buf:
                raw_line, self._stdout_buf = self._stdout_buf.split(b"\n", 1)
                return raw_line.decode("utf-8", errors="ignore").strip()
            if self._cancelled:
                raise InterruptedError("Turn cancelled by user.")
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"AI stream timed out after {int(timeout_sec)}s (session auto-reset).")
            ready, _, _ = select.select([fd], [], [], min(0.4, rem))
            if not ready:
                if proc.poll() is not None:
                    if self._stdout_buf:
                        rem_txt = self._stdout_buf.decode("utf-8", errors="ignore").strip()
                        self._stdout_buf = b""
                        return rem_txt
                    return None
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._stdout_buf:
                    rem_txt = self._stdout_buf.decode("utf-8", errors="ignore").strip()
                    self._stdout_buf = b""
                    return rem_txt
                return None
            self._stdout_buf += chunk

    def _start_locked(self) -> None:
        self._stop_locked()
        self._cancelled = False
        self._stdout_buf = b""
        self._stderr_tail.clear()
        cmd = [
            self.agy_bin,
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--dangerously-skip-permissions",
            "--add-dir", str(SCREENSHOT_DIR),
        ]
        if self._use_custom_agent and self.config.custom_agent_name:
            cmd.extend(["--agent", self.config.custom_agent_name])
        if self.config.model:
            cmd.extend(["--model", self.config.model])
        # Never pass --effort when --model already encodes a thinking tier (-low/-medium/-high/-xhigh),
        # otherwise agy rejects the combination with 'conflicts with --effort=...'!
        if self.config.effort and not re.search(r"-(low|medium|high|xhigh)$", self.config.model or "", flags=re.IGNORECASE):
            cmd.extend(["--effort", self.config.effort])
        cmd.extend(["-p", ""])

        env = os.environ.copy()
        env["AGY_CLI_NONINTERACTIVE_HEADLESS"] = "true"

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(APP_DIR),
            env=env,
            bufsize=0,
        )
        self._proc = proc
        self._primed = False
        self._turn_count = 0

        if proc.stderr is not None:
            threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True, name="AgyStderrDrain").start()

        got_init = False
        init_deadline = time.monotonic() + 45.0
        while time.monotonic() < init_deadline:
            rem = max(0.5, init_deadline - time.monotonic())
            line = self._read_line_locked(proc, rem)
            if line is None:
                break
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event") == "init":
                cid = ev.get("conversation_id")
                if isinstance(cid, str) and cid:
                    self.conversation_id = cid
                got_init = True
                return

        if not got_init:
            err_msg = " | ".join(list(self._stderr_tail)[-5:])
            self._stop_locked()
            raise RuntimeError(f"Antigravity CLI failed to initialize: {err_msg or 'timeout/EOF before init'}")

    def send_turn(self, prompt: str, on_event: Callable[[AgentEvent], None], idle_timeout_sec: float = 35.0) -> str:
        with self._lock:
            self._cancelled = False
            if not self.is_alive():
                self._start_locked()

            proc = self._proc
            assert proc is not None and proc.stdin is not None and proc.stdout is not None

            payload = (json.dumps({"event": "user", "message": {"content": prompt}}, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._start_locked()
                proc = self._proc
                assert proc is not None and proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(payload)
                proc.stdin.flush()

            self._primed = True
            streamed_chunks: list[str] = []
            final_text = ""
            got_result = False

            try:
                while True:
                    line = self._read_line_locked(proc, idle_timeout_sec)
                    if line is None:
                        break
                    if not line or not line.startswith("{"):
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    ev_kind = str(ev.get("event", "")).lower()

                    if ev_kind == "step_update":
                        su = ev.get("step_update") or {}
                        st = str(su.get("step_type", "")).lower()
                        state = str(su.get("state", "")).upper()

                        if st == "tool" and state == "ACTIVE":
                            tname = su.get("tool_name") or "tool"
                            tinfo = su.get("tool_info") or {}
                            params = tinfo.get("parameters") or {}
                            if tname == "call_mcp_tool" and params.get("ToolName"):
                                mcp_tool = params.get("ToolName")
                                mcp_args = json.dumps(params.get("Arguments") or {}, ensure_ascii=False)
                                if len(mcp_args) > 76:
                                    mcp_args = mcp_args[:73] + "..."
                                on_event(AgentEvent("tool", f"{mcp_tool}({mcp_args})", su))
                            elif tname in ("view_file", "read_file"):
                                on_event(AgentEvent("tool", "👁️ Viewing live 1920p screen", su))
                            else:
                                on_event(AgentEvent("tool", f"{tname}", su))

                        elif st == "agent_response":
                            delta = su.get("text_delta")
                            if isinstance(delta, str) and delta:
                                streamed_chunks.append(delta)
                                on_event(AgentEvent("token", delta))

                    elif ev_kind == "result":
                        got_result = True
                        res = ev.get("result") or {}
                        if str(res.get("status", "")).upper() == "ERROR":
                            err = str(res.get("error") or "Antigravity CLI error")
                            if self._use_custom_agent and "unknown component" in err.lower():
                                self._use_custom_agent = False
                                self._stop_locked()
                            raise RuntimeError(err)
                        resp_txt = res.get("response")
                        if isinstance(resp_txt, str) and resp_txt.strip():
                            final_text = resp_txt.strip()
                        break
            except TimeoutError:
                self._stop_locked()
                raise

            if not got_result:
                if self._cancelled:
                    raise InterruptedError("Turn cancelled by user.")
                err_msg = " | ".join(list(self._stderr_tail)[-5:])
                self._stop_locked()
                raise RuntimeError(f"Antigravity stream ended unexpectedly: {err_msg or 'no result'}")

            self._turn_count += 1
            if self._turn_count >= self.MAX_WARM_TURNS:
                # Recycle cleanly on background thread after returning so next command stays fast (~6k tokens)!
                threading.Thread(target=self.recycle_warm, daemon=True, name="AgyRecycle").start()

            return final_text or "".join(streamed_chunks).strip() or "[SILENT] Done."

    def recycle_warm(self) -> None:
        """Stop bloated >12-turn session and immediately pre-warm a fresh lean session in the background."""
        with self._lock:
            if self._turn_count < self.MAX_WARM_TURNS:
                return
            self._stop_locked()
            try:
                self._start_locked()
            except Exception:
                pass

    def cancel(self) -> None:
        """Retire current stream cleanly on cancel (SIGKILL fallback so self._lock NEVER deadlocks!)."""
        self._cancelled = True
        proc = self._proc
        self._proc = None
        self._primed = False
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=0.35)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _stop_locked(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        self._primed = False

    def close(self) -> None:
        self.cancel()
        if self._lock.acquire(timeout=0.3):
            try:
                self._stop_locked()
            finally:
                self._lock.release()


class GreenyAgentOrchestrator:
    """Coordinates Predict-While-Speaking Reflexes + Single Actor + Minimal Antigravity Agent."""

    def __init__(
        self,
        config: GreenyConfig,
        desktop: LinuxDesktopController,
        actor: ExecutionController | None = None,
        screen_watcher: "LiveScreenWatcher | None" = None,
        predictor: SpeculativePredictor | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> None:
        self.config = config
        self.desktop = desktop
        self.actor = actor or ExecutionController(desktop, config)
        self.screen_watcher = screen_watcher
        self.predictor = predictor or SpeculativePredictor(screen_watcher)
        self.on_event = on_event or (lambda _ev: None)
        self.fast_router = FastCommandRouter(
            desktop=desktop,
            config=config,
            actor=self.actor,
            screen_watcher=screen_watcher,
            predictor=self.predictor,
        )

        self._persistent_cli: PersistentAgySession | None = None
        self._ai_busy = False

    def _emit(self, kind: str, text: str, data: dict[str, Any] | None = None) -> None:
        try:
            self.on_event(AgentEvent(kind=kind, text=text, data=data))
        except Exception:
            pass

    @property
    def is_ai_acting(self) -> bool:
        return self._ai_busy

    def resolve_backend(self) -> str:
        if self._find_agy_binary():
            return "agy_cli"
        return "unconfigured"

    @staticmethod
    def _find_agy_binary() -> str | None:
        found = shutil.which("agy")
        if found:
            return found
        candidate = Path.home() / ".local" / "bin" / "agy"
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
        return None

    async def prewarm(self) -> None:
        agy_bin = self._find_agy_binary()
        if agy_bin:
            if self._persistent_cli is None:
                self._persistent_cli = PersistentAgySession(agy_bin, self.config)
            try:
                await asyncio.to_thread(self._persistent_cli.ensure_started)
            except Exception:
                pass

    def cancel_current(self) -> None:
        self.actor.emergency_stop()
        if self._persistent_cli:
            self._persistent_cli.cancel()

    async def close(self) -> None:
        if self._persistent_cli:
            await asyncio.to_thread(self._persistent_cli.close)
            self._persistent_cli = None

    def try_instant_reflex(
        self,
        user_text: str,
        utterance_id: int = 0,
        task_id: int | None = None,
    ) -> CommandResult | None:
        if not self.config.fast_path_enabled or not user_text:
            return None
        t0 = time.monotonic()
        fast = self.fast_router.try_handle(user_text, utterance_id=utterance_id, task_id=task_id)
        if fast is None:
            return None
        elapsed = time.monotonic() - t0
        speak = should_speak_reply(
            user_text=user_text,
            reply_text=fast.reply_text,
            tts_enabled=self.config.tts_enabled,
            tts_mode=self.config.tts_mode,
            explicit_flag=fast.should_speak,
        )
        self._emit("tool", f"⚡ ({int(elapsed * 1000)}ms) {fast.action_label}")
        self._emit("final", fast.reply_text)
        return CommandResult(
            reply_text=fast.reply_text,
            should_speak=speak,
            elapsed_sec=elapsed,
            used_fast_path=True,
            predicted_hit=fast.predicted_hit,
            target_ready_ts=fast.target_ready_ts,
            control_signal=fast.control_signal,
        )

    async def execute_command(
        self,
        user_text: str,
        utterance_id: int = 0,
        task_id: int | None = None,
    ) -> CommandResult:
        t0 = time.monotonic()
        if task_id is None:
            task_id = self.actor.issue_task_id()

        # Tier 1: Deterministic Grammar + Predict-While-Speaking Reflex
        reflex = await asyncio.to_thread(self.try_instant_reflex, user_text, utterance_id, task_id)
        if reflex is not None:
            return reflex

        agy_bin = self._find_agy_binary()
        if not agy_bin:
            msg = "Antigravity CLI (`agy`) not installed. Run ./setup_antigravity.sh first."
            self._emit("error", msg)
            return CommandResult(reply_text=msg, should_speak=self.config.tts_enabled, elapsed_sec=time.monotonic() - t0, is_error=True)

        self._ai_busy = True
        is_error = False
        try:
            raw_reply, is_error = await self._run_via_minimal_agy(agy_bin, user_text)
        finally:
            self._ai_busy = False
            if self.screen_watcher:
                self.screen_watcher.trigger_immediate_refresh()

        clean_reply, tag_speak = _parse_voice_tag(raw_reply)
        speak = should_speak_reply(
            user_text=user_text,
            reply_text=clean_reply,
            tts_enabled=self.config.tts_enabled,
            tts_mode=self.config.tts_mode,
            explicit_flag=tag_speak,
        )
        self._emit("final", clean_reply)
        return CommandResult(
            reply_text=clean_reply,
            should_speak=speak,
            elapsed_sec=time.monotonic() - t0,
            used_fast_path=False,
            is_error=is_error,
        )

    async def _run_via_minimal_agy(self, agy_bin: str, user_text: str) -> tuple[str, bool]:
        if self._persistent_cli is None:
            self._persistent_cli = PersistentAgySession(agy_bin, self.config)

        self._emit("status", "⚡ Antigravity thinking...")

        # Guarantee live_screen_fast.jpg is <0.45s fresh right as the user finishes speaking (~12ms!)
        if self.screen_watcher:
            await asyncio.to_thread(self.screen_watcher.ensure_fresh_frame, 0.45)
            live_ctx = self.screen_watcher.format_prompt_context(query_hint=user_text, max_items=44) + "\n"
        else:
            active = await asyncio.to_thread(self.desktop.get_active_window_title)
            live_ctx = f"[Active: {active} | Image: {LIVE_SCREEN_JPG}]\n"

        cx, cy = await asyncio.to_thread(self.desktop.get_cursor_position)
        prompt = f"{live_ctx}[Cursor: ({cx},{cy}) | Style: {self.config.reply_style}]\nCommand: {user_text}"

        try:
            reply = await asyncio.to_thread(self._persistent_cli.send_turn, prompt, self.on_event)
            return reply, False
        except InterruptedError:
            return "[SILENT] Stopped.", False
        except Exception as exc:
            msg = f"Antigravity error: {exc}"
            self._emit("error", msg)
            return f"[SPEAK] {msg}", True
