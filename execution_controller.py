"""Single-Owner Authoritative Desktop Input Execution Controller (Cross-Process Safe).

Enforces core safety & concurrency invariants:
1. ONE process owns all X11 desktop input (`ExecutionController` + UNIX RPC server).
   Both in-process FastRouter and out-of-process MCP tools submit actions here.
2. Monotonic `task_id` + `screen_revision` + `expected_window` validation:
   Checked BEFORE gliding AND RE-CHECKED AFTER gliding right before clicking/typing!
3. Independent Instant STOP (`emergency_stop()`):
   Invalidates all running/queued task IDs immediately, interrupts active cursor glide,
   and releases ONLY keys/buttons that Greeny itself held down.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from typing import Any

from config import ACTOR_SOCKET_PATH, GreenyConfig
from desktop_control import LinuxDesktopController, emit_cursor_fx


class ExecutionController:
    """Single authoritative owner of all mouse, keyboard, and window actuation."""

    def __init__(
        self,
        desktop: LinuxDesktopController,
        config: GreenyConfig | None = None,
    ) -> None:
        self.desktop = desktop
        self.config = config or GreenyConfig.load()

        self._input_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._next_task_id = 1
        self._cancel_watermark = 0  # Any task_id <= watermark is rejected immediately!
        self._screen_revision = 0

        # Track ONLY keys/buttons currently held by Greeny so STOP releases only our inputs
        self._held_buttons: set[str] = set()
        self._held_keys: set[str] = set()

        self._stop_rpc = threading.Event()
        self._rpc_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Task Lifecycle & Revision Management
    # ------------------------------------------------------------------
    def issue_task_id(self) -> int:
        with self._state_lock:
            tid = self._next_task_id
            self._next_task_id += 1
            return tid

    def current_task_id(self) -> int:
        with self._state_lock:
            return self._next_task_id - 1

    def bump_screen_revision(self) -> int:
        with self._state_lock:
            self._screen_revision += 1
            return self._screen_revision

    @property
    def screen_revision(self) -> int:
        with self._state_lock:
            return self._screen_revision

    def is_task_valid(self, task_id: int | None) -> bool:
        if task_id is None:
            return True
        with self._state_lock:
            return task_id > self._cancel_watermark

    def emergency_stop(self) -> int:
        """Immediate independent STOP: cancel all active/queued tasks & release only our held inputs."""
        with self._state_lock:
            self._cancel_watermark = self._next_task_id
            self._next_task_id += 1
            wm = self._cancel_watermark

        # Interrupt any in-flight cursor glide immediately
        self.desktop.request_abort()

        # Release ONLY buttons/keys that Greeny itself held down
        if self._held_buttons or self._held_keys:
            try:
                pag = self.desktop._get_pyautogui()
                for btn in list(self._held_buttons):
                    try:
                        pag.mouseUp(button=btn)
                    except Exception:
                        pass
                self._held_buttons.clear()
                for key in list(self._held_keys):
                    try:
                        pag.keyUp(key)
                    except Exception:
                        pass
                self._held_keys.clear()
            except Exception:
                pass
        return wm

    def _validate_before_input(
        self,
        task_id: int | None,
        expected_window: str | None = None,
        expected_revision: int | None = None,
    ) -> str | None:
        """Return rejection reason if stale/cancelled/wrong-focus, else None."""
        if not self.is_task_valid(task_id):
            return "CANCELLED: Task invalidated by STOP or newer command."
        if expected_revision is not None and self.screen_revision != expected_revision:
            return f"STALE_REVISION: Screen changed ({expected_revision} -> {self.screen_revision}); re-resolve required."
        if expected_window:
            active = self.desktop.get_active_window_title().lower()
            if expected_window.lower() not in active:
                return f"FOCUS_CHANGED: Expected '{expected_window}', active window is '{active}'."
        return None

    # ------------------------------------------------------------------
    # Serialized Safe Desktop Actuation (Single Lock + Post-Glide Revalidation)
    # ------------------------------------------------------------------
    def execute_action(
        self,
        op: str,
        args: dict[str, Any] | None = None,
        task_id: int | None = None,
        expected_window: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Execute a single desktop operation atomically through the single owner lock."""
        args = args or {}
        if task_id is None:
            task_id = self.issue_task_id()

        err = self._validate_before_input(task_id, expected_window, expected_revision)
        if err:
            return {"ok": False, "error": err}

        with self._input_lock:
            err = self._validate_before_input(task_id, expected_window, expected_revision)
            if err:
                return {"ok": False, "error": err}

            self.desktop.clear_abort()
            try:
                result = self._dispatch_locked(op, args, task_id, expected_window)
                return {"ok": True, "result": result, "task_id": task_id}
            except InterruptedError:
                return {"ok": False, "error": "CANCELLED: Interrupted mid-action by STOP."}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

    def _dispatch_locked(
        self,
        op: str,
        args: dict[str, Any],
        task_id: int,
        expected_window: str | None,
    ) -> Any:
        d = self.desktop
        op_l = op.lower().strip()

        if op_l == "mouse_move":
            return d.mouse_move(int(args["x"]), int(args["y"]), duration=args.get("duration"))

        if op_l == "mouse_nudge":
            return d.mouse_nudge(int(args["dx"]), int(args["dy"]))

        if op_l == "mouse_click":
            x = args.get("x")
            y = args.get("y")
            button = str(args.get("button", "left"))
            clicks = int(args.get("clicks", 1))
            if x is not None and y is not None:
                # 1. Fast smooth glide (60-120ms)
                tx, ty = d._smooth_glide(int(x), int(y), label=f"{button} click")
                # 2. RE-VALIDATE right after glide and right before clicking!
                post_err = self._validate_before_input(task_id, expected_window=expected_window)
                if post_err:
                    raise InterruptedError(post_err)
                emit_cursor_fx("click", tx, ty, f"{button} {clicks}x")
                pag = d._get_pyautogui()
                self._held_buttons.add(button)
                try:
                    pag.click(x=tx, y=ty, clicks=clicks, interval=0.05, button=button)
                finally:
                    self._held_buttons.discard(button)
                return f"Glided and clicked {button} {clicks}x at ({tx}, {ty})."
            return d.mouse_click(button=button, clicks=clicks)

        if op_l == "click_and_type":
            tx, ty = d._smooth_glide(int(args["x"]), int(args["y"]), label="type")
            post_err = self._validate_before_input(task_id, expected_window=expected_window)
            if post_err:
                raise InterruptedError(post_err)
            emit_cursor_fx("click", tx, ty, "type")
            pag = d._get_pyautogui()
            pag.click(x=tx, y=ty)
            time.sleep(0.05)
            if args.get("clear_first"):
                pag.hotkey("ctrl", "a")
                time.sleep(0.03)
                pag.press("backspace")
                time.sleep(0.03)
            return d.type_text(str(args["text"]), press_enter=bool(args.get("press_enter", True)))

        if op_l == "mouse_drag":
            btn = str(args.get("button", "left"))
            self._held_buttons.add(btn)
            try:
                return d.mouse_drag(
                    int(args["start_x"]),
                    int(args["start_y"]),
                    int(args["end_x"]),
                    int(args["end_y"]),
                    button=btn,
                )
            finally:
                self._held_buttons.discard(btn)

        if op_l == "mouse_scroll":
            return d.mouse_scroll(int(args["clicks"]), x=args.get("x"), y=args.get("y"))

        if op_l == "type_text":
            return d.type_text(str(args["text"]), press_enter=bool(args.get("press_enter", False)))

        if op_l == "press_key":
            return d.press_key(str(args["key"]), presses=int(args.get("presses", 1)))

        if op_l == "press_hotkey":
            return d.press_hotkey(list(args["keys"]))

        if op_l == "perform_gui_actions":
            logs: list[str] = []
            for step in list(args.get("actions", []))[:12]:
                post_err = self._validate_before_input(task_id, expected_window=expected_window)
                if post_err:
                    raise InterruptedError(post_err)
                sop = str(step.get("op", "")).lower().strip()
                if sop == "click":
                    logs.append(str(self._dispatch_locked("mouse_click", step, task_id, expected_window)))
                elif sop == "double_click":
                    logs.append(str(self._dispatch_locked("mouse_click", {**step, "clicks": 2}, task_id, expected_window)))
                elif sop == "right_click":
                    logs.append(str(self._dispatch_locked("mouse_click", {**step, "button": "right"}, task_id, expected_window)))
                elif sop == "move":
                    logs.append(str(self._dispatch_locked("mouse_move", step, task_id, expected_window)))
                elif sop == "drag":
                    norm_drag = {
                        "start_x": step.get("start_x", step.get("from_x", step.get("x1"))),
                        "start_y": step.get("start_y", step.get("from_y", step.get("y1"))),
                        "end_x": step.get("end_x", step.get("to_x", step.get("x2"))),
                        "end_y": step.get("end_y", step.get("to_y", step.get("y2"))),
                        "button": step.get("button", "left"),
                    }
                    logs.append(str(self._dispatch_locked("mouse_drag", norm_drag, task_id, expected_window)))
                elif sop == "scroll":
                    logs.append(str(self._dispatch_locked("mouse_scroll", step, task_id, expected_window)))
                elif sop == "type":
                    logs.append(str(self._dispatch_locked("type_text", {"text": step.get("text", ""), "press_enter": step.get("enter", False)}, task_id, expected_window)))
                elif sop == "key":
                    logs.append(str(self._dispatch_locked("press_key", step, task_id, expected_window)))
                elif sop == "hotkey":
                    logs.append(str(self._dispatch_locked("press_hotkey", step, task_id, expected_window)))
                elif sop == "wait":
                    logs.append(d.wait_seconds(float(step.get("sec", 0.4))))
                elif sop == "wait_for_change":
                    logs.append(d.wait_for_screen_change(timeout=float(step.get("timeout", 3.0))))
            return " | ".join(logs)

        if op_l == "wait_for_screen_change":
            return d.wait_for_screen_change(timeout=float(args.get("timeout", 3.0)), settle_sec=float(args.get("settle_sec", 0.25)))

        if op_l == "open_application":
            return d.open_application(str(args["app_name"]))
        if op_l == "open_url":
            return d.open_url(str(args["url"]))
        if op_l == "search_web_in_browser":
            return d.search_web_in_browser(str(args["query"]), site=str(args.get("site", "google")))
        if op_l == "focus_window":
            return d.focus_window(str(args["query"]))
        if op_l == "close_window":
            return d.close_window(str(args["query"]))
        if op_l == "set_volume":
            return d.set_volume(int(args["level_percent"]))
        if op_l == "adjust_volume":
            return d.adjust_volume(int(args["delta_percent"]))
        if op_l == "toggle_mute":
            return d.toggle_mute()
        if op_l == "run_shell_command":
            return d.run_shell_command(str(args["command"]), timeout=int(args.get("timeout", 30)))

        raise ValueError(f"Unknown execution op: {op}")

    # ------------------------------------------------------------------
    # Cross-Process UNIX Socket RPC Server (used by MCP subprocess)
    # ------------------------------------------------------------------
    def start_rpc_server(self) -> None:
        if self._rpc_thread and self._rpc_thread.is_alive():
            return
        self._stop_rpc.clear()

        def _serve():
            if os.path.exists(ACTOR_SOCKET_PATH):
                try:
                    os.unlink(ACTOR_SOCKET_PATH)
                except Exception:
                    pass
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv.bind(ACTOR_SOCKET_PATH)
                srv.listen(8)
                srv.settimeout(0.4)
                while not self._stop_rpc.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
                    except Exception:
                        break
                    threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()
            finally:
                srv.close()
                try:
                    os.unlink(ACTOR_SOCKET_PATH)
                except Exception:
                    pass

        self._rpc_thread = threading.Thread(target=_serve, daemon=True, name="ActorRPCServer")
        self._rpc_thread.start()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(15.0)
            chunks: list[bytes] = []
            while True:
                data = conn.recv(65536)
                if not data:
                    break
                chunks.append(data)
                if b"\n" in data:
                    break
            raw = b"".join(chunks).decode("utf-8", errors="ignore").strip()
            if not raw:
                return
            req = json.loads(raw)
            if req.get("op") == "__STOP__":
                wm = self.emergency_stop()
                resp = {"ok": True, "watermark": wm}
            else:
                resp = self.execute_action(
                    op=str(req.get("op", "")),
                    args=req.get("args") or {},
                    task_id=req.get("task_id"),
                    expected_window=req.get("expected_window"),
                    expected_revision=req.get("expected_revision"),
                )
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
        except Exception as exc:
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
            except Exception:
                pass
        finally:
            conn.close()

    def stop_rpc_server(self) -> None:
        self._stop_rpc.set()


def rpc_execute_on_actor(
    op: str,
    args: dict[str, Any] | None = None,
    task_id: int | None = None,
    expected_window: str | None = None,
    expected_revision: int | None = None,
    timeout: float = 20.0,
) -> dict[str, Any] | None:
    """Client helper used by desktop_mcp_server.py to route all actions through the single owner process.

    Returns None if the main Greeny actor daemon isn't running (allowing standalone MCP fallback).
    """
    if not os.path.exists(ACTOR_SOCKET_PATH):
        return None
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(ACTOR_SOCKET_PATH)
        payload = json.dumps(
            {
                "op": op,
                "args": args or {},
                "task_id": task_id,
                "expected_window": expected_window,
                "expected_revision": expected_revision,
            },
            ensure_ascii=False,
        ) + "\n"
        s.sendall(payload.encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            data = s.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
        return json.loads(b"".join(chunks).decode("utf-8", errors="ignore").strip())
    except Exception:
        return None
    finally:
        s.close()
