"""Deterministic Local Command Router powered by IntentGrammar + Single ExecutionController.

Features:
- Uses `parse_command_grammar()` with negation ("don't click" / "click pannaadha"),
  correction ("illa, Settings"), and dictation separation ("type ...").
- Uses `SpeculativePredictor` pre-resolved targets for <10ms validation + smooth cursor click.
- Detects duplicate identical tab/button candidates and asks user instead of guessing.
- Routes ALL desktop actuation through the single authoritative `ExecutionController`.
"""

from __future__ import annotations

import datetime
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from config import GreenyConfig
from desktop_control import LinuxDesktopController
from execution_controller import ExecutionController
from intent_grammar import ParsedIntent, SpeculativePredictor, parse_command_grammar

if TYPE_CHECKING:
    from screen_watcher import LiveScreenWatcher


@dataclass
class FastResult:
    action_label: str
    reply_text: str
    should_speak: bool = False
    control_signal: str = ""  # "" | "stop" | "tts_on" | "tts_off" | "negated" | "ambiguous"
    predicted_hit: bool = False
    target_ready_ts: float = 0.0


_COMPLEX_INDICATORS = (
    "explain", "read ", "summarize", "write a ", "code ", "script", "fix ",
    "error", "bug", "email", "message anuppu", "send ", "create ", "delete ",
    "install ", "download ", "red ", "blue ", "green ", "icon", "check ",
    "paaru", "பாரு", "enna irukku", "what is on", "yen ", "why ",
    "panni ", "பண்ணி ", "அதுல ", "அதில் ", "athula ", "list ", "லிஸ்ட்",
    "ellam ", "எல்லாம்", "ella ", "folder ", "போல்டர்", "ஃபோல்டர்",
)


class FastCommandRouter:
    """Executes deterministic local commands & predicted live-screen clicks through ExecutionController."""

    def __init__(
        self,
        desktop: LinuxDesktopController,
        config: GreenyConfig,
        actor: ExecutionController | None = None,
        screen_watcher: "LiveScreenWatcher | None" = None,
        predictor: SpeculativePredictor | None = None,
    ) -> None:
        self.desktop = desktop
        self.config = config
        self.actor = actor or ExecutionController(desktop, config)
        self.screen_watcher = screen_watcher
        self.predictor = predictor or SpeculativePredictor(screen_watcher)

    def _msg(self, english: str, tamil: str, tanglish: str) -> str:
        if self.config.reply_style == "tamil":
            return tamil
        if self.config.reply_style == "tanglish":
            return tanglish
        return english

    def _act(self, op: str, args: dict, task_id: int | None = None, expected_window: str | None = None) -> tuple[bool, str]:
        resp = self.actor.execute_action(op, args, task_id=task_id, expected_window=expected_window)
        if resp.get("ok"):
            return True, str(resp.get("result", "OK"))
        return False, str(resp.get("error", "Cancelled"))

    def _ensure_browser_target(self, raw_low: str, task_id: int | None) -> tuple[bool, str]:
        """Protect Antigravity IDE from accidental browser tab hotkeys (Ctrl+W / Ctrl+T / F5).

        If Antigravity is currently focused and the user didn't explicitly mention 'antigravity',
        focus an open Chromium/Chrome/Firefox window FIRST before sending tab shortcuts!
        """
        if "antigravity" in raw_low:
            return True, ""
        active = self.desktop.get_active_window_title().lower()
        if "antigravity" not in active:
            return True, ""
        wins = self.desktop.list_windows()
        browser = next(
            (w for w in wins if any(b in w.title.lower() or b in w.wm_class.lower() for b in ("chromium", "chrome", "firefox"))),
            None,
        )
        if browser:
            self._act("focus_window", {"query": browser.wm_class or browser.title}, task_id)
            time.sleep(0.14)
            return True, browser.title
        return False, "No browser window open (Antigravity tabs protected)."

    def try_handle(
        self,
        raw_text: str,
        utterance_id: int = 0,
        task_id: int | None = None,
    ) -> FastResult | None:
        parsed: ParsedIntent = parse_command_grammar(raw_text)
        if not parsed.effective_text:
            return None

        # 0A. Instant STOP
        if parsed.action == "stop":
            self.predictor.clear()
            return FastResult("STOP", "Stopped.", control_signal="stop")

        # 0B. Negation Safety ("click pannaadha" / "venam") -> DO NOTHING!
        if parsed.negated:
            self.predictor.clear()
            return FastResult("NEGATED (safe ignore)", "Cancelled — no action taken.", control_signal="negated")

        # 0C. Voice Reply Toggle & Reply Language Switch (English / Tamil / Tanglish)
        if parsed.action == "tts_on":
            return FastResult("tts_on", self._msg("Voice reply enabled.", "குரல் பதில் ஆன் செய்யப்பட்டது.", "Voice reply ON pannitten."), should_speak=True, control_signal="tts_on")
        if parsed.action == "tts_off":
            return FastResult("tts_off", self._msg("Voice reply disabled.", "குரல் பதில் ஆஃப் செய்யப்பட்டது.", "Voice reply OFF pannitten."), should_speak=False, control_signal="tts_off")
        if parsed.action == "reply_english":
            return FastResult("reply_english", "Reply language set to English.", should_speak=True, control_signal="reply_english")
        if parsed.action == "reply_tamil":
            return FastResult("reply_tamil", "பதில் மொழி தமிழ் என மாற்றப்பட்டது.", should_speak=True, control_signal="reply_tamil")
        if parsed.action == "reply_tanglish":
            return FastResult("reply_tanglish", "Reply language Tanglish-aa maathitten.", should_speak=True, control_signal="reply_tanglish")
        if parsed.action == "wake_on":
            return FastResult("wake_on", self._msg("Wake word mode ON — say 'Hey Greeny'.", "வேக் வேர்ட் ஆன் — 'Hey Greeny' என்று சொல்லுங்கள்.", "Wake word mode ON — 'Hey Greeny' solli pesunga."), should_speak=True, control_signal="wake_on")
        if parsed.action == "wake_off":
            return FastResult("wake_off", self._msg("Always-live mode ON.", "தொடர் கேட்கும் நிலை ஆன்.", "Always-live mode ON pannitten."), should_speak=True, control_signal="wake_off")

        low = parsed.effective_text.lower().strip(" .,!?…")
        if any(tok in low for tok in _COMPLEX_INDICATORS):
            return None

        # 1. Dictation (strictly isolated — never executed as commands!)
        if parsed.is_dictation and parsed.dictation_text:
            ok, msg = self._act("type_text", {"text": parsed.dictation_text, "press_enter": False}, task_id)
            return FastResult(f"type({parsed.dictation_text[:24]!r})", "Typed." if ok else msg)

        # 2. Volume & Mute (zero cursor motion needed!)
        if parsed.action == "mute":
            self._act("toggle_mute", {}, task_id)
            return FastResult("toggle_mute()", "Mute toggled.")
        if parsed.action == "volume":
            if parsed.direction == "up":
                delta = parsed.number or 15
                self._act("adjust_volume", {"delta_percent": delta}, task_id)
                return FastResult(f"volume(+{delta})", f"Volume +{delta}%.")
            if parsed.direction == "down":
                delta = parsed.number or 15
                self._act("adjust_volume", {"delta_percent": -delta}, task_id)
                return FastResult(f"volume(-{delta})", f"Volume -{delta}%.")
            if parsed.number is not None:
                lvl = max(0, min(parsed.number, 150))
                self._act("set_volume", {"level_percent": lvl}, task_id)
                return FastResult(f"volume({lvl}%)", f"Volume {lvl}%.")

        # 3. Scroll & Cursor Steering
        if parsed.action == "scroll":
            clicks = -7 if parsed.direction == "down" else 7
            self._act("mouse_scroll", {"clicks": clicks}, task_id)
            if self.screen_watcher:
                self.screen_watcher.trigger_immediate_refresh()
            return FastResult(f"scroll({parsed.direction})", f"Scrolled {parsed.direction}.")

        if parsed.action == "steer":
            step = 55 if parsed.fine_step else 155
            if parsed.direction == "center":
                sw, sh = self.desktop.get_screen_size()
                self._act("mouse_move", {"x": sw // 2, "y": sh // 2}, task_id)
                return FastResult("cursor(center)", "Cursor centered.")
            dx, dy = {"left": (-step, 0), "right": (step, 0), "up": (0, -step), "down": (0, step)}[parsed.direction]
            self._act("mouse_nudge", {"dx": dx, "dy": dy}, task_id)
            return FastResult(f"steer({parsed.direction})", f"Cursor {parsed.direction}.")

        # 4. Direct YouTube / Google Search
        if parsed.action == "search" and parsed.search_query:
            self._act("search_web_in_browser", {"query": parsed.search_query, "site": parsed.search_site}, task_id)
            if self.screen_watcher:
                self.screen_watcher.trigger_immediate_refresh()
            return FastResult(f"{parsed.search_site}({parsed.search_query!r})", f"{parsed.search_site.title()}: {parsed.search_query}")

        # 5. Click / Predicted Live-Screen-Share Tab & Button Click!
        if parsed.action in ("click", "double_click", "right_click"):
            btn = "right" if parsed.action == "right_click" else "left"
            clk = 2 if parsed.action == "double_click" else 1

            # Plain click at current cursor
            if not parsed.target and parsed.ordinal is None:
                self._act("mouse_click", {"button": btn, "clicks": clk}, task_id)
                return FastResult(f"{parsed.action}()", "Clicked.")

            # Ordinal tab selection ("second tab click pannu" -> scope to top_tabs!)
            if parsed.ordinal is not None and parsed.zone_hint == "top_tabs" and self.screen_watcher:
                snap = self.screen_watcher.get_snapshot()
                top_tabs = [e for e in snap["elements"] if e.zone == "top_tabs"]
                top_tabs.sort(key=lambda e: e.x)
                idx = parsed.ordinal - 1
                if 0 <= idx < len(top_tabs):
                    el = top_tabs[idx]
                    ok, msg = self._act("mouse_click", {"x": el.x, "y": el.y, "button": btn, "clicks": clk}, task_id)
                    self.screen_watcher.trigger_immediate_refresh()
                    return FastResult(f"tab#{parsed.ordinal}('{el.text[:22]}')", f"Clicked '{el.text[:28]}'." if ok else msg)

            # Named live element click (uses Predict-While-Speaking cached target if valid!)
            if parsed.target:
                rev = self.screen_watcher.revision if self.screen_watcher else 0
                el, cands, ready_ts = self.predictor.consume_for_final(utterance_id, parsed, rev)
                if el is not None:
                    # Check duplicate ambiguity so Greeny never clicks the wrong duplicate tab!
                    if len(cands) >= 2 and cands[0].text.lower() == cands[1].text.lower():
                        opts = " vs ".join(f"{c.text}@({c.x},{c.y})" for c in cands[:2])
                        return FastResult(
                            "AMBIGUOUS_TAB",
                            f"Rendu '{el.text}' irukku ({opts}) — left-ah right-ah sollunga?",
                            should_speak=True,
                            control_signal="ambiguous",
                        )

                    # If user specified another window ("Chrome-la Plugins tab click pannu"), focus it first if needed
                    if parsed.app:
                        active_l = self.desktop.get_active_window_title().lower()
                        if parsed.app not in active_l:
                            self._act("focus_window", {"query": parsed.app}, task_id)
                            time.sleep(0.14)
                            if self.screen_watcher:
                                self.screen_watcher.scan_once(save_image=False)
                                fresh = self.screen_watcher.find_best_element(parsed.target, zone_hint=parsed.zone_hint)
                                if fresh:
                                    el = fresh

                    predicted_hit = ready_ts > 0 and (time.monotonic() - ready_ts) > 0.02
                    ok, msg = self._act("mouse_click", {"x": el.x, "y": el.y, "button": btn, "clicks": clk}, task_id)
                    if self.screen_watcher:
                        self.screen_watcher.trigger_immediate_refresh()
                    tag = "⚡PREDICTED" if predicted_hit else "live_click"
                    return FastResult(
                        f"{tag}('{el.text[:24]}'@{el.x},{el.y})",
                        f"Clicked '{el.text[:30]}'." if ok else msg,
                        predicted_hit=predicted_hit,
                        target_ready_ts=ready_ts,
                    )
            return None  # Visual/icon target not in OCR -> Antigravity Vision!

        # 6. Open / Focus / Close App or Window
        if parsed.action == "open" and parsed.app:
            self._act("open_application", {"app_name": parsed.app}, task_id)
            if self.screen_watcher:
                self.screen_watcher.trigger_immediate_refresh()
            return FastResult(f"open({parsed.app})", f"Opened {parsed.app.title()}.")

        if parsed.action == "focus":
            if parsed.app:
                ok_f, msg_f = self._act("focus_window", {"query": parsed.app}, task_id)
                if ok_f and "No open window matched" in msg_f:
                    # If app isn't open yet ("Go to the Chromium browser"), launch it immediately!
                    self._act("open_application", {"app_name": parsed.app}, task_id)
                    if self.screen_watcher:
                        self.screen_watcher.trigger_immediate_refresh()
                    return FastResult(f"open({parsed.app})", f"Opened {parsed.app.title()}.")
                if self.screen_watcher:
                    self.screen_watcher.trigger_immediate_refresh()
                return FastResult(f"focus({parsed.app})", f"Focused {parsed.app.title()}.")
            if any(w in low for w in ("next", "alt tab", "window")):
                self._act("press_hotkey", {"keys": ["alt", "tab"]}, task_id)
                if self.screen_watcher:
                    self.screen_watcher.trigger_immediate_refresh()
                return FastResult("alt+tab", "Switched window.")

        if parsed.action == "close":
            if "tab" in low or "டேப்" in low:
                ok_b, note_b = self._ensure_browser_target(low, task_id)
                if not ok_b:
                    return FastResult("protected_antigravity", note_b)
                self._act("press_hotkey", {"keys": ["ctrl", "w"]}, task_id)
                if self.screen_watcher:
                    self.screen_watcher.trigger_immediate_refresh()
                return FastResult("ctrl+w", "Closed browser tab.")
            if parsed.app:
                self._act("close_window", {"query": parsed.app}, task_id)
                if self.screen_watcher:
                    self.screen_watcher.trigger_immediate_refresh()
                return FastResult(f"close({parsed.app})", f"Closed {parsed.app.title()}.")
            if any(w in low for w in ("window", "app", "intha", "this", "விண்டோ")):
                if "antigravity" not in low and "antigravity" in self.desktop.get_active_window_title().lower():
                    return FastResult("protected_antigravity", "Antigravity window protected — say 'close Antigravity' to close it.")
                self._act("press_hotkey", {"keys": ["alt", "f4"]}, task_id)
                if self.screen_watcher:
                    self.screen_watcher.trigger_immediate_refresh()
                return FastResult("alt+f4", "Closed window.")

        # 7. Quick Keys, Media Play/Pause, & Shortcuts
        if low in ("enter", "enter press pannu", "enter adi", "என்டர்"):
            self._act("press_key", {"key": "enter"}, task_id)
            return FastResult("enter", "Enter.")
        if low in (
            "pause", "play", "play pause", "pause pannu", "play pannu",
            "stop the song", "stop that song", "pause the song", "pause that song",
            "stop song", "pause song", "stop music", "pause music", "resume song", "resume music",
            "ok stop the song", "okay stop the song", "song stop pannu", "paattu niruthu",
        ):
            self._act("press_key", {"key": "playpause"}, task_id)
            return FastResult("playpause", self._msg("Toggled playback.", "பாடலை நிறுத்தி/தொடங்கி விட்டேன்.", "Play/Pause pannitten."))

        if any(p in low for p in ("new tab", "puthu tab", "புது டேப்")):
            ok_b, note_b = self._ensure_browser_target(low, task_id)
            if not ok_b:
                self._act("open_application", {"app_name": "chromium"}, task_id)
                return FastResult("open(chromium)", "Opened browser.")
            self._act("press_hotkey", {"keys": ["ctrl", "t"]}, task_id)
            return FastResult("ctrl+t", "New browser tab.")

        shortcut_rules: list[tuple[tuple[str, ...], list[str], str]] = [
            (("copy pannu", "copy it", "காப்பி"), ["ctrl", "c"], "Copied."),
            (("paste pannu", "paste it", "பேஸ்ட்"), ["ctrl", "v"], "Pasted."),
            (("undo pannu", "undo"), ["ctrl", "z"], "Undone."),
            (("select all", "ellam select"), ["ctrl", "a"], "Selected all."),
            (("save pannu", "file save"), ["ctrl", "s"], "Saved."),
            (("go back", "back po", "பின்னால் போ"), ["alt", "left"], "Back."),
            (("minimize", "மினிமைஸ்"), ["super", "h"], "Minimized."),
            (("maximize", "full screen", "மேக்ஸிமைஸ்"), ["super", "up"], "Maximized."),
        ]
        for phrases, keys, label in shortcut_rules:
            if any(p in low for p in phrases):
                self._act("press_hotkey", {"keys": keys}, task_id)
                return FastResult("+".join(keys), label)

        if any(w in low for w in ("refresh", "reload", "ரீலோட்")):
            ok_b, _ = self._ensure_browser_target(low, task_id)
            if ok_b:
                self._act("press_key", {"key": "f5"}, task_id)
                return FastResult("f5", "Refreshed.")

        if any(w in low for w in ("screenshot", "ஸ்கிரீன்ஷாட்", "screen capture")):
            info = self.desktop.capture_screen(with_grid=False)
            self.desktop.send_notification("Greeny Screenshot Saved", info["raw_path"])
            return FastResult("screenshot", self._msg("Screenshot saved.", "ஸ்கிரீன்ஷாட் சேமிக்கப்பட்டது.", "Screenshot save pannitten."))

        # 8. Telemetry
        if parsed.action == "telemetry":
            if any(w in low for w in ("time", "மணி", "date", "தேதி")):
                now = datetime.datetime.now()
                t_str, d_str = now.strftime("%I:%M %p"), now.strftime("%A, %d %B")
                return FastResult("clock", self._msg(f"It is {t_str}, {d_str}.", f"நேரம் {t_str}, {d_str}.", f"Time {t_str}, {d_str}."), should_speak=True)
            info = self.desktop.get_system_info()
            batt = info["battery_percent"]
            plug = "charger connected" if info["battery_plugged"] else "on battery"
            return FastResult(
                "system_info",
                self._msg(
                    f"Battery {batt}% ({plug}), RAM {info['ram_percent']}%, CPU {info['cpu_percent']}%.",
                    f"பேட்டரி {batt}%, ரேம் {info['ram_percent']}%, சிபியு {info['cpu_percent']}%.",
                    f"Battery {batt}% ({plug}), RAM {info['ram_percent']}%, CPU {info['cpu_percent']}%.",
                ),
                should_speak=True,
            )

        return None
