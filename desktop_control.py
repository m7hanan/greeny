"""Full Linux X11 desktop automation with smooth Greeny cursor glide, multi-DE support, and fast vision."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mss
import psutil
from PIL import Image, ImageDraw, ImageFont

from config import CURSOR_EVENT_SOCKET, SCREENSHOT_DIR, GreenyConfig

if not os.environ.get("DISPLAY"):
    os.environ["DISPLAY"] = ":0"


def emit_cursor_fx(event_type: str, x: int, y: int, label: str = "") -> None:
    """Send a non-blocking UDP/UNIX datagram to the live Greeny Cursor Halo overlay (<0.2ms)."""
    sock_path = str(CURSOR_EVENT_SOCKET)
    if not os.path.exists(sock_path):
        return
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.setblocking(False)
        payload = json.dumps({"t": event_type, "x": int(x), "y": int(y), "l": label[:40]}).encode("utf-8")
        s.sendto(payload, sock_path)
        s.close()
    except Exception:
        pass


@dataclass
class WindowInfo:
    window_id: int
    title: str
    wm_class: str
    x: int
    y: int
    width: int
    height: int
    is_active: bool = False


class LinuxDesktopController:
    """Controls mouse (smooth Greeny glide + live halo FX), keyboard, fast JPEG vision, windows, and system state."""

    APP_ALIASES: dict[str, tuple[str, str]] = {
        "chrome": ("browser", "chrome"),
        "google chrome": ("browser", "chrome"),
        "chromium": ("browser", "chromium"),
        "chromium browser": ("browser", "chromium"),
        "browser": ("browser", "default"),
        "firefox": ("cmd", "ACCESSIBILITY_ENABLED=1 firefox"),
        "terminal": ("auto", "terminal"),
        "console": ("auto", "terminal"),
        "files": ("auto", "files"),
        "file manager": ("auto", "files"),
        "folder": ("auto", "files"),
        "settings": ("auto", "settings"),
        "calculator": ("auto", "calculator"),
        "calc": ("auto", "calculator"),
        "text editor": ("auto", "text_editor"),
        "notepad": ("auto", "text_editor"),
        "vscode": ("cmd", "ACCESSIBILITY_ENABLED=1 code --force-renderer-accessibility"),
        "vs code": ("cmd", "ACCESSIBILITY_ENABLED=1 code --force-renderer-accessibility"),
        "code": ("cmd", "ACCESSIBILITY_ENABLED=1 code --force-renderer-accessibility"),
        "antigravity": ("cmd", "ACCESSIBILITY_ENABLED=1 antigravity"),
        "spotify": ("cmd", "spotify"),
        "vlc": ("cmd", "vlc"),
        "libreoffice": ("cmd", "libreoffice"),
        "libreoffice draw": ("cmd", "libreoffice --draw"),
        "libreoffice --draw": ("cmd", "libreoffice --draw"),
        "draw": ("cmd", "libreoffice --draw"),
        "drawing": ("cmd", "libreoffice --draw"),
        "writer": ("cmd", "libreoffice --writer"),
        "impress": ("cmd", "libreoffice --impress"),
        "youtube": ("url", "https://www.youtube.com"),
        "gmail": ("url", "https://mail.google.com"),
        "whatsapp": ("url", "https://web.whatsapp.com"),
        "chatgpt": ("url", "https://chatgpt.com"),
        "github": ("url", "https://github.com"),
        "google": ("url", "https://www.google.com"),
        "maps": ("url", "https://maps.google.com"),
        "calendar": ("url", "https://calendar.google.com"),
        "drive": ("url", "https://drive.google.com"),
    }

    _AUTO_APP_CANDIDATES: dict[str, tuple[str, ...]] = {
        "terminal": (
            "gnome-terminal", "konsole", "xfce4-terminal", "mate-terminal",
            "tilix", "alacritty", "kitty", "terminator", "x-terminal-emulator", "xterm",
        ),
        "files": ("nautilus", "dolphin", "thunar", "nemo", "pcmanfm", "caja"),
        "settings": (
            "gnome-control-center", "systemsettings", "systemsettings5",
            "xfce4-settings-manager", "cinnamon-settings",
        ),
        "calculator": ("gnome-calculator", "kcalc", "galculator", "mate-calc", "xcalc"),
        "text_editor": ("gnome-text-editor", "gedit", "kate", "mousepad", "xed", "pluma", "leafpad"),
    }

    def __init__(
        self,
        config: GreenyConfig | None = None,
        confirm_callback: Callable[[str, str], bool] | None = None,
        overlay_visibility_callback: Callable[[bool], None] | None = None,
    ) -> None:
        self.config = config or GreenyConfig.load()
        self.confirm_callback = confirm_callback
        self.overlay_visibility_callback = overlay_visibility_callback
        self._pyautogui = None
        self._abort_flag = False
        self._font_cache = None

    def request_abort(self) -> None:
        self._abort_flag = True

    def clear_abort(self) -> None:
        self._abort_flag = False

    def _check_abort(self) -> None:
        if self._abort_flag:
            raise InterruptedError("Action cancelled by user (STOP).")

    def _get_pyautogui(self):
        if self._pyautogui is None:
            prev_qt = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
            import pyautogui

            # OpenCV (imported by pyscreeze inside pyautogui) overwrites QT_QPA_PLATFORM_PLUGIN_PATH!
            if prev_qt is not None:
                os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = prev_qt
            elif "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
                os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.03
            self._pyautogui = pyautogui
        return self._pyautogui

    def _get_font(self):
        if self._font_cache is None:
            try:
                self._font_cache = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12
                )
            except Exception:
                self._font_cache = ImageFont.load_default()
        return self._font_cache

    def get_screen_size(self) -> tuple[int, int]:
        with mss.MSS() as sct:
            mon = sct.monitors[1]
            return int(mon["width"]), int(mon["height"])

    def get_cursor_position(self) -> tuple[int, int]:
        pag = self._get_pyautogui()
        pos = pag.position()
        return int(pos.x), int(pos.y)

    # ------------------------------------------------------------------
    # Fast Vision Capture (Annotated Coordinate Grid JPEG)
    # ------------------------------------------------------------------
    def capture_screen(
        self,
        with_grid: bool | None = None,
        hide_overlay: bool = False,
        region: tuple[int, int, int, int] | None = None,
        include_base64: bool = False,
    ) -> dict[str, Any]:
        """Capture Linux X11 screen quickly as annotated JPEG with exact real-pixel coordinate grid."""
        self._check_abort()
        draw_grid = self.config.screenshot_grid if with_grid is None else with_grid

        if hide_overlay and self.overlay_visibility_callback:
            self.overlay_visibility_callback(False)
            time.sleep(0.06)

        try:
            with mss.MSS() as sct:
                mon = sct.monitors[1]
                screen_w, screen_h = int(mon["width"]), int(mon["height"])
                if region:
                    rx, ry, rw, rh = region
                    left = max(0, int(rx))
                    top = max(0, int(ry))
                    grab_rect = {
                        "left": left,
                        "top": top,
                        "width": max(50, min(int(rw), screen_w - left)),
                        "height": max(50, min(int(rh), screen_h - top)),
                    }
                    origin_x, origin_y = grab_rect["left"], grab_rect["top"]
                else:
                    grab_rect = mon
                    origin_x, origin_y = 0, 0

                shot = sct.grab(grab_rect)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        finally:
            if hide_overlay and self.overlay_visibility_callback:
                self.overlay_visibility_callback(True)

        from screen_watcher import LIVE_SCREEN_JPG, draw_non_blocking_ruler

        ts = int(time.time() * 1000)
        annotated_path = SCREENSHOT_DIR / f"screen_{ts}.jpg"
        self._prune_old_screenshots(keep=14)

        cur_x, cur_y = self.get_cursor_position()

        # Keep FULL crisp 1920x1080 resolution with non-blocking outer ruler in 6.5ms JPEG q85!
        if draw_grid and not region:
            vis_img = draw_non_blocking_ruler(img, cur_x, cur_y)
        elif draw_grid and region:
            vis_img = self._annotate_screenshot(
                img,
                origin_x=origin_x,
                origin_y=origin_y,
                orig_w=img.size[0],
                orig_h=img.size[1],
                scale=1.0,
                cursor_x=cur_x,
                cursor_y=cur_y,
            )
        else:
            vis_img = img

        buf = io.BytesIO()
        vis_img.save(buf, format="JPEG", quality=85)
        jpg_bytes = buf.getvalue()
        annotated_path.write_bytes(jpg_bytes)

        if not region:
            tmp_live = SCREENSHOT_DIR / ".live_screen_cap_tmp.jpg"
            tmp_live.write_bytes(jpg_bytes)
            tmp_live.replace(LIVE_SCREEN_JPG)

        windows = self.list_windows()
        active_win = next((w.title for w in windows if w.is_active), "Unknown")

        result: dict[str, Any] = {
            "image_path": str(LIVE_SCREEN_JPG if not region else annotated_path),
            "raw_path": str(annotated_path),
            "screen_width": screen_w,
            "screen_height": screen_h,
            "cursor_x": cur_x,
            "cursor_y": cur_y,
            "active_window": active_win,
            "open_windows": [
                {"title": w.title[:48], "app": w.wm_class, "active": w.is_active}
                for w in windows[:10]
            ],
            "note": (
                f"Crisp full-res {screen_w}x{screen_h} JPEG saved to {LIVE_SCREEN_JPG if not region else annotated_path}. "
                f"Use view_file on this path to visually inspect icons, tabs, and colors! "
                f"Outer 28px cyan ruler numbers are exact screen pixel coordinates (0..{screen_w} x 0..{screen_h})."
            ),
        }
        if include_base64:
            result["image_base64"] = base64.b64encode(jpg_bytes).decode("ascii")
            result["mime_type"] = "image/jpeg"
        return result

    def capture_fast_inline_jpeg(
        self,
        region: tuple[int, int, int, int] | None = None,
        max_width: int = 1280,
        quality: int = 78,
    ) -> dict[str, Any]:
        """Ultra-fast (~45ms, ~55KB) 1280p JPEG with exact real-screen coordinate ruler for inline MCP Vision!"""
        self._check_abort()
        with mss.MSS() as sct:
            mon = sct.monitors[1]
            screen_w, screen_h = int(mon["width"]), int(mon["height"])
            if region:
                rx, ry, rw, rh = region
                left = max(0, int(rx))
                top = max(0, int(ry))
                grab_rect = {
                    "left": left,
                    "top": top,
                    "width": max(50, min(int(rw), screen_w - left)),
                    "height": max(50, min(int(rh), screen_h - top)),
                }
                origin_x, origin_y = grab_rect["left"], grab_rect["top"]
            else:
                grab_rect = mon
                origin_x, origin_y = 0, 0
            shot = sct.grab(grab_rect)
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

        from screen_watcher import LIVE_SCREEN_FAST_JPG, draw_non_blocking_ruler

        cur_x, cur_y = self.get_cursor_position()
        if region:
            vis = self._annotate_screenshot(
                img,
                origin_x=origin_x,
                origin_y=origin_y,
                orig_w=img.size[0],
                orig_h=img.size[1],
                scale=1.0,
                cursor_x=cur_x,
                cursor_y=cur_y,
            )
        else:
            if screen_w > max_width:
                fh = max(1, int(round(screen_h * (max_width / float(screen_w)))))
                small = img.resize((max_width, fh), Image.Resampling.BILINEAR)
            else:
                small = img
            vis = draw_non_blocking_ruler(small, cur_x, cur_y, real_w=screen_w, real_h=screen_h)

        buf = io.BytesIO()
        vis.save(buf, format="JPEG", quality=quality)
        jpg_bytes = buf.getvalue()
        if not region:
            tmp = SCREENSHOT_DIR / ".live_screen_fast_cap_tmp.jpg"
            tmp.write_bytes(jpg_bytes)
            tmp.replace(LIVE_SCREEN_FAST_JPG)

        active_win = self.get_active_window_title() or "Unknown"
        return {
            "image_base64": base64.b64encode(jpg_bytes).decode("ascii"),
            "mime_type": "image/jpeg",
            "image_path": str(LIVE_SCREEN_FAST_JPG),
            "screen_width": screen_w,
            "screen_height": screen_h,
            "cursor_x": cur_x,
            "cursor_y": cur_y,
            "active_window": active_win,
        }

    def grab_thumb(self):
        """Capture a 160x90 int16 RGB thumbnail for instant delta detection (~4ms)."""
        import numpy as np

        with mss.MSS() as sct:
            mon = sct.monitors[1]
            s = sct.grab(mon)
            img = Image.frombytes("RGB", s.size, s.bgra, "raw", "BGRX")
        return np.array(img.resize((160, 90), Image.Resampling.NEAREST), dtype=np.int16), int(mon["width"]), int(mon["height"])

    @staticmethod
    def detect_vivid_colors_in_region(
        img: Image.Image,
        region: tuple[int, int, int, int],
    ) -> list[str]:
        """Detect vivid color swatch centers (green, red, blue, yellow, etc.) in a changed popup/palette (~10ms)."""
        import numpy as np

        x1, y1, x2, y2 = region
        crop = img.crop((x1, y1, x2, y2))
        cw, ch = crop.size
        if cw < 24 or ch < 24:
            return []
        # Downsample crop slightly for <10ms vectorized HSV analysis
        scale = max(1.0, max(cw, ch) / 220.0)
        sw = max(1, int(cw / scale))
        sh = max(1, int(ch / scale))
        hsv = np.array(crop.resize((sw, sh), Image.Resampling.NEAREST).convert("HSV"), dtype=np.uint8)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Pillow HSV uses H in [0..255] (0=red, 42=yellow, 85=green, 128=cyan, 170=blue, 213=magenta)
        vivid = (s_ch >= 110) & (v_ch >= 75)
        ranges = [
            ("red", ((h_ch <= 10) | (h_ch >= 242)) & vivid),
            ("orange", (h_ch >= 11) & (h_ch <= 28) & vivid),
            ("yellow", (h_ch >= 29) & (h_ch <= 50) & vivid),
            ("green", (h_ch >= 55) & (h_ch <= 110) & vivid),
            ("cyan", (h_ch >= 111) & (h_ch <= 145) & vivid),
            ("blue", (h_ch >= 146) & (h_ch <= 188) & vivid),
            ("purple", (h_ch >= 189) & (h_ch <= 228) & vivid),
            ("pink", (h_ch >= 229) & (h_ch <= 241) & vivid),
        ]
        found: list[str] = []
        min_px = max(12, int((sw * sh) * 0.004))
        for cname, mask in ranges:
            ys, xs = np.where(mask)
            if len(xs) >= min_px:
                # Pick median pixel to stay dead-center inside the swatch cluster
                cx = int(x1 + float(np.median(xs)) * scale)
                cy = int(y1 + float(np.median(ys)) * scale)
                found.append(f"{cname}@({cx},{cy})")
        return found

    @staticmethod
    def detect_canvas_visual_objects(img: Image.Image) -> list[str]:
        """Continuously detect prominent colored shapes/objects (circles, boxes, blobs) in workspace (~10ms CPU)."""
        try:
            import cv2
            import numpy as np
        except Exception:
            return []

        sw, sh = img.size
        # Focus on main workspace canvas (exclude top menu/tabs and outer narrow toolbars)
        x0, y0 = int(sw * 0.12), int(sh * 0.14)
        x1, y1 = int(sw * 0.82), int(sh * 0.92)
        crop = img.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        if cw < 64 or ch < 64:
            return []

        scale = max(1.0, cw / 320.0)
        dw, dh = max(1, int(cw / scale)), max(1, int(ch / scale))
        small_rgb = np.array(crop.resize((dw, dh), Image.Resampling.NEAREST), dtype=np.uint8)
        hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # OpenCV HSV: H in [0..179] (0=red, 22=yellow, 60=green, 90=cyan, 120=blue, 150=magenta)
        vivid = (s_ch >= 85) & (v_ch >= 70)
        color_masks = [
            ("red", ((h_ch <= 8) | (h_ch >= 170)) & vivid),
            ("orange", (h_ch >= 9) & (h_ch <= 19) & vivid),
            ("yellow", (h_ch >= 20) & (h_ch <= 34) & vivid),
            ("green", (h_ch >= 35) & (h_ch <= 80) & vivid),
            ("cyan", (h_ch >= 81) & (h_ch <= 102) & vivid),
            ("blue", (h_ch >= 103) & (h_ch <= 132) & vivid),
            ("purple", (h_ch >= 133) & (h_ch <= 169) & vivid),
        ]

        results: list[tuple[int, str]] = []
        min_area = max(90, int((dw * dh) * 0.008))
        max_area = int((dw * dh) * 0.55)
        for cname, mask in color_masks:
            m_u8 = (mask.astype(np.uint8)) * 255
            contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if not (min_area <= area <= max_area):
                    continue
                bx, by, bw, bh = cv2.boundingRect(cnt)
                perim = max(1.0, cv2.arcLength(cnt, True))
                circ = 4.0 * 3.14159 * area / (perim * perim)
                aspect = bw / max(1.0, float(bh))
                if circ >= 0.68 and 0.7 <= aspect <= 1.4:
                    shape = "circle"
                elif circ >= 0.55:
                    shape = "oval/rounded"
                else:
                    shape = "shape"
                rx1 = int(x0 + bx * scale)
                ry1 = int(y0 + by * scale)
                rx2 = int(x0 + (bx + bw) * scale)
                ry2 = int(y0 + (by + bh) * scale)
                rcx = (rx1 + rx2) // 2
                rcy = (ry1 + ry2) // 2
                results.append((int(area), f"{cname} {shape}@({rcx},{rcy})[{rx1}..{rx2},{ry1}..{ry2}]"))

        results.sort(key=lambda pair: -pair[0])
        return [desc for _, desc in results[:6]]

    def wait_for_screen_change(self, timeout: float = 3.0, settle_sec: float = 0.25) -> str:
        """Dynamically wait until screen pixels visibly change & settle (kills slow blind sleeps!)."""
        import numpy as np

        self._check_abort()
        cap_timeout = max(0.3, min(float(timeout), 6.0))
        t0 = time.monotonic()
        with mss.MSS() as sct:
            mon = sct.monitors[1]
            s0 = sct.grab(mon)
            base = np.array(
                Image.frombytes("RGB", s0.size, s0.bgra, "raw", "BGRX").resize((160, 90), Image.Resampling.NEAREST),
                dtype=np.int16,
            )
            changed = False
            while (time.monotonic() - t0) < cap_timeout:
                self._check_abort()
                time.sleep(0.12)
                s1 = sct.grab(mon)
                cur = np.array(
                    Image.frombytes("RGB", s1.size, s1.bgra, "raw", "BGRX").resize((160, 90), Image.Resampling.NEAREST),
                    dtype=np.int16,
                )
                diff_px = int(np.sum(np.mean(np.abs(cur - base), axis=2) > 20.0))
                if diff_px >= 140:  # ~1% of screen changed (dropdown/menu/page loaded!)
                    changed = True
                    time.sleep(min(0.4, settle_sec))
                    break
        dt = time.monotonic() - t0
        return f"Screen updated in {dt:.2f}s." if changed else f"Waited {dt:.2f}s (no major pixel change)."

    def _annotate_screenshot(
        self,
        img: Image.Image,
        origin_x: int,
        origin_y: int,
        orig_w: int,
        orig_h: int,
        scale: float,
        cursor_x: int,
        cursor_y: int,
    ) -> Image.Image:
        rgba = img.convert("RGBA")
        overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        w, h = rgba.size
        font = self._get_font()

        major = 200 if orig_w >= 1100 else 100
        minor = major // 2

        start_x = (origin_x // minor) * minor
        for real_x in range(start_x, origin_x + orig_w + 1, minor):
            px = int((real_x - origin_x) * scale)
            if 0 <= px < w:
                is_major = (real_x % major) == 0
                alpha = 85 if is_major else 35
                draw.line([(px, 0), (px, h)], fill=(0, 225, 255, alpha), width=1)
                if is_major:
                    draw.rectangle([(px + 2, 2), (px + 36, 17)], fill=(0, 0, 0, 175))
                    draw.text((px + 4, 3), str(real_x), fill=(0, 255, 255, 245), font=font)

        start_y = (origin_y // minor) * minor
        for real_y in range(start_y, origin_y + orig_h + 1, minor):
            py = int((real_y - origin_y) * scale)
            if 0 <= py < h:
                is_major = (real_y % major) == 0
                alpha = 85 if is_major else 35
                draw.line([(0, py), (w, py)], fill=(0, 225, 255, alpha), width=1)
                if is_major:
                    draw.rectangle([(2, py + 2), (36, py + 17)], fill=(0, 0, 0, 175))
                    draw.text((4, py + 3), str(real_y), fill=(0, 255, 255, 245), font=font)

        cx = int((cursor_x - origin_x) * scale)
        cy = int((cursor_y - origin_y) * scale)
        if 0 <= cx < w and 0 <= cy < h:
            r = 11
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(255, 50, 70, 240), width=2)
            draw.line([(cx - 18, cy), (cx + 18, cy)], fill=(255, 50, 70, 240), width=2)
            draw.line([(cx, cy - 18), (cx, cy + 18)], fill=(255, 50, 70, 240), width=2)

        return Image.alpha_composite(rgba, overlay).convert("RGB")

    @staticmethod
    def _prune_old_screenshots(keep: int = 16) -> None:
        files = sorted(
            list(SCREENSHOT_DIR.glob("screen_*.jpg")) + list(SCREENSHOT_DIR.glob("screen_*.png")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in files[keep:]:
            try:
                old.unlink(missing_ok=True)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Smooth Visible Greeny Cursor Glide + Live Halo FX
    # ------------------------------------------------------------------
    def _smooth_glide(self, x: int, y: int, duration: float | None = None, label: str = "") -> tuple[int, int]:
        """Visibly glide the mouse cursor smoothly step-by-step with Greeny Halo tracking & abort support."""
        pag = self._get_pyautogui()
        sw, sh = self.get_screen_size()
        tx = max(2, min(int(x), sw - 3))
        ty = max(2, min(int(y), sh - 3))
        sx, sy = self.get_cursor_position()
        dx, dy = tx - sx, ty - sy
        dist = (dx * dx + dy * dy) ** 0.5

        if dist < 3:
            emit_cursor_fx("move", tx, ty, label)
            return tx, ty

        if duration is None:
            # Snappy 55-125ms cubic ease-out glide (fits inside 400ms total click budget)
            dur = max(0.055, min(0.125, dist / 9500.0 + 0.045))
        else:
            dur = max(0.04, min(float(duration), 0.7))

        steps = max(6, min(16, int(dur * 80)))
        dt = dur / steps
        for i in range(1, steps + 1):
            self._check_abort()
            t = i / steps
            # Cubic ease-out for silky human-like cursor glide
            ease = 1.0 - (1.0 - t) ** 3
            nx = int(sx + dx * ease)
            ny = int(sy + dy * ease)
            pag.moveTo(nx, ny, _pause=False)
            emit_cursor_fx("move", nx, ny, label)
            time.sleep(dt)

        pag.moveTo(tx, ty, _pause=False)
        emit_cursor_fx("move", tx, ty, label)
        return tx, ty

    def mouse_move(self, x: int, y: int, duration: float | None = None) -> str:
        self._check_abort()
        tx, ty = self._smooth_glide(x, y, duration=duration, label="move")
        return f"Moved cursor smoothly to ({tx}, {ty})."

    def mouse_nudge(self, dx: int, dy: int) -> str:
        """Move cursor smoothly relative to its current position (for real-time voice cursor steering!)."""
        self._check_abort()
        cx, cy = self.get_cursor_position()
        tx, ty = self._smooth_glide(cx + int(dx), cy + int(dy), duration=0.14, label="steer")
        return f"Nudged cursor to ({tx}, {ty})."

    def mouse_click(
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = "left",
        clicks: int = 1,
    ) -> str:
        self._check_abort()
        pag = self._get_pyautogui()
        if x is not None and y is not None:
            tx, ty = self._smooth_glide(x, y, label=f"{button} click")
            emit_cursor_fx("click", tx, ty, f"{button} {clicks}x")
            pag.click(x=tx, y=ty, clicks=clicks, interval=0.06, button=button)
            return f"Glided and clicked {button} {clicks}x at ({tx}, {ty})."
        cx, cy = self.get_cursor_position()
        emit_cursor_fx("click", cx, cy, f"{button} {clicks}x")
        pag.click(clicks=clicks, interval=0.06, button=button)
        return f"Clicked {button} {clicks}x at ({cx}, {cy})."

    def click_and_type(
        self,
        x: int,
        y: int,
        text: str,
        press_enter: bool = True,
        clear_first: bool = False,
    ) -> str:
        self._check_abort()
        tx, ty = self._smooth_glide(x, y, label="type")
        pag = self._get_pyautogui()
        emit_cursor_fx("click", tx, ty, "type")
        pag.click(x=tx, y=ty)
        time.sleep(0.07)
        if clear_first:
            pag.hotkey("ctrl", "a")
            time.sleep(0.04)
            pag.press("backspace")
            time.sleep(0.04)
        self.type_text(text, press_enter=press_enter)
        return f"Clicked ({tx}, {ty}), typed '{text}'" + (" + Enter." if press_enter else ".")

    def mouse_drag(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        button: str = "left",
        duration: float = 0.32,
    ) -> str:
        self._check_abort()
        sw, sh = self.get_screen_size()
        sx, sy = self._smooth_glide(start_x, start_y, duration=0.16, label="drag")
        ex = max(2, min(int(end_x), sw - 3))
        ey = max(2, min(int(end_y), sh - 3))
        pag = self._get_pyautogui()
        emit_cursor_fx("click", sx, sy, "drag")
        pag.mouseDown(x=sx, y=sy, button=button)
        try:
            self._smooth_glide(ex, ey, duration=duration, label="drag")
        finally:
            pag.mouseUp(x=ex, y=ey, button=button)
        emit_cursor_fx("click", ex, ey, "drop")
        return f"Dragged smoothly from ({sx}, {sy}) to ({ex}, {ey})."

    def mouse_scroll(self, clicks: int, x: int | None = None, y: int | None = None) -> str:
        self._check_abort()
        pag = self._get_pyautogui()
        if x is not None and y is not None:
            self._smooth_glide(x, y, duration=0.14, label="scroll")
        cx, cy = self.get_cursor_position()
        emit_cursor_fx("move", cx, cy, "scroll up" if clicks > 0 else "scroll down")
        pag.scroll(int(clicks))
        return f"Scrolled {'up' if clicks > 0 else 'down'} {abs(int(clicks))} clicks."

    def perform_gui_actions(self, actions: list[dict[str, Any]]) -> list[str]:
        """Execute a choreographed sequence of smooth cursor/keyboard actions in ONE fast turn.

        Supported action dicts:
        - {"op": "move", "x": int, "y": int}
        - {"op": "click", "x": int, "y": int, "button": "left", "clicks": 1}
        - {"op": "double_click", "x": int, "y": int}
        - {"op": "right_click", "x": int, "y": int}
        - {"op": "drag", "start_x": int, "start_y": int, "end_x": int, "end_y": int}
        - {"op": "scroll", "clicks": int, "x": int?, "y": int?}
        - {"op": "type", "text": str, "enter": bool?}
        - {"op": "key", "key": str, "presses": int?}
        - {"op": "hotkey", "keys": [str, ...]}
        - {"op": "wait", "sec": float}
        """
        logs: list[str] = []
        for step in actions[:12]:
            self._check_abort()
            op = str(step.get("op", "")).lower().strip()
            if op == "move":
                logs.append(self.mouse_move(int(step["x"]), int(step["y"])))
            elif op == "click":
                logs.append(
                    self.mouse_click(
                        x=step.get("x"),
                        y=step.get("y"),
                        button=str(step.get("button", "left")),
                        clicks=int(step.get("clicks", 1)),
                    )
                )
            elif op == "double_click":
                logs.append(self.mouse_click(x=step.get("x"), y=step.get("y"), clicks=2))
            elif op == "right_click":
                logs.append(self.mouse_click(x=step.get("x"), y=step.get("y"), button="right"))
            elif op == "drag":
                logs.append(
                    self.mouse_drag(
                        int(step.get("start_x", step.get("from_x", step.get("x1")))),
                        int(step.get("start_y", step.get("from_y", step.get("y1")))),
                        int(step.get("end_x", step.get("to_x", step.get("x2")))),
                        int(step.get("end_y", step.get("to_y", step.get("y2")))),
                    )
                )
            elif op == "scroll":
                logs.append(self.mouse_scroll(int(step.get("clicks", -5)), x=step.get("x"), y=step.get("y")))
            elif op == "type":
                logs.append(self.type_text(str(step.get("text", "")), press_enter=bool(step.get("enter", False))))
            elif op == "key":
                logs.append(self.press_key(str(step.get("key", "enter")), presses=int(step.get("presses", 1))))
            elif op == "hotkey":
                logs.append(self.press_hotkey(list(step.get("keys", []))))
            elif op == "wait":
                logs.append(self.wait_seconds(float(step.get("sec", 0.5))))
            elif op == "wait_for_change":
                logs.append(self.wait_for_screen_change(timeout=float(step.get("timeout", 3.0))))
            else:
                logs.append(f"Skipped unknown op '{op}'.")
        return logs

    def type_text(self, text: str, press_enter: bool = False, interval: float = 0.008) -> str:
        self._check_abort()
        pag = self._get_pyautogui()
        is_ascii = all(32 <= ord(ch) < 127 or ch in "\n\t" for ch in text)

        if is_ascii and len(text) <= 100:
            pag.write(text, interval=interval)
        else:
            prev = self.clipboard_read()
            self.clipboard_write(text)
            time.sleep(0.05)
            active = self.get_active_window_title().lower()
            if any(t in active for t in ("terminal", "konsole", "alacritty", "kitty", "bash", "zsh")):
                pag.hotkey("ctrl", "shift", "v")
            else:
                pag.hotkey("ctrl", "v")
            time.sleep(0.05)
            if prev is not None:
                try:
                    self.clipboard_write(prev)
                except Exception:
                    pass

        if press_enter:
            time.sleep(0.03)
            pag.press("enter")
        return f"Typed ({len(text)} chars)" + (" + Enter." if press_enter else ".")

    def press_key(self, key: str, presses: int = 1) -> str:
        self._check_abort()
        pag = self._get_pyautogui()
        key_map = {
            "return": "enter",
            "esc": "escape",
            "del": "delete",
            "super": "win",
            "meta": "win",
            "cmd": "win",
            "pgup": "pageup",
            "pgdn": "pagedown",
        }
        norm = key_map.get(key.lower().strip(), key.lower().strip())
        pag.press(norm, presses=max(1, min(int(presses), 20)), interval=0.04)
        return f"Pressed '{norm}' {presses}x."

    def press_hotkey(self, keys: list[str]) -> str:
        self._check_abort()
        pag = self._get_pyautogui()
        key_map = {
            "control": "ctrl",
            "super": "win",
            "meta": "win",
            "cmd": "win",
            "esc": "escape",
            "return": "enter",
        }
        norm_keys = [key_map.get(k.lower().strip(), k.lower().strip()) for k in keys]
        pag.hotkey(*norm_keys)
        return f"Pressed {'+'.join(norm_keys)}."

    # ------------------------------------------------------------------
    # Clipboard
    # ------------------------------------------------------------------
    def clipboard_write(self, text: str) -> str:
        if shutil.which("xclip"):
            subprocess.run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"), check=True, timeout=3)
            return "Copied text."
        if shutil.which("xsel"):
            subprocess.run(["xsel", "--clipboard", "--input"], input=text.encode("utf-8"), check=True, timeout=3)
            return "Copied text."
        try:
            import pyperclip

            pyperclip.copy(text)
            return "Copied text."
        except Exception:
            import tkinter as tk

            r = tk.Tk()
            r.withdraw()
            r.clipboard_clear()
            r.clipboard_append(text)
            r.update()
            r.destroy()
            return "Copied text."

    def clipboard_read(self) -> str:
        if shutil.which("xclip"):
            res = subprocess.run(["xclip", "-selection", "clipboard", "-o"], capture_output=True, text=True, timeout=3)
            if res.returncode == 0:
                return res.stdout
        if shutil.which("xsel"):
            res = subprocess.run(["xsel", "--clipboard", "--output"], capture_output=True, text=True, timeout=3)
            if res.returncode == 0:
                return res.stdout
        try:
            import pyperclip

            return pyperclip.paste() or ""
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # X11 EWMH Window Manager
    # ------------------------------------------------------------------
    def list_windows(self) -> list[WindowInfo]:
        windows: list[WindowInfo] = []
        try:
            from Xlib import X, display as xdisplay

            d = xdisplay.Display()
            root = d.screen().root
            net_client_list = d.intern_atom("_NET_CLIENT_LIST")
            net_active = d.intern_atom("_NET_ACTIVE_WINDOW")
            net_wm_name = d.intern_atom("_NET_WM_NAME")
            utf8_str = d.intern_atom("UTF8_STRING")

            active_prop = root.get_full_property(net_active, X.AnyPropertyType)
            active_id = active_prop.value[0] if active_prop and len(active_prop.value) else 0

            prop = root.get_full_property(net_client_list, X.AnyPropertyType)
            if not prop:
                d.close()
                return []

            for wid in prop.value:
                try:
                    w = d.create_resource_object("window", wid)
                    name_prop = w.get_full_property(net_wm_name, utf8_str)
                    if name_prop and name_prop.value:
                        title = (
                            name_prop.value.decode("utf-8", errors="ignore")
                            if isinstance(name_prop.value, bytes)
                            else str(name_prop.value)
                        )
                    else:
                        title = w.get_wm_name() or ""
                    if not title or "greeny" in title.lower():
                        continue
                    cls = w.get_wm_class()
                    wm_class = cls[1] if cls and len(cls) > 1 else (cls[0] if cls else "")
                    geom = w.get_geometry()
                    coords = w.translate_coords(root, 0, 0)
                    windows.append(
                        WindowInfo(
                            window_id=int(wid),
                            title=title,
                            wm_class=str(wm_class),
                            x=-coords.x,
                            y=-coords.y,
                            width=geom.width,
                            height=geom.height,
                            is_active=(int(wid) == int(active_id)),
                        )
                    )
                except Exception:
                    continue
            d.close()
        except Exception:
            pass
        return windows

    def get_active_window_title(self) -> str:
        for w in self.list_windows():
            if w.is_active:
                return w.title
        return ""

    def focus_window(self, query: str) -> str:
        self._check_abort()
        q = query.lower().strip()
        wins = self.list_windows()
        queries = [q]
        if q in ("chrome", "google chrome", "chromium", "chromium browser", "browser"):
            queries = ["chromium", "google-chrome", "chrome", "brave", "firefox"]
        elif q in ("terminal", "console"):
            queries = ["gnome-terminal", "konsole", "xfce4-terminal", "alacritty", "kitty", "terminal", "bash", "zsh"]
        elif q in ("files", "file manager", "folder"):
            queries = ["nautilus", "dolphin", "thunar", "nemo", "pcmanfm", "files"]
        match = next(
            (w for cand in queries for w in wins if cand in w.title.lower() or cand in w.wm_class.lower()),
            None,
        )
        if not match:
            avail = ", ".join(w.title[:40] for w in wins[:10])
            return f"No open window matched '{query}'. Open: {avail}"

        from Xlib import X, display as xdisplay, protocol

        d = xdisplay.Display()
        root = d.screen().root
        win = d.create_resource_object("window", match.window_id)
        atom = d.intern_atom("_NET_ACTIVE_WINDOW")
        ev = protocol.event.ClientMessage(window=win, client_type=atom, data=(32, [2, X.CurrentTime, 0, 0, 0]))
        root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
        win.raise_window()
        d.flush()
        d.close()
        return f"Focused '{match.title}'."

    def close_window(self, query: str) -> str:
        self._check_abort()
        q = query.lower().strip()
        wins = self.list_windows()
        match = next((w for w in wins if q in w.title.lower() or q in w.wm_class.lower()), None)
        if not match:
            return f"No open window matched '{query}'."

        from Xlib import X, display as xdisplay, protocol

        d = xdisplay.Display()
        root = d.screen().root
        win = d.create_resource_object("window", match.window_id)
        atom = d.intern_atom("_NET_CLOSE_WINDOW")
        ev = protocol.event.ClientMessage(window=win, client_type=atom, data=(32, [X.CurrentTime, 2, 0, 0, 0]))
        root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
        d.flush()
        d.close()
        return f"Closed '{match.title}'."

    # ------------------------------------------------------------------
    # Apps, URLs, Volume, System Info, Safe Shell
    # ------------------------------------------------------------------
    def _resolve_browser_command(self) -> str:
        for b in ("google-chrome", "google-chrome-stable", "chromium-browser", "chromium", "brave-browser"):
            if shutil.which(b):
                return f"ACCESSIBILITY_ENABLED=1 {b} --force-renderer-accessibility"
        if shutil.which("firefox"):
            return "ACCESSIBILITY_ENABLED=1 firefox"
        return "xdg-open https://www.google.com"

    def _resolve_auto_app_command(self, category: str) -> str | None:
        for binary in self._AUTO_APP_CANDIDATES.get(category, ()):
            if shutil.which(binary):
                return binary
        if category == "files" and shutil.which("xdg-open"):
            return f"xdg-open {Path.home()}"
        return None

    def _raise_matching_window_soon(self, query: str, wait_sec: float = 0.35) -> None:
        """Raise & focus target laptop app window on X11 so it visibly comes to the foreground."""
        time.sleep(wait_sec)
        try:
            self.focus_window(query)
        except Exception:
            pass

    def open_application(self, app_name: str) -> str:
        self._check_abort()
        key = app_name.lower().strip()
        if key in self.APP_ALIASES:
            kind, target = self.APP_ALIASES[key]
            if kind == "url":
                return self.open_url(target)
            if kind == "browser":
                wins = self.list_windows()
                existing = next(
                    (w for w in wins if any(b in w.title.lower() or b in w.wm_class.lower() for b in ("chromium", "chrome", "brave", "firefox"))),
                    None,
                )
                if existing:
                    return self.focus_window(existing.wm_class or existing.title)
                cmd = self._resolve_browser_command()
                subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                self._raise_matching_window_soon("browser", 0.55)
                return f"Launched browser ({app_name})."
            if kind == "auto":
                cmd = self._resolve_auto_app_command(target)
                if not cmd:
                    return f"Could not find an installed {target.replace('_', ' ')} application."
                subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                self._raise_matching_window_soon(key, 0.40)
                return f"Launched '{cmd}'."
            subprocess.Popen(target, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self._raise_matching_window_soon(key, 0.40)
            return f"Launched '{app_name}'."

        binary = shutil.which(key)
        if binary:
            subprocess.Popen([binary], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self._raise_matching_window_soon(key, 0.40)
            return f"Launched '{binary}'."

        # Support commands passed with flags (e.g. "libreoffice --draw", "code --new-window")
        parts = key.split()
        if len(parts) >= 2 and shutil.which(parts[0]):
            subprocess.Popen(app_name.strip(), shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self._raise_matching_window_soon(parts[0], 0.50)
            return f"Launched '{app_name}'."

        for ddir in (
            Path("/usr/share/applications"),
            Path("/var/lib/snapd/desktop/applications"),
            Path.home() / ".local/share/applications",
        ):
            if not ddir.exists():
                continue
            for df in ddir.glob("*.desktop"):
                try:
                    txt = df.read_text(errors="ignore")
                    name_m = re.search(r"^Name=(.+)$", txt, re.MULTILINE)
                    exec_m = re.search(r"^Exec=(.+)$", txt, re.MULTILINE)
                    if name_m and exec_m and key in name_m.group(1).lower():
                        cmd = re.sub(r"\s+%[fFuUdDnNickvm]", "", exec_m.group(1)).strip()
                        subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                        self._raise_matching_window_soon(key, 0.45)
                        return f"Launched '{name_m.group(1)}'."
                except Exception:
                    continue

        return f"Could not find application '{app_name}'."

    def open_url(self, url: str) -> str:
        self._check_abort()
        if not url.startswith(("http://", "https://", "file://")):
            url = "https://" + url
        subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        # Ensure Chromium/Chrome/Firefox comes to the foreground above Antigravity so user sees it open!
        self._raise_matching_window_soon("browser", 0.35)
        return f"Opened URL: {url}"

    def search_web_in_browser(self, query: str, site: str = "google") -> str:
        encoded = urllib.parse.quote_plus(query)
        url = (
            f"https://www.youtube.com/results?search_query={encoded}"
            if site.lower() == "youtube"
            else f"https://www.google.com/search?q={encoded}"
        )
        return self.open_url(url)

    def set_volume(self, level_percent: int) -> str:
        lvl = max(0, min(int(level_percent), 150))
        if shutil.which("pactl"):
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{lvl}%"], check=True)
        elif shutil.which("wpctl"):
            subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{lvl / 100.0:.2f}"], check=True)
        elif shutil.which("amixer"):
            subprocess.run(["amixer", "-q", "sset", "Master", f"{min(lvl, 100)}%"], check=True)
        return f"Volume {lvl}%."

    def adjust_volume(self, delta_percent: int) -> str:
        sign = "+" if delta_percent >= 0 else "-"
        amt = abs(int(delta_percent))
        if shutil.which("pactl"):
            subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{sign}{amt}%"], check=True)
        elif shutil.which("wpctl"):
            subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{amt}%{sign}"], check=True)
        elif shutil.which("amixer"):
            subprocess.run(["amixer", "-q", "sset", "Master", f"{amt}%{sign}"], check=True)
        return f"Volume {sign}{amt}%."

    def toggle_mute(self) -> str:
        if shutil.which("pactl"):
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"], check=True)
        elif shutil.which("wpctl"):
            subprocess.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"], check=True)
        elif shutil.which("amixer"):
            subprocess.run(["amixer", "-q", "sset", "Master", "toggle"], check=True)
        return "Mute toggled."

    def send_notification(self, title: str, body: str) -> str:
        if shutil.which("notify-send"):
            subprocess.Popen(["notify-send", title, body])
        return f"Notification: {title}"

    def get_system_info(self) -> dict[str, Any]:
        vm = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        batt = psutil.sensors_battery()
        vol_out = "unknown"
        try:
            if shutil.which("pactl"):
                raw = subprocess.check_output(["pactl", "get-sink-volume", "@DEFAULT_SINK@"], text=True, timeout=1.5).strip()
                m = re.search(r"(\d+%)", raw)
                vol_out = m.group(1) if m else raw[:30]
            elif shutil.which("wpctl"):
                raw = subprocess.check_output(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], text=True, timeout=1.5).strip()
                m = re.search(r"(\d+\.\d+)", raw)
                vol_out = f"{int(float(m.group(1)) * 100)}%" if m else raw[:30]
        except Exception:
            pass
        sw, sh = self.get_screen_size()
        return {
            "screen_resolution": f"{sw}x{sh}",
            "cpu_percent": psutil.cpu_percent(interval=0.05),
            "ram_percent": vm.percent,
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "battery_percent": round(batt.percent, 1) if batt else None,
            "battery_plugged": batt.power_plugged if batt else None,
            "volume": vol_out,
            "active_window": self.get_active_window_title(),
            "open_windows_count": len(self.list_windows()),
        }

    def is_dangerous_command(self, command: str) -> bool:
        low = command.lower()
        return any(pat.lower() in low for pat in self.config.dangerous_patterns)

    def run_shell_command(self, command: str, timeout: int = 30) -> str:
        self._check_abort()
        if self.config.confirm_dangerous_actions and self.is_dangerous_command(command):
            if self.confirm_callback:
                if not self.confirm_callback("Dangerous Command Confirmation", f"Run this command?\n\n{command}"):
                    return f"BLOCKED: User declined command: {command}"
            else:
                return f"BLOCKED_NEEDS_CONFIRMATION: Dangerous command requires confirmation: {command}"

        proc = subprocess.run(["bash", "-lc", command], capture_output=True, text=True, timeout=max(1, min(timeout, 120)))
        output = ((proc.stdout or "") + (("\nSTDERR:\n" + proc.stderr) if proc.stderr else "")).strip()
        if len(output) > 4000:
            output = output[:4000] + "\n...[truncated]"
        return f"Exit code: {proc.returncode}\n{output}" if output else f"Exit code: {proc.returncode}"

    def wait_seconds(self, seconds: float) -> str:
        self._check_abort()
        sec = max(0.1, min(float(seconds), 10.0))
        time.sleep(sec)
        return f"Waited {sec:.1f}s."
