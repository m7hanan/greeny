"""Event-Driven Live Screen Share Watcher: Dirty-Region OCR + AT-SPI2 + Orb Masking.

Features:
1. Retains ONE persistent `mss.MSS()` object across captures.
2. Masks out Greeny Orb & Cursor Halo rectangles BEFORE pixel-diff and BEFORE OCR.
3. Active-window change detection -> immediate invalidation on window switch!
4. Dirty-Rectangle Regional OCR: when <45% of screen changes, OCRs ONLY the padded dirty
   bounding box instead of a full-screen scan.
5. Defers new OCR jobs while a Speech Final decode is pending (zero CPU/GPU contention).
6. Fast full-res JPEG q85 (`~6.5ms`) paired with monotonic `screen_revision`.
7. Duplicate-aware `find_candidates()` + live tab label provider for Whisper `initial_prompt`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import difflib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import mss
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import SCREENSHOT_DIR

LIVE_SCREEN_JPG = SCREENSHOT_DIR / "live_screen.jpg"
LIVE_SCREEN_FAST_JPG = SCREENSHOT_DIR / "live_screen_fast.jpg"  # Crisp 1280x720 + exact real-screen ruler (~55KB!)
LIVE_SCREEN_PNG = LIVE_SCREEN_JPG
LIVE_MAP_JSON = SCREENSHOT_DIR / "live_screen_map.json"
RULER_PAD = 28


@dataclass
class ScreenElement:
    text: str
    x: int
    y: int
    w: int
    h: int
    zone: str  # "top_tabs" | "left_sidebar" | "right_panel" | "main" | "bottom"
    score: float = 1.0
    source: str = "ocr"  # "ocr" | "atspi"


def _classify_zone(cx: int, cy: int, sw: int, sh: int) -> str:
    if cy <= 120:
        return "top_tabs"
    if cy >= sh - 95:
        return "bottom"
    if cx <= int(sw * 0.22):
        return "left_sidebar"
    if cx >= int(sw * 0.80):
        return "right_panel"
    return "main"


_FONT_CACHE = None


def _get_ruler_font():
    global _FONT_CACHE
    if _FONT_CACHE is None:
        try:
            _FONT_CACHE = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
        except Exception:
            _FONT_CACHE = ImageFont.load_default()
    return _FONT_CACHE


def draw_non_blocking_ruler(
    img: Image.Image,
    cursor_x: int,
    cursor_y: int,
    real_w: int | None = None,
    real_h: int | None = None,
) -> Image.Image:
    """Wrap screenshot with outer 28px coordinate ruler labeled in EXACT real screen pixels (0..real_w x 0..real_h)."""
    w, h = img.size
    rw = real_w or w
    rh = real_h or h
    sx = w / max(1, rw)
    sy = h / max(1, rh)

    canvas = Image.new("RGB", (w + RULER_PAD, h + RULER_PAD), (10, 15, 28))
    canvas.paste(img, (RULER_PAD, RULER_PAD))
    draw = ImageDraw.Draw(canvas)
    font = _get_ruler_font()

    for rx in range(0, rw + 1, 100):
        px = RULER_PAD + int(round(rx * sx))
        if px >= canvas.width:
            continue
        is_major = (rx % 200) == 0
        tick_h = 10 if is_major else 5
        draw.line([(px, RULER_PAD - tick_h), (px, RULER_PAD)], fill=(0, 235, 255), width=1)
        if is_major and px < canvas.width - 30:
            draw.text((px + 3, 5), str(rx), fill=(56, 235, 255), font=font)

    for ry in range(0, rh + 1, 100):
        py = RULER_PAD + int(round(ry * sy))
        if py >= canvas.height:
            continue
        is_major = (ry % 200) == 0
        tick_w = 10 if is_major else 5
        draw.line([(RULER_PAD - tick_w, py), (RULER_PAD, py)], fill=(0, 235, 255), width=1)
        if is_major and py < canvas.height - 18:
            draw.text((2, py + 2), str(ry), fill=(56, 235, 255), font=font)

    # Red cursor marker mapped cleanly to scaled image space
    cx = RULER_PAD + int(round(cursor_x * sx))
    cy = RULER_PAD + int(round(cursor_y * sy))
    if RULER_PAD <= cx < canvas.width and RULER_PAD <= cy < canvas.height:
        r = 10
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(255, 60, 80), width=2)
        draw.line([(cx - 15, cy), (cx + 15, cy)], fill=(255, 60, 80), width=2)
        draw.line([(cx, cy - 15), (cx, cy + 15)], fill=(255, 60, 80), width=2)

    return canvas


class LiveScreenWatcher:
    """Event-driven background screen watcher with dirty-rect OCR & AT-SPI2."""

    def __init__(
        self,
        on_update: Callable[[int, str, int], None] | None = None,
        should_defer_ocr: Callable[[], bool] | None = None,
        on_revision_bump: Callable[[], int] | None = None,
    ) -> None:
        self.on_update = on_update
        self.should_defer_ocr = should_defer_ocr
        self.on_revision_bump = on_revision_bump

        self._stop_event = threading.Event()
        self._force_scan_event = threading.Event()
        self._lock = threading.Lock()

        self._ocr = None
        self._elements: list[ScreenElement] = []
        self._screen_size: tuple[int, int] = (1920, 1080)
        self._active_window: str = ""
        self._revision: int = 0
        self._last_scan_ts: float = 0.0
        self._last_frame_ts: float = 0.0
        self._last_thumb: np.ndarray | None = None
        self._excluded_rects: list[tuple[int, int, int, int]] = []  # (x, y, w, h) of Greeny orb/halo
        self._change_timeline: deque[tuple[float, str]] = deque(maxlen=6)
        self._visual_objects: list[str] = []
        self._running = False

    def set_excluded_rects(self, rects: list[tuple[int, int, int, int]]) -> None:
        """Register overlay rects (Orb / Halo) to mask out before pixel-diff & OCR."""
        with self._lock:
            self._excluded_rects = list(rects)

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        threading.Thread(target=self._watch_loop, daemon=True, name="LiveScreenWatcher").start()

    def stop(self) -> None:
        self._stop_event.set()
        self._running = False

    def trigger_immediate_refresh(self) -> None:
        self._force_scan_event.set()

    def _get_ocr(self):
        if self._ocr is None:
            prev_qt = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH")
            from rapidocr_onnxruntime import RapidOCR

            if prev_qt is not None:
                os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = prev_qt
            elif "cv2" in os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", ""):
                os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

            self._ocr = RapidOCR(
                use_cls=False,
                use_angle_cls=False,
                intra_op_num_threads=2,
                inter_op_num_threads=1,
            )
        return self._ocr

    def _mask_excluded_on_thumb(self, thumb: np.ndarray, sw: int, sh: int) -> np.ndarray:
        with self._lock:
            rects = list(self._excluded_rects)
        if not rects:
            return thumb
        th, tw = thumb.shape[:2]
        out = thumb.copy()
        for rx, ry, rw, rh in rects:
            x1 = max(0, int((rx - 8) * tw / sw))
            y1 = max(0, int((ry - 8) * th / sh))
            x2 = min(tw, int((rx + rw + 8) * tw / sw) + 1)
            y2 = min(th, int((ry + rh + 8) * th / sh) + 1)
            out[y1:y2, x1:x2] = 0
        return out

    def _is_inside_excluded(self, cx: int, cy: int) -> bool:
        with self._lock:
            rects = list(self._excluded_rects)
        for rx, ry, rw, rh in rects:
            if (rx - 6) <= cx <= (rx + rw + 6) and (ry - 6) <= cy <= (ry + rh + 6):
                return True
        return False

    @staticmethod
    def _get_cursor_xy() -> tuple[int, int]:
        try:
            from Xlib import display as xdisplay

            d = xdisplay.Display()
            qp = d.screen().root.query_pointer()
            d.close()
            return int(qp.root_x), int(qp.root_y)
        except Exception:
            return 960, 540

    @staticmethod
    def _get_active_window_x11() -> str:
        try:
            from Xlib import X, display as xdisplay

            d = xdisplay.Display()
            root = d.screen().root
            net_active = d.intern_atom("_NET_ACTIVE_WINDOW")
            net_wm_name = d.intern_atom("_NET_WM_NAME")
            utf8_str = d.intern_atom("UTF8_STRING")
            prop = root.get_full_property(net_active, X.AnyPropertyType)
            if not prop or not len(prop.value):
                d.close()
                return ""
            win = d.create_resource_object("window", prop.value[0])
            np_name = win.get_full_property(net_wm_name, utf8_str)
            if np_name and np_name.value:
                title = np_name.value.decode("utf-8", errors="ignore") if isinstance(np_name.value, bytes) else str(np_name.value)
            else:
                title = win.get_wm_name() or ""
            d.close()
            return title
        except Exception:
            return ""

    @staticmethod
    def _scan_atspi_elements(sw: int, sh: int) -> list[ScreenElement]:
        """Deep active-window AT-SPI2 scan (depth <= 14) capturing toolbar buttons, icons, tabs, and menus."""
        out: list[ScreenElement] = []
        try:
            import gi

            gi.require_version("Atspi", "2.0")
            from gi.repository import Atspi

            desktop = Atspi.get_desktop(0)
            target_roles = {
                "page tab", "push button", "menu item", "toggle button", "link",
                "entry", "combo box", "check box", "radio button", "tree item",
                "list item", "spin button",
            }
            seen_coords: set[tuple[int, int]] = set()

            def _is_showing(node) -> bool:
                try:
                    st = node.get_state_set()
                    return st.contains(Atspi.StateType.SHOWING) and st.contains(Atspi.StateType.VISIBLE)
                except Exception:
                    return True

            def _walk(node, depth: int, max_depth: int) -> None:
                if depth > max_depth or len(out) >= 110 or node is None:
                    return
                try:
                    if depth >= 1 and not _is_showing(node):
                        return
                    role = node.get_role_name()
                    name = (node.get_name() or "").strip()
                    if not name:
                        desc = (node.get_description() or "").strip()
                        if desc and len(desc) <= 50:
                            name = desc
                    if role in target_roles and name and len(name) <= 75:
                        comp = node.get_component_iface()
                        if comp:
                            rect = comp.get_extents(Atspi.CoordType.SCREEN)
                            if 6 <= rect.width <= sw and 6 <= rect.height <= sh and 0 <= rect.x < sw and 0 <= rect.y < sh:
                                cx = int(rect.x + rect.width / 2)
                                cy = int(rect.y + rect.height / 2)
                                bucket = (cx // 12, cy // 10)
                                if bucket not in seen_coords:
                                    seen_coords.add(bucket)
                                    out.append(
                                        ScreenElement(
                                            text=name,
                                            x=cx,
                                            y=cy,
                                            w=int(rect.width),
                                            h=int(rect.height),
                                            zone=_classify_zone(cx, cy, sw, sh),
                                            score=1.0,
                                            source="atspi",
                                        )
                                    )
                    cnt = min(node.get_child_count(), 48)
                    for idx in range(cnt):
                        _walk(node.get_child_at_index(idx), depth + 1, max_depth)
                except Exception:
                    return

            # Prioritize the ACTIVE foreground window deeply (depth <= 14) so LibreOffice/Chromium/GTK
            # toolbar icons & dropdown menus are indexed with pixel-exact coordinates!
            active_wins = []
            other_apps = []
            for i in range(desktop.get_child_count()):
                app = desktop.get_child_at_index(i)
                if not app:
                    continue
                aname = (app.get_name() or "").lower()
                if any(skip in aname for skip in ("gsd-", "ibus", "evolution", "greeny", "gnome-shell", "xdg-")):
                    continue
                found_active = False
                for w_i in range(min(app.get_child_count(), 8)):
                    win = app.get_child_at_index(w_i)
                    try:
                        if win and win.get_state_set().contains(Atspi.StateType.ACTIVE):
                            active_wins.append(win)
                            found_active = True
                    except Exception:
                        pass
                if not found_active:
                    other_apps.append(app)

            for win in active_wins:
                _walk(win, 0, 14)
            if len(out) < 35:
                for app in other_apps[:4]:
                    _walk(app, 0, 6)
        except Exception:
            pass
        return out

    def _run_ocr_on_crop(
        self,
        img: Image.Image,
        offset_x: int,
        offset_y: int,
        scale_x: float,
        scale_y: float,
        sw: int,
        sh: int,
    ) -> list[ScreenElement]:
        ocr = self._get_ocr()
        res, _ = ocr(np.array(img))
        elems: list[ScreenElement] = []
        for box, txt, score in (res or []):
            clean = str(txt).strip()
            if not clean or float(score) < 0.58:
                continue
            xs = [p[0] * scale_x + offset_x for p in box]
            ys = [p[1] * scale_y + offset_y for p in box]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            if self._is_inside_excluded(cx, cy):
                continue
            elems.append(
                ScreenElement(
                    text=clean,
                    x=cx,
                    y=cy,
                    w=max(8, int(x2 - x1)),
                    h=max(8, int(y2 - y1)),
                    zone=_classify_zone(cx, cy, sw, sh),
                    score=round(float(score), 2),
                    source="ocr",
                )
            )
        return elems

    @staticmethod
    def _merge_elements(primary: list[ScreenElement], secondary: list[ScreenElement]) -> list[ScreenElement]:
        merged: list[ScreenElement] = list(primary)
        for el in secondary:
            if not any(abs(ex.x - el.x) < 26 and abs(ex.y - el.y) < 18 for ex in merged):
                merged.append(el)
        merged.sort(key=lambda e: (e.y // 24, e.x))
        return merged

    def _save_fast_jpg(self, img: Image.Image, cx: int, cy: int) -> None:
        """Write BOTH full-res 1920p overview AND ultra-fast 1280p ruled vision JPEG (~55KB)."""
        sw, sh = img.size
        ruled_full = draw_non_blocking_ruler(img, cx, cy, real_w=sw, real_h=sh)
        tmp = SCREENSHOT_DIR / ".live_screen_tmp.jpg"
        ruled_full.save(tmp, format="JPEG", quality=84)
        tmp.replace(LIVE_SCREEN_JPG)

        if sw > 1280:
            fast_h = max(1, int(round(sh * (1280.0 / sw))))
            fast_img = img.resize((1280, fast_h), Image.Resampling.BILINEAR)
        else:
            fast_img = img
        ruled_fast = draw_non_blocking_ruler(fast_img, cx, cy, real_w=sw, real_h=sh)
        tmp_fast = SCREENSHOT_DIR / ".live_screen_fast_tmp.jpg"
        ruled_fast.save(tmp_fast, format="JPEG", quality=78)
        tmp_fast.replace(LIVE_SCREEN_FAST_JPG)
        self._last_frame_ts = time.monotonic()
        try:
            from desktop_control import LinuxDesktopController

            objs = LinuxDesktopController.detect_canvas_visual_objects(img)
            with self._lock:
                self._visual_objects = objs
        except Exception:
            pass

    def ensure_fresh_frame(self, max_age_sec: float = 0.45) -> Path:
        """Guarantee live_screen_fast.jpg & live_screen.jpg are fresh (<0.45s old) right before a turn (~15ms)."""
        if (time.monotonic() - self._last_frame_ts) <= max_age_sec and LIVE_SCREEN_FAST_JPG.exists():
            return LIVE_SCREEN_FAST_JPG
        try:
            with mss.MSS() as sct:
                mon = sct.monitors[1]
                shot = sct.grab(mon)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            cx, cy = self._get_cursor_xy()
            self._save_fast_jpg(img, cx, cy)
        except Exception:
            pass
        return LIVE_SCREEN_FAST_JPG if LIVE_SCREEN_FAST_JPG.exists() else LIVE_SCREEN_JPG

    def _record_change(self, desc: str) -> None:
        with self._lock:
            self._change_timeline.append((time.monotonic(), desc))

    def _bump_rev(self) -> int:
        if self.on_revision_bump:
            self._revision = self.on_revision_bump()
        else:
            self._revision += 1
        return self._revision

    def scan_once(
        self,
        save_image: bool = True,
        dirty_rect: tuple[int, int, int, int] | None = None,
        sct: Any | None = None,
    ) -> list[ScreenElement]:
        """Scan full screen OR ONLY a padded dirty rectangle (3-8x faster on incremental UI updates!)."""
        if sct is not None:
            mon = sct.monitors[1]
            shot = sct.grab(mon)
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            sw, sh = int(mon["width"]), int(mon["height"])
        else:
            with mss.MSS() as local_sct:
                mon = local_sct.monitors[1]
                shot = local_sct.grab(mon)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                sw, sh = int(mon["width"]), int(mon["height"])

        cx, cy = self._get_cursor_xy()
        active_win = self._get_active_window_x11()

        if save_image:
            self._save_fast_jpg(img, cx, cy)

        # FAST PATH: Dirty-Rectangle Regional OCR (when only part of screen changed!)
        if dirty_rect is not None and self._elements:
            x1, y1, x2, y2 = dirty_rect
            crop = img.crop((x1, y1, x2, y2))
            cw, ch = crop.size
            if cw > 1280:
                scale = cw / 1280.0
                crop_s = crop.resize((1280, max(1, int(ch / scale))), Image.Resampling.BILINEAR)
                new_elems = self._run_ocr_on_crop(crop_s, x1, y1, scale, scale, sw, sh)
            else:
                new_elems = self._run_ocr_on_crop(crop, x1, y1, 1.0, 1.0, sw, sh)

            atspi_elems = self._scan_atspi_elements(sw, sh)
            with self._lock:
                # Replace ONLY elements inside the dirty rectangle!
                kept = [e for e in self._elements if not (x1 <= e.x <= x2 and y1 <= e.y <= y2)]
                combined = self._merge_elements(new_elems, kept)
                combined = self._merge_elements(combined, atspi_elems)
                self._elements = combined
                self._screen_size = (sw, sh)
                self._active_window = active_win
                self._last_scan_ts = time.monotonic()
                rev = self._bump_rev()
            self._persist_map_json(sw, sh, active_win, rev, combined)
            if self.on_update:
                self.on_update(len(combined), active_win, rev)
            return combined

        # FULL SCAN (e.g. startup or major window switch): Top Tab Strip FIRST, then Body!
        top_h = min(180, sh)
        top_crop = img.crop((0, 0, sw, top_h))
        # Downscale top strip slightly (1440px wide) -> cuts Pass A latency ~45% while preserving crisp tab names!
        top_scale = sw / 1440.0 if sw > 1440 else 1.0
        top_in = top_crop.resize((1440, max(1, int(top_h / top_scale))), Image.Resampling.BILINEAR) if top_scale > 1.0 else top_crop
        top_elems = self._run_ocr_on_crop(top_in, 0, 0, top_scale, top_scale, sw, sh)

        # Publish top tabs immediately so tab clicks work right away!
        with self._lock:
            self._screen_size = (sw, sh)
            self._active_window = active_win
            old_lower = [e for e in self._elements if e.y > top_h]
            self._elements = self._merge_elements(top_elems, old_lower)
            self._last_scan_ts = time.monotonic()
            rev = self._bump_rev()

        # Defer body scan briefly if a final voice decode is actively running!
        if self.should_defer_ocr and self.should_defer_ocr():
            self._persist_map_json(sw, sh, active_win, rev, self._elements)
            return self._elements

        body_y0 = max(0, top_h - 12)
        body_crop = img.crop((0, body_y0, sw, sh))
        bw, bh = body_crop.size
        body_scale = bw / 1280.0 if bw > 1280 else 1.0
        body_in = body_crop.resize((1280, max(1, int(bh / body_scale))), Image.Resampling.BILINEAR) if body_scale > 1.0 else body_crop
        body_elems = self._run_ocr_on_crop(body_in, 0, body_y0, body_scale, body_scale, sw, sh)
        atspi_elems = self._scan_atspi_elements(sw, sh)

        combined = self._merge_elements(top_elems, body_elems)
        combined = self._merge_elements(combined, atspi_elems)

        with self._lock:
            self._elements = combined
            self._screen_size = (sw, sh)
            self._active_window = active_win
            self._last_scan_ts = time.monotonic()
            rev = self._bump_rev()

        self._persist_map_json(sw, sh, active_win, rev, combined)
        if self.on_update:
            try:
                self.on_update(len(combined), active_win, rev)
            except Exception:
                pass
        return combined

    @staticmethod
    def _persist_map_json(sw: int, sh: int, active_win: str, rev: int, elems: list[ScreenElement]) -> None:
        try:
            payload = {
                "timestamp": time.time(),
                "screen_revision": rev,
                "screen_width": sw,
                "screen_height": sh,
                "active_window": active_win,
                "live_screen_jpg": str(LIVE_SCREEN_JPG),
                "ruler_pad_px": RULER_PAD,
                "elements_count": len(elems),
                "elements": [asdict(e) for e in elems[:110]],
            }
            tmp = SCREENSHOT_DIR / ".live_map_tmp.json"
            tmp.write_text(json.dumps(payload, ensure_ascii=False))
            tmp.replace(LIVE_MAP_JSON)
        except Exception:
            pass

    @staticmethod
    def _compute_dirty_rect(
        prev_thumb: np.ndarray,
        curr_thumb: np.ndarray,
        sw: int,
        sh: int,
        min_pixels: int = 240,
    ) -> tuple[tuple[int, int, int, int] | None, int]:
        """Compute padded real-pixel dirty bounding box & changed thumbnail pixel count."""
        diff_mask = np.mean(np.abs(curr_thumb - prev_thumb), axis=2) > 20.0
        ys, xs = np.where(diff_mask)
        n_changed = int(len(xs))
        if n_changed < min_pixels:
            return None, n_changed
        th, tw = curr_thumb.shape[:2]
        x1 = max(0, int(xs.min() * sw / tw) - 48)
        y1 = max(0, int(ys.min() * sh / th) - 36)
        x2 = min(sw, int((xs.max() + 1) * sw / tw) + 48)
        y2 = min(sh, int((ys.max() + 1) * sh / th) + 36)
        return (x1, y1, x2, y2), n_changed

    def _watch_loop(self) -> None:
        """Two-speed always-on live screen monitor (<3% idle CPU, zero stale screenshots!):

        - Fast Track (every 350ms): 160x90 pixel diff -> writes fresh live_screen_fast.jpg (~12ms)
          and logs rolling screen-change timeline whenever >=0.8% of screen changes (popups/menus!).
        - Deep Track (cooldown 1.2s): runs dirty-rect regional OCR + deep active-window AT-SPI2
          whenever >=1.8% changes, window switches, or an action triggers refresh.
        """
        with mss.MSS() as sct:
            try:
                self.scan_once(save_image=True, sct=sct)
            except Exception:
                pass

            last_win = self._active_window
            last_ocr_ts = time.monotonic()
            last_diff_ts = time.monotonic()

            while not self._stop_event.is_set():
                if self.should_defer_ocr and self.should_defer_ocr():
                    self._stop_event.wait(0.12)
                    continue

                forced = self._force_scan_event.is_set()
                if forced:
                    self._force_scan_event.clear()

                # Instant lightweight X11 focus check (<1ms)
                cur_win = self._get_active_window_x11()
                win_switched = bool(cur_win and cur_win != last_win)
                if win_switched:
                    last_win = cur_win
                    self._record_change(f"Switched window -> {cur_win[:42]}")

                now = time.monotonic()
                should_check_diff = (now - last_diff_ts) >= 0.35

                if forced or win_switched or should_check_diff:
                    last_diff_ts = now
                    try:
                        mon = sct.monitors[1]
                        shot = sct.grab(mon)
                        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                        sw, sh = int(mon["width"]), int(mon["height"])
                        raw_thumb = np.array(img.resize((160, 90), Image.Resampling.NEAREST), dtype=np.int16)
                        thumb = self._mask_excluded_on_thumb(raw_thumb, sw, sh)

                        if win_switched or forced or self._last_thumb is None:
                            self._last_thumb = thumb
                            self.scan_once(save_image=True, dirty_rect=None, sct=sct)
                            last_ocr_ts = time.monotonic()
                        else:
                            # Fast frame update on small UI changes (>=115 thumb px = ~0.8% -> menus/dropdowns/shapes!)
                            dirty, n_changed = self._compute_dirty_rect(self._last_thumb, thumb, sw, sh, min_pixels=115)
                            if dirty is not None:
                                self._last_thumb = thumb
                                dx1, dy1, dx2, dy2 = dirty
                                cx, cy = self._get_cursor_xy()
                                self._save_fast_jpg(img, cx, cy)
                                self._bump_rev()
                                self._record_change(f"UI changed ({dx1},{dy1})-({dx2},{dy2}) in {cur_win[:30]}")

                                # Run regional OCR + deep AT-SPI2 if >=1.8% changed and 1.2s cooldown elapsed
                                if n_changed >= 260 and (now - last_ocr_ts) >= 1.2:
                                    area_ratio = ((dx2 - dx1) * (dy2 - dy1)) / max(1, sw * sh)
                                    if area_ratio < 0.48:
                                        self.scan_once(save_image=False, dirty_rect=dirty, sct=sct)
                                    else:
                                        self.scan_once(save_image=False, dirty_rect=None, sct=sct)
                                    last_ocr_ts = time.monotonic()
                    except Exception:
                        pass

                self._stop_event.wait(0.15)

    # ------------------------------------------------------------------
    # Zero-Latency RAM Queries (Used by Predictor, FastRouter, Whisper, & Antigravity)
    # ------------------------------------------------------------------
    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def get_top_tab_labels(self, limit: int = 8) -> list[str]:
        """Return currently visible tab & sidebar labels for Whisper initial_prompt biasing."""
        with self._lock:
            preferred = [e.text for e in self._elements if e.zone in ("top_tabs", "left_sidebar")]
        return preferred[:limit]

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "screen_revision": self._revision,
                "screen_width": self._screen_size[0],
                "screen_height": self._screen_size[1],
                "active_window": self._active_window,
                "live_screen_jpg": str(LIVE_SCREEN_JPG),
                "age_sec": round(max(0.0, time.monotonic() - self._last_scan_ts), 2) if self._last_scan_ts else 99.0,
                "elements": list(self._elements),
            }

    def format_prompt_context(self, query_hint: str = "", max_items: int = 44) -> str:
        """Compact shortlist of live visible UI elements, AT-SPI2 controls, & recent screen changes."""
        snap = self.get_snapshot()
        elems: list[ScreenElement] = snap["elements"]
        if not elems and LIVE_MAP_JSON.exists():
            try:
                raw = json.loads(LIVE_MAP_JSON.read_text())
                elems = [ScreenElement(**e) for e in raw.get("elements", [])]
            except Exception:
                elems = []

        # Prioritize top tabs + AT-SPI2 toolbar/controls + sidebar + query-relevant elements
        top = [e for e in elems if e.zone == "top_tabs"][:14]
        atspi_controls = [e for e in elems if e.source == "atspi" and e not in top][:14]
        side = [e for e in elems if e.zone == "left_sidebar" and e not in atspi_controls][:10]
        picked = set(id(e) for e in top + atspi_controls + side)
        rest_pool = [e for e in elems if id(e) not in picked]
        if query_hint:
            q_words = [w for w in query_hint.lower().split() if len(w) >= 3]
            rest_pool.sort(key=lambda e: -sum(1 for w in q_words if w in e.text.lower()))
        rest = rest_pool[: max(8, max_items - len(picked))]

        fast_path = LIVE_SCREEN_FAST_JPG if LIVE_SCREEN_FAST_JPG.exists() else LIVE_SCREEN_JPG
        lines = [
            f"[LIVE SCREEN rev={snap['screen_revision']} {snap['screen_width']}x{snap['screen_height']} "
            f"| Active: {snap['active_window']} | FastImage: {fast_path} | FullImage: {LIVE_SCREEN_JPG} (ruler_pad={RULER_PAD}px)]"
        ]
        now = time.monotonic()
        with self._lock:
            recent = [(now - ts, desc) for ts, desc in list(self._change_timeline)[-3:] if (now - ts) <= 20.0]
            v_objs = list(self._visual_objects)
        if recent:
            lines.append("RECENT: " + " ; ".join(f"-{age:.1f}s {desc}" for age, desc in recent))
        if v_objs:
            lines.append("VISUAL_OBJECTS: " + " | ".join(v_objs))
        if top:
            lines.append("TABS: " + " | ".join(f'"{e.text[:32]}"@({e.x},{e.y})' for e in top))
        if atspi_controls:
            lines.append("CONTROLS: " + " | ".join(f'"{e.text[:32]}"@({e.x},{e.y})' for e in atspi_controls))
        if side:
            lines.append("SIDEBAR: " + " | ".join(f'"{e.text[:32]}"@({e.x},{e.y})' for e in side))
        if rest:
            lines.append("SCREEN: " + " | ".join(f'"{e.text[:38]}"@({e.x},{e.y})' for e in rest))
        return "\n".join(lines)

    def find_candidates(self, query: str, zone_hint: str = "", threshold: float = 0.72) -> list[ScreenElement]:
        """Return ranked matching visible elements (preserves duplicates so we never guess blindly!)."""
        q = query.lower().strip()
        if not q or len(q) < 2:
            return []

        snap = self.get_snapshot()
        elems: list[ScreenElement] = snap["elements"]
        if not elems and LIVE_MAP_JSON.exists():
            try:
                raw = json.loads(LIVE_MAP_JSON.read_text())
                elems = [ScreenElement(**e) for e in raw.get("elements", [])]
            except Exception:
                return []

        scored: list[tuple[float, ScreenElement]] = []
        for el in elems:
            t = el.text.lower()
            if q == t:
                sim = 1.0
            elif q in t:
                sim = 0.86 + 0.12 * (len(q) / max(len(t), 1))
            else:
                words = [w for w in t.split() if len(w) >= 2]
                word_sim = max((difflib.SequenceMatcher(None, q, w).ratio() for w in words), default=0.0)
                full_sim = difflib.SequenceMatcher(None, q, t).ratio()
                sim = max(word_sim * 0.92, full_sim)

            if zone_hint and el.zone == zone_hint:
                sim += 0.08
            elif el.zone in ("top_tabs", "left_sidebar"):
                sim += 0.03

            if sim >= threshold:
                scored.append((sim, el))

        scored.sort(key=lambda pair: -pair[0])
        if not scored:
            return []
        # Return all candidates close to top score (so duplicate tabs with same name are detected!)
        top_s = scored[0][0]
        return [el for s, el in scored if s >= top_s - 0.04][:5]

    def find_best_element(self, query: str, zone_hint: str = "") -> ScreenElement | None:
        cands = self.find_candidates(query, zone_hint=zone_hint)
        return cands[0] if cands else None
