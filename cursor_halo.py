"""Click-Through Glowing Greeny Cursor Halo, Click Ripple, & Provisional Target Outline (PyQt5)."""

from __future__ import annotations

import json
import os
import socket
import threading
import time

from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from config import CURSOR_EVENT_SOCKET


class _CursorSignalBridge(QObject):
    fx_event = pyqtSignal(str, int, int, str)


class GreenyCursorHalo(QWidget):
    """Click-through emerald-white glowing ring following live cursor glides, clicks, and predicted targets."""

    SIZE = 92

    def __init__(self) -> None:
        super().__init__()
        self._bridge = _CursorSignalBridge()
        self._bridge.fx_event.connect(self._on_fx_event)

        self._stop_event = threading.Event()
        self._opacity = 0.0
        self._last_event_ts = 0.0
        self._ripple_progress = 1.0
        self._mode = "move"  # "move" | "click" | "provisional"

        self.setWindowTitle("Greeny Cursor Halo")
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.ToolTip
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(22)

        self._start_socket_listener()

    def _start_socket_listener(self) -> None:
        def _listen():
            sock_path = str(CURSOR_EVENT_SOCKET)
            try:
                if os.path.exists(sock_path):
                    os.unlink(sock_path)
            except Exception:
                pass
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                srv.bind(sock_path)
                srv.settimeout(0.4)
                while not self._stop_event.is_set():
                    try:
                        raw = srv.recv(512)
                    except socket.timeout:
                        continue
                    except Exception:
                        break
                    try:
                        data = json.loads(raw.decode("utf-8", errors="ignore"))
                        self._bridge.fx_event.emit(
                            str(data.get("t", "move")),
                            int(data.get("x", 0)),
                            int(data.get("y", 0)),
                            str(data.get("l", "")),
                        )
                    except Exception:
                        continue
            finally:
                srv.close()
                try:
                    os.unlink(sock_path)
                except Exception:
                    pass

        threading.Thread(target=_listen, daemon=True, name="CursorHaloSock").start()

    def _on_fx_event(self, ev_type: str, x: int, y: int, _label: str) -> None:
        if ev_type == "clear":
            self._opacity = 0.0
            self.hide()
            return
        self.move(x - self.SIZE // 2, y - self.SIZE // 2)
        self._last_event_ts = time.monotonic()
        self._opacity = 1.0
        self._mode = ev_type
        if ev_type == "click":
            self._ripple_progress = 0.0
        if not self.isVisible():
            self.show()
        self.update()

    def _tick(self) -> None:
        if not self.isVisible():
            return
        now = time.monotonic()
        changed = False

        if self._ripple_progress < 1.0:
            self._ripple_progress = min(1.0, self._ripple_progress + 0.095)
            changed = True

        hold = 0.9 if self._mode == "provisional" else 0.50
        idle = now - self._last_event_ts
        if idle > hold:
            self._opacity = max(0.0, 1.0 - (idle - hold) / 0.35)
            changed = True
            if self._opacity <= 0.02:
                self.hide()
                return

        if changed:
            self.update()

    def paintEvent(self, _event) -> None:
        if self._opacity <= 0.02:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        c = self.SIZE // 2

        if self._mode == "provisional":
            # Quiet dashed emerald-white outline while predicting target mid-speech!
            pen = QPen(QColor(110, 231, 183, int(190 * self._opacity)), 2.0, Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(QColor(16, 185, 129, int(28 * self._opacity)))
            painter.drawEllipse(c - 18, c - 18, 36, 36)
            return

        # Luminous emerald-white active cursor halo
        painter.setPen(QPen(QColor(52, 211, 153, int(195 * self._opacity)), 2.4))
        painter.setBrush(QColor(16, 185, 129, int(34 * self._opacity)))
        painter.drawEllipse(c - 14, c - 14, 28, 28)

        painter.setPen(QPen(QColor(255, 255, 255, int(235 * self._opacity)), 1.8))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(c - 6, c - 6, 12, 12)

        if self._ripple_progress < 1.0:
            r = int(10 + self._ripple_progress * 32)
            r_alpha = int(240 * (1.0 - self._ripple_progress))
            painter.setPen(QPen(QColor(167, 243, 208, r_alpha), 3.0))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(c - r, c - r, r * 2, r * 2)

    def shutdown(self) -> None:
        self._stop_event.set()
        self._timer.stop()
        self.hide()
        self.close()
