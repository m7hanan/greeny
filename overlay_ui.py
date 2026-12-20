"""Greeny — Minimal 52px Top-Center Luminous Green+White Floating Orb UI.

Design & Architecture:
- Ultra-minimal 52px glowing circular orb (88x88 soft-aura canvas) positioned at top-center.
- Freely draggable anywhere on screen using Qt startDragDistance(); persists custom position
  and clamps safely to active monitor bounds.
- Dynamic Green + White Blended Light Physics (60 FPS when active, throttled ~15 FPS when calm).
- Auto-fading click-through micro whisper toast underneath the orb.
- Click orb for clean dark-glass menu: Mic Toggle, Wake Word Mode ("Hey Greeny"), Voice Reply
  (English / Tamil / Tanglish), Quick Type, Live Log & Latency, Settings, Reset Position, Quit.
"""

from __future__ import annotations

import asyncio
import fcntl
import math
import os
import socket
import threading
import time
from pathlib import Path

from config import (
    IPC_SOCKET_PATH,
    LOCK_FILE_PATH,
    GreenyConfig,
    configure_qt_plugin_path,
    is_wayland_session,
)

configure_qt_plugin_path()

from PyQt5.QtCore import QObject, QPoint, QPointF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QRadialGradient
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_engine import AgentEvent, CommandResult, GreenyAgentOrchestrator
from cursor_halo import GreenyCursorHalo
from desktop_control import LinuxDesktopController, emit_cursor_fx
from execution_controller import ExecutionController
from intent_grammar import SpeculativePredictor, is_exact_stop, is_partial_complete_reversible, parse_command_grammar
from screen_watcher import LiveScreenWatcher
from telemetry import TelemetryRecorder, TurnMetrics
from voice_engine import (
    StreamingTranscriptEvent,
    VoiceEngine,
    has_wake_word,
    is_hallucination_or_filler,
    strip_wake_word,
)


class SettingsDialog(QDialog):
    """Settings modal for streaming GPU STT, Antigravity model, optional Jarvis voice, and safety."""

    MODELS = [
        "gemini-4-hydrogen-low",
        "gemini-helium-low",
        "gemini-4-carbon-low",
        "gemini-4-neon-low",
        "gemini-4-neon-high",
        "claude-sonnet-5-5-low",
        "",
    ]

    def __init__(self, config: GreenyConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Greeny — Settings")
        self.setMinimumWidth(460)
        self.setStyleSheet(
            """
            QDialog { background-color: #0b1220; color: #e2e8f0; }
            QLabel { color: #cbd5e1; font-size: 13px; }
            QComboBox, QLineEdit {
                background-color: #162235; color: #f8fafc;
                border: 1px solid #2b3d57; border-radius: 6px; padding: 6px;
            }
            QCheckBox { color: #e2e8f0; spacing: 8px; }
            QPushButton {
                background-color: #10b981; color: #04130e; border: none;
                border-radius: 6px; padding: 6px 14px; font-weight: bold;
            }
            QPushButton:hover { background-color: #34d399; }
            """
        )

        layout = QFormLayout(self)

        self.stt_cb = QComboBox()
        self.stt_cb.addItems(["hybrid_cuda", "whisper_cuda", "google", "auto"])
        self.stt_cb.setCurrentText(config.stt_engine)
        layout.addRow("Speech Engine (Recommended=hybrid_cuda):", self.stt_cb)

        self.wmodel_cb = QComboBox()
        self.wmodel_cb.addItems(["auto", "small", "base", "tiny"])
        self.wmodel_cb.setCurrentText(config.whisper_model)
        layout.addRow("Whisper Model ('auto'=small GPU / base CPU):", self.wmodel_cb)

        self.wlang_cb = QComboBox()
        self.wlang_cb.addItems(["en", "ta", ""])
        self.wlang_cb.setCurrentText(config.whisper_language)
        layout.addRow("Speech Input ('en'=English, 'ta'=Tamil, ''=Auto):", self.wlang_cb)

        self.model_cb = QComboBox()
        self.model_cb.setEditable(True)
        self.model_cb.addItems(self.MODELS)
        self.model_cb.setCurrentText(config.model)
        layout.addRow("Antigravity Model:", self.model_cb)

        self.reply_cb = QComboBox()
        self.reply_cb.addItems(["english", "tamil", "tanglish"])
        self.reply_cb.setCurrentText(config.reply_style)
        layout.addRow("Reply & Voice Language:", self.reply_cb)

        self.tts_mode_cb = QComboBox()
        self.tts_mode_cb.addItems(["off", "smart", "always"])
        self.tts_mode_cb.setCurrentText(config.tts_mode)
        layout.addRow("Voice Reply Mode (Default=off):", self.tts_mode_cb)

        self.en_voice_cb = QComboBox()
        self.en_voice_cb.addItems(["en-IN-PrabhatNeural", "en-GB-RyanNeural", "en-US-GuyNeural"])
        self.en_voice_cb.setCurrentText(config.tts_voice_english)
        layout.addRow("Reply Voice (English & Tanglish):", self.en_voice_cb)

        self.ta_voice_cb = QComboBox()
        self.ta_voice_cb.addItems(["ta-IN-ValluvarNeural", "ta-IN-PallaviNeural"])
        self.ta_voice_cb.setCurrentText(config.tts_voice_tamil)
        layout.addRow("Reply Voice (Tamil):", self.ta_voice_cb)

        self.wake_chk = QCheckBox("Wake Word Mode: require 'Hey Greeny' (ignores room/video audio)")
        self.wake_chk.setChecked(config.wake_word_only)
        layout.addRow("", self.wake_chk)

        self.pred_chk = QCheckBox("Predict-While-Speaking (resolve target mid-speech)")
        self.pred_chk.setChecked(config.predict_while_speaking)
        layout.addRow("", self.pred_chk)

        self.halo_chk = QCheckBox("Show glowing Greeny Cursor Halo & click ripples")
        self.halo_chk.setChecked(config.cursor_halo_enabled)
        layout.addRow("", self.halo_chk)

        self.safe_chk = QCheckBox("Confirm before dangerous shell commands")
        self.safe_chk.setChecked(config.confirm_dangerous_actions)
        layout.addRow("", self.safe_chk)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def apply_to_config(self) -> None:
        self.config.stt_engine = self.stt_cb.currentText()  # type: ignore[assignment]
        self.config.whisper_model = self.wmodel_cb.currentText()
        self.config.whisper_language = self.wlang_cb.currentText()
        self.config.language = "ta-IN" if self.config.whisper_language == "ta" else "en-IN"
        self.config.model = self.model_cb.currentText().strip()
        self.config.reply_style = self.reply_cb.currentText()  # type: ignore[assignment]
        self.config.tts_mode = self.tts_mode_cb.currentText()  # type: ignore[assignment]
        self.config.tts_enabled = self.config.tts_mode != "off"
        self.config.tts_voice_english = self.en_voice_cb.currentText()
        self.config.tts_voice_tamil = self.ta_voice_cb.currentText()
        self.config.wake_word_only = self.wake_chk.isChecked()
        self.config.predict_while_speaking = self.pred_chk.isChecked()
        self.config.cursor_halo_enabled = self.halo_chk.isChecked()
        self.config.confirm_dangerous_actions = self.safe_chk.isChecked()
        self.config.save()


class ActivityLogWindow(QDialog):
    """On-demand sleek dark floating log & live p50/p95 telemetry inspector (hidden by default)."""

    def __init__(self, telemetry: TelemetryRecorder, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.telemetry = telemetry
        self.setWindowTitle("Greeny — Live Activity & Latency")
        self.resize(520, 340)
        self.setStyleSheet(
            """
            QDialog { background-color: #09101d; color: #e2e8f0; }
            QLabel { color: #34d399; font-size: 11.5px; font-weight: bold; }
            QTextEdit {
                background-color: #050a14; color: #e2e8f0;
                border: 1px solid #1e293b; border-radius: 10px; padding: 8px; font-size: 12px;
            }
            QPushButton {
                background-color: #1e293b; color: #cbd5e1; border: none;
                border-radius: 6px; padding: 5px 12px; font-size: 11px;
            }
            QPushButton:hover { background-color: #334155; color: white; }
            """
        )
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.stats_lbl = QLabel("Latency p50/p95: waiting for commands...")
        top.addWidget(self.stats_lbl)
        top.addStretch()
        clr = QPushButton("Clear")
        clr.clicked.connect(lambda: self.view.clear())
        top.addWidget(clr)
        layout.addLayout(top)

        self.view = QTextEdit()
        self.view.setReadOnly(True)
        layout.addWidget(self.view)

    def append_line(self, kind: str, text: str) -> None:
        colors = {"user": "#7dd3fc", "partial": "#94a3b8", "tool": "#fbbf24", "assistant": "#34d399", "error": "#f87171", "status": "#cbd5e1"}
        icons = {"user": "🗣️", "partial": "〰️", "tool": "🖱️", "assistant": "✦", "error": "⚠️", "status": "ℹ️"}
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
        self.view.append(f"<span style='color:{colors.get(kind, '#e2e8f0')}; font-weight:bold;'>{icons.get(kind, '•')}</span> {safe}")
        st = self.telemetry.percentiles()
        if st["count"] > 0:
            self.stats_lbl.setText(f"⚡ E2E Latency (n={st['count']}): p50={st['p50_ms']}ms | p95={st['p95_ms']}ms")


class WhisperToast(QWidget):
    """Tiny click-through auto-fading 1-line status pill directly below the 52px orb."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.ToolTip
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.lbl = QLabel("")
        self.lbl.setStyleSheet(
            """
            QLabel {
                background-color: rgba(8, 16, 28, 215);
                color: #ecfdf5;
                border: 1px solid rgba(52, 211, 153, 140);
                border-radius: 12px;
                padding: 4px 12px;
                font-family: 'Ubuntu', 'DejaVu Sans', sans-serif;
                font-size: 11.5px;
                font-weight: 500;
            }
            """
        )
        layout.addWidget(self.lbl)

        self._hide_timer = QTimer(self)
        self._hide_timer.setSingleShot(True)
        self._hide_timer.timeout.connect(self.hide)

    def flash(self, anchor_center_x: int, anchor_bottom_y: int, text: str, duration_ms: int = 2200) -> None:
        short = text.strip()
        if len(short) > 64:
            short = short[:61] + "..."
        self.lbl.setText(short)
        self.adjustSize()
        screen = QApplication.primaryScreen().availableGeometry()
        x = max(screen.x() + 8, min(anchor_center_x - self.width() // 2, screen.right() - self.width() - 8))
        y = min(anchor_bottom_y + 2, screen.bottom() - self.height() - 8)
        self.move(x, y)
        self.show()
        self._hide_timer.start(duration_ms)


class BridgeSignals(QObject):
    mic_level = pyqtSignal(float)
    speech_active = pyqtSignal(bool)
    action_state = pyqtSignal(bool, str)
    toast_msg = pyqtSignal(str, int)
    log_entry = pyqtSignal(str, str)
    ipc_command = pyqtSignal(str)
    confirm_requested = pyqtSignal(str, str)
    overlay_visibility = pyqtSignal(bool)
    tts_state_changed = pyqtSignal(bool)
    reply_style_changed = pyqtSignal(str)
    wake_mode_changed = pyqtSignal(bool)


class GreenyOverlayWindow(QWidget):
    """Minimal 52px Top-Center Luminous Emerald-Green + Pure-White Floating Orb."""

    CANVAS_SIZE = 88  # Transparent aura margin around 52px glowing orb core
    ORB_DIAMETER = 52

    def __init__(self, config: GreenyConfig | None = None) -> None:
        super().__init__()
        self.config = config or GreenyConfig.load()
        self.signals = BridgeSignals()

        # Drag vs Click disambiguation
        self._press_global_pos: QPoint | None = None
        self._press_win_pos: QPoint | None = None
        self._is_dragging = False

        # Live luminous animation state
        self._live_enabled = self.config.always_live
        self._is_hearing = False
        self._is_acting = False
        self._mic_rms = 0.0
        self._smooth_energy = 0.0
        self._phase = 0.0
        self._frame_counter = 0

        # Concurrency & safety state
        self._confirm_event = threading.Event()
        self._confirm_result = False
        self._ipc_stop = threading.Event()
        self._ai_gen = 0
        self._ai_gen_lock = threading.Lock()
        self._ai_worker_active = False
        self._pending_ai_item: tuple[int, str, int, int, TurnMetrics] | None = None
        self._screen_count = 0

        # Core Greeny Subsystems
        self.telemetry = TelemetryRecorder()
        self.cursor_halo = GreenyCursorHalo() if self.config.cursor_halo_enabled else None
        self.toast = WhisperToast()
        self.log_dialog = ActivityLogWindow(self.telemetry)

        self.desktop = LinuxDesktopController(
            config=self.config,
            confirm_callback=self._threadsafe_confirm,
            overlay_visibility_callback=lambda vis: self.signals.overlay_visibility.emit(vis),
        )
        self.actor = ExecutionController(desktop=self.desktop, config=self.config)
        self.actor.start_rpc_server()

        # ScreenWatcher wired to defer OCR when Voice Final is decoding + bump Actor revision!
        self.voice = VoiceEngine(
            config=self.config,
            dynamic_labels_provider=lambda: self.screen_watcher.get_top_tab_labels(8),
            completeness_checker=is_partial_complete_reversible,
        )
        self.screen_watcher = LiveScreenWatcher(
            on_update=self._on_screen_watcher_update,
            should_defer_ocr=lambda: self.voice.is_final_decode_pending,
            on_revision_bump=self.actor.bump_screen_revision,
        )
        self.predictor = SpeculativePredictor(screen_watcher=self.screen_watcher)
        self.agent = GreenyAgentOrchestrator(
            config=self.config,
            desktop=self.desktop,
            actor=self.actor,
            screen_watcher=self.screen_watcher,
            predictor=self.predictor,
            on_event=self._on_agent_event,
        )

        # Persistent background asyncio event loop
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="AsyncLoop")
        self._loop_thread.start()

        self._init_ui()
        self._connect_signals()
        self._start_ipc_server()
        self._sync_orb_exclusion()

        # Start Live Screen Watcher + Streaming GPU Whisper + Warm Antigravity concurrently!
        self.screen_watcher.start()
        threading.Thread(target=self._warmup_and_start_voice, daemon=True, name="VoiceBoot").start()
        asyncio.run_coroutine_threadsafe(self._prewarm_agent(), self._loop)

    # ------------------------------------------------------------------
    # Minimal 52px Luminous Green+White Orb Setup & 60 FPS Glow Renderer
    # ------------------------------------------------------------------
    def _init_ui(self) -> None:
        self.setWindowTitle("Greeny Orb")
        self.setFixedSize(self.CANVAS_SIZE, self.CANVAS_SIZE)
        # Qt.ToolTip ensures it floats cleanly on top without creating extra taskbar tabs!
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.ToolTip)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Greeny • Click: Options Menu • Drag: Move • Ctrl+Alt+Space: Mic Toggle")

        self._restore_or_center_position()

        # 60 Hz animation timer (automatically skips frames down to ~15 Hz when calm idle!)
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate_tick)
        self._anim_timer.start(16)

    def _restore_or_center_position(self) -> None:
        screen = QApplication.primaryScreen().availableGeometry()
        if self.config.orb_x >= 0 and self.config.orb_y >= 0:
            x = max(screen.x(), min(self.config.orb_x, screen.right() - self.CANVAS_SIZE))
            y = max(screen.y(), min(self.config.orb_y, screen.bottom() - self.CANVAS_SIZE))
        else:
            # Top-center of screen!
            x = screen.x() + (screen.width() - self.CANVAS_SIZE) // 2
            y = screen.y() + 6
        self.move(x, y)

    def _reset_position_top_center(self) -> None:
        self.config.orb_x = -1
        self.config.orb_y = -1
        self.config.save()
        self._restore_or_center_position()
        self._sync_orb_exclusion()

    def _sync_orb_exclusion(self) -> None:
        """Mask orb & whisper-toast zone from LiveScreenWatcher so it never triggers dirty-rect OCR."""
        pos = self.pos()
        # Exclude orb (88x88) + toast strip below orb
        self.screen_watcher.set_excluded_rects([
            (pos.x(), pos.y(), self.CANVAS_SIZE, self.CANVAS_SIZE),
            (max(0, pos.x() - 140), pos.y() + self.CANVAS_SIZE, 368, 42),
        ])

    def _animate_tick(self) -> None:
        self._frame_counter += 1
        active = self._is_hearing or self._is_acting

        # Throttle idle redraws to ~15 FPS to keep CPU whisper-quiet; full 60 FPS when speaking/acting!
        if not active and (self._frame_counter % 4 != 0):
            return

        dt_step = 0.09 if active else 0.14
        self._phase += dt_step

        # Smooth exponential energy envelope for organic bright/low luminous breathing
        if not self._live_enabled:
            target_e = 0.06
        elif self._is_acting:
            # Rhythmic bright <-> low luminous working pulse!
            target_e = 0.58 + 0.42 * (0.5 + 0.5 * math.sin(self._phase * 2.1))
        elif self._is_hearing:
            # Live voice-reactive brightness!
            target_e = max(0.45, min(1.0, 0.38 + self._mic_rms * 0.85))
        else:
            # Calm emerald-white breathing idle glow
            target_e = 0.22 + 0.10 * (0.5 + 0.5 * math.sin(self._phase * 0.65))

        alpha = 0.30 if active else 0.18
        self._smooth_energy += (target_e - self._smooth_energy) * alpha
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        cx = self.CANVAS_SIZE / 2.0
        cy = self.CANVAS_SIZE / 2.0
        e = max(0.0, min(1.0, self._smooth_energy))

        if not self._live_enabled:
            # Quiet dim muted orb
            r_muted = self.ORB_DIAMETER * 0.44
            grad = QRadialGradient(QPointF(cx, cy), r_muted)
            grad.setColorAt(0.0, QColor(200, 215, 225, 110))
            grad.setColorAt(0.7, QColor(51, 65, 85, 165))
            grad.setColorAt(1.0, QColor(15, 23, 42, 0))
            painter.setPen(Qt.NoPen)
            painter.setBrush(grad)
            painter.drawEllipse(QPointF(cx, cy), r_muted, r_muted)
            return

        # 1. Outer soft emerald-green luminous aura (expands dynamically with speech/action brightness!)
        aura_r = (self.ORB_DIAMETER * 0.54) + (15.0 * e)
        aura = QRadialGradient(QPointF(cx, cy), aura_r)
        aura.setColorAt(0.0, QColor(236, 253, 245, int(170 + 75 * e)))
        aura.setColorAt(0.42, QColor(52, 211, 153, int(115 + 115 * e)))
        aura.setColorAt(0.74, QColor(16, 185, 129, int(45 + 75 * e)))
        aura.setColorAt(1.0, QColor(16, 185, 129, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(aura)
        painter.drawEllipse(QPointF(cx, cy), aura_r, aura_r)

        # 2. Main 52px glowing orb body (rich green + pure-white light blend!)
        core_r = (self.ORB_DIAMETER / 2.0) * (0.94 + 0.08 * e)
        # Subtle off-center specular highlight makes it look like living glass light!
        hl_x = cx - core_r * 0.18
        hl_y = cy - core_r * 0.20
        body = QRadialGradient(QPointF(hl_x, hl_y), core_r * 1.15)
        body.setColorAt(0.0, QColor(255, 255, 255, int(235 + 20 * e)))
        body.setColorAt(0.32, QColor(209, 250, 229, int(215 + 35 * e)))
        body.setColorAt(0.68, QColor(16, 185, 129, int(210 + 40 * e)))
        body.setColorAt(0.92, QColor(6, 95, 70, int(190 + 45 * e)))
        body.setColorAt(1.0, QColor(16, 185, 129, 0))
        painter.setBrush(body)
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)

        # 3. Inner radiant pure-white light core (flares brilliantly while speaking/acting, dims when calm!)
        inner_r = core_r * (0.36 + 0.34 * e)
        inner = QRadialGradient(QPointF(cx, cy), inner_r)
        inner.setColorAt(0.0, QColor(255, 255, 255, int(180 + 75 * e)))
        inner.setColorAt(0.55, QColor(236, 253, 245, int(95 + 120 * e)))
        inner.setColorAt(1.0, QColor(52, 211, 153, 0))
        painter.setBrush(inner)
        painter.drawEllipse(QPointF(cx, cy), inner_r, inner_r)

    # ------------------------------------------------------------------
    # Drag vs Click Disambiguation & Minimal Right-Click Menu
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._press_global_pos = event.globalPos()
            self._press_win_pos = self.pos()
            self._is_dragging = False
            event.accept()
        elif event.button() == Qt.RightButton:
            self._show_context_menu(event.globalPos())
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.LeftButton and self._press_global_pos is not None and self._press_win_pos is not None:
            delta = event.globalPos() - self._press_global_pos
            if not self._is_dragging and delta.manhattanLength() >= QApplication.startDragDistance():
                self._is_dragging = True
            if self._is_dragging:
                screen = QApplication.primaryScreen().availableGeometry()
                nx = max(screen.x(), min(self._press_win_pos.x() + delta.x(), screen.right() - self.CANVAS_SIZE))
                ny = max(screen.y(), min(self._press_win_pos.y() + delta.y(), screen.bottom() - self.CANVAS_SIZE))
                self.move(nx, ny)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            if self._is_dragging:
                # Persist moved orb position & update ScreenWatcher exclusion mask!
                self.config.orb_x = self.pos().x()
                self.config.orb_y = self.pos().y()
                self.config.save()
                self._sync_orb_exclusion()
            else:
                # Left-click the glowing green-white circle -> opens clean Options Menu!
                anchor = self.mapToGlobal(QPoint(self.CANVAS_SIZE // 2, self.CANVAS_SIZE - 6))
                self._show_context_menu(anchor)
            self._press_global_pos = None
            self._press_win_pos = None
            self._is_dragging = False
            event.accept()

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #0b1220; color: #e2e8f0;
                border: 1px solid #1e3a34; border-radius: 10px; padding: 6px;
            }
            QMenu::item { padding: 6px 14px; border-radius: 6px; }
            QMenu::item:selected { background-color: #064e3b; color: #ecfdf5; }
            """
        )

        mic_act = QAction("🎙️ Greeny Mic: ON  (Click to Mute)" if self._live_enabled else "🎙️ Greeny Mic: MUTED  (Click to Enable)", self)
        mic_act.triggered.connect(self.toggle_live_mic)
        menu.addAction(mic_act)

        wake_act = QAction(
            "🟢 Wake Word: 'Hey Greeny' Only  (Click for Always-Live)"
            if self.config.wake_word_only
            else "👂 Mode: Always-Live  (Click for 'Hey Greeny' Wake Word)",
            self,
        )
        wake_act.triggered.connect(lambda: self._apply_wake_mode(not self.config.wake_word_only))
        menu.addAction(wake_act)

        if self._is_acting:
            stop_act = QAction("■ STOP Current Action", self)
            stop_act.triggered.connect(self.stop_current_action)
            menu.addAction(stop_act)

        tts_on = self.config.tts_enabled and self.config.tts_mode != "off"
        tts_act = QAction(
            f"🔊 Voice Reply: ON ({self.config.reply_style.title()})" if tts_on else "🔇 Voice Reply: OFF (Enable Voice)",
            self,
        )
        tts_act.triggered.connect(self.toggle_voice_reply)
        menu.addAction(tts_act)

        # Reply Voice & Text Language Submenu (English default / Tamil / Tanglish)
        lang_menu = menu.addMenu(f"🗣️ Reply Language: {self.config.reply_style.title()}")
        lang_menu.setStyleSheet(menu.styleSheet())
        for code, title in (("english", "English (Default)"), ("tamil", "Tamil (தமிழ்)"), ("tanglish", "Tanglish")):
            prefix = "✓ " if self.config.reply_style == code else "   "
            act = QAction(f"{prefix}{title}", self)
            act.triggered.connect(lambda _checked=False, c=code: self._apply_reply_style(c))
            lang_menu.addAction(act)

        # Speech Input Language Submenu (English default / Tamil+Tanglish / Auto)
        in_label = "English" if self.config.whisper_language == "en" else ("Tamil+Tanglish" if self.config.whisper_language == "ta" else "Auto")
        in_menu = menu.addMenu(f"🎧 Speak In: {in_label}")
        in_menu.setStyleSheet(menu.styleSheet())
        for wcode, gcode, title in (
            ("en", "en-IN", "English (Default • Fastest)"),
            ("ta", "ta-IN", "Tamil + Tanglish"),
            ("", "en-IN", "Auto (EN + TA)"),
        ):
            prefix = "✓ " if self.config.whisper_language == wcode else "   "
            act = QAction(f"{prefix}{title}", self)
            act.triggered.connect(lambda _checked=False, wc=wcode, gc=gcode: self._apply_input_language(wc, gc))
            in_menu.addAction(act)

        menu.addSeparator()

        type_act = QAction("⌨️ Type Command...", self)
        type_act.triggered.connect(self._prompt_type_command)
        menu.addAction(type_act)

        log_act = QAction(f"📋 Live Log & Latency (Screen: {self._screen_count})", self)
        log_act.triggered.connect(self._show_log_window)
        menu.addAction(log_act)

        set_act = QAction("⚙ Settings", self)
        set_act.triggered.connect(self._open_settings)
        menu.addAction(set_act)

        rst_act = QAction("🎯 Reset Position (Top-Center)", self)
        rst_act.triggered.connect(self._reset_position_top_center)
        menu.addAction(rst_act)

        menu.addSeparator()

        quit_act = QAction("✕ Quit Greeny", self)
        quit_act.triggered.connect(self.close)
        menu.addAction(quit_act)

        menu.exec_(global_pos)

    def _prompt_type_command(self) -> None:
        text, ok = QInputDialog.getText(self, "Greeny Command", "Type command (English / Tamil / Tanglish):")
        if ok and text.strip():
            now = time.monotonic()
            ev = StreamingTranscriptEvent(
                text=text.strip(), is_final=True, utterance_id=0,
                speech_start_ts=now, last_speech_ts=now, endpoint_ts=now, decoded_ts=now, decode_ms=0.0,
            )
            threading.Thread(target=self._on_final_transcript, args=(ev,), daemon=True).start()

    def _show_log_window(self) -> None:
        self.log_dialog.show()
        self.log_dialog.raise_()
        self.log_dialog.activateWindow()

    def _open_settings(self) -> None:
        self.voice.pause_listening()
        dlg = SettingsDialog(self.config, self)
        if dlg.exec_() == QDialog.Accepted:
            dlg.apply_to_config()
            asyncio.run_coroutine_threadsafe(self._restart_agent(), self._loop)
            self._show_toast("Settings saved", 1600)
        if self._live_enabled:
            self.voice.resume_listening()

    # ------------------------------------------------------------------
    # Signals & Whisper Toast
    # ------------------------------------------------------------------
    def _connect_signals(self) -> None:
        self.signals.mic_level.connect(self._on_mic_level)
        self.signals.speech_active.connect(self._on_speech_state)
        self.signals.action_state.connect(self._on_action_state)
        self.signals.toast_msg.connect(self._show_toast)
        self.signals.log_entry.connect(self.log_dialog.append_line)
        self.signals.ipc_command.connect(self._handle_ipc_command)
        self.signals.confirm_requested.connect(self._show_confirm_dialog)
        self.signals.overlay_visibility.connect(self.setVisible)
        self.signals.tts_state_changed.connect(self._apply_tts_toggle)
        self.signals.reply_style_changed.connect(self._apply_reply_style)
        self.signals.wake_mode_changed.connect(self._apply_wake_mode)

    def _on_mic_level(self, lvl: float) -> None:
        self._mic_rms = lvl

    def _on_speech_state(self, hearing: bool) -> None:
        self._is_hearing = hearing

    def _on_action_state(self, acting: bool, text: str) -> None:
        self._is_acting = acting
        if text:
            self._show_toast(text, 2200)

    def _show_toast(self, text: str, duration_ms: int = 2000) -> None:
        cx = self.pos().x() + self.CANVAS_SIZE // 2
        by = self.pos().y() + self.CANVAS_SIZE
        self.toast.flash(cx, by, text, duration_ms)

    def _on_screen_watcher_update(self, count: int, _win: str, _rev: int) -> None:
        self._screen_count = count

    # ------------------------------------------------------------------
    # Boot & Streaming Full-Duplex Voice + Predict-While-Speaking Pipeline
    # ------------------------------------------------------------------
    def _warmup_and_start_voice(self) -> None:
        if is_wayland_session():
            self.signals.log_entry.emit(
                "error",
                "Wayland session detected — Greeny requires an X11 session for cursor & window control.",
            )
            self.signals.toast_msg.emit("⚠️ Wayland detected (use X11 session)", 3500)
        else:
            self.signals.toast_msg.emit("⚡ Warming Greeny Voice...", 2500)
        try:
            info = self.voice.warmup_models()
            self.signals.log_entry.emit("status", f"Streaming Voice Ready: {info} + CPU Silero VAD")
            mode_txt = "Say 'Hey Greeny'" if self.config.wake_word_only else "Live"
            self.signals.toast_msg.emit(f"● Greeny {mode_txt}", 1800)
        except Exception as exc:
            self.signals.log_entry.emit("error", f"Voice warmup: {exc}")

        if not self._live_enabled:
            self.voice.pause_listening()
        else:
            self.voice.resume_listening()

        self.voice.run_streaming_listener(
            on_final=self._on_final_transcript,
            on_partial=self._on_partial_transcript,
            on_level=lambda lvl: self.signals.mic_level.emit(lvl),
            on_speech_state=lambda active: self.signals.speech_active.emit(active),
        )

    async def _prewarm_agent(self) -> None:
        await self.agent.prewarm()
        self.signals.log_entry.emit("status", f"Greeny Antigravity agent ({self.config.custom_agent_name}) pre-warmed!")

    async def _restart_agent(self) -> None:
        await self.agent.close()
        await self.agent.prewarm()

    def _on_partial_transcript(self, ev: StreamingTranscriptEvent) -> None:
        """Runs WHILE USER IS STILL SPEAKING!

        1) Independent Instant STOP check ONLY on exact clean STOP phrases (works even in wake-word mode!)
        2) Predict-While-Speaking: resolves target coordinates & shows quiet provisional outline!
        """
        text = ev.text.strip()
        if not text or is_hallucination_or_filler(text):
            return

        # 1. Independent zero-wait spoken STOP ALWAYS active!
        if is_exact_stop(text):
            self.stop_current_action()
            return

        # If Wake-Word Mode is ON, ignore partials that don't start with "Hey Greeny" / "Greeny"
        if self.config.wake_word_only and not has_wake_word(text):
            return

        self.signals.toast_msg.emit(f"〰️ {text}", 1400)

        parsed = parse_command_grammar(text)
        # 2. Negation mid-speech ("click pannaadha") -> clear provisional outline immediately!
        if parsed.negated:
            self.predictor.clear()
            emit_cursor_fx("clear", 0, 0)
            return

        # 3. Speculative Target Prediction (NO click, NO focus change yet!)
        pred = self.predictor.on_partial(ev.utterance_id, text, self.screen_watcher.revision)
        if pred is not None and pred.element is not None and pred.hits >= 1:
            emit_cursor_fx("provisional", pred.element.x, pred.element.y, pred.element.text)
            self.signals.log_entry.emit(
                "partial",
                f"Predicted '{pred.element.text}'@({pred.element.x},{pred.element.y}) while speaking",
            )

    def _finish_reflex(self, reflex: CommandResult, metrics: TurnMetrics) -> None:
        metrics.action_done_ts = time.monotonic()
        metrics.predicted_hit = reflex.predicted_hit
        metrics.target_ready_ts = reflex.target_ready_ts
        metrics.route = "predicted_click" if reflex.predicted_hit else (reflex.control_signal or "reflex")

        if reflex.control_signal == "stop":
            self.stop_current_action()
            metrics.outcome = "cancelled"
            self.telemetry.record(metrics)
            return
        if reflex.control_signal == "negated":
            emit_cursor_fx("clear", 0, 0)
            metrics.outcome = "negated"
            self.telemetry.record(metrics)
            self.signals.toast_msg.emit("✕ Cancelled (negated)", 1500)
            return
        if reflex.control_signal == "tts_on":
            self.signals.tts_state_changed.emit(True)
            self.telemetry.record(metrics)
            return
        if reflex.control_signal == "tts_off":
            self.signals.tts_state_changed.emit(False)
            self.telemetry.record(metrics)
            return
        if reflex.control_signal in ("reply_english", "reply_tamil", "reply_tanglish"):
            style = reflex.control_signal.replace("reply_", "")
            self.signals.reply_style_changed.emit(style)
            self.telemetry.record(metrics)
            return
        if reflex.control_signal in ("wake_on", "wake_off"):
            self.signals.wake_mode_changed.emit(reflex.control_signal == "wake_on")
            self.telemetry.record(metrics)
            return

        summary = self.telemetry.record(metrics)
        e2e = summary.get("e2e_from_last_speech_ms")
        ms_str = f"{e2e:.0f}ms" if e2e is not None else f"{int(reflex.elapsed_sec * 1000)}ms"
        self.voice.play_done_tick()
        self.signals.action_state.emit(self.agent.is_ai_acting, f"⚡ {ms_str} • {reflex.reply_text}")
        if reflex.should_speak and reflex.reply_text:
            asyncio.run_coroutine_threadsafe(self.voice.speak_async(reflex.reply_text), self._loop)

    def _on_final_transcript(self, ev: StreamingTranscriptEvent) -> None:
        """Validated final utterance -> Fast Local Reflex (<30ms) or Warm Serialized Antigravity Execution."""
        text = ev.text.strip()
        if not text or is_hallucination_or_filler(text):
            return

        # Enforce "Hey Greeny" Wake-Word Mode when enabled (STOP & wake_off ALWAYS allowed!)
        if self.config.wake_word_only and ev.utterance_id > 0:
            low_chk = text.lower().strip(" .,!?")
            bypass = is_exact_stop(text) or any(
                p in low_chk for p in ("wake word off", "disable wake word", "always listen", "always live mode")
            )
            if not bypass:
                if not has_wake_word(text):
                    return
                stripped = strip_wake_word(text)
                if not stripped or is_hallucination_or_filler(stripped):
                    self.voice.play_chime()
                    self.signals.toast_msg.emit("🟢 Listening...", 1200)
                    return
                text = stripped

        task_id = self.actor.issue_task_id()
        metrics = TurnMetrics(
            task_id=task_id,
            transcript=text,
            speech_start_ts=ev.speech_start_ts,
            last_speech_ts=ev.last_speech_ts,
            endpoint_ts=ev.endpoint_ts,
            final_stt_ts=ev.decoded_ts,
            action_start_ts=time.monotonic(),
        )

        # Tier 1A: Deterministic Local Reflex on fast GPU Whisper transcript (~180ms + <30ms!)
        reflex = self.agent.try_instant_reflex(text, utterance_id=ev.utterance_id, task_id=task_id)
        if reflex is not None:
            self.signals.log_entry.emit("user", f"{text}  [GPU {ev.decode_ms:.0f}ms]")
            self.signals.toast_msg.emit(f"🗣️ {text}", 1800)
            self._finish_reflex(reflex, metrics)
            return

        # Hybrid Cloud Refinement:
        # - In Tamil input mode ('ta'), always refine colloquial Tamil via ta-IN (~99% accurate).
        # - In English default mode ('en'), local RTX 2050 Whisper small is ALREADY crisp in ~150ms,
        #   so only refine via cloud en-IN if Whisper confidence was low (avg_logprob < -0.58)!
        needs_refine = (
            self.config.stt_engine in ("hybrid_cuda", "auto")
            and ev.audio_f32 is not None
            and (self.config.whisper_language == "ta" or ev.avg_logprob < -0.58)
        )
        if needs_refine and ev.audio_f32 is not None:
            t_ref = time.monotonic()
            refined = self.voice.refine_speech_in_ram(ev.audio_f32)
            ref_ms = (time.monotonic() - t_ref) * 1000.0
            if refined and not is_hallucination_or_filler(refined):
                text = refined
                metrics.transcript = text
                metrics.final_stt_ts = time.monotonic()
                metrics.action_start_ts = metrics.final_stt_ts
                self.signals.log_entry.emit("user", f"{text}  [{self.config.language} {ev.decode_ms + ref_ms:.0f}ms]")
                self.signals.toast_msg.emit(f"🗣️ {text}", 1800)
                reflex2 = self.agent.try_instant_reflex(text, utterance_id=ev.utterance_id, task_id=task_id)
                if reflex2 is not None:
                    self._finish_reflex(reflex2, metrics)
                    return
            else:
                self.signals.log_entry.emit("user", f"{text}  [GPU {ev.decode_ms:.0f}ms]")
                self.signals.toast_msg.emit(f"🗣️ {text}", 1800)
        else:
            self.signals.log_entry.emit("user", f"{text}  [GPU {ev.decode_ms:.0f}ms]")
            self.signals.toast_msg.emit(f"🗣️ {text}", 1800)

        # Guard against short stray noise/1-word fragments interrupting an active warm AI turn!
        words = [w for w in text.split() if len(w) >= 2]
        if self.agent.is_ai_acting and len(words) < 2 and len(text) < 8:
            self.signals.log_entry.emit("status", f"Ignored short fragment while acting: {text!r}")
            return

        # Tier 2: Warm Serialized Command Queue — NEVER kills warm `agy` just because user spoke again!
        # Keeps ONE persistent `agy` session alive (~2.5s/turn instead of 18s cold restarts!).
        emit_cursor_fx("clear", 0, 0)
        start_worker = False
        with self._ai_gen_lock:
            my_gen = self._ai_gen
            item = (my_gen, text, ev.utterance_id, task_id, metrics)
            if self._ai_worker_active:
                self._pending_ai_item = item
                self.signals.toast_msg.emit(f"⏳ Next: {text[:44]}", 1800)
                self.signals.log_entry.emit("status", f"Queued next command on warm session: {text!r}")
                return
            self._ai_worker_active = True
            start_worker = True

        if start_worker:
            self.signals.action_state.emit(True, f"✦ {text[:48]}")
            asyncio.run_coroutine_threadsafe(self._drain_ai_queue(item), self._loop)

    async def _drain_ai_queue(self, first_item: tuple[int, str, int, int, TurnMetrics]) -> None:
        """Execute AI turns sequentially on the SAME warm `agy` session (zero 18s cold restarts!)."""
        current: tuple[int, str, int, int, TurnMetrics] | None = first_item
        try:
            while current is not None:
                gen, user_text, utterance_id, task_id, metrics = current
                await self._run_ai_turn(gen, user_text, utterance_id, task_id, metrics)
                with self._ai_gen_lock:
                    next_item = self._pending_ai_item
                    self._pending_ai_item = None
                    if next_item is None or next_item[0] != self._ai_gen:
                        self._ai_worker_active = False
                        current = None
                    else:
                        current = next_item
                        self.signals.action_state.emit(True, f"✦ {current[1][:48]}")
        finally:
            with self._ai_gen_lock:
                self._ai_worker_active = False

    async def _run_ai_turn(
        self,
        gen: int,
        user_text: str,
        utterance_id: int,
        task_id: int,
        metrics: TurnMetrics,
    ) -> None:
        try:
            res: CommandResult = await self.agent.execute_command(
                user_text=user_text,
                utterance_id=utterance_id,
                task_id=task_id,
            )
            with self._ai_gen_lock:
                if gen != self._ai_gen:
                    metrics.outcome = "cancelled"
                    self.telemetry.record(metrics)
                    return

            metrics.route = "antigravity"
            metrics.outcome = "error" if res.is_error else "ok"
            metrics.action_done_ts = time.monotonic()
            self.telemetry.record(metrics)

            prefix = "⚠️" if res.is_error else "✓"
            self.signals.action_state.emit(False, f"{prefix} ({res.elapsed_sec:.1f}s) {res.reply_text[:52]}")
            if res.should_speak and res.reply_text:
                # Fire-and-forget TTS so voice playback NEVER blocks the next command!
                asyncio.create_task(self.voice.speak_async(res.reply_text))
            else:
                self.voice.play_done_tick()
        except Exception as exc:
            with self._ai_gen_lock:
                if gen != self._ai_gen:
                    return
            metrics.outcome = "error"
            self.telemetry.record(metrics)
            self.signals.log_entry.emit("error", str(exc))
            self.signals.action_state.emit(False, f"Error: {str(exc)[:45]}")

    # ------------------------------------------------------------------
    # Controls, IPC, Hotkey, & Clean Shutdown
    # ------------------------------------------------------------------
    def toggle_live_mic(self) -> None:
        self._live_enabled = not self._live_enabled
        if self._live_enabled:
            self.voice.play_chime()
            self.voice.resume_listening()
            self._show_toast("● Live Mic ON", 1400)
        else:
            self.voice.pause_listening()
            self.voice.stop_speaking()
            self.predictor.clear()
            emit_cursor_fx("clear", 0, 0)
            self._show_toast("● Mic Muted", 1400)

    def toggle_voice_reply(self) -> None:
        enabled = not (self.config.tts_enabled and self.config.tts_mode != "off")
        self._apply_tts_toggle(enabled)

    def _apply_tts_toggle(self, enabled: bool) -> None:
        self.config.tts_enabled = enabled
        self.config.tts_mode = "smart" if enabled else "off"
        self.config.save()
        if not enabled:
            self.voice.stop_speaking()
        self._show_toast(
            f"🔊 Greeny Voice ON ({self.config.reply_style.title()})" if enabled else "🔇 Voice Reply OFF",
            1600,
        )

    def _apply_reply_style(self, style: str) -> None:
        if style not in ("english", "tamil", "tanglish"):
            return
        self.config.reply_style = style  # type: ignore[assignment]
        self.config.save()
        labels = {"english": "English", "tamil": "Tamil (தமிழ்)", "tanglish": "Tanglish"}
        self._show_toast(f"🗣️ Reply Language: {labels[style]}", 1800)
        if self.config.tts_enabled and self.config.tts_mode != "off":
            sample = {
                "english": "Reply voice set to English.",
                "tamil": "பதில் குரல் தமிழாக மாற்றப்பட்டது.",
                "tanglish": "Reply voice Tanglish-aa maathitten.",
            }[style]
            asyncio.run_coroutine_threadsafe(self.voice.speak_async(sample), self._loop)

    def _apply_input_language(self, whisper_lang: str, google_lang: str) -> None:
        self.config.whisper_language = whisper_lang
        self.config.language = google_lang
        self.config.save()
        label = "English" if whisper_lang == "en" else ("Tamil + Tanglish" if whisper_lang == "ta" else "Auto (EN+TA)")
        self._show_toast(f"🎧 Speak In: {label}", 1800)

    def _apply_wake_mode(self, enabled: bool) -> None:
        self.config.wake_word_only = enabled
        self.config.save()
        msg = "🟢 Wake Word ON: Say 'Hey Greeny'" if enabled else "👂 Always-Live Mode ON"
        self._show_toast(msg, 1800)
        if self.config.tts_enabled and self.config.tts_mode != "off":
            say = "Wake word mode enabled. Say Hey Greeny." if enabled else "Always live mode enabled."
            asyncio.run_coroutine_threadsafe(self.voice.speak_async(say), self._loop)

    def stop_current_action(self) -> None:
        with self._ai_gen_lock:
            self._ai_gen += 1
            self._pending_ai_item = None
        self.predictor.clear()
        emit_cursor_fx("clear", 0, 0)
        self.voice.stop_speaking()
        self.agent.cancel_current()
        self.signals.action_state.emit(False, "■ Stopped")

    def _on_agent_event(self, ev: AgentEvent) -> None:
        if ev.kind == "tool":
            self.signals.action_state.emit(True, f"🖱️ {ev.text[:48]}")
            self.signals.log_entry.emit("tool", ev.text)
        elif ev.kind == "final":
            self.signals.log_entry.emit("assistant", ev.text)
        elif ev.kind == "error":
            self.signals.log_entry.emit("error", ev.text)

    def _start_ipc_server(self) -> None:
        def _serve():
            sock_path = str(IPC_SOCKET_PATH)
            if os.path.exists(sock_path):
                try:
                    os.unlink(sock_path)
                except Exception:
                    pass
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv.bind(sock_path)
                srv.listen(5)
                srv.settimeout(0.5)
                while not self._ipc_stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
                    except Exception:
                        break
                    try:
                        msg = conn.recv(128).decode("utf-8", errors="ignore").strip()
                        conn.sendall(b"OK")
                        if msg:
                            self.signals.ipc_command.emit(msg)
                    finally:
                        conn.close()
            finally:
                srv.close()
                try:
                    os.unlink(sock_path)
                except Exception:
                    pass

        threading.Thread(target=_serve, daemon=True, name="OrbIPC").start()

    def _handle_ipc_command(self, cmd: str) -> None:
        self.show()
        self.raise_()
        if cmd == "toggle":
            self.toggle_live_mic()
        elif cmd == "activate":
            self.voice.stop_speaking()
            if not self._live_enabled:
                self.toggle_live_mic()
            else:
                self.voice.play_chime()
                self._show_toast("● Greeny Live", 1400)

    def _start_global_hotkey(self) -> None:
        def _run_listener():
            try:
                from pynput import keyboard

                with keyboard.GlobalHotKeys(
                    {self.config.hotkey: lambda: self.signals.ipc_command.emit("toggle")}
                ) as listener:
                    self._hotkey_listener = listener
                    listener.join()
            except Exception:
                pass

        threading.Thread(target=_run_listener, daemon=True, name="GlobalHotkey").start()

    def _threadsafe_confirm(self, title: str, message: str) -> bool:
        self._confirm_event.clear()
        self._confirm_result = False
        self.signals.confirm_requested.emit(title, message)
        self._confirm_event.wait(timeout=60.0)
        return self._confirm_result

    def _show_confirm_dialog(self, title: str, message: str) -> None:
        ans = QMessageBox.question(self, title, message, QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        self._confirm_result = ans == QMessageBox.Yes
        self._confirm_event.set()

    def closeEvent(self, event) -> None:
        self._ipc_stop.set()
        self._anim_timer.stop()
        self.screen_watcher.stop()
        self.voice.stop_recording()
        self.voice.stop_speaking()
        self.agent.cancel_current()
        self.actor.stop_rpc_server()
        self.toast.close()
        self.log_dialog.close()
        if self.cursor_halo:
            self.cursor_halo.shutdown()
        try:
            fut = asyncio.run_coroutine_threadsafe(self.agent.close(), self._loop)
            fut.result(timeout=0.5)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        event.accept()
        QApplication.quit()


def send_ipc_command(command: str) -> bool:
    sock_path = str(IPC_SOCKET_PATH)
    if not os.path.exists(sock_path):
        return False
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(0.8)
    try:
        s.connect(sock_path)
        s.sendall(command.encode("utf-8"))
        return s.recv(32) == b"OK"
    except Exception:
        return False
    finally:
        s.close()


_LOCK_FILE_HANDLE = None


def _acquire_single_instance_lock() -> bool:
    """OS-level flock lockfile guaranteeing AT MOST ONE Greeny instance can ever run."""
    global _LOCK_FILE_HANDLE
    fh = open(LOCK_FILE_PATH, "w")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fh.write(str(os.getpid()))
        fh.flush()
        _LOCK_FILE_HANDLE = fh
        return True
    except BlockingIOError:
        fh.close()
        return False


def launch_overlay(ipc_mode: str = "activate") -> None:
    import sys

    # 1. If already running, signal existing orb immediately via IPC (<5ms) and exit!
    if send_ipc_command(ipc_mode):
        return

    # 2. Enforce OS-level exclusive flock so rapid double-pressing shortcut NEVER spawns 2 instances!
    if not _acquire_single_instance_lock():
        for _ in range(10):
            time.sleep(0.15)
            if send_ipc_command(ipc_mode):
                return
        return

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)
    win = GreenyOverlayWindow()
    app.aboutToQuit.connect(win.close)
    win.show()
    code = app.exec_()
    os._exit(code)
