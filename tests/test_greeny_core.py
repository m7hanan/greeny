"""Headless unit tests for Greeny core grammar, wake word, safety, routing, and actor invariants."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import GreenyConfig
from execution_controller import ExecutionController
from fast_router import FastCommandRouter
from intent_grammar import is_exact_stop, parse_command_grammar
from voice_engine import (
    BASE_COMMAND_PROMPT,
    VoiceEngine,
    has_wake_word,
    is_hallucination_or_filler,
    strip_wake_word,
)


def test_config_defaults_english_and_auto_hardware():
    cfg = GreenyConfig()
    assert cfg.language == "en-IN"
    assert cfg.whisper_language == "en"
    assert cfg.reply_style == "english"
    assert cfg.whisper_model == "auto"
    assert cfg.custom_agent_name == "greeny-desktop"
    assert cfg.wake_word_only is False
    assert cfg.tts_enabled is False and cfg.tts_mode == "off"


def test_base_prompt_has_no_stop_or_destructive_words():
    low = BASE_COMMAND_PROMPT.lower()
    for forbidden in ("stop", "cancel", "niruththu", "நிறுத்து", "மூடு"):
        assert forbidden not in low


@pytest.mark.parametrize(
    "sample",
    [
        "2-10, 2-10, 2-10, 2-10, 2-10, 2-10",
        "குப்பு, குப்பு, குப்பு, குப்பு",
        "Yurike, Yurike, Yurike",
        "Text-top, ڈிக்குரை, Files",
        "Okay.",
        "Okay, now...",
        "ok now",
        "Now...",
        "ok wait",
        "Hey Greeny",
        "Greeny.",
        "Yeah.",
        "3",
        "10.15,",
        "Hello.",
        "Chrome, Chromium, YouTube, Terminal, Desktop",
    ],
)
def test_hallucination_and_filler_filter_rejects_noise(sample: str):
    assert is_hallucination_or_filler(sample)


@pytest.mark.parametrize(
    "sample",
    [
        "Open YouTube",
        "Hey Greeny, open Terminal",
        "YouTube, open pannu.",
        "Tabs close pannu.",
        "stop",
        "நிறுத்து",
        "volume 50",
        "Stop that song.",
        "டெர்மினல் ஓப்பன் பண்ணு",
    ],
)
def test_hallucination_filter_keeps_valid_commands(sample: str):
    assert not is_hallucination_or_filler(sample)


def test_wake_word_detection_and_stripping():
    assert has_wake_word("Hey Greeny, open YouTube")
    assert has_wake_word("Greeny scroll down")
    assert has_wake_word("OK Greenie, volume 50")
    assert not has_wake_word("Open YouTube")
    assert strip_wake_word("Hey Greeny, open YouTube") == "open YouTube"
    assert strip_wake_word("Greeny: close tab") == "close tab"


def test_exact_stop_safety():
    assert is_exact_stop("stop")
    assert is_exact_stop("Stop pannu.")
    assert is_exact_stop("நிறுத்து.")
    assert not is_exact_stop("விளங்கு, கிளிக் பண்ணு, திற, மூடு, நிறுத்து.")
    assert not is_exact_stop("Stop that song.")


@pytest.mark.parametrize(
    "phrase,exp_action,exp_app,exp_query",
    [
        ("Hey Greeny, open YouTube", "open", "youtube", ""),
        ("YouTube, open pannu.", "open", "youtube", ""),
        ("Terminal, Open Pannu.", "open", "terminal", ""),
        ("Chromium Browser open pannu", "open", "chromium", ""),
        ("யூடியூப் ஓப்பன் பண்ணு", "open", "youtube", ""),
        ("டெர்மினல் ஓப்பன் பண்ணு", "open", "terminal", ""),
        ("Play lofi beats on YouTube", "search", "youtube", "lofi beats"),
        ("Search Google for Ubuntu shortcuts", "search", "google", "ubuntu shortcuts"),
        ("Tabs close pannu.", "close", "", ""),
        ("Chrome-la Plugins tab click pannu.", "click", "chrome", ""),
        ("Reply in English", "reply_english", "", ""),
        ("Reply in Tamil", "reply_tamil", "", ""),
        ("Reply in Tanglish", "reply_tanglish", "", ""),
        ("Wake word on", "wake_on", "", ""),
        ("Always listen", "wake_off", "", ""),
    ],
)
def test_command_grammar_parsing(phrase: str, exp_action: str, exp_app: str, exp_query: str):
    parsed = parse_command_grammar(phrase)
    assert parsed.action == exp_action
    assert parsed.app == exp_app
    assert parsed.search_query == exp_query


def test_negation_and_correction_safety():
    assert parse_command_grammar("don't click").negated
    assert parse_command_grammar("click pannaadha").negated
    corr = parse_command_grammar("Plugins illa, Settings click pannu")
    assert corr.is_correction
    assert corr.target == "settings"


def test_fast_router_antigravity_tab_protection_and_media_reflex():
    desktop = MagicMock()
    desktop.get_active_window_title.return_value = "greeny - Antigravity"
    desktop.list_windows.return_value = [MagicMock(title="YouTube - Chromium", wm_class="chromium")]
    actor = MagicMock()
    actor.execute_action.return_value = {"ok": True, "result": "OK"}

    router = FastCommandRouter(desktop=desktop, config=GreenyConfig(), actor=actor)

    # Closing a tab while Antigravity is focused must focus Chromium first
    r1 = router.try_handle("Tabs close pannu.")
    assert r1 is not None and r1.action_label == "ctrl+w"
    assert [c.args[0] for c in actor.execute_action.call_args_list] == ["focus_window", "press_hotkey"]

    # If no browser is open, protect Antigravity tabs
    actor.reset_mock()
    desktop.list_windows.return_value = []
    r2 = router.try_handle("Close tab.")
    assert r2 is not None and r2.action_label == "protected_antigravity"
    assert actor.execute_action.call_count == 0

    # Stop that song hits local playpause reflex
    actor.reset_mock()
    r3 = router.try_handle("Stop that song.")
    assert r3 is not None and r3.action_label == "playpause"

    # Multi-step compound commands pass through to AI
    assert router.try_handle("இப்போ டெர்மினல் ஓப்பன் பண்ணி ஹனான் போல்டர் போ") is None
    assert router.try_handle("Open terminal and list all files") is None

    # Wake word & reply language control signals
    assert router.try_handle("Wake word on").control_signal == "wake_on"
    assert router.try_handle("Wake word off").control_signal == "wake_off"
    assert router.try_handle("Reply in Tamil").control_signal == "reply_tamil"


def test_voice_selection_by_reply_style():
    cfg = GreenyConfig()
    ve = VoiceEngine(cfg)
    cfg.reply_style = "english"
    assert ve._choose_voice("Done.") == "en-IN-PrabhatNeural"
    cfg.reply_style = "tanglish"
    assert ve._choose_voice("Mudichitten.") == "en-IN-PrabhatNeural"
    cfg.reply_style = "tamil"
    assert ve._choose_voice("முடிந்தது.") == "ta-IN-ValluvarNeural"


def test_execution_controller_stop_watermark_and_revision():
    desktop = MagicMock()
    desktop.get_active_window_title.return_value = "Chromium"
    actor = ExecutionController(desktop=desktop, config=GreenyConfig())

    t1 = actor.issue_task_id()
    assert actor.is_task_valid(t1)
    actor.emergency_stop()
    assert not actor.is_task_valid(t1)

    t2 = actor.issue_task_id()
    assert actor.is_task_valid(t2)
    rev = actor.bump_screen_revision()
    resp = actor.execute_action("press_key", {"key": "enter"}, task_id=t2, expected_revision=rev - 1)
    assert resp["ok"] is False and "STALE_REVISION" in resp["error"]


def test_model_tier_effort_conflict_regex():
    for model in ("gemini-4-hydrogen-low", "gemini-4-neon-high", "claude-sonnet-5-5-low"):
        assert re.search(r"-(low|medium|high|xhigh)$", model, flags=re.IGNORECASE)


def test_v11_natural_english_tab_and_go_to_fast_routing():
    p1 = parse_command_grammar("Select the Tab, YouTube.")
    assert p1.action == "click" and p1.target == "youtube" and p1.zone_hint == "top_tabs"

    p2 = parse_command_grammar("Switch to YouTube tab")
    assert p2.action == "click" and p2.target == "youtube" and p2.zone_hint == "top_tabs"

    p3 = parse_command_grammar("Go to the Chromium Browser.")
    assert p3.action == "focus" and p3.app == "chromium"

    # FastRouter auto-launches Chromium when "Go to the Chromium browser" finds no open window
    desktop = MagicMock()
    actor = MagicMock()
    actor.execute_action.side_effect = [
        {"ok": True, "result": "No open window matched 'chromium'."},
        {"ok": True, "result": "Launched browser (chromium)."},
    ]
    router = FastCommandRouter(desktop=desktop, config=GreenyConfig(), actor=actor)
    res = router.try_handle("Go to the Chromium Browser.")
    assert res is not None and res.action_label == "open(chromium)"
    assert [c.args[0] for c in actor.execute_action.call_args_list] == ["focus_window", "open_application"]


def test_v11_scaled_fast_ruler_and_small_popup_diff():
    import numpy as np
    from PIL import Image
    from screen_watcher import RULER_PAD, LiveScreenWatcher, draw_non_blocking_ruler

    small = Image.new("RGB", (1280, 720), (20, 25, 35))
    ruled = draw_non_blocking_ruler(small, cursor_x=960, cursor_y=540, real_w=1920, real_h=1080)
    assert ruled.size == (1280 + RULER_PAD, 720 + RULER_PAD)

    t1 = np.zeros((90, 160, 3), dtype=np.int16)
    t2 = t1.copy()
    t2[20:35, 130:150] = 200  # 300 changed pixels (~2% dropdown menu)
    dirty, cnt = LiveScreenWatcher._compute_dirty_rect(t1, t2, 1920, 1080, min_pixels=115)
    assert dirty is not None and cnt == 300


def test_v11_local_hsv_popup_color_swatch_detector():
    from PIL import Image, ImageDraw
    from desktop_control import LinuxDesktopController

    img = Image.new("RGB", (1920, 1080), (30, 30, 35))
    draw = ImageDraw.Draw(img)
    # Draw simulated LibreOffice color swatches inside popup (1650..1900, 260..500)
    draw.rectangle([(1680, 300), (1730, 350)], fill=(230, 30, 30))   # red center ~(1705, 325)
    draw.rectangle([(1810, 400), (1860, 450)], fill=(30, 210, 60))   # green center ~(1835, 425)
    draw.rectangle([(1750, 300), (1800, 350)], fill=(30, 90, 235))   # blue center ~(1775, 325)

    colors = LinuxDesktopController.detect_vivid_colors_in_region(img, (1650, 260, 1900, 500))
    cmap = {c.split("@")[0]: c for c in colors}
    assert "green" in cmap and "red" in cmap and "blue" in cmap
    # Verify green swatch median lands right inside (1810..1860, 400..450)
    gx, gy = map(int, cmap["green"].split("@(")[1].rstrip(")").split(","))
    assert 1810 <= gx <= 1860 and 400 <= gy <= 450


def test_v111_local_canvas_visual_object_tracker():
    from PIL import Image, ImageDraw
    from desktop_control import LinuxDesktopController

    img = Image.new("RGB", (1920, 1080), (245, 245, 248))
    draw = ImageDraw.Draw(img)
    # Draw a green circle at center (900, 500) radius 150 -> [750..1050, 350..650]
    draw.ellipse([(750, 350), (1050, 650)], fill=(25, 200, 90))
    objs = LinuxDesktopController.detect_canvas_visual_objects(img)
    assert any("green circle" in o for o in objs), f"Expected green circle in {objs}"
    green_obj = next(o for o in objs if "green circle" in o)
    coords = green_obj.split("@(")[1].split(")")[0]
    cx, cy = map(int, coords.split(","))
    assert 870 <= cx <= 930 and 470 <= cy <= 530



