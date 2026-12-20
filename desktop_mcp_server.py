"""MCP Server routing all desktop actuation through the Single-Owner ExecutionController RPC."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from config import GreenyConfig
from desktop_control import LinuxDesktopController
from execution_controller import rpc_execute_on_actor
from screen_watcher import LIVE_MAP_JSON, LIVE_SCREEN_JPG, LiveScreenWatcher

config = GreenyConfig.load()
desktop = LinuxDesktopController(config=config)
_local_watcher = LiveScreenWatcher()

mcp = MCPServer(
    name="greeny-desktop",
    instructions=(
        "Greeny cursor-first Linux X11 desktop control with Live Screen Share Map & crisp 1920p JPEG vision. "
        "All mouse/keyboard actions route through Greeny's single authoritative ExecutionController."
    ),
)


def _act(op: str, args: dict[str, Any] | None = None, fallback_fn=None) -> str:
    """Route desktop actuation to the single-owner ExecutionController; fallback only if standalone."""
    resp = rpc_execute_on_actor(op, args or {})
    if resp is not None:
        if resp.get("ok"):
            return str(resp.get("result", "OK"))
        return f"BLOCKED: {resp.get('error', 'Actor rejected action')}"
    if fallback_fn is not None:
        return str(fallback_fn())
    return "ERROR: Actor unavailable."


def _load_or_scan_map(force_refresh: bool = False) -> dict[str, Any]:
    if not force_refresh and LIVE_MAP_JSON.exists():
        try:
            data = json.loads(LIVE_MAP_JSON.read_text())
            if (time.time() - float(data.get("timestamp", 0))) < 5.0 and data.get("elements"):
                return data
        except Exception:
            pass
    _local_watcher.scan_once(save_image=True)
    if LIVE_MAP_JSON.exists():
        try:
            return json.loads(LIVE_MAP_JSON.read_text())
        except Exception:
            pass
    return {"elements": [], "live_screen_jpg": str(LIVE_SCREEN_JPG)}


@mcp.tool()
def get_live_screen_map(refresh: bool = False) -> str:
    """Return currently visible tabs, buttons, sidebar labels, and text with exact (x, y) click centers."""
    return json.dumps(_load_or_scan_map(force_refresh=refresh), ensure_ascii=False)


@mcp.tool()
def click_element_by_text(
    text_query: str,
    zone: str = "",
    button: str = "left",
    clicks: int = 1,
    refresh_first: bool = False,
) -> str:
    """Find a visible tab, button, or label by text and glide + click its exact center via the single actor."""
    if refresh_first or not LIVE_MAP_JSON.exists():
        _local_watcher.scan_once(save_image=True)
    cands = _local_watcher.find_candidates(text_query, zone_hint=zone)
    if not cands and not refresh_first:
        _local_watcher.scan_once(save_image=True)
        cands = _local_watcher.find_candidates(text_query, zone_hint=zone)
    if not cands:
        return f"NOT_FOUND: '{text_query}' not in screen map. Call take_screenshot + view_file('{LIVE_SCREEN_JPG}')."
    if len(cands) >= 2 and cands[0].text.lower() == cands[1].text.lower():
        opts = ", ".join(f"'{c.text}'@({c.x},{c.y})" for c in cands[:3])
        return f"AMBIGUOUS_DUPLICATE: Multiple identical matches found ({opts}). Ask user which one."
    el = cands[0]
    res = _act(
        "mouse_click",
        {"x": el.x, "y": el.y, "button": button, "clicks": clicks},
        fallback_fn=lambda: desktop.mouse_click(x=el.x, y=el.y, button=button, clicks=clicks),
    )
    return f"Matched '{el.text}' ({el.zone}) -> {res}"


@mcp.tool()
def take_screenshot(
    with_grid: bool = True,
    region_x: int | None = None,
    region_y: int | None = None,
    region_w: int | None = None,
    region_h: int | None = None,
) -> CallToolResult:
    """Save crisp full-res 1920x1080 JPEG with outer 28px ruler. Call view_file on returned image_path to see pixels."""
    region = None
    if None not in (region_x, region_y, region_w, region_h):
        region = (int(region_x), int(region_y), int(region_w), int(region_h))  # type: ignore[arg-type]
    info = desktop.capture_screen(with_grid=with_grid, region=region, include_base64=False)
    return CallToolResult(content=[TextContent(type="text", text=json.dumps(info, ensure_ascii=False))])


@mcp.tool()
def perform_gui_actions(
    actions: list[dict[str, Any]],
    verify_screenshot: bool = True,
    wait_after: float = 0.35,
) -> str:
    """Execute a choreographed batch of smooth cursor & keyboard actions through the single authoritative actor."""
    summary = _act(
        "perform_gui_actions",
        {"actions": actions},
        fallback_fn=lambda: " | ".join(desktop.perform_gui_actions(actions)),
    )
    if verify_screenshot and not summary.startswith("BLOCKED:"):
        time.sleep(max(0.08, min(float(wait_after), 2.0)))
        info = desktop.capture_screen(with_grid=True, include_base64=False)
        return f"{summary}\nUpdated screenshot: {info['image_path']} (Active: {info['active_window']})."
    return summary


@mcp.tool()
def click_and_check(x: int, y: int, button: str = "left", clicks: int = 1, wait_after: float = 0.35) -> str:
    """Glide cursor to (x, y), click via single actor, and save fresh screenshot."""
    msg = _act(
        "mouse_click",
        {"x": x, "y": y, "button": button, "clicks": clicks},
        fallback_fn=lambda: desktop.mouse_click(x=x, y=y, button=button, clicks=clicks),
    )
    if msg.startswith("BLOCKED:"):
        return msg
    time.sleep(max(0.08, min(float(wait_after), 2.0)))
    info = desktop.capture_screen(with_grid=True, include_base64=False)
    return f"{msg}\nUpdated screenshot: {info['image_path']} (Active: {info['active_window']})."


@mcp.tool()
def click_and_type(x: int, y: int, text: str, press_enter: bool = True, clear_first: bool = False) -> str:
    return _act(
        "click_and_type",
        {"x": x, "y": y, "text": text, "press_enter": press_enter, "clear_first": clear_first},
        fallback_fn=lambda: desktop.click_and_type(x=x, y=y, text=text, press_enter=press_enter, clear_first=clear_first),
    )


@mcp.tool()
def mouse_click(x: int | None = None, y: int | None = None, button: str = "left", clicks: int = 1) -> str:
    return _act(
        "mouse_click",
        {"x": x, "y": y, "button": button, "clicks": clicks},
        fallback_fn=lambda: desktop.mouse_click(x=x, y=y, button=button, clicks=clicks),
    )


@mcp.tool()
def mouse_move(x: int, y: int) -> str:
    return _act("mouse_move", {"x": x, "y": y}, fallback_fn=lambda: desktop.mouse_move(x=x, y=y))


@mcp.tool()
def mouse_drag(start_x: int, start_y: int, end_x: int, end_y: int, button: str = "left") -> str:
    return _act(
        "mouse_drag",
        {"start_x": start_x, "start_y": start_y, "end_x": end_x, "end_y": end_y, "button": button},
        fallback_fn=lambda: desktop.mouse_drag(start_x=start_x, start_y=start_y, end_x=end_x, end_y=end_y, button=button),
    )


@mcp.tool()
def mouse_scroll(clicks: int, x: int | None = None, y: int | None = None) -> str:
    return _act("mouse_scroll", {"clicks": clicks, "x": x, "y": y}, fallback_fn=lambda: desktop.mouse_scroll(clicks=clicks, x=x, y=y))


@mcp.tool()
def type_text(text: str, press_enter: bool = False) -> str:
    return _act("type_text", {"text": text, "press_enter": press_enter}, fallback_fn=lambda: desktop.type_text(text=text, press_enter=press_enter))


@mcp.tool()
def press_key(key: str, presses: int = 1) -> str:
    return _act("press_key", {"key": key, "presses": presses}, fallback_fn=lambda: desktop.press_key(key=key, presses=presses))


@mcp.tool()
def press_hotkey(keys: list[str]) -> str:
    return _act("press_hotkey", {"keys": keys}, fallback_fn=lambda: desktop.press_hotkey(keys=keys))


@mcp.tool()
def list_windows() -> str:
    return json.dumps(
        [{"title": w.title, "app": w.wm_class, "x": w.x, "y": w.y, "w": w.width, "h": w.height, "active": w.is_active} for w in desktop.list_windows()],
        ensure_ascii=False,
    )


@mcp.tool()
def focus_window(query: str) -> str:
    return _act("focus_window", {"query": query}, fallback_fn=lambda: desktop.focus_window(query=query))


@mcp.tool()
def close_window(query: str) -> str:
    return _act("close_window", {"query": query}, fallback_fn=lambda: desktop.close_window(query=query))


@mcp.tool()
def open_application(app_name: str) -> str:
    return _act("open_application", {"app_name": app_name}, fallback_fn=lambda: desktop.open_application(app_name=app_name))


@mcp.tool()
def open_url(url: str) -> str:
    return _act("open_url", {"url": url}, fallback_fn=lambda: desktop.open_url(url=url))


@mcp.tool()
def search_web_in_browser(query: str, site: str = "google") -> str:
    return _act("search_web_in_browser", {"query": query, "site": site}, fallback_fn=lambda: desktop.search_web_in_browser(query=query, site=site))


@mcp.tool()
def set_volume(level_percent: int) -> str:
    return _act("set_volume", {"level_percent": level_percent}, fallback_fn=lambda: desktop.set_volume(level_percent=level_percent))


@mcp.tool()
def adjust_volume(delta_percent: int) -> str:
    return _act("adjust_volume", {"delta_percent": delta_percent}, fallback_fn=lambda: desktop.adjust_volume(delta_percent=delta_percent))


@mcp.tool()
def toggle_mute() -> str:
    return _act("toggle_mute", {}, fallback_fn=lambda: desktop.toggle_mute())


@mcp.tool()
def clipboard_read() -> str:
    return desktop.clipboard_read()


@mcp.tool()
def clipboard_write(text: str) -> str:
    return desktop.clipboard_write(text=text)


@mcp.tool()
def get_system_info() -> str:
    return json.dumps(desktop.get_system_info(), ensure_ascii=False)


@mcp.tool()
def run_shell_command(command: str, timeout: int = 30) -> str:
    return _act("run_shell_command", {"command": command, "timeout": timeout}, fallback_fn=lambda: desktop.run_shell_command(command=command, timeout=timeout))


@mcp.tool()
def wait_seconds(seconds: float = 1.0) -> str:
    return desktop.wait_seconds(seconds=seconds)


if __name__ == "__main__":
    mcp.run(transport="stdio")
