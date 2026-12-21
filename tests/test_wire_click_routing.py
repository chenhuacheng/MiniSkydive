"""macOS mouse clicks must stamp kCGMouseEventClickState >= 1.

Regression: the App's Swift QuartzActionExecutor only stamped ClickState when clickState > 1, so
single synthesized clicks arrived with clickCount=0 and custom-drawn controls (e.g. WeCom's
sidebar `邮件` tile) silently ignored them. `_SkydiveWireExecutor` now routes macOS clicks through
the in-process MacOSExecutor (fixed) unless `agent.prefer_local_mouse` is disabled.
"""

import asyncio
import types
from pathlib import Path

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.api.skydive_session import _SkydiveWireExecutor
from skydive_agent.config import AppConfig, load_config
from skydive_agent.types import ActionResult, ScreenFrame


class _FakeLocalExecutor:
    def __init__(self):
        self.calls = []

    async def execute(self, cmd, frame):
        self.calls.append((cmd.verb, dict(cmd.args), None if frame is None else frame.width))
        return ActionResult(command=cmd, ok=True, elapsed_ms=1.0)


class _FakeSession:
    def __init__(self, *, prefer_local: bool):
        self.mode = "background"
        self.runtime = types.SimpleNamespace(cfg=AppConfig(), llm=types.SimpleNamespace(last_ttft_ms=None))
        self.runtime.cfg.agent.prefer_local_mouse = prefer_local
        self.base_runtime = self.runtime
        self.latest_app_frame = ScreenFrame(jpeg_bytes=b"x", width=1280, height=826, seq=1, ts=0.0)
        self.display_id = 0
        self.latest_app_seq = 1
        self.emitted = []
        self._cmd_serial = 0
        self.cmd_requests = []

    def _resolved_target(self):
        return "macos"

    def consume_asr_elapsed_ms(self):
        return None

    def next_cmd_id(self):
        self._cmd_serial += 1
        return f"c_{self._cmd_serial:012d}"

    async def emit(self, etype, **data):
        self.emitted.append((etype, data))

    async def set_label(self, *a, **k):
        return None

    async def request_cmd(self, cmd_id, item, timeout=30.0):
        self.cmd_requests.append(item)
        return {"ok": True, "exec_ms": 5.0}


def _run_click(verb_line: str, prefer_local: bool):
    session = _FakeSession(prefer_local=prefer_local)
    wire = _SkydiveWireExecutor(session)
    local = _FakeLocalExecutor()
    wire._local_executor = lambda: local  # type: ignore[method-assign]
    cmd = parse_action_line(verb_line)
    model_frame = ScreenFrame(jpeg_bytes=b"y", width=1024, height=660, seq=2, ts=0.1)
    res = asyncio.run(wire.execute(cmd, model_frame))
    return session, wire, local, res


def test_macos_single_click_routed_to_local_executor():
    session, wire, local, res = _run_click("click 137 476 left", True)
    assert res.ok is True
    # Must use the frame the model actually saw (1024x660), not the raw 1280x826 App frame.
    assert local.calls == [("click", {"x": 137, "y": 476, "button": "left"}, 1024)]
    assert session.cmd_requests == []
    assert any(e[0] == "touch.ripple" for e in session.emitted)


def test_macos_double_and_right_click_routed_to_local_executor():
    for line in ("double_click 137 476", "right_click 137 476"):
        session, wire, local, res = _run_click(line, True)
        assert res.ok is True
        assert len(local.calls) == 1
        assert session.cmd_requests == []


def test_prefer_local_mouse_disabled_uses_app_wire_path():
    session, wire, local, res = _run_click("click 137 476 left", False)
    assert res.ok is True
    assert local.calls == []
    assert len(session.cmd_requests) == 1
    assert session.cmd_requests[0]["line"].startswith("click")


def test_prefer_local_mouse_env_toggle(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SKYDIVE_PREFER_LOCAL_MOUSE", raising=False)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[agent]\n", encoding="utf-8")
    assert load_config(cfg_path).agent.prefer_local_mouse is False
    monkeypatch.setenv("SKYDIVE_PREFER_LOCAL_MOUSE", "1")
    assert load_config(cfg_path).agent.prefer_local_mouse is True
    monkeypatch.setenv("SKYDIVE_PREFER_LOCAL_MOUSE", "0")
    assert load_config(cfg_path).agent.prefer_local_mouse is False


def test_swift_executor_always_stamps_click_state():
    src = Path(__file__).resolve().parents[1] / "app/Sources/MiniSkydiveKit/Input/QuartzActionExecutor.swift"
    text = src.read_text(encoding="utf-8")
    assert "max(1, clickState)" in text
    assert "if clickState > 1" not in text
