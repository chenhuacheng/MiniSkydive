"""Generic runtime/voice optimizations: wait clamp, click-no-change feedback, voice stop words."""

from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.runtime import _click_no_change_message, clamp_wait_ms
from skydive_agent.api.skydive_session import _is_voice_stop_command, _parse_voice_stop_words
from skydive_agent.config import load_config
from skydive_agent.types import ActionResult


def test_clamp_wait_ms():
    assert clamp_wait_ms(3000, 5000) == 3000
    assert clamp_wait_ms(4000, 2500) == 2500
    assert clamp_wait_ms(9000, 5000) == 5000
    assert clamp_wait_ms(10, 5000) == 50
    assert clamp_wait_ms("bad", 5000) == 500
    assert clamp_wait_ms(None, 5000) == 500


def test_click_no_change_message_generic_feedback():
    cmd = parse_action_line("click 605 480 left")
    res_ok = ActionResult(command=cmd, ok=True, elapsed_ms=5.0)
    same = _click_no_change_message(b"before", b"after", [res_ok], lambda a, b: 0.0)
    assert "did not visibly change" in same
    assert "(605, 480)" in same
    assert "CENTER" in same
    # Real visual change -> no note
    changed = _click_no_change_message(b"before", b"after", [res_ok], lambda a, b: 0.05)
    assert changed == ""
    # Non-click verbs (e.g. type) -> no note
    type_cmd = parse_action_line('type "hello"')
    res_type = ActionResult(command=type_cmd, ok=True, elapsed_ms=5.0)
    assert _click_no_change_message(b"a", b"b", [res_type], lambda a, b: 0.0) == ""
    # Failed click -> no note
    res_fail = ActionResult(command=cmd, ok=False, error="boom", elapsed_ms=5.0)
    assert _click_no_change_message(b"a", b"b", [res_fail], lambda a, b: 0.0) == ""
    # Missing frame bytes -> no note
    assert _click_no_change_message(None, b"b", [res_ok], lambda a, b: 0.0) == ""


def test_voice_stop_words_parsing_and_match():
    words = _parse_voice_stop_words("停, 停下，停止;取消|算了\nstop,Cancel")
    assert {"停", "停下", "停止", "取消", "算了", "stop", "cancel"} <= words
    assert _is_voice_stop_command("停。", words) is True
    assert _is_voice_stop_command("停止！", words) is True
    assert _is_voice_stop_command("Stop.", words) is True
    assert _is_voice_stop_command("打开微信", words) is False
    assert _is_voice_stop_command("取消订单", words) is False  # exact match only


def test_generic_optimization_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("SKYDIVE_MAX_WAIT_MS", "SKYDIVE_VOICE_STOP_WORDS"):
        monkeypatch.delenv(k, raising=False)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[agent]\n", encoding="utf-8")
    default = load_config(cfg_path)
    assert default.agent.max_wait_ms == 5000
    assert "停" in default.agent.voice_stop_words
    monkeypatch.setenv("SKYDIVE_MAX_WAIT_MS", "3500")
    monkeypatch.setenv("SKYDIVE_VOICE_STOP_WORDS", "停,取消")
    cfg = load_config(cfg_path)
    assert cfg.agent.max_wait_ms == 3500
    assert cfg.agent.voice_stop_words == "停,取消"
