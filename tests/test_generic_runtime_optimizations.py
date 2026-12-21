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


def test_generic_speed_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("SKYDIVE_ALLOW_COMMAND_CHAIN", "SKYDIVE_REFLECT_SKIP_FINAL_DONE", "SKYDIVE_POST_ACTION_SETTLE_MS"):
        monkeypatch.delenv(k, raising=False)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[agent]\n", encoding="utf-8")
    d = load_config(cfg_path)
    assert d.agent.allow_safe_command_chaining is True
    assert d.agent.reflect_skip_final_on_clean_done is False
    assert d.agent.post_action_settle_ms == 250  # dataclass default when config.toml has no value
    monkeypatch.setenv("SKYDIVE_ALLOW_COMMAND_CHAIN", "0")
    monkeypatch.setenv("SKYDIVE_REFLECT_SKIP_FINAL_DONE", "1")
    monkeypatch.setenv("SKYDIVE_POST_ACTION_SETTLE_MS", "100")
    c = load_config(cfg_path)
    assert c.agent.allow_safe_command_chaining is False
    assert c.agent.reflect_skip_final_on_clean_done is True
    assert c.agent.post_action_settle_ms == 100


def test_fast_output_chain_hint_toggle():
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.config import AppConfig
    cfg_on = AppConfig(); cfg_on.agent.allow_safe_command_chaining = True
    # avoid heavy runtime construction: call unbound helper through a tiny shim
    class _Shim:
        def __init__(self, cfg): self.cfg = cfg
        _fast_output_instruction = SkyDiveRuntime._fast_output_instruction
    assert "CHAINING" in _Shim(cfg_on)._fast_output_instruction()
    cfg_off = AppConfig(); cfg_off.agent.allow_safe_command_chaining = False
    assert "CHAINING" not in _Shim(cfg_off)._fast_output_instruction()


def test_reflect_skip_on_clean_fast_done(tmp_path):
    import asyncio, json
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.context.history_store import HistoryStore
    from skydive_agent.llm.client import LLMCallResult

    class _LLM:
        def __init__(self): self.last_usage = {}; self.last_ttft_ms = 5.0; self.reflects = 0
        async def stream_fast_action(self, messages):
            yield 'say "done ok"\ndone "ok"\n'
        async def reflect_low_thinking(self, messages):
            self.reflects += 1
            return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}), reasoning_content="", elapsed_ms=1.0, usage={})
        async def aclose(self): return None

    def run(skip: bool):
        cfg = AppConfig(); cfg.context.runs_dir = str(tmp_path); cfg.agent.dry_run = True
        cfg.agent.reflect_mode = "always"; cfg.agent.reflect_skip_final_on_clean_done = skip
        llm = _LLM()
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR("hi"), executor=DryRunExecutor(), history=HistoryStore(tmp_path, session_id="rs"))
        res = asyncio.run(rt.submit_text("do it", source="text", wait=True))
        return res.get("status"), llm.reflects

    assert run(False) == ("completed", 1)   # legacy: always verifies via reflect
    assert run(True) == ("completed", 0)    # clean fast done trusted -> no extra reflect


def test_reflect_slow_tool_repeat_loop_guard(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.context.history_store import HistoryStore
    from skydive_agent.types import ReflectionDecision

    class _EscalateLLM:
        def __init__(self):
            self.last_usage = {}; self.last_ttft_ms = 5.0
        async def stream_fast_action(self, messages):
            yield 'escalate "need browser state via bash"\n'
        async def reflect_low_thinking(self, messages):
            raise AssertionError("not used")
        async def aclose(self):
            return None

    async def _run():
        cfg = AppConfig()
        cfg.context.runs_dir = str(tmp_path)
        cfg.agent.dry_run = True
        cfg.agent.max_steps_per_task = 8
        cfg.agent.allow_slow_bash = True
        cfg.agent.slow_max_tool_rounds = 12
        rt = SkyDiveRuntime(
            cfg,
            llm=_EscalateLLM(),
            asr=MockASR("hi"),
            executor=DryRunExecutor(),
            history=HistoryStore(tmp_path, session_id="loopguard"),
        )
        calls = {"bash": 0}

        def _decision():
            return SimpleNamespace(
                decision=ReflectionDecision(task_completed=False, should_continue=True, next_action_plan="run_bash echo hi"),
                elapsed_ms=1.0, usage={}, reasoning_content="", evicted_before_call=False,
            )

        async def fake_eval(**kw):
            return _decision()

        async def fake_eval_bash(**kw):
            calls["bash"] += 1
            return _decision()

        rt.reflector.evaluate = fake_eval
        rt.reflector.evaluate_with_bash = fake_eval_bash
        res = await rt.submit_text("inspect page", source="text", wait=True)
        return res, calls

    res, calls = asyncio.run(_run())
    assert res["status"] == "stalled"
    assert calls["bash"] == 2  # third identical run_bash is blocked by the loop guard
