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


def test_step_budget_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SKYDIVE_MAX_STEPS", raising=False)
    monkeypatch.delenv("SKYDIVE_FAST_BURST", raising=False)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[agent]\nmax_steps_per_task = 36\nfast_burst_max_steps = 12\n", encoding="utf-8")
    d = load_config(cfg_path)
    assert d.agent.max_steps_per_task == 36 and d.agent.fast_burst_max_steps == 12
    monkeypatch.setenv("SKYDIVE_MAX_STEPS", "72")
    monkeypatch.setenv("SKYDIVE_FAST_BURST", "24")
    c = load_config(cfg_path)
    assert c.agent.max_steps_per_task == 72 and c.agent.fast_burst_max_steps == 24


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


def test_fast_output_strict_command_toggle(tmp_path, monkeypatch):
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.config import AppConfig
    class _Shim:
        def __init__(self, cfg): self.cfg = cfg
        _fast_output_instruction = SkyDiveRuntime._fast_output_instruction
    # default ON in code, auto-appended ONLY for Qwen4-35B-A3B family models
    cfg_q = AppConfig(); cfg_q.llm.model = "Qwen4-35B-A3B-FP8"
    out_q = _Shim(cfg_q)._fast_output_instruction()
    assert "STRICT OUTPUT FORMAT" in out_q
    assert "User request" not in out_q  # instruction is runtime-added, not injected into user text
    for other in ("deepseek-flash", "hy4-flash", "holo3"):
        cfg_o = AppConfig(); cfg_o.llm.model = other
        assert "STRICT OUTPUT FORMAT" not in _Shim(cfg_o)._fast_output_instruction(), other
    # can be disabled via attribute or env (Qwen4 then loses the strict block too)
    cfg_off = AppConfig(); cfg_off.llm.model = "Qwen4-35B-A3B-FP8"; cfg_off.agent.fast_strict_command_only = False
    assert "STRICT OUTPUT FORMAT" not in _Shim(cfg_off)._fast_output_instruction()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SKYDIVE_FAST_STRICT_OUTPUT", "0")
    cfg_path = tmp_path / "config.toml"; cfg_path.write_text("[agent]\n", encoding="utf-8")
    assert load_config(cfg_path).agent.fast_strict_command_only is False
    monkeypatch.setenv("SKYDIVE_FAST_STRICT_OUTPUT", "1")
    assert load_config(cfg_path).agent.fast_strict_command_only is True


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


def test_reflect_hard_cap_stops_task(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.context.history_store import HistoryStore
    from skydive_agent.types import ReflectionDecision

    class _EscLLM:
        def __init__(self): self.last_usage = {}; self.last_ttft_ms = 1.0
        async def stream_fast_action(self, messages): yield 'escalate "step"\n'
        async def reflect_low_thinking(self, messages): raise AssertionError("unused")
        async def aclose(self): return None

    async def _run():
        cfg = AppConfig(); cfg.context.runs_dir = str(tmp_path); cfg.agent.dry_run = True
        cfg.agent.max_steps_per_task = 20; cfg.agent.max_reflect_calls_per_task = 3
        rt = SkyDiveRuntime(cfg, llm=_EscLLM(), asr=MockASR("hi"), executor=DryRunExecutor(), history=HistoryStore(tmp_path, session_id="cap"))
        calls = {"n": 0}
        async def fake_eval(**kw):
            calls["n"] += 1
            return SimpleNamespace(
                decision=ReflectionDecision(task_completed=False, should_continue=True, next_action_plan=f"click {calls['n']} 1"),
                elapsed_ms=1.0, usage={}, reasoning_content="", evicted_before_call=False,
            )
        rt.reflector.evaluate = fake_eval
        res = await rt.submit_text("loop", source="text", wait=True)
        return res, calls

    res, calls = asyncio.run(_run())
    assert res["status"] == "stalled"
    assert calls["n"] == 3


def _zoom_test_frame(w=1024, h=660):
    import io
    from PIL import Image, ImageDraw
    from skydive_agent.types import ScreenFrame
    im = Image.new("RGB", (w, h), (240, 242, 248)); d = ImageDraw.Draw(im)
    d.rectangle([420, 360, 600, 430], outline=(80, 80, 80), width=2)
    d.text((470, 390), "WeCom", fill=(20, 20, 20))
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=70)
    return ScreenFrame(jpeg_bytes=buf.getvalue(), width=w, height=h, seq=1, ts=1.0, mime_type="image/jpeg")


def test_make_click_zoom_frame_crop_and_mapping_note(tmp_path):
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.context.history_store import HistoryStore

    cfg = AppConfig(); cfg.context.runs_dir = str(tmp_path); cfg.agent.dry_run = True
    rt = SkyDiveRuntime(cfg, llm=object(), asr=MockASR("hi"), executor=DryRunExecutor(), history=HistoryStore(tmp_path, session_id="z"))
    frame = _zoom_test_frame()
    zoom, note = rt._make_click_zoom_frame(frame, 497, 410, None)
    assert zoom is not None and note
    assert "ZOOM ASSIST" in note and "full_x =" in note and "1024x660" in note
    assert zoom.width <= 640 and zoom.height <= 640 and zoom.width >= 300
    from PIL import Image
    import io
    im = Image.open(io.BytesIO(zoom.jpeg_bytes)); assert im.size == (zoom.width, zoom.height)


def test_click_miss_injects_zoom_crop_into_next_prompt(tmp_path):
    import asyncio, json, time
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.context.history_store import HistoryStore
    from skydive_agent.llm.client import LLMCallResult
    from skydive_agent.types import ScreenFrame

    raw = _zoom_test_frame()
    seq = {"n": 0}

    def provider(_seq):
        seq["n"] += 1
        return ScreenFrame(jpeg_bytes=raw.jpeg_bytes, width=raw.width, height=raw.height, seq=seq["n"], ts=time.time(), mime_type="image/jpeg")

    class _LLM:
        def __init__(self): self.last_usage = {}; self.last_ttft_ms = 5.0; self.calls = []; self.n = 0
        async def stream_fast_action(self, messages):
            self.calls.append(messages)
            self.n += 1
            if self.n == 1:
                yield 'click 497 410 left\n'
            else:
                yield 'say "done"\ndone "ok"\n'
        async def reflect_low_thinking(self, messages):
            return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}), reasoning_content="", elapsed_ms=1.0, usage={})
        async def aclose(self): return None

    async def _run():
        cfg = AppConfig(); cfg.context.runs_dir = str(tmp_path); cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False; cfg.agent.post_action_settle_ms = 0
        cfg.agent.watch_max_edge = 1024; cfg.agent.jpeg_quality = 55
        llm = _LLM()
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR("hi"), executor=DryRunExecutor(),
                            history=HistoryStore(tmp_path, session_id="z2"), frame_provider=provider)
        res = await rt.submit_text("click it", source="text", wait=True)
        return res, llm

    res, llm = asyncio.run(_run())
    assert res["status"] == "completed"
    assert len(llm.calls) >= 2
    msgs = llm.calls[1]
    users = [m for m in msgs if m["role"] == "user"]
    parts = users[-1]["content"]
    imgs = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
    text = " ".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text")
    assert len(imgs) == 2  # full screenshot + zoom crop
    assert "ZOOM ASSIST" in text


def test_zoom_retry_suppresses_cycle_reflect_once(tmp_path):
    import asyncio, json, time
    from skydive_agent.actions.executor import DryRunExecutor
    from skydive_agent.agent.runtime import SkyDiveRuntime
    from skydive_agent.audio.asr import MockASR
    from skydive_agent.config import AppConfig
    from skydive_agent.context.history_store import HistoryStore
    from skydive_agent.llm.client import LLMCallResult
    from skydive_agent.types import ScreenFrame

    raw = _zoom_test_frame()
    seq = {"n": 0}
    def provider(_s):
        seq["n"] += 1
        return ScreenFrame(jpeg_bytes=raw.jpeg_bytes, width=raw.width, height=raw.height, seq=seq["n"], ts=time.time(), mime_type="image/jpeg")

    class _LLM:
        def __init__(self): self.last_usage = {}; self.last_ttft_ms = 1.0; self.fast_calls = 0; self.reflect_calls = 0
        async def stream_fast_action(self, messages):
            self.fast_calls += 1
            if self.fast_calls <= 2:
                yield "click 500 400 left\n"   # same missed click twice -> cycle
            else:
                yield 'say "done"\ndone "ok"\n'
        async def reflect_low_thinking(self, messages):
            self.reflect_calls += 1
            return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}), reasoning_content="", elapsed_ms=1.0, usage={})
        async def aclose(self): return None

    async def _run(flag: bool):
        import shutil
        d = tmp_path / ("on" if flag else "off"); d.mkdir()
        cfg = AppConfig(); cfg.context.runs_dir = str(d); cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = False; cfg.agent.post_action_settle_ms = 0
        cfg.agent.watch_max_edge = 1024; cfg.agent.jpeg_quality = 55
        cfg.agent.zoom_retry_before_reflect = flag
        llm = _LLM()
        rt = SkyDiveRuntime(cfg, llm=llm, asr=MockASR("hi"), executor=DryRunExecutor(),
                            history=HistoryStore(d, session_id="zr"), frame_provider=provider)
        res = await rt.submit_text("click small target", source="text", wait=True)
        return res, llm

    res_on, llm_on = asyncio.run(_run(True))
    assert res_on["status"] == "completed"
    assert llm_on.fast_calls == 3          # 2 missed clicks + 1 zoom-assisted retry
    res_off, llm_off = asyncio.run(_run(False))
    assert llm_off.fast_calls == 2         # without grace, cycle goes to reflect after 2nd miss


def test_canvas_detection_and_bounds_validation():
    import io
    from PIL import Image
    from skydive_agent.agent.runtime import _bounds_error_for_action, _detect_canvas_bbox, _is_drawing_goal
    from skydive_agent.types import ScreenFrame

    im = Image.new("RGB", (1280, 826), (120, 120, 125))
    for x in range(310, 810):
        for y in range(80, 760):
            im.putpixel((x, y), (255, 255, 255))
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=80)
    fr = ScreenFrame(jpeg_bytes=buf.getvalue(), width=1280, height=826, seq=1, ts=0.0)
    bbox = _detect_canvas_bbox(fr)
    assert bbox is not None
    x0, y0, x1, y1 = bbox
    assert 300 <= x0 <= 320 and 70 <= y0 <= 90 and 800 <= x1 <= 820 and 750 <= y1 <= 770

    err = _bounds_error_for_action(parse_action_line("stroke 520 180 1360 970"), fr, canvas=bbox)
    assert err and "out_of_bounds" in err
    err2 = _bounds_error_for_action(parse_action_line("stroke 100 100 200 200"), fr, canvas=bbox)
    assert err2 and "out_of_canvas" in err2
    assert _bounds_error_for_action(parse_action_line("stroke 400 300 500 400 600 500"), fr, canvas=bbox) is None
    assert _bounds_error_for_action(parse_action_line("click 400 300"), fr, canvas=bbox) is None
    assert _bounds_error_for_action(parse_action_line("click 1500 900"), fr, canvas=bbox) is not None

    assert _is_drawing_goal("画一个小猫的写实轮廓吧") and _is_drawing_goal("draw a cat")
    assert not _is_drawing_goal("打开google浏览器，进入doc.qq.com，通过企业微信帐号登录")


def test_canvas_detection_survives_pen_strokes():
    import io
    from PIL import Image, ImageDraw
    from skydive_agent.agent.runtime import _detect_canvas_bbox
    from skydive_agent.types import ScreenFrame

    def _frame(im):
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=85)
        return ScreenFrame(jpeg_bytes=buf.getvalue(), width=1280, height=826, seq=1, ts=0.0)

    im = Image.new("RGB", (1280, 826), (120, 120, 125))
    d = ImageDraw.Draw(im)
    d.rectangle([310, 80, 810, 760], fill=(255, 255, 255))
    b0 = _detect_canvas_bbox(_frame(im))
    # sketch strokes inside the canvas must not shrink/change the detected canvas bbox
    d.line([(560, 200), (545, 150), (575, 130), (600, 160)], fill=(0, 0, 0), width=6)
    d.line([(400, 300), (520, 600)], fill=(0, 0, 0), width=6)
    d.line([(700, 120), (760, 700)], fill=(0, 0, 0), width=6)
    b1 = _detect_canvas_bbox(_frame(im))
    assert b0 is not None and b1 is not None
    assert abs(b1[0] - b0[0]) <= 8 and abs(b1[1] - b0[1]) <= 8
    assert abs(b1[2] - b0[2]) <= 8 and abs(b1[3] - b0[3]) <= 8
