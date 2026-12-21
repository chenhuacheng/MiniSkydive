"""Voice sensitivity tuning: VAD env overrides + noisy-room transcript gates."""

from skydive_agent.api.skydive_session import _parse_voice_prefixes, _voice_gate_reason
from skydive_agent.config import load_config


def _load(tmp_path, monkeypatch, env):
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in list(env):
        monkeypatch.setenv(k, env[k])
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[vad]\nsilero_threshold = 0.60\nstart_ms = 90\nhangover_ms = 300\n\n[agent]\nearly_action_on_partial = true\nvoice_min_chars = 0\n", encoding="utf-8")
    return load_config(cfg_path)


def test_vad_and_voice_env_overrides(tmp_path, monkeypatch):
    for k in (
        "SKYDIVE_VAD_SILERO_THRESHOLD", "SKYDIVE_VAD_SPEECH_DBFS", "SKYDIVE_VAD_START_MS",
        "SKYDIVE_VAD_HANGOVER_MS", "SKYDIVE_EARLY_ACTION_ON_PARTIAL", "SKYDIVE_EARLY_ACTION_MIN_CHARS",
        "SKYDIVE_VOICE_MIN_CHARS", "SKYDIVE_VOICE_PREFIXES",
    ):
        monkeypatch.delenv(k, raising=False)
    cfg = _load(tmp_path, monkeypatch, {
        "SKYDIVE_VAD_SILERO_THRESHOLD": "0.80",
        "SKYDIVE_VAD_START_MS": "240",
        "SKYDIVE_VAD_HANGOVER_MS": "700",
        "SKYDIVE_EARLY_ACTION_ON_PARTIAL": "0",
        "SKYDIVE_EARLY_ACTION_MIN_CHARS": "5",
        "SKYDIVE_VOICE_MIN_CHARS": "4",
        "SKYDIVE_VOICE_PREFIXES": "帮我, 打开 ，搜索",
    })
    assert cfg.vad.silero_threshold == 0.80
    assert cfg.vad.start_ms == 240
    assert cfg.vad.hangover_ms == 700
    assert cfg.agent.early_action_on_partial is False
    assert cfg.agent.early_action_min_chars == 5
    assert cfg.agent.voice_min_chars == 4
    assert _parse_voice_prefixes(cfg.agent.voice_command_prefixes) == ("帮我", "打开", "搜索")


def test_voice_gate_reason_short_and_prefix():
    assert _voice_gate_reason("嗯。", min_chars=3) == "too_short(1<3)"
    assert _voice_gate_reason("继续。", min_chars=3).startswith("too_short")  # 2 chars < 3 -> rejected
    assert _voice_gate_reason("打开微信", min_chars=3) is None
    assert _voice_gate_reason("打开微信", min_chars=4) is None
    assert _voice_gate_reason("是吧。", min_chars=3).startswith("too_short")
    assert _voice_gate_reason("那其实就是说其实", min_chars=0, prefixes=("打开", "帮我")) == "no_command_prefix"
    assert _voice_gate_reason("帮我打开浏览器", min_chars=0, prefixes=("打开", "帮我")) is None
    assert _voice_gate_reason("嗯", min_chars=0, prefixes=()) is None
