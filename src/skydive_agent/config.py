"""Typed configuration for skydive-agent (defaults -> TOML -> SKYDIVE_DS_* env overrides)."""
from __future__ import annotations

import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]")
_NON_VISIBLE_ASCII_RE = re.compile(r"[^\x21-\x7e]+")


def sanitize_ascii_field(raw: str | None) -> str:
    """Normalize mobile/macOS IME punctuation & strip non-ASCII/control/Option-key chars (e.g. '\\xdf' ß, '\\xa0')."""
    if not raw:
        return ""
    s = _UNICODE_DASH_RE.sub("-", raw).replace("：", ":").replace("／", "/").strip()
    return _NON_VISIBLE_ASCII_RE.sub("", s)


def sanitize_api_token(raw: str | None) -> str:
    """Strip whitespace and any non-ASCII bytes from HTTP Bearer tokens so httpx never fails ASCII header encoding."""
    return sanitize_ascii_field(raw)


def _safe_cwd() -> Path | None:
    """Return `Path.cwd()` or `None` if the process working directory was deleted/unmounted."""
    try:
        return Path.cwd()
    except OSError:
        return None


def _default_user_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Skydive-Agent"
    if sys.platform == "win32":
        local_appdata = os.environ.get("LOCALAPPDATA")
        base = Path(local_appdata) if local_appdata else (Path.home() / "AppData" / "Local")
        return base / "MiniSkydive"
    return Path.home() / ".local" / "share" / "skydive-agent"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8790


@dataclass
class LLMConfig:
    dialect: str = "deepseek"  # OpenAI-compatible wire dialect ("deepseek" | "qwen4")
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "your-vision-model"
    api_key_env: str = "SKYDIVE_API_TOKEN"
    api_key_value: str = ""
    api_key_cleared: bool = False
    fallback_base_url: str = ""
    fallback_model: str = ""
    fallback_api_key_value: str = ""
    timeout_s: float = 60.0
    action_max_tokens: int = 768
    # Top-level reasoning_effort sent on fast action calls. "none" disables CoT on endpoints
    # (e.g. hy4-flash) that ignore chat_template_kwargs.enable_thinking; "" omits the field.
    fast_reasoning_effort: str = "none"
    reflect_max_tokens: int = 6144
    reflect_reasoning_effort: str = "low"
    reflect_effort_int: int | None = 25
    # Keep-alive connection reuse for the model API (pool idle expiry below provider timeout,
    # drain SSE to EOF so connections return to the pool, retry once on a stale pooled socket).
    # Toggle off (SKYDIVE_LLM_CONN_REUSE=0) to restore the legacy behaviour for A/B.
    conn_reuse: bool = True
    conn_keepalive_expiry_s: float = 50.0

    def api_key(self) -> str | None:
        if self.api_key_cleared:
            return None
        if self.api_key_value:
            cleaned = sanitize_api_token(self.api_key_value)
            if cleaned:
                return cleaned
        for env_name in (
            self.api_key_env,
            "SKYDIVE_LLM_API_KEY",
            "SKYDIVE_API_TOKEN",
            "SKYDIVE_DS_LLM_API_KEY",
            "OPENAI_API_KEY",
        ):
            if env_name and (val := os.environ.get(env_name)):
                if cleaned := sanitize_api_token(val):
                    return cleaned
        return None


@dataclass
class ContextConfig:
    max_tokens: int = 131072  # 128K context window (auto-clamped if server advertises a smaller max_model_len)
    reserve_output_tokens: int = 4096
    evict_high_ratio: float = 0.90
    rollover_idle_ratio: float = 0.85  # Proactive rollover + background KV re-prefill once model output stops
    evict_target_ratio: float = 0.50  # Keep ~50% recent fast/slow interaction tail + compacted summary on rollover
    pin_prefix_tokens: int = 0  # 0 = lock System Prompt only (optional >0 pins earliest N tokens)
    keep_initial_frame: bool = False  # False = avoid pinning stale hours-old screenshots in 7x24 sessions
    compact_evicted_summary: bool = True
    prefill_on_rollover: bool = True
    max_summary_chars: int = 3200
    image_token_estimate: int = 900
    runs_dir: str = "runs"
    persistent_desktop_memory: bool = True
    desktop_memory_id: str = "desktop"
    restore_recent_memory: bool = True


@dataclass
class VADConfig:
    backend: str = "silero"  # silero (local CPU ONNX) | auto | energy
    sample_rate: int = 16000
    frame_ms: int = 30
    speech_dbfs: float = -38.0
    silero_threshold: float = 0.5
    silero_model_path: str = ""
    start_ms: int = 90
    hangover_ms: int = 450
    streaming_partial: bool = True
    partial_min_ms: int = 300
    partial_interval_ms: int = 250


@dataclass
class ASRConfig:
    mode: str = "local"  # local (built-in SenseVoice-Small int8) | http (remote OpenAI-compatible) | ws | auto | mock
    endpoint: str = "http://127.0.0.1:8001/v1/audio/transcriptions"
    model: str = "FunAudioLLM/SenseVoiceSmall"
    local_model_dir: str = ""
    api_key_env: str = "SKYDIVE_ASR_TOKEN"
    api_key_value: str = ""
    api_key_cleared: bool = False
    language: str = ""
    timeout_s: float = 15.0

    def api_key(self) -> str | None:
        if self.api_key_cleared:
            return None
        if self.api_key_value:
            cleaned = sanitize_api_token(self.api_key_value)
            if cleaned:
                return cleaned
        for env_name in (self.api_key_env, "SKYDIVE_ASR_API_KEY", "SKYDIVE_ASR_TOKEN", "SKYDIVE_DS_ASR_API_KEY"):
            if env_name and (val := os.environ.get(env_name)):
                if cleaned := sanitize_api_token(val):
                    return cleaned
        return None


@dataclass
class AgentConfig:
    max_steps_per_task: int = 36
    fast_burst_max_steps: int = 12  # Fast closed-loop steps before escalating to slow planner/verifier
    reflect_mode: str = "smart"  # "smart" (skip slow only for pure non-GUI Q&A; ALWAYS verify GUI tasks) | "always"
    coord_space: str = "pixel"  # "pixel" (native WxH screenshot pixels) | "normalized" (0..1000)
    device_target: str = "auto"  # "auto" (macos/windows host) | "macos" | "windows" | "android" ("phone")
    adb_serial: str = ""  # Optional Android ADB device serial (e.g. "emulator-5554" or "192.168.1.20:5555")
    adb_path: str = "adb"
    dry_run: bool = True
    post_action_settle_ms: int = 250
    post_action_fresh_timeout_ms: int = 400
    auto_capture_screen: bool = False
    # Continuous visual screen-change trigger (audio + vision dual-driven)
    proactive_screen_watch: bool = False
    watch_min_interval_s: float = 0.6
    watch_min_change_ratio: float = 0.03
    watch_post_action_cooldown_s: float = 0.8
    active_stream_min_interval_s: float = 0.12
    active_stream_min_change_ratio: float = 0.012
    think_frame_interval_ms: int = 180
    watch_max_edge: int = 1470
    jpeg_quality: int = 65
    # Streaming partial-speech speculative early execution
    early_action_on_partial: bool = True
    early_action_min_chars: int = 3
    early_action_max_per_utterance: int = 5
    # Upper bound for a single `wait MS` action (the model's requests are clamped to this)
    max_wait_ms: int = 5000
    # Hard safety cap on reflector / slow-tool LLM calls per task (0/16 -> stall-guard limit)
    max_reflect_calls_per_task: int = 16
    # After a click produced no visible change (zoom crop generated), allow one extra fast retry
    # instead of immediately handing the cycle to reflect.
    zoom_retry_before_reflect: bool = True
    # Generic speed toggles (env-overridable for A/B):
    # chain safe non-observational commands (open_app + open_url) into one fast turn
    allow_safe_command_chaining: bool = True
    # enforce command-only fast replies for Qwen4-35B-A3B models only (auto-appended by runtime;
    # user-typed task text is never modified); env SKYDIVE_FAST_STRICT_OUTPUT
    fast_strict_command_only: bool = True
    # trust a clean fast `done` (no errors/escalation/cycle) and skip the extra final reflect.
    # Default off to keep the upstream verify contract; enable with SKYDIVE_REFLECT_SKIP_FINAL_DONE=1.
    reflect_skip_final_on_clean_done: bool = False
    # Voice input sensitivity gates (0 / "" = disabled)
    voice_min_chars: int = 0  # ignore transcripts shorter than N meaningful characters
    voice_command_prefixes: str = ""  # comma-separated command-prefix allowlist for noisy rooms
    # Voice "stop/cancel" control words: exact-match transcripts stop the running task instead of
    # starting a new one (and bypass voice_min_chars / voice_command_prefixes).
    voice_stop_words: str = "停,停下,停止,取消,别动,算了,暂停,stop,cancel,pause"
    # Route macOS mouse clicks through the in-process MacOSExecutor (always stamps
    # kCGMouseEventClickState >= 1) instead of the App Swift executor. Opt-in workaround for App
    # builds whose Swift QuartzActionExecutor still only stamps ClickState for clickState > 1
    # (dropping clicks on custom-drawn controls such as WeCom's sidebar tiles).
    # Enable with SKYDIVE_PREFER_LOCAL_MOUSE=1.
    prefer_local_mouse: bool = False
    # Slow-model memory recall & controlled bash tool loop
    allow_slow_bash: bool = True
    slow_bash_timeout_s: float = 30.0
    slow_max_tool_rounds: int = 12


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


def _apply_section(target: Any, data: dict[str, Any]) -> None:
    for k, v in data.items():
        if hasattr(target, k):
            setattr(target, k, v)


def _load_local_env(env_path: Path) -> None:
    """Populate missing env vars from a local gitignored `.env.local` file."""
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg = AppConfig()
    if path is not None:
        p = Path(path).expanduser().resolve()
        in_app_bundle = ".app/Contents/" in p.as_posix()
        if in_app_bundle:
            _load_local_env(_default_user_data_dir() / ".env.local")
        _load_local_env(p.parent / ".env.local")
        # Per-machine overrides live outside the signed .app bundle (e.g. coord_space for a local
        # model), so switching them never requires touching/resigning the bundle.
        _load_local_env(_default_user_data_dir() / ".env.local")
        with p.open("rb") as fh:
            raw = tomllib.load(fh)
        for sec in ("server", "llm", "context", "vad", "asr", "agent"):
            if isinstance(raw.get(sec), dict):
                _apply_section(getattr(cfg, sec), raw[sec])
        # Resolve relative runs_dir safely: never write inside a signed/read-only `.app` bundle or read-only DMG!
        runs_p = Path(cfg.context.runs_dir).expanduser()
        if not runs_p.is_absolute():
            base_dir = _default_user_data_dir() if (in_app_bundle or not os.access(p.parent, os.W_OK)) else p.parent
            cfg.context.runs_dir = str((base_dir / runs_p).resolve())
    else:
        runs_p = Path(cfg.context.runs_dir).expanduser()
        if not runs_p.is_absolute():
            cwd = _safe_cwd()
            if cwd is None or not os.access(cwd, os.W_OK):
                cfg.context.runs_dir = str((_default_user_data_dir() / runs_p).resolve())

    if v := os.environ.get("SKYDIVE_DS_HOST"):
        cfg.server.host = v
    if v := os.environ.get("SKYDIVE_DS_PORT"):
        cfg.server.port = int(v)
    if v := os.environ.get("SKYDIVE_DS_DIALECT"):
        cfg.llm.dialect = v
    if v := (os.environ.get("SKYDIVE_API_BASE_URL") or os.environ.get("SKYDIVE_DS_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")):
        cfg.llm.base_url = v.rstrip("/")
    if v := (os.environ.get("SKYDIVE_MODEL") or os.environ.get("SKYDIVE_DS_LLM_MODEL")):
        cfg.llm.model = v
    if v := (
        os.environ.get("SKYDIVE_LLM_API_KEY")
        or os.environ.get("SKYDIVE_API_TOKEN")
        or os.environ.get("SKYDIVE_DS_LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    ):
        cfg.llm.api_key_value = v
    if v := (os.environ.get("SKYDIVE_FALLBACK_API_BASE_URL") or os.environ.get("SKYDIVE_FALLBACK_LLM_BASE_URL")):
        cfg.llm.fallback_base_url = v.rstrip("/")
    if v := (os.environ.get("SKYDIVE_FALLBACK_MODEL") or os.environ.get("SKYDIVE_FALLBACK_LLM_MODEL")):
        cfg.llm.fallback_model = v
    if v := (os.environ.get("SKYDIVE_FALLBACK_API_TOKEN") or os.environ.get("SKYDIVE_FALLBACK_API_KEY")):
        cfg.llm.fallback_api_key_value = v
    if v := (os.environ.get("SKYDIVE_ASR_MODE") or os.environ.get("SKYDIVE_DS_ASR_MODE")):
        cfg.asr.mode = v
    if "SKYDIVE_FAST_REASONING_EFFORT" in os.environ:
        cfg.llm.fast_reasoning_effort = os.environ["SKYDIVE_FAST_REASONING_EFFORT"].strip()
    if "SKYDIVE_REFLECT_REASONING_EFFORT" in os.environ:
        cfg.llm.reflect_reasoning_effort = os.environ["SKYDIVE_REFLECT_REASONING_EFFORT"].strip()
    if v := os.environ.get("SKYDIVE_LLM_CONN_REUSE"):
        cfg.llm.conn_reuse = v.strip().lower() not in {"0", "false", "no", "off"}
    if v := os.environ.get("SKYDIVE_LOCAL_ASR_DIR"):
        cfg.asr.local_model_dir = v
    if v := (os.environ.get("SKYDIVE_ASR_URL") or os.environ.get("SKYDIVE_DS_ASR_ENDPOINT")):
        cfg.asr.endpoint = v
    if v := (os.environ.get("SKYDIVE_ASR_MODEL") or os.environ.get("SKYDIVE_DS_ASR_MODEL")):
        cfg.asr.model = v
    if v := os.environ.get("SKYDIVE_ASR_LANGUAGE"):
        cfg.asr.language = v.strip()
    if v := (
        os.environ.get("SKYDIVE_ASR_API_KEY")
        or os.environ.get("SKYDIVE_ASR_TOKEN")
        or os.environ.get("SKYDIVE_DS_ASR_API_KEY")
    ):
        cfg.asr.api_key_value = v
    if v := os.environ.get("SKYDIVE_DS_DRY_RUN"):
        cfg.agent.dry_run = v.lower() in {"1", "true", "yes", "on"}
    if v := (os.environ.get("SKYDIVE_TARGET") or os.environ.get("SKYDIVE_DEVICE_TARGET")):
        cfg.agent.device_target = v.strip().lower()
    if v := (os.environ.get("SKYDIVE_ADB_SERIAL") or os.environ.get("ANDROID_SERIAL")):
        cfg.agent.adb_serial = v.strip()
    if v := os.environ.get("SKYDIVE_ADB_PATH"):
        cfg.agent.adb_path = v.strip()
    if v := os.environ.get("SKYDIVE_COORD_SPACE"):
        cfg.agent.coord_space = v.strip().lower()
    # VAD / voice sensitivity overrides (keep tuning outside the signed .app bundle)
    for env_name, attr, cast in (
        ("SKYDIVE_VAD_SILERO_THRESHOLD", "silero_threshold", float),
        ("SKYDIVE_VAD_SPEECH_DBFS", "speech_dbfs", float),
        ("SKYDIVE_VAD_START_MS", "start_ms", int),
        ("SKYDIVE_VAD_HANGOVER_MS", "hangover_ms", int),
        ("SKYDIVE_VAD_PARTIAL_MIN_MS", "partial_min_ms", int),
        ("SKYDIVE_VAD_PARTIAL_INTERVAL_MS", "partial_interval_ms", int),
    ):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip():
            try:
                setattr(cfg.vad, attr, cast(raw.strip()))
            except ValueError:
                pass
    if v := os.environ.get("SKYDIVE_EARLY_ACTION_ON_PARTIAL"):
        cfg.agent.early_action_on_partial = v.strip().lower() not in {"0", "false", "no", "off"}
    if v := os.environ.get("SKYDIVE_EARLY_ACTION_MIN_CHARS"):
        try:
            cfg.agent.early_action_min_chars = int(v.strip())
        except ValueError:
            pass
    if v := os.environ.get("SKYDIVE_VOICE_MIN_CHARS"):
        try:
            cfg.agent.voice_min_chars = int(v.strip())
        except ValueError:
            pass
    if v := os.environ.get("SKYDIVE_VOICE_PREFIXES"):
        cfg.agent.voice_command_prefixes = v.strip()
    if v := os.environ.get("SKYDIVE_VOICE_STOP_WORDS"):
        cfg.agent.voice_stop_words = v.strip()
    if v := os.environ.get("SKYDIVE_MAX_WAIT_MS"):
        try:
            cfg.agent.max_wait_ms = int(v.strip())
        except ValueError:
            pass
    if v := os.environ.get("SKYDIVE_MAX_STEPS"):
        try:
            cfg.agent.max_steps_per_task = int(v.strip())
        except ValueError:
            pass
    if v := os.environ.get("SKYDIVE_FAST_BURST"):
        try:
            cfg.agent.fast_burst_max_steps = int(v.strip())
        except ValueError:
            pass
    if v := os.environ.get("SKYDIVE_POST_ACTION_SETTLE_MS"):
        try:
            cfg.agent.post_action_settle_ms = int(v.strip())
        except ValueError:
            pass
    if v := os.environ.get("SKYDIVE_ALLOW_COMMAND_CHAIN"):
        cfg.agent.allow_safe_command_chaining = v.strip().lower() not in {"0", "false", "no", "off"}
    if v := os.environ.get("SKYDIVE_FAST_STRICT_OUTPUT"):
        cfg.agent.fast_strict_command_only = v.strip().lower() not in {"0", "false", "no", "off"}
    if v := os.environ.get("SKYDIVE_REFLECT_SKIP_FINAL_DONE"):
        cfg.agent.reflect_skip_final_on_clean_done = v.strip().lower() not in {"0", "false", "no", "off"}
    if v := os.environ.get("SKYDIVE_MAX_REFLECT_CALLS"):
        try:
            cfg.agent.max_reflect_calls_per_task = int(v.strip())
        except ValueError:
            pass
    if v := os.environ.get("SKYDIVE_ZOOM_RETRY_BEFORE_REFLECT"):
        cfg.agent.zoom_retry_before_reflect = v.strip().lower() not in {"0", "false", "no", "off"}
    if v := os.environ.get("SKYDIVE_PREFER_LOCAL_MOUSE"):
        cfg.agent.prefer_local_mouse = v.strip().lower() not in {"0", "false", "no", "off"}
    # Per-machine LLM API key stored outside the signed .app bundle (so switching providers
    # never requires editing/resigning the bundle). Overrides token from .env.local / App env.
    key_file = _default_user_data_dir() / "llm_api_key.txt"
    if key_file.is_file():
        key = key_file.read_text(encoding="utf-8").strip()
        if key:
            cfg.llm.api_key_value = key
    return cfg
