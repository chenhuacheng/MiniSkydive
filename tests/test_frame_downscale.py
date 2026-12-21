"""Per-step screenshot downscale (e.g. 1024 / q55) via SKYDIVE_FRAME_MAX_EDGE / _JPEG_QUALITY."""

import io
from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, load_config
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.types import ScreenFrame


def _jpeg(w, h, quality=95):
    im = Image.new("RGB", (w, h), (240, 240, 245))
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _runtime(tmp_path, *, max_edge, quality):
    cfg = AppConfig()
    cfg.context.runs_dir = str(tmp_path)
    cfg.agent.dry_run = True
    cfg.agent.watch_max_edge = max_edge
    cfg.agent.jpeg_quality = quality
    raw = _jpeg(1280, 826)
    frame = ScreenFrame(jpeg_bytes=raw, width=1280, height=826, seq=1, ts=0.0, mime_type="image/jpeg")
    rt = SkyDiveRuntime(
        cfg,
        llm=object(),
        asr=MockASR("hi"),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="ds"),
        frame_provider=lambda seq: frame,
    )
    return rt, frame


def test_capture_and_store_downscale_frames(tmp_path):
    rt, raw = _runtime(tmp_path, max_edge=1024, quality=55)
    saved = rt._capture_if_enabled("initial")
    assert saved.width == 1024 and saved.height == 660
    assert len(saved.jpeg_bytes) < len(raw.jpeg_bytes)
    # pull/fresh path must downscale as well
    saved2 = rt._store_captured_frame(raw, "after_step_1")
    assert saved2.width == 1024 and saved2.height == 660


def test_downscale_disabled_keeps_original(tmp_path):
    rt, raw = _runtime(tmp_path, max_edge=1280, quality=60)
    saved = rt._capture_if_enabled("initial")
    assert saved.width == 1280 and saved.height == 826


def test_frame_downscale_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SKYDIVE_FRAME_MAX_EDGE", "1024")
    monkeypatch.setenv("SKYDIVE_FRAME_JPEG_QUALITY", "55")
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[agent]\nwatch_max_edge = 1280\njpeg_quality = 60\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.agent.watch_max_edge == 1024
    assert cfg.agent.jpeg_quality == 55
