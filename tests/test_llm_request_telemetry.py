"""Per-request telemetry: gateway request id, completion response id, usage, image count."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from skydive_agent.config import LLMConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.types import ActionCommand, ActionResult


def _user_with_image() -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ],
        }
    ]


def test_fast_stream_and_reflect_capture_request_response_ids():
    def handler(req: httpx.Request):
        if req.method == "GET":
            return httpx.Response(404)
        body = json.loads(req.content.decode())
        if body["stream"]:
            sse = (
                'data: {"id":"resp-123","choices":[{"delta":{"content":"click 500 500\\n"}}]}\n\n'
                'data: {"id":"resp-123","choices":[],"usage":{"prompt_tokens":1024,"completion_tokens":7,'
                '"prompt_tokens_details":{"cached_tokens":900}}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                content=sse.encode(),
                headers={
                    "content-type": "text/event-stream",
                    "x-request-id": "req-abc",
                    "x-trace-id": "trace-xyz",
                },
            )
        return httpx.Response(
            200,
            headers={"x-request-id": "req-ref", "x-trace-id": "trace-ref"},
            json={
                "id": "resp-ref",
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = UnifiedDualModeLLM(LLMConfig(dialect="qwen4"), http_client=http)
            out = "".join([c async for c in llm.stream_fast_action(_user_with_image())])
            fast = {
                "request_id": llm.last_request_id,
                "response_id": llm.last_response_id,
                "trace_id": llm.last_trace_id,
                "prompt_images": llm.last_prompt_images,
                "usage": dict(llm.last_usage),
                "llm_ms": llm.last_llm_ms,
                "ttft_ms": llm.last_ttft_ms,
            }
            ref = await llm.reflect_low_thinking(_user_with_image())
        return out, fast, ref

    out, fast, ref = asyncio.run(run())
    assert out == "click 500 500\n"
    assert fast["request_id"] == "req-abc"
    assert fast["response_id"] == "resp-123"
    assert fast["trace_id"] == "trace-xyz"
    assert fast["prompt_images"] == 1
    assert fast["usage"]["completion_tokens"] == 7
    assert fast["llm_ms"] is not None and fast["llm_ms"] > 0
    assert fast["ttft_ms"] is not None and fast["ttft_ms"] > 0
    assert ref.request_id == "req-ref"
    assert ref.response_id == "resp-ref"
    assert ref.trace_id == "trace-ref"
    assert ref.prompt_images == 1


def test_history_log_actions_persists_llm_telemetry(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    store = HistoryStore(runs_dir, session_id="desktop", include_legacy_sessions=False)
    cmd = ActionCommand(verb="click", args={"x": 500, "y": 500}, raw="click 500 500")
    store.log_actions(
        1,
        "click 500 500",
        [ActionResult(command=cmd, ok=True)],
        ttft_ms=1234.5,
        llm_meta={
            "request_id": "req-abc",
            "response_id": "resp-123",
            "trace_id": "trace-xyz",
            "prompt_images": 3,
            "prompt_tokens": 1024,
            "cached_tokens": 900,
            "completion_tokens": 7,
            "llm_ms": 1500.0,
        },
    )
    events_path = runs_dir / "desktop" / "events.jsonl"
    events = [json.loads(l) for l in events_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    fa = [e for e in events if e.get("kind") == "fast_action"][-1]
    assert fa["request_id"] == "req-abc"
    assert fa["response_id"] == "resp-123"
    assert fa["trace_id"] == "trace-xyz"
    assert fa["prompt_images"] == 3
    assert fa["prompt_tokens"] == 1024
    assert fa["cached_tokens"] == 900
    assert fa["completion_tokens"] == 7
    assert fa["llm_ms"] == 1500.0
    assert fa["ttft_ms"] == 1234.5
    hist = (runs_dir / "desktop" / "history.txt").read_text(encoding="utf-8")
    assert "req=req-abc" in hist
    assert "resp=resp-123" in hist
    assert "trace=trace-xyz" in hist
    assert "imgs=3" in hist
    assert "pt=1024" in hist
    assert "cached=900" in hist
    assert "ct=7" in hist
    assert "llm_ms=1500.0" in hist


def test_history_log_actions_without_meta_keeps_legacy_shape(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    store = HistoryStore(runs_dir, session_id="desktop", include_legacy_sessions=False)
    store.log_actions(1, "wait 100", [])
    events = [json.loads(l) for l in (runs_dir / "desktop" / "events.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fa = [e for e in events if e.get("kind") == "fast_action"][-1]
    assert "request_id" not in fa and "response_id" not in fa and fa["ttft_ms"] is None


def test_request_id_header_extraction_supports_deepseek_and_tokenlink():
    from skydive_agent.llm.client import _request_id_from_headers

    ds, ds_trace = _request_id_from_headers(
        {"x-ds-request-id": "ds-req", "x-ds-trace-id": "ds-trace"}
    )
    assert ds == "ds-req" and ds_trace == "ds-trace"
    tl, tl_trace = _request_id_from_headers({"x-request-id": "tl-req", "x-trace-id": "tl-trace"})
    assert tl == "tl-req" and tl_trace == "tl-trace"
    assert _request_id_from_headers({}) == (None, None)
