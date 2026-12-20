"""Connection-reuse (keep-alive) behaviour of UnifiedDualModeLLM, with feature toggle A/B.

Uses a tiny local asyncio HTTP/1.1 SSE server that keeps connections alive:
- conn_reuse=True : SSE stream is drained past [DONE] to EOF, so the socket returns to the pool
                    and the next request reuses it.
- conn_reuse=False: legacy behaviour — break at [DONE] leaves the chunked body unread, the
                    connection is discarded, and the next request opens a new TCP connection.
"""
import asyncio
import json

import pytest

from skydive_agent.config import LLMConfig, load_config
from skydive_agent.llm.client import UnifiedDualModeLLM


class _SSEServer:
    def __init__(self, *, close_after_first: bool = False, chunk_delay: float = 0.12):
        self.connections = 0
        self.requests = 0
        self.close_after_first = close_after_first
        self.chunk_delay = chunk_delay
        self._server = None
        self.port = 0

    async def start(self):
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self):
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, reader, writer):
        self.connections += 1
        first = True
        try:
            while True:
                head = await reader.readuntil(b"\r\n\r\n")
                cl = 0
                for line in head.split(b"\r\n"):
                    if line.lower().startswith(b"content-length:"):
                        cl = int(line.split(b":", 1)[1].strip())
                if cl:
                    await reader.readexactly(cl)
                self.requests += 1
                await self._respond(writer)
                if self.close_after_first and first:
                    writer.close()
                    await writer.wait_closed()
                    return
                first = False
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.CancelledError, OSError):
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def _respond(self, writer):
        def chunk(payload: bytes) -> bytes:
            return f"{len(payload):X}\r\n".encode() + payload + b"\r\n"

        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Connection: keep-alive\r\n\r\n"
        )
        writer.write(chunk(b'data: {"choices":[{"delta":{"content":"click 1 2 left"}}]}\n\n'))
        writer.write(chunk(b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n'))
        writer.write(chunk(b"data: [DONE]\n\n"))
        await writer.drain()
        await asyncio.sleep(self.chunk_delay)
        writer.write(b"0\r\n\r\n")
        await writer.drain()


async def _run_two_fast_calls(conn_reuse: bool, *, close_after_first: bool = False):
    srv = _SSEServer(close_after_first=close_after_first)
    await srv.start()
    llm = UnifiedDualModeLLM(
        LLMConfig(
            dialect="deepseek",
            base_url=f"http://127.0.0.1:{srv.port}/v1",
            model="mock-model",
            api_key_value="sk-test",
            conn_reuse=conn_reuse,
            fast_reasoning_effort="none",
            reflect_reasoning_effort="none",
        )
    )
    llm._dedup_checked = True
    llm._dedup_enabled = False
    msgs = [{"role": "user", "content": "click"}]
    outs = []
    try:
        for _ in range(2):
            buf = ""
            async for d in llm.stream_fast_action(msgs):
                buf += d
            outs.append(buf)
            await asyncio.sleep(0.02)
    finally:
        await llm.aclose()
        await srv.stop()
    return outs, srv


def test_conn_reuse_on_reuses_single_connection():
    outs, srv = asyncio.run(_run_two_fast_calls(True))
    assert outs == ["click 1 2 left", "click 1 2 left"]
    assert srv.requests == 2
    assert srv.connections == 1


def test_conn_reuse_off_legacy_opens_new_connection_each_stream():
    outs, srv = asyncio.run(_run_two_fast_calls(False))
    assert outs == ["click 1 2 left", "click 1 2 left"]
    assert srv.requests == 2
    assert srv.connections == 2


def test_conn_reuse_retries_once_on_stale_pooled_connection():
    outs, srv = asyncio.run(_run_two_fast_calls(True, close_after_first=True))
    assert outs == ["click 1 2 left", "click 1 2 left"]
    assert srv.requests == 2
    assert srv.connections == 2


def test_conn_reuse_env_toggle(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("SKYDIVE_LLM_CONN_REUSE", raising=False)
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("[llm]\n", encoding="utf-8")

    assert load_config(cfg_path).llm.conn_reuse is True
    monkeypatch.setenv("SKYDIVE_LLM_CONN_REUSE", "0")
    assert load_config(cfg_path).llm.conn_reuse is False
    monkeypatch.setenv("SKYDIVE_LLM_CONN_REUSE", "1")
    assert load_config(cfg_path).llm.conn_reuse is True
