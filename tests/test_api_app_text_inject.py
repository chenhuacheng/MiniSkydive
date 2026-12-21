"""HTTP /v1/input/text can target a live App WebSocket session by session_id."""

import json

from starlette.testclient import TestClient

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.server import create_app
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.llm.client import LLMCallResult


class _SayLLM:
    def __init__(self):
        self.last_usage = {}
        self.last_ttft_ms = 5.0

    async def stream_fast_action(self, messages):
        self.last_usage = {"prompt_tokens": 10}
        yield 'say "hello from app session"\ndone "ok"\n'

    async def reflect_low_thinking(self, messages):
        return LLMCallResult(content=json.dumps({"task_completed": True, "should_continue": False, "next_action_plan": ""}), reasoning_content="", elapsed_ms=2.0, usage={})

    async def aclose(self):
        return None


def test_input_text_routes_to_app_session(tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.agent.dry_run = True
    rt = SkyDiveRuntime(cfg, llm=_SayLLM(), asr=MockASR("hi"), history=HistoryStore(tmp_path, session_id="api-test"))
    app = create_app(runtime=rt)
    with TestClient(app) as client:
        with client.websocket_connect("/v1/session") as ws:
            ws.send_json({"type": "session.create", "data": {"mode": "dry-run"}})
            sid = None
            for _ in range(10):
                ev = ws.receive_json()
                if ev.get("type") == "session.created":
                    sid = ev.get("session") or (ev.get("data") or {}).get("session") or (ev.get("data") or {}).get("session_id")
                    break
            assert sid and sid.startswith("s_")
            # App-session routing also works for context/clear
            clr = client.post("/v1/context/clear", json={"session_id": sid})
            assert clr.status_code == 200 and clr.json()["ok"] is True
            stats = client.get(f"/v1/context?session_id={sid}")
            assert stats.status_code == 200 and stats.json().get("kept_turns", 0) == 0
            resp = client.post("/v1/input/text", json={"session_id": sid, "text": "hello"})
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "started"
            assert body["session_id"] == sid
            import time
            done = False
            for _ in range(100):
                sess = client.get("/v1/sessions").json()["sessions"]
                me = next((x for x in sess if x.get("session_id") == sid), None)
                if me and me.get("tasks_processed", 0) >= 1 and me.get("state") == "idle":
                    done = True
                    break
                time.sleep(0.03)
            assert done
