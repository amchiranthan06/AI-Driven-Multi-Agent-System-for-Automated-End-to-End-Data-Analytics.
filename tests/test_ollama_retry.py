from __future__ import annotations

import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import httpx

from app.agents.base import BaseAgent
from app.agents.state import AnalyticsState
from app.llm.ollama_client import OllamaClient, OllamaStatus


class FakeResponse:
    def __init__(self, body: dict):
        self.body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self.body


class FakeAsyncClient:
    def __init__(self, handler, **_kwargs):
        self.handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, *_args, **_kwargs):
        return self.handler()


class AvailableOllamaClient(OllamaClient):
    async def status(self):
        return OllamaStatus(True, True, self.model, "available")


class ExampleAgent(BaseAgent):
    name = "example"
    title = "Example"
    system_prompt = ""

    def build_prompt(self, _state: AnalyticsState) -> str:
        return "write result"

    def fallback(self, _state: AnalyticsState, _reason: str) -> str:
        return "deterministic fallback"


class OllamaRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_generation_succeeds_on_first_call(self):
        calls = 0

        def handler():
            nonlocal calls
            calls += 1
            return FakeResponse({"message": {"content": "Final: ready"}, "done_reason": "stop"})

        client = OllamaClient(base_url="http://ollama", model="test")
        with patch("app.llm.ollama_client.httpx.AsyncClient", side_effect=lambda **kw: FakeAsyncClient(handler, **kw)):
            output, diagnostics = await client.generate_with_diagnostics("prompt", require_final_marker=True)

        self.assertEqual(output, "ready")
        self.assertEqual(calls, 1)
        self.assertEqual(diagnostics["attempts"], 1)

    async def test_transient_connection_failure_retries_once(self):
        calls = 0

        def handler():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise httpx.ConnectError("temporary connection failure")
            return FakeResponse({"message": {"content": "Final: recovered"}, "done_reason": "stop"})

        client = OllamaClient(base_url="http://ollama", model="test")
        with patch("app.llm.ollama_client.httpx.AsyncClient", side_effect=lambda **kw: FakeAsyncClient(handler, **kw)):
            output, diagnostics = await client.generate_with_diagnostics("prompt", require_final_marker=True)

        self.assertEqual(output, "recovered")
        self.assertEqual(calls, 2)
        self.assertEqual(diagnostics["attempts"], 2)

    async def test_exhausted_generation_uses_agent_fallback(self):
        calls = 0

        def handler():
            nonlocal calls
            calls += 1
            return FakeResponse({"message": {"content": "unmarked output"}, "done_reason": "stop"})

        client = AvailableOllamaClient(base_url="http://ollama", model="test")
        agent = ExampleAgent(client)
        with patch("app.llm.ollama_client.httpx.AsyncClient", side_effect=lambda **kw: FakeAsyncClient(handler, **kw)):
            result = await agent.run({"question": "test", "results": []})

        self.assertEqual(calls, 2)
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["output"], "deterministic fallback")


if __name__ == "__main__":
    unittest.main()
