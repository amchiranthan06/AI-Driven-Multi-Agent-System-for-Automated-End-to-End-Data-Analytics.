from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.agents import graph as graph_module
from app.api import analytics as analytics_api


class FakeAgent:
    def __init__(self, name: str):
        self.name = name
        self.title = name.title()

    async def run(self, state):
        return {"agent": self.name, "title": self.title, "status": "complete", "output": "ok"}


class GraphStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_yields_each_compiled_graph_node_as_progress(self):
        agents = [FakeAgent("first"), FakeAgent("second"), FakeAgent("third")]
        state = {"question": "test", "results": []}

        with patch.object(graph_module, "AGENTS", agents):
            async def collect():
                return [item async for item in graph_module.stream_analytics_state(state)]

            results = await asyncio.wait_for(collect(), timeout=5)

        self.assertEqual([item["agent"] for item in results], ["first", "second", "third"])
        self.assertEqual([item["agent"] for item in state["results"]], ["first", "second", "third"])
        self.assertEqual([item["agent"] for item in state["agent_timings"]], ["first", "second", "third"])
        self.assertTrue(all(item["seconds"] >= 0 for item in state["agent_timings"]))

    async def test_stream_endpoint_emits_progress_and_final_state_from_graph(self):
        agents = [FakeAgent("first"), FakeAgent("second")]
        with patch.object(graph_module, "AGENTS", agents), patch.object(
            analytics_api, "generate_chart_artifacts", new=AsyncMock(return_value=[])
        ):
            response = await analytics_api.stream(
                question="Analyze this sample",
                dataset_id="",
                dataset_preview="x,target\n1,0\n2,1\n",
                target_column="target",
            )
            chunks = [chunk async for chunk in response.body_iterator]

        body = "".join(chunk.decode() if isinstance(chunk, bytes) else chunk for chunk in chunks)
        self.assertEqual(body.count("event: agent_result"), 2)
        self.assertIn('"agent": "first"', body)
        self.assertIn('"agent": "second"', body)
        self.assertIn("event: final_state", body)
        self.assertIn("event: done", body)


if __name__ == "__main__":
    unittest.main()
