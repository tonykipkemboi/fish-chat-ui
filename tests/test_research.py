"""Automatic search should reveal only the public keywords of the current lookup."""

import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
import web_search

import research


def item(index):
    return dict(
        url=f"https://museum{index}.org/visit",
        title="Museum hours",
        content=f"The museum opens at ten. Evidence {index}",
    )


class AutoSearch(unittest.IsolatedAsyncioTestCase):
    def test_cross_check_preserves_diverse_relevant_evidence(self):
        first = [
            dict(item(i), url=f"https://archive.org/article/{i}") for i in range(5)
        ]
        first[4]["content"] = "Camera X100 official battery test"
        second = [dict(item(i), url=f"https://video.example.org/{i}") for i in range(5)]
        second[4]["content"] = "X100 battery field measurements"
        second[3] = item(99)
        rows = research.combine(first, second, "X100 battery test")
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[:3], (first[4], second[4], second[3]))

    def setUp(self):
        self.lookup = self.enterContext(
            patch.object(web_search, "lookup", return_value=[item(1)])
        )
        runtime = server.Runtime()
        runtime.model = SimpleNamespace(generate=Mock(side_effect=self.generate))
        self.enterContext(patch.object(server, "runtime", runtime))
        self.c = server.Chat(AsyncMock(), server.Memory())
        self.decisions, self.internal, self.answers = [], [], []

    def generate(self, history, text, pcm, prompt, think, cancel, emit, **kw):
        if kw.get("max_tokens"):
            self.assertFalse(history)
            self.assertFalse(think)
            self.assertNotIn("private instructions", prompt)
            self.internal.append((text, pcm, prompt))
            sentence = self.decisions.pop(0)
        else:
            self.answers.append((prompt, kw))
            sentence = "Here's the answer."
        emit("delta", text=sentence, first_ms=1)
        return [text, sentence], {"first_ms": 1, "total_ms": 2, "limited": False}

    async def mode(self, on):
        await self.c.message(
            {
                "text": json.dumps(
                    dict(type="config", auto_search=on, prompt="private instructions")
                )
            }
        )

    async def speak(self, *steps):
        self.decisions.extend(steps)
        await self.c.submit(pcm=np.full(8000, 0.5, dtype=np.float32))
        await self.c.task
        self.assertFalse(self.events("error"))
        self.assertFalse(self.decisions)

    def events(self, kind):
        return [
            x.args[0]
            for x in self.c.ws.send_json.await_args_list
            if x.args[0]["type"] == kind
        ]

    async def test_local_and_offline(self):
        await self.mode(True)
        for decision in [
            "LOCAL",
            "KNOWN gravity",
            "no idea",
            "SEARCH",
            "SEARCH private key 12345",
            "SEARCH museum\nSECRET",
            "SEARCH 42 Sample Street",
            "SEARCH account@domain.net",
        ]:
            await self.speak(decision)
        await self.mode(False)
        self.assertIsNone(self.c.memory.public_topic)
        await self.speak()
        self.assertEqual(len(self.internal), 8)
        self.lookup.assert_not_called()
        self.assertEqual(len(self.answers), 9)

    async def test_capabilities_reflect_settings_without_a_lookup(self):
        await self.mode(True)
        await self.speak("TOOLS")
        self.assertIn("live web search through SearXNG", self.answers[-1][0])
        self.c.profile = "a" * 64
        with patch.object(research.tavily_mcp, "configured", return_value=True):
            await self.speak("LOCAL")
            self.assertIn("live web search through Tavily", self.answers[-1][0])
            self.assertIn("private instructions", self.answers[-1][0])
            await self.mode(False)
            await self.speak()
            self.assertIn("Automatic web search is OFF", self.answers[-1][0])
            self.assertIn("DISABLED", self.answers[-1][1]["runtime_state"])
            await self.mode(True)
            await self.speak("TOOLS")
            self.assertIn("enabled", self.answers[-1][1]["runtime_state"])
        self.lookup.assert_not_called()
        self.assertFalse(self.events("sources"))

    async def test_followup_and_reuse(self):
        await self.mode(True)
        self.c.memory.history = [["private conversation"]]
        await self.speak("SEARCH: Smithsonian DC hours", "ENOUGH")
        await self.speak("REUSE")
        await self.speak("SEARCH Smithsonian DC tickets", "ENOUGH")
        self.assertIn("Smithsonian DC hours", self.internal[2][2])
        self.assertNotIn("private conversation", self.internal[2][2])
        self.assertNotIn("The museum opens", self.internal[2][2])
        self.assertEqual(
            [x["reused"] for x in self.events("sources")], [False, True, False]
        )
        self.assertEqual(
            [x.args[0] for x in self.lookup.call_args_list],
            ["Smithsonian DC hours", "Smithsonian DC tickets"],
        )
        self.assertTrue(all("evidence" in kw for _, kw in self.answers))
        self.assertEqual(
            [x["text"] for x in self.events("delta")], ["Here's the answer."] * 3
        )
        await self.c.message({"text": '{"type":"reset"}'})
        self.assertIsNone(self.c.memory.public_topic)

    async def test_uncertainty_checks_another_engine_and_merges_sources(self):
        await self.mode(True)
        self.lookup.side_effect = [[item(1), item(2)], [item(2), item(3)]]
        await self.speak(
            "SEARCH museum hours", "CONFLICT", "official museum holiday opening times"
        )
        self.assertEqual([x["round"] for x in self.events("searching")], [1, 2])
        self.assertEqual(
            [x.kwargs["engine"] for x in self.lookup.call_args_list], ["yahoo", "brave"]
        )
        sources = self.events("sources")[0]
        self.assertEqual(len(sources["results"]), 3)
        self.assertEqual(len(sources["queries"]), 2)
        self.assertNotIn("content", sources["results"][0])
        self.assertNotIn("The museum opens", self.internal[-1][0])
        self.assertIn("Evidence 3", self.answers[0][1]["evidence"])

    async def test_deeper_followup_with_no_new_evidence(self):
        await self.mode(True)
        self.lookup.side_effect = [
            [item(1)],
            web_search.EmptyResults(),
            web_search.EmptyResults(),
        ]
        await self.speak("SEARCH museum hours", "ENOUGH")
        await self.speak(
            "DEEP museum hours",
            "museum official schedule",
            "museum opening hours report",
        )
        self.assertEqual(len(self.events("searching")), 3)
        self.assertTrue(self.events("sources")[-1]["reused"])
        self.assertIn("failed to provide independent confirmation", self.answers[-1][0])

    async def test_provider_down(self):
        self.lookup.side_effect = web_search.SearchError()
        await self.mode(True)
        await self.speak("SEARCH museum hours")
        self.assertIn("couldn't verify", self.answers[-1][0])
        self.assertFalse(self.events("sources"))
        self.assertFalse(self.c.memory.public_topic)

    async def test_disabling_and_cancelling_prevent_network(self):
        for mode in ("off", "stop"):
            cancel = threading.Event()
            allowed = True

            def disable(*args, **kwargs):
                nonlocal allowed
                if mode == "off":
                    allowed = False
                else:
                    cancel.set()

            self.decisions = ["SEARCH museum hours"]
            result = research.investigate(
                server.runtime.model,
                "hello",
                None,
                None,
                cancel,
                disable,
                lambda: allowed,
            )
            self.assertIsNone(result)
            self.lookup.assert_not_called()
