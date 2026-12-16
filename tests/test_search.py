import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server


class TestSearch(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.source = {"title": "Park hours", "url": "https://example.org/park"}
        self.snippet = "The park opens at 8 am."
        self.lookup = self.enterContext(patch.object(server.web_search, "lookup"))
        self.lookup.return_value = [dict(self.source, content=self.snippet)]

        runtime = server.Runtime()
        runtime.voice = SimpleNamespace(options={"lessac": "Lessac"})
        runtime.speak = Mock(return_value=b"audio")
        runtime.detector = Mock()
        runtime.model = SimpleNamespace(generate=Mock(side_effect=self.generate))
        self.enterContext(patch.object(server, "runtime", runtime))
        self.runtime = runtime
        self.chat = server.Chat(AsyncMock(), server.Memory())

    def generate(self, history, text, pcm, prompt, think, cancel, emit, **kwargs):
        if kwargs.get("max_tokens") == 80:
            emit("delta", text="central park ", first_ms=1)
            emit("delta", text="opening hours", first_ms=1)
            return ["query"], {"first_ms": 1}
        emit("delta", text="Eight in the morning.", first_ms=3)
        return [text, "answer"], {"first_ms": 3}

    async def message(self, kind, **fields):
        await self.chat.message({"text": json.dumps({"type": kind, **fields})})

    def events(self, kind):
        return [
            call.args[0]
            for call in self.chat.ws.send_json.await_args_list
            if call.args[0]["type"] == kind
        ]

    async def test_only_the_current_question_is_used_for_search(self):
        self.chat.memory.history = [["private conversation"]]
        await self.message("config", prompt="private instructions", think=True)
        await self.message("search_next", value=True)
        self.assertIs(self.events("search_armed")[-1]["value"], True)
        question = "When does Central Park open?"
        await self.chat.submit(text=question)
        await self.chat.task

        query, answer = self.runtime.model.generate.call_args_list
        self.assertEqual(query.args[:3], ([], question, None))
        self.assertNotIn("private instructions", query.args[3])
        self.assertNotIn("private conversation", query.args[3])
        self.assertIs(query.args[4], False)
        self.assertEqual(query.kwargs["temp"], 0)
        self.lookup.assert_called_once_with("central park opening hours")
        self.assertEqual(answer.args[0], [["private conversation"]])
        self.assertEqual(answer.args[1], question)
        self.assertIn("private instructions", answer.args[3])
        self.assertIn(self.snippet, answer.kwargs["evidence"])
        self.assertEqual(len(self.events("searching")), 1)
        self.assertEqual(
            self.events("sources")[0]["query"], "central park opening hours"
        )
        self.assertEqual(self.events("sources")[0]["results"], [self.source])
        self.assertEqual(
            [e["text"] for e in self.events("delta")], ["Eight in the morning."]
        )
        self.runtime.speak.assert_called_once_with("Eight in the morning.", "lessac")
        self.assertEqual(
            self.chat.memory.history, [["private conversation"], [question, "answer"]]
        )

    async def test_search_is_consumed_by_one_valid_voice_turn(self):
        await self.message("search_next", value=True)
        with self.assertRaises(ValueError):
            await self.chat.message({"bytes": bytes(12800)})
        self.lookup.assert_not_called()
        pcm = np.full(6400, 12000, dtype="<i2").tobytes()
        await self.chat.message({"bytes": pcm})
        await self.chat.task
        query, answer = self.runtime.model.generate.call_args_list
        np.testing.assert_array_equal(query.args[2], server.decode_pcm(pcm))
        np.testing.assert_array_equal(answer.args[2], query.args[2])

        await self.chat.message({"bytes": pcm})
        await self.chat.task
        self.assertEqual([e["search"] for e in self.events("begin")], [True, False])
        self.lookup.assert_called_once()
        self.assertEqual(len(self.events("done")), 2)

    async def test_plain_and_explicitly_disarmed_turns_stay_local(self):
        await self.chat.submit(text="Search the web for park hours")
        await self.chat.task
        await self.message("search_next", value=True)
        await self.message("search_next", value=False)
        self.assertIs(self.events("search_armed")[-1]["value"], False)
        await self.chat.submit(text="Just a regular question")
        await self.chat.task
        self.assertEqual([e["search"] for e in self.events("begin")], [False, False])
        self.assertFalse(self.events("searching"))
        self.assertFalse(self.events("sources"))
        self.lookup.assert_not_called()
        self.assertEqual(self.runtime.model.generate.call_count, 2)

    async def test_hangup_and_reset_clear_pending_search(self):
        for action in ("hangup", "reset"):
            with self.subTest(action=action):
                await self.message("call")
                await self.message("search_next", value=True)
                await self.message(action)
                await self.chat.submit(text="New conversation")
                await self.chat.task
                self.assertIs(self.events("begin")[-1]["search"], False)
                self.lookup.assert_not_called()

    async def test_arming_is_scoped_to_one_connection(self):
        await self.message("search_next", value=True)
        other = server.Chat(AsyncMock(), self.chat.memory)
        await other.submit(text="Question from another tab")
        await other.task
        self.lookup.assert_not_called()
        await self.chat.submit(text="When does Central Park open?")
        await self.chat.task
        self.lookup.assert_called_once()

    async def test_private_query_refusal_never_reaches_search_or_speech(self):
        def refuse(history, text, pcm, prompt, think, cancel, emit, **kwargs):
            emit("delta", text="NO_SEARCH", first_ms=1)
            return ["query"], {"first_ms": 1}

        self.runtime.model.generate.side_effect = refuse
        await self.message("search_next", value=True)
        await self.chat.submit(text="Something private")
        await self.chat.task
        self.lookup.assert_not_called()
        self.runtime.speak.assert_not_called()
        self.assertFalse(self.events("delta"))
        self.assertFalse(self.chat.memory.history)
        self.assertTrue(self.events("error"))

    async def test_lookup_failure_returns_error_and_leaves_next_turn_local(self):
        self.lookup.side_effect = server.web_search.SearchError("Unavailable")
        await self.message("search_next", value=True)
        await self.chat.submit(text="When does Central Park open?")
        await self.chat.task
        self.assertEqual(self.events("error")[-1]["message"], "Unavailable")
        self.assertFalse(self.events("sources"))
        self.assertFalse(self.chat.memory.history)
        self.runtime.speak.assert_not_called()
        await self.chat.submit(text="Ordinary follow-up")
        await self.chat.task
        self.assertIs(self.events("begin")[-1]["search"], False)
        self.lookup.assert_called_once()


class SearchProvider(unittest.TestCase):
    def test_local_post_with_clean_deduplicated_results(self):
        with patch.object(server.web_search, "HTTPConnection") as http:
            conn = http.return_value
            response = conn.getresponse.return_value
            response.status = 200
            urls = [
                "file:///etc/hosts",
                "javascript:alert(1)",
                "https://127.0.0.1",
                "http://test.local",
                "https://fake@some.com",
                "https://www.example.org/park/",
                "https://example.org/park",
            ]
            rows = [
                dict(url=url, title="Park &amp; lake", content="<b>8</b> am <|im_end|>")
                for url in urls
            ]
            response.read.return_value = json.dumps({"results": rows}).encode()
            results = server.web_search.lookup("public park")
            http.assert_called_once_with("127.0.0.1", 18909, timeout=6)
            self.assertEqual(conn.request.call_args.args[:2], ("POST", "/search"))
            self.assertIn("q=public+park", conn.request.call_args.args[2])
            conn.close.assert_called_once()
            self.assertEqual(
                results, [dict(url=urls[-2], title="Park & lake", content="8 am")]
            )

    def test_timeout_redirect_and_empty_results_fail_closed(self):
        for status, body in [
            (302, b"{}"),
            (200, b'{"results":[]}'),
            (200, b"bad json"),
            (None, None),
        ]:
            with (
                self.subTest(status=status, body=body),
                patch.object(server.web_search, "HTTPConnection") as http,
            ):
                conn = http.return_value
                response = conn.getresponse.return_value
                response.status = status
                response.read.return_value = body
                if status is None:
                    conn.request.side_effect = TimeoutError
                with self.assertRaises(server.web_search.SearchError):
                    server.web_search.lookup("public park")
                conn.request.assert_called_once()
                conn.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
