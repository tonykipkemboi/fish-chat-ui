import json
import sys
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
from voices import LANGUAGES, match_voice


class FakeWS:
    def __init__(self):
        self.events = []

    async def send_json(self, obj):
        self.events.append(obj)

    async def send_bytes(self, data):
        self.events.append(data)


class FakeModel:
    def generate(self, hist, text, pcm, prompt, think, cancel, emit):
        emit("delta", text="Testing.", first_ms=3)
        return [text, len(pcm) if pcm is not None else 0], {
            "first_ms": 3,
            "kept": len(hist),
            "limited": False,
        }


class TestChat(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(find_spec("lingua"), "Optional voice language detector")
    def test_language_examples_and_ambiguous_fallback(self):
        options = {"heart", *(v for _, v, _ in LANGUAGES.values())}
        for code, (_, voice, line) in LANGUAGES.items():
            self.assertEqual(
                match_voice(line, "heart", options), "heart" if code == "en" else voice
            )
        spanish = "Sabías que el café es la segunda bebida más consumida en el mundo, solo superada por el agua?"
        self.assertEqual(match_voice(spanish, "heart", options), "dora")
        self.assertIsNone(match_voice("42", "heart", options))
        self.assertIsNone(match_voice("Nairobi", "heart", options))

    def setUp(self):
        runtime = server.Runtime()
        runtime.voice = SimpleNamespace(options={"lessac": "Lessac", "amy": "Amy"})
        runtime.model = FakeModel()
        self.p = patch.object(server, "runtime", runtime)
        self.p.start()
        self.addCleanup(self.p.stop)
        self.c = server.Chat(FakeWS(), server.Memory())
        self.runtime = runtime
        runtime.speak = lambda s, voice: b"abc" if voice == "lessac" else voice.encode()
        self.pcm = np.full(6400, 12000, dtype="<i2").tobytes()

    async def message(self, kind, **kw):
        await self.c.message({"text": json.dumps({"type": kind, **kw})})

    async def test_conversation(self):
        await self.message("text", text="Hello")
        await self.c.task
        self.assertEqual(
            [x.get("type") if isinstance(x, dict) else x for x in self.c.ws.events],
            ["begin", "delta", "cue", b"abc", "done"],
        )
        await self.message("config", speak=False)
        await self.message("clip", text="Repeat this")
        await self.c.message({"bytes": self.pcm})
        await self.c.task
        self.assertEqual(self.c.ws.events[-1]["kept"], 1)
        self.assertEqual(self.c.ws.events.count(b"abc"), 1)
        self.assertEqual(self.c.memory.history, [["Hello", 0], ["Repeat this", 6400]])
        await self.message("reset")
        self.assertFalse(self.c.memory.history)

    async def test_voice_per_session_and_turn(self):
        other = server.Chat(FakeWS(), server.Memory())
        await self.message("config", voice="amy")
        self.assertEqual(other.voice_id, "lessac")
        await self.message("text", text="Hello")
        await self.message("config", voice="lessac")
        await self.c.task
        self.assertIn(b"amy", self.c.ws.events)
        self.assertEqual(self.c.ws.events[0]["voice"], "amy")
        await self.c.message({"bytes": self.pcm})
        await self.c.task
        self.assertIn(b"abc", self.c.ws.events)
        await self.message("config", voice="../../file")
        self.assertEqual(self.c.voice_id, "lessac")
        self.assertEqual(server.voice_preview("unknown").status_code, 404)

    async def test_native_audio_rate_and_caption_offsets(self):
        self.runtime.voice.options["heart"] = "Heart"
        await self.message("config", voice="heart")

        def generate(*args, **kwargs):
            emit = args[-1]
            emit("delta", text="Hi 🐟. ")
            emit("delta", text="Next.")
            return ["Hi", 0], {"first_ms": 2}

        self.runtime.model.generate = generate
        await self.message("text", text="Hi")
        await self.c.task
        events = self.c.ws.events
        self.assertEqual(events[0]["sample_rate"], 24000)
        self.assertEqual(events[2], {"type": "cue", "start": 0, "end": 7})
        self.assertEqual(events[5], {"type": "cue", "start": 7, "end": 12})
        self.assertEqual(events[6], b"heart")

    async def test_language_change_is_per_reply_and_scoped_to_chat(self):
        self.runtime.voice.options.update(heart="Heart", lanfrica="Lanfrica")
        prompts = []
        original = self.runtime.model.generate

        def capture(*args, **kwargs):
            prompts.append(args[3])
            return original(*args, **kwargs)

        self.runtime.model.generate = capture
        await self.message("config", voice="heart", language="sw", prompt="Be brief.")
        await self.message("text", text="Hello")
        await self.message("config", voice="heart", language="auto", prompt="Be brief.")
        await self.c.task
        self.assertIn("Kiswahili", prompts[0])
        self.assertIn("Be brief.", prompts[0])
        self.assertIn(b"lanfrica", self.c.ws.events)
        with patch.object(server, "match_voice", return_value="lanfrica"):
            await self.message("text", text="Hello")
            await self.c.task
        self.assertEqual(prompts[1], "Be brief.")
        cue = self.c.ws.events[-3]
        self.assertEqual(cue["sample_rate"], 22050)
        self.assertEqual(cue["voice"], "lanfrica")
        self.assertEqual(self.c.voice_id, "heart")
        await self.message("config", voice="heart", language="bogus")
        self.assertEqual(self.c.language, "")
        self.assertEqual(set(self.runtime.status()["languages"]), {"en", "sw"})

    async def test_stopping_does_not_store_partial_reply(self):
        await self.message("text", text="Keep talking")
        await self.message("stop")
        self.assertFalse(self.c.memory.history)
        self.assertEqual(self.c.ws.events[-1]["type"], "stopped")

    async def test_only_one_live_call(self):
        self.runtime.detector = SimpleNamespace(reset=lambda: None)
        await self.message("call")
        other = server.Chat(FakeWS(), server.Memory())
        with self.assertRaises(ValueError):
            await other.message({"text": '{"type":"call"}'})
        await self.message("hangup")
        self.assertIsNone(self.runtime.caller)

    async def test_continuous_speech(self):
        self.runtime.detector = SimpleNamespace(reset=lambda: None)
        await self.message("call")
        self.c.samples = bytearray(self.pcm * 150)
        self.runtime.detect = lambda *args: [
            dict(event="speech", start_sample=0, end_sample=960000)
        ]
        await self.c.hear(self.pcm)
        await self.c.task
        self.runtime.detect = lambda *args: [
            dict(event="speech", start_sample=0, end_sample=965120)
        ]
        await self.c.hear(self.pcm)
        self.assertEqual(
            len(
                [
                    e
                    for e in self.c.ws.events
                    if isinstance(e, dict) and e["type"] == "begin"
                ]
            ),
            1,
        )

    def test_ip_and_origin(self):
        c = SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"), headers={"host": "test:8908"}
        )
        with patch.multiple(
            server,
            PROXY="test:8908",
            PHONE="192.0.2.12",
            SPARK="192.0.2.2",
            OWNER=sha256(b"caller").hexdigest(),
        ):
            self.assertFalse(server.allowed(c))
            c.headers["tailscale-user-login"] = "caller"
            self.assertTrue(server.allowed(c))
            c.client.host = "192.0.2.13"
            self.assertFalse(server.allowed(c))
            c.headers["host"] = "192.0.2.2:8908"
            self.assertFalse(server.allowed(c))
            c.client.host = "192.0.2.12"
            self.assertTrue(server.allowed(c))

    async def test_invalid_clip(self):
        for data in (b"", b"x", bytes(8800), bytes(1920002)):
            with self.assertRaises(ValueError):
                await self.c.message({"bytes": data})


if __name__ == "__main__":
    unittest.main()
