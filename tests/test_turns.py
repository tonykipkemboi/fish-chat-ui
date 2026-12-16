"""From fish-chat: python -m unittest discover -s tests -p test_turns.py"""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from turns import CHUNK, LOOKAHEAD, TurnDetector


class StubEngine:
    def __init__(self, tokens):
        self.tokens = tokens

    def reset(self):
        self.inputs = []

    def step(self, pcm, playing):
        idx = len(self.inputs)
        self.inputs.append((pcm.copy(), playing))
        token = self.tokens[idx] if idx < len(self.tokens) else "background_user_silent"
        return SimpleNamespace(
            chunk=idx, decoded_token=f"<|{token}|>", step_ms=45.0, reset_due=None
        )


class TestTurns(unittest.TestCase):
    def make(self, *tokens):
        self.engine = StubEngine(tokens)
        with patch("turns._load_engine", return_value=self.engine):
            return TurnDetector("unused")

    def test_packet_boundaries_and_reset(self):
        d = self.make()
        pcm = np.linspace(-1, 1, CHUNK * 4 + LOOKAHEAD, dtype=np.float32)
        self.assertEqual(d.feed(pcm[:CHUNK]), [])
        ticks = d.feed(pcm[CHUNK : CHUNK + LOOKAHEAD], playing=True)
        ticks.extend(d.feed(pcm[CHUNK + LOOKAHEAD :]))
        self.assertEqual(
            [t["end_sample"] for t in ticks], [CHUNK * i for i in range(1, 5)]
        )
        self.assertEqual(
            [p for _, p in self.engine.inputs], [True, False, False, False]
        )
        np.testing.assert_array_equal(
            np.concatenate([v for v, _ in self.engine.inputs]), pcm
        )
        d.feed(pcm[:100])
        d.reset()
        self.assertEqual(d.feed(pcm[:CHUNK]), [])
        self.assertEqual(d.feed(pcm[CHUNK : CHUNK + LOOKAHEAD])[0]["end_sample"], CHUNK)

    def test_eager_is_not_commit(self):
        d = self.make(
            "background_user_speak",
            "user_turn_taken",
            "user_turn_end_eager",
            "user_turn_resumed",
            "user_turn_end",
            "background_third_party",
        )
        ticks = d.feed(np.zeros(CHUNK * 6 + LOOKAHEAD))
        self.assertEqual(
            [t["event"] for t in ticks],
            ["speech", "start", "eager", "resume", "end", "other"],
        )
        self.assertEqual(ticks[4]["start_sample"], 0)
        self.assertIsNone(ticks[5]["start_sample"])

    def test_backchannels(self):
        d = self.make("user_backchannel")
        pcm = np.zeros(CHUNK * 7 + LOOKAHEAD)
        self.assertEqual(
            [t["event"] for t in d.feed(pcm, playing=True)],
            ["backchannel"] + ["silence"] * 6,
        )
        d.reset()
        self.assertEqual(
            [t["event"] for t in d.feed(pcm)], ["start"] + ["silence"] * 5 + ["end"]
        )

    def test_invalid_pcm_does_not_shift_clock(self):
        d = self.make()
        for pcm in ([[0]], [np.nan], [2]):
            with self.assertRaises(ValueError):
                d.feed(pcm)
        self.assertEqual(d.feed(np.zeros(CHUNK + LOOKAHEAD - 1)), [])

    @unittest.skipUnless(
        os.getenv("FISH_ATD_DIR"), "requires local ATD checkpoint and CUDA"
    )
    def test_real_bundled_sample(self):
        import soundfile

        root = Path(os.environ["FISH_ATD_DIR"])
        pcm, sr = soundfile.read(root / "examples/sample_speech.wav", dtype="float32")
        self.assertEqual(sr, 16000)
        d = TurnDetector(root)
        ticks = [t for i in range(0, len(pcm), 1600) for t in d.feed(pcm[i : i + 1600])]
        self.assertEqual(len(ticks), 26)
        self.assertEqual(
            [t["event"] for t in ticks if t["event"] in ("start", "end")],
            ["start", "end"],
        )


if __name__ == "__main__":
    unittest.main()
