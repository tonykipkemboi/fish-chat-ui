"""Single-call wrapper for the streaming engine shipped with Realtime1-Mini-ATD.

Load one detector on a worker and serialize access to it. Feed all mic samples,
including silence. Reset between calls, leaving the model resident.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

CHUNK = 5120  # 320 ms at 16 kHz
LOOKAHEAD = 240  # 15 ms of additional input for the final STFT window
EVENTS = {
    "<|background_user_silent|>": "silence",
    "<|background_user_speak|>": "speech",
    "<|background_third_party|>": "other",
    "<|user_turn_taken|>": "start",
    "<|user_backchannel|>": "backchannel",
    "<|user_turn_end_eager|>": "eager",
    "<|user_turn_resumed|>": "resume",
    "<|user_turn_end|>": "end",
}


def _load_engine(model_dir, device):
    # The trusted local snapshot includes its own Python modules. Keep their
    # relative imports isolated from Thinker's code and the app's sys.path.
    root = Path(model_dir).resolve(strict=True)
    spec = importlib.util.spec_from_file_location(
        "_fish_chat_atd",
        root / "streaming_engine.py",
        submodule_search_locations=[str(root)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    engine = module.AtdStreamingEngine(root, device=device, preroll_chunks=4)
    engine.warmup()
    return engine


class TurnDetector:
    def __init__(self, model_dir, device="cuda"):
        self._engine = _load_engine(model_dir, device)
        self._buf = np.empty(CHUNK + LOOKAHEAD, dtype=np.float32)
        self.reset()

    def reset(self):
        self._engine.reset()
        self._count = 0
        self._needed = CHUNK + LOOKAHEAD
        self._start = self._onset = None
        self._quiet = 0
        self._pending = False

    def feed(self, pcm, playing=False):
        """Consume any number of raw mono 16 kHz float samples in [-1, 1].

        Each returned dict has event, end_sample (exclusive, since reset),
        start_sample (first speech of the active turn, or None) and step_ms.
        Use 'start' to interrupt, 'end' to commit, 'eager' only to speculate.
        Set playing from assistant reply commit until playback stops.
        """
        samples = np.asarray(pcm, dtype=np.float32)
        if (
            samples.ndim != 1
            or not np.isfinite(samples).all()
            or np.any(np.abs(samples) > 1)
        ):
            raise ValueError("Expected finite 16 kHz mono PCM in [-1, 1]")
        ticks = []
        while samples.size:
            n = min(self._needed - self._count, samples.size)
            self._buf[self._count : self._count + n] = samples[:n]
            self._count += n
            samples = samples[n:]
            if self._count == self._needed:
                result = self._engine.step(self._buf[: self._needed], playing=playing)
                self._count, self._needed = 0, CHUNK
                ticks.append(self._tick(result, playing))
        return ticks

    def _tick(self, result, playing):
        event = EVENTS[result.decoded_token]
        end = (result.chunk + 1) * CHUNK
        if event == "backchannel" and not playing:
            event = "start" if self._start is None else "speech"
        if event in ("speech", "start", "resume"):
            if self._quiet or self._onset is None:
                self._onset = end - CHUNK
            self._quiet = 0
            self._pending = False
        else:
            self._quiet += 1
        # Recover a missed onset from the most recent speech if the decoder
        # emits a valid end without an explicit turn-taken token.
        if self._start is None and event in ("start", "eager", "resume", "end"):
            self._start = self._onset
        if event == "eager":
            self._pending = True
        # An idle backchannel opens a turn outside the engine's state machine.
        # Apply the same six-chunk silence timeout to those recovered turns.
        if self._start is not None and self._quiet >= 6 and not self._pending:
            event = "end"
        start = self._start
        if event == "end":
            self._start = self._onset = None
            self._pending = False
        elif result.reset_due is not None and self._start is None:
            self._onset = None
        return dict(
            event=event, start_sample=start, end_sample=end, step_ms=result.step_ms
        )
