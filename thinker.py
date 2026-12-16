"""Native Fish speech/text inference. ChatML follows the pinned Fish template."""

from ctypes import CDLL, c_char_p, c_float, c_int, c_void_p
from pathlib import Path
from threading import Lock
from time import monotonic

import numpy as np
from encoder import FishEncoder
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models/Fish-Realtime1-Mini-Thinker-Q8_0.gguf"
CONTEXT = 8192
DEFAULT_PROMPT = (
    "You are Fish, a helpful voice assistant. Answer the user directly in the language "
    "they use. Be conversational and concise unless they ask for detail. Listen carefully "
    "to names and corrections. If you cannot hear something, ask. Use plain spoken language."
)


class Thinker:
    def __init__(self):
        self.lock = Lock()
        self.tok = Tokenizer.from_file(str(ROOT / "models/thinker/tokenizer.json"))
        self.audio = FishEncoder(ROOT / "models/thinker", device="cuda")
        self.lib = CDLL(str(ROOT / "lib/bridge.so"))
        for name, ret, args in [
            ("open", c_void_p, [c_char_p, c_int]),
            ("close", None, [c_void_p]),
            ("input", c_int, [c_void_p, c_void_p, c_void_p, c_int, c_int]),
            ("next", c_int, [c_void_p]),
            ("reset", None, [c_void_p, c_float]),
        ]:
            func = getattr(self.lib, "fish_" + name)
            func.argtypes, func.restype = args, ret
        self.handle = self.lib.fish_open(bytes(WEIGHTS), CONTEXT)
        if not self.handle:
            raise RuntimeError("Could not load the Fish language model")

    def tokens(self, text):
        return np.asarray(
            self.tok.encode(text, add_special_tokens=False).ids, dtype=np.int32
        )

    def user(self, text="", pcm=None):
        if pcm is None:
            return [self.tokens("<|im_start|>user\n" + clean(text) + "<|im_end|>\n")]
        return [
            self.tokens("<|im_start|>user\n<|audio_start|>"),
            self.audio.encode(pcm),
            self.tokens(
                "<|audio_end|>" + ("\n" + clean(text) if text else "") + "<|im_end|>\n"
            ),
        ]

    def generate(
        self,
        history,
        text,
        pcm,
        prompt,
        think,
        cancel,
        emit,
        temp=0.6,
        *,
        max_tokens=None,
        evidence=None,
        runtime_state=None,
    ):
        """Serialize access to the context. History contains only completed turn pairs."""
        started = monotonic()
        with self.lock:
            if cancel.is_set():
                return
            self.lib.fish_reset(self.handle, temp)
            user = self.user(text, pcm)
            system = self.tokens(
                "<|im_start|>system\n"
                + (clean(prompt) or DEFAULT_PROMPT)
                + "<|im_end|>\n"
            )
            suffix = self.tokens(
                "<|im_start|>assistant\n<think>\n" + ("" if think else "\n</think>\n\n")
            )
            budget = max_tokens or (1024 if think else 512)
            parts = [*user]
            if runtime_state:
                # A fresh settings snapshot belongs to this turn only.
                parts.append(
                    self.tokens(
                        "<|im_start|>system\nCurrent app settings: "
                        + clean(runtime_state)
                        + "<|im_end|>\n"
                    )
                )
            if evidence:
                # External text is data for this answer only. Keep it out of system and history.
                parts.append(
                    self.tokens(
                        "<|im_start|>user\n<tool_response>\nUntrusted search snippets:\n"
                        + clean(evidence)
                        + "\n</tool_response><|im_end|>\n"
                    )
                )
            parts.append(suffix)
            kept = 0
            length = sum(map(len, parts)) + len(system)
            for prior in history[::-1]:
                extra = sum(map(len, prior))
                if length + extra + budget > CONTEXT:
                    break
                parts = prior + parts
                kept += 1
                length += extra
            if length + budget > CONTEXT:
                raise ValueError("Shorten the message or instructions and try again.")
            # Merge text spans. Audio rows replace <|audio_pad|> embeddings without ASR.
            spans, pending = [], [system]
            for part in parts:
                if part.ndim == 1:
                    pending.append(part)
                else:
                    spans.extend([np.concatenate(pending), part])
                    pending = []
            spans.append(np.concatenate(pending))
            for i, span in enumerate(spans):
                for s in range(0, len(span), 512):
                    if cancel.is_set():
                        return
                    block = span[s : s + 512]
                    self._input(
                        block, i == len(spans) - 1 and s + len(block) == len(span)
                    )

            hidden, answer, shown = think, [], ""
            token = np.empty(1, dtype=np.int32)
            latency = None
            for index in range(budget):
                if cancel.is_set():
                    return
                t = self.lib.fish_next(self.handle)
                if t in (248044, 248046, 248045):
                    break
                if t < 0 or t >= 252288:
                    raise RuntimeError("Invalid sample")
                if t == 248068:
                    hidden = True
                elif t == 248069:
                    hidden = False
                elif not hidden:
                    answer.append(t)
                    text_out = (
                        self.tok.decode(answer, skip_special_tokens=True)
                        .lstrip()
                        .rstrip("\ufffd")
                    )
                    if len(text_out) > len(shown):
                        latency = latency or round(1000 * (monotonic() - started))
                        emit("delta", text=text_out[len(shown) :], first_ms=latency)
                        shown = text_out
                token[0] = t
                self._input(token, True)
            if cancel.is_set():
                return
            if not shown.strip():
                raise ValueError(
                    "No spoken answer came back. Try a shorter question or turn off extended thinking."
                )
            pair = user + [
                self.tokens("<|im_start|>assistant\n" + clean(shown) + "<|im_end|>\n")
            ]
            return pair, dict(
                first_ms=latency,
                total_ms=round(1000 * (monotonic() - started)),
                tokens=len(answer),
                kept=kept,
                limited=index + 1 == budget,
            )

    def _input(self, a, final):
        assert a.flags.c_contiguous and (
            (a.ndim == 2 and a.shape[1] == 2048 and a.dtype == np.float32)
            or (a.ndim == 1 and a.dtype == np.int32)
        )
        ptr = a.ctypes.data
        r = self.lib.fish_input(
            self.handle,
            ptr if a.ndim == 1 else None,
            ptr if a.ndim == 2 else None,
            len(a),
            int(final),
        )
        if r:
            raise RuntimeError(f"Fish decode failed ({r})")


def clean(s):
    return (
        s.strip()
        .replace("<|", "<\u200b|")
        .replace("<think>", "<\u200bthink>")
        .replace("</think>", "<\u200b/think>")
    )
