"""Run an end-to-end check from a machine on the owner's tailnet. This uses the model."""

import argparse
import asyncio
import json
import secrets
import time
import wave
from pathlib import Path

import numpy as np
import websockets


async def check(url, clip, live, out):
    def samples(path):
        with wave.open(str(path)) as f:
            assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (
                16000,
                1,
                2,
            )
            return f.readframes(f.getnframes())

    url = url.rstrip("/")
    target = (
        url.replace("https://", "wss://").replace("http://", "ws://")
        + "/chat?s="
        + secrets.token_hex(16)
    )
    async with websockets.connect(
        target, origin=url, open_timeout=30, max_size=4_000_000
    ) as ws:

        async def cmd(kind, **extra):
            await ws.send(json.dumps(dict(type=kind, **extra)))

        async def receive(name):
            start = time.monotonic()
            chunks = []
            text = ""
            while True:
                frame = await asyncio.wait_for(ws.recv(), timeout=100)
                if isinstance(frame, bytes):
                    if not chunks:
                        print(
                            "First audio after", round(time.monotonic() - start, 2), "s"
                        )
                    chunks.append(frame)
                    continue
                msg = json.loads(frame)
                if msg["type"] == "delta":
                    text += msg["text"]
                    continue
                print(msg, flush=True)
                if msg["type"] == "error":
                    raise RuntimeError(msg["message"])
                if msg["type"] == "done":
                    sound = b"".join(chunks)
                    assert text and "<think>" not in text and len(sound) > 1600
                    assert (
                        np.abs(np.frombuffer(sound, dtype="<i2").astype(float)).max()
                        > 100
                    )
                    print(
                        name,
                        repr(text),
                        "audio",
                        round(len(sound) / 44100, 2),
                        "s",
                        flush=True,
                    )
                    if out:
                        with wave.open(str(out / (name + ".wav")), "wb") as f:
                            f.setnchannels(1)
                            f.setsampwidth(2)
                            f.setframerate(22050)
                            f.writeframes(sound)
                    return text

        meta = json.loads(await ws.recv())
        print(meta, flush=True)
        if not meta["ready"]:
            raise SystemExit("Waiting for Fish.")
        await cmd("config", speak=True, think=False)
        if live:
            assert meta["live"]
            await cmd("call")
            assert json.loads(await ws.recv())["type"] == "listening"
            data = bytes(16000) + samples(clip) + bytes(96000)
            for i in range(0, len(data), 2560):
                await ws.send(data[i : i + 2560])
                await asyncio.sleep(0.08)
            await receive("live")
            await cmd("hangup")
            assert json.loads(await ws.recv())["type"] == "stopped"
        else:
            await cmd(
                "text",
                text="Remember that my test color is purple. Reply with just OK.",
            )
            await receive("first")
            await cmd("text", text="What was my test color? Answer in one word.")
            assert "purple" in (await receive("memory")).lower()
            await cmd("reset")
            assert json.loads(await ws.recv())["type"] == "stopped"
            await ws.send(samples(clip))
            await receive("audio")
            await cmd("text", text="Repeat the question I asked in that audio message.")
            await receive("recall")
        await cmd("reset")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("clip", type=Path)
    p.add_argument("--live", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    asyncio.run(check(a.url, a.clip, a.live, a.out))
