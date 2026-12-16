"""Private, single-person voice playground. No disk conversation store or cloud inference."""

import asyncio
import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import tavily_mcp
import uvicorn
import web_search
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from voices import (
    DEFAULT_VOICE,
    KOKORO,
    LANGUAGES,
    VOICE_LANGUAGE,
    VoiceBank,
    language_options,
    match_voice,
    sample_rate,
)

import research

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
MAX_SAMPLES = 60 * 16000
PHONE = os.getenv("PHONE_IP")
SPARK = os.getenv("SPARK_IP")
PROXY = os.getenv("RELAY_HOST")
OWNER = os.getenv("LOGIN_HASH")
log = logging.getLogger("uvicorn.error")


def search_profile(c):
    """Only the authenticated Tailscale relay can choose an account."""
    if (
        not PROXY
        or not c.client
        or c.client.host != "127.0.0.1"
        or c.headers.get("host") != PROXY
    ):
        return None
    login = c.headers.get("tailscale-user-login", "")
    if not login:
        return None
    identity = hashlib.sha256(login.encode()).hexdigest()
    if identity == OWNER or identity in os.getenv("FISH_EXTRA_LOGIN_HASHES", "").split(
        ","
    ):
        return identity
    return None


def search_status(profile):
    return dict(
        tavily_setup=bool(profile),
        search_provider=(
            "tavily" if profile and tavily_mcp.configured(profile) else "searxng"
        ),
    )


def response_prompt(prompt, enabled, provider):
    """Describe the app's actual capabilities even on turns that need no lookup."""
    if enabled is None:
        return prompt  # Older clients have no automatic-search control.
    base = prompt or (
        "You are Fish, a helpful voice assistant. Answer concisely in the speaker's "
        "language. Use plain, conversational speech and ask if you couldn't hear."
    )
    if enabled:
        service = "Tavily" if provider == "tavily" else "SearXNG"
        state = (
            f"You have live web search through {service} in this chat. It is ON. "
            "The app automatically looks up public information for you and provides "
            "the results when needed. You can verify facts and investigate follow-ups. "
            "If asked about access, describe this capability accurately. Only claim "
            "you ran a search when results or a lookup status are provided."
        )
    else:
        state = (
            "Automatic web search is OFF in this chat. If current information or "
            "web access is requested, explain how to enable Automatic web search "
            "in Settings. Do not claim to have checked the web."
        )
    return f"{base}\nToday is {date.today()}. {state} Mention tools only when relevant."


def allowed(c):
    host = c.headers.get("host", "")
    if not c.client:
        return False
    if c.client.host == "127.0.0.1":
        if host in ("127.0.0.1:18908", "localhost:18908"):
            return True
        if PROXY and host == PROXY:
            return search_profile(c) is not None
    return bool(PHONE and SPARK and c.client.host == PHONE and host == f"{SPARK}:8908")


def total_bytes(folder):
    try:
        return sum(p.stat().st_blocks * 512 for p in folder.rglob("*") if p.is_file())
    except OSError:
        return 0


@dataclass
class Memory:
    history: list = field(default_factory=list)
    updated: float = field(default_factory=time.monotonic)
    public_topic: research.Research | None = None


class Runtime:
    def __init__(self):
        self.model = self.detector = self.voice = self.caller = None
        self.starting = self.failed = self.atd_failed = False
        self.memories = {}
        self.tts_lock = threading.Lock()
        self.turn_lock = threading.Lock()

    def expire(self):
        expired = [
            k for k, v in self.memories.items() if time.monotonic() - v.updated > 1800
        ]
        for k in expired:
            del self.memories[k]

    def memory(self, key):
        self.expire()
        if key not in self.memories and len(self.memories) >= 12:
            del self.memories[
                min(self.memories, key=lambda k: self.memories[k].updated)
            ]
        m = self.memories.setdefault(key, Memory())
        m.updated = time.monotonic()
        return m

    def status(self):
        ready = self.model is not None
        if ready:
            stage = "Ready"
        elif self.failed:
            stage = "Model unavailable"
        elif self.starting:
            stage = "Loading the model"
        elif (MODELS / "thinker.verified").is_file():
            stage = "Preparing the model"
        else:
            stage = "Downloading the model"
        return dict(
            atd_gb=round(
                min(
                    9.75,
                    (total_bytes(MODELS / "atd") + total_bytes(ROOT / "atd-recovery"))
                    / 1e9,
                ),
                1,
            )
            if not self.detector
            else 9.8,
            ready=ready,
            web_search=True,
            auto_search=True,
            voice=self.voice is not None,
            voices=self.voice.options if self.voice else {},
            languages=language_options(self.voice.options) if self.voice else {},
            kokoro=[k for k in KOKORO if self.voice and k in self.voice.options],
            live=self.detector is not None,
            stage=stage,
            gb=round(min(72.36, total_bytes(MODELS / "thinker") / 1e9), 1)
            if not ready
            else 72.4,
        )

    def load_voice(self):
        self.voice = VoiceBank(MODELS / "piper")

    def speak(self, text, voice_id):
        spoken = re.sub(r"[`*#_~]", "", text).strip()
        if not spoken or not self.voice:
            return b""
        with self.tts_lock:
            return self.voice.synthesize(voice_id, spoken[:1500])

    def reset_detector(self):
        with self.turn_lock:
            self.detector.reset()

    def detect(self, pcm, playing):
        with self.turn_lock:
            return self.detector.feed(pcm, playing)

    def load_model(self):
        from thinker import Thinker

        model = Thinker()
        warm = model.generate(
            [],
            "Say hello in one word.",
            None,
            "",
            False,
            threading.Event(),
            lambda *a, **k: None,
            temp=0,
        )
        if not warm:
            raise RuntimeError("Warmup failed")
        self.model = model
        log.info("Fish Thinker loaded and warmed up")

    def load_atd(self):
        from turn_worker import TurnWorker

        self.detector = TurnWorker(MODELS / "atd")
        log.info("Fish ATD ready")

    async def boot(self):
        try:
            await asyncio.to_thread(self.load_voice)
        except Exception:
            log.exception("Voice initialization failed")
        while True:
            if self.detector and not self.detector.proc.is_alive():
                self.detector = None
                self.atd_failed = False
            if (
                not self.model
                and not self.failed
                and (MODELS / "Fish-Realtime1-Mini-Thinker-Q8_0.gguf").exists()
            ):
                self.starting = True
                try:
                    await asyncio.to_thread(self.load_model)
                except Exception:
                    self.failed = True
                    log.exception("Thinker initialization failed")
            if (
                not self.detector
                and not self.atd_failed
                and (MODELS / "atd.verified").exists()
            ):
                try:
                    await asyncio.to_thread(self.load_atd)
                except Exception:
                    self.atd_failed = True
                    log.exception("Turn detection failed to load")
            await asyncio.sleep(8)


runtime = Runtime()


@asynccontextmanager
async def lifespan(_):
    async def cleanup():
        while True:
            await asyncio.sleep(120)
            runtime.expire()

    # Do not log WebSocket query strings, including private session identifiers.
    log.addFilter(lambda record: "/chat?" not in record.getMessage())
    boot = asyncio.create_task(runtime.boot())
    expiry = asyncio.create_task(cleanup())
    yield
    boot.cancel()
    expiry.cancel()
    if runtime.detector is not None:
        await asyncio.to_thread(runtime.detector.close)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def private(request: Request, call_next):
    if not allowed(request):
        return Response("Private chat", status_code=403)
    r = await call_next(request)
    r.headers.update(
        {
            "Cache-Control": "no-store",
            "Permissions-Policy": "microphone=(self), camera=()",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; connect-src 'self' wss://"
            + (PROXY or "localhost")
            + " ws://127.0.0.1:18908 ws://"
            + (SPARK or "localhost")
            + ":8908",
        }
    )
    return r


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/health")
def health(request: Request):
    return {**runtime.status(), **search_status(search_profile(request))}


@app.api_route("/settings/tavily", methods=["POST", "DELETE"])
async def tavily_settings(request: Request):
    profile = search_profile(request)
    if not profile or request.headers.get("origin") != f"https://{PROXY}":
        return Response(status_code=403)
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        return Response(status_code=415)
    try:
        if request.method == "DELETE":
            tavily_mcp.remove_key(profile)
        else:
            body = bytearray()
            async for data in request.stream():
                if len(data) + len(body) > 2048:
                    return JSONResponse(
                        {"message": "Use a shorter key or link."}, status_code=413
                    )
                body.extend(data)
            payload = json.loads(body)
            if not isinstance(payload, dict):
                raise ValueError
            key = tavily_mcp.parse_key(payload.get("key"))
            await asyncio.to_thread(tavily_mcp.verify_key, key)
            tavily_mcp.save_key(profile, key)
    except (ValueError, RecursionError):
        return JSONResponse(
            {
                "message": "Enter a valid Tavily key or a remote MCP link containing a key."
            },
            status_code=400,
        )
    except web_search.SearchError as exc:
        return JSONResponse({"message": str(exc)}, status_code=400)
    except OSError:
        return JSONResponse(
            {"message": "Couldn’t update your search settings."}, status_code=503
        )
    return search_status(profile)


@app.get("/voice-preview/{voice_id}")
def voice_preview(voice_id: str):
    bank = runtime.voice
    if not bank or voice_id not in bank.options:
        return Response(status_code=404)
    with runtime.tts_lock:
        return Response(
            bank.preview(voice_id),
            media_type="application/octet-stream",
            headers={"X-Sample-Rate": str(sample_rate(voice_id))},
        )


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def decode_pcm(data):
    if not data or len(data) % 2 or len(data) > 2 * MAX_SAMPLES:
        raise ValueError("Send up to 60 seconds of audio.")
    return np.frombuffer(data, dtype="<i2").astype("float32") / 32768


class Chat:
    def __init__(self, ws, memory, profile=None):
        self.profile = profile
        self.ws, self.memory = ws, memory
        self.prompt = self.clip_prompt = ""
        self.think = self.playing = self.live = False
        self.discard_frames = False
        self.speak = True
        self.search_next = False
        # Legacy clients don't send a preference and must never search by default.
        self.auto_search = None
        self.voice_id = DEFAULT_VOICE
        self.language = ""
        self.task = self.cancel = None
        self.samples = bytearray()
        self.base = self.last_end = 0

    async def send(self, kind, **kw):
        await self.ws.send_json(dict(type=kind, **kw))

    def stop(self):
        if self.cancel:
            self.cancel.set()
        if self.task and not self.task.done():
            self.task.cancel()
        self.task = None
        self.playing = False

    def leave(self):
        if runtime.caller is self:
            runtime.caller = None
        self.live = False
        self.samples.clear()

    async def answer(
        self, text, pcm, cancel, voice_id, language, prompt, search=False, auto=False
    ):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        previous = self.memory.public_topic

        def emit(kind, **kw):
            if not cancel.is_set():
                loop.call_soon_threadsafe(queue.put_nowait, (kind, kw))

        def run():
            try:
                started = time.monotonic()
                options = {}
                base = response_prompt(
                    prompt,
                    self.auto_search,
                    search_status(self.profile)["search_provider"],
                )
                instructions = base
                context = None
                if auto:
                    try:
                        context = research.investigate(
                            runtime.model,
                            text,
                            pcm,
                            previous,
                            cancel,
                            emit,
                            allowed=lambda: self.auto_search is True,
                            profile=self.profile,
                        )
                    except web_search.SearchError:
                        instructions = (
                            f"{base}\nA web lookup for this request failed. In one short spoken sentence "
                            "tell the user you couldn't verify it right now. Use their language. "
                            "Do not guess, invent sources or answer from memory."
                        )
                elif search:
                    context = research.legacy_lookup(
                        runtime.model, text, pcm, cancel, emit, self.profile
                    )
                if cancel.is_set():
                    return
                if context and context.results:
                    reused = bool(previous and context.results is previous.results)
                    emit(
                        "sources",
                        query=context.queries[0],
                        queries=list(context.queries),
                        reused=reused,
                        provider=context.provider,
                        results=[
                            {k: r[k] for k in ("title", "url", "published") if k in r}
                            for r in context.results
                        ],
                    )
                    instructions = f"{base}\nWeb results are available. {web_search.ANSWER_INSTRUCTIONS}"
                    if context.current:
                        options["temp"] = 0
                        instructions += (
                            " Check whether the sources establish the current answer. Prefer "
                            "up-to-date primary evidence. Do not present an outdated claim "
                            "as current. If uncertain, say what you could verify and when."
                        )
                    if context.after:
                        options["temp"] = 0
                        instructions += (
                            f" The question asks for a future event after {context.after}. "
                            "Ignore past occurrences even if an older page calls them upcoming. "
                            "Give the earliest supported future occurrence. If no qualifying "
                            "event is clear, explain that you could not verify the next date."
                        )
                    if context.day:
                        options["temp"] = 0
                        instructions += (
                            f" This is a PARTIAL sample for {context.day}. Start with what you could "
                            "verify from the source bodies. Check event dates against the request. "
                            "Never claim completeness, give a total or say these were the only ones. "
                            "End by saying you may have missed others. If none qualify, simply "
                            "say you couldn't verify any for that day."
                        )
                    if reused:
                        instructions += " The snippets are from a prior lookup in this conversation."
                    if context.unverified:
                        instructions += (
                            " A further lookup failed to provide independent confirmation. "
                            "Say so explicitly. Do not imply that you verified this again."
                        )
                    elif len(context.queries) > 1:
                        instructions += (
                            " This is a cross-check. State what the evidence supports and what "
                            "you still could not verify. Don't just repeat a prior answer. "
                            "Two search queries do not constitute independent confirmation."
                        )
                    if context.unverified and context.provider == "tavily":
                        instructions = (
                            f"{base}\nThe web lookup was inconclusive. In the requested "
                            "language say you couldn't verify this from the sources you checked. "
                            "Give no names, numbers or speculative answer."
                        )
                        options["temp"] = 0
                    elif context.day and context.provider == "tavily":
                        # Headline claims are weaker than the reviewed body passages.
                        options["evidence"] = web_search.evidence(
                            [dict(row, title="") for row in context.results]
                        )
                    else:
                        options["evidence"] = web_search.evidence(context.results)
                if self.memory.history and self.auto_search is not None:
                    # Settings can change while old answers remain in the conversation.
                    options["runtime_state"] = (
                        "Live web search is currently enabled for public questions."
                        if self.auto_search
                        else "Live web search is currently DISABLED by the user. Any earlier answer "
                        "about access is outdated. If asked, explain that it is off in Settings."
                    )
                prep_ms = round(1000 * (time.monotonic() - started))
                result = runtime.model.generate(
                    self.memory.history.copy(),
                    text,
                    pcm,
                    instructions,
                    self.think,
                    cancel,
                    emit,
                    **options,
                )
                if cancel.is_set() or not result:
                    return
                if search or auto:
                    for key in ("first_ms", "total_ms"):
                        if key in result[1]:
                            result[1][key] += prep_ms
                emit("finish", result=result, context=context)
            except web_search.SearchError as exc:
                emit("error", message=str(exc), search=True)
            except ValueError as exc:
                emit("error", message=str(exc))
            except Exception:
                log.exception("Inference failed")
                emit("error", message="Fish could not answer. Please try again.")

        audio_end = 0
        speaker = None

        async def play(s):
            nonlocal audio_end, speaker
            # JS text offsets are UTF-16 units, even when the answer contains emoji.
            start = audio_end
            audio_end += len(s.encode("utf-16-le")) // 2
            if not self.speak or not runtime.voice or not s.strip():
                return
            try:
                if speaker is None:
                    speaker = voice_id
                    if language == "auto":
                        try:
                            speaker = await asyncio.to_thread(
                                match_voice, s, voice_id, runtime.voice.options
                            )
                        except Exception:
                            log.exception("Voice matching unavailable")
                # If the first fragment is ambiguous (e.g. a number), use the
                # selected voice for it and check the next phrase again.
                current_voice = speaker or voice_id
                pcm_out = await asyncio.to_thread(runtime.speak, s, current_voice)
                if pcm_out and not cancel.is_set() and self.speak:
                    override = (
                        dict(
                            voice=current_voice, sample_rate=sample_rate(current_voice)
                        )
                        if current_voice != voice_id
                        else {}
                    )
                    await self.send("cue", start=start, end=audio_end, **override)
                    await self.ws.send_bytes(pcm_out)
            except Exception:
                log.exception("Speech playback failed")
                await self.send("speech_error", start=start, end=audio_end)

        worker = asyncio.create_task(asyncio.to_thread(run))
        pending = ""
        try:
            while True:
                kind, data = await queue.get()
                if cancel.is_set():
                    return
                if kind == "finish":
                    pair, meta = data["result"]
                    if data["context"] and self.auto_search is True:
                        self.memory.public_topic = data["context"]
                    self.memory.history = (self.memory.history + [pair])[-12:]
                    self.memory.updated = time.monotonic()
                    await play(pending)
                    await self.send("done", **meta)
                    return
                await self.send(kind, **data)
                if kind == "error":
                    return
                if kind == "delta":
                    pending += data["text"]
                    match = re.search(
                        r"(?<=[.!?。！？])(?:\s+|(?=[^a-zA-Z0-9.]))|\n+", pending
                    )
                    if match or len(pending) > 210:
                        split = match.end() if match else max(128, pending.rfind(" "))
                        await play(pending[:split])
                        pending = pending[split:]
        except (RuntimeError, WebSocketDisconnect):
            cancel.set()
        finally:
            if not worker.done():
                cancel.set()

    async def submit(self, text="", pcm=None):
        if not runtime.model:
            raise ValueError(runtime.status()["stage"] + ". Please try again shortly.")
        if pcm is None and not text:
            raise ValueError("Enter a message.")
        if len(text) > 2500:
            raise ValueError("Use 2,500 characters or fewer.")
        if pcm is not None and (len(pcm) < 2400 or np.abs(pcm).max() < 0.001):
            raise ValueError("I couldn’t hear you. Try again closer to the microphone.")
        self.stop()
        search, self.search_next = self.search_next, False
        await self.send(
            "begin",
            search=search,
            voice=self.voice_id,
            sample_rate=sample_rate(self.voice_id),
            text=text,
            seconds=round(len(pcm) / 16000, 1) if pcm is not None else 0,
        )
        self.cancel = threading.Event()
        prompt = self.prompt
        if self.language in LANGUAGES:
            language_name = LANGUAGES[self.language][0]
            prompt = (
                prompt
                or "You are Fish, a helpful voice assistant. Keep your answers concise and conversational."
            ) + f"\nRespond in {language_name}, even when I use a different language."
        self.task = asyncio.create_task(
            self.answer(
                text,
                pcm,
                self.cancel,
                self.voice_id,
                self.language,
                prompt,
                search,
                self.auto_search is True,
            )
        )

    async def hear(self, data):
        # Retain a rolling minute of PCM only during a call. Model history uses embeddings.
        if len(data) > 16384:
            raise ValueError("Audio packet too large.")
        self.samples.extend(data)
        if len(self.samples) > MAX_SAMPLES * 2:
            self.base += len(self.samples) // 2 - MAX_SAMPLES
            del self.samples[: -MAX_SAMPLES * 2]
        speaking = self.playing or bool(self.task and not self.task.done())
        events = await asyncio.to_thread(runtime.detect, decode_pcm(data), speaking)
        for e in events:
            event, end, start = e["event"], e["end_sample"], e["start_sample"]
            if event == "start":
                self.stop()
                await self.send("hearing")
            if start is not None and (
                event == "end" or end - max(self.last_end, start) >= MAX_SAMPLES - 5120
            ):
                a, b = max(self.base, self.last_end, start - 4800), end
                self.last_end = b
                if b - a > 2400:
                    clip = decode_pcm(
                        self.samples[2 * (a - self.base) : 2 * (b - self.base)]
                    )
                    if self.playing or (self.task and not self.task.done()):
                        self.stop()
                        await self.send("hearing")
                    await self.submit(pcm=clip)

    async def message(self, msg):
        self.memory.updated = time.monotonic()
        if msg.get("bytes") is not None:
            if self.discard_frames:
                return
            if self.live:
                try:
                    await self.hear(msg["bytes"])
                except ValueError:
                    raise
                except Exception:
                    self.discard_frames = True
                    log.exception("Turn detection failed")
                    self.leave()
                    raise ValueError("Live call interrupted. Please start a new call.")
            else:
                caption, self.clip_prompt = self.clip_prompt, ""
                await self.submit(text=caption, pcm=decode_pcm(msg["bytes"]))
            return
        data = json.loads(msg["text"])
        if not isinstance(data, dict):
            raise ValueError("Invalid message.")
        kind = data.get("type")
        if kind == "config":
            if "auto_search" in data:
                self.auto_search = data["auto_search"] is True
                self.search_next = False
                if not self.auto_search:
                    self.memory.public_topic = None
            self.prompt = str(data.get("prompt", ""))[:1500]
            self.think = bool(data.get("think"))
            self.speak = bool(data.get("speak", True))
            if "voice" in data:
                selected = str(data["voice"])
                self.voice_id = (
                    selected
                    if runtime.voice and selected in runtime.voice.options
                    else DEFAULT_VOICE
                )
            if "language" in data:
                language = str(data["language"])
                options = (
                    language_options(runtime.voice.options) if runtime.voice else {}
                )
                self.language = (
                    language if language in options or language == "auto" else ""
                )
                if (
                    self.language in options
                    and VOICE_LANGUAGE.get(self.voice_id, "en") != self.language
                ):
                    self.voice_id = options[self.language]["voice"]
        elif kind == "search_next" and self.auto_search is None:
            self.search_next = data.get("value") is True
            await self.send("search_armed", value=self.search_next)
        elif kind == "clip":
            self.clip_prompt = str(data.get("text", ""))[:2500]
        elif kind == "text":
            await self.submit(text=str(data.get("text", "")).strip())
        elif kind == "playing":
            self.playing = bool(data.get("value"))
        elif kind == "call":
            self.discard_frames = False
            if not runtime.detector or not runtime.model:
                raise ValueError(
                    "Live calls are still starting. Try sending a voice message."
                )
            if runtime.caller and runtime.caller is not self:
                raise ValueError("Another tab has an active call. End that call first.")
            self.stop()
            runtime.caller = self
            self.live = True
            self.samples.clear()
            self.base = self.last_end = 0
            try:
                await asyncio.to_thread(runtime.reset_detector)
            except Exception:
                self.leave()
                log.exception("Call setup failed")
                raise ValueError("Live calls are unavailable. Try a voice message.")
            await self.send("listening")
        elif kind in ("stop", "hangup", "reset"):
            self.stop()
            if self.search_next:
                self.search_next = False
                await self.send("search_armed", value=False)
            if kind != "stop":
                self.discard_frames = False
                self.leave()
            if kind == "reset":
                self.memory.history.clear()
                self.memory.public_topic = None
                self.clip_prompt = ""
            await self.send("stopped")
        elif kind == "ping":
            await self.send("pong")
        else:
            raise ValueError("Unknown request.")


@app.websocket("/chat")
async def chat(ws: WebSocket):
    host = ws.headers.get("host", "")
    scheme = "https" if host == PROXY else "http"
    key = ws.query_params.get("s", "")
    if (
        not allowed(ws)
        or ws.headers.get("origin") != f"{scheme}://{host}"
        or not re.fullmatch(r"[a-f0-9]{32}", key)
    ):
        await ws.close(code=1008)
        return
    await ws.accept()
    profile = search_profile(ws)
    c = Chat(ws, runtime.memory((profile, key)), profile)
    await c.send(
        "connected",
        remembered=len(c.memory.history),
        **runtime.status(),
        **search_status(profile),
    )
    try:
        while True:
            msg = await asyncio.wait_for(ws.receive(), timeout=80)
            if msg["type"] == "websocket.disconnect":
                break
            try:
                await c.message(msg)
            except ValueError as exc:
                await c.send("error", message=str(exc))
    except (WebSocketDisconnect, asyncio.TimeoutError):
        pass
    finally:
        c.stop()
        c.leave()


if __name__ == "__main__":

    async def serve():
        sockets = []
        for addr in [("127.0.0.1", 18908)] + (
            [(SPARK, 8908)] if SPARK and PHONE else []
        ):
            try:
                s = socket.socket()
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(addr)
                sockets.append(s)
            except OSError:
                if not sockets:
                    raise
                log.warning("Direct Tailscale fallback unavailable")
        config = uvicorn.Config(
            app,
            proxy_headers=False,
            access_log=False,
            ws_max_size=2 * MAX_SAMPLES + 512,
            ws_max_queue=16,
            ws_per_message_deflate=False,
            ws="websockets-sansio",
        )
        await uvicorn.Server(config).serve(sockets=sockets)

    asyncio.run(serve())
