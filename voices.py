"""Allowlisted, local voice models. All output is mono little-endian PCM16."""

from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

DEFAULT_VOICE = "lessac"
# ID (used on the wire) -> Piper model stem or Kokoro speaker, menu label
VOICES = {
    "lessac": ("en_US-lessac-medium", "Lessac · US"),
    "amy": ("en_US-amy-medium", "Amy · US"),
    "bryce": ("en_US-bryce-medium", "Bryce · US"),
    "ryan": ("en_US-ryan-medium", "Ryan · US"),
    "alan": ("en_GB-alan-medium", "Alan · UK"),
    "alba": ("en_GB-alba-medium", "Alba · UK"),
    "cori": ("en_GB-cori-medium", "Cori · UK"),
    "lanfrica": ("sw_CD-lanfrica-medium", "Lanfrica · Kiswahili"),
    "lessac-high": ("en_US-lessac-high", "Lessac High · US"),
    "ryan-high": ("en_US-ryan-high", "Ryan High · US"),
    "cori-high": ("en_GB-cori-high", "Cori High · UK"),
    "kareem": ("ar_JO-kareem-medium", "Kareem · Arabic"),
    "thorsten": ("de_DE-thorsten-medium", "Thorsten · German"),
    "irina": ("ru_RU-irina-medium", "Irina · Russian"),
    "dfki": ("tr_TR-dfki-medium", "DFKI · Turkish"),
    "huayan": ("zh_CN-huayan-medium", "Huayan · Mandarin"),
}
KOKORO = {
    "heart": ("af_heart", "Heart · US"),
    "bella": ("af_bella", "Bella · US"),
    "michael": ("am_michael", "Michael · US"),
    "emma": ("bf_emma", "Emma · UK"),
    "george": ("bm_george", "George · UK"),
    "dora": ("ef_dora", "Dora · Spanish"),
    "siwis": ("ff_siwis", "Siwis · French"),
    "alpha": ("hf_alpha", "Alpha · Hindi"),
    "sara": ("if_sara", "Sara · Italian"),
    "alex": ("pm_alex", "Alex · Portuguese"),
}

# Reply presets with an installed, language-specific speech voice.
LANGUAGES = {
    "en": ("English", "lessac", "Hi there. How does this voice sound to you?"),
    "sw": ("Kiswahili", "lanfrica", "Habari! Niko tayari kuzungumza nawe."),
    "ar": ("Arabic", "kareem", "مرحباً، كيف يمكنني مساعدتك اليوم؟"),
    "zh": ("Mandarin Chinese", "huayan", "你好，今天想聊些什么？"),
    "fr": ("French", "siwis", "Bonjour, de quoi voulez-vous parler aujourd’hui ?"),
    "de": ("German", "thorsten", "Hallo, worüber möchtest du heute sprechen?"),
    "hi": ("Hindi", "alpha", "नमस्ते, आज आप किस बारे में बात करना चाहेंगे?"),
    "it": ("Italian", "sara", "Ciao, di cosa vuoi parlare oggi?"),
    "pt": ("Portuguese", "alex", "Olá, sobre o que você quer conversar hoje?"),
    "ru": ("Russian", "irina", "Привет, о чём ты хочешь поговорить сегодня?"),
    "es": ("Spanish", "dora", "Hola, ¿de qué quieres hablar hoy?"),
    "tr": ("Turkish", "dfki", "Merhaba, bugün ne hakkında konuşmak istersin?"),
}
VOICE_LANGUAGE = {voice: code for code, (_, voice, _) in LANGUAGES.items()}
KOKORO_LANG = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "p": "pt-br",
}


def language_options(options):
    return {
        code: {"name": label, "voice": voice}
        for code, (label, voice, _) in LANGUAGES.items()
        if voice in options
    }


@lru_cache(maxsize=1)
def language_detector():
    from lingua import Language, LanguageDetectorBuilder

    languages = [
        lang for lang in Language.all() if lang.iso_code_639_1.name.lower() in LANGUAGES
    ]
    return LanguageDetectorBuilder.from_languages(*languages).build()


def match_voice(text, preferred, options):
    """Return None for ambiguous fragments so the next phrase can settle the language."""
    if not find_spec("lingua"):
        return preferred
    letters = sum(ch.isalpha() for ch in text)
    if letters < 2:
        return None
    candidates = language_detector().compute_language_confidence_values(text)
    if len(candidates) < 2:
        return None
    top, runner_up = candidates[:2]
    # Related languages can share much of the probability mass. A clear
    # lead on a sentence matters more than an absolute probability cutoff.
    if letters < 10:
        if top.value < 0.66:
            return None
    elif top.value < 0.36 or top.value - runner_up.value < 0.16:
        return None
    code = candidates[0].language.iso_code_639_1.name.lower()
    if code == VOICE_LANGUAGE.get(preferred, "en"):
        return preferred
    voice = LANGUAGES[code][1]
    return voice if voice in options else preferred


def sample_rate(name):
    return 24000 if name in KOKORO else 22050


def model_file(root, name):
    return Path(root) / (VOICES[name][0] + ".onnx")


class VoiceBank:
    """Select by short ID only. Call under the shared TTS lock."""

    def __init__(self, root):
        self.root = Path(root)
        self.options = {
            name: label
            for name, (_, label) in VOICES.items()
            if model_file(root, name).is_file()
            and model_file(root, name).with_suffix(".onnx.json").is_file()
        }
        self._load(DEFAULT_VOICE)
        folder = self.root.parent / "kokoro"
        self.net = folder / "kokoro-v1.0.onnx"
        self.speakers = folder / "voices-v1.0.bin"
        if self.net.is_file() and self.speakers.is_file() and find_spec("kokoro_onnx"):
            self.options.update({k: v[1] for k, v in KOKORO.items()})

    @lru_cache(maxsize=2)
    def _load(self, name):
        from piper_tts import PiperVoice

        model = PiperVoice.load(model_file(self.root, name))
        if model.config.sample_rate != sample_rate(name):
            raise ValueError("Unsupported sample rate")
        return model

    @lru_cache(maxsize=1)
    def _kokoro(self):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(
            str(self.net), opts, providers=["CPUExecutionProvider"]
        )
        return Kokoro.from_session(session, str(self.speakers))

    def synthesize(self, name, text):
        if name not in self.options:
            raise ValueError("Voice unavailable")
        if name in KOKORO:
            import numpy as np

            speaker = KOKORO[name][0]
            audio, rate = self._kokoro().create(
                text, voice=speaker, lang=KOKORO_LANG[speaker[0]]
            )
            if rate != sample_rate(name):
                raise ValueError("Unsupported sample rate")
            return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        return b"".join(
            chunk.audio_int16_bytes for chunk in self._load(name).synthesize(text)
        )

    @lru_cache(maxsize=len(VOICES) + len(KOKORO))
    def preview(self, name):
        line = LANGUAGES[VOICE_LANGUAGE.get(name, "en")][2]
        return self.synthesize(name, line)
