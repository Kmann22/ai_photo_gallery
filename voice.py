"""Voice questions: speech to text, so a spoken question goes through the same search and assistant.

Two engines (pick with VOICE_ENGINE in .env):
  whisper  - faster-whisper runs locally on your machine: private, works in every browser
  browser  - the browser's built-in speech recognition (Chrome, Edge, Safari); nothing to install,
             but Chrome sends the audio to Google's speech service
  auto     - whisper if faster-whisper is installed, otherwise browser (default)
"""
import os
import tempfile
import threading
import time

import config

_model = None
_lock = threading.Lock()


def whisper_available():
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def engine():
    choice = config.VOICE_ENGINE
    if choice == "whisper" and not whisper_available():
        print("VOICE_ENGINE=whisper but faster-whisper isn't installed: falling back to the browser engine.")
        return "browser"
    if choice == "auto":
        return "whisper" if whisper_available() else "browser"
    return choice if choice in ("whisper", "browser", "off") else "browser"


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            # int8 on CPU keeps the small models fast; the model downloads once from Hugging Face
            _model = WhisperModel(config.WHISPER_MODEL, device="auto", compute_type="int8")
    return _model


def transcribe(data, suffix=".webm"):
    """Audio bytes -> {"text", "language", "seconds", "ms"}."""
    t0 = time.perf_counter()
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        segments, info = _get_model().transcribe(
            path, beam_size=1, vad_filter=True,
            language=config.WHISPER_LANGUAGE or None,
            initial_prompt="A question about personal photos: places, people, dates, trips.")
        text = " ".join(s.text.strip() for s in segments).strip()
        return {"text": text, "language": info.language, "seconds": round(info.duration, 2),
                "ms": round((time.perf_counter() - t0) * 1000, 1)}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
