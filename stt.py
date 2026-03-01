"""STT (Speech-to-Text) module using OpenAI Whisper API.

Provides both local microphone recording + transcription and
raw audio bytes transcription (for browser-uploaded audio).

Usage:
    from stt import transcribe_bytes, listen_and_transcribe

    # Transcribe audio bytes (e.g., from browser upload)
    text = transcribe_bytes(webm_bytes, format="webm")

    # Record from local mic and transcribe
    text = listen_and_transcribe(duration=5)
"""
import io
import os
import tempfile
import threading
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from openai import OpenAI

# ---------------------------------------------------------------------------
# Client (lazy init)
# ---------------------------------------------------------------------------

_client: Optional[OpenAI] = None
_client_lock = threading.Lock()


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    raise RuntimeError("OPENAI_API_KEY not set")
                _client = OpenAI(api_key=api_key)
    return _client


# ---------------------------------------------------------------------------
# Core transcription
# ---------------------------------------------------------------------------


def transcribe_file(path: str, language: str = "en") -> str:
    """Transcribe an audio file via Whisper API. Returns text."""
    client = _get_client()
    with open(path, "rb") as f:
        result = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language=language,
        )
    return result.text.strip()


def transcribe_bytes(audio_bytes: bytes, format: str = "webm",
                     language: str = "en") -> str:
    """Transcribe raw audio bytes via Whisper API.

    Args:
        audio_bytes: Raw audio data
        format: File extension/format (webm, wav, mp3, ogg, etc.)
        language: ISO language code
    """
    client = _get_client()
    buf = io.BytesIO(audio_bytes)
    buf.name = f"audio.{format}"
    result = client.audio.transcriptions.create(
        model="whisper-1",
        file=buf,
        language=language,
    )
    return result.text.strip()


# ---------------------------------------------------------------------------
# Local microphone recording
# ---------------------------------------------------------------------------


def listen_and_transcribe(duration: float = 5.0, sample_rate: int = 16000,
                          language: str = "en") -> str:
    """Record from the default microphone and transcribe.

    Args:
        duration: Recording duration in seconds
        sample_rate: Audio sample rate
        language: ISO language code

    Returns:
        Transcribed text
    """
    print(f"[STT] Recording {duration}s from microphone...")
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    print("[STT] Recording complete, transcribing...")

    # Write to a temporary WAV file
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    try:
        sf.write(tmp.name, audio, sample_rate)
        text = transcribe_file(tmp.name, language=language)
    finally:
        os.unlink(tmp.name)

    print(f"[STT] Transcribed: {text}")
    return text


# ---------------------------------------------------------------------------
# Continuous listening (push-to-talk style via threading)
# ---------------------------------------------------------------------------

_listening = False
_listen_lock = threading.Lock()


def start_listening(callback, duration: float = 5.0, language: str = "en"):
    """Start recording in a background thread. Calls callback(text) when done."""
    global _listening

    with _listen_lock:
        if _listening:
            return
        _listening = True

    def _worker():
        global _listening
        try:
            text = listen_and_transcribe(duration=duration, language=language)
            if text:
                callback(text)
        finally:
            with _listen_lock:
                _listening = False

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()


def is_listening() -> bool:
    with _listen_lock:
        return _listening


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    print("=== STT Module Self-Test ===\n")
    print("Speak into your microphone for 5 seconds...")
    text = listen_and_transcribe(duration=5)
    print(f"\nYou said: \"{text}\"")
