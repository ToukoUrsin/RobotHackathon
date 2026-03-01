"""
TTS (Text-to-Speech) and Sound Effects module for the cleanup robot.

Uses edge-tts (Microsoft neural voices) for speech and programmatic WAV
synthesis for sound effects. All audio is played through mpv.

Usage:
    from tts import speak, speak_sync, stop_speaking, play_sound, set_voice

    speak("I see a red cup!")         # non-blocking
    speak_sync("Hello, I'm ready.")   # blocks until done
    play_sound("startup")             # non-blocking sound effect
    stop_speaking()                   # kill current speech
"""

import asyncio
import hashlib
import math
import os
import signal
import struct
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from typing import Optional

import edge_tts
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_voice: str = "en-US-GuyNeural"
_openai_voice: str = "onyx"  # alloy, echo, fable, onyx, nova, shimmer
_mpv_path: str = "/usr/bin/mpv"
_tmp_dir: str = "/tmp/robot_tts"
_use_openai: bool = bool(os.environ.get("OPENAI_API_KEY"))

# Lazy OpenAI client
_openai_client = None
_openai_lock = threading.Lock()

# Current speech mpv process (so we can kill it for new speech)
_current_speech_proc: Optional[subprocess.Popen] = None
_speech_lock = threading.Lock()

# Current sound effect mpv process
_current_sound_proc: Optional[subprocess.Popen] = None
_sound_lock = threading.Lock()

# Cache for generated sound effect WAV files
_sound_cache: dict[str, str] = {}

# ---------------------------------------------------------------------------
# Ensure tmp directory exists
# ---------------------------------------------------------------------------

os.makedirs(_tmp_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Voice control
# ---------------------------------------------------------------------------


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        with _openai_lock:
            if _openai_client is None:
                from openai import OpenAI
                _openai_client = OpenAI()
    return _openai_client


def set_voice(voice_name: str) -> None:
    """Change the TTS voice. e.g. 'en-US-JennyNeural', 'en-US-GuyNeural'."""
    global _voice
    _voice = voice_name
    print(f"[TTS] Voice set to: {_voice}")


def set_openai_voice(voice_name: str) -> None:
    """Change the OpenAI TTS voice. Options: alloy, echo, fable, onyx, nova, shimmer."""
    global _openai_voice
    _openai_voice = voice_name
    print(f"[TTS] OpenAI voice set to: {_openai_voice}")


def set_tts_engine(engine: str) -> None:
    """Switch TTS engine: 'openai' or 'edge'."""
    global _use_openai
    _use_openai = (engine == "openai")
    print(f"[TTS] Engine set to: {'OpenAI' if _use_openai else 'edge-tts'}")


# ---------------------------------------------------------------------------
# Core TTS functions
# ---------------------------------------------------------------------------


def _generate_audio_openai(text: str) -> Optional[str]:
    """Generate an MP3 file from text using OpenAI TTS. Returns file path or None."""
    text_hash = hashlib.md5(f"openai_{_openai_voice}_{text}".encode()).hexdigest()[:12]
    out_path = os.path.join(_tmp_dir, f"tts_oai_{text_hash}.mp3")

    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path

    try:
        client = _get_openai_client()
        response = client.audio.speech.create(
            model="tts-1",
            voice=_openai_voice,
            input=text,
            speed=1.1,
        )
        response.stream_to_file(out_path)
        return out_path
    except Exception as e:
        print(f"[TTS] OpenAI TTS error: {e}, falling back to edge-tts")
        return _generate_audio_edge(text)


def _generate_audio_edge(text: str) -> Optional[str]:
    """Generate an MP3 file from text using edge-tts. Returns file path or None."""
    text_hash = hashlib.md5(text.encode()).hexdigest()[:12]
    out_path = os.path.join(_tmp_dir, f"tts_{text_hash}.mp3")

    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path

    try:
        communicate = edge_tts.Communicate(text, _voice)
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(communicate.save(out_path))
        finally:
            loop.close()
        return out_path
    except Exception as e:
        print(f"[TTS] edge-tts error: {e}")
        return None


def _generate_audio(text: str) -> Optional[str]:
    """Generate audio using the active TTS engine."""
    if _use_openai:
        return _generate_audio_openai(text)
    return _generate_audio_edge(text)


def _play_audio(path: str, wait: bool = False) -> Optional[subprocess.Popen]:
    """Play an audio file with mpv. Returns the Popen process."""
    try:
        args = [
            _mpv_path,
            "--no-video",
            "--really-quiet",
            path,
        ]
        proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if wait:
            proc.wait()
        return proc
    except Exception as e:
        print(f"[TTS] mpv playback error: {e}")
        return None


def _kill_proc(proc: Optional[subprocess.Popen]) -> None:
    """Kill a subprocess if it's still running."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=0.5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Public speech API
# ---------------------------------------------------------------------------


def speak(text: str) -> None:
    """
    Speak the given text NON-BLOCKING.

    If speech is already playing, kills it and starts the new one.
    Generates the audio file in a background thread so the caller
    returns almost immediately.
    """

    def _worker():
        global _current_speech_proc
        audio_path = _generate_audio(text)
        if audio_path is None:
            return
        with _speech_lock:
            _kill_proc(_current_speech_proc)
            _current_speech_proc = _play_audio(audio_path, wait=False)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()


def speak_sync(text: str) -> None:
    """
    Speak the given text and BLOCK until finished.

    Useful for startup sequences where you want to wait.
    """
    global _current_speech_proc
    audio_path = _generate_audio(text)
    if audio_path is None:
        return
    with _speech_lock:
        _kill_proc(_current_speech_proc)
        _current_speech_proc = _play_audio(audio_path, wait=True)
        _current_speech_proc = None


def stop_speaking() -> None:
    """Stop any currently playing speech immediately."""
    global _current_speech_proc
    with _speech_lock:
        _kill_proc(_current_speech_proc)
        _current_speech_proc = None


# ---------------------------------------------------------------------------
# Sound effect synthesis
# ---------------------------------------------------------------------------


def _make_sine(freq: float, duration: float, sample_rate: int = 44100,
               volume: float = 0.5) -> np.ndarray:
    """Generate a sine wave as a numpy array of int16 samples."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    samples = (volume * 32767 * np.sin(2 * np.pi * freq * t)).astype(np.int16)
    return samples


def _apply_envelope(samples: np.ndarray, attack: float = 0.01,
                    release: float = 0.05, sample_rate: int = 44100) -> np.ndarray:
    """Apply a simple attack/release envelope to avoid clicks."""
    n = len(samples)
    attack_samples = int(attack * sample_rate)
    release_samples = int(release * sample_rate)

    envelope = np.ones(n, dtype=np.float64)
    if attack_samples > 0:
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
    if release_samples > 0:
        envelope[-release_samples:] = np.linspace(1, 0, release_samples)

    return (samples * envelope).astype(np.int16)


def _write_wav(path: str, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Write int16 samples to a mono WAV file."""
    with wave.open(path, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def _generate_startup_sound() -> str:
    """Ascending 3-tone chime: C5 -> E5 -> G5."""
    sr = 44100
    parts = []
    freqs = [523.25, 659.25, 783.99]  # C5, E5, G5
    for freq in freqs:
        tone = _make_sine(freq, 0.15, sr, volume=0.4)
        tone = _apply_envelope(tone, attack=0.005, release=0.04, sample_rate=sr)
        parts.append(tone)
        # Small gap between tones
        parts.append(np.zeros(int(sr * 0.05), dtype=np.int16))
    samples = np.concatenate(parts)
    path = os.path.join(_tmp_dir, "sfx_startup.wav")
    _write_wav(path, samples, sr)
    return path


def _generate_grab_sound() -> str:
    """Short mechanical click/clamp: quick high-freq burst."""
    sr = 44100
    # Two rapid clicks
    click1 = _make_sine(1800, 0.02, sr, volume=0.6)
    click1 = _apply_envelope(click1, attack=0.001, release=0.005, sample_rate=sr)
    gap = np.zeros(int(sr * 0.03), dtype=np.int16)
    click2 = _make_sine(1200, 0.03, sr, volume=0.5)
    click2 = _apply_envelope(click2, attack=0.001, release=0.01, sample_rate=sr)
    samples = np.concatenate([click1, gap, click2])
    path = os.path.join(_tmp_dir, "sfx_grab.wav")
    _write_wav(path, samples, sr)
    return path


def _generate_success_sound() -> str:
    """Pleasant ding: high-pitched sine with natural decay."""
    sr = 44100
    duration = 0.4
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # A pleasant ding at ~880 Hz (A5) with exponential decay
    decay = np.exp(-t * 6)
    samples = (0.5 * 32767 * np.sin(2 * np.pi * 880 * t) * decay).astype(np.int16)
    # Add a subtle harmonic
    harmonic = (0.2 * 32767 * np.sin(2 * np.pi * 1760 * t) * decay).astype(np.int16)
    samples = np.clip(samples.astype(np.int32) + harmonic.astype(np.int32),
                      -32768, 32767).astype(np.int16)
    path = os.path.join(_tmp_dir, "sfx_success.wav")
    _write_wav(path, samples, sr)
    return path


def _generate_throw_sound() -> str:
    """Whoosh-like frequency sweep from low to high."""
    sr = 44100
    duration = 0.3
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Frequency sweep from 200 Hz to 2000 Hz
    freq_sweep = 200 + (2000 - 200) * (t / duration) ** 2
    phase = 2 * np.pi * np.cumsum(freq_sweep) / sr
    # Volume envelope: fade in, then fade out
    envelope = np.sin(np.pi * t / duration)  # smooth hump
    samples = (0.4 * 32767 * np.sin(phase) * envelope).astype(np.int16)
    path = os.path.join(_tmp_dir, "sfx_throw.wav")
    _write_wav(path, samples, sr)
    return path


def _generate_error_sound() -> str:
    """Low buzz: two short low-frequency bursts."""
    sr = 44100
    buzz1 = _make_sine(150, 0.15, sr, volume=0.5)
    buzz1 = _apply_envelope(buzz1, attack=0.005, release=0.02, sample_rate=sr)
    gap = np.zeros(int(sr * 0.08), dtype=np.int16)
    buzz2 = _make_sine(120, 0.2, sr, volume=0.5)
    buzz2 = _apply_envelope(buzz2, attack=0.005, release=0.03, sample_rate=sr)
    samples = np.concatenate([buzz1, gap, buzz2])
    path = os.path.join(_tmp_dir, "sfx_error.wav")
    _write_wav(path, samples, sr)
    return path


# Map of sound names to generator functions
_SOUND_GENERATORS = {
    "startup": _generate_startup_sound,
    "grab": _generate_grab_sound,
    "success": _generate_success_sound,
    "throw": _generate_throw_sound,
    "error": _generate_error_sound,
}


def _get_sound_path(name: str) -> Optional[str]:
    """Get the WAV path for a named sound, generating if needed."""
    if name in _sound_cache:
        path = _sound_cache[name]
        if os.path.exists(path):
            return path

    generator = _SOUND_GENERATORS.get(name)
    if generator is None:
        print(f"[SFX] Unknown sound: {name}. Available: {list(_SOUND_GENERATORS.keys())}")
        return None

    try:
        path = generator()
        _sound_cache[name] = path
        return path
    except Exception as e:
        print(f"[SFX] Error generating '{name}': {e}")
        return None


# ---------------------------------------------------------------------------
# Public sound effect API
# ---------------------------------------------------------------------------


def play_sound(name: str) -> None:
    """
    Play a named sound effect NON-BLOCKING.

    Available sounds: startup, grab, success, throw, error
    """
    global _current_sound_proc

    path = _get_sound_path(name)
    if path is None:
        return

    with _sound_lock:
        # Don't kill previous sound -- let overlaps happen for effects.
        # But clean up finished processes.
        if _current_sound_proc is not None and _current_sound_proc.poll() is not None:
            _current_sound_proc = None
        _current_sound_proc = _play_audio(path, wait=False)


def play_sound_sync(name: str) -> None:
    """Play a named sound effect and block until done."""
    path = _get_sound_path(name)
    if path is None:
        return
    _play_audio(path, wait=True)


# ---------------------------------------------------------------------------
# Pre-generate all sounds on import (fast, runs once)
# ---------------------------------------------------------------------------


def _pregenererate_sounds() -> None:
    """Generate all sound effect WAVs at startup."""
    for name in _SOUND_GENERATORS:
        _get_sound_path(name)


# Generate sounds eagerly so first play_sound() is instant
_pregenererate_sounds()


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== TTS Module Self-Test ===\n")

    print("[1] Testing speak_sync (blocking)...")
    speak_sync("Hello! I'm the cleanup robot.")
    print("    Done.\n")

    print("[2] Playing startup sound...")
    play_sound("startup")
    time.sleep(1)

    print("[3] Testing speak (non-blocking)...")
    speak("Testing non-blocking speech. I can talk while the program keeps running.")
    print("    speak() returned immediately.\n")

    print("[4] Playing grab sound...")
    play_sound("grab")
    time.sleep(0.5)

    print("[5] Playing success sound...")
    play_sound("success")
    time.sleep(0.5)

    print("[6] Playing throw sound...")
    play_sound("throw")
    time.sleep(0.5)

    print("[7] Playing error sound...")
    play_sound("error")
    time.sleep(1)

    print("[8] Testing speech interruption...")
    speak("This sentence will be interrupted before it finishes because a new one starts.")
    time.sleep(1)
    speak("I just interrupted the previous speech!")
    time.sleep(3)

    print("[9] Testing stop_speaking...")
    speak("This will be stopped after one second.")
    time.sleep(1)
    stop_speaking()
    print("    Stopped.\n")

    print("=== All tests complete ===")
