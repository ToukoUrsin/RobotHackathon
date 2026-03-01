"""Thread-safe shared state for the robot dashboard.

All access goes through module-level functions protected by a threading.Lock.
The dashboard (Flask) reads state; the robot brain writes state.
"""
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

_lock = threading.Lock()

# ── Internal state ───────────────────────────────────────────────────────────

_camera_frame_jpeg: bytes = b""
_top_camera_frame_jpeg: bytes = b""
_side_camera_frame_jpeg: bytes = b""
_room_camera_frame_jpeg: bytes = b""
_narration: str = ""
_action_log: list[dict] = []  # [{time, tool, args, result, success}, ...]
_status: str = "IDLE"
_holding: Optional[str] = None
_step: int = 0
_max_steps: int = 100
_control_mode: str = "gemini"  # "gemini" or "watch"

# Audience command queue — dashboard writes, brain reads
command_queue: queue.Queue = queue.Queue()

# ── Camera ───────────────────────────────────────────────────────────────────

def set_camera_frame(jpeg_bytes: bytes):
    """Update the latest camera frame (JPEG bytes)."""
    global _camera_frame_jpeg
    with _lock:
        _camera_frame_jpeg = jpeg_bytes


def get_camera_frame() -> bytes:
    """Get the latest camera frame as JPEG bytes."""
    with _lock:
        return _camera_frame_jpeg


def set_top_camera_frame(jpeg_bytes: bytes):
    """Update the latest top camera frame (JPEG bytes)."""
    global _top_camera_frame_jpeg
    with _lock:
        _top_camera_frame_jpeg = jpeg_bytes


def get_top_camera_frame() -> bytes:
    """Get the latest top camera frame as JPEG bytes."""
    with _lock:
        return _top_camera_frame_jpeg


def set_side_camera_frame(jpeg_bytes: bytes):
    """Update the latest side camera frame (JPEG bytes)."""
    global _side_camera_frame_jpeg
    with _lock:
        _side_camera_frame_jpeg = jpeg_bytes


def get_side_camera_frame() -> bytes:
    """Get the latest side camera frame as JPEG bytes."""
    with _lock:
        return _side_camera_frame_jpeg


def set_room_camera_frame(jpeg_bytes: bytes):
    """Update the latest room camera frame (JPEG bytes)."""
    global _room_camera_frame_jpeg
    with _lock:
        _room_camera_frame_jpeg = jpeg_bytes


def get_room_camera_frame() -> bytes:
    """Get the latest room camera frame as JPEG bytes."""
    with _lock:
        return _room_camera_frame_jpeg


# ── Narration ────────────────────────────────────────────────────────────────

def set_narration(text: str):
    """Update the latest Gemini narration text."""
    global _narration
    with _lock:
        _narration = text


def get_narration() -> str:
    """Get the latest narration text."""
    with _lock:
        return _narration


# ── Action log ───────────────────────────────────────────────────────────────

def log_action(tool: str, args: str = "", result: str = "", success: bool = True):
    """Append an action to the log (keeps last 50 entries)."""
    global _action_log
    entry = {
        "time": time.strftime("%H:%M:%S"),
        "tool": tool,
        "args": args,
        "result": result,
        "success": success,
    }
    with _lock:
        _action_log.insert(0, entry)
        _action_log = _action_log[:50]


def get_action_log() -> list[dict]:
    """Get the action log (newest first, up to 50 entries)."""
    with _lock:
        return list(_action_log)


# ── Status ───────────────────────────────────────────────────────────────────

def set_status(status: str):
    """Set the robot status string (SCANNING, MOVING, GRABBING, etc.)."""
    global _status
    with _lock:
        _status = status


def get_status() -> str:
    """Get the current robot status."""
    with _lock:
        return _status


# ── Holding ──────────────────────────────────────────────────────────────────

def set_holding(item: Optional[str]):
    """Set what the robot is currently holding (None = nothing)."""
    global _holding
    with _lock:
        _holding = item


def get_holding() -> Optional[str]:
    """Get what the robot is holding."""
    with _lock:
        return _holding


# ── Step counter ─────────────────────────────────────────────────────────────

def set_step(step: int):
    """Set the current step number."""
    global _step
    with _lock:
        _step = step


def get_step() -> int:
    """Get the current step number."""
    with _lock:
        return _step


def set_max_steps(n: int):
    """Set the maximum number of steps."""
    global _max_steps
    with _lock:
        _max_steps = n


def get_max_steps() -> int:
    """Get the maximum step count."""
    with _lock:
        return _max_steps


# ── Control mode ─────────────────────────────────────────────────────────

def set_control_mode(mode: str):
    """Set control mode ('gemini' or 'watch')."""
    global _control_mode
    with _lock:
        _control_mode = mode


def get_control_mode() -> str:
    """Get the current control mode."""
    with _lock:
        return _control_mode


# ── Commands ─────────────────────────────────────────────────────────────────

def push_command(text: str):
    """Add an audience command to the queue."""
    command_queue.put(text)


def pop_command(timeout: float = 0.0) -> Optional[str]:
    """Get the next audience command, or None if queue is empty."""
    try:
        return command_queue.get(timeout=timeout)
    except queue.Empty:
        return None


# ── Snapshot (for the API) ───────────────────────────────────────────────────

def get_full_state() -> dict:
    """Return a JSON-serializable snapshot of all dashboard state."""
    with _lock:
        return {
            "narration": _narration,
            "action_log": list(_action_log),
            "status": _status,
            "holding": _holding,
            "step": _step,
            "max_steps": _max_steps,
            "control_mode": _control_mode,
        }
