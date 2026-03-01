"""Flask dashboard server for the robot hackathon demo.

Serves a live web dashboard that shows the robot's camera feed, Gemini
narration, action log, and allows audience interaction.

Run standalone for testing:
    python dashboard.py

In production, call start_dashboard() from main.py to run alongside the robot.
"""
import threading
from flask import Flask, render_template, request, jsonify, Response

import shared_state

app = Flask(__name__)

# Suppress Flask's default request logging in production
import logging
log = logging.getLogger("werkzeug")
log.setLevel(logging.WARNING)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main dashboard page."""
    return render_template("index.html")


@app.route("/api/state")
def api_state():
    """JSON snapshot of all dashboard state (polled by frontend)."""
    return jsonify(shared_state.get_full_state())


@app.route("/api/camera.jpg")
def api_camera():
    """Latest camera frame as JPEG bytes (used as img src)."""
    frame = shared_state.get_camera_frame()
    if not frame:
        # Return a 1x1 transparent pixel if no frame yet
        return Response(b"", mimetype="image/jpeg", status=204)
    return Response(frame, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-cache, no-store"})


@app.route("/api/camera_top.jpg")
def api_camera_top():
    """Latest top-down camera frame as JPEG bytes."""
    frame = shared_state.get_top_camera_frame()
    if not frame:
        return Response(b"", mimetype="image/jpeg", status=204)
    return Response(frame, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-cache, no-store"})


@app.route("/api/camera_side.jpg")
def api_camera_side():
    """Latest side camera frame as JPEG bytes."""
    frame = shared_state.get_side_camera_frame()
    if not frame:
        return Response(b"", mimetype="image/jpeg", status=204)
    return Response(frame, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-cache, no-store"})


@app.route("/api/camera_room.jpg")
def api_camera_room():
    """Latest room overview camera frame as JPEG bytes."""
    frame = shared_state.get_room_camera_frame()
    if not frame:
        return Response(b"", mimetype="image/jpeg", status=204)
    return Response(frame, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-cache, no-store"})


@app.route("/api/mode", methods=["POST"])
def api_mode():
    """Switch control mode between 'gemini' and 'watch'."""
    data = request.get_json(silent=True)
    if not data or data.get("mode") not in ("gemini", "watch"):
        return jsonify({"error": "mode must be 'gemini' or 'watch'"}), 400
    shared_state.set_control_mode(data["mode"])
    return jsonify({"status": "ok", "mode": data["mode"]})


@app.route("/api/command", methods=["POST"])
def api_command():
    """Receive an audience command and add it to the queue."""
    data = request.get_json(silent=True)
    if not data or not data.get("text", "").strip():
        return jsonify({"error": "No command text provided"}), 400

    text = data["text"].strip()
    shared_state.push_command(text)
    return jsonify({"status": "ok", "queued": text})


@app.route("/api/voice", methods=["POST"])
def api_voice():
    """Receive audio from the browser mic, transcribe via Whisper, queue as command."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file"}), 400

    audio_file = request.files["audio"]
    audio_bytes = audio_file.read()

    if len(audio_bytes) < 100:
        return jsonify({"error": "Audio too short"}), 400

    try:
        from stt import transcribe_bytes
        # Browser MediaRecorder typically produces webm/opus
        fmt = audio_file.filename.rsplit(".", 1)[-1] if audio_file.filename else "webm"
        text = transcribe_bytes(audio_bytes, format=fmt)
    except Exception as e:
        print(f"[Voice] Transcription error: {e}")
        return jsonify({"error": str(e)}), 500

    if not text.strip():
        return jsonify({"error": "Could not transcribe audio"}), 400

    shared_state.push_command(text.strip())
    return jsonify({"status": "ok", "text": text.strip()})


# ── Server management ───────────────────────────────────────────────────────

def start_dashboard(host: str = "0.0.0.0", port: int = 5555):
    """Start the Flask server in a background daemon thread.

    Call this from main.py so the dashboard runs alongside the robot.
    Returns the thread object.
    """
    thread = threading.Thread(
        target=lambda: app.run(host=host, port=port, debug=False, use_reloader=False),
        daemon=True,
        name="dashboard",
    )
    thread.start()
    print(f"[Dashboard] Running at http://localhost:{port}")
    return thread


if __name__ == "__main__":
    print("[Dashboard] Starting standalone on port 5555...")
    print("[Dashboard] Open http://localhost:5555 in your browser")
    app.run(host="0.0.0.0", port=5555, debug=True, use_reloader=False)
