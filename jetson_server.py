#!/usr/bin/env python3
"""Flask HTTP server for LeKiwi robot on Jetson.

Wraps existing hardware code (cameras, wheels, arm) behind a REST API
so the laptop dashboard + Gemini brain can control the physical robot.

Usage:
    ssh jetsonl4@172.20.10.2
    cd ~/robot && source lerobot_env/bin/activate
    python jetson_server.py [--port 8000]
"""

import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

# Add project paths so we can import existing code
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "llm_controller"))

# ── Hardware configuration ────────────────────────────────────────────────
FRONT_CAM_IDX = 0
WRIST_CAM_IDX = 2

# Auto-detect serial port (USB enumeration varies)
SERIAL_PORT = None
for port in ["/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyACM2"]:
    if os.path.exists(port):
        SERIAL_PORT = port
        break

app = Flask(__name__)

# Single lock — prevent concurrent bus access (arm + wheels share one bus)
bus_lock = threading.Lock()


# ── Camera capture (open/close per shot, matches existing camera.py) ──────

def _capture_one(cam_idx: int, retries: int = 3) -> bytes:
    """Capture a single JPEG from camera index. Opens and releases each time
    to avoid conflicts with lerobot-record (pick_block)."""
    for attempt in range(retries):
        cap = cv2.VideoCapture(cam_idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # Flush stale buffered frames
        for _ in range(3):
            cap.read()
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return buf.tobytes()
        time.sleep(0.3)
    # Return black frame if all retries fail
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", blank)
    return buf.tobytes()


# ── Navigation (delegates to existing llm_controller/tools.py) ────────────

def _navigate(move_name: str) -> dict:
    """Call navigate_lekiwi from the existing tools module."""
    try:
        from llm_controller.tools import navigate_lekiwi
        return navigate_lekiwi(move_name)
    except ImportError as e:
        return {"success": False, "message": f"llm_controller not available: {e}"}


def _cm_to_moves(distance_cm: float) -> list:
    """Map distance_cm to a sequence of existing move commands."""
    moves = []
    remaining = abs(distance_cm)
    fwd = distance_cm > 0
    while remaining > 0:
        if remaining >= 15:
            moves.append("forward_medium" if fwd else "backward_medium")
            remaining -= 15
        else:
            moves.append("forward_short" if fwd else "backward_short")
            remaining -= 8
    return moves


def _deg_to_moves(degrees: float) -> list:
    """Map degrees to a sequence of existing rotate commands."""
    moves = []
    remaining = abs(degrees)
    left = degrees > 0
    while remaining > 0:
        if remaining >= 150:
            moves.append("rotate_180")
            remaining -= 180
        elif remaining >= 75:
            moves.append("rotate_left_90" if left else "rotate_right_90")
            remaining -= 90
        elif remaining >= 30:
            moves.append("rotate_left_45" if left else "rotate_right_45")
            remaining -= 45
        else:
            moves.append("rotate_left_15" if left else "rotate_right_15")
            remaining -= 15
    return moves


# ── Drive (real-time wheel control, uses kiwi_host.py kinematics) ─────────

def _body_to_wheel_raw(x, y, theta, wheel_radius=0.05, base_radius=0.125, max_raw=3000):
    """Convert body velocity to wheel commands.
    Matches the Jetson's tools.py kinematics exactly."""
    theta_rad = theta * (np.pi / 180.0)
    v = np.array([x, y, theta_rad])
    # Wheel angles matching Jetson tools.py: [210, 330, 90]
    angles = np.radians([210, 330, 90])
    m = np.array([
        [-np.sin(a), np.cos(a), base_radius]
        for a in angles
    ])
    wheel_degps = (m.dot(v) / wheel_radius) * (180.0 / np.pi)
    steps_per_deg = 4096.0 / 360.0
    raw = np.array([abs(d) * steps_per_deg for d in wheel_degps])
    if raw.max() > max_raw:
        wheel_degps = wheel_degps * (max_raw / raw.max())
    return {
        "base_left_wheel": int(round(wheel_degps[0] * steps_per_deg)),
        "base_back_wheel": int(round(wheel_degps[1] * steps_per_deg)),
        "base_right_wheel": int(round(wheel_degps[2] * steps_per_deg)),
    }


def _drive_wheels(x: float, y: float, theta: float, duration: float):
    """Send raw wheel velocities for a duration using FeetechMotorsBus."""
    try:
        from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
        from lerobot.motors import Motor, MotorNormMode

        wheel_bus = FeetechMotorsBus(
            port=SERIAL_PORT,
            motors={
                "base_left_wheel":  Motor(7, "sts3215", MotorNormMode.RANGE_M100_100),
                "base_back_wheel":  Motor(8, "sts3215", MotorNormMode.RANGE_M100_100),
                "base_right_wheel": Motor(9, "sts3215", MotorNormMode.RANGE_M100_100),
            },
        )
        wheel_bus.connect(handshake=False)

        base_motors = ["base_left_wheel", "base_back_wheel", "base_right_wheel"]
        for name in base_motors:
            wheel_bus.write("Operating_Mode", name, OperatingMode.VELOCITY.value)
        wheel_bus.enable_torque(base_motors)

        wheel_cmd = _body_to_wheel_raw(x, y, theta)

        end = time.time() + duration
        while time.time() < end:
            wheel_bus.sync_write("Goal_Velocity", wheel_cmd)
            time.sleep(0.05)

        wheel_bus.sync_write("Goal_Velocity", dict.fromkeys(base_motors, 0))
        wheel_bus.disable_torque(base_motors)
        wheel_bus.disconnect(disable_torque=False)
        return {"status": "ok"}
    except Exception as e:
        return {"status": "failed", "reason": str(e)}


# ── Arm trajectories (uses SOFollower like run_moves.py / throw_move.py) ──

def _get_arm_robot():
    """Create and connect an SOFollower for arm control."""
    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.robots.so_follower.so_follower import SOFollower
    config = SOFollowerRobotConfig(port=SERIAL_PORT, id="follower_arm")
    robot = SOFollower(config)
    robot.connect()
    return robot


JOINT_KEYS = [
    "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
    "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
]

# All values in normalized range (-100 to +100), matching throw_move.py
HOME_POS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _run_waypoints(waypoints, hz=20):
    """Execute a list of (name, positions, duration_s) waypoints via SOFollower.
    Same pattern as throw_move.py."""
    robot = _get_arm_robot()
    try:
        current = HOME_POS[:]
        for name, target, duration in waypoints:
            steps = max(1, int(duration * hz))
            for step in range(steps + 1):
                t = step / steps
                pos = [s + (e - s) * t for s, e in zip(current, target)]
                action = {k: v for k, v in zip(JOINT_KEYS, pos)}
                robot.send_action(action)
                time.sleep(1.0 / hz)
            current = target
    finally:
        robot.disconnect()


# Throw waypoints from throw_move.py (tuned for real hardware)
THROW_WAYPOINTS = [
    ("home",         [  0.0,   0.0,   0.0,   0.0,  0.0,   0.0],  1.0),
    ("pan right",    [ 40.0,  20.0,  10.0,   0.0,  0.0,   0.0],  0.8),
    ("wind back 1",  [-20.0, -20.0,  10.0,  10.0,  0.0,  60.0],  0.5),
    ("wind back 2",  [-40.0, -50.0, -20.0,  20.0,  0.0,  60.0],  0.4),
    ("wind back 3",  [-60.0, -80.0, -50.0,  30.0,  0.0,  60.0],  0.3),
    ("throw 1",      [-30.0, -20.0,  10.0,   0.0,  0.0,  60.0],  0.15),
    ("throw 2",      [  0.0,  40.0,  50.0, -20.0,  0.0,  60.0],  0.15),
    ("throw 3",      [ 30.0,  80.0,  75.0, -40.0,  0.0,  60.0],  0.15),
    ("release",      [ 50.0,  90.0,  80.0, -50.0,  0.0, -80.0],  0.1),
    ("follow 1",     [ 60.0,  95.0,  85.0, -60.0,  0.0, -80.0],  0.2),
    ("follow 2",     [ 70.0, 100.0,  85.0, -70.0,  0.0, -80.0],  0.2),
    ("home",         [  0.0,   0.0,   0.0,   0.0,  0.0,   0.0],  2.0),
]

WAVE_WAYPOINTS = [
    ("up",        [  0.0, -40.0,  30.0, -10.0,  0.0, -50.0], 0.8),
    ("left",      [ 30.0, -40.0,  30.0, -10.0,  0.0, -50.0], 0.3),
    ("right",     [-30.0, -40.0,  30.0, -10.0,  0.0, -50.0], 0.3),
    ("left",      [ 30.0, -40.0,  30.0, -10.0,  0.0, -50.0], 0.3),
    ("right",     [-30.0, -40.0,  30.0, -10.0,  0.0, -50.0], 0.3),
    ("left",      [ 30.0, -40.0,  30.0, -10.0,  0.0, -50.0], 0.3),
    ("right",     [-30.0, -40.0,  30.0, -10.0,  0.0, -50.0], 0.3),
    ("home",      [  0.0,   0.0,   0.0,   0.0,  0.0,   0.0], 1.0),
]

PLACE_WAYPOINTS = [
    ("over box",  [ 50.0, -20.0,  20.0,   0.0,  0.0,  60.0], 1.0),
    ("lower",     [ 50.0,  30.0,  40.0, -10.0,  0.0,  60.0], 0.8),
    ("open",      [ 50.0,  30.0,  40.0, -10.0,  0.0, -50.0], 0.3),
    ("lift",      [ 50.0, -20.0,  20.0,   0.0,  0.0, -50.0], 0.6),
    ("home",      [  0.0,   0.0,   0.0,   0.0,  0.0,   0.0], 1.0),
]

CELEBRATE_WAYPOINTS = [
    ("up",   [  0.0, -60.0,  50.0, -20.0,  0.0,   0.0], 0.3),
    ("down", [  0.0, -10.0,  20.0,   0.0,  0.0,   0.0], 0.3),
    ("up",   [  0.0, -60.0,  50.0, -20.0,  0.0,   0.0], 0.3),
    ("down", [  0.0, -10.0,  20.0,   0.0,  0.0,   0.0], 0.3),
    ("up",   [  0.0, -60.0,  50.0, -20.0,  0.0,   0.0], 0.3),
    ("home", [  0.0,   0.0,   0.0,   0.0,  0.0,   0.0], 1.0),
]


# ── Flask routes ──────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "robot": "lekiwi-real", "port": SERIAL_PORT})


@app.route("/api/camera/front", methods=["GET"])
def camera_front():
    jpeg = _capture_one(FRONT_CAM_IDX)
    return Response(jpeg, mimetype="image/jpeg")


@app.route("/api/camera/wrist", methods=["GET"])
def camera_wrist():
    jpeg = _capture_one(WRIST_CAM_IDX)
    return Response(jpeg, mimetype="image/jpeg")


@app.route("/api/move", methods=["POST"])
def api_move():
    data = request.get_json(force=True)
    distance_cm = float(data.get("distance_cm", 0))
    if abs(distance_cm) < 0.5:
        return jsonify({"status": "ok", "actual_cm": 0})

    # Calibrated from Jetson tools.py:
    # forward_short = x=-30.0, duration=0.8 → ~8cm
    # forward_medium = x=-30.0, duration=1.6 → ~15cm
    # Negative x = forward in robot frame
    speed = -30.0 if distance_cm > 0 else 30.0
    duration = abs(distance_cm) / 10.0
    duration = max(0.3, min(duration, 5.0))

    with bus_lock:
        result = _drive_wheels(speed, 0, 0, duration)

    if result["status"] == "ok":
        return jsonify({"status": "ok", "actual_cm": round(distance_cm, 1)})
    return jsonify(result), 500


@app.route("/api/turn", methods=["POST"])
def api_turn():
    data = request.get_json(force=True)
    degrees = float(data.get("degrees", 0))
    if abs(degrees) < 1.0:
        return jsonify({"status": "ok", "actual_deg": 0})

    # Use direct wheel control: ~15 deg/s at theta=20 deg/s, calibrated from Jetson tools.py
    # rotate_left_15 = theta 20, duration 0.5 → ~15 deg
    # So: duration = abs(degrees) / 30.0
    theta = 20.0 if degrees > 0 else -20.0
    duration = abs(degrees) / 30.0
    duration = max(0.15, min(duration, 8.0))

    with bus_lock:
        result = _drive_wheels(0, 0, theta, duration)

    if result["status"] == "ok":
        return jsonify({"status": "ok", "actual_deg": round(degrees, 1)})
    return jsonify(result), 500


@app.route("/api/grab", methods=["POST"])
def api_grab():
    """Run ACT policy via fast in-process inference (model preloaded at startup)."""
    with bus_lock:
        try:
            import fast_pick
            if not fast_pick._initialized:
                fast_pick.init()
            result = fast_pick.pick()
            success = result.get("success", False)
            return jsonify({
                "status": "ok" if success else "failed",
                "grabbed": "block" if success else "",
                "reason": result.get("message", ""),
            })
        except Exception as e:
            return jsonify({"status": "failed", "reason": str(e)}), 500


@app.route("/api/place", methods=["POST"])
def api_place():
    """Place object using SOFollower arm trajectory."""
    with bus_lock:
        try:
            _run_waypoints(PLACE_WAYPOINTS)
            return jsonify({"status": "ok"})
        except Exception as e:
            return jsonify({"status": "failed", "reason": str(e)}), 500


@app.route("/api/throw", methods=["POST"])
def api_throw():
    """Throw motion using tuned waypoints from throw_move.py."""
    with bus_lock:
        try:
            _run_waypoints(THROW_WAYPOINTS, hz=50)
            return jsonify({"status": "ok"})
        except Exception as e:
            return jsonify({"status": "failed", "reason": str(e)}), 500


@app.route("/api/wave", methods=["POST"])
def api_wave():
    """Friendly wave gesture via SOFollower."""
    with bus_lock:
        try:
            _run_waypoints(WAVE_WAYPOINTS)
            return jsonify({"status": "ok"})
        except Exception as e:
            return jsonify({"status": "failed", "reason": str(e)}), 500


@app.route("/api/celebrate", methods=["POST"])
def api_celebrate():
    """Victory celebration: arm pumps + spin."""
    with bus_lock:
        try:
            _run_waypoints(CELEBRATE_WAYPOINTS)
        except Exception as e:
            return jsonify({"status": "failed", "reason": str(e)}), 500

    # Spin (direct wheel control — full 360)
    with bus_lock:
        _drive_wheels(0, 0, 20.0, 12.0)
    return jsonify({"status": "ok"})


@app.route("/api/drive", methods=["POST"])
def api_drive():
    """Real-time wheel control for watch mode.
    Expects: {"x": float, "y": float, "theta": float, "duration": float}
    Uses kiwi_host.py kinematics."""
    data = request.get_json(force=True)
    x = float(data.get("x", 0))
    y = float(data.get("y", 0))
    theta = float(data.get("theta", 0))
    duration = float(data.get("duration", 0.066))
    duration = max(0.01, min(duration, 2.0))

    with bus_lock:
        result = _drive_wheels(x, y, theta, duration)

    if result["status"] == "ok":
        return jsonify(result)
    return jsonify(result), 500


def _replay_episode_file(path: str):
    """Replay a pre-recorded arm motion from a JSON file (in-process, no subprocess)."""
    import json
    with open(path) as f:
        data = json.load(f)

    hz = data["hz"]
    frames = data["frames"]
    print(f"[replay] Playing {len(frames)} frames ({len(frames)/hz:.1f}s) from {path}")

    robot = _get_arm_robot()
    try:
        for frame in frames:
            action = {
                "shoulder_pan.pos":  frame["shoulder_pan"],
                "shoulder_lift.pos": frame["shoulder_lift"],
                "elbow_flex.pos":    frame["elbow_flex"],
                "wrist_flex.pos":    frame["wrist_flex"],
                "wrist_roll.pos":    frame["wrist_roll"],
                "gripper.pos":       frame["gripper"],
            }
            robot.send_action(action)
            time.sleep(1.0 / hz)
    finally:
        robot.disconnect()
    print(f"[replay] Done")


@app.route("/api/play_episode", methods=["POST"])
def api_play_episode():
    """Replay a pre-recorded arm motion (e.g. dump_to_bin)."""
    data = request.get_json(force=True)
    episode_name = data.get("episode_name", "")

    episode_map = {
        "dump_to_bin": "/home/jetsonl4/robot/episodes/dump_to_bin.json",
        "home_position": "/home/jetsonl4/robot/episodes/home_position.json",
    }
    path = episode_map.get(episode_name)
    if not path:
        return jsonify({"status": "failed", "reason": f"Unknown episode: {episode_name}"}), 400

    if not os.path.exists(path):
        return jsonify({"status": "failed", "reason": f"Episode file not found: {path}"}), 404

    with bus_lock:
        try:
            _replay_episode_file(path)
            return jsonify({"status": "ok", "episode": episode_name})
        except Exception as e:
            return jsonify({"status": "failed", "reason": str(e)}), 500


@app.route("/api/strafe", methods=["POST"])
def api_strafe():
    """Strafe left or right without rotating."""
    data = request.get_json(force=True)
    direction = data.get("direction", "left")
    duration = float(data.get("duration", 0.8))

    # Calibrated from Jetson tools.py: strafe_left = y=-30.0, duration=0.8
    y = -30.0 if direction == "left" else 30.0
    with bus_lock:
        result = _drive_wheels(0, y, 0, duration)
    if result["status"] == "ok":
        return jsonify({"status": "ok", "direction": direction})
    return jsonify(result), 500


@app.route("/api/relax", methods=["POST"])
def api_relax():
    """Disable all motor torque (same approach as relax.py)."""
    with bus_lock:
        try:
            robot = _get_arm_robot()
            robot.bus.disable_torque()
            robot.disconnect()
            return jsonify({"status": "ok"})
        except Exception as e:
            return jsonify({"status": "failed", "reason": str(e)}), 500


# ── Main ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LeKiwi Jetson HTTP Server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    print(f"[Server] Serial port: {SERIAL_PORT}")
    print(f"[Server] Cameras: front={FRONT_CAM_IDX}, wrist={WRIST_CAM_IDX}")

    # Preload ACT policy so first grab is fast
    print(f"[Server] Preloading ACT model (this takes ~30s on first run)...")
    try:
        import fast_pick
        fast_pick.init()
        print(f"[Server] ACT model ready!")
    except Exception as e:
        print(f"[Server] WARNING: ACT preload failed: {e}")
        print(f"[Server] Grab will fall back to subprocess on first call.")

    print(f"[Server] Starting on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)
