"""Configuration for the LLM-controlled robot system."""
import os
import numpy as np

# ── Gemini API ──────────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-3-flash-preview"
# Set GEMINI_API_KEY env var before running

# ── Simulation ──────────────────────────────────────────────────────────────
_BASE = os.path.dirname(os.path.abspath(__file__))
SCENE_XML = os.path.join(_BASE, "sim", "lekiwi", "packages", "lekiwi_sim",
                         "lekiwi_sim", "assets", "scene.xml")

# Physics timing
PHYSICS_DT = 0.002
CONTROL_FPS = 15
STEPS_PER_FRAME = int((1.0 / CONTROL_FPS) / PHYSICS_DT)

# ── Arm ─────────────────────────────────────────────────────────────────────
ARM_CTRL_START = 3  # First actuator index for arm in data.ctrl
ARM_QPOS_START = 10  # First qpos index for arm joints
ARM_DOF_START = 9  # First DOF index in Jacobian
ARM_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
ARM_HOME = np.array([0.0, 0.0, 0.0, 1.57, -1.57, 0.0])
GRIPPER_OPEN = 0.6
GRIPPER_CLOSED = 0.0

# ── Wheels ──────────────────────────────────────────────────────────────────
WHEEL_VEL = 1.5
OMNI_MIX = np.array([
    [-1.0, -1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [1.0, 0.0, 1.0],
]) * WHEEL_VEL

# ── Navigation calibration (sim) ───────────────────────────────────────────
# These get calibrated at startup by measuring actual movement
NAV_FORWARD_SPEED = 1.0   # Will be overwritten by calibration
NAV_ROTATION_SPEED = 1.0  # Will be overwritten by calibration

# ── Camera ──────────────────────────────────────────────────────────────────
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# ── Trajectories ────────────────────────────────────────────────────────────
# Holding position: where the arm goes after a successful grab.
# The grab skill should always end here so hardcoded skills can start from it.
HOLD_POSITION = np.array([0.0, -0.3, 0.3, 1.2, -1.57, 0.0])  # Tuned for sim

# ── ACT Model ──────────────────────────────────────────────────────────────
ACT_CHECKPOINT = "checkpoints/act_lekiwi_5000"  # Path to trained ACT checkpoint, or None for IK dummy
ACT_N_ACTION_STEPS = 10  # Sweet spot for closed-loop control
ACT_MAX_FRAMES = 85  # ~5.7 seconds per episode at 15 FPS
ACT_SERVER_URL = "http://135.181.63.221:8888"  # Remote GPU inference server

# ── Jetson (physical robot) ───────────────────────────────────────────────
JETSON_IP = "172.20.10.2"
JETSON_PORT = 8000
JETSON_URL = f"http://{JETSON_IP}:{JETSON_PORT}"

# ── Room camera (local webcam on laptop, overhead view) ───────────────────
ROOM_CAM_INDEX = 2  # HD 720P Webcam at /dev/video2
