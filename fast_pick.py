"""Fast in-process ACT inference — loads model ONCE, skips subprocess overhead.

Simple approach: load ACT policy directly, handle observation format manually.
No dataset metadata, no rename pipelines, no lerobot-record subprocess.
"""

import os
import sys
import time

sys.path.insert(0, "/home/jetsonl4/robot/lerobot/src")
sys.path.insert(0, "/home/jetsonl4/robot/llm_controller")

from config import (
    ARM_PORT, ARM_ID,
    PICK_POLICY, PICK_N_ACTION_STEPS, PICK_EPISODE_TIME_S,
    FRONT_CAM_IDX, WRIST_CAM_IDX, CAM_WARMUP_S, CAM_FPS,
)

_policy = None
_stats = None
_initialized = False


def init():
    """Load ACT policy once. Call at server startup."""
    global _policy, _stats, _initialized

    if _initialized:
        print("[fast_pick] Already initialized")
        return

    import torch
    import json
    from pathlib import Path

    # Prevent any network calls — model is already cached locally
    os.environ["HF_HUB_OFFLINE"] = "1"

    print(f"[fast_pick] Loading ACT policy from {PICK_POLICY}...")
    from lerobot.policies.act.modeling_act import ACTPolicy
    _saved_argv = sys.argv
    sys.argv = [sys.argv[0]]
    _policy = ACTPolicy.from_pretrained(PICK_POLICY)
    sys.argv = _saved_argv
    _policy.config.n_action_steps = PICK_N_ACTION_STEPS
    _policy.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _policy = _policy.to(device)
    print(f"[fast_pick] Policy on {device}")

    # Load normalization stats from preprocessor/postprocessor configs
    from huggingface_hub import hf_hub_download
    _stats = {}
    for name, key in [("policy_preprocessor.json", "pre"), ("policy_postprocessor.json", "post")]:
        try:
            cfg_path = Path(hf_hub_download(PICK_POLICY, name))
            cfg = json.loads(cfg_path.read_text())
            for step in cfg.get("steps", []):
                if "stats" in step.get("kwargs", {}):
                    _stats[key] = step["kwargs"]["stats"]
                    break
        except Exception:
            pass

    print(f"[fast_pick] Stats loaded: pre={'pre' in _stats}, post={'post' in _stats}")

    # Warmup inference
    print("[fast_pick] Warming up...")
    robot = _connect_robot()
    try:
        obs = _get_observation(robot)
        import torch
        with torch.inference_mode():
            action = _policy.select_action(obs)
        _policy.reset()
        print(f"[fast_pick] Warmup done! Action shape: {action.shape}")
    finally:
        robot.disconnect()

    _initialized = True


def _connect_robot():
    """Connect SOFollower with cameras."""
    from lerobot.robots.so_follower import SOFollowerRobotConfig
    from lerobot.robots.so_follower.so_follower import SOFollower
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

    cameras = {
        "cam_top": OpenCVCameraConfig(
            index_or_path=FRONT_CAM_IDX, width=640, height=480,
            fps=CAM_FPS, warmup_s=CAM_WARMUP_S,
        ),
        "cam_wrist": OpenCVCameraConfig(
            index_or_path=WRIST_CAM_IDX, width=640, height=480,
            fps=CAM_FPS, warmup_s=CAM_WARMUP_S,
        ),
    }
    config = SOFollowerRobotConfig(port=ARM_PORT, id=ARM_ID, cameras=cameras)
    robot = SOFollower(config)
    robot.connect()
    return robot


def _get_observation(robot):
    """Get observation from robot and format for ACT policy."""
    import torch
    import numpy as np

    obs = robot.get_observation()
    device = next(_policy.parameters()).device

    # Build state vector from joint positions
    state_keys = [
        "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
        "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
    ]
    state = np.array([obs[k] for k in state_keys], dtype=np.float32)

    # Normalize state if stats available
    if "pre" in _stats and "observation.state" in _stats["pre"]:
        st = _stats["pre"]["observation.state"]
        mean = np.array(st["mean"], dtype=np.float32)
        std = np.array(st["std"], dtype=np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        state = (state - mean) / std

    state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)

    # Build image tensors (HWC uint8 -> CHW float32 [0,1])
    result = {"observation.state": state_tensor}

    for cam_name in ["cam_top", "cam_wrist"]:
        img_key = f"{cam_name}.img"
        if img_key in obs:
            img = np.array(obs[img_key], dtype=np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            result[f"observation.images.{cam_name}"] = torch.from_numpy(img).unsqueeze(0).to(device)

    return result


def _action_to_robot(action_tensor):
    """Convert policy action tensor to robot action dict."""
    import numpy as np

    action = action_tensor.cpu().numpy()
    if action.ndim > 1:
        action = action[0]  # Remove batch dim if present

    # Unnormalize if stats available
    if "post" in _stats and "action" in _stats["post"]:
        st = _stats["post"]["action"]
        mean = np.array(st["mean"], dtype=np.float32)
        std = np.array(st["std"], dtype=np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        action = action * std + mean

    keys = [
        "shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos",
        "wrist_flex.pos", "wrist_roll.pos", "gripper.pos",
    ]
    return {k: float(action[i]) for i, k in enumerate(keys)}


def pick():
    """Run one pick episode using the preloaded policy."""
    if not _initialized:
        return {"success": False, "message": "fast_pick not initialized — call init() first"}

    if not os.path.exists(ARM_PORT):
        return {"success": False, "message": f"Arm not found on {ARM_PORT}"}

    import torch

    _policy.reset()

    print("[fast_pick] Connecting robot...")
    try:
        robot = _connect_robot()
    except Exception as e:
        return {"success": False, "message": f"Robot connect failed: {e}"}

    fps = 30
    print(f"[fast_pick] Running inference for {PICK_EPISODE_TIME_S}s at {fps}fps...")
    try:
        start = time.perf_counter()
        frame_count = 0
        while time.perf_counter() - start < PICK_EPISODE_TIME_S:
            loop_start = time.perf_counter()

            obs = _get_observation(robot)

            with torch.inference_mode():
                action = _policy.select_action(obs)

            robot_action = _action_to_robot(action)
            robot.send_action(robot_action)
            frame_count += 1

            dt = time.perf_counter() - loop_start
            sleep_time = 1.0 / fps - dt
            if sleep_time > 0:
                time.sleep(sleep_time)

        elapsed = time.perf_counter() - start
        actual_fps = frame_count / elapsed if elapsed > 0 else 0
        print(f"[fast_pick] Done: {frame_count} frames in {elapsed:.1f}s ({actual_fps:.1f} fps)")

        return {
            "success": True,
            "message": f"Pick complete ({frame_count} frames, {actual_fps:.1f} fps)",
        }

    except Exception as e:
        if "Overload" in str(e) or "overload" in str(e):
            return {
                "success": True,
                "message": "Pick complete (gripper overload — normal if block grabbed)",
            }
        return {"success": False, "message": str(e)}

    finally:
        try:
            robot.disconnect()
        except Exception:
            pass
