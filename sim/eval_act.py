"""Evaluate trained ACT policy in MuJoCo simulation.

Loads checkpoint, applies normalization manually, runs kinematic episodes, saves video.

Key findings from debugging:
- n_action_steps MUST be set to ~10-15 for closed-loop control.
  With n_action_steps=100, the model runs open-loop from step 0 and under-predicts.
  With n_action_steps=1, chunk[0] ≈ current position so the arm never moves.
- Normalization is external to the policy in LeRobot v0.4.x. select_action()
  returns normalized actions that need manual unnormalization.
- Uses kinematic control (mj_forward) to match training data collection.

Usage:
    python sim/eval_act.py --checkpoint checkpoints/act_pick_noaug_50k --episodes 10
"""

import argparse
import os
import sys
import numpy as np
import mujoco

sys.stdout.reconfigure(line_buffering=True)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCENE_XML = os.path.join(_SCRIPT_DIR, "scene_eval.xml")

HOME_ARM = np.array([0.0, 0.0, 0.0, 1.57, -1.57, 0.0])
IDX_ARM_START = 3
ARM_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
ARM_QPOS_START = 10
ARM_DOF_START = 9

CUBE_NAMES = ["yellow_cube"]
CUBE_COLORS = {"yellow_cube": "yellow"}
CUBE_X_RANGE = (0.15, 0.27)
CUBE_Y_RANGE = (-0.09, 0.09)
TABLE_SURFACE_Z = 0.0
CUBE_HALF_SIZE = 0.016
CUBE_ON_TABLE_Z = TABLE_SURFACE_Z + CUBE_HALF_SIZE

FPS = 10
MAX_FRAMES = 100  # 10 seconds per episode

DEG2RAD = np.pi / 180.0
RAD2DEG = 180.0 / np.pi


def get_arm_state(model, data):
    state = np.zeros(6, dtype=np.float32)
    for i, name in enumerate(ARM_JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            state[i] = data.qpos[model.jnt_qposadr[jid]]
    return state


def render_cameras(model, data, front_renderer, wrist_renderer):
    # "front" in the policy = "cam_top" from training data = overhead view
    front_renderer.update_scene(data, camera="top")
    front_img = front_renderer.render().copy()
    wrist_renderer.update_scene(data, camera="wrist")
    wrist_img = wrist_renderer.render().copy()
    return front_img, wrist_img


def reset_episode(model, data, cube_name, rng):
    mujoco.mj_resetData(model, data)
    data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = HOME_ARM.copy()
    data.ctrl[IDX_ARM_START:IDX_ARM_START + 6] = HOME_ARM.copy()

    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cube_name)
    cube_jnt = model.body_jntadr[cube_bid]
    cube_qadr = model.jnt_qposadr[cube_jnt]
    cx = rng.uniform(*CUBE_X_RANGE)
    cy = rng.uniform(*CUBE_Y_RANGE)
    data.qpos[cube_qadr:cube_qadr + 3] = [cx, cy, CUBE_ON_TABLE_Z + 0.005]
    data.qpos[cube_qadr + 3:cube_qadr + 7] = [1, 0, 0, 0]

    for _ in range(300):
        data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = HOME_ARM
        data.ctrl[IDX_ARM_START:IDX_ARM_START + 6] = HOME_ARM
        data.qvel[ARM_DOF_START:ARM_DOF_START + 6] = 0
        mujoco.mj_step(model, data)

    return data.xpos[cube_bid].copy()


def save_video(frames, path, fps=15):
    import av
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = frames[0].shape[1]
    stream.height = frames[0].shape[0]
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "fast"}
    for img in frames:
        frame = av.VideoFrame.from_ndarray(img, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def make_side_by_side(top_img, wrist_img):
    h = max(top_img.shape[0], wrist_img.shape[0])
    w = top_img.shape[1] + wrist_img.shape[1]
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:top_img.shape[0], :top_img.shape[1]] = top_img
    canvas[:wrist_img.shape[0], top_img.shape[1]:] = wrist_img
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Evaluate ACT policy in MuJoCo")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(_SCRIPT_DIR, "eval_videos"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-action-steps", type=int, default=15,
                        help="Number of action steps per chunk (default 15 for so101_pick models)")
    parser.add_argument("--kinematic", action="store_true", default=True,
                        help="Use kinematic control (mj_forward) matching training data")
    args = parser.parse_args()

    import torch
    import safetensors.torch as st
    from lerobot.policies.act.modeling_act import ACTPolicy

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    # Load policy
    print(f"Loading policy from {args.checkpoint}")
    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.config.n_action_steps = args.n_action_steps
    print(f"  n_action_steps={policy.config.n_action_steps}")
    policy = policy.to(device)
    policy.eval()

    # Load normalization stats from the preprocessor safetensors
    pre_stats = st.load_file(os.path.join(args.checkpoint,
        "policy_preprocessor_step_3_normalizer_processor.safetensors"))
    post_stats = st.load_file(os.path.join(args.checkpoint,
        "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))

    # ImageNet normalization (used for VISUAL MEAN_STD)
    img_mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1).to(device)
    img_std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1).to(device)

    # State normalization stats
    state_mean = pre_stats["observation.state.mean"].to(device)
    state_std = pre_stats["observation.state.std"].to(device)

    # Action unnormalization stats
    action_mean = post_stats["action.mean"].to(device)
    action_std = post_stats["action.std"].to(device)

    print(f"  State mean: {state_mean.cpu().numpy()}")
    print(f"  State std:  {state_std.cpu().numpy()}")
    print(f"  Action mean: {action_mean.cpu().numpy()}")
    print(f"  Action std:  {action_std.cpu().numpy()}")

    # Load sim
    print(f"Loading MuJoCo scene from {SCENE_XML}")
    mj_model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(mj_model)
    front_renderer = mujoco.Renderer(mj_model, height=480, width=640)
    wrist_renderer = mujoco.Renderer(mj_model, height=480, width=640)
    rng = np.random.default_rng(args.seed)

    results = []

    for ep in range(args.episodes):
        cube_name = CUBE_NAMES[ep % len(CUBE_NAMES)]
        color = CUBE_COLORS[cube_name]
        cube_pos = reset_episode(mj_model, data, cube_name, rng)
        policy.reset()

        print(f"\nEpisode {ep}: pick up the {color} cube at "
              f"({cube_pos[0]:.3f}, {cube_pos[1]:.3f})")

        frames_combined = []
        cube_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, cube_name)
        initial_cube_z = data.xpos[cube_bid][2]

        ee_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
        min_ee_z = 999.0
        min_dist = 999.0
        gripper_at_lowest = 0.0

        for step in range(MAX_FRAMES):
            # Render
            front_img, wrist_img = render_cameras(mj_model, data, front_renderer, wrist_renderer)
            frames_combined.append(make_side_by_side(front_img, wrist_img))

            # Get state (MuJoCo returns radians, policy expects degrees)
            arm_state = get_arm_state(mj_model, data)
            arm_state_deg = arm_state * RAD2DEG

            # --- Normalize inputs ---
            front_t = torch.from_numpy(front_img).float().permute(2, 0, 1).to(device) / 255.0
            front_t = (front_t - img_mean) / img_std
            wrist_t = torch.from_numpy(wrist_img).float().permute(2, 0, 1).to(device) / 255.0
            wrist_t = (wrist_t - img_mean) / img_std
            state_t = torch.from_numpy(arm_state_deg).float().to(device)
            state_t = (state_t - state_mean) / (state_std + 1e-8)

            batch = {
                "observation.images.front": front_t.unsqueeze(0),
                "observation.images.wrist": wrist_t.unsqueeze(0),
                "observation.state": state_t.unsqueeze(0),
            }

            with torch.no_grad():
                action_norm = policy.select_action(batch)

            action = action_norm.squeeze(0) * (action_std + 1e-8) + action_mean
            action_deg = action.cpu().numpy()
            # Convert policy output (degrees) to radians for MuJoCo
            action_np = action_deg * DEG2RAD

            for i in range(6):
                lo, hi = mj_model.actuator_ctrlrange[IDX_ARM_START + i]
                action_np[i] = np.clip(action_np[i], lo, hi)

            # Kinematic control (matches training data collection)
            data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = action_np
            data.qvel[ARM_DOF_START:ARM_DOF_START + 6] = 0
            mujoco.mj_forward(mj_model, data)

            # Track metrics
            ee_pos = data.xpos[ee_id]
            dist = np.linalg.norm(ee_pos - data.xpos[cube_bid])
            if ee_pos[2] < min_ee_z:
                min_ee_z = float(ee_pos[2])
                gripper_at_lowest = float(action_np[5])
            if dist < min_dist:
                min_dist = float(dist)

            if step % 10 == 0:
                print(f"  step {step:3d}: ee=({ee_pos[0]:.3f},{ee_pos[1]:.3f},"
                      f"{ee_pos[2]:.3f}) dist={dist:.3f} jaw={action_np[5]:.2f}")

        # Evaluate grasp quality (kinematic: check if ee reached cube + closed gripper)
        grasped = min_ee_z < 0.025 and min_dist < 0.04 and gripper_at_lowest < 0.1
        status = "GRASPED" if grasped else "REACHED" if min_ee_z < 0.03 else "MISS"
        results.append({"episode": ep, "cube": color, "grasped": grasped,
                        "min_ee_z": min_ee_z, "min_dist": min_dist,
                        "gripper_at_lowest": gripper_at_lowest})
        print(f"  Result: {status} (min_z={min_ee_z:.3f}, min_dist={min_dist:.3f}, "
              f"grip@low={gripper_at_lowest:.2f})")

        vid_path = os.path.join(args.output_dir,
            f"ep{ep:02d}_{color}_{status.lower().replace(' ', '_')}.mp4")
        save_video(frames_combined, vid_path, fps=FPS)
        print(f"  Video: {vid_path}")

    # Summary
    n_grasped = sum(1 for r in results if r["grasped"])
    print(f"\n{'='*50}")
    print(f"Results: {n_grasped}/{len(results)} episodes grasped")
    for r in results:
        s = "GRASPED" if r["grasped"] else "MISS"
        print(f"  ep{r['episode']}: {r['cube']} - {s} "
              f"(min_z={r['min_ee_z']:.3f}, dist={r['min_dist']:.3f}, "
              f"grip={r['gripper_at_lowest']:.2f})")


if __name__ == "__main__":
    main()
