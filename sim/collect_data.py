"""Scripted data collection for LeKiwi pick-and-lift task.

Generates expert demonstrations using kinematic IK in MuJoCo.
Saves in LeRobot v2 dataset format (parquet + mp4).

Usage:
    source /home/touko/Work/RobotHackathon/.venv/bin/activate
    python sim/collect_data.py --num-episodes 200 --output-dir sim/dataset
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import mujoco

sys.stdout.reconfigure(line_buffering=True)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCENE_XML = os.path.join(_SCRIPT_DIR, "scene_datacollect.xml")

HOME_ARM = np.array([0.0, 0.0, 0.0, 1.57, -1.57, 0.0])
IDX_ARM_START = 3
ARM_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
ARM_QPOS_START = 10
ARM_DOF_START = 9

CUBE_X_RANGE = (0.15, 0.27)
CUBE_Y_RANGE = (-0.09, 0.09)
TABLE_SURFACE_Z = 0.0
CUBE_HALF_SIZE = 0.016
CUBE_ON_TABLE_Z = TABLE_SURFACE_Z + CUBE_HALF_SIZE

ABOVE_HEIGHT = 0.06
GRASP_HEIGHT = 0.003
LIFT_HEIGHT = 0.10
GRIPPER_OPEN = 0.6
GRIPPER_CLOSED = 0.0

FPS = 15
PHYSICS_DT = 0.002
STEPS_PER_FRAME = int((1.0 / FPS) / PHYSICS_DT)

CUBE_NAMES = ["red_cube", "blue_cube", "green_cube"]
CUBE_COLORS = {"red_cube": "red", "blue_cube": "blue", "green_cube": "green"}


def ik_solve_kinematic(model, data, ee_id, target, start_joints, max_iter=500):
    """Find arm joint config for target position using kinematic IK.

    Uses mj_forward (no physics). Returns (joints_5, error).
    """
    save_q = data.qpos.copy()
    data.qpos[ARM_QPOS_START:ARM_QPOS_START + 5] = start_joints.copy()
    target = np.array(target, dtype=np.float64)
    best_j = start_joints.copy()
    best_e = float("inf")

    for _ in range(max_iter):
        mujoco.mj_forward(model, data)
        err = target - data.xpos[ee_id]
        en = np.linalg.norm(err)
        if en < best_e:
            best_e = en
            best_j = data.qpos[ARM_QPOS_START:ARM_QPOS_START + 5].copy()
        if en < 0.002:
            break

        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jac(model, data, jacp, jacr, data.xpos[ee_id], ee_id)
        J = jacp[:, ARM_DOF_START:ARM_DOF_START + 5]
        dq = J.T @ np.linalg.solve(J @ J.T + 0.005 * np.eye(3), err)
        for i in range(5):
            data.qpos[ARM_QPOS_START + i] += dq[i] * 0.2
            lo, hi = model.actuator_ctrlrange[IDX_ARM_START + i]
            data.qpos[ARM_QPOS_START + i] = np.clip(
                data.qpos[ARM_QPOS_START + i], lo, hi)

    data.qpos[:] = save_q
    mujoco.mj_forward(model, data)
    return best_j, best_e


def interpolate_smooth(start, end, num_steps):
    """Cosine-eased interpolation."""
    result = []
    for i in range(num_steps):
        t = (i + 1) / num_steps
        t = 0.5 * (1 - np.cos(t * np.pi))
        result.append(start + t * (end - start))
    return result


def plan_trajectory(model, data, ee_id, cube_pos):
    """Plan pick-and-lift trajectory. Returns waypoints or None."""
    above = cube_pos + np.array([0, 0, ABOVE_HEIGHT])
    grasp = cube_pos + np.array([0, 0, GRASP_HEIGHT])
    lift = cube_pos + np.array([0, 0, LIFT_HEIGHT])

    j_above, e1 = ik_solve_kinematic(model, data, ee_id, above, HOME_ARM[:5])
    if e1 > 0.01:
        return None
    j_grasp, e2 = ik_solve_kinematic(model, data, ee_id, grasp, j_above)
    if e2 > 0.01:
        return None
    j_lift, e3 = ik_solve_kinematic(model, data, ee_id, lift, j_grasp)
    if e3 > 0.01:
        return None

    waypoints = []

    # Phase 1: Home → above (gripper open) - 25 frames
    for q in interpolate_smooth(HOME_ARM[:5], j_above, 25):
        waypoints.append(("move", np.concatenate([q, [GRIPPER_OPEN]])))

    # Phase 2: Descend to grasp (gripper open) - 20 frames
    for q in interpolate_smooth(j_above, j_grasp, 20):
        waypoints.append(("move", np.concatenate([q, [GRIPPER_OPEN]])))

    # Phase 3: Close gripper (hold position) - 10 frames
    for i in range(10):
        t = (i + 1) / 10
        jaw = GRIPPER_OPEN * (1 - t)
        waypoints.append(("move", np.concatenate([j_grasp, [jaw]])))

    # Phase 4: Lift with cube attached - 20 frames
    for q in interpolate_smooth(j_grasp, j_lift, 20):
        waypoints.append(("lift", np.concatenate([q, [GRIPPER_CLOSED]])))

    # Phase 5: Hold at top - 10 frames
    for _ in range(10):
        waypoints.append(("lift", np.concatenate([j_lift, [GRIPPER_CLOSED]])))

    return waypoints


def run_episode(model, data, ee_id, renderer, cube_name, rng):
    """Run one episode kinematically. Returns frames list or None."""
    # Reset
    mujoco.mj_resetData(model, data)
    data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = HOME_ARM.copy()

    # Place target cube on table
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cube_name)
    cube_jnt = model.body_jntadr[cube_bid]
    cube_qadr = model.jnt_qposadr[cube_jnt]

    cx = rng.uniform(*CUBE_X_RANGE)
    cy = rng.uniform(*CUBE_Y_RANGE)
    data.qpos[cube_qadr:cube_qadr + 3] = [cx, cy, CUBE_ON_TABLE_Z + 0.005]
    data.qpos[cube_qadr + 3:cube_qadr + 7] = [1, 0, 0, 0]

    # Hide other cubes
    for name in CUBE_NAMES:
        if name == cube_name:
            continue
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        qadr = model.jnt_qposadr[model.body_jntadr[bid]]
        data.qpos[qadr:qadr + 3] = [10, 10, 10]
        data.qpos[qadr + 3:qadr + 7] = [1, 0, 0, 0]

    # Settle cube onto table with physics (arm locked at home)
    for _ in range(300):
        data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = HOME_ARM
        data.ctrl[IDX_ARM_START:IDX_ARM_START + 6] = HOME_ARM
        data.qvel[ARM_DOF_START:ARM_DOF_START + 6] = 0
        mujoco.mj_step(model, data)

    cube_pos = data.xpos[cube_bid].copy()

    # Plan trajectory
    waypoints = plan_trajectory(model, data, ee_id, cube_pos)
    if waypoints is None:
        return None

    # Execute kinematically and record
    frames = []
    for phase, action in waypoints:
        # Set arm joints directly
        data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = action
        data.qvel[ARM_DOF_START:ARM_DOF_START + 6] = 0

        # During lift phase, attach cube to gripper
        if phase == "lift":
            mujoco.mj_forward(model, data)
            ee_pos = data.xpos[ee_id].copy()
            data.qpos[cube_qadr:cube_qadr + 3] = ee_pos - [0, 0, 0.02]
            data.qpos[cube_qadr + 3:cube_qadr + 7] = [1, 0, 0, 0]
            cube_dofadr = model.jnt_dofadr[cube_jnt]
            data.qvel[cube_dofadr:cube_dofadr + 6] = 0

        mujoco.mj_forward(model, data)

        # Render cameras
        renderer.update_scene(data, camera="top")
        top_img = renderer.render().copy()
        renderer.update_scene(data, camera="wrist")
        wrist_img = renderer.render().copy()

        # Get arm state
        state = np.zeros(6, dtype=np.float32)
        for i, jname in enumerate(ARM_JOINT_NAMES):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                state[i] = data.qpos[model.jnt_qposadr[jid]]

        frames.append({
            "top_image": top_img,
            "wrist_image": wrist_img,
            "state": state,
            "action": action.astype(np.float32),
        })

    return frames


class DatasetWriter:
    """Writes episodes in LeRobot v2 dataset format."""

    def __init__(self, output_dir, fps=15):
        self.output_dir = output_dir
        self.fps = fps
        self.episodes = []
        self.tasks = []
        self.all_states = []
        self.all_actions = []
        self.global_frame_idx = 0

        os.makedirs(os.path.join(output_dir, "meta"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "data", "chunk-000"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "videos", "chunk-000",
                                 "observation.images.top"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "videos", "chunk-000",
                                 "observation.images.wrist"), exist_ok=True)

    def save_episode(self, episode_idx, frames, task_description):
        import pyarrow as pa
        import pyarrow.parquet as pq

        num_frames = len(frames)

        task_idx = None
        for i, t in enumerate(self.tasks):
            if t["task"] == task_description:
                task_idx = i
                break
        if task_idx is None:
            task_idx = len(self.tasks)
            self.tasks.append({"task_index": task_idx, "task": task_description})

        for f in frames:
            self.all_states.append(f["state"])
            self.all_actions.append(f["action"])

        top_path = f"videos/chunk-000/observation.images.top/episode_{episode_idx:06d}.mp4"
        wrist_path = f"videos/chunk-000/observation.images.wrist/episode_{episode_idx:06d}.mp4"

        timestamps = [i / self.fps for i in range(num_frames)]
        global_indices = list(range(self.global_frame_idx,
                                    self.global_frame_idx + num_frames))

        table = pa.table({
            "timestamp": pa.array(timestamps, type=pa.float64()),
            "frame_index": pa.array(list(range(num_frames)), type=pa.int64()),
            "episode_index": pa.array([episode_idx] * num_frames, type=pa.int64()),
            "index": pa.array(global_indices, type=pa.int64()),
            "task_index": pa.array([task_idx] * num_frames, type=pa.int64()),
            "observation.state": pa.array(
                [f["state"].tolist() for f in frames],
                type=pa.list_(pa.float32())),
            "action": pa.array(
                [f["action"].tolist() for f in frames],
                type=pa.list_(pa.float32())),
            "observation.images.top": pa.array(
                [{"path": top_path, "timestamp": t} for t in timestamps],
                type=pa.struct([
                    pa.field("path", pa.string()),
                    pa.field("timestamp", pa.float64()),
                ])),
            "observation.images.wrist": pa.array(
                [{"path": wrist_path, "timestamp": t} for t in timestamps],
                type=pa.struct([
                    pa.field("path", pa.string()),
                    pa.field("timestamp", pa.float64()),
                ])),
        })

        pq.write_table(table, os.path.join(
            self.output_dir, "data", "chunk-000",
            f"episode_{episode_idx:06d}.parquet"))

        self._save_video([f["top_image"] for f in frames],
                         os.path.join(self.output_dir, top_path))
        self._save_video([f["wrist_image"] for f in frames],
                         os.path.join(self.output_dir, wrist_path))

        self.episodes.append({
            "episode_index": episode_idx,
            "tasks": [task_description],
            "length": num_frames,
        })
        self.global_frame_idx += num_frames

    def _save_video(self, images, path):
        import av
        container = av.open(path, mode="w")
        stream = container.add_stream("libx264", rate=self.fps)
        stream.width = images[0].shape[1]
        stream.height = images[0].shape[0]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "23", "preset": "fast"}
        for img in images:
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()

    def finalize(self):
        total_frames = sum(e["length"] for e in self.episodes)
        num_episodes = len(self.episodes)

        info = {
            "codebase_version": "v2.0",
            "robot_type": "lekiwi",
            "total_episodes": num_episodes,
            "total_frames": total_frames,
            "fps": self.fps,
            "splits": {"train": f"0:{num_episodes}"},
            "data_path": "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {
                "observation.images.top": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "names": ["height", "width", "channels"],
                    "video_info": {
                        "video.fps": self.fps,
                        "video.codec": "h264",
                        "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False,
                        "has_audio": False,
                    },
                },
                "observation.images.wrist": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "names": ["height", "width", "channels"],
                    "video_info": {
                        "video.fps": self.fps,
                        "video.codec": "h264",
                        "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False,
                        "has_audio": False,
                    },
                },
                "observation.state": {
                    "dtype": "float32",
                    "shape": [6],
                    "names": {
                        "motors": ["Rotation", "Pitch", "Elbow",
                                   "Wrist_Pitch", "Wrist_Roll", "Jaw"],
                    },
                },
                "action": {
                    "dtype": "float32",
                    "shape": [6],
                    "names": {
                        "motors": ["Rotation", "Pitch", "Elbow",
                                   "Wrist_Pitch", "Wrist_Roll", "Jaw"],
                    },
                },
                "timestamp": {"dtype": "float64", "shape": [1], "names": None},
                "frame_index": {"dtype": "int64", "shape": [1], "names": None},
                "episode_index": {"dtype": "int64", "shape": [1], "names": None},
                "index": {"dtype": "int64", "shape": [1], "names": None},
                "task_index": {"dtype": "int64", "shape": [1], "names": None},
            },
        }
        with open(os.path.join(self.output_dir, "meta", "info.json"), "w") as f:
            json.dump(info, f, indent=2)

        with open(os.path.join(self.output_dir, "meta", "episodes.jsonl"), "w") as f:
            for ep in self.episodes:
                f.write(json.dumps(ep) + "\n")

        with open(os.path.join(self.output_dir, "meta", "tasks.jsonl"), "w") as f:
            for task in self.tasks:
                f.write(json.dumps(task) + "\n")

        states = np.array(self.all_states)
        actions = np.array(self.all_actions)
        stats = {
            "observation.state": {
                "mean": states.mean(axis=0).tolist(),
                "std": states.std(axis=0).tolist(),
                "min": states.min(axis=0).tolist(),
                "max": states.max(axis=0).tolist(),
            },
            "action": {
                "mean": actions.mean(axis=0).tolist(),
                "std": actions.std(axis=0).tolist(),
                "min": actions.min(axis=0).tolist(),
                "max": actions.max(axis=0).tolist(),
            },
        }
        with open(os.path.join(self.output_dir, "meta", "stats.json"), "w") as f:
            json.dump(stats, f, indent=2)

        print(f"Dataset finalized: {num_episodes} episodes, {total_frames} frames")


def main():
    parser = argparse.ArgumentParser(description="Collect pick-and-lift demonstrations")
    parser.add_argument("--num-episodes", type=int, default=200)
    parser.add_argument("--output-dir", type=str,
                        default=os.path.join(_SCRIPT_DIR, "dataset"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading model from {SCENE_XML}")
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)

    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
    renderer = mujoco.Renderer(model, height=480, width=640)
    writer = DatasetWriter(args.output_dir, fps=FPS)
    rng = np.random.default_rng(args.seed)

    print(f"Generating {args.num_episodes} episodes...")
    start_time = time.time()
    success_count = 0
    next_ep_idx = 0
    attempt = 0
    max_attempts = args.num_episodes * 3

    while success_count < args.num_episodes and attempt < max_attempts:
        attempt += 1
        cube_name = CUBE_NAMES[success_count % len(CUBE_NAMES)]
        task = f"pick up the {CUBE_COLORS[cube_name]} cube"

        frames = run_episode(model, data, ee_id, renderer, cube_name, rng)
        if frames is None:
            continue

        writer.save_episode(next_ep_idx, frames, task)
        next_ep_idx += 1
        success_count += 1

        elapsed = time.time() - start_time
        eps = success_count / elapsed if elapsed > 0 else 0
        if success_count % 10 == 0 or success_count == 1:
            print(f"  Episode {next_ep_idx - 1}: {len(frames)} frames, "
                  f"cube={CUBE_COLORS[cube_name]}, "
                  f"[{success_count}/{args.num_episodes}, {eps:.1f} ep/s]")

    writer.finalize()
    total_time = time.time() - start_time
    print(f"\nDone! {success_count} episodes in {total_time:.1f}s "
          f"({attempt} attempts, {attempt - success_count} failures)")
    print(f"Dataset saved to {args.output_dir}")


if __name__ == "__main__":
    main()
