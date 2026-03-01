# LeKiwi MuJoCo Simulation — Complete Guide

This document is the single source of truth for continuing the MuJoCo simulation work. It covers everything: how to run it, how it works internally, the VLA server, and the plan for data collection + training.

---

## 1. Quick Start

```bash
cd /home/touko/Work/RobotHackathon/sim

# Activate the Python 3.12 venv (system Python 3.14 has no mujoco wheels)
source /home/touko/Work/RobotHackathon/.venv/bin/activate

# Run the interactive simulation
python interactive_sim.py

# Run with SmolVLA autopilot connected to remote GPU
python interactive_sim.py --vla-server http://135.181.63.221:5000
```

The venv was created with `uv venv --python 3.12` and has: mujoco 3.5.0, gymnasium, pillow, opencv-python-headless, requests.

---

## 2. File Structure

```
sim/
├── interactive_sim.py              # Main simulation script (425 lines)
├── frames/                         # Saved camera frames (PageDown to capture)
├── SIM_GUIDE.md                    # This file
├── lekiwi/                         # Ekumen's LeKiwi MuJoCo model (cloned repo)
│   └── packages/lekiwi_sim/lekiwi_sim/assets/
│       ├── scene.xml               # Top-level scene (robot + 3 cubes + ground)
│       ├── lekiwi/
│       │   ├── lekiwi.xml          # LeKiwi robot (base + arm + cameras)
│       │   └── meshes/             # STL files for base, wheels, battery, etc.
│       └── so_arm100/
│           ├── so_arm100.xml       # SO-100 arm definition (6 joints)
│           └── assets/             # STL files for arm links
└── SO-ARM100/                      # Alternative SO-101 model (not used currently)
    └── Simulation/SO101/
        └── so101_new_calib.xml
```

---

## 3. Interactive Controls

All keys were chosen to avoid MuJoCo viewer conflicts (letters/numbers/F-keys are all taken by the viewer).

### Arm
| Key | Action |
|-----|--------|
| `[` / `]` | Select joint (cycles through 6 joints) |
| Up / Down | Move selected joint +/- |
| `-` / `=` | Gripper close / open |

### Mobile Base
| Key | Action |
|-----|--------|
| Left / Right | Strafe |
| `,` / `.` | Forward / Backward |
| `;` / `'` | Rotate left / right |

### VLA Autopilot
| Key | Action |
|-----|--------|
| Enter | Toggle SmolVLA autopilot on/off |
| Page Up | Cycle task prompt |
| Page Down | Save camera frames to disk |

### Other
| Key | Action |
|-----|--------|
| Backspace | Reset to home position |
| Esc | Quit |

**Important:** Click the MuJoCo viewer window first to capture keyboard input. Any manual arm/base key automatically disables VLA autopilot.

---

## 4. Robot Model Details

### Scene (`scene.xml`)
- Ground plane with checker texture
- 3 colored cubes (red, green, blue) at `pos="0.3, {-0.15, 0, 0.15}, 0.08"`
- Each cube: 32mm box, 20g, free joint (can be pushed/picked)

### LeKiwi (`lekiwi.xml`)
- **3 omniwheels** with velocity actuators (`ctrlrange="-3.14 3.14"`)
  - Anisotropic friction capsule collisions simulate omni-wheel sliding
  - Contact pairs with `condim=3` and low lateral friction (0.05)
- **SO-100 arm** attached at `pos="0.022 0 0"` on the second base plate layer
- **Front camera:** on mast, 640x480, fovy=70, name="front"
- **Wrist camera:** on gripper wrist mount, 480x640, fovy=90, name="wrist"

### SO-100 Arm (`so_arm100.xml`)
6 joints, all position-controlled (kp=50, forcerange=-3.5 to 3.5):

| Index | Joint Name | Axis | Range (rad) |
|-------|-----------|------|-------------|
| 0 | Rotation | Y | -1.92 to 1.92 |
| 1 | Pitch | X | -1.747 to 1.747 |
| 2 | Elbow | X | -1.657 to 1.657 |
| 3 | Wrist_Pitch | X | -1.66 to 1.66 |
| 4 | Wrist_Roll | Y | -2.79 to 2.79 |
| 5 | Jaw (gripper) | Z | 0 to 0.6 |

**Home position:** `[0, 0, 0, 1.57, -1.57, 0]` (arm pointing straight up with wrist bent)

### Actuator Indexing in `data.ctrl`
```
Index 0: base_left_wheel   (velocity)
Index 1: base_right_wheel  (velocity)
Index 2: base_back_wheel   (velocity)
Index 3: Rotation           (position)
Index 4: Pitch              (position)
Index 5: Elbow              (position)
Index 6: Wrist_Pitch        (position)
Index 7: Wrist_Roll         (position)
Index 8: Jaw                (position)
```

### Key Bodies for IK
- **End-effector:** `"Fixed_Jaw"` (the static jaw of the gripper)
- **Moving jaw:** `"Moving_Jaw"` (opens/closes via Jaw joint)
- **Wrist camera:** `"wrist_camera_link"` (mounted on Fixed_Jaw body)

---

## 5. Simulation Architecture

### Physics Loop
- Physics timestep: 0.002s (MuJoCo default)
- Render rate: 15 fps
- Steps per frame: ~33 physics steps batched between renders
- This batching is critical — rendering every physics step (500fps) causes the viewer to freeze

### Omni-Base Mixing Matrix
```python
OMNI_MIX = np.array([
    [-1.0, -1.0,  1.0],   # left wheel
    [-1.0,  1.0,  1.0],   # right wheel
    [ 1.0,  0.0,  1.0],   # back wheel
]) * WHEEL_VEL  # WHEEL_VEL = 1.5
```
Input: `[forward, strafe, rotate]` → Output: `[left_vel, right_vel, back_vel]`

Base movement uses impulse mode: key press sets velocity for 50 steps, then stops.

### Camera Rendering
```python
renderer = mujoco.Renderer(self.model, height=480, width=640)
renderer.update_scene(self.data, camera="front")  # or "wrist"
image = renderer.render()  # returns numpy array (H, W, 3) uint8
```

---

## 6. SmolVLA Server (Remote GPU)

### Server Details
- **IP:** 135.181.63.221
- **Provider:** Verda cloud
- **GPU:** NVIDIA V100 (16GB)
- **OS:** Ubuntu 24.04 with CUDA 12.6
- **Cost:** ~$0.14/hour (turn off when not using!)
- **SSH:** `ssh root@135.181.63.221`

### Server Script Location
`root@135.181.63.221:/root/smolvla_server.py`

### How It Works
1. Flask server on port 5000
2. Loads `lerobot/smolvla_base` model (450M params) on startup
3. Accepts POST to `/predict` with JSON: `{"images": {"front": base64_jpeg, "wrist": base64_jpeg}, "state": [6 floats], "task": "pick up the red cube"}`
4. Maps `front` → `observation.images.camera1`, `wrist` → `observation.images.camera2`, provides black `camera3`
5. Uses `prepare_observation_for_inference()` directly (NOT `build_inference_frame` which has incompatible ds_features format — this was a critical bug fix)
6. Returns `{"action": [[6 floats]]}` (joint position targets)

### Starting the Server
```bash
ssh root@135.181.63.221
cd /root
# If not running:
nohup python smolvla_server.py > smolvla.log 2>&1 &
# Check health:
curl http://135.181.63.221:5000/health
```

### Why SmolVLA Does Random Stuff
SmolVLA was trained on real-world images, not simulation. The sim visuals look nothing like real robot camera feeds, so the model outputs essentially random actions. To make it useful, you need to either:
1. Fine-tune SmolVLA on sim data (expensive, slow)
2. Train ACT from scratch on sim data (recommended — faster, proven to work)

---

## 7. Data Collection Plan

### Strategy: Scripted IK-Based Collection

The fastest path to useful training data is **scripted data collection** using inverse kinematics to generate expert demonstrations automatically. No human teleoperation needed.

### Task: Pick Up Cube

#### Step-by-step script logic:
1. **Randomize:** Place cube at random position within arm reach
2. **Approach:** Move end-effector above cube (IK to pre-grasp pose)
3. **Descend:** Lower to grasp height
4. **Close gripper:** Set Jaw joint to 0 (closed)
5. **Lift:** Raise arm with cube
6. **Record:** Save joint positions + camera images at each step

#### MuJoCo Jacobian IK
```python
# Get Jacobian for end-effector body
jacp = np.zeros((3, model.nv))  # position Jacobian
jacr = np.zeros((3, model.nv))  # rotation Jacobian
body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
mujoco.mj_jac(model, data, jacp, jacr, data.xpos[body_id], body_id)

# Compute joint velocities to reach target
dx = target_pos - data.xpos[body_id]  # position error
# Use only arm joint columns (indices 6-11 in qvel, since free joint takes 0-5)
J_arm = jacp[:, 6:12]  # 3x6 Jacobian for arm joints
dq = np.linalg.pinv(J_arm) @ dx  # pseudoinverse IK

# Apply as position targets
arm_targets += dq * step_size
```

**Important:** The base has a free joint (6 DOF in qvel: 3 translation + 3 rotation), so arm joint velocities start at index 6 in the full Jacobian. The 3 wheel joints come next, then 6 arm joints. You need to figure out the exact column mapping by checking `model.jnt_qposadr` and `model.jnt_dofadr`.

### Alternative: Use Existing Datasets

Found on HuggingFace:
- **`jadechoghari/svla_so101-sim_task4_v3_multiple_3`** — 819 episodes, biggest sim dataset for SO-101. Uses MuJoCo.
- **`agvdndor/so100-simulation`** — 6 episodes only (too small)
- **`lerobot/svla_so100_pickplace`** — Real robot, 50 episodes
- **`lerobot/svla_so100_triple_buffer`** — Real robot, 73 episodes

The jadechoghari dataset is most promising but may have different scene setup. Check compatibility with our scene.

### LeRobot Dataset Format

Episodes are stored as:
```
observation.images.front: (H, W, 3) uint8 per timestep
observation.images.wrist: (H, W, 3) uint8 per timestep
observation.state: (6,) float32 — joint positions
action: (6,) float32 — target joint positions
```

Use LeRobot's `LeRobotDataset` class to create/save datasets in the right format. See `lerobot/common/datasets/` for the API.

### Data Collection Script Outline

```python
"""Scripted data collection — generates pick-and-place episodes."""
import mujoco
import numpy as np

# Load model and data (same as interactive_sim.py)
model = mujoco.MjModel.from_xml_path(SCENE_XML)
data = mujoco.MjData(model)

# Create renderers for cameras
front_renderer = mujoco.Renderer(model, height=480, width=640)
wrist_renderer = mujoco.Renderer(model, height=480, width=640)

for episode in range(NUM_EPISODES):
    # 1. Reset sim
    mujoco.mj_resetData(model, data)

    # 2. Randomize cube position
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
    # Set qpos for cube's free joint (7 values: x,y,z, quat w,x,y,z)
    cube_qpos_adr = model.jnt_qposadr[model.body_jntadr[cube_body_id]]
    data.qpos[cube_qpos_adr:cube_qpos_adr+3] = random_position_in_reach()

    # 3. Settle
    for _ in range(200):
        mujoco.mj_step(model, data)

    # 4. Execute scripted trajectory
    episode_data = []
    for waypoint in compute_pick_trajectory(cube_pos):
        # Set arm targets
        data.ctrl[3:9] = waypoint

        # Step physics
        for _ in range(steps_per_action):
            mujoco.mj_step(model, data)

        # Record
        front_renderer.update_scene(data, camera="front")
        wrist_renderer.update_scene(data, camera="wrist")
        episode_data.append({
            "front_image": front_renderer.render().copy(),
            "wrist_image": wrist_renderer.render().copy(),
            "state": get_arm_state(model, data),
            "action": waypoint.copy(),
        })

    # 5. Save episode
    save_episode(episode_data)  # → LeRobot format
```

### Target Numbers
- **150-300 episodes** for a good ACT policy
- **Spatial diversity is critical:** randomize cube position across the full reachable area
- Each episode ~50-100 timesteps (approach + grasp + lift)
- Recording at 15 Hz matches the sim render rate

---

## 8. Training Plan

### ACT on V100

Once you have ~150+ episodes:

```bash
# On the V100 server (135.181.63.221)
pip install lerobot

python lerobot/scripts/train.py \
  --policy.type=act \
  --dataset.repo_id=${HF_USER}/lekiwi_sim_pick \
  --output_dir=outputs/act_sim \
  --training.num_steps=80000 \
  --training.batch_size=8 \
  --wandb.enable=true
```

- ~80K steps should be enough for sim data (more consistent than real-world)
- V100 16GB can handle batch_size=8 comfortably
- Training takes ~1-2 hours on V100

### Evaluation Loop
After training, load the ACT checkpoint back into the sim:
1. Load trained ACT model
2. Feed it camera images + joint state from sim
3. It outputs action chunks (multiple future joint targets)
4. Apply actions to sim, measure success rate
5. Target: >80% pick success before moving to real robot

---

## 9. Known Issues & Fixes

| Issue | Cause | Fix |
|-------|-------|-----|
| `No matching distribution for mujoco` | Python 3.14 too new | Use Python 3.12 venv: `uv venv --python 3.12` |
| Viewer shows "not responding" | Rendering every physics step (500fps) | Batch physics steps, render at 15fps |
| Arm disappears / see insides | MuJoCo viewer key conflicts (1-6, Q, W, E, T) | All controls use non-conflicting keys |
| F1 opens help menu | MuJoCo viewer captures F-keys | VLA toggle → Enter, task cycle → PageUp |
| `pkill` kills newly launched process | `pkill -f "sim"; python sim.py` in one command | Run kill and launch separately |
| SmolVLA `KeyError: 'names'` | `build_inference_frame` expects `ds_features` with `"names"` field | Use `prepare_observation_for_inference` directly |
| SmolVLA does random actions | Trained on real-world images, not sim | Expected — need to train ACT on sim data instead |

---

## 10. Next Steps (Priority Order)

1. **Write the data collection script** — Implement Jacobian IK + scripted pick trajectories. Start with the red cube. This is the critical blocking task.

2. **Generate 150+ episodes** — Run the script headless (no viewer needed for data collection). Save in LeRobot format.

3. **Upload dataset to HuggingFace** — Makes it accessible from the V100 for training.

4. **Train ACT on V100** — ~80K steps, ~1-2 hours. Evaluate in sim.

5. **Iterate** — If success rate < 80%, add more episodes with more spatial diversity.

6. **Optional: Sim-to-real transfer** — The sim-trained policy may partially transfer to the real robot, especially if you match camera angles and workspace dimensions.

---

## 11. Useful Commands

```bash
# Activate venv
source /home/touko/Work/RobotHackathon/.venv/bin/activate

# Run sim
python sim/interactive_sim.py

# Run sim with VLA
python sim/interactive_sim.py --vla-server http://135.181.63.221:5000

# SSH to GPU server
ssh root@135.181.63.221

# Check VLA server health
curl http://135.181.63.221:5000/health

# Check GPU server status
ssh root@135.181.63.221 nvidia-smi

# Install new packages in venv
pip install <package>
```

---

## 12. MuJoCo API Quick Reference

```python
import mujoco

# Load
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# Step
mujoco.mj_step(model, data)

# Get body position
body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
pos = data.xpos[body_id]  # (3,) world position

# Get joint position
jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "Rotation")
qpos = data.qpos[model.jnt_qposadr[jid]]

# Set actuator control
data.ctrl[3] = 1.0  # Rotation actuator target

# Jacobian
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))
mujoco.mj_jac(model, data, jacp, jacr, data.xpos[body_id], body_id)

# Render camera
renderer = mujoco.Renderer(model, height=480, width=640)
renderer.update_scene(data, camera="front")
img = renderer.render()  # (480, 640, 3) uint8

# Reset
mujoco.mj_resetData(model, data)
# Then set keyframe: mujoco.mj_resetDataKeyframe(model, data, key_id)

# Actuator control ranges
lo, hi = model.actuator_ctrlrange[actuator_index]
```
