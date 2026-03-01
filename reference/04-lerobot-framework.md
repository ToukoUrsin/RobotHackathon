# LeRobot Software Framework

**Repo:** [github.com/huggingface/lerobot](https://github.com/huggingface/lerobot) | **Docs:** [huggingface.co/docs/lerobot](https://huggingface.co/docs/lerobot)

## What LeRobot Provides Out of the Box

| Feature | Description |
|---------|-------------|
| **Teleoperation** | Real-time leader-to-follower control at configurable FPS |
| **Data Recording** | Synchronized recording of joint positions + camera images + timestamps |
| **Dataset Format** | LeRobotDataset v2 -- Parquet + MP4 video, HuggingFace Hub compatible |
| **Policy Training** | ACT, Diffusion Policy, TDMPC, VQ-BeT, Pi0 -- all state-of-the-art |
| **Replay** | Replay recorded episodes on physical robot for verification |
| **Evaluation** | Run trained policies on real robot or in simulation |
| **Visualization** | Browser-based dataset viewer, Rerun.io 3D viz, WandB training curves |
| **Hub Integration** | Upload/download datasets and models from HuggingFace Hub |
| **Simulation** | ALOHA sim, PushT, xArm environments (MuJoCo/Gymnasium) |
| **Calibration** | Built-in servo calibration routines for cross-robot compatibility |
| **Multi-robot Support** | SO-100, SO-101, Koch, ALOHA, Moss, xArm, Stretch, LeKiwi |

## Supported Robot Platforms

| Robot | Type | Servo Type | Notes |
|-------|------|-----------|-------|
| **SO-100 / SO-101** | Single arm | Feetech STS3215 | Lowest cost, most popular |
| **Koch v1.1** | Single arm | Dynamixel XL330/XL430 | Higher precision |
| **ALOHA** | Bimanual (2 arms) | Dynamixel | From Google/Stanford |
| **LeKiwi** | Mobile manipulator | Feetech STS3215 | Mobile base + arm |
| **Moss v1** | Single arm | Feetech | Community design |
| **xArm** | Single arm | Proprietary | Commercial arm |
| **Stretch** | Mobile manipulator | - | Hello Robot |

## Codebase Structure

```
lerobot/
  src/lerobot/
    common/
      datasets/          # LeRobotDataset class, video utils, transforms
      policies/          # All policy implementations (ACT, Diffusion, etc.)
      robot_devices/     # Motor drivers (Feetech, Dynamixel), camera drivers
      envs/              # Simulation environment wrappers
    scripts/
      train.py           # Training entry point
      eval.py            # Evaluation entry point
      control_robot.py   # Teleoperation, recording, replay
      visualize_dataset.py
    robots/
      lekiwi/            # LeKiwi-specific host/client code
    configs/             # Robot & policy configs (dataclass-based)
  examples/
    lekiwi/              # LeKiwi API examples (teleoperate, record, replay, evaluate)
```

## Installation

```bash
# Clone
git clone https://github.com/huggingface/lerobot.git
cd lerobot

# For SO-101 arms
pip install -e ".[feetech]"

# For LeKiwi (includes ZeroMQ)
pip install -e ".[lekiwi]"

# For simulation environments
pip install -e ".[aloha,pusht,xarm]"

# Everything
pip install -e ".[dev]"
```

## New in v0.4

| Feature | Details |
|---------|---------|
| **LeRobotDataset v3.0** | Chunked episode format, streaming, handles massive datasets (OXE, Droid) |
| **Pi0.5 integration** | Upgraded Pi0 with better cross-environment generalization |
| **GR00T N1.5** | NVIDIA's cross-embodiment VLA model, integrated via collaboration |
| **SmolVLA** | Compact VLA (450M params) trained on LeRobot community data |
| **X-VLA** | Cross-embodiment VLA with 300x fewer trainable params than Pi0 |
| **SAC (Soft Actor-Critic)** | Reinforcement learning policy |
| **Plugin system** | `pip install` any robot, camera, or teleoperator as a plugin |
| **LIBERO benchmark** | 130+ task VLA evaluation benchmark |

> **PyTorch Note:** LeRobot currently only supports PyTorch **below 2.8**. Recommended: `torch==2.7.1`.

## Key Libraries

### LeRobot Ecosystem

| Package | Purpose |
|---------|---------|
| `lerobot` | Core framework -- data collection, training, evaluation |
| `feetech-servo-sdk` | STS3215 motor communication |
| `pyserial` | Serial port communication |
| `pyzmq` | ZeroMQ for LeKiwi wireless communication |
| `torch` / `torchvision` | ML framework |
| `huggingface_hub` | Model/dataset sharing |
| `wandb` | Experiment tracking |
| `rerun-sdk` | 3D visualization |
| `opencv-python` | Camera capture and image processing |
| `mujoco` / `gymnasium` | Simulation environments |
| `diffusers` | Diffusion Policy backbone |
| `transformers` | HuggingFace Transformers (for Pi0) |
| `safetensors` | Safe model serialization |
| `imageio` / `imageio-ffmpeg` | Video encoding for datasets |

### NVIDIA Jetson Libraries

| Library | Purpose |
|---------|---------|
| **jetson-inference** | High-level vision AI (detection, segmentation, pose) |
| **jetson-utils** | Camera capture, CUDA image processing |
| **jetson-containers** | Pre-built Docker containers for Jetson |
| **jetson-stats (jtop)** | System monitoring |
| **TensorRT** | Model optimization for inference |
| **DeepStream** | Multi-stream video AI pipelines |
| **VPI** | Hardware-accelerated computer vision |
| **Isaac ROS** | GPU-accelerated ROS 2 packages (SLAM, detection, segmentation, etc.) |
| **NanoLLM / NanoVLM** | Optimized LLM/VLM inference for Jetson |
| **Jetson.GPIO** | GPIO control (RPi.GPIO compatible) |
| **torch2trt** | PyTorch to TensorRT converter |

### Useful Third-Party Libraries

| Library | Purpose |
|---------|---------|
| **Ultralytics** | YOLOv8/v11 for object detection with TensorRT export |
| **MiDaS / Depth Anything** | Monocular depth estimation |
| **OpenPose / MediaPipe** | Human pose estimation |
| **Whisper** | Speech recognition (runs on Jetson) |
| **ROS 2 Humble/Iron** | Full robotics middleware |
| **Nav2** | ROS 2 navigation stack |
| **MoveIt 2** | Motion planning |
| **Foxglove** | Robotics visualization and debugging |
