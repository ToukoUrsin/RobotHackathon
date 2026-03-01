# Robot Hackathon Hardware & Software Reference

> Compiled for: Jetson Orin Nano + LeRobot SO-101 (Leader/Follower) + LeKiwi Mobile Robot

---

## Table of Contents

1. [NVIDIA Jetson Orin Nano Super Developer Kit](#1-nvidia-jetson-orin-nano-super-developer-kit)
2. [LeRobot SO-101 Robot Arm (Leader & Follower)](#2-lerobot-so-101-robot-arm-leader--follower)
3. [LeKiwi Mobile Robot](#3-lekiwi-mobile-robot)
4. [LeRobot Software Framework](#4-lerobot-software-framework)
5. [Supported ML Policies & Models](#5-supported-ml-policies--models)
6. [Training Infrastructure & Workflows](#6-training-infrastructure--workflows)
7. [Jetson Edge Deployment](#7-jetson-edge-deployment)
8. [Key Libraries & Packages](#8-key-libraries--packages)
9. [What You Can Build](#9-what-you-can-build)
10. [Quick Start Commands](#10-quick-start-commands)
11. [Tips & Common Pitfalls](#11-tips--common-pitfalls)

---

## 1. NVIDIA Jetson Orin Nano Super Developer Kit

**Price:** $249 USD | [Official Page](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/)

### Hardware Specs

| Spec | Orin Nano 8GB | Orin Nano Super |
|------|--------------|-----------------|
| **GPU** | NVIDIA Ampere, 1024 CUDA cores, 32 Tensor Cores | Same silicon, higher clocks |
| **CPU** | 6-core Arm Cortex-A78AE @ 1.5 GHz | 6-core Arm Cortex-A78AE @ **1.7 GHz** |
| **RAM** | 8 GB 128-bit LPDDR5 | 8 GB 128-bit LPDDR5 |
| **Memory Bandwidth** | 68 GB/s | **102 GB/s** |
| **AI Performance** | 40 TOPS (INT8) | **67 TOPS (INT8)** |
| **Power** | 7W - 15W | 7W - **25W** |
| **Dimensions** | 100mm x 79mm x 21mm | Same |

> Existing Orin Nano 8GB dev kits can be upgraded to Super via a JetPack software update.

### Carrier Board Connectivity

| Interface | Details |
|-----------|---------|
| **USB** | 4x USB 3.2 Gen 2 Type-A (10 Gbps) |
| **Display** | DisplayPort 1.4a (up to 4K@60Hz) |
| **Networking** | Gigabit Ethernet (RJ45) |
| **Wireless** | M.2 Key E slot for Wi-Fi/BT (Intel AX200/AX210 recommended) |
| **Storage** | microSD + M.2 Key M (NVMe SSD, PCIe Gen3 x4) |
| **Camera** | 2x MIPI CSI-2 (22-pin, up to 4 lanes each) |
| **Power** | USB-C (PD) or DC barrel jack (9V-20V) |
| **Fan** | 4-pin PWM fan header |

### 40-Pin GPIO Header (RPi-compatible layout)

| Interface | Details |
|-----------|---------|
| **GPIO** | Up to 12 configurable (3.3V logic) |
| **I2C** | 2x buses |
| **SPI** | 2x buses (each with CS0/CS1) |
| **UART** | 1x on header + additional on board |
| **PWM** | 2x channels |
| **I2S** | 1x audio interface |

### Software Stack (JetPack 6.x)

| Component | Version |
|-----------|---------|
| **OS** | Ubuntu 22.04 (L4T) |
| **CUDA** | 12.2+ |
| **cuDNN** | 8.9+ / 9.x |
| **TensorRT** | 10.x |
| **DeepStream** | 7.0+ |
| **VPI** | 3.x |
| **OpenCV** | Pre-built with CUDA |
| **Container Runtime** | NVIDIA Docker (NGC catalog) |

### Hardware Video Codec

| Codec | Decode | Encode |
|-------|--------|--------|
| H.265/HEVC | 4K@60 (10-bit), 8K@30 | 4K@30 |
| H.264/AVC | 4K@60 | 4K@60 |
| VP9 | 4K@60 | - |
| AV1 | 4K@60 | - |

### AI/ML Framework Support

| Framework | Notes |
|-----------|-------|
| **PyTorch** | Pre-built wheels from NVIDIA for Jetson |
| **TensorFlow** | TF 2.x with GPU, pre-built wheels |
| **TensorRT** | Best inference performance, converts ONNX/PyTorch |
| **ONNX Runtime** | TensorRT + CUDA execution providers |
| **Ultralytics YOLOv8/v11** | Native + TensorRT export |
| **HuggingFace Transformers** | Works with PyTorch backend |
| **llama.cpp / Ollama** | CUDA-accelerated LLM inference |
| **MLC LLM** | Optimized on-device LLM |

### Inference Benchmarks (Approximate, TensorRT optimized, Orin Nano 8GB)

| Model | Performance |
|-------|-------------|
| YOLOv8n (FP16, 640x640) | ~60-80 FPS |
| YOLOv8s (FP16, 640x640) | ~30-50 FPS |
| ResNet-50 (FP16) | ~300-400 FPS |
| SSD MobileNet V2 | ~300+ FPS |
| Llama 2 7B (4-bit quant) | ~5-15 tokens/sec |
| Phi-2 (2.7B) | ~15-25 tokens/sec |
| Whisper Small | Real-time capable |

> Orin Nano **Super** is roughly 1.5-1.7x faster across all benchmarks.

### Max Performance Mode

```bash
sudo nvpmodel -m 0        # Max performance mode
sudo jetson_clocks         # Lock clocks to maximum
```

---

## 2. LeRobot SO-101 Robot Arm (Leader & Follower)

**Docs:** [HuggingFace SO-101 Guide](https://huggingface.co/docs/lerobot/so101) | **Hardware repo:** [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)

### Overview

The SO-101 is an upgraded version of the SO-100 -- a low-cost, open-source 6-DOF robot arm designed by TheRobotStudio in collaboration with Hugging Face. The SO-101 has improved wiring, easier assembly (no gear removal needed), and uses updated motors for the leader arm.

### Arm Specs

| Spec | Detail |
|------|--------|
| **Degrees of Freedom** | 6 (5 revolute joints + 1 gripper) |
| **Joint Config** | Base rotation, Shoulder, Elbow, Wrist pitch, Wrist roll, Gripper |
| **Servos** | 6x Feetech STS3215 serial bus servos per arm |
| **Servo Resolution** | 4096 steps/revolution (12-bit) |
| **Communication** | TTL serial (half-duplex UART), daisy-chained |
| **Operating Voltage** | 12V (follower), 7.4V (leader) |
| **Stall Torque** | 30 kg-cm @ 12V / 16.5 kg-cm @ 7.4V |
| **Reach** | ~25-30 cm |
| **Payload** | ~100-300g at full extension |
| **Materials** | 3D printed (PLA/PETG) + metal gear servos |
| **Weight** | ~500-800g per arm (without mount) |

### SO-101 Leader Arm Motor Configuration

| Joint | Motor ID | Gear Ratio |
|-------|:--------:|:----------:|
| Base / Shoulder Pan | 1 | 1/191 |
| Shoulder Lift | 2 | 1/345 |
| Elbow Flex | 3 | 1/191 |
| Wrist Flex | 4 | 1/147 |
| Wrist Roll | 5 | 1/147 |
| Gripper | 6 | 1/147 |

**Follower arm:** All 6x STS3215 with 1/345 gearing.

### Leader vs Follower

| | Leader Arm | Follower Arm |
|---|-----------|-------------|
| **Purpose** | Human-operated input device | Actuated arm that performs tasks |
| **Servo Power** | Read-only (torque disabled/reduced) | Fully powered |
| **Voltage** | 7.4V (lighter for human manipulation) | 12V (full torque) |
| **Gear Ratios** | Mixed (easier to move by hand) | All 1/345 (max torque) |
| **Special Parts** | Handle + follower trigger instead of gripper claw | Standard gripper claw |

### Approximate Cost Per Arm

| Component | Cost |
|-----------|------|
| 6x STS3215 servos | ~$60-90 |
| Servo driver board | ~$10 |
| 3D printed parts | ~$5-15 |
| Hardware (screws) | ~$5-10 |
| Power supply | ~$10-15 |
| **Total per arm** | **~$100-130** |
| **Leader + Follower pair** | **~$200-260** |

### Where to Buy Kits

- [PartaBot](https://shop.wowrobo.com/products/so-arm100-diy-kit-assembled-version) (US)
- [Seeed Studio](https://wiki.seeedstudio.com/lerobot_so100m_new/) (International/China/Japan)
- Aliexpress, Akizuki Denshi, WowRobo (International/China)

---

## 3. LeKiwi Mobile Robot

**Docs:** [HuggingFace LeKiwi Guide](https://huggingface.co/docs/lerobot/en/lekiwi) | **Hardware repo:** [SIGRobotics-UIUC/LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi)

### Overview

LeKiwi is a low-cost, open-source omnidirectional mobile base with an SO-100/SO-101 arm mounted on top. It creates a full **mobile manipulator** -- a robot that can both drive around and pick things up.

### Hardware Specs

| Spec | Detail |
|------|--------|
| **Base Type** | 3-wheeled omnidirectional (holonomic) |
| **Wheel Motors** | 3x STS3215 servos (IDs 7, 8, 9) |
| **Arm** | SO-100/SO-101 follower arm (IDs 1-6) |
| **Compute** | Raspberry Pi (or any 5V PC with 2+ USB ports) |
| **Cameras** | USB webcams (connected to Pi) |
| **Communication** | ZeroMQ over Wi-Fi (Pi <-> Laptop) |
| **Power** | 12V 5A Li-ion battery (12V version) or 65W laptop power bank (5V version) |
| **Motor Control** | Single motor control board for arm + wheels (9 motors total) |
| **Versions** | Wired (direct USB, no Pi needed) and Wireless (Pi + SSH) |

### Teleoperation Controls

**Arm:** Physical leader arm (same as standalone SO-101 setup)
**Base:** Keyboard controls on laptop

| Key | Action |
|-----|--------|
| W | Move forward |
| A | Move left |
| S | Move backward |
| D | Move right |
| Z | Turn left |
| X | Turn right |
| R | Increase speed |
| F | Decrease speed |

### Speed Modes

| Mode | Linear Speed | Rotation Speed |
|------|-------------|----------------|
| Fast | 0.4 m/s | 90 deg/s |
| Medium | 0.25 m/s | 60 deg/s |
| Slow | 0.1 m/s | 30 deg/s |

### Architecture (Wireless Version)

```
Laptop (Leader Arm + Keyboard)
    |
    | ZeroMQ over Wi-Fi
    |    tcp://<pi-ip>:5555 (commands)
    |    tcp://<pi-ip>:5556 (video stream)
    v
Raspberry Pi (on LeKiwi)
    |
    +-- USB -> Motor Control Board -> 6 arm servos + 3 wheel servos
    +-- USB -> Camera(s)
```

---

## 4. LeRobot Software Framework

**Repo:** [github.com/huggingface/lerobot](https://github.com/huggingface/lerobot) | **Docs:** [huggingface.co/docs/lerobot](https://huggingface.co/docs/lerobot)

### What LeRobot Provides Out of the Box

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

### Supported Robot Platforms

| Robot | Type | Servo Type | Notes |
|-------|------|-----------|-------|
| **SO-100 / SO-101** | Single arm | Feetech STS3215 | Lowest cost, most popular |
| **Koch v1.1** | Single arm | Dynamixel XL330/XL430 | Higher precision |
| **ALOHA** | Bimanual (2 arms) | Dynamixel | From Google/Stanford |
| **LeKiwi** | Mobile manipulator | Feetech STS3215 | Mobile base + arm |
| **Moss v1** | Single arm | Feetech | Community design |
| **xArm** | Single arm | Proprietary | Commercial arm |
| **Stretch** | Mobile manipulator | - | Hello Robot |

### Codebase Structure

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

### Installation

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

---

## 5. Supported ML Policies & Models

### Policy Comparison Table

| Policy | Type | Best For | Demos Needed | Training Time (1x GPU) | Inference Speed |
|--------|------|----------|-------------|----------------------|-----------------|
| **ACT** | Imitation Learning | Fine manipulation, bimanual | 50-200 | 2-8 hours | Fast (~30 FPS) |
| **Diffusion Policy** | Imitation Learning | Multi-modal tasks, pushing | 50-200 | 4-12 hours | Medium (~10-15 FPS) |
| **VQ-BeT** | Imitation Learning | Discrete/structured actions | 50-200 | 4-10 hours | Fast |
| **TD-MPC / TD-MPC2** | Model-based RL | Tasks with reward signals | RL (less demos) | Varies | Medium |
| **Pi0** | VLA (Foundation) | Language-conditioned, few-shot | 10-50 (fine-tune) | 1-4 hours (fine-tune) | Slow (~2-5 FPS) |

### ACT (Action Chunking with Transformers)

**Paper:** "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (Zhao et al., RSS 2023)

- **Architecture:** Transformer encoder-decoder with CVAE (Conditional VAE)
- **Input:** Camera images (1+ views, ResNet18 backbone) + joint positions (proprioception)
- **Output:** Chunk of K future actions (typically K=100)
- **Key advantage:** Predicts action sequences, not single steps -- handles temporal correlations, produces smooth trajectories
- **Training:** L1 reconstruction loss + KL divergence, AdamW optimizer, LR ~1e-5
- **Recommended for:** Your SO-101 setup! Best balance of simplicity and performance for single-arm manipulation

### Diffusion Policy

**Paper:** "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion" (Chi et al., RSS 2023)

- **Architecture:** Conditional DDPM with 1D temporal UNet or Transformer backbone
- **Input:** Observation history (images + proprioception)
- **Output:** Denoised action trajectory
- **Key advantage:** Naturally handles multi-modal action distributions (multiple valid ways to solve a task)
- **Inference:** 10-100 DDIM denoising steps (can trade quality for speed)
- **Action horizon:** Predicts 16 steps, executes first 8

### VQ-BeT (Vector Quantized Behavior Transformer)

**Paper:** "Behavior Generation with Latent Actions" (Lee et al., ICML 2024)

- **Two-stage training:**
  1. VQ-VAE learns discrete action codebook from demonstrations
  2. GPT-style transformer predicts codebook indices from observations
- **Key advantage:** Discrete action tokens enable powerful autoregressive modeling

### TD-MPC / TD-MPC2

**Paper:** "TD-MPC2: Scalable, Robust World Models" (Hansen et al., ICLR 2024)

- **Architecture:** Learned world model + value function + MPPI planning
- **Type:** Model-based reinforcement learning
- **Key advantage:** Can learn from reward signals, sample efficient, supports multi-task
- **Inference:** Uses planning in learned latent space

### Pi0 (Physical Intelligence)

**Paper:** "pi0: A Vision-Language-Action Flow Model for General Robot Control" (2024)

- **Architecture:** PaliGemma VLM backbone + flow-matching action head
- **Key advantage:** Language conditioning ("pick up the red block"), foundation model pretraining enables few-shot transfer
- **Variants:** `pi0` (base), `pi0_fast` (optimized)
- **Fine-tuning:** Supports LoRA for parameter-efficient adaptation
- **Note:** Requires more GPU memory (24-48 GB for training, 8-16 GB for inference)

### Policy Selection Guide

| Your Task | Recommended Policy | Why |
|-----------|-------------------|-----|
| Pick and place with SO-101 | **ACT** | Simple, fast, works great with 50 demos |
| Tasks with multiple valid solutions | **Diffusion Policy** | Handles multi-modal actions |
| Mobile manipulation (LeKiwi) | **ACT** or **Diffusion** | Action chunking amortizes inference cost |
| Language-conditioned tasks | **Pi0** | VLM understands natural language instructions |
| RL with reward signal | **TD-MPC2** | Model-based RL, sample efficient |
| Edge deployment on Jetson | **ACT** | Lightweight, only runs inference every N steps |

---

## 6. Training Infrastructure & Workflows

### End-to-End Pipeline

```
1. Calibrate arms     -> lerobot-calibrate
2. Practice teleop    -> lerobot teleoperate / examples/lekiwi/teleoperate.py
3. Record demos       -> lerobot record / examples/lekiwi/record.py
4. Visualize data     -> lerobot visualize_dataset
5. Upload to Hub      -> huggingface-cli upload
6. Train policy       -> python lerobot/scripts/train.py
7. Evaluate           -> lerobot eval / examples/lekiwi/evaluate.py
```

### LeRobotDataset Format (v2)

```
dataset/
  meta/
    info.json              # Metadata: fps, shapes, features
    episodes.jsonl         # Episode-level metadata
    tasks.jsonl            # Task descriptions
    stats.json             # Per-feature statistics (mean, std, min, max)
  data/
    chunk-000/
      episode_000000.parquet   # Joint positions, actions, timestamps
  videos/
    chunk-000/
      observation.images.top/
        episode_000000.mp4     # Camera feeds as compressed video
```

- **Parquet** for tabular data (efficient columnar access)
- **MP4 video** for images (10-100x smaller than raw frames)
- **Statistics** pre-computed for normalization during training

### Training Commands

```bash
# Train ACT on your recorded dataset
python lerobot/scripts/train.py \
  --policy.type=act \
  --dataset.repo_id=<your-hf-user>/so101_pickplace \
  --output_dir=outputs/act_pickplace \
  --training.num_steps=100000 \
  --training.batch_size=8

# Train Diffusion Policy
python lerobot/scripts/train.py \
  --policy.type=diffusion \
  --dataset.repo_id=<your-hf-user>/so101_pickplace \
  --output_dir=outputs/diff_pickplace \
  --training.num_steps=200000 \
  --training.batch_size=64

# Fine-tune Pi0 (requires large GPU)
python lerobot/scripts/train.py \
  --policy.type=pi0 \
  --policy.pretrained_path=physical-intelligence/pi0 \
  --dataset.repo_id=<your-hf-user>/so101_pickplace \
  --training.num_steps=10000 \
  --training.batch_size=4

# Resume from checkpoint
python lerobot/scripts/train.py \
  --policy.path=outputs/act_pickplace/checkpoints/last/pretrained_model \
  --dataset.repo_id=<your-hf-user>/so101_pickplace \
  --training.num_steps=200000
```

### Training Hardware Requirements

| Policy | VRAM (Training) | VRAM (Inference) |
|--------|----------------|-----------------|
| ACT | 8-12 GB | 4-6 GB |
| Diffusion Policy | 10-16 GB | 4-8 GB |
| VQ-BeT | 10-16 GB | 4-8 GB |
| TD-MPC2 | 8-16 GB | 4-8 GB |
| Pi0 | 24-48 GB | 8-16 GB |

### Data Augmentation (Built-in)

```python
image_transforms = {
    "enable": True,
    "random_crop": {"enable": True, "scale": (0.9, 1.0)},
    "color_jitter": {"enable": True, "brightness": 0.2, "contrast": 0.2},
    "random_rotation": {"enable": True, "degrees": 5},
}
```

### Simulation Environments

| Environment | Task | Backend |
|------------|------|---------|
| **ALOHA Sim** | Peg insertion, cube transfer (bimanual) | MuJoCo |
| **PushT** | Push T-block to target pose (2D) | MuJoCo/Gymnasium |
| **xArm** | Lift, push tasks | MuJoCo |

PushT is the "hello world" benchmark -- fast to train, great for validating your setup.

---

## 7. Jetson Edge Deployment

### Running Policies on Jetson Orin Nano

The Jetson serves as the onboard brain for real-time inference:

```
Camera(s) -> USB/CSI -> Observation preprocessing
    |
    v
Policy Inference (PyTorch / TensorRT) -> Action prediction
    |
    v
Serial -> Motor Control Board -> SO-101 Servos + LeKiwi Wheels
```

### Expected Inference Performance on Jetson Orin Nano

| Policy | Orin Nano 8GB | Orin Nano Super |
|--------|--------------|-----------------|
| ACT | ~15-30 FPS | ~25-45 FPS |
| Diffusion Policy (DDIM 10 steps) | ~5-15 FPS | ~8-20 FPS |
| Pi0 | ~2-5 FPS | ~3-8 FPS |

> ACT with action chunking only needs inference every N steps (e.g., every 10 frames), giving plenty of time per forward pass.

### Optimization Techniques

1. **TensorRT conversion** (biggest speedup):
   ```bash
   # Export to ONNX
   torch.onnx.export(policy, sample_input, "policy.onnx")
   # Convert to TensorRT engine
   trtexec --onnx=policy.onnx --saveEngine=policy.engine --fp16
   ```

2. **FP16 inference:**
   ```python
   policy = policy.half().cuda()
   ```

3. **Reduced diffusion steps:** Use DDIM with 5-10 steps instead of 100

4. **Boot from NVMe SSD** for 5-10x faster model loading vs microSD

5. **Use `jetson-containers`** for pre-built ML environments:
   ```bash
   # Pre-built containers with PyTorch, TensorRT, etc.
   # github.com/dusty-nv/jetson-containers
   ```

### Jetson Monitoring

```bash
pip install jetson-stats
jtop  # Real-time GPU/CPU/memory/temp/power monitoring
```

---

## 8. Key Libraries & Packages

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

---

## 9. What You Can Build

### Manipulation Tasks (SO-101 Arm Only)

- **Pick and place** -- pick objects, place at target locations
- **Sorting** -- sort by color, shape, or size
- **Stacking** -- stack cups, blocks, etc.
- **Insertion** -- peg insertion, USB plugging
- **Pouring** -- controlled liquid transfer
- **Drawing/writing** -- hold a pen and draw
- **Food manipulation** -- arrange items on plates
- **Door/drawer opening** -- manipulate handles

### Mobile Manipulation (LeKiwi + Arm)

- **Fetch and deliver** -- navigate to object, pick up, deliver to location
- **Room tidying** -- pick up objects and put them away
- **Multi-station tasks** -- move between workstations performing different tasks
- **Exploration + manipulation** -- find object in environment, then manipulate it
- **Human following + handover** -- follow a person and hand them objects

### Advanced ML Projects

| Project | Approach |
|---------|----------|
| **Multi-task policy** | Train one ACT/Diffusion model on multiple task datasets |
| **Language-conditioned manipulation** | Fine-tune Pi0 to follow language instructions |
| **Sim-to-real transfer** | Train in ALOHA sim, fine-tune on real data |
| **Visual foundation model features** | Use DINOv2/CLIP features as observation input |
| **Object-centric manipulation** | Combine YOLOv8 detection + policy inference on Jetson |
| **Autonomous mobile manipulation** | End-to-end learned navigation + grasping |
| **VLM-guided task planning** | Use a local LLM on Jetson for high-level planning, LeRobot for execution |
| **Real-time feedback** | Use camera + Jetson for visual feedback during execution |

### Hackathon Project Ideas

1. **Smart Fetch Robot:** LeKiwi navigates to objects identified by a VLM, picks them up with SO-101, and delivers them on command
2. **Tabletop Organizer:** SO-101 sorts a messy desk using object detection + learned manipulation
3. **Language-Controlled Arm:** "Pick up the red cup" -> Pi0 fine-tuned on your workspace
4. **Mobile Barista:** LeKiwi moves cups between stations, SO-101 operates simple mechanisms
5. **Imitation Learning Demo:** Record 50 demos of a task, train ACT, show autonomous execution

---

## 10. Quick Start Commands

### Initial Setup

```bash
# Clone LeRobot
git clone https://github.com/huggingface/lerobot.git
cd lerobot

# Install for SO-101 + LeKiwi
pip install -e ".[lekiwi]"

# Login to HuggingFace
huggingface-cli login --token ${HUGGINGFACE_TOKEN} --add-to-git-credential
HF_USER=$(huggingface-cli whoami | head -n 1)
```

### SO-101 Standalone Arm

```bash
# Find USB ports
lerobot-find-port

# Setup motor IDs (do once per arm, one motor at a time)
lerobot-setup-motors --robot.type=so101_follower --robot.port=/dev/ttyACM0
lerobot-setup-motors --teleop.type=so101_leader --teleop.port=/dev/ttyACM1

# Calibrate
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower
lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=my_leader

# Teleoperate (test it works)
lerobot teleoperate --robot.type=so101

# Record dataset (50 episodes)
lerobot record --robot.type=so101 --repo-id ${HF_USER}/my_task --episodes 50

# Replay an episode
lerobot replay --robot.type=so101 --repo-id ${HF_USER}/my_task --episode 0

# Train ACT policy
python lerobot/scripts/train.py \
  --policy.type=act \
  --dataset.repo_id=${HF_USER}/my_task \
  --output_dir=outputs/act_my_task \
  --training.num_steps=100000

# Evaluate trained policy on robot
lerobot eval --robot.type=so101 \
  -p outputs/act_my_task/checkpoints/last/pretrained_model
```

### LeKiwi Mobile Robot

```bash
# On Raspberry Pi (SSH in first):
python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=my_awesome_kiwi

# On your laptop:
# Teleoperate (edit remote_ip in script first)
python examples/lekiwi/teleoperate.py

# Record dataset
python examples/lekiwi/record.py

# Replay episode
python examples/lekiwi/replay.py

# Evaluate policy
python examples/lekiwi/evaluate.py
```

### Jetson Setup

```bash
# Flash JetPack 6.x (use NVIDIA SDK Manager or SD card image)
# Boot from NVMe SSD for best performance

# Install PyTorch (from NVIDIA wheels)
# See: developer.nvidia.com/embedded/downloads

# Set max performance
sudo nvpmodel -m 0
sudo jetson_clocks

# Install jetson-stats
pip install jetson-stats
jtop  # Monitor everything

# Install LeRobot
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e ".[feetech]"
```

---

## 11. Tips & Common Pitfalls

### Data Collection Tips

- **Data quality > quantity** -- 50 clean demos beats 200 sloppy ones
- **Keep workspace consistent** -- same lighting, camera angles, object positions
- **Camera placement matters** -- top-down + wrist camera gives best results for ACT
- **Record 50+ episodes minimum** for reliable policy training
- **10 episodes per variation** (e.g., 10 per object position)
- **You should be able to do the task by only looking at the camera images** -- if you can't, the policy can't either

### Hardware Pitfalls

- **Servo ID conflicts:** Ensure each servo has a unique ID before assembly
- **USB port reassignment:** Linux may reassign /dev/ttyACM* on reboot -- use udev rules to fix
- **Camera index changes:** Multiple USB cameras may swap indices between boots
- **Power brownouts:** Insufficient power supply causes servo glitches under load -- use 12V 5A minimum
- **Recalibrate after reassembly:** Always recalibrate if servos are replaced or arm is reassembled
- **Linux USB permissions:** Run `sudo chmod 666 /dev/ttyACM*` if you get permission errors

### Training Tips

- **Start with ACT** -- most reliable for beginners
- **Single GPU is sufficient** (RTX 3090/4090 recommended, 8GB minimum)
- **Monitor with WandB** -- add `--wandb.enable=true --wandb.project=hackathon`
- **100K training steps** is a good starting point for ACT
- **Check data quality first** -- use `lerobot visualize_dataset` before training
- **Action chunking advantage:** ACT only needs inference every ~10 frames, making it ideal for Jetson deployment

### Jetson Tips

- **Always boot from NVMe SSD** -- microSD is too slow for ML workloads
- **Use `jetson-containers`** to avoid dependency hell
- **TensorRT is your best friend** -- always convert models for deployment
- **8GB RAM is the main constraint** -- monitor memory with `jtop`
- **CSI cameras have lower latency** than USB cameras and use dedicated ISP
- **Set max performance mode** before benchmarking

### LeKiwi Specific

- **Ensure Pi and laptop are on the same Wi-Fi network**
- **Check IP address** with `hostname -I` on the Pi
- **Install SSH** on Pi if not already enabled: `sudo raspi-config` -> Interfacing Options -> SSH
- **Wheel motors don't need calibration** -- only the arm does
- **Motor IDs for wheels must be 7, 8, 9** (after arm IDs 1-6)
- **Keyboard controls (WASD/ZX) require terminal focus** on Linux, may need `$DISPLAY` set

---

## 12. Hackathon Challenge Details

### Challenge 2 (Your Challenge)

> **Automate the most impressive task using one LeRobot SO101 arm mounted on an omnidirectional LeKiwi platform, powered by a Jetson Orin Nano using robot learning techniques like (but not limited to) RL, VLA or imitation.**

**Prize:** $5,000
**Key constraint:** No overnight stays -- plan and prep in advance!

---

## 13. LeRobot v0.4.0 -- Latest Features (Supercharging OSS Robot Learning)

[Blog post](https://huggingface.co/blog/lerobot-release-v040)

### New in v0.4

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

### Complete Policy List (v0.4)

| Policy | Type | Size | Best For |
|--------|------|------|----------|
| **ACT** | Imitation Learning | ~50M | Single-arm manipulation, fast inference |
| **Diffusion Policy** | Imitation Learning | ~100M | Multi-modal tasks |
| **VQ-BeT** | Imitation Learning | ~80M | Discrete action representations |
| **TD-MPC / TD-MPC2** | Model-based RL | ~50-100M | RL with reward signals |
| **SAC** | RL | Varies | Online RL training |
| **Pi0** | VLA (Foundation) | ~3B | Language-conditioned, cross-embodiment |
| **Pi0.5** | VLA (Foundation) | ~3B | Better cross-environment generalization |
| **SmolVLA** | VLA (Compact) | ~450M | Edge deployment, community data trained |
| **GR00T N1.5** | VLA (NVIDIA) | Large | Complex manipulation, cross-embodiment |
| **X-VLA** | VLA (Efficient) | ~0.9B | Cross-embodiment with minimal fine-tuning |

---

## 14. VLA Models Deep Dive

### SmolVLA (Best for Edge/Hackathon)

[Blog post](https://huggingface.co/blog/smolvla)

- **Size:** ~450M parameters -- designed to run on consumer/edge hardware
- **Trained on:** LeRobot community-contributed SO-100/SO-101 datasets (<30K episodes)
- **Performance:** Matches or exceeds much larger models
- **Key feature:** Asynchronous inference for 30% faster response and 2x task throughput
- **Ideal for:** Jetson Orin Nano deployment -- fits in 8GB RAM
- **Used in hackathons:** Successfully used at LeRobot Worldwide Hackathon for cube stacking, medicine sorting (~70% success), and other tasks

```bash
# Fine-tune SmolVLA
lerobot-train \
  --policy.type=smolvla \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --output_dir=outputs/smolvla_task \
  --policy.device=cuda \
  --batch_size=16
```

### Pi0 (3B Foundation Model)

[Docs](https://huggingface.co/docs/lerobot/pi0)

- **Architecture:** PaliGemma 3B VLM + Action Expert (~300M params) using flow matching
- **Action prediction:** Predicts H=50 future actions at once, up to 50 Hz control
- **Pre-trained on:** 8 robot platforms (UR5e, Franka, Trossen, ARX, etc.)
- **License:** Apache 2.0

```bash
# Fine-tune Pi0
lerobot-train \
  --policy.type=pi0 \
  --policy.pretrained_path=lerobot/pi0_base \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --output_dir=outputs/pi0_task \
  --policy.device=cuda \
  --policy.compile_model=true \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --batch_size=32 \
  --steps=3000

# Memory-efficient: train only action expert
# Add: --policy.train_expert_only=true
```

**Pre-trained checkpoints:**
- `lerobot/pi0_base` -- General base model
- `lerobot/pi0_libero` -- Fine-tuned on LIBERO benchmark

### Pi0.5

[Docs](https://huggingface.co/docs/lerobot/en/pi05)

- **Upgrade over Pi0:** Better cross-environment and cross-situation generalization
- **Pre-trained checkpoints:** `lerobot/pi05_base`, `lerobot/pi05_libero_finetuned`
- Same training interface as Pi0

### GR00T N1.5 (NVIDIA)

- **Cross-embodiment model:** Takes multimodal input (language + images)
- **Complex manipulation:** Designed for diverse environments
- **Integrated via NVIDIA collaboration** into LeRobot v0.4

### X-VLA (Cross-Embodiment, Efficient)

[Docs](https://huggingface.co/docs/lerobot/xvla)

- **Size:** ~0.9B parameters with only ~3M trainable via soft prompts
- **Key innovation:** 300x fewer trainable parameters than Pi0
- **Phase II adaptation:** Parameter-efficient fine-tuning with minimal cost
- **Pre-trained:** `lerobot/xvla-libero`

### Multi-Model Edge Architecture (Jetson Orin Nano)

A practical architecture for Jetson combines multiple models:

| Model | Size | Purpose |
|-------|------|---------|
| Quantized LLM (e.g. Phi-2) | ~3B (4-bit) | Task decomposition & planning |
| Vision Model (e.g. YOLO) | ~450M | Spatial understanding & detection |
| SmolVLA | ~450M | Real-time motor control |

### ACT vs VLA: When to Use What

| Aspect | ACT (Narrow) | VLA (SmolVLA/Pi0) |
|--------|-------------|-------------------|
| **Data needed** | 50-200 high-quality demos | 10-50 (fine-tune) or 50-200 (from scratch) |
| **Inference speed** | Fast (~30 FPS) | Slower (~5-15 FPS), can stutter |
| **Generalization** | Minimal -- task-specific | Better -- language conditioning, cross-task |
| **Edge deployment** | Easy (small model) | SmolVLA feasible, Pi0 needs optimization |
| **Language control** | No | Yes -- "pick up the red cup" |
| **Training time** | 2-8 hours | 1-4 hours (fine-tune) |
| **Hackathon recommendation** | Safe bet, reliable | Impressive if you can make it work |

---

## 15. Past Hackathon Projects & Winning Ideas

### LeRobot Worldwide Hackathon (June 2025)

[Winners](https://huggingface.co/spaces/LeRobot-worldwide-hackathon/all-winners) | [Blog](https://kamathsblog.com/lerobot-worldwide-hackathon)

- 100+ local events globally, 3,000+ registered participants, 40+ countries
- SO-100 and SO-101 arms were the primary hardware
- SmolVLA was the featured VLA model

**Notable projects:**
- **T-shirt folding** (dual-arm SO-100, ACT, 85 demos) -- [Devpost](https://devpost.com/software/japanese-folding-technique-dual-arm-robot)
- **Medicine sorting** (~70% success rate with SmolVLA)
- **Cube stacking** with SmolVLA fine-tuning
- **Donut packing, pasta making, sushi delivery**
- **Cart moving robots, burger cooking**
- **Zen Garden automation**
- **Robot-assisted food feeding**

### Embodied AI Hackathon (Oct 2025, Shenzhen + Mountain View)

[Seeed Studio Recap](https://www.seeedstudio.com/blog/2025/11/06/2025-embodied-ai-hackathon-recap-we-built-home-cooking-robot/) | [Hackster Winners](https://www.hackster.io/news/embodied-ai-hackathon-winners-announced-2dc69c76942e)

- 700+ developers, 30+ teams across Shenzhen & Mountain View
- Theme: Home task & cooking robots

**Winner:** Team Firebreathing Rubber Duckies -- dual SO-ARM100 collaborative pick-and-place

**Sprinkle Robot:** Multi-step sugar sprinkling -- pick container, sprinkle, rotate plate, place back. SmolVLA fine-tuned on 170 episodes, deployed on Jetson.

**Towel Folding:** Dual-arm SO-ARM101, long-horizon: pick towel, spread flat, fold. RGB camera + LeRobot + Jetson.

**Desktop Tidying:** GR00T N1.5 model -- sequentially gather pens/erasers, wipe desk clean.

### Mistral AI Robotic Hackathon (April 2025)

[Blog](https://huggingface.co/blog/Beegbrain/guess-who-so100-mistral)

**2nd Place "LeCopain":** SO-100 arm playing Guess Who? board game -- combines NLP, speech, and robotic control.

### AMD Open Robotics Hackathon

[Recap](https://www.amd.com/en/developer/resources/technical-articles/2025/amd-open-robotics-hackathon-recap.html)

**Pi0 Fine-tune Demo:** 50 trajectories on dual Koch arms, pick-and-place block into mug. 3B Pi0 fine-tuned on AMD MI200, deployed on AMD Ryzen AI PC.

### Key Takeaways from Past Winners

1. **Multi-step tasks impress judges** -- sprinkle, rotate, place > simple pick-and-place
2. **VLA models are the new hotness** -- SmolVLA and Pi0 fine-tuning were featured heavily
3. **Dual-arm setups wow** but are harder (bandwidth issues, less LeRobot support)
4. **170 episodes** was enough for SmolVLA to do complex multi-step tasks
5. **50-85 episodes** was enough for ACT on specific tasks
6. **Home/cooking tasks** are popular and impressive: folding, sorting, dispensing
7. **Language conditioning** (via VLA) enables flexible task descriptions
8. **Mobile manipulation** (LeKiwi) is underexplored and would stand out

---

## 16. Dataset Best Practices (Detailed)

[Phospho Best Practices](https://docs.phospho.ai/learn/dataset-bestpractices) | [HuggingFace Blog](https://huggingface.co/blog/lerobot-datasets)

### Recording Checklist

- [ ] Record at **30 FPS** (match control frequency)
- [ ] Resolution at least **480x640** (720p better)
- [ ] **Static, non-distracting background** -- avoid clutter
- [ ] **Even, stable lighting** -- no natural light from windows
- [ ] Only **moving objects should be the arm and manipulated items**
- [ ] Record a few test episodes and **visualize with `lerobot visualize_dataset`**
- [ ] Can you do the task **only looking at the camera images**? If not, adjust cameras
- [ ] **Vary object positions** across episodes (10 episodes per variation)
- [ ] Start with **50 episodes minimum**, scale up after validating

### Progressive Data Collection Strategy

1. Start with **simple, consistent** demos (same position, same approach)
2. Train and validate -- get it working at ~80% success
3. Add **position variations** (different start/end locations)
4. Add **object variations** (different colors, sizes)
5. Add **camera variations** last (different angles -- hardest to generalize)

### ACT Default Configuration Values

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 16 | Number of future actions predicted |
| `n_action_steps` | 16 | Number of action steps |
| `dim_model` | 512 | Transformer hidden dimension |
| `n_heads` | 8 | Attention heads |
| `dim_feedforward` | 3200 | FFN dimension |
| `n_encoder_layers` | 4 | Encoder layers |
| `n_decoder_layers` | 1 | Decoder layers |
| `latent_dim` | 32 | VAE latent dimension |
| `n_vae_encoder_layers` | 4 | VAE encoder layers |
| `use_vae` | true | Enable CVAE |
| `dropout` | 0.1 | Dropout rate |
| `kl_weight` | 10.0 | KL divergence weight |

### Diffusion Policy Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_train_timesteps` | 100 | Total diffusion steps |
| `beta_schedule` | squaredcos_cap_v2 | Noise schedule |
| Scheduler | DDPM or DDIM | DDIM for faster inference (10-50x speedup) |
| Inference steps | 10-50 (real-time) | Trade quality for speed |

### Pi0.5 Fine-Tuning Benchmark Results (LIBERO)

| Benchmark | LeRobot | OpenPI Reference |
|-----------|---------|-----------------|
| Libero Spatial | 97.0% | 98.8% |
| Libero Object | 99.0% | 98.2% |
| Libero Goal | 98.0% | 98.0% |
| Libero 10 | 96.0% | 92.4% |
| **Average** | **97.5%** | **96.85%** |

### Dataset v3 Critical: Always Call `finalize()`

When creating datasets programmatically, you **must** call `dataset.finalize()` before `push_to_hub()`:

```python
dataset = LeRobotDataset.create(...)
for episode in range(num_episodes):
    for frame in episode_data:
        dataset.add_frame(frame)
    dataset.save_episode()
dataset.finalize()  # CRITICAL -- closes writers, writes metadata footers
dataset.push_to_hub()
```

### Camera Naming Conventions (for cross-compatibility)

```
GOOD:                          BAD:
images.top                     images.laptop
images.front                   images.phone
images.wrist                   images.my_camera_1
```

### PyTorch Version Note

LeRobot currently only supports PyTorch **below 2.8**. Recommended: `torch==2.7.1`.

---

## 17. Visualization & Debugging Tools

### Rerun (Built-in)

```bash
# Visualize during teleoperation
lerobot-teleoperate --display_data=true ...

# Visualize recorded dataset
lerobot visualize_dataset --repo-id ${HF_USER}/my_dataset
```

### Foxglove Studio

[Foxglove + LeRobot Guide](https://foxglove.dev/blog/visualizing-lerobot-so-100-using-foxglove)

- Real-time data streaming via WebSocket (`ws://localhost:8765`)
- Image panel for camera feeds
- Plot panel for joint positions
- 3D panel for robot visualization (set Scene > Mesh up-axis to Z-up)

### Weights & Biases

```bash
wandb login
lerobot-train --wandb.enable=true --wandb.project=hackathon ...
```

---

## 18. Community Resources & Extensions

### XLeRobot -- Dual-Arm Mobile Home Robot ($660)

[GitHub](https://github.com/Vector-Wangel/XLeRobot) | [Docs](https://xlerobot.readthedocs.io/)

- Dual SO-101 arms on LeKiwi-style mobile base
- Built entirely on LeRobot framework
- <4 hours assembly, ~$660 total (or ~$250 + <2hrs if you already have SO-100 + LeKiwi)
- Demonstrated autonomous pick-up-and-store with VLA models

### LeRobotDepot

[GitHub](https://github.com/maximilienroberti/lerobotdepot)

Community repository of LeRobot-compatible hardware: grippers, accessories, mounts, 3D-printable parts.

### any4lerobot

[GitHub](https://github.com/Tavish9/any4lerobot)

Utilities collection: LeFranX (Franka extension), U-Arm, and other LeRobot-compatible projects.

### Key Community Links

- [LeRobot Discord](https://discord.com/invite/s3KuuzsPFb) -- 10,000+ members
- [LeRobot HuggingFace Org](https://huggingface.co/lerobot) -- Models & datasets
- [LeRobot Worldwide Hackathon Org](https://huggingface.co/LeRobot-worldwide-hackathon) -- Past hackathon submissions
- [Hackaday Coverage](https://hackaday.com/2025/08/23/lerobot-brings-autonomy-to-hobby-robots/)
- [Learn With A Robot Newsletter](https://www.learnwitharobot.com/)

---

## 19. Jetson Orin Nano VLA Feasibility Matrix

| Model | Params | Fits in 8GB? | Inference Speed | Recommended? |
|-------|--------|-------------|-----------------|-------------|
| **ACT** | ~50M | Yes, easily | ~30 FPS | Best for reliability |
| **SmolVLA** | 450M | Yes | ~10-15 FPS | Best VLA for Jetson |
| **NanoVLA** | <100M | Yes, easily | 52x faster than SOTA | Best if available |
| **X-VLA** | 0.9B | Tight (needs quant) | ~5-10 FPS | Possible with INT8 |
| **Pi0** | 3.3B | No (needs quant) | ~2-5 FPS | Difficult |
| **GR00T N1.5** | 3B | No | N/A | Needs AGX Orin/Thor |
| **OpenVLA** | 7B | No | N/A | Not feasible |

### NanoVLA (Edge-Optimized, Research Paper)

- **52x faster inference** than previous SOTA VLAs
- **98% fewer parameters** while maintaining accuracy
- Two variants: NanoVLA-L (Qwen 0.5B) and NanoVLA-S (BERT-base)
- Successfully deployed on Jetson Orin Nano Super
- Paper: [arxiv:2510.25122](https://arxiv.org/abs/2510.25122)
- **Not yet in LeRobot** -- research frontier

### SmolVLA on SO-100/101 Benchmarks

- **78.3% success rate** on SO-100 tasks (vs 51.7% without community pretraining)
- Trained on **10 million frames** from **487 community datasets**
- Set `n_action_steps=50` in config.json for inference (default is 1)
- Fine-tune with ~50 episodes of your task
- [Training Colab Notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/main/lerobot/training-smolvla.ipynb)

---

## Sources

### Official Documentation
- [NVIDIA Jetson Orin Nano Super Developer Kit](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/)
- [NVIDIA Jetson Orin Nano Super Tech Blog](https://developer.nvidia.com/blog/nvidia-jetson-orin-nano-developer-kit-gets-a-super-boost/)
- [HuggingFace LeRobot GitHub](https://github.com/huggingface/lerobot)
- [HuggingFace LeRobot Docs - SO-101](https://huggingface.co/docs/lerobot/so101)
- [HuggingFace LeRobot Docs - LeKiwi](https://huggingface.co/docs/lerobot/en/lekiwi)
- [HuggingFace LeRobot Docs - Pi0](https://huggingface.co/docs/lerobot/en/pi0)
- [HuggingFace LeRobot Docs - Pi0.5](https://huggingface.co/docs/lerobot/en/pi05)
- [HuggingFace LeRobot Docs - X-VLA](https://huggingface.co/docs/lerobot/en/xvla)
- [HuggingFace LeRobot Docs - IL with Real Robots](https://huggingface.co/docs/lerobot/en/il_robots)
- [TheRobotStudio SO-ARM100 GitHub](https://github.com/TheRobotStudio/SO-ARM100)
- [SIGRobotics-UIUC LeKiwi GitHub](https://github.com/SIGRobotics-UIUC/LeKiwi)

### Blog Posts & Tutorials
- [LeRobot v0.4.0 Release Blog](https://huggingface.co/blog/lerobot-release-v040)
- [SmolVLA Blog](https://huggingface.co/blog/smolvla)
- [Pi0 and Pi0-FAST Blog](https://huggingface.co/blog/pi0)
- [LeRobot Datasets Blog](https://huggingface.co/blog/lerobot-datasets)
- [GR00T N1.5 SO-101 Post-Training](https://huggingface.co/blog/nvidia/gr00t-n1-5-so101-tuning)
- [GR00T in LeRobot](https://huggingface.co/blog/nvidia/nvidia-isaac-gr00t-in-lerobot)
- [Fine-tuning VLAs with AMD ROCm](https://rocm.blogs.amd.com/artificial-intelligence/rocm-lerobot/README.html)
- [Pi0 Fine-tuning Tutorial](https://ghuijo.github.io/blog/2025/LeRobot-PI0-Finetuning-Tutorial/)
- [SmolVLA LearnOpenCV Tutorial](https://learnopencv.com/smolvla-lerobot-vision-language-action-model/)
- [Train SmolVLA - Phospho](https://docs.phospho.ai/learn/train-smolvla)
- [SmolVLA Training Colab](https://colab.research.google.com/github/huggingface/notebooks/blob/main/lerobot/training-smolvla.ipynb)
- [Foxglove + LeRobot Visualization](https://foxglove.dev/blog/visualizing-lerobot-so-100-using-foxglove)
- [Hackaday: LeRobot Brings Autonomy to Hobby Robots](https://hackaday.com/2025/08/23/lerobot-brings-autonomy-to-hobby-robots/)
- [Jetson Edge AI Foundation Models](https://developer.nvidia.com/blog/getting-started-with-edge-ai-on-nvidia-jetson-llms-vlms-and-foundation-models-for-robotics/)
- [Dataset Best Practices - Phospho](https://docs.phospho.ai/learn/dataset-bestpractices)

### Models on HuggingFace Hub
- [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
- [lerobot/pi0_base](https://huggingface.co/lerobot/pi0_base)
- [lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base)
- [lerobot/xvla-libero](https://huggingface.co/lerobot/xvla-libero)

### Hackathon References
- [LeRobot Worldwide Hackathon Winners](https://huggingface.co/spaces/LeRobot-worldwide-hackathon/all-winners)
- [LeRobot Worldwide Hackathon Blog](https://kamathsblog.com/lerobot-worldwide-hackathon)
- [Embodied AI Hackathon Recap - Seeed](https://www.seeedstudio.com/blog/2025/11/06/2025-embodied-ai-hackathon-recap-we-built-home-cooking-robot/)
- [Embodied AI Hackathon Winners - Hackster](https://www.hackster.io/news/embodied-ai-hackathon-winners-announced-2dc69c76942e)
- [Mistral AI Hackathon - LeCopain](https://huggingface.co/blog/Beegbrain/guess-who-so100-mistral)
- [AMD Open Robotics Hackathon Recap](https://www.amd.com/en/developer/resources/technical-articles/2025/amd-open-robotics-hackathon-recap.html)
- [Shirt Folding Project - Devpost](https://devpost.com/software/japanese-folding-technique-dual-arm-robot)
- [LeRobot Hackathon Oct 2024 GitHub](https://github.com/huggingface/lerobot_hackathon_oct2024)
- [LA LeRobot Global Hackathon - Devpost](https://la-lerobot-global-hackathon.devpost.com/)

### Community & Extensions
- [XLeRobot GitHub](https://github.com/Vector-Wangel/XLeRobot)
- [XLeRobot Docs](https://xlerobot.readthedocs.io/)
- [LeRobotDepot](https://github.com/maximilienroberti/lerobotdepot)
- [any4lerobot](https://github.com/Tavish9/any4lerobot)
- [OpenPI (Physical Intelligence)](https://github.com/Physical-Intelligence/openpi)
- [NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- [Seeed Studio LeRobot Wiki](https://wiki.seeedstudio.com/lerobot_so100m_new/)
- [ROBOTIS LeKiwi Bundle](https://robotis.us/lekiwi-bundle-low-cost-mobile-manpulator/)
- [LeRobot Discord](https://discord.com/invite/s3KuuzsPFb)
- [NanoVLA Paper](https://arxiv.org/abs/2510.25122)
