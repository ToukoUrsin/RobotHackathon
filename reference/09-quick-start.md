# Quick Start Commands

## Initial Setup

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

## SO-101 Standalone Arm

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

## LeKiwi Mobile Robot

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

## Visualization & Debugging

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
