# Training & Data Collection

## End-to-End Pipeline

```
1. Calibrate arms     -> lerobot-calibrate
2. Practice teleop    -> lerobot teleoperate / examples/lekiwi/teleoperate.py
3. Record demos       -> lerobot record / examples/lekiwi/record.py
4. Visualize data     -> lerobot visualize_dataset
5. Upload to Hub      -> huggingface-cli upload
6. Train policy       -> python lerobot/scripts/train.py
7. Evaluate           -> lerobot eval / examples/lekiwi/evaluate.py
```

---

## LeRobotDataset Format (v2/v3)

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

### Dataset v3 Critical: Always Call `finalize()`

```python
dataset = LeRobotDataset.create(...)
for episode in range(num_episodes):
    for frame in episode_data:
        dataset.add_frame(frame)
    dataset.save_episode()
dataset.finalize()  # CRITICAL -- closes writers, writes metadata footers
dataset.push_to_hub()
```

### Camera Naming Conventions

```
GOOD:                          BAD:
images.top                     images.laptop
images.front                   images.phone
images.wrist                   images.my_camera_1
```

---

## Training Commands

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

---

## Data Collection Best Practices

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

### Data Augmentation (Built-in)

```python
image_transforms = {
    "enable": True,
    "random_crop": {"enable": True, "scale": (0.9, 1.0)},
    "color_jitter": {"enable": True, "brightness": 0.2, "contrast": 0.2},
    "random_rotation": {"enable": True, "degrees": 5},
}
```

### Key Data Tips

- **Data quality > quantity** -- 50 clean demos beats 200 sloppy ones
- **Keep workspace consistent** -- same lighting, camera angles, object positions
- **Camera placement matters** -- top-down + wrist camera gives best results for ACT
- **Record 50+ episodes minimum** for reliable policy training
- **10 episodes per variation** (e.g., 10 per object position)
- **You should be able to do the task by only looking at the camera images** -- if you can't, the policy can't either

## Simulation Environments

| Environment | Task | Backend |
|------------|------|---------|
| **ALOHA Sim** | Peg insertion, cube transfer (bimanual) | MuJoCo |
| **PushT** | Push T-block to target pose (2D) | MuJoCo/Gymnasium |
| **xArm** | Lift, push tasks | MuJoCo |

PushT is the "hello world" benchmark -- fast to train, great for validating your setup.
