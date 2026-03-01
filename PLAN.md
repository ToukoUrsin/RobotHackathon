# Robot Hackathon Plan

## The Challenge

> Automate the most impressive task using one LeRobot SO101 arm mounted on an omnidirectional LeKiwi platform, powered by a Jetson Orin Nano using robot learning techniques (RL, VLA, imitation).

**Prize:** $5,000 | **Constraint:** No overnight stays -- prep in advance

---

## Strategy: What Actually Wins

Based on extensive research into every past hackathon winner:
1. **ACT is the proven winner** -- every top-placing team used ACT, not SmolVLA or Pi0
2. **SmolVLA is risky** under hackathon time pressure (poor real-world results despite paper benchmarks)
3. **Multi-step tasks** impress judges more than simple pick-and-place
4. **Mobile manipulation (LeKiwi)** is underexplored and stands out
5. **50-150 diverse demos** is the sweet spot (spatial diversity >> quantity)
6. **No model works zero-shot on SO-101** -- fine-tuning always required

---

## The Approach: ACT + Cloud H100 for Training

Given the evidence, the plan is straightforward:

**ACT for manipulation** -- proven, fast, reliable. Every winner used it.
**Cloud H100 for training** -- fast iteration, train in ~2 hours.
**Scripted navigation for LeKiwi base** -- simple waypoint-based driving.
**LLM/VLM on cloud for high-level planning** (optional bonus) -- extra creativity points.

### Why Not VLAs?

| Model | Why Not |
|-------|---------|
| SmolVLA | Poor hackathon results, harder to tune, lower success rate than ACT |
| Pi0.5 | Requires cloud inference + fine-tuning, no zero-shot on SO-101, adds complexity for unclear benefit |
| GR00T N1.6 | Needs AGX Orin 64GB, won't fit on Orin Nano |

VLAs are impressive on paper but ACT wins hackathons. Keep it simple.

### Optional: LLM/VLM for Task Planning (Hybrid Approach)

For extra points, add a cloud-hosted VLM (via H100) for high-level reasoning:
- VLM looks at camera feed, decides what to do next ("cup is to the left, drive there")
- Scripted logic translates VLM output into LeKiwi navigation commands
- ACT handles the actual arm manipulation once in position
- This gives you language understanding without relying on a VLA for motor control

---

## Preparation Phases

### Phase 1: Pre-Hackathon Setup
- [ ] Flash Jetson with JetPack 6.x, boot from NVMe SSD
- [ ] Install LeRobot v0.4.3 + dependencies on Jetson
- [ ] Install LeRobot on laptop (for data collection)
- [ ] Assemble & calibrate SO-101 leader + follower arms
- [ ] Test LeKiwi mobile base (Pi setup, Wi-Fi, ZeroMQ)
- [ ] Set max performance mode on Jetson (`nvpmodel -m 0`, `jetson_clocks`)
- [ ] Login to HuggingFace on all devices
- [ ] Test teleoperation end-to-end
- [ ] Practice data recording workflow

### Phase 2: Task Design & Data Collection
- [ ] Choose the task (multi-step, visually impressive, mobile manipulation)
- [ ] Set up workspace (consistent lighting, static background)
- [ ] Position cameras (top-down + front)
- [ ] Record 5 test episodes, visualize, validate camera views
- [ ] Record 100-150 demos with **spatial diversity**:
  - 6 spatial bins across workspace, 25 episodes each
  - Vary object positions and orientations (-45 to +45 deg yaw)
  - Look at camera feeds during teleop, not the robot
- [ ] Visualize full dataset with `lerobot visualize_dataset`
- [ ] Upload dataset to HuggingFace Hub

### Phase 3: Training (on Cloud H100)
- [ ] Train ACT (100K steps, ~2 hrs on H100)
  ```bash
  python lerobot/scripts/train.py \
    --policy.type=act \
    --dataset.repo_id=${HF_USER}/my_task \
    --output_dir=outputs/act_task \
    --training.num_steps=100000 \
    --training.batch_size=8 \
    --wandb.enable=true --wandb.project=hackathon
  ```
- [ ] Evaluate checkpoint on robot -- target >80% success
- [ ] If <70%: collect more demos with better diversity, retrain
- [ ] Iterate until reliable

### Phase 4: Deployment
- [ ] Deploy ACT model to Jetson Orin Nano
- [ ] (Optional) TensorRT conversion for extra speed
- [ ] Test autonomous execution on robot
- [ ] Set up LeKiwi navigation (scripted waypoints for mobile tasks)
- [ ] (Optional) Set up cloud VLM for high-level task planning

### Phase 5: Demo Day
- [ ] Boot Jetson with ACT model loaded
- [ ] Run autonomous demo
- [ ] Record demo video
- [ ] Prepare presentation

---

## Data Collection is Everything

From [Sherry Chen's retrospective](https://huggingface.co/blog/sherryxychen/train-act-on-so-101):
- **50 demos with poor diversity = 0% success**
- **150 demos with good diversity = 90% success**
- Use stratified spatial bins (6 bins, 25 episodes each)
- Add orientation perturbations (-45 to +45 degrees yaw)
- Top-down + front camera works best
- Look at camera feeds during teleop, NOT the robot
- Add friction tape to gripper tips

---

## Reference Files

| File | Contents |
|------|----------|
| [`reference/01-jetson-orin-nano.md`](reference/01-jetson-orin-nano.md) | Jetson hardware specs, GPU, connectivity, software stack |
| [`reference/02-so101-arm.md`](reference/02-so101-arm.md) | SO-101 arm specs, motor IDs, leader/follower comparison |
| [`reference/03-lekiwi-mobile.md`](reference/03-lekiwi-mobile.md) | LeKiwi mobile base, controls, architecture |
| [`reference/04-lerobot-framework.md`](reference/04-lerobot-framework.md) | LeRobot software, codebase, installation, libraries |
| [`reference/05-ml-policies.md`](reference/05-ml-policies.md) | ACT, Diffusion, VQ-BeT, TD-MPC -- comparison & configs |
| [`reference/06-vla-models.md`](reference/06-vla-models.md) | SmolVLA, Pi0, Pi0.5, X-VLA, NanoVLA deep dive |
| [`reference/07-training-and-data.md`](reference/07-training-and-data.md) | Training commands, dataset format, data collection tips |
| [`reference/08-jetson-deployment.md`](reference/08-jetson-deployment.md) | Edge deployment, TensorRT, feasibility matrix |
| [`reference/09-quick-start.md`](reference/09-quick-start.md) | Copy-paste setup commands for everything |
| [`reference/10-tips-and-pitfalls.md`](reference/10-tips-and-pitfalls.md) | Common issues and solutions |
| [`reference/11-hackathon-info.md`](reference/11-hackathon-info.md) | Challenge details, past winners, project ideas |
| [`reference/12-vlm-navigation-architecture.md`](reference/12-vlm-navigation-architecture.md) | **Full system architecture: cloud VLM + ACT + LeKiwi navigation** |
| [`reference/sources.md`](reference/sources.md) | All documentation links and references |
