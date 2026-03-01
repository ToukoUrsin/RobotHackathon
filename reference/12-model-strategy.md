# Model Strategy: What to Use for SO-101 + LeKiwi + Jetson + Cloud H100

> Updated Feb 2026. Based on LeRobot v0.4.3 (latest), real hackathon results, and current ecosystem.

---

## TL;DR Recommendation

| Approach | Risk | Impressiveness | What you need |
|----------|------|---------------|---------------|
| **ACT locally on Jetson** | Low | Medium | 50+ demos, train on H100, deploy on Jetson |
| **SmolVLA locally on Jetson** | Medium | High | 50+ demos, fine-tune on H100, deploy on Jetson |
| **Pi0.5 on cloud H100 + SmolVLA fallback** | Medium-High | Very High | Fine-tune both, set up PolicyServer/RobotClient |
| **GR00T N1.6 on cloud/AGX Orin** | High | Very High | Needs AGX Orin (64GB) -- won't fit on Orin Nano |

**Best bang for buck: SmolVLA on Jetson + ACT as fallback.**
**Most impressive if you can pull it off: Pi0.5 cloud + SmolVLA edge fallback.**

---

## Model-by-Model Analysis

### ACT -- The Reliable Workhorse

**Runs on:** Jetson Orin Nano locally, easily
**Inference:** ~30 FPS (only needs inference every ~10 frames due to action chunking)
**Training:** 50-100 demos, 100K steps, 2-8 hours on H100
**Real results:** 70-90%+ success on tabletop pick-and-place

**Pros:**
- Most battle-tested policy in the LeRobot ecosystem
- Tiny model (~50M params), runs anywhere
- Fast, smooth trajectories
- Well-documented with SO-101

**Cons:**
- No language conditioning -- task-specific only
- Doesn't generalize to new objects/positions without retraining
- Less impressive to judges who've seen it at every hackathon

**Verdict:** Your safety net. Always have a trained ACT model ready as fallback.

---

### SmolVLA -- Best VLA for Edge (Your Primary Choice)

**Runs on:** Jetson Orin Nano locally (~2GB VRAM, ~10-15 FPS)
**Training:** Fine-tune on H100, ~20K steps, ~4 hours on A100
**Real results:** 78.3% success on SO-100 tasks, 40-70% on fine-tuned custom tasks (varies by task complexity)
**Set `n_action_steps=50` in config for inference**

**Pros:**
- 450M params -- fits on Jetson Orin Nano in FP16
- Language-conditioned: "pick up the red cup"
- Trained on 10M frames from 487 community SO-100/101 datasets -- great pretrained foundation
- **Async inference in LeRobot v0.4** gives ~2x speedup in task completion with comparable success rate
- Supports Real-Time Chunking (RTC)

**Cons:**
- Success rates lower than ACT on identical tasks (more data helps)
- Language grounding can be inconsistent
- Camera setup matters a lot (see [GitHub issue #1763](https://github.com/huggingface/lerobot/issues/1763))

**Fine-tuning command:**
```bash
lerobot-train \
  --policy.type=smolvla \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --output_dir=outputs/smolvla_task \
  --policy.device=cuda \
  --batch_size=16 \
  --steps=20000
```

**Verdict:** Your primary model. Language conditioning + edge deployment + decent accuracy. Fine-tune on H100, deploy on Jetson.

---

### Pi0.5 -- Most Powerful, Needs Cloud

**Runs on:** Cloud GPU only (3.3B params, ~14GB VRAM for inference)
**Training:** Fine-tune on H100, 3K-10K steps, needs ~25GB VRAM
**Pretrained:** `lerobot/pi05_base`, `lerobot/pi05_libero_finetuned`

**CRITICAL: Pi0.5 does NOT work zero-shot on SO-101.** The impressive kitchen demos were on Physical Intelligence's proprietary hardware. You MUST fine-tune on your data.

**LeRobot v0.4 has built-in PolicyServer/RobotClient:**
- **PolicyServer** runs on cloud GPU, loads Pi0.5, serves via gRPC
- **RobotClient** runs on Jetson/Pi, streams observations, receives action chunks
- Sub-100ms round-trip on local network, still works on cloud with action chunking
- Pi0.5 predicts 50 actions at once (~1.67 seconds at 30Hz) -- massive latency buffer

**Architecture:**
```
Cloud H100                              Jetson Orin Nano (on LeKiwi)
┌─────────────────────┐                 ┌─────────────────────────┐
│  PolicyServer       │◄────gRPC───────►│  RobotClient            │
│  Pi0.5 (3.3B)       │   50-200ms RTT  │  Camera capture         │
│  Returns 50 actions  │                 │  30Hz motor control     │
│  per chunk           │                 │  Action buffer          │
└─────────────────────┘                 └─────────────────────────┘
```

**Real-Time Chunking (RTC) -- built into LeRobot:**
- Asynchronously generates next action chunk while robot executes current one
- Guides new chunk to align smoothly with already-executed actions
- Works even with 300ms+ inference delays
- Enables precise tasks like lighting a match despite latency

**Pros:**
- Most capable model -- best generalization, language understanding
- Action chunking makes cloud inference practical
- LeRobot has native PolicyServer/RobotClient support
- 50-action chunks = smooth control even over network

**Cons:**
- Won't fit on Jetson Orin Nano (8GB) -- cloud required
- Need reliable network (WiFi drops = frozen robot without fallback)
- Fine-tuning requires 25GB+ VRAM (H100 is perfect)
- More complex setup

**Fine-tuning via LeRobot:**
```bash
lerobot-train \
  --policy.type=pi0 \
  --policy.pretrained_path=lerobot/pi05_base \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --output_dir=outputs/pi05_finetuned \
  --policy.device=cuda \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --batch_size=16 \
  --steps=3000
```

**Fine-tuning via OpenPI (alternative):**
```bash
# Physical Intelligence's server -- compatible with LeRobot-collected data
git clone https://github.com/Physical-Intelligence/openpi
# Compute normalization stats, then train
python openpi/train.py --config=pi05 --data_dir=/path/to/lerobot_dataset
# Serve the fine-tuned model
python openpi/serve_policy.py --config=pi05 --checkpoint_dir=outputs/
```

**Verdict:** The impressive choice. If you fine-tune on your task data and set up cloud inference properly, this is the most capable model. Pair with SmolVLA on Jetson as local fallback.

---

### GR00T N1.5 / N1.6 -- NVIDIA's Foundation Model

**Runs on:** AGX Orin 64GB or cloud GPU (needs ~25GB VRAM for fine-tuning)
**WON'T fit on Orin Nano 8GB**

**Good news:** There are actual tutorials for fine-tuning GR00T on SO-101:
- [HuggingFace blog: GR00T N1.5 SO-101 post-training](https://huggingface.co/blog/nvidia/gr00t-n1-5-so101-tuning)
- [Seeed Studio wiki: Fine-tune GR00T N1.5 for SO-101](https://wiki.seeedstudio.com/fine_tune_gr00t_n1.5_for_lerobot_so_arm_and_deploy_on_jetson_thor/)
- GR00T N1.6 now available in LeRobot ecosystem (Jan 2026)

**Bad news:** Deployment targets are Jetson Thor or AGX Orin 64GB -- not Orin Nano. You'd need to serve from cloud H100.

**Pros:**
- Full NVIDIA ecosystem support (TensorRT, Isaac Lab, etc.)
- Cross-embodiment -- trained on many robot types
- Proven on SO-101 in hackathons (Desktop Tidying project)
- N1.6 just released Jan 2026 -- latest and greatest

**Cons:**
- Can't run on Orin Nano -- needs AGX Orin (64GB) or cloud
- More complex toolchain (Isaac Lab, Docker containers)
- Less community documentation than Pi0.5 or SmolVLA
- If you're using cloud anyway, Pi0.5 is simpler to set up

**Verdict:** Only if you have access to an AGX Orin, or you specifically want the NVIDIA ecosystem. Otherwise Pi0.5 on cloud H100 is simpler.

---

### Diffusion Policy -- The Multi-Modal Alternative

**Runs on:** Jetson Orin Nano locally (with DDIM 10-step, ~10-15 FPS)
**Training:** 50-200 demos, 200K steps

**Pros:**
- Handles multi-modal actions (multiple valid ways to do a task)
- Good for pushing/contact-rich tasks
- Runs on Jetson with optimization

**Cons:**
- Slower inference than ACT
- Harder to tune
- No language conditioning

**Verdict:** Consider if your task has multiple valid solutions. Otherwise ACT is simpler.

---

### NanoVLA -- Edge Dream (Not Available Yet)

**Status:** Research paper only ([arxiv:2510.25122](https://arxiv.org/abs/2510.25122)). 52x faster than SOTA VLAs, 98% fewer params. Would be perfect for Jetson. **Not in LeRobot or available to use as of Feb 2026.**

---

## LeRobot v0.4 Key Features for Your Setup

LeRobot v0.4.3 (Jan 2026) includes several features critical for your hackathon:

1. **PolicyServer / RobotClient** -- Built-in gRPC-based remote inference. Run policy on cloud GPU, control robot from Jetson/Pi. Native support for Pi0.5 and SmolVLA.

2. **Async Inference** -- Decouples action prediction from execution. Robot keeps acting while next chunk computes. ~2x task throughput speedup.

3. **Real-Time Chunking (RTC)** -- Smooth transitions between action chunks. Works with Pi0, Pi0.5, and SmolVLA. Handles 300ms+ latency.

4. **Plugin System** -- `pip install` any robot/camera/teleoperator. SO-101, LeKiwi fully supported.

5. **GR00T N1.5/N1.6 Integration** -- Fine-tune and evaluate in LeRobot.

---

## The Hybrid Architecture (Recommended)

```
Cloud H100
┌─────────────────────────────┐
│  Pi0.5 PolicyServer (gRPC)  │  ← Fine-tuned on YOUR task data
│  Language-conditioned       │
│  50-action chunks           │
└──────────┬──────────────────┘
           │ gRPC (~50-200ms RTT)
           │
Jetson Orin Nano (on LeKiwi)
┌──────────▼──────────────────┐
│  RobotClient                │
│  ┌────────────────────────┐ │
│  │ Orchestrator            │ │
│  │ - Cloud Pi0.5 primary   │ │
│  │ - SmolVLA local fallback│ │
│  │ - ACT emergency fallback│ │
│  └────────────────────────┘ │
│  ┌────────────────────────┐ │
│  │ SmolVLA (450M, local)   │ │  ← Same fine-tuned task
│  │ ~10-15 FPS FP16         │ │
│  └────────────────────────┘ │
│  ┌────────────────────────┐ │
│  │ YOLOv8n (TensorRT)     │ │  ← Object detection, task validation
│  │ 60+ FPS                 │ │
│  └────────────────────────┘ │
│  ┌────────────────────────┐ │
│  │ LeKiwi Navigation       │ │  ← Scripted/classical, not VLA
│  │ Waypoint-based          │ │
│  └────────────────────────┘ │
│  ┌────────────────────────┐ │
│  │ Motor Control (30Hz)    │ │  ← 6 arm + 3 wheel servos
│  └────────────────────────┘ │
└─────────────────────────────┘
```

**Why this wins:**
- Pi0.5 cloud = most capable model, language conditioning, impressive
- SmolVLA local = seamless fallback if network drops, still language-conditioned
- Scripted navigation = reliable base movement, saves VLA capacity for manipulation
- Multi-layer fallback = demo never freezes
- YOLOv8n = task validation, visual confirmation

**Cloud cost:** ~$2-4/hr for H100. Budget ~$50 for full hackathon = trivial for a $5K prize.

---

## What to Fine-Tune (Training Plan on H100)

### Before Hackathon
1. Collect 50-100 teleoperation episodes of your task on SO-101 + LeKiwi
2. Upload to HuggingFace Hub
3. Fine-tune ALL THREE in parallel on H100:

| Model | Steps | Time | Command |
|-------|-------|------|---------|
| ACT | 100K | ~2 hrs | `lerobot-train --policy.type=act ...` |
| SmolVLA | 20K | ~4 hrs | `lerobot-train --policy.type=smolvla ...` |
| Pi0.5 | 3K-5K | ~2-4 hrs | `lerobot-train --policy.type=pi0 --policy.pretrained_path=lerobot/pi05_base ...` |

4. Evaluate each on robot, pick the best
5. Set up PolicyServer on cloud for Pi0.5
6. Deploy SmolVLA + ACT on Jetson

### At Hackathon
1. Start PolicyServer on cloud H100
2. Boot Jetson with SmolVLA + ACT preloaded
3. Test cloud connectivity
4. Demo with Pi0.5 cloud (impressive) with SmolVLA fallback (reliable)

---

## H100 Performance for Your Models

| Model | Forward Pass on H100 | Inference Rate | VRAM |
|-------|---------------------|---------------|------|
| ACT (50M) | ~1-2ms | ~500+ FPS | ~1 GB |
| SmolVLA (450M) | ~5-10ms | ~100+ FPS | ~2 GB |
| Pi0.5 (3.3B) | ~25-50ms (BF16) | ~20-35 FPS | ~14 GB |
| GR00T N1.6 (3B) | ~30-60ms | ~15-30 FPS | ~12 GB |

H100 is overkill for single-robot inference. An A100 or even RTX 4090 works fine. Use H100 for training speed.

---

## Sources

- [LeRobot Async Inference docs](https://huggingface.co/docs/lerobot/en/async)
- [LeRobot RTC docs](https://huggingface.co/docs/lerobot/rtc)
- [Async Robot Inference blog](https://huggingface.co/blog/async-robot-inference)
- [Real-Time Chunking paper](https://www.pi.website/research/real_time_chunking)
- [SmolVLA blog](https://huggingface.co/blog/smolvla)
- [SmolVLA fine-tuning for new environments](https://medium.com/correll-lab/fine-tuning-smolvla-for-new-environments-code-included-af266c56d632)
- [SmolVLA camera setup issue #1763](https://github.com/huggingface/lerobot/issues/1763)
- [Pi0.5 PolicyServer issue #2137](https://github.com/huggingface/lerobot/issues/2137)
- [OpenPI GitHub](https://github.com/Physical-Intelligence/openpi)
- [Pi0/Pi0.5 fine-tuning guide](https://io-ai.tech/platform/en/guides/Pipeline/LeRobot/Pi0/)
- [GR00T N1.5 SO-101 post-training](https://huggingface.co/blog/nvidia/gr00t-n1-5-so101-tuning)
- [GR00T N1.6 SO-101 deploy on AGX Orin](https://wiki.seeedstudio.com/fine_tune_gr00t_n1.6_for_lerobot_so_arm_and_deploy_on_agx_orin/)
- [Isaac GR00T N1.6 GitHub](https://github.com/NVIDIA/Isaac-GR00T)
- [NVIDIA physical AI models Jan 2026](https://nvidianews.nvidia.com/news/nvidia-releases-new-physical-ai-models-as-global-partners-unveil-next-generation-robots)
- [LeRobot remote inference PR #703](https://github.com/huggingface/lerobot/pull/703)
- [NanoVLA paper](https://arxiv.org/abs/2510.25122)
