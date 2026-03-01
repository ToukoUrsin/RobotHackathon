# VLA Models & Zero-Shot Reality Check

## THE HONEST TRUTH: No Model Works Zero-Shot on SO-101/LeKiwi

After extensive research across every available VLA, cross-embodiment model, and foundation model in robotics (Feb 2026), **no model reliably works out-of-the-box on the SO-101 arm without collecting your own demonstrations and fine-tuning.** This applies to SmolVLA, Pi0, Pi0.5, Octo, OpenVLA, CrossFormer, RDT2, DreamZero, GR00T, X-VLA, and NanoVLA.

"Zero-shot" in robotics papers almost always has caveats:
- "Zero-shot to unseen objects" ≠ zero-shot to unseen robots
- "Zero-shot for embodiments in training data" ≠ truly unseen hardware
- "Zero-shot task specification" = language commands, not hardware transfer

---

## Master Comparison: Every Model That Could Run on Jetson Orin Nano 8GB

| Model | Params | Fits Jetson? | SO-100/101 in Training? | Zero-Shot on SO-101? | Fine-Tuned Success | Open Source? |
|-------|--------|-------------|------------------------|---------------------|-------------------|-------------|
| **ACT** | ~10M | Yes (easily) | N/A (trains from scratch) | N/A | **Proven hackathon winner** | Yes |
| **SmolVLA** | 450M | Yes (~1.5-2GB) | **Yes (487 datasets)** | No (normalization bug) | 78.3% (SO-100) | Yes |
| **NanoVLA-R** | ~296M avg | **Yes (purpose-built)** | **Yes (SO-101)** | No | **85.6% (SO-101)** | Unclear |
| **Octo-Base** | 93M | Yes (~0.5GB) | No | No | 72% avg (other arms) | Yes (JAX) |
| **CrossFormer** | 130M | Yes | No | Partial (limited) | 73% avg | Yes |
| **X-VLA** | 0.9B (3M trainable) | Borderline | No | No | LIBERO only | Yes |
| **Pi0** | 3.3B | **No** | No | 20-50% (UPenn eval) | 61.7% (SO-100) | Yes |
| **Pi0.5** | 3.3B | **No** | No | No | 97.5% (LIBERO) | Yes |
| **OpenVLA** | 7B | **No** (3 FPS even on AGX Orin) | No | No | N/A | Yes |
| **RDT2** | ~7B | **No** | No | Yes (needs UMI gripper) | N/A | Yes |
| **DreamZero** | 14B | **No** | No | No (30min adapt) | 62.2% | Yes |
| **GR00T N1.5** | Large | No (needs Jetson Thor) | No | No | Needs 300+ demos | Partial |

---

## SmolVLA (Best Pretrained Foundation for SO-101)

[Blog](https://huggingface.co/blog/smolvla) | [Paper](https://arxiv.org/html/2506.01844v1) | [Docs](https://huggingface.co/docs/lerobot/en/smolvla)

### Why It's Special
- **450M params** -- fits on Jetson Orin Nano (~1.5-2GB inference memory)
- **Pretrained on 487 SO-100 community datasets** (10M frames, 22.9K episodes)
- The SO-101 shares the same 6-DOF + gripper action space as SO-100
- Pretraining gives a **+26.6% absolute improvement** when fine-tuning (78.3% vs 51.7%)
- Language-conditioned: can take natural language task descriptions
- Async inference: 30% faster response, 2x task throughput

### Why It Does NOT Work Zero-Shot (Confirmed by Community)
- [Issue #2374](https://github.com/huggingface/lerobot/issues/2374): Actions output in range [-5, 5] but robot expects [-100, 100]. Robot "freezes and barely fluctuates"
- [Issue #2210](https://github.com/huggingface/lerobot/issues/2210): `AssertionError: mean is infinity` -- normalization stats missing from base checkpoint
- A community member ([Beegbrain](https://huggingface.co/blog/Beegbrain/daily-robotics-june-2)) confirmed "LeRobot doesn't natively support zero-shot inference with SmolVLA"
- The official docs state: "SmolVLA is a base model, so fine-tuning on your own data is required"

### HACKATHON WARNING: SmolVLA Has Poor Real-World Hackathon Results
Despite strong paper benchmarks, **SmolVLA performed poorly at actual hackathons:**
- Multiple teams reported it failed or underperformed ACT
- GitHub issues document widespread problems: 0% success rates after fine-tuning
- Issues: [#2107](https://github.com/huggingface/lerobot/issues/2107), [#1369](https://github.com/huggingface/lerobot/issues/1369), [#1239](https://github.com/huggingface/lerobot/issues/1239)
- It's more sensitive to hyperparameters and data quality than ACT
- Under hackathon time pressure, this is risky

### Real-World Benchmarks (After Fine-Tuning)

| Task | SmolVLA (0.45B) | Pi0 (3.5B) | ACT |
|------|-----------------|------------|-----|
| Pick-Place | 75% | 100% | 70% |
| Stacking | 90% | 40% | 50% |
| Sorting | 70% | 45% | 25% |
| **Average** | **78.3%** | **61.7%** | **48.3%** |

SO-101 Lego Task (not in pretraining): 90% in-distribution, 50% out-of-distribution

### Fine-Tuning Command
```bash
lerobot-train \
  --policy.type=smolvla \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --output_dir=outputs/smolvla_task \
  --policy.device=cuda \
  --batch_size=16
```
[Free Colab Notebook](https://colab.research.google.com/github/huggingface/notebooks/blob/main/lerobot/training-smolvla.ipynb)

---

## ACT -- THE PROVEN HACKATHON WINNER

**Every winning or top-placing hackathon team used ACT.** This is the most important finding.

### Hackathon Track Record
- **1st US / 2nd Global (Worldwide Hackathon):** ACT for shirt folding + medicine sorting (50 demos, 70-85% success)
- **Ninja Shirt Folding (LA):** ACT with 85 demos on dual SO-100 arms
- **LeCopain (2nd Mistral Hackathon):** Custom ACT for Guess Who board game (96 demos)
- **Tic-Tac-Toe Robot:** ACT on SO-100 with 50 demos
- **Every GR00T N1.5 project** at GOSIM hackathon also used ACT-style imitation

### Why ACT Wins at Hackathons
- **Fastest to train:** ~2-3 hours on A100, ~6 hours on RTX 3060
- **Most reliable:** Well-understood, fewer hyperparameter surprises
- **Smallest model:** ~10M params, runs at 30+ FPS on anything
- **Best documented:** Extensive community guides and examples
- **50 demos is enough** for simple tasks; 150 for robust performance

### ACT Configuration Tips (from hackathon winners)
- Chunk size: 50 steps (~1.66s prediction horizon)
- Action steps: 15
- Disable KL weight / style encoding for simple demonstrations
- Top-down + front camera works best
- Add friction tape to gripper tips

---

## Pi0 / Pi0.5 (Cloud Inference Only)

[Pi0 Docs](https://huggingface.co/docs/lerobot/pi0) | [Pi0.5 Docs](https://huggingface.co/docs/lerobot/en/pi05)

### Architecture
- **3.3B params** (PaliGemma 3B VLM + ~300M Action Expert)
- Flow matching action prediction, H=50 future actions per forward pass
- Pretrained on 8+ robot platforms (UR5e, Franka, Trossen, ARX, etc.)
- **SO-100/SO-101 NOT in pretraining data**

### Pi0 Independent Evaluation (UPenn GRASP Lab)
[Source](https://penn-pal-lab.github.io/Pi0-Experiment-in-the-Wild/)
- **20-50% success on simple tasks** out of the box (no fine-tuning)
- Example: "Place the can into the purple box" = 16.7% success
- Prompt-sensitive, struggles with fine-grained manipulation
- **Not reliable enough for hackathon demo without fine-tuning**

### Pi0.5 -- Kitchen Cleaning Myth
Pi0.5's impressive demos (cleaning kitchens, folding laundry) were on **Physical Intelligence's own proprietary hardware** ($50K+ custom mobile manipulators), NOT on SO-101/LeKiwi. The open-source `lerobot/pi05_base` is a base model for fine-tuning with fewer capabilities than the full version.

### Fine-Tuning Data Needed
- Physical Intelligence states: "1-20 hours of demonstration data sufficient"
- Practical minimum: ~50 episodes
- Recommended: 100-500+ episodes

### Pi0.5 LIBERO Benchmarks (After Fine-Tuning)

| Benchmark | LeRobot | OpenPI Reference |
|-----------|---------|-----------------|
| Libero Spatial | 97.0% | 98.8% |
| Libero Object | 99.0% | 98.2% |
| Libero Goal | 98.0% | 98.0% |
| Libero 10 | 96.0% | 92.4% |
| **Average** | **97.5%** | **96.85%** |

### Cloud Inference Architecture
```
Cloud GPU (Verda, Lambda, etc.)          Jetson Orin Nano
┌──────────────────────────┐              ┌─────────────────────┐
│  Pi0.5 Model (3.3B)      │◄──WebSocket─►│  Motor Control Loop │
│  - Receives camera frame  │              │  - 30Hz servo loop  │
│  - Returns 50 actions     │              │  - Action buffer    │
│  (action chunking)        │              │  - Camera capture   │
└──────────────────────────┘              └─────────────────────┘
```
Action chunking: 50 actions per forward pass = ~1.5s of buffered actions, tolerates 100-200ms latency.

**No hackathon team has successfully used cloud inference for Pi0/Pi0.5.** All winning teams used local inference with lighter models (ACT).

### Fine-Tune Commands
```bash
# Pi0
lerobot-train \
  --policy.type=pi0 \
  --policy.pretrained_path=lerobot/pi0_base \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --policy.device=cuda \
  --policy.compile_model=true \
  --policy.gradient_checkpointing=true \
  --policy.dtype=bfloat16 \
  --batch_size=32 --steps=3000

# Memory-efficient: --policy.train_expert_only=true
```

**Checkpoints:** `lerobot/pi0_base`, `lerobot/pi0_libero`, `lerobot/pi05_base`, `lerobot/pi05_libero_finetuned`

---

## NanoVLA -- Best Edge Performance (Research Stage)

[Paper](https://arxiv.org/abs/2510.25122)

Purpose-built for **Jetson Orin Nano + SO-101**. The best performance numbers of any model on this hardware.

### Variants
| Variant | Total Params | Trainable | Backbone |
|---------|-------------|-----------|----------|
| NanoVLA-S | 161M | 52M | BERT-base + ResNet18 |
| NanoVLA-L | 520M | 52M | Qwen2.5-0.5B + ResNet18 |
| NanoVLA-R (routing) | ~296M avg | 52M | Dynamic selection |

### Performance vs Other Models (Real SO-101, After Fine-Tuning)

| Model | Avg Success (11 tasks) |
|-------|----------------------|
| ACT | Not reported |
| SmolVLA | 58.0% |
| OpenVLA | 80.4% |
| **NanoVLA-L** | **85.6%** |
| **NanoVLA-R** | **85.6%** |

### Edge Speed
- **52x faster** than 4-bit OpenVLA on Jetson
- **43.8% higher FPS** than SmolVLA on Jetson
- ~80% training time reduction vs SmolVLA on RTX 3060
- Language encoder caching saves 62% inference time

### Status
- **Not yet in LeRobot** -- research paper, code availability unclear
- Still requires fine-tuning (~50 demos per task)
- If available, this would be the best edge model for SO-101

---

## Other Models (Not Recommended for Hackathon)

### GR00T N1.5 (NVIDIA)
- Cross-embodiment, language + image input
- SO-100/101 not in pretraining -- treated as `new_embodiment`
- Needs 300+ demos and NVIDIA ecosystem (Jetson Thor)
- [SO-101 tuning guide](https://huggingface.co/blog/nvidia/gr00t-n1-5-so101-tuning)

### X-VLA
- 0.9B params, only 3M trainable via soft prompts (300x fewer than Pi0)
- Checkpoint: `lerobot/xvla-libero`
- SO-100 not in pretraining, needs domain adaptation

### Octo (27M-93M, JAX)
- Smallest model, fits easily on Jetson
- **BUT:** Not trained on SO-100/101, JAX framework (not PyTorch/LeRobot), needs ~100 demos
- Less active development since 2024
- [Project](https://octo-models.github.io/)

### CrossFormer (130M)
- Cross-embodiment with unified attention
- 73% avg success but mostly on seen embodiments
- Not tested on SO-100/101
- [Project](https://crossformer-model.github.io/)

### OpenVLA (7B) -- Too Large
- 3 FPS even on Jetson AGX Orin (64GB) with INT4 quantization
- Does NOT zero-shot generalize to unseen embodiments
- [GitHub](https://github.com/openvla/openvla)

### RDT2 (~7B) -- Best True Zero-Shot, But Wrong Hardware
- Most credible zero-shot claim: works on unseen robots via UMI gripper interface
- BUT: 7B params won't fit on Jetson, requires UMI-compatible gripper
- [Project](https://rdt-robotics.github.io/rdt2/)

### DreamZero (14B, NVIDIA)
- World Action Model (video prediction + action), not a VLA
- 2x better than VLAs, but needs 30min teleop adaptation for new robots
- 14B params, requires GPU server
- [Project](https://dreamzero0.github.io/)

---

## Community Fine-Tuned Checkpoints (Ready to Try)

These were trained by others on THEIR specific setup. They'll likely fail on your camera positions/lighting/calibration, but worth trying:

### SmolVLA for SO-100/101
- `lerobot-edinburgh-white-team/smolvla_svla_so101_pickplace` (32 downloads)
- `alexis779/so100_ball_cup_smolvla`
- `Tomas0413/so100_screw_lid_smolvla`

### ACT for SO-100/101
- `cadene/act_so100_5_lego_test_080000` (17 downloads)
- `jliu6718/lerobot-so101-act` (16 downloads)
- `satvikahuja/act_so100_test` (9 downloads)

---

## Mobile Manipulation Strategy (LeKiwi + SO-101)

For the hackathon, use a **hybrid approach**:
1. **Scripted/classical control** for LeKiwi base navigation (drive to position X)
2. **Learned policy (ACT or SmolVLA)** for arm manipulation (pick/place)
3. This decomposition is easier to debug, more reliable, and still impressive

Pi0.5 was pretrained on mobile platforms and could theoretically output wheel commands, but no hackathon team has done this successfully.

---

## HuggingFace Hub Checkpoints

- [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base)
- [lerobot/pi0_base](https://huggingface.co/lerobot/pi0_base)
- [lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base)
- [lerobot/pi0fast-base](https://huggingface.co/lerobot/pi0fast-base)
- [lerobot/xvla-libero](https://huggingface.co/lerobot/xvla-libero)
- [lerobot/xvla-base](https://huggingface.co/lerobot/xvla-base)

---

## Sources

- [SmolVLA Paper](https://arxiv.org/html/2506.01844v1) | [Blog](https://huggingface.co/blog/smolvla) | [Docs](https://huggingface.co/docs/lerobot/en/smolvla)
- [Pi0 Paper](https://arxiv.org/html/2410.24164v1) | [Pi0 in the Wild (UPenn)](https://penn-pal-lab.github.io/Pi0-Experiment-in-the-Wild/)
- [NanoVLA Paper](https://arxiv.org/abs/2510.25122)
- [Octo Project](https://octo-models.github.io/) | [Paper](https://arxiv.org/abs/2405.12213)
- [CrossFormer Project](https://crossformer-model.github.io/) | [Paper](https://arxiv.org/html/2408.11812v1)
- [OpenVLA Project](https://openvla.github.io/) | [Paper](https://arxiv.org/abs/2406.09246)
- [RDT2 Project](https://rdt-robotics.github.io/rdt2/)
- [DreamZero Project](https://dreamzero0.github.io/) | [Paper](https://arxiv.org/abs/2602.15922)
- [GR00T N1.5 SO-101 Tuning](https://huggingface.co/blog/nvidia/gr00t-n1-5-so101-tuning)
- [Sherry Chen: Training ACT on SO-101](https://huggingface.co/blog/sherryxychen/train-act-on-so-101)
- [LeRobot Hackathon Winners](https://lightning.ai/blog/lerobot-hackathon-winners)
- [SmolVLA Zero-Shot Issue #2374](https://github.com/huggingface/lerobot/issues/2374)
- [SmolVLA Normalization Issue #2210](https://github.com/huggingface/lerobot/issues/2210)
- [SmolVLA Low Success Issue #2107](https://github.com/huggingface/lerobot/issues/2107)
