# ML Policies & Models

## Policy Comparison

| Policy | Type | Best For | Demos Needed | Training Time (1x GPU) | Inference Speed |
|--------|------|----------|-------------|----------------------|-----------------|
| **ACT** | Imitation Learning | Fine manipulation, bimanual | 50-200 | 2-8 hours | Fast (~30 FPS) |
| **Diffusion Policy** | Imitation Learning | Multi-modal tasks, pushing | 50-200 | 4-12 hours | Medium (~10-15 FPS) |
| **VQ-BeT** | Imitation Learning | Discrete/structured actions | 50-200 | 4-10 hours | Fast |
| **TD-MPC / TD-MPC2** | Model-based RL | Tasks with reward signals | RL (less demos) | Varies | Medium |
| **Pi0** | VLA (Foundation) | Language-conditioned, few-shot | 10-50 (fine-tune) | 1-4 hours (fine-tune) | Slow (~2-5 FPS) |

## Complete Policy List (v0.4)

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

## ACT (Action Chunking with Transformers)

**Paper:** "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (Zhao et al., RSS 2023)

- **Architecture:** Transformer encoder-decoder with CVAE (Conditional VAE)
- **Input:** Camera images (1+ views, ResNet18 backbone) + joint positions (proprioception)
- **Output:** Chunk of K future actions (typically K=100)
- **Key advantage:** Predicts action sequences, not single steps -- handles temporal correlations, produces smooth trajectories
- **Training:** L1 reconstruction loss + KL divergence, AdamW optimizer, LR ~1e-5
- **Recommended for:** Your SO-101 setup! Best balance of simplicity and performance for single-arm manipulation

### ACT Default Configuration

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

## Diffusion Policy

**Paper:** "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion" (Chi et al., RSS 2023)

- **Architecture:** Conditional DDPM with 1D temporal UNet or Transformer backbone
- **Input:** Observation history (images + proprioception)
- **Output:** Denoised action trajectory
- **Key advantage:** Naturally handles multi-modal action distributions (multiple valid ways to solve a task)
- **Inference:** 10-100 DDIM denoising steps (can trade quality for speed)
- **Action horizon:** Predicts 16 steps, executes first 8

### Diffusion Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_train_timesteps` | 100 | Total diffusion steps |
| `beta_schedule` | squaredcos_cap_v2 | Noise schedule |
| Scheduler | DDPM or DDIM | DDIM for faster inference (10-50x speedup) |
| Inference steps | 10-50 (real-time) | Trade quality for speed |

## VQ-BeT (Vector Quantized Behavior Transformer)

**Paper:** "Behavior Generation with Latent Actions" (Lee et al., ICML 2024)

- **Two-stage training:**
  1. VQ-VAE learns discrete action codebook from demonstrations
  2. GPT-style transformer predicts codebook indices from observations
- **Key advantage:** Discrete action tokens enable powerful autoregressive modeling

## TD-MPC / TD-MPC2

**Paper:** "TD-MPC2: Scalable, Robust World Models" (Hansen et al., ICLR 2024)

- **Architecture:** Learned world model + value function + MPPI planning
- **Type:** Model-based reinforcement learning
- **Key advantage:** Can learn from reward signals, sample efficient, supports multi-task
- **Inference:** Uses planning in learned latent space

---

## Policy Selection Guide

| Your Task | Recommended Policy | Why |
|-----------|-------------------|-----|
| Pick and place with SO-101 | **ACT** | Simple, fast, works great with 50 demos |
| Tasks with multiple valid solutions | **Diffusion Policy** | Handles multi-modal actions |
| Mobile manipulation (LeKiwi) | **ACT** or **Diffusion** | Action chunking amortizes inference cost |
| Language-conditioned tasks | **Pi0** | VLM understands natural language instructions |
| RL with reward signal | **TD-MPC2** | Model-based RL, sample efficient |
| Edge deployment on Jetson | **ACT** | Lightweight, only runs inference every N steps |

## Training Hardware Requirements

| Policy | VRAM (Training) | VRAM (Inference) |
|--------|----------------|-----------------|
| ACT | 8-12 GB | 4-6 GB |
| Diffusion Policy | 10-16 GB | 4-8 GB |
| VQ-BeT | 10-16 GB | 4-8 GB |
| TD-MPC2 | 8-16 GB | 4-8 GB |
| Pi0 | 24-48 GB | 8-16 GB |

## ACT vs VLA: When to Use What

| Aspect | ACT (Narrow) | VLA (SmolVLA/Pi0) |
|--------|-------------|-------------------|
| **Data needed** | 50-200 high-quality demos | 10-50 (fine-tune) or 50-200 (from scratch) |
| **Inference speed** | Fast (~30 FPS) | Slower (~5-15 FPS), can stutter |
| **Generalization** | Minimal -- task-specific | Better -- language conditioning, cross-task |
| **Edge deployment** | Easy (small model) | SmolVLA feasible, Pi0 needs optimization |
| **Language control** | No | Yes -- "pick up the red cup" |
| **Training time** | 2-8 hours | 1-4 hours (fine-tune) |
| **Hackathon recommendation** | Safe bet, reliable | Impressive if you can make it work |
