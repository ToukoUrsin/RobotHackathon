# Jetson Edge Deployment

## Architecture

```
Camera(s) -> USB/CSI -> Observation preprocessing
    |
    v
Policy Inference (PyTorch / TensorRT) -> Action prediction
    |
    v
Serial -> Motor Control Board -> SO-101 Servos + LeKiwi Wheels
```

## Expected Inference Performance

| Policy | Orin Nano 8GB | Orin Nano Super |
|--------|--------------|-----------------|
| ACT | ~15-30 FPS | ~25-45 FPS |
| Diffusion Policy (DDIM 10 steps) | ~5-15 FPS | ~8-20 FPS |
| Pi0 | ~2-5 FPS | ~3-8 FPS |

> ACT with action chunking only needs inference every N steps (e.g., every 10 frames), giving plenty of time per forward pass.

## VLA Feasibility Matrix (Jetson Orin Nano)

| Model | Params | Fits in 8GB? | Inference Speed | Recommended? |
|-------|--------|-------------|-----------------|-------------|
| **ACT** | ~50M | Yes, easily | ~30 FPS | Best for reliability |
| **SmolVLA** | 450M | Yes | ~10-15 FPS | Best VLA for Jetson |
| **NanoVLA** | <100M | Yes, easily | 52x faster than SOTA | Best if available |
| **X-VLA** | 0.9B | Tight (needs quant) | ~5-10 FPS | Possible with INT8 |
| **Pi0** | 3.3B | No (needs quant) | ~2-5 FPS | Difficult |
| **GR00T N1.5** | 3B | No | N/A | Needs AGX Orin/Thor |
| **OpenVLA** | 7B | No | N/A | Not feasible |

## Optimization Techniques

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

## Jetson Setup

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

## Monitoring

```bash
pip install jetson-stats
jtop  # Real-time GPU/CPU/memory/temp/power monitoring
```
