# NVIDIA Jetson Orin Nano Super Developer Kit

**Price:** $249 USD | [Official Page](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/)

## Hardware Specs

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

## Carrier Board Connectivity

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

## 40-Pin GPIO Header (RPi-compatible layout)

| Interface | Details |
|-----------|---------|
| **GPIO** | Up to 12 configurable (3.3V logic) |
| **I2C** | 2x buses |
| **SPI** | 2x buses (each with CS0/CS1) |
| **UART** | 1x on header + additional on board |
| **PWM** | 2x channels |
| **I2S** | 1x audio interface |

## Software Stack (JetPack 6.x)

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

## Hardware Video Codec

| Codec | Decode | Encode |
|-------|--------|--------|
| H.265/HEVC | 4K@60 (10-bit), 8K@30 | 4K@30 |
| H.264/AVC | 4K@60 | 4K@60 |
| VP9 | 4K@60 | - |
| AV1 | 4K@60 | - |

## AI/ML Framework Support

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

## Inference Benchmarks (Approximate, TensorRT optimized, Orin Nano 8GB)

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

## Max Performance Mode

```bash
sudo nvpmodel -m 0        # Max performance mode
sudo jetson_clocks         # Lock clocks to maximum
```
