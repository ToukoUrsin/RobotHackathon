# Tips & Common Pitfalls

## Hardware Pitfalls

- **Servo ID conflicts:** Ensure each servo has a unique ID before assembly
- **USB port reassignment:** Linux may reassign /dev/ttyACM* on reboot -- use udev rules to fix
- **Camera index changes:** Multiple USB cameras may swap indices between boots
- **Power brownouts:** Insufficient power supply causes servo glitches under load -- use 12V 5A minimum
- **Recalibrate after reassembly:** Always recalibrate if servos are replaced or arm is reassembled
- **Linux USB permissions:** Run `sudo chmod 666 /dev/ttyACM*` if you get permission errors

## Training Tips

- **Start with ACT** -- most reliable for beginners
- **Single GPU is sufficient** (RTX 3090/4090 recommended, 8GB minimum)
- **Monitor with WandB** -- add `--wandb.enable=true --wandb.project=hackathon`
- **100K training steps** is a good starting point for ACT
- **Check data quality first** -- use `lerobot visualize_dataset` before training
- **Action chunking advantage:** ACT only needs inference every ~10 frames, making it ideal for Jetson deployment

## Jetson Tips

- **Always boot from NVMe SSD** -- microSD is too slow for ML workloads
- **Use `jetson-containers`** to avoid dependency hell
- **TensorRT is your best friend** -- always convert models for deployment
- **8GB RAM is the main constraint** -- monitor memory with `jtop`
- **CSI cameras have lower latency** than USB cameras and use dedicated ISP
- **Set max performance mode** before benchmarking

## LeKiwi Specific

- **Ensure Pi and laptop are on the same Wi-Fi network**
- **Check IP address** with `hostname -I` on the Pi
- **Install SSH** on Pi if not already enabled: `sudo raspi-config` -> Interfacing Options -> SSH
- **Wheel motors don't need calibration** -- only the arm does
- **Motor IDs for wheels must be 7, 8, 9** (after arm IDs 1-6)
- **Keyboard controls (WASD/ZX) require terminal focus** on Linux, may need `$DISPLAY` set
