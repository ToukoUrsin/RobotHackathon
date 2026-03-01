# LeKiwi Mobile Robot

**Docs:** [HuggingFace LeKiwi Guide](https://huggingface.co/docs/lerobot/en/lekiwi) | **Hardware repo:** [SIGRobotics-UIUC/LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi)

## Overview

LeKiwi is a low-cost, open-source omnidirectional mobile base with an SO-100/SO-101 arm mounted on top. It creates a full **mobile manipulator** -- a robot that can both drive around and pick things up.

## Hardware Specs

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

## Teleoperation Controls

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

## Speed Modes

| Mode | Linear Speed | Rotation Speed |
|------|-------------|----------------|
| Fast | 0.4 m/s | 90 deg/s |
| Medium | 0.25 m/s | 60 deg/s |
| Slow | 0.1 m/s | 30 deg/s |

## Architecture (Wireless Version)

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
