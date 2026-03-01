#!/usr/bin/env python3
"""
LeKiwi full controller: wheels + arm + camera.

Controls (focus the camera window):
  --- Wheels ---
  W/S       Forward / Backward
  A/D       Strafe left / right
  Z/X       Rotate left / right
  R/F       Wheel speed up / down

  --- Arm ---
  UP/DOWN   Shoulder up / down    (ID 2)
  LEFT/RIGHT  Base rotate         (ID 1)
  I/K       Elbow up / down       (ID 3)
  J/L       Wrist pitch           (ID 4)
  U/O       Wrist roll            (ID 5)
  SPACE     Toggle gripper        (ID 6)
  T/G       Arm step size up/down

  --- General ---
  Q / ESC   Quit
"""
import sys
import time
import math
import cv2
import numpy as np

from scservo_sdk import (
    PortHandler, PacketHandler, GroupSyncWrite, GroupSyncRead,
    SCS_LOBYTE, SCS_HIBYTE, COMM_SUCCESS,
)

# --- Hardware config ---
SERIAL_PORT = "/dev/ttyACM0"
BAUDRATE = 1_000_000
PROTOCOL_VER = 0

CAMERA_INDEX = 2
CAMERA_FALLBACK = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

WHEEL_IDS = [7, 8, 9]
ARM_IDS = [1, 2, 3, 4, 5, 6]

# Register addresses
ADDR_OPERATING_MODE = 33
ADDR_TORQUE_ENABLE = 40
ADDR_ACCELERATION = 41
ADDR_GOAL_POSITION = 42   # 2 bytes
ADDR_GOAL_VELOCITY = 46   # 2 bytes, sign-magnitude
ADDR_LOCK = 55
ADDR_PRESENT_POSITION = 56  # 2 bytes

MODE_POSITION = 0
MODE_VELOCITY = 1

# Arm joint limits (conservative, in servo steps 0-4095)
ARM_JOINTS = {
    1: {"name": "base",        "min": 500,  "max": 3500, "home": 2048},
    2: {"name": "shoulder",    "min": 1024, "max": 3608, "home": 2048},
    3: {"name": "elbow",       "min": 1024, "max": 3072, "home": 2048},
    4: {"name": "wrist_pitch", "min": 1024, "max": 3072, "home": 2048},
    5: {"name": "wrist_roll",  "min": 0,    "max": 4095, "home": 2048},
    6: {"name": "gripper",     "min": 1900, "max": 3100, "home": 2048},
}

# Omni kinematics
WHEEL_ANGLES_DEG = [150, 270, 30]
WHEEL_ANGLES_RAD = [math.radians(a) for a in WHEEL_ANGLES_DEG]
ROBOT_RADIUS = 1.0


def encode_speed(speed: int) -> int:
    speed = max(-3400, min(3400, speed))
    if speed < 0:
        return (1 << 15) | abs(speed)
    return abs(speed)


def omni_kinematics(vx: float, vy: float, omega: float) -> list[float]:
    speeds = []
    for angle in WHEEL_ANGLES_RAD:
        v = -math.sin(angle) * vx + math.cos(angle) * vy + omega * ROBOT_RADIUS
        speeds.append(v)
    return speeds


class LeKiwiController:
    def __init__(self):
        self.port = PortHandler(SERIAL_PORT)
        self.pkt = PacketHandler(PROTOCOL_VER)
        self.wheel_sync = None
        self.arm_sync = None

        # Wheel state
        self.speed_level = 2
        self.speed_levels = {1: 200, 2: 400, 3: 700}
        self.speed_scale = self.speed_levels[self.speed_level]

        # Arm state
        self.arm_positions = {}  # current target positions for each joint
        self.arm_step = 60       # steps per keypress
        self.arm_step_level = 2
        self.arm_step_levels = {1: 30, 2: 60, 3: 120}
        self.gripper_open = False

    def connect(self):
        if not self.port.openPort():
            print(f"ERROR: Cannot open {SERIAL_PORT}")
            print("Run: sudo chmod 666 /dev/ttyACM0")
            return False
        if not self.port.setBaudRate(BAUDRATE):
            print(f"ERROR: Cannot set baud rate {BAUDRATE}")
            return False
        print(f"Serial: {SERIAL_PORT} @ {BAUDRATE}")
        self.wheel_sync = GroupSyncWrite(self.port, self.pkt, ADDR_GOAL_VELOCITY, 2)
        self.arm_sync = GroupSyncWrite(self.port, self.pkt, ADDR_GOAL_POSITION, 2)
        return True

    def configure_wheels(self):
        for sid in WHEEL_IDS:
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_TORQUE_ENABLE, 0)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_LOCK, 0)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_OPERATING_MODE, MODE_VELOCITY)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_ACCELERATION, 30)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_LOCK, 1)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_TORQUE_ENABLE, 1)
            print(f"  Wheel {sid}: velocity mode, torque on")

    def configure_arm(self):
        # Read current positions first so we don't jerk on startup
        for sid in ARM_IDS:
            pos, result, _ = self.pkt.read2ByteTxRx(self.port, sid, ADDR_PRESENT_POSITION)
            if result == COMM_SUCCESS:
                self.arm_positions[sid] = pos
                print(f"  Arm {sid} ({ARM_JOINTS[sid]['name']}): pos={pos}")
            else:
                self.arm_positions[sid] = ARM_JOINTS[sid]["home"]
                print(f"  Arm {sid}: read failed, using home={ARM_JOINTS[sid]['home']}")

        # Set arm motors to position mode with torque
        for sid in ARM_IDS:
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_TORQUE_ENABLE, 0)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_LOCK, 0)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_OPERATING_MODE, MODE_POSITION)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_ACCELERATION, 20)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_LOCK, 1)
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_TORQUE_ENABLE, 1)

        # Command current positions so arm holds steady
        self._write_arm_positions()
        print("  Arm: position mode, torque on, holding current pose")

    def _clamp_joint(self, sid: int, value: int) -> int:
        j = ARM_JOINTS[sid]
        return max(j["min"], min(j["max"], value))

    def _write_arm_positions(self):
        for sid in ARM_IDS:
            pos = self.arm_positions[sid]
            self.arm_sync.addParam(sid, [SCS_LOBYTE(pos), SCS_HIBYTE(pos)])
        self.arm_sync.txPacket()
        self.arm_sync.clearParam()

    def move_joint(self, sid: int, delta: int):
        self.arm_positions[sid] = self._clamp_joint(
            sid, self.arm_positions[sid] + delta
        )
        self._write_arm_positions()

    def toggle_gripper(self):
        self.gripper_open = not self.gripper_open
        if self.gripper_open:
            self.arm_positions[6] = ARM_JOINTS[6]["max"]  # open
        else:
            self.arm_positions[6] = ARM_JOINTS[6]["min"]  # close
        self._write_arm_positions()

    def set_wheels(self, speeds: list[int]):
        for sid, spd in zip(WHEEL_IDS, speeds):
            raw = encode_speed(int(spd))
            self.wheel_sync.addParam(sid, [SCS_LOBYTE(raw), SCS_HIBYTE(raw)])
        self.wheel_sync.txPacket()
        self.wheel_sync.clearParam()

    def stop_wheels(self):
        self.set_wheels([0, 0, 0])

    def shutdown(self):
        self.stop_wheels()
        for sid in WHEEL_IDS + ARM_IDS:
            self.pkt.write1ByteTxRx(self.port, sid, ADDR_TORQUE_ENABLE, 0)
        self.port.closePort()
        print("All motors off, port closed.")


def open_camera():
    for idx in [CAMERA_INDEX, CAMERA_FALLBACK]:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            print(f"Camera: /dev/video{idx}")
            return cap
        cap.release()
    print("WARNING: No camera found, running without video")
    return None


def draw_hud(frame, ctrl, vx, vy, omega):
    h, w = frame.shape[:2]

    # Wheel speed
    wlabels = {1: "SLOW", 2: "MED", 3: "FAST"}
    wcolors = {1: (0, 255, 0), 2: (0, 200, 255), 3: (0, 0, 255)}
    cv2.putText(frame, f"Wheels: {wlabels[ctrl.speed_level]}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, wcolors[ctrl.speed_level], 2)

    # Arm step size
    alabels = {1: "FINE", 2: "MED", 3: "COARSE"}
    cv2.putText(frame, f"Arm: {alabels[ctrl.arm_step_level]}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 100), 2)

    # Gripper state
    gtext = "OPEN" if ctrl.gripper_open else "CLOSED"
    gcolor = (0, 255, 0) if ctrl.gripper_open else (0, 100, 255)
    cv2.putText(frame, f"Grip: {gtext}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, gcolor, 2)

    # Arm joint positions
    y = 130
    for sid in ARM_IDS:
        name = ARM_JOINTS[sid]["name"]
        pos = ctrl.arm_positions.get(sid, 0)
        cv2.putText(frame, f"{sid}:{name}={pos}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        y += 18

    # Direction indicator
    cx, cy = w - 60, h - 60
    cv2.circle(frame, (cx, cy), 40, (100, 100, 100), 2)
    if vx != 0 or vy != 0:
        dx, dy = int(vx * 30), int(-vy * 30)
        cv2.arrowedLine(frame, (cx, cy), (cx + dx, cy + dy), (0, 255, 0), 3)
    if omega != 0:
        cv2.putText(frame, "CCW" if omega > 0 else "CW", (cx - 15, cy - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)

    # Controls
    cv2.putText(frame, "WASD:drive Z/X:rotate  Arrows:base/shoulder  I/K:elbow  J/L:wrist  U/O:roll  SPACE:grip  Q:quit",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (180, 180, 180), 1)
    return frame


def main():
    ctrl = LeKiwiController()
    if not ctrl.connect():
        sys.exit(1)

    ctrl.configure_wheels()
    ctrl.configure_arm()
    cap = open_camera()

    print("\n--- LeKiwi + Arm Ready ---")
    print("WASD=drive, Arrows=base/shoulder, I/K=elbow, J/L=wrist pitch")
    print("U/O=wrist roll, SPACE=gripper, R/F=wheel speed, T/G=arm step, Q=quit\n")

    vx, vy, omega = 0.0, 0.0, 0.0

    try:
        while True:
            if cap is not None:
                ret, frame = cap.read()
                if not ret:
                    frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)
            else:
                frame = np.zeros((CAMERA_HEIGHT, CAMERA_WIDTH, 3), dtype=np.uint8)

            frame = draw_hud(frame, ctrl, vx, vy, omega)
            cv2.imshow("LeKiwi", frame)

            key = cv2.waitKey(30) & 0xFF
            vx, vy, omega = 0.0, 0.0, 0.0
            step = ctrl.arm_step

            if key == ord('q') or key == 27:
                break

            # --- Wheels ---
            elif key == ord('w'):
                vy = 1.0
            elif key == ord('s'):
                vy = -1.0
            elif key == ord('a'):
                vx = -1.0
            elif key == ord('d'):
                vx = 1.0
            elif key == ord('z'):
                omega = 1.0
            elif key == ord('x'):
                omega = -1.0
            elif key == ord('r'):
                ctrl.speed_level = min(3, ctrl.speed_level + 1)
                ctrl.speed_scale = ctrl.speed_levels[ctrl.speed_level]
            elif key == ord('f'):
                ctrl.speed_level = max(1, ctrl.speed_level - 1)
                ctrl.speed_scale = ctrl.speed_levels[ctrl.speed_level]

            # --- Arm step size ---
            elif key == ord('t'):
                ctrl.arm_step_level = min(3, ctrl.arm_step_level + 1)
                ctrl.arm_step = ctrl.arm_step_levels[ctrl.arm_step_level]
            elif key == ord('g'):
                ctrl.arm_step_level = max(1, ctrl.arm_step_level - 1)
                ctrl.arm_step = ctrl.arm_step_levels[ctrl.arm_step_level]

            # --- Arm joints ---
            # Arrow keys: OpenCV keycodes on Linux
            elif key == 81 or key == 2:   # LEFT arrow - base rotate left
                ctrl.move_joint(1, -step)
            elif key == 83 or key == 3:   # RIGHT arrow - base rotate right
                ctrl.move_joint(1, step)
            elif key == 82 or key == 0:   # UP arrow - shoulder up
                ctrl.move_joint(2, step)
            elif key == 84 or key == 1:   # DOWN arrow - shoulder down
                ctrl.move_joint(2, -step)
            elif key == ord('i'):         # elbow up
                ctrl.move_joint(3, step)
            elif key == ord('k'):         # elbow down
                ctrl.move_joint(3, -step)
            elif key == ord('j'):         # wrist pitch one way
                ctrl.move_joint(4, -step)
            elif key == ord('l'):         # wrist pitch other way
                ctrl.move_joint(4, step)
            elif key == ord('u'):         # wrist roll left
                ctrl.move_joint(5, -step)
            elif key == ord('o'):         # wrist roll right
                ctrl.move_joint(5, step)
            elif key == ord(' '):         # toggle gripper
                ctrl.toggle_gripper()

            # Drive wheels
            wheel_speeds = omni_kinematics(vx, vy, omega)
            wheel_cmds = [int(s * ctrl.speed_scale) for s in wheel_speeds]
            ctrl.set_wheels(wheel_cmds)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        ctrl.shutdown()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("Bye!")


if __name__ == "__main__":
    main()
