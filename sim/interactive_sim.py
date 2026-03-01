"""Interactive MuJoCo simulation for LeKiwi (SO-100 arm + omni base).

Controls (all keys avoid MuJoCo viewer conflicts):

  Arm:
    [ / ]       Select joint (cycles through 6 joints)
    Up / Down   Move selected joint +/-
    - / =       Gripper close / open

  Mobile base:
    Left/Right  Strafe
    , / .       Forward / Backward
    ; / '       Rotate left / right

  VLA autopilot:
    Enter       Toggle SmolVLA autopilot on/off
    Page Up     Cycle task prompt
    Page Down   Save camera frames to disk

  Other:
    Backspace   Reset to home position
    Esc         Quit
"""

import argparse
import base64
import io
import os
import sys
import time
import traceback
import numpy as np
import mujoco
import mujoco.viewer

# Force unbuffered output so we can see prints in background mode
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCENE_XML = os.path.join(_SCRIPT_DIR, "lekiwi/packages/lekiwi_sim/lekiwi_sim/assets/scene.xml")

ARM_STEP = 0.05
WHEEL_VEL = 1.5
BASE_IMPULSE_STEPS = 50

IDX_WHEEL_LEFT = 0
IDX_WHEEL_RIGHT = 1
IDX_WHEEL_BACK = 2
IDX_ARM_START = 3

ARM_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist Pitch", "Wrist Roll", "Gripper"]
HOME_ARM = np.array([0.0, 0.0, 0.0, 1.57, -1.57, 0.0])

OMNI_MIX = np.array([
    [-1.0, -1.0,  1.0],
    [-1.0,  1.0,  1.0],
    [ 1.0,  0.0,  1.0],
]) * WHEEL_VEL

# GLFW key codes (non-conflicting with MuJoCo viewer)
KEY_UP = 265
KEY_DOWN = 264
KEY_LEFT = 263
KEY_RIGHT = 262
KEY_LBRACKET = 91    # [
KEY_RBRACKET = 93    # ]
KEY_MINUS = 45       # -
KEY_EQUAL = 61       # =
KEY_COMMA = 44       # ,
KEY_PERIOD = 46      # .
KEY_SEMICOLON = 59   # ;
KEY_APOSTROPHE = 39  # '
KEY_BACKSPACE = 259
KEY_ESCAPE = 256
KEY_ENTER = 257
KEY_PAGEUP = 266
KEY_PAGEDOWN = 267


class VLAClient:
    """Client for remote SmolVLA inference server."""

    def __init__(self, server_url):
        import requests
        self.url = server_url.rstrip("/")
        self.session = requests.Session()
        self.task = "pick up the red cube"
        self.action_queue = []

        resp = self.session.get(f"{self.url}/health", timeout=5)
        resp.raise_for_status()
        print(f"  VLA server connected: {self.url}")

    def _encode_image(self, img_array):
        from PIL import Image
        img = Image.fromarray(img_array)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def predict(self, images, state):
        encoded_images = {name: self._encode_image(img) for name, img in images.items()}
        resp = self.session.post(
            f"{self.url}/predict",
            json={"images": encoded_images, "state": state.tolist(), "task": self.task},
            timeout=30,
        )
        resp.raise_for_status()
        return np.array(resp.json()["action"], dtype=np.float32)

    def reset(self):
        self.action_queue.clear()
        try:
            self.session.post(f"{self.url}/reset", timeout=5)
        except Exception:
            pass


class InteractiveSim:
    def __init__(self, vla_server=None):
        self.model = mujoco.MjModel.from_xml_path(SCENE_XML)
        self.data = mujoco.MjData(self.model)

        self.arm_targets = HOME_ARM.copy()
        self.selected_joint = 0
        self.base_cmd = np.zeros(3)
        self.base_impulse_remaining = 0

        self._front_renderer = None
        self._wrist_renderer = None
        self.frame_count = 0

        # VLA
        self.vla = None
        self.vla_active = False
        self.vla_action_queue = []
        self.vla_steps_per_action = 5
        self.vla_step_counter = 0
        if vla_server:
            try:
                self.vla = VLAClient(vla_server)
            except Exception as e:
                print(f"  VLA server not available: {e}")

        # Settle
        self._apply_controls()
        for _ in range(200):
            mujoco.mj_step(self.model, self.data)

        print(__doc__)
        self._print_state()
        if self.vla:
            print(f"  VLA ready! Press ENTER to toggle autopilot.")
            print(f"  Current task: \"{self.vla.task}\"")

    def _apply_controls(self):
        for i, val in enumerate(self.arm_targets):
            self.data.ctrl[IDX_ARM_START + i] = val

        if self.base_impulse_remaining > 0:
            wheel_vels = OMNI_MIX @ self.base_cmd
            self.data.ctrl[IDX_WHEEL_LEFT] = wheel_vels[0]
            self.data.ctrl[IDX_WHEEL_RIGHT] = wheel_vels[1]
            self.data.ctrl[IDX_WHEEL_BACK] = wheel_vels[2]
            self.base_impulse_remaining -= 1
        else:
            self.data.ctrl[:3] = 0

    def _clamp_arm_targets(self):
        for i in range(6):
            lo, hi = self.model.actuator_ctrlrange[IDX_ARM_START + i]
            self.arm_targets[i] = np.clip(self.arm_targets[i], lo, hi)

    def _print_state(self):
        mode = "VLA" if self.vla_active else "MANUAL"
        parts = []
        for i in range(6):
            marker = ">" if i == self.selected_joint else " "
            parts.append(f"{marker}{ARM_NAMES[i]}={self.arm_targets[i]:+.2f}")
        print(f"  [{mode}] {' | '.join(parts)}")

    def get_camera_images(self):
        if self._front_renderer is None:
            self._front_renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._wrist_renderer = mujoco.Renderer(self.model, height=480, width=640)
        images = {}
        self._front_renderer.update_scene(self.data, camera="front")
        images["front"] = self._front_renderer.render().copy()
        self._wrist_renderer.update_scene(self.data, camera="wrist")
        images["wrist"] = self._wrist_renderer.render().copy()
        return images

    def save_frame(self):
        from PIL import Image
        os.makedirs(os.path.join(_SCRIPT_DIR, "frames"), exist_ok=True)
        images = self.get_camera_images()
        for name, img in images.items():
            path = os.path.join(_SCRIPT_DIR, "frames", f"frame_{self.frame_count:04d}_{name}.png")
            Image.fromarray(img).save(path)
            print(f"  Saved {path}")
        self.frame_count += 1

    def _get_arm_state(self):
        state = np.zeros(6, dtype=np.float32)
        joint_names = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll", "Jaw"]
        for i, name in enumerate(joint_names):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                state[i] = self.data.qpos[self.model.jnt_qposadr[jid]]
        return state

    def _vla_step(self):
        if not self.vla or not self.vla_active:
            return

        if self.vla_action_queue:
            self.vla_step_counter += 1
            if self.vla_step_counter >= self.vla_steps_per_action:
                self.vla_step_counter = 0
                self.vla_action_queue.pop(0)
                if self.vla_action_queue:
                    self.arm_targets = self.vla_action_queue[0][:6].copy()
                    self._clamp_arm_targets()
            return

        try:
            images = self.get_camera_images()
            state = self._get_arm_state()
            print("  VLA: querying model...")
            action = self.vla.predict(images, state)

            if action.ndim == 1:
                self.vla_action_queue = [action]
            else:
                self.vla_action_queue = list(action)

            if self.vla_action_queue:
                self.arm_targets = self.vla_action_queue[0][:6].copy()
                self._clamp_arm_targets()
                self._print_state()
                print(f"  VLA: got {len(self.vla_action_queue)} action(s)")
        except Exception as e:
            print(f"  VLA error: {e}")
            self.vla_active = False
            print("  VLA disabled due to error")

    def handle_key(self, key):
        # --- VLA controls ---
        if key == KEY_ENTER and self.vla:
            self.vla_active = not self.vla_active
            if self.vla_active:
                self.vla_action_queue.clear()
                self.vla.reset()
                print(f"  >>> VLA AUTOPILOT ON - task: \"{self.vla.task}\"")
            else:
                self.vla_action_queue.clear()
                print("  >>> VLA OFF - manual control")
            return True

        if key == KEY_PAGEUP and self.vla:
            tasks = [
                "pick up the red cube",
                "pick up the blue cube",
                "pick up the green cube",
                "push the red cube forward",
                "stack the cubes",
            ]
            idx = tasks.index(self.vla.task) if self.vla.task in tasks else -1
            self.vla.task = tasks[(idx + 1) % len(tasks)]
            self.vla_action_queue.clear()
            print(f"  Task: \"{self.vla.task}\"")
            return True

        if key == KEY_PAGEDOWN:
            self.save_frame()
            return True

        # --- Any manual input disables VLA ---
        manual_keys = {KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT,
                       KEY_COMMA, KEY_PERIOD, KEY_SEMICOLON, KEY_APOSTROPHE,
                       KEY_MINUS, KEY_EQUAL}
        if self.vla_active and key in manual_keys:
            self.vla_active = False
            self.vla_action_queue.clear()
            print("  VLA overridden - manual control")

        # --- Joint selection ---
        if key == KEY_RBRACKET:  # ]
            self.selected_joint = (self.selected_joint + 1) % 6
            print(f"  Selected: {ARM_NAMES[self.selected_joint]}")
            return True
        if key == KEY_LBRACKET:  # [
            self.selected_joint = (self.selected_joint - 1) % 6
            print(f"  Selected: {ARM_NAMES[self.selected_joint]}")
            return True

        # --- Selected joint movement ---
        if key == KEY_UP:
            self.arm_targets[self.selected_joint] += ARM_STEP
            self._clamp_arm_targets()
            self._print_state()
        elif key == KEY_DOWN:
            self.arm_targets[self.selected_joint] -= ARM_STEP
            self._clamp_arm_targets()
            self._print_state()

        # --- Gripper shortcut ---
        elif key == KEY_EQUAL:  # = (open)
            self.arm_targets[5] += ARM_STEP * 2
            self._clamp_arm_targets()
            print(f"  Gripper: {self.arm_targets[5]:+.2f}")
        elif key == KEY_MINUS:  # - (close)
            self.arm_targets[5] -= ARM_STEP * 2
            self._clamp_arm_targets()
            print(f"  Gripper: {self.arm_targets[5]:+.2f}")

        # --- Base movement ---
        elif key == KEY_COMMA:  # , = forward
            self.base_cmd = np.array([1.0, 0.0, 0.0])
            self.base_impulse_remaining = BASE_IMPULSE_STEPS
            print("  Base: Forward")
        elif key == KEY_PERIOD:  # . = backward
            self.base_cmd = np.array([-1.0, 0.0, 0.0])
            self.base_impulse_remaining = BASE_IMPULSE_STEPS
            print("  Base: Back")
        elif key == KEY_LEFT:
            self.base_cmd = np.array([0.0, -1.0, 0.0])
            self.base_impulse_remaining = BASE_IMPULSE_STEPS
            print("  Base: Strafe L")
        elif key == KEY_RIGHT:
            self.base_cmd = np.array([0.0, 1.0, 0.0])
            self.base_impulse_remaining = BASE_IMPULSE_STEPS
            print("  Base: Strafe R")
        elif key == KEY_SEMICOLON:  # ;
            self.base_cmd = np.array([0.0, 0.0, -1.0])
            self.base_impulse_remaining = BASE_IMPULSE_STEPS
            print("  Base: Rotate L")
        elif key == KEY_APOSTROPHE:  # '
            self.base_cmd = np.array([0.0, 0.0, 1.0])
            self.base_impulse_remaining = BASE_IMPULSE_STEPS
            print("  Base: Rotate R")

        # --- Reset ---
        elif key == KEY_BACKSPACE:
            self.arm_targets = HOME_ARM.copy()
            self.base_cmd[:] = 0
            self.base_impulse_remaining = 0
            self.selected_joint = 0
            self.vla_action_queue.clear()
            print("  Reset to home")
            self._print_state()

        elif key == KEY_ESCAPE:
            return False

        return True

    def run(self):
        running = True
        keys_pressed = []

        def on_key(keycode):
            keys_pressed.append(keycode)

        with mujoco.viewer.launch_passive(
            self.model, self.data,
            key_callback=on_key,
        ) as viewer:
            viewer.cam.azimuth = 150
            viewer.cam.elevation = -25
            viewer.cam.distance = 0.8
            viewer.cam.lookat[:] = [0.1, 0.0, 0.1]

            print("\nSimulation running! Click the viewer window to capture keys.\n")

            render_dt = 1.0 / 15.0
            physics_dt = self.model.opt.timestep
            steps_per_frame = max(1, int(render_dt / physics_dt))

            while viewer.is_running() and running:
                try:
                    frame_start = time.time()

                    while keys_pressed:
                        key = keys_pressed.pop(0)
                        if not self.handle_key(key):
                            running = False
                            break

                    self._vla_step()
                    self._apply_controls()
                    for _ in range(steps_per_frame):
                        mujoco.mj_step(self.model, self.data)

                    viewer.sync()

                    elapsed = time.time() - frame_start
                    if elapsed < render_dt:
                        time.sleep(render_dt - elapsed)

                except Exception as e:
                    print(f"  Error in main loop: {e}")
                    traceback.print_exc()
                    time.sleep(0.1)  # prevent error spam


def main():
    parser = argparse.ArgumentParser(description="Interactive LeKiwi MuJoCo sim")
    parser.add_argument("--vla-server", type=str, default=None,
                        help="SmolVLA server URL (e.g. http://135.181.63.221:5000)")
    args = parser.parse_args()

    try:
        InteractiveSim(vla_server=args.vla_server).run()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

    print("Simulation ended cleanly.")


if __name__ == "__main__":
    main()
