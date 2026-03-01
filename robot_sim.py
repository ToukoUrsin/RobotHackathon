"""MuJoCo simulation robot interface.

Provides high-level methods for the Gemini brain to control:
move, turn, capture camera, grab (ACT model or IK fallback), place_in_box, throw.
"""
import io
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import base64
import requests
from config import (
    SCENE_XML, PHYSICS_DT, STEPS_PER_FRAME,
    ARM_CTRL_START, ARM_QPOS_START, ARM_DOF_START,
    ARM_JOINT_NAMES, ARM_HOME, GRIPPER_OPEN, GRIPPER_CLOSED,
    WHEEL_VEL, OMNI_MIX, HOLD_POSITION,
    CAMERA_WIDTH, CAMERA_HEIGHT,
    ACT_CHECKPOINT, ACT_N_ACTION_STEPS, ACT_MAX_FRAMES, ACT_SERVER_URL,
)


class SimRobot:
    def __init__(self, headless=False):
        self.model = mujoco.MjModel.from_xml_path(SCENE_XML)
        self.data = mujoco.MjData(self.model)
        self.headless = headless
        self.viewer = None

        # Renderers for camera capture
        self._front_renderer = mujoco.Renderer(self.model, CAMERA_HEIGHT, CAMERA_WIDTH)
        self._wrist_renderer = mujoco.Renderer(self.model, CAMERA_HEIGHT, CAMERA_WIDTH)

        # IK target body
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")

        # Cube body IDs for detection
        self.cube_ids = {}
        for name in ["red_cube", "green_cube", "blue_cube"]:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                self.cube_ids[name] = bid

        # Navigation calibration (cm per physics-step, deg per physics-step)
        self._cm_per_step = None
        self._deg_per_step = None

        # ACT model (lazy-loaded)
        self._act_policy = None
        self._act_loaded = False

        # Virtual weld: which cube is "held" and its offset from end-effector
        self._held_cube_name = None
        self._held_cube_bid = None
        self._held_offset = None  # offset from ee_pos

        # Initialize
        self._reset_arm()
        self._settle(500)
        self._calibrate_navigation()

        # Launch viewer if not headless
        if not headless:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.cam.azimuth = 150
            self.viewer.cam.elevation = -25
            self.viewer.cam.distance = 0.8
            self.viewer.cam.lookat[:] = [0.1, 0.0, 0.1]

    def _reset_arm(self):
        self.data.ctrl[ARM_CTRL_START:ARM_CTRL_START + 6] = ARM_HOME.copy()

    def _settle(self, steps=200):
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def _sync_viewer(self):
        if self.viewer and self.viewer.is_running():
            self.viewer.sync()

    def _step_n(self, n, sync_interval=50):
        """Step physics n times, syncing viewer periodically."""
        for i in range(n):
            mujoco.mj_step(self.model, self.data)
            self._update_held_cube()
            if (i + 1) % sync_interval == 0:
                self._sync_viewer()
        self._sync_viewer()

    def _attach_cube(self, name: str, bid: int):
        """Virtually weld a cube to the end-effector."""
        self._held_cube_name = name
        self._held_cube_bid = bid
        # Store offset from ee to cube center
        ee_pos = self.data.xpos[self.ee_id].copy()
        cube_pos = self.data.xpos[bid].copy()
        self._held_offset = cube_pos - ee_pos

    def _detach_cube(self):
        """Release the virtually-welded cube."""
        self._held_cube_name = None
        self._held_cube_bid = None
        self._held_offset = None

    def _update_held_cube(self):
        """Move the held cube to follow the end-effector."""
        if self._held_cube_bid is None:
            return
        ee_pos = self.data.xpos[self.ee_id].copy()
        target = ee_pos + self._held_offset
        # Find the cube's free joint qpos address
        cube_jnt = self.model.body_jntadr[self._held_cube_bid]
        if cube_jnt < 0:
            return
        qadr = self.model.jnt_qposadr[cube_jnt]
        self.data.qpos[qadr:qadr + 3] = target
        self.data.qvel[self.model.jnt_dofadr[cube_jnt]:self.model.jnt_dofadr[cube_jnt] + 6] = 0

    def _get_base_pos(self):
        """Get base XY position from the free joint."""
        return self.data.qpos[0:2].copy()

    def _get_base_yaw(self):
        """Get base yaw from quaternion (qpos[3:7])."""
        quat = self.data.qpos[3:7]
        # yaw from quaternion: atan2(2*(qw*qz + qx*qy), 1 - 2*(qy^2 + qz^2))
        qw, qx, qy, qz = quat
        return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))

    def _calibrate_navigation(self):
        """Measure actual movement per step for precise navigation."""
        # Save state
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        ctrl_save = self.data.ctrl.copy()

        # Measure forward speed (toward +X, which is strafe [0,-1,0] in wheel space)
        start_pos = self._get_base_pos()
        wheel_vels = OMNI_MIX @ np.array([0.0, -1.0, 0.0])
        self.data.ctrl[0:3] = wheel_vels
        test_steps = 200
        for _ in range(test_steps):
            mujoco.mj_step(self.model, self.data)
        end_pos = self._get_base_pos()
        dist_m = np.linalg.norm(end_pos - start_pos)
        self._cm_per_step = (dist_m * 100.0) / test_steps

        # Restore and measure rotation
        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        self.data.ctrl[:] = ctrl_save
        mujoco.mj_forward(self.model, self.data)

        start_yaw = self._get_base_yaw()
        wheel_vels = OMNI_MIX @ np.array([0.0, 0.0, 1.0])
        self.data.ctrl[0:3] = wheel_vels
        for _ in range(test_steps):
            mujoco.mj_step(self.model, self.data)
        end_yaw = self._get_base_yaw()
        dyaw = np.degrees(end_yaw - start_yaw)
        self._deg_per_step = abs(dyaw) / test_steps

        # Restore
        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        self.data.ctrl[:] = ctrl_save
        self.data.ctrl[0:3] = 0
        mujoco.mj_forward(self.model, self.data)

        print(f"[Nav calibration] {self._cm_per_step:.4f} cm/step, "
              f"{self._deg_per_step:.4f} deg/step")

    # ── High-level skills ───────────────────────────────────────────────────

    def move(self, distance_cm: float) -> dict:
        """Drive forward (positive) or backward (negative) by distance_cm."""
        if abs(distance_cm) < 0.5:
            return {"status": "ok", "actual_cm": 0}

        direction = 1.0 if distance_cm > 0 else -1.0
        target_cm = abs(distance_cm)
        start_pos = self._get_base_pos()

        # Robot's arm/camera faces +X, but wheel "forward" is +Y.
        # Strafe [0, -1, 0] moves in +X (toward what camera sees).
        cmd = np.array([0.0, -direction, 0.0])
        wheel_vels = OMNI_MIX @ cmd
        self.data.ctrl[0:3] = wheel_vels

        # Step until target distance reached
        max_steps = int(target_cm / self._cm_per_step) + 500  # safety margin
        for step in range(max_steps):
            mujoco.mj_step(self.model, self.data)
            if step % 50 == 0:
                self._sync_viewer()

            current_pos = self._get_base_pos()
            actual_cm = np.linalg.norm(current_pos - start_pos) * 100
            if actual_cm >= target_cm:
                break

        # Stop wheels
        self.data.ctrl[0:3] = 0
        self._settle(50)
        self._sync_viewer()

        final_pos = self._get_base_pos()
        actual_cm = np.linalg.norm(final_pos - start_pos) * 100
        return {"status": "ok", "actual_cm": round(actual_cm, 1)}

    def turn(self, degrees: float) -> dict:
        """Rotate in place. Positive = left (CCW), negative = right (CW)."""
        if abs(degrees) < 1.0:
            return {"status": "ok", "actual_deg": 0}

        direction = 1.0 if degrees > 0 else -1.0
        target_deg = abs(degrees)
        start_yaw = self._get_base_yaw()

        cmd = np.array([0.0, 0.0, direction])
        wheel_vels = OMNI_MIX @ cmd
        self.data.ctrl[0:3] = wheel_vels

        max_steps = int(target_deg / self._deg_per_step) + 500
        for step in range(max_steps):
            mujoco.mj_step(self.model, self.data)
            if step % 50 == 0:
                self._sync_viewer()

            current_yaw = self._get_base_yaw()
            actual_deg = abs(np.degrees(current_yaw - start_yaw))
            # Handle wrap-around
            if actual_deg > 180:
                actual_deg = 360 - actual_deg
            if actual_deg >= target_deg:
                break

        self.data.ctrl[0:3] = 0
        self._settle(50)
        self._sync_viewer()

        final_yaw = self._get_base_yaw()
        actual_deg = abs(np.degrees(final_yaw - start_yaw))
        if actual_deg > 180:
            actual_deg = 360 - actual_deg
        return {"status": "ok", "actual_deg": round(actual_deg, 1)}

    def capture_front_camera(self) -> bytes:
        """Capture front camera as JPEG bytes."""
        self._front_renderer.update_scene(self.data, camera="front")
        img = self._front_renderer.render()
        return self._numpy_to_jpeg(img)

    def capture_top_camera(self) -> bytes:
        """Capture top-down camera as JPEG bytes."""
        # Use dedicated renderer to avoid conflicts with front camera
        if not hasattr(self, '_top_renderer'):
            self._top_renderer = mujoco.Renderer(self.model, CAMERA_HEIGHT, CAMERA_WIDTH)
        self._top_renderer.update_scene(self.data, camera="top")
        img = self._top_renderer.render()
        return self._numpy_to_jpeg(img)

    def capture_side_camera(self) -> bytes:
        """Capture side camera as JPEG bytes."""
        if not hasattr(self, '_side_renderer'):
            self._side_renderer = mujoco.Renderer(self.model, CAMERA_HEIGHT, CAMERA_WIDTH)
        self._side_renderer.update_scene(self.data, camera="side")
        img = self._side_renderer.render()
        return self._numpy_to_jpeg(img)

    def capture_cameras(self) -> dict:
        """Capture both cameras as numpy arrays."""
        self._front_renderer.update_scene(self.data, camera="front")
        self._wrist_renderer.update_scene(self.data, camera="wrist")
        return {
            "front": self._front_renderer.render().copy(),
            "wrist": self._wrist_renderer.render().copy(),
        }

    def get_arm_state(self) -> np.ndarray:
        """Get current arm joint positions (6,)."""
        state = np.zeros(6, dtype=np.float32)
        for i, name in enumerate(ARM_JOINT_NAMES):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                state[i] = self.data.qpos[self.model.jnt_qposadr[jid]]
        return state

    def _load_act(self):
        """Check if remote ACT server is reachable."""
        if self._act_loaded:
            return self._act_policy is not None

        self._act_loaded = True
        if not ACT_SERVER_URL:
            print("[ACT] No server URL configured, using IK fallback")
            return False

        try:
            resp = requests.get(f"{ACT_SERVER_URL}/health", timeout=5)
            if resp.status_code == 200:
                info = resp.json()
                print(f"[ACT] Remote server OK: {info}")
                self._act_policy = True  # Flag that ACT is available
                return True
            else:
                print(f"[ACT] Server returned {resp.status_code}, using IK fallback")
                return False
        except Exception as e:
            print(f"[ACT] Server unreachable ({e}), using IK fallback")
            return False

    def _act_grab(self) -> bool:
        """Run the ACT policy via remote GPU server for a grab sequence."""
        import shared_state

        # Reset policy state on server
        try:
            requests.post(f"{ACT_SERVER_URL}/reset", timeout=5)
        except Exception as e:
            print(f"[ACT] Reset failed: {e}")
            return False

        for step in range(ACT_MAX_FRAMES):
            # Render cameras as JPEG (same cameras ACT was trained on)
            if not hasattr(self, '_top_renderer'):
                self._top_renderer = mujoco.Renderer(self.model, CAMERA_HEIGHT, CAMERA_WIDTH)
            self._top_renderer.update_scene(self.data, camera="top")
            top_jpeg = self._numpy_to_jpeg(self._top_renderer.render())
            self._wrist_renderer.update_scene(self.data, camera="wrist")
            wrist_jpeg = self._numpy_to_jpeg(self._wrist_renderer.render())

            # Stream camera frames to dashboard so user can see the arm moving
            front_jpeg = self.capture_front_camera()
            shared_state.set_camera_frame(front_jpeg)
            shared_state.set_top_camera_frame(top_jpeg)
            shared_state.set_side_camera_frame(self.capture_side_camera())

            arm_state = self.get_arm_state()

            # Call remote server
            payload = {
                "top_image": base64.b64encode(top_jpeg).decode(),
                "wrist_image": base64.b64encode(wrist_jpeg).decode(),
                "arm_state": arm_state.tolist(),
            }
            try:
                resp = requests.post(f"{ACT_SERVER_URL}/predict",
                                     json=payload, timeout=10)
                action_np = np.array(resp.json()["action"], dtype=np.float32)
            except Exception as e:
                print(f"[ACT] Predict failed at step {step}: {e}")
                return False

            # Clip to actuator limits
            for i in range(6):
                lo, hi = self.model.actuator_ctrlrange[ARM_CTRL_START + i]
                action_np[i] = np.clip(action_np[i], lo, hi)

            # Kinematic control (matches training data collection)
            self.data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = action_np
            self.data.qvel[ARM_DOF_START:ARM_DOF_START + 6] = 0
            mujoco.mj_forward(self.model, self.data)
            self._sync_viewer()

            if step % 10 == 0:
                ee_pos = self.data.xpos[self.ee_id]
                print(f"  [ACT step {step}] ee=({ee_pos[0]:.3f},{ee_pos[1]:.3f},"
                      f"{ee_pos[2]:.3f}) jaw={action_np[5]:.2f}", flush=True)

        # Check if gripper is closed (indicates a grasp attempt)
        jaw_pos = self.get_arm_state()[5]
        return jaw_pos < 0.15  # gripper closed = grasped

    def grab(self) -> dict:
        """Execute grab skill. Uses ACT model if available, IK fallback otherwise."""
        # Find nearest cube within reach
        base_pos = self._get_base_pos()

        nearest = None
        nearest_dist = float("inf")
        for name, bid in self.cube_ids.items():
            cube_pos = self.data.xpos[bid].copy()
            dist = np.linalg.norm(cube_pos[:2] - base_pos)
            if dist < nearest_dist and dist < 0.45:
                nearest = (name, bid, cube_pos)
                nearest_dist = dist

        if nearest is None:
            return {"status": "failed", "reason": "No object within reach"}

        name, bid, cube_pos = nearest

        # Try ACT model first
        if self._load_act():
            print(f"[ACT] Grabbing {name} at dist={nearest_dist:.3f}m...")
            success = self._act_grab()
            if success:
                self._attach_cube(name, bid)
                self._move_arm_smooth(HOLD_POSITION, steps=30)
                return {"status": "ok", "grabbed": name.replace("_", " ")}
            else:
                print("[ACT] Grasp uncertain, falling back to IK")

        # IK fallback
        success = self._ik_grab(cube_pos)
        if success:
            self._attach_cube(name, bid)
            self._move_arm_smooth(HOLD_POSITION, steps=30)
            return {"status": "ok", "grabbed": name.replace("_", " ")}
        else:
            return {"status": "failed", "reason": "IK could not reach object"}

    def place_in_box(self) -> dict:
        """Hardcoded: move arm from holding position to drop into box area."""
        over_box = np.array([1.5, -0.5, 0.5, 1.0, -1.57, 0.0])
        drop_pos = np.array([1.5, -0.3, 0.3, 1.0, -1.57, 0.0])
        open_drop = drop_pos.copy()
        open_drop[5] = GRIPPER_OPEN

        self._move_arm_smooth(over_box, steps=25)
        self._move_arm_smooth(drop_pos, steps=15)
        self._detach_cube()  # Release before opening gripper
        self._move_arm_smooth(open_drop, steps=10)
        time.sleep(0.1)
        self._move_arm_smooth(ARM_HOME, steps=30)
        return {"status": "ok"}

    def throw(self) -> dict:
        """Hardcoded: throw motion from holding position."""
        windup = np.array([0.0, 0.5, -0.5, 1.8, -1.57, 0.0])
        release = np.array([0.0, -1.2, 0.8, 0.5, -1.57, GRIPPER_OPEN])

        self._move_arm_smooth(windup, steps=20)
        self._detach_cube()  # Release at peak of swing
        self._move_arm_smooth(release, steps=8)
        time.sleep(0.1)
        self._move_arm_smooth(ARM_HOME, steps=30)
        return {"status": "ok"}

    def wave(self) -> dict:
        """Friendly wave gesture for the startup sequence."""
        # Raise arm up
        up = np.array([0.0, -0.8, 0.5, 1.0, 0.0, GRIPPER_OPEN])
        self._move_arm_smooth(up, steps=20)
        # Wave back and forth
        for _ in range(3):
            left = up.copy(); left[0] = 0.4
            right = up.copy(); right[0] = -0.4
            self._move_arm_smooth(left, steps=8)
            self._move_arm_smooth(right, steps=8)
        self._move_arm_smooth(up, steps=6)
        self._move_arm_smooth(ARM_HOME, steps=20)
        return {"status": "ok"}

    def celebrate(self) -> dict:
        """Victory wiggle when area is clean."""
        # Quick up-down pumps
        up = np.array([0.0, -1.0, 0.8, 0.8, -1.57, GRIPPER_CLOSED])
        down = np.array([0.0, -0.3, 0.3, 1.2, -1.57, GRIPPER_CLOSED])
        for _ in range(3):
            self._move_arm_smooth(up, steps=6)
            self._move_arm_smooth(down, steps=6)
        # Spin in place
        self.turn(360)
        self._move_arm_smooth(ARM_HOME, steps=20)
        return {"status": "ok"}

    def is_running(self) -> bool:
        """Check if viewer is still open (or True if headless)."""
        if self.headless:
            return True
        return self.viewer is not None and self.viewer.is_running()

    # ── Internal helpers ────────────────────────────────────────────────────

    def _move_arm_smooth(self, target: np.ndarray, steps: int = 25):
        """Smoothly interpolate arm to target position over N control steps."""
        import shared_state
        current = self.get_arm_state()
        for i in range(steps):
            t = (i + 1) / steps
            t = 0.5 * (1 - np.cos(t * np.pi))  # cosine ease
            interp = current + t * (target - current)
            self.data.ctrl[ARM_CTRL_START:ARM_CTRL_START + 6] = interp
            self._step_n(STEPS_PER_FRAME, sync_interval=STEPS_PER_FRAME)
            # Stream frames to dashboard every few steps
            if i % 3 == 0:
                shared_state.set_camera_frame(self.capture_front_camera())
                shared_state.set_top_camera_frame(self.capture_top_camera())
                shared_state.set_side_camera_frame(self.capture_side_camera())

    def _ik_grab(self, cube_pos: np.ndarray) -> bool:
        """IK-based grab sequence (dummy for ACT)."""
        above = cube_pos + np.array([0, 0, 0.07])
        grasp = cube_pos + np.array([0, 0, 0.01])
        lift = cube_pos + np.array([0, 0, 0.10])

        # Open gripper first
        current = self.get_arm_state()
        current[5] = GRIPPER_OPEN
        self._move_arm_smooth(current, steps=10)

        # Move above
        ok, joints_above = self._ik_solve(above)
        if not ok:
            return False
        target = np.concatenate([joints_above, [GRIPPER_OPEN]])
        self._move_arm_smooth(target, steps=25)

        # Descend
        ok, joints_grasp = self._ik_solve(grasp, tol=0.008)
        if not ok:
            return False
        target = np.concatenate([joints_grasp, [GRIPPER_OPEN]])
        self._move_arm_smooth(target, steps=20)

        # Close gripper
        target = np.concatenate([joints_grasp, [GRIPPER_CLOSED]])
        self._move_arm_smooth(target, steps=10)

        # Lift
        ok, joints_lift = self._ik_solve(lift)
        if not ok:
            # Still got the object, just can't lift perfectly
            joints_lift = joints_grasp
        target = np.concatenate([joints_lift, [GRIPPER_CLOSED]])
        self._move_arm_smooth(target, steps=20)

        return True

    def _ik_solve(self, target_pos, max_iter=300, tol=0.005):
        """Solve IK for first 5 arm joints (excluding gripper)."""
        qpos_save = self.data.qpos.copy()
        qvel_save = self.data.qvel.copy()
        ctrl_save = self.data.ctrl.copy()

        target = np.array(target_pos, dtype=np.float64)
        best_err = float("inf")
        best_joints = self.data.qpos[ARM_QPOS_START:ARM_QPOS_START + 5].copy()

        for _ in range(max_iter):
            mujoco.mj_forward(self.model, self.data)
            error = target - self.data.xpos[self.ee_id]
            err_norm = np.linalg.norm(error)

            if err_norm < best_err:
                best_err = err_norm
                best_joints = self.data.qpos[ARM_QPOS_START:ARM_QPOS_START + 5].copy()

            if err_norm < tol:
                self.data.qpos[:] = qpos_save
                self.data.qvel[:] = qvel_save
                self.data.ctrl[:] = ctrl_save
                mujoco.mj_forward(self.model, self.data)
                return True, best_joints

            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, self.data, jacp, jacr,
                          self.data.xpos[self.ee_id], self.ee_id)
            J = jacp[:, ARM_DOF_START:ARM_DOF_START + 5]
            dq = J.T @ np.linalg.solve(J @ J.T + 0.01 * np.eye(3), error)

            for i in range(5):
                self.data.qpos[ARM_QPOS_START + i] += dq[i] * 0.3
                lo, hi = self.model.actuator_ctrlrange[ARM_CTRL_START + i]
                self.data.qpos[ARM_QPOS_START + i] = np.clip(
                    self.data.qpos[ARM_QPOS_START + i], lo, hi)

            for i in range(5):
                self.data.ctrl[ARM_CTRL_START + i] = self.data.qpos[ARM_QPOS_START + i]
            mujoco.mj_step(self.model, self.data)

        self.data.qpos[:] = qpos_save
        self.data.qvel[:] = qvel_save
        self.data.ctrl[:] = ctrl_save
        mujoco.mj_forward(self.model, self.data)
        return best_err < tol * 3, best_joints

    @staticmethod
    def _numpy_to_jpeg(img: np.ndarray, quality: int = 85) -> bytes:
        """Convert numpy RGB image to JPEG bytes."""
        from PIL import Image
        pil_img = Image.fromarray(img)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
