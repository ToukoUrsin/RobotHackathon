"""Watch-based manual control loop for LeKiwi robot.

Reads continuous tilt/gesture data from a smartwatch and drives the
robot's omni wheels directly. Supports both SimRobot (MuJoCo physics)
and RealRobot (HTTP to Jetson).
"""

import time
import numpy as np

from config import OMNI_MIX, STEPS_PER_FRAME, CONTROL_FPS
from watch.commands import MotionCommand, ActionCommand
from watch.watch_interpreter import WatchInterpreter, WatchInputConfig
from watch.watch_input import WatchInputSource


# Body-frame velocity for each motion command: [x, y, theta]
_BODY_VEL_MAP = {
    MotionCommand.MOVE_FORWARD:  np.array([0.0, -1.0, 0.0]),
    MotionCommand.MOVE_BACKWARD: np.array([0.0,  1.0, 0.0]),
    MotionCommand.MOVE_LEFT:     np.array([0.0,  0.0, 1.0]),
    MotionCommand.MOVE_RIGHT:    np.array([0.0,  0.0, -1.0]),
    MotionCommand.STOP:          np.zeros(3),
}

# Pre-computed wheel velocities for sim
_WHEEL_VEL_MAP = {
    cmd: OMNI_MIX @ vel for cmd, vel in _BODY_VEL_MAP.items()
}

_FRAME_DT = 1.0 / CONTROL_FPS


def _is_real_robot(robot) -> bool:
    """Detect RealRobot via duck typing."""
    return hasattr(robot, "jetson_url")


def run_watch_control(
    robot,
    watch: WatchInputSource,
    *,
    headless: bool = False,
    dashboard_port: int = 5555,
):
    """Main control loop driven by smartwatch input.

    Args:
        robot: SimRobot or RealRobot instance.
        watch: A connected WatchInputSource.
        headless: Whether running without viewer.
        dashboard_port: Port for the dashboard (already started by caller).
    """
    import shared_state

    real = _is_real_robot(robot)
    if not real:
        import mujoco

    interpreter = WatchInterpreter(WatchInputConfig())

    print(f"[Watch] Control loop starting ({'real' if real else 'sim'}) "
          f"— tilt to drive, tap to grab")
    shared_state.set_status("WATCH")
    shared_state.set_narration("Watch control active")

    frame_count = 0

    try:
        while robot.is_running():
            # Check if mode was switched away from watch
            if shared_state.get_control_mode() != "watch":
                print("[Watch] Mode switched to Gemini, exiting watch loop.")
                break

            t0 = time.time()

            # 1. Poll watch for fresh sensor data
            watch.poll()
            orientation = watch.get_orientation()
            gesture = watch.get_gesture()

            # 2. Interpret orientation → motion command
            if orientation is not None:
                motion = interpreter.interpret_orientation(orientation)
            else:
                motion = MotionCommand.STOP

            # 3. Handle gesture (tap → grab)
            if gesture is not None:
                action = interpreter.interpret_gesture(gesture)
                if action == ActionCommand.PICKUP:
                    if not real:
                        robot.data.ctrl[0:3] = 0
                        mujoco.mj_step(robot.model, robot.data)

                    print("[Watch] Tap detected — grabbing...")
                    shared_state.set_status("GRABBING")
                    shared_state.set_narration("Grab triggered by tap gesture")

                    result = robot.grab()
                    print(f"[Watch] Grab result: {result}")

                    shared_state.set_status("WATCH")
                    shared_state.set_narration(
                        f"Grab: {result.get('status', 'unknown')}"
                    )
                    continue

            # 4. Drive the robot
            if real:
                # Real robot: send HTTP drive command per frame
                body_vel = _BODY_VEL_MAP.get(motion, np.zeros(3))
                if np.any(body_vel != 0):
                    try:
                        robot.drive(
                            x=float(body_vel[0]),
                            y=float(body_vel[1]),
                            theta=float(body_vel[2]),
                            duration=_FRAME_DT,
                        )
                    except Exception as e:
                        print(f"[Watch] Drive error: {e}")
            else:
                # Sim: set wheel velocities directly + step physics
                wheel_vel = _WHEEL_VEL_MAP.get(motion, np.zeros(3))
                robot.data.ctrl[0:3] = wheel_vel

                for _ in range(STEPS_PER_FRAME):
                    mujoco.mj_step(robot.model, robot.data)

                # Sync viewer
                if not headless and robot.viewer and robot.viewer.is_running():
                    robot.viewer.sync()

            # 5. Stream cameras to dashboard every 3rd frame
            frame_count += 1
            if frame_count % 3 == 0:
                try:
                    shared_state.set_camera_frame(robot.capture_front_camera())
                    shared_state.set_top_camera_frame(robot.capture_top_camera())
                except Exception as e:
                    print(f"[Watch] Camera error: {e}")

            # Log command changes
            if interpreter.get_command_change(motion):
                cmd_name = motion.name if motion else "NONE"
                print(f"[Watch] {cmd_name}")

            # Maintain target frame rate
            elapsed = time.time() - t0
            sleep_time = _FRAME_DT - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        raise  # Let main.py handle it
    finally:
        if not real:
            robot.data.ctrl[0:3] = 0
            mujoco.mj_step(robot.model, robot.data)
        shared_state.set_status("IDLE")
        shared_state.set_narration("Watch control paused")
        print("[Watch] Control loop stopped.")
