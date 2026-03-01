"""
Interpreter layer: converts raw watch data into semantic commands.
"""

from dataclasses import dataclass
from watch.watch_input import WatchOrientation, WatchGesture
from watch.commands import MotionCommand, ActionCommand


@dataclass
class WatchInputConfig:
    """Configuration for watch input interpretation."""
    dead_zone_threshold: float = 15.0
    gesture_debounce_ms: int = 1000


class WatchInterpreter:
    """Converts watch orientation and gestures into motion and action commands."""

    def __init__(self, config: WatchInputConfig | None = None):
        self.config = config or WatchInputConfig()
        self._last_motion_command: MotionCommand | None = None
        self._last_gesture_time: int = 0

    def interpret_orientation(self, orientation: WatchOrientation) -> MotionCommand | None:
        roll = orientation.roll
        pitch = orientation.pitch

        abs_roll = abs(roll)
        abs_pitch = abs(pitch)

        if abs_roll < self.config.dead_zone_threshold and abs_pitch < self.config.dead_zone_threshold:
            return MotionCommand.STOP

        if abs_roll > abs_pitch:
            if roll < -self.config.dead_zone_threshold:
                return MotionCommand.MOVE_LEFT
            elif roll > self.config.dead_zone_threshold:
                return MotionCommand.MOVE_RIGHT
        else:
            if pitch > self.config.dead_zone_threshold:
                return MotionCommand.MOVE_FORWARD
            elif pitch < -self.config.dead_zone_threshold:
                return MotionCommand.MOVE_BACKWARD

        return MotionCommand.STOP

    def interpret_gesture(self, gesture: WatchGesture) -> ActionCommand | None:
        current_time = gesture.timestamp_ms
        time_since_last = current_time - self._last_gesture_time

        if time_since_last < self.config.gesture_debounce_ms:
            return None

        self._last_gesture_time = current_time

        if gesture.gesture_type.lower() in ("tap", "double_tap"):
            return ActionCommand.PICKUP

        return None

    def get_command_change(self, new_motion: MotionCommand | None) -> bool:
        if new_motion != self._last_motion_command:
            self._last_motion_command = new_motion
            return True
        return False
