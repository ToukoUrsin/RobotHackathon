"""
Watch input interfaces and implementations.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class WatchOrientation:
    """
    Represents the current orientation of the watch.

    Angles are in degrees:
    - roll: rotation around the long axis of the arm (left-right tilt)
    - pitch: forward-backward tilt
    """

    roll: float
    pitch: float


@dataclass
class WatchGesture:
    """Represents a detected gesture on the watch."""

    gesture_type: str
    timestamp_ms: int


class WatchInputSource(ABC):
    """Abstract base class for watch input sources."""

    @abstractmethod
    def connect(self) -> bool:
        pass

    @abstractmethod
    def disconnect(self) -> None:
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        pass

    @abstractmethod
    def get_orientation(self) -> Optional[WatchOrientation]:
        pass

    @abstractmethod
    def get_gesture(self) -> Optional[WatchGesture]:
        pass

    @abstractmethod
    def poll(self) -> None:
        pass
