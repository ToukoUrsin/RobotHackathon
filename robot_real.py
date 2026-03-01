"""Physical LeKiwi robot interface via Jetson HTTP server.

Drop-in replacement for SimRobot — same public API, delegates all
hardware operations to jetson_server.py running on the Jetson.
"""

import requests


class RealRobot:
    def __init__(self, jetson_url: str):
        self.jetson_url = jetson_url.rstrip("/")
        self._session = requests.Session()

        # Verify connectivity
        try:
            r = self._session.get(f"{self.jetson_url}/api/health", timeout=5)
            r.raise_for_status()
            print(f"[RealRobot] Connected to Jetson: {r.json()}")
        except Exception as e:
            raise ConnectionError(f"Cannot reach Jetson at {self.jetson_url}: {e}")

    # ── Cameras ──────────────────────────────────────────────────────────────

    def capture_front_camera(self) -> bytes:
        """Get latest front camera JPEG from Jetson."""
        r = self._session.get(f"{self.jetson_url}/api/camera/front", timeout=5)
        r.raise_for_status()
        return r.content

    def capture_top_camera(self) -> bytes:
        """Get latest wrist camera JPEG from Jetson."""
        r = self._session.get(f"{self.jetson_url}/api/camera/wrist", timeout=5)
        r.raise_for_status()
        return r.content

    def capture_side_camera(self) -> bytes:
        """Side camera not available on physical robot — return front."""
        return self.capture_front_camera()

    # ── Navigation ───────────────────────────────────────────────────────────

    def move(self, distance_cm: float) -> dict:
        """Drive forward (+) or backward (-) by distance_cm."""
        r = self._session.post(
            f"{self.jetson_url}/api/move",
            json={"distance_cm": distance_cm},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    def turn(self, degrees: float) -> dict:
        """Rotate in place. Positive=left (CCW), negative=right (CW)."""
        r = self._session.post(
            f"{self.jetson_url}/api/turn",
            json={"degrees": degrees},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    # ── Manipulation ─────────────────────────────────────────────────────────

    def grab(self) -> dict:
        """Pick up nearest object (ACT policy on Jetson)."""
        r = self._session.post(
            f"{self.jetson_url}/api/grab",
            timeout=60,  # ACT inference can take a while
        )
        r.raise_for_status()
        return r.json()

    def place_in_box(self) -> dict:
        """Move arm to box position and drop."""
        r = self._session.post(f"{self.jetson_url}/api/place", timeout=30)
        r.raise_for_status()
        return r.json()

    def throw(self) -> dict:
        """Throw motion from holding position."""
        r = self._session.post(f"{self.jetson_url}/api/throw", timeout=30)
        r.raise_for_status()
        return r.json()

    def play_episode(self, episode_name: str) -> dict:
        """Replay a pre-recorded motion (e.g. 'dump_to_bin')."""
        r = self._session.post(
            f"{self.jetson_url}/api/play_episode",
            json={"episode_name": episode_name},
            timeout=90,
        )
        r.raise_for_status()
        return r.json()

    def strafe(self, direction: str, duration: float = 0.8) -> dict:
        """Strafe left or right without rotating."""
        r = self._session.post(
            f"{self.jetson_url}/api/strafe",
            json={"direction": direction, "duration": duration},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    # ── Gestures ─────────────────────────────────────────────────────────────

    def wave(self) -> dict:
        """Friendly wave gesture."""
        r = self._session.post(f"{self.jetson_url}/api/wave", timeout=30)
        r.raise_for_status()
        return r.json()

    def celebrate(self) -> dict:
        """Victory celebration."""
        r = self._session.post(f"{self.jetson_url}/api/celebrate", timeout=30)
        r.raise_for_status()
        return r.json()

    # ── Real-time drive (for watch mode) ─────────────────────────────────────

    def drive(self, x: float, y: float, theta: float, duration: float) -> dict:
        """Send real-time wheel command for watch control.

        Args:
            x: Forward/backward speed (-1 to 1)
            y: Left/right speed (-1 to 1)
            theta: Rotation speed (-1 to 1)
            duration: How long to drive (seconds)
        """
        r = self._session.post(
            f"{self.jetson_url}/api/drive",
            json={"x": x, "y": y, "theta": theta, "duration": duration},
            timeout=max(duration + 5, 10),
        )
        r.raise_for_status()
        return r.json()

    def relax(self) -> dict:
        """Disable all motor torque."""
        r = self._session.post(f"{self.jetson_url}/api/relax", timeout=10)
        r.raise_for_status()
        return r.json()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def is_running(self) -> bool:
        """Physical robot is always 'running'."""
        return True
