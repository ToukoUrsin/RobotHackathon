#!/usr/bin/env python3
"""LLM-Controlled Autonomous Cleanup Robot — Entry Point.

Usage:
    # Full demo with viewer + dashboard + voice (Gemini brain)
    python main.py

    # Start in watch control mode (real Doublepoint watch)
    python main.py --watch

    # Start in watch mode with mock input (no hardware)
    python main.py --watch --mock-watch

    # Headless / quiet / custom port
    python main.py --headless --quiet --port 8080

Switch between Gemini and Watch mode at runtime via the dashboard toggle.

Environment:
    GEMINI_API_KEY  or  GOOGLE_API_KEY   — needed for Gemini mode
    Dashboard: http://localhost:5555
"""
import argparse
import os
import sys
import time

# Load .env file for API keys
from dotenv import load_dotenv
load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="LLM-Controlled Cleanup Robot")
    parser.add_argument("--headless", action="store_true",
                        help="Run without MuJoCo viewer")
    parser.add_argument("--no-intro", action="store_true",
                        help="Skip startup sequence")
    parser.add_argument("--quiet", action="store_true",
                        help="Disable TTS voice output")
    parser.add_argument("--max-steps", type=int, default=100,
                        help="Maximum Gemini reasoning steps per session")
    parser.add_argument("--port", type=int, default=5555,
                        help="Dashboard port")
    parser.add_argument("--watch", action="store_true",
                        help="Start in watch control mode")
    parser.add_argument("--mock-watch", action="store_true",
                        help="Use mock watch input (no real hardware)")
    parser.add_argument("--real", action="store_true",
                        help="Use physical robot via Jetson instead of simulation")
    args = parser.parse_args()

    # ── Initialize robot ──────────────────────────────────────────────────
    if args.real:
        from config import JETSON_URL
        from robot_real import RealRobot
        print(f"[System] Connecting to physical robot at {JETSON_URL}...")
        robot = RealRobot(jetson_url=JETSON_URL)
        print("[System] Physical robot connected.")
    else:
        print("[System] Initializing simulation...")
        from robot_sim import SimRobot
        robot = SimRobot(headless=args.headless)
        print("[System] Simulation ready.")

    # ── Initialize TTS ──────────────────────────────────────────────────────
    import tts as tts_module
    if args.quiet:
        tts_module.speak = lambda text: None
        tts_module.speak_sync = lambda text: None
        tts_module.play_sound = lambda name: None

    # ── Launch dashboard ────────────────────────────────────────────────────
    from dashboard import start_dashboard
    import shared_state
    start_dashboard(port=args.port)
    print(f"[System] Dashboard: http://localhost:{args.port}")

    # Send initial camera frames
    shared_state.set_camera_frame(robot.capture_front_camera())
    shared_state.set_top_camera_frame(robot.capture_top_camera())

    # ── Room camera (local webcam, overhead view) ─────────────────────────
    _room_cam_running = True

    def _room_camera_loop():
        """Background thread capturing the local room webcam."""
        import cv2
        from config import ROOM_CAM_INDEX
        cap = cv2.VideoCapture(ROOM_CAM_INDEX)
        if not cap.isOpened():
            print(f"[RoomCam] WARNING: Could not open webcam at index {ROOM_CAM_INDEX}")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        print(f"[RoomCam] Capturing from /dev/video{ROOM_CAM_INDEX}")
        while _room_cam_running:
            ret, frame = cap.read()
            if ret:
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                shared_state.set_room_camera_frame(buf.tobytes())
            time.sleep(0.1)  # ~10 fps
        cap.release()

    import threading
    room_cam_thread = threading.Thread(target=_room_camera_loop, daemon=True)
    room_cam_thread.start()

    # ── Prepare watch input (lazy — connected only when watch mode runs) ──
    watch = None

    def get_watch():
        nonlocal watch
        if watch is not None:
            return watch
        if args.mock_watch:
            from watch.mock_watch import MockWatchInput
            watch = MockWatchInput(verbose=True)
        else:
            try:
                from watch.doublepoint_watch import DoublepointWatchInput
                watch = DoublepointWatchInput(verbose=True)
            except RuntimeError:
                print("[System] touch_sdk not available, falling back to mock watch")
                from watch.mock_watch import MockWatchInput
                watch = MockWatchInput(verbose=True)
        return watch

    # ── Prepare Gemini brain (lazy — created only when Gemini mode runs) ──
    brain = None

    def get_brain():
        nonlocal brain
        if brain is not None:
            return brain
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            print("[System] No GEMINI_API_KEY set — Gemini mode unavailable.")
            shared_state.set_narration("Gemini API key not set. Use Watch mode.")
            return None
        print("[System] Connecting to Gemini...")
        from gemini_brain import GeminiBrain
        brain = GeminiBrain(robot)
        print("[System] Gemini connected.")
        return brain

    # Set initial mode
    initial_mode = "watch" if args.watch else "gemini"
    shared_state.set_control_mode(initial_mode)

    # ── Startup intro (only first time, only in Gemini mode) ────────────────
    intro_done = False

    def run_intro():
        nonlocal intro_done
        if intro_done or args.no_intro:
            return
        intro_done = True

        print("\n" + "=" * 60)
        print("    CLEANUP ROBOT — Live Demo")
        print("=" * 60 + "\n")

        shared_state.set_status("IDLE")
        shared_state.set_narration("Booting up...")

        tts_module.play_sound("startup")
        time.sleep(1.5)

        tts_module.speak_sync("Hello everyone! I'm the cleanup robot.")
        shared_state.set_narration("Hello everyone! I'm the cleanup robot.")
        robot.wave()

        tts_module.speak_sync("Give me a task, or I'll just start cleaning!")
        shared_state.set_narration("Give me a task, or I'll just start cleaning!")

        shared_state.set_status("SCANNING")
        robot.turn(45)
        shared_state.set_camera_frame(robot.capture_front_camera())
        robot.turn(-90)
        shared_state.set_camera_frame(robot.capture_front_camera())
        robot.turn(45)
        shared_state.set_camera_frame(robot.capture_front_camera())

        tts_module.speak_sync("I see some mess. Let's get to work!")
        shared_state.set_narration("I see some mess. Let's get to work!")
        time.sleep(0.5)

    # ── Main mode-switching loop ────────────────────────────────────────────
    try:
        while robot.is_running():
            mode = shared_state.get_control_mode()

            if mode == "watch":
                # ── Watch control ───────────────────────────────────────
                from watch_control import run_watch_control

                w = get_watch()
                if not w.is_connected():
                    print("[System] Connecting to watch...")
                    if not w.connect():
                        print("[System] Watch connection failed, switching to Gemini.")
                        shared_state.set_control_mode("gemini")
                        shared_state.set_narration("Watch connection failed.")
                        continue
                    print("[System] Watch connected.")

                run_watch_control(
                    robot, w,
                    headless=args.headless,
                    dashboard_port=args.port,
                )
                # run_watch_control returns when mode switches or Ctrl+C

            else:
                # ── Gemini brain ────────────────────────────────────────
                run_intro()

                b = get_brain()
                if b is None:
                    # No API key — wait until mode changes
                    shared_state.set_status("IDLE")
                    while shared_state.get_control_mode() == "gemini":
                        time.sleep(0.5)
                        if not robot.is_running():
                            break
                    continue

                shared_state.set_status("SCANNING")
                shared_state.set_max_steps(args.max_steps)

                # Run step-by-step so we can check for mode switches
                for step in range(args.max_steps):
                    if not robot.is_running():
                        break
                    if shared_state.get_control_mode() != "gemini":
                        print("[System] Mode switched to Watch, pausing Gemini.")
                        break

                    # Check for audience commands
                    cmd = shared_state.pop_command()
                    if cmd:
                        b.inject_command(cmd)

                    print(f"\n--- Step {step + 1}/{args.max_steps} ---")
                    if not b.run_one_step():
                        break

                shared_state.set_status("IDLE")

    except KeyboardInterrupt:
        print("\n[System] Interrupted.")

    # ── Cleanup ─────────────────────────────────────────────────────────────
    if watch and watch.is_connected():
        watch.disconnect()

    shared_state.set_status("IDLE")
    shared_state.set_narration("Session ended.")
    print("[System] Done.")


if __name__ == "__main__":
    main()
