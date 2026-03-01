"""Gemini 3 Flash brain — orchestrates the robot via function calling.

Uses google-genai SDK with manual tool dispatch loop.
Integrates dashboard shared state and sound effects.
"""
import json
import sys
import time
import traceback
from google import genai
from google.genai import types

from config import GEMINI_MODEL
import shared_state
from tts import play_sound

# ── System prompt ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an autonomous robot. You control a mobile base with a robotic arm. \
You get a fresh camera image (front + wrist) automatically after every action.

YOUR MISSION: Find colored blocks on the floor, pick them up, and deposit them in the bin.

TOOLS:
- move(cm) — drive forward (positive) or backward (negative). Any value works.
- turn(degrees) — rotate left (positive) or right (negative). Any value works.
- strafe(cm) — slide sideways without rotating. Positive=right, negative=left. Great for fine alignment.
- grab() — run the ACT neural network to pick up the block (~15 seconds). \
Block must be centered and close in front camera before calling this.
- play_episode("dump_to_bin") — deposit held block into the bin. Call after a successful grab.

You get camera images after EVERY action automatically — no need to request them.

HOW TO PICK:
1. Look at the camera images to find a block
2. Turn and move toward it — you'll see updated images after each action
3. When close, use strafe and small moves to center the block in the frame
4. The block should be large and centered before you grab
5. grab() — then check the wrist camera to see if you got it
6. If grabbed: play_episode("dump_to_bin"), then search for the next block
7. If missed: reposition a little and try again

TIPS:
- strafe(2) or strafe(-2) for small corrections, strafe(8) for bigger ones
- Small moves (3-8cm) near the block, bigger moves (10-20cm) when far away
- If grab keeps failing, try approaching from a slightly different angle
- One tool call at a time
- Do NOT output any text — just call tools. Focus entirely on the task.\
"""

# ── Tool declarations ───────────────────────────────────────────────────────

TOOL_DECLARATIONS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="move",
            description="Drive forward (positive) or backward (negative) by centimeters.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "distance_cm": types.Schema(
                        type="NUMBER",
                        description="Distance in cm. Positive=forward, negative=backward. Range: -100 to 100",
                    ),
                },
                required=["distance_cm"],
            ),
        ),
        types.FunctionDeclaration(
            name="turn",
            description="Rotate in place. Positive=left (counterclockwise), negative=right (clockwise).",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "degrees": types.Schema(
                        type="NUMBER",
                        description="Degrees to turn. Positive=left, negative=right. Range: -180 to 180",
                    ),
                },
                required=["degrees"],
            ),
        ),
        types.FunctionDeclaration(
            name="grab",
            description=(
                "Run the trained ACT neural network to pick up the object in front of the robot. "
                "The cube MUST be centered in the camera and close before calling this. "
                "Takes ~15 seconds to execute."
            ),
            parameters=types.Schema(type="OBJECT", properties={}),
        ),
        types.FunctionDeclaration(
            name="play_episode",
            description=(
                "Replay a pre-recorded arm motion. Use 'dump_to_bin' after a successful grab "
                "to deposit the held block into the recycling bin on the robot."
            ),
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "episode_name": types.Schema(
                        type="STRING",
                        description="Name of the episode: 'dump_to_bin' or 'home_position'",
                    ),
                },
                required=["episode_name"],
            ),
        ),
        types.FunctionDeclaration(
            name="strafe",
            description="Slide sideways without rotating. Useful for fine-tuning alignment with a block.",
            parameters=types.Schema(
                type="OBJECT",
                properties={
                    "distance_cm": types.Schema(
                        type="NUMBER",
                        description="Distance in cm. Positive=right, negative=left. Range: -20 to 20",
                    ),
                },
                required=["distance_cm"],
            ),
        ),
    ]
)

# ── Status mapping ──────────────────────────────────────────────────────────

TOOL_STATUS = {
    "move": "MOVING",
    "turn": "MOVING",
    "strafe": "MOVING",
    "grab": "GRABBING",
    "play_episode": "PLACING",
}

TOOL_SOUNDS = {
    "grab": "grab",
    "play_episode": "success",
}


class GeminiBrain:
    """LLM brain that sees camera frames and calls robot tools."""

    def __init__(self, robot):
        self.robot = robot
        self.client = genai.Client(http_options=types.HttpOptions(timeout=60_000))
        self.history: list[types.Content] = []
        self.step = 0

        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[TOOL_DECLARATIONS],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.3,
        )

        self._holding_item = False

    def _capture_cameras(self) -> list:
        """Capture all cameras and return Parts to attach to the response."""
        parts = []
        try:
            front = self.robot.capture_front_camera()
            shared_state.set_camera_frame(front)
            parts.append(types.Part(text="[FRONT camera]:"))
            parts.append(types.Part.from_bytes(data=front, mime_type="image/jpeg"))
        except Exception:
            pass

        try:
            wrist = self.robot.capture_top_camera()
            shared_state.set_top_camera_frame(wrist)
            parts.append(types.Part(text="[WRIST camera]:"))
            parts.append(types.Part.from_bytes(data=wrist, mime_type="image/jpeg"))
        except Exception:
            pass

        room = shared_state.get_room_camera_frame()
        if room:
            parts.append(types.Part(text="[ROOM camera]:"))
            parts.append(types.Part.from_bytes(data=room, mime_type="image/jpeg"))

        return parts

    def _execute_tool(self, name: str, args: dict) -> dict:
        """Execute a tool call and return the result dict."""
        status = TOOL_STATUS.get(name)
        if status:
            shared_state.set_status(status)

        sound = TOOL_SOUNDS.get(name)

        if name == "move":
            cm = args.get("distance_cm", 0)
            cm = max(-100, min(100, cm))
            r = self.robot.move(cm)
            result = {"status": f"Moved {r.get('actual_cm', cm)}cm"}

        elif name == "turn":
            deg = args.get("degrees", 0)
            deg = max(-180, min(180, deg))
            r = self.robot.turn(deg)
            result = {"status": f"Turned {r.get('actual_deg', deg)} degrees"}

        elif name == "grab":
            try:
                r = self.robot.grab()
                if r.get("status") == "ok":
                    self._holding_item = True
                    shared_state.set_holding("block")
                    result = {"status": "Grab complete. Check wrist camera to see if block is in gripper."}
                else:
                    sound = "error"
                    result = {"status": f"Grab failed: {r.get('reason', 'unknown')}. Reposition and try again."}
            except Exception as e:
                sound = "error"
                result = {"status": f"Grab error: {e}. Reposition and try again."}

        elif name == "play_episode":
            episode_name = args.get("episode_name", "")
            if hasattr(self.robot, "play_episode"):
                r = self.robot.play_episode(episode_name)
                if episode_name == "dump_to_bin":
                    self._holding_item = False
                    shared_state.set_holding(None)
                result = {"status": f"Episode '{episode_name}' complete."}
            else:
                result = {"status": "play_episode not supported (simulation mode)."}

        elif name == "strafe":
            cm = args.get("distance_cm", 5)
            cm = max(-20, min(20, cm))
            direction = "right" if cm > 0 else "left"
            duration = abs(cm) / 10.0
            duration = max(0.15, min(duration, 2.0))
            if hasattr(self.robot, "strafe"):
                self.robot.strafe(direction, duration)
                result = {"status": f"Strafed {cm}cm"}
            else:
                deg = 90 if direction == "left" else -90
                self.robot.turn(deg)
                self.robot.move(abs(cm))
                self.robot.turn(-deg)
                result = {"status": f"Strafed {cm}cm (simulated)"}

        else:
            result = {"status": f"Unknown tool: {name}"}

        if sound:
            play_sound(sound)

        # Log to dashboard
        s = result.get("status", "").lower()
        success = any(w in s for w in ["moved", "turned", "strafed", "complete", "ok"])
        shared_state.log_action(name, json.dumps(args) if args else "", result["status"], success)

        return result

    def _log(self, msg: str):
        print(msg, flush=True)

    def run_one_step(self) -> bool:
        """Run one Gemini -> tool -> result cycle. Returns False to stop."""
        self.step += 1
        shared_state.set_step(self.step)
        self._log(f"[Step {self.step}] Starting...")

        try:
            return self._run_one_step_inner()
        except Exception as e:
            self._log(f"[Step {self.step}] EXCEPTION: {e}")
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            shared_state.set_status("IDLE")
            time.sleep(2)
            return True

    def _run_one_step_inner(self) -> bool:
        if not self.history:
            # First step: capture initial camera view and send to Gemini
            cam_parts = self._capture_cameras()
            user_parts = [types.Part(text="You just started. Here are your cameras. Find and pick up the block.")]
            user_parts.extend(cam_parts)
            self.history.append(types.Content(role="user", parts=user_parts))

        self._log(f"[Step {self.step}] Calling Gemini ({len(self.history)} messages)...")
        try:
            response = self.client.models.generate_content(
                model=GEMINI_MODEL,
                contents=self.history,
                config=self.config,
            )
        except Exception as e:
            self._log(f"[Gemini Error] {e}")
            shared_state.set_status("IDLE")
            time.sleep(2)
            return True

        candidate = response.candidates[0]
        if not candidate.content or not candidate.content.parts:
            self._log(f"[Step {self.step}] Empty response, nudging...")
            if len(self.history) > 10:
                self.history = self.history[:2] + self.history[-8:]
            cam_parts = self._capture_cameras()
            nudge = [types.Part(text="Continue. Here are your current cameras.")]
            nudge.extend(cam_parts)
            self.history.append(types.Content(role="user", parts=nudge))
            return True

        fc_list = response.function_calls or []

        if not fc_list:
            self._log("[Gemini] No function call. Nudging...")
            self.history.append(candidate.content)
            cam_parts = self._capture_cameras()
            nudge = [types.Part(text="Call a tool. Here are your current cameras.")]
            nudge.extend(cam_parts)
            self.history.append(types.Content(role="user", parts=nudge))
            return True

        self.history.append(candidate.content)

        # Execute tools and build response with auto-captured cameras
        response_parts = []
        for fc in fc_list:
            args = dict(fc.args) if fc.args else {}
            self._log(f"[Tool] {fc.name}({json.dumps(args)})")

            result = self._execute_tool(fc.name, args)
            self._log(f"[Result] {result['status']}")

            response_parts.append(
                types.Part.from_function_response(
                    name=fc.name,
                    response={"result": result},
                )
            )

        # Auto-capture cameras after every action
        cam_parts = self._capture_cameras()
        response_parts.extend(cam_parts)

        self.history.append(types.Content(role="user", parts=response_parts))
        shared_state.set_status("IDLE")
        return True

    def run_loop(self, max_steps: int = 200):
        """Run the full autonomous loop."""
        shared_state.set_max_steps(max_steps)

        for step in range(max_steps):
            if not self.robot.is_running():
                break

            # Check for audience commands
            cmd = shared_state.pop_command()
            if cmd:
                self.inject_command(cmd)

            print(f"\n--- Step {step + 1}/{max_steps} ---")
            if not self.run_one_step():
                break

        shared_state.set_status("IDLE")

    def inject_command(self, command: str):
        """Inject a human command into the conversation."""
        cam_parts = self._capture_cameras()
        parts = [types.Part(text=f"Human command: \"{command}\". Adapt your plan.")]
        parts.extend(cam_parts)
        self.history.append(types.Content(role="user", parts=parts))
