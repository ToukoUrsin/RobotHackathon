# LLM-Controlled Autonomous Cleanup Robot

## Overview

An autonomous mobile robot that patrols an area, identifies different types of trash using vision, reasons about what to do with each piece, narrates its thinking out loud, and takes action — grabbing, sorting into a box, or throwing into a distant bin. Audience members can give it natural language commands.

**Gemini 3.0 Flash** is the brain. **ACT** is the hands. Everything else is hardcoded.

```
                        ┌──────────────────┐
                        │   Audience /     │
                        │   Judge says:    │
                        │  "Clean this up" │
                        └────────┬─────────┘
                                 │ voice / text
                                 ▼
┌─────────────────────────────────────────────────────────────┐
│                     Gemini 3.0 Flash                        │
│                (Cloud API, function calling)                 │
│                                                             │
│  Sees: front camera image                                   │
│  Reasons: "I see a green piece to my left and a red piece   │
│            ahead. Green goes in the box, red gets thrown.    │
│            Let me go for the green one first."              │
│  Narrates: outputs reasoning text → display / TTS           │
│  Decides: which tool to call next                           │
│  Tools: move, turn, grab, place_in_box, throw, look, say   │
└──────────────────────────┬──────────────────────────────────┘
                           │ API calls
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                Jetson Orin Nano (on robot)                   │
│                                                             │
│  ┌──────────┐  ┌──────────┐  ┌───────────┐  ┌───────────┐ │
│  │ Front    │  │ Gemini   │  │  Motor    │  │ Display / │ │
│  │ Camera   │──│ Client + │──│  Control  │  │   TTS     │ │
│  │ (USB)    │  │ Dispatch │  │ (Serial)  │  │ (narrate) │ │
│  └──────────┘  └──────────┘  └───────────┘  └───────────┘ │
│  ┌──────────┐       │                                       │
│  │ Top-down │       │                                       │
│  │ Camera   │  (ACT only)                                   │
│  │ (USB)    │       │                                       │
│  └──────────┘       │                                       │
│       ┌─────────────┼─────────────┬────────────┐            │
│       ▼             ▼             ▼            ▼            │
│  ┌─────────┐  ┌──────────┐  ┌──────────┐ ┌────────┐       │
│  │  ACT    │  │ Hardcoded│  │ Hardcoded│ │  Say / │       │
│  │  Grab   │  │ Place in │  │  Throw   │ │ Narrate│       │
│  │ (model) │  │   Box    │  │          │ │        │       │
│  └─────────┘  └──────────┘  └──────────┘ └────────┘       │
└─────────────────────────────────────────────────────────────┘
```

---

## What Makes This a Winner

| Element | Why It Impresses |
|---------|-----------------|
| **LLM brain with tool-use** | Cutting-edge architecture. Shows the robot *thinks*, not just executes. |
| **Narrated reasoning** | Judges SEE the robot's thought process. "I see green trash to my left..." |
| **Mobile manipulation** | Most teams use stationary arms. Driving around is visually striking. |
| **Sorting decisions** | Green → box, red → throw. The LLM makes real choices, not if-statements. |
| **Throwing** | Crowd-pleaser. Unexpected, memorable, fun. |
| **Audience interaction** | "Hey robot, clean up that corner" — judges love participation. |
| **Graceful failure** | If grab fails: "Hmm, missed it. Let me try again." LLM makes failures look smart. |
| **ACT foundation** | Proven winner tech underneath. Reliable where it counts. |

### The Demo Narrative

```
Judge: "Clean up this area."

Robot: "Let me take a look around..."
       *rotates, scans*
       "I see a green piece about 40cm to my left and a red piece ahead.
        Green goes in the recycling box. Let me get the green one first."
       *turns left, drives forward*
       "I'm close enough now. Grabbing..."
       *ACT model executes grab*
       "Got it! Placing in the recycling box."
       *hardcoded place_in_box*
       "Done. Now let me get that red one..."
       *turns, drives*
       "This one gets thrown. Watch this!"
       *hardcoded throw into distant bin*
       "Nice! Let me check if there's more..."
       *scans*
       "Area looks clean! All done."
```

---

## The Tools (Skills)

### 1. `grab` — ACT Model (NEEDS TRAINING)

**What it does:** Reach out, grab a trash piece in front of the robot, close gripper, retract to a consistent "holding" position.

**Implementation:** ACT policy trained on teleoperated demos.

**Camera setup for ACT:**
- **Front camera** — sees the trash piece and arm approach
- **Top-down camera** — sees the spatial layout, depth cues
- Both cameras feed into ACT during training AND inference
- (Gemini only uses the front camera for navigation decisions)

**Training plan:**
- Collect **50-75 demos** with spatial diversity
  - 5 positions across reachable area, ~10-15 demos each
  - Vary trash orientation (-45 to +45 degrees)
- **Critical**: look at camera feeds during teleop, NOT the robot
- **End state must be consistent** — gripper closed, arm retracted to same position every time
- Training: ACT, 50K-100K steps on cloud H100 (~1-2 hours)

### 2. `place_in_box` — Hardcoded Trajectory

**What it does:** From the holding position, move arm to drop item into the attached box.

**How to build:**
1. Position arm at the grab end-state (holding position)
2. Teleop slowly to box drop position
3. Open gripper
4. Record joint angles at 3-5 keyframes
5. Replay as interpolated trajectory

### 3. `throw` — Hardcoded Trajectory

**What it does:** From holding position, execute a throw to fling the item.

**How to build:**
1. Start from holding position
2. Wind up (arm back)
3. Swing forward fast + open gripper at release point
4. Record keyframes, replay with velocity interpolation
5. Aim at a specific target bin (even if hardcoded for one location)

### 4. `move(distance_cm)` — Hardcoded Navigation

**What it does:** Drive forward (positive) or backward (negative) by N cm.

**Implementation:** Timed wheel velocity using omni kinematics from `drive_lekiwi.py`.

**Calibration:** Run forward 1 second → measure distance → compute cm/sec.

### 5. `turn(degrees)` — Hardcoded Navigation

**What it does:** Rotate in place. Positive = left, negative = right.

**Implementation:** Timed rotation using omni kinematics.

**Calibration:** Spin 1 second → measure rotation → compute deg/sec.

### 6. `look` — Camera Capture

**What it does:** Capture fresh front camera frame, send to Gemini.

**Implementation:** `cv2.VideoCapture` → JPEG → base64 → Gemini API.

### 7. `say(message)` — Narration

**What it does:** Display Gemini's reasoning on screen (and optionally TTS).

**Implementation options (pick easiest):**
- **Minimum viable:** Print to terminal / display on connected monitor
- **Better:** Show on a tablet/phone mounted on robot via simple web UI
- **Best:** Google Cloud TTS or local `pyttsx3` for spoken narration

Gemini will naturally produce reasoning text. We just need to surface it.

---

## Gemini Integration

### System Prompt

```
You are an autonomous cleanup robot with a personality. You see through your front
camera and control a mobile base with a robotic arm.

YOUR MISSION: Patrol the area, find trash, and clean it up. Sort items by color:
- GREEN pieces → place in your recycling box (place_in_box)
- RED pieces → throw into the distant bin (throw)
- Other colors → your choice, explain your reasoning

You can call these tools:
- look(): Take a fresh camera photo. ALWAYS call this after moving.
- move(distance_cm): Drive forward (positive) or backward (negative), max 100cm
- turn(degrees): Rotate left (positive) or right (negative), max 180°
- grab(): Pick up the trash piece directly in front of you (within 25cm reach)
- place_in_box(): Place held item in your recycling box
- throw(): Throw held item toward the distant bin
- say(message): Narrate your thinking out loud for the audience

PERSONALITY & NARRATION:
- Always say() what you're thinking before acting
- Be enthusiastic but concise: "Ooh, I see a green piece! Let me grab that."
- When you fail, be self-aware: "Hmm, missed it. Let me reposition and try again."
- Celebrate successes: "Got it! Into the box it goes."
- When someone gives you a command, acknowledge it naturally

STRATEGY:
1. say() your plan, then look() to see surroundings
2. Identify trash pieces — note color, direction, approximate distance
3. say() which one you're going for and why
4. Turn and move to get within arm reach (~20cm)
5. look() to confirm you're close enough
6. grab() the piece
7. Decide: place_in_box() or throw() based on color
8. say() what you did, then look() for the next piece
9. If no more trash: say("Area looks clean!") and stop

IMPORTANT RULES:
- Always look() after any move/turn to update your view
- Get CLOSE before grabbing — arm reach is only 25cm
- If grab fails, say so, reposition, and retry (max 2 retries then move on)
- Make ONE tool call at a time, wait for the result
```

### Function Calling Setup

```python
tools = [
    {
        "name": "look",
        "description": "Take a fresh camera photo to see surroundings. Call after any movement.",
        "parameters": {}
    },
    {
        "name": "move",
        "description": "Drive forward (positive) or backward (negative) by centimeters.",
        "parameters": {
            "distance_cm": {
                "type": "number",
                "description": "Distance in cm. Positive=forward, negative=backward. Range: -100 to 100"
            }
        }
    },
    {
        "name": "turn",
        "description": "Rotate in place. Positive=left, negative=right.",
        "parameters": {
            "degrees": {
                "type": "number",
                "description": "Degrees to turn. Positive=left, negative=right. Range: -180 to 180"
            }
        }
    },
    {
        "name": "grab",
        "description": "Pick up trash directly in front of robot. Must be within 25cm. Uses AI model.",
        "parameters": {}
    },
    {
        "name": "place_in_box",
        "description": "Place held item into recycling box on robot. Call only after successful grab.",
        "parameters": {}
    },
    {
        "name": "throw",
        "description": "Throw held item toward distant bin. Call only after successful grab.",
        "parameters": {}
    },
    {
        "name": "say",
        "description": "Narrate your thinking for the audience. Keep it short and natural.",
        "parameters": {
            "message": {
                "type": "string",
                "description": "What to say. 1-2 sentences max."
            }
        }
    }
]
```

### Control Loop (Pseudocode)

```python
import google.generativeai as genai

conversation_history = []
last_frame = None

def run_robot():
    # Initial greeting
    display_narration("Hello! I'm ready to clean up. Let me take a look around.")

    while True:
        # 1. Get Gemini's next action
        response = model.generate_content(
            contents=conversation_history,
            tools=tool_declarations,
        )

        # 2. Handle text response (narration) vs tool call
        if response.text:
            display_narration(response.text)

        if not response.candidates[0].content.parts:
            break  # Gemini decided to stop

        for part in response.candidates[0].content.parts:
            if part.function_call:
                tool = part.function_call
                result = execute_tool(tool.name, dict(tool.args))

                # 3. Feed result back to Gemini
                conversation_history.append(
                    function_response(tool.name, result)
                )

def execute_tool(name, args):
    if name == "look":
        frame = capture_front_camera()
        last_frame = frame
        return {"image": frame, "status": "Photo taken"}

    elif name == "move":
        cm = args["distance_cm"]
        execute_wheel_move(cm)
        return {"status": f"Moved {cm}cm"}

    elif name == "turn":
        deg = args["degrees"]
        execute_wheel_turn(deg)
        return {"status": f"Turned {deg} degrees"}

    elif name == "grab":
        success = run_act_policy()  # Both cameras feed into ACT
        return {"status": "Holding item" if success else "Grab failed"}

    elif name == "place_in_box":
        replay_trajectory("place_in_box")
        return {"status": "Item placed in box"}

    elif name == "throw":
        replay_trajectory("throw")
        return {"status": "Item thrown"}

    elif name == "say":
        display_narration(args["message"])
        return {"status": "Said it"}
```

---

## What We Need to Train

### ONLY ONE MODEL: ACT for `grab`

Everything else is hardcoded or API-based. This is the critical path.

**Data Collection Protocol:**

| Parameter | Value |
|-----------|-------|
| Task | Grab trash piece, close gripper, retract to holding position |
| Demos needed | **50 minimum**, 75 ideal |
| Cameras | **Both** — front + top-down (ACT uses both views) |
| Spatial diversity | 5 positions, 10-15 demos each |
| Orientation diversity | Vary trash angle -45 to +45 degrees |
| Recording FPS | 30 FPS |
| End state | **CONSISTENT** — same retracted holding position every time |

**Training:**

```bash
python lerobot/scripts/train.py \
  --policy.type=act \
  --dataset.repo_id=${HF_USER}/trash_grab \
  --output_dir=outputs/act_grab \
  --training.num_steps=100000 \
  --training.batch_size=8 \
  --wandb.enable=true
```

---

## Timeline (24 Hours)

### PHASE 1 — Hours 0-3: Data Collection (CRITICAL PATH)

- [ ] Set up workspace: consistent lighting, clear background
- [ ] Mount and position both cameras (front + top-down)
- [ ] Validate camera feeds: "can I do this task just watching the screens?"
- [ ] Record 5 test episodes, visualize, verify quality
- [ ] Collect **50-75 demos** of the grab skill
  - Vary trash position (5 zones, 10-15 each)
  - Vary trash orientation
  - **Always end in the same holding position**
  - Look at camera feeds, NOT the robot
- [ ] Upload dataset to HuggingFace Hub

### PHASE 2 — Hours 3-5: Train ACT + Build Skills (PARALLEL)

**Track A: Training (background)**
- [ ] Launch ACT training on cloud H100 (~2 hours)
- [ ] Monitor loss on WandB

**Track B: Build hardcoded skills**
- [ ] Record `place_in_box` trajectory (3-5 keyframes from holding pos → box → open)
- [ ] Record `throw` trajectory (wind up → swing → release)
- [ ] Build trajectory replay function (interpolate keyframes)
- [ ] Test both skills manually on robot

### PHASE 3 — Hours 5-7: Navigation + Gemini (PARALLEL with Track B)

- [ ] Implement `move(cm)` with wheel kinematics
- [ ] Implement `turn(degrees)` with rotation kinematics
- [ ] Calibrate both (measure actual cm/sec and deg/sec)
- [ ] Implement `look()` — capture → JPEG → base64
- [ ] Implement `say()` — print to screen (upgrade to TTS if time permits)
- [ ] Set up Gemini 3.0 Flash API client with function calling
- [ ] Write system prompt
- [ ] Write main control loop

### PHASE 4 — Hours 7-9: Deploy ACT + Wire Everything

- [ ] Download trained ACT checkpoint
- [ ] Test `grab` standalone — does it work?
- [ ] If <50% success → collect 25 more demos, retrain
- [ ] Wire all tools into the dispatch loop
- [ ] Test: Gemini can call each tool and get results back

### PHASE 5 — Hours 9-14: Integration Testing

- [ ] Full loop: look → drive → grab → place/throw → repeat
- [ ] Debug common issues:
  - Gemini grabs too early? → Adjust prompt ("get closer first")
  - Navigation overshoot? → Recalibrate cm/sec
  - Grab misses? → Check positioning, maybe collect more data
- [ ] Test sorting: green → box, red → throw
- [ ] Test with multiple trash pieces (does it loop?)
- [ ] Test audience commands: "go clean up over there"

### PHASE 6 — Hours 14-18: Polish

- [ ] Tune system prompt based on observed behavior
- [ ] Add retry logic (grab fails → "Let me try again")
- [ ] Add narration display (terminal, web UI, or mounted screen)
- [ ] Optimize loop speed
- [ ] Add a "done" state — robot announces area is clean
- [ ] Handle edge cases (no trash found → patrol/search pattern)

### PHASE 7 — Hours 18-24: Demo + Buffer

- [ ] Practice the full demo 3+ times
- [ ] Record demo video
- [ ] Prepare talking points for judges
- [ ] Set up backup: keyboard teleop + ACT grab (no Gemini needed)
- [ ] Buffer for last-minute fixes

---

## Key Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| ACT grab doesn't work | **Critical** | Start data NOW. 50 diverse demos. Can retrain in 2hrs. |
| Gemini API latency | Medium | ~0.5-1s per call is fine for this use case. Robot isn't speed-critical. |
| Gemini makes bad decisions | Medium | Tune system prompt. Add guardrails ("don't grab if >30cm away"). |
| Network drops at venue | Low | Venue has strong internet. Not a concern. |
| Navigation calibration off | Low | Easy to recalibrate. Run 1 sec, measure, adjust. |
| Hardcoded trajectories misalign | Medium | Record from exact grab end-state. Test multiple times. |
| Throw misses target | Low | It's a crowd-pleaser even if accuracy is mediocre. Aim roughly. |

---

## File Structure

```
RobotHackathon/
├── main.py                    # Main control loop (Gemini + tool dispatch)
├── gemini_client.py           # Gemini API wrapper with function calling
├── skills/
│   ├── grab.py                # ACT model loading + inference (both cameras)
│   ├── place_in_box.py        # Hardcoded trajectory replay
│   ├── throw.py               # Hardcoded trajectory replay
│   ├── navigation.py          # move() and turn() with wheel control
│   └── camera.py              # Camera capture + encoding for Gemini
├── hardware/
│   ├── arm_control.py         # SO-101 arm motor interface
│   └── wheel_control.py       # LeKiwi wheel motor interface
├── narration/
│   └── display.py             # Show Gemini's narration (terminal / web / TTS)
├── trajectories/
│   ├── place_in_box.json      # Recorded keyframes
│   └── throw.json             # Recorded keyframes
├── config.py                  # Ports, motor IDs, API keys, calibration
└── record_trajectory.py       # Utility to record hardcoded trajectories
```

---

## ACT vs VLA Decision

**ACT. No question.**

| Factor | ACT | SmolVLA |
|--------|-----|---------|
| Training time | 1-2 hrs | 4+ hrs |
| Inference speed | 30 FPS | 10-15 FPS |
| Hackathon wins | Every winner | 0 wins |
| Complexity | Low | High (normalization bugs) |
| Time available | <24 hours | <24 hours |

Language conditioning (SmolVLA's advantage) doesn't matter — we have ONE grab skill. Gemini handles all the language reasoning. ACT does the physical skill.

---

## Summary

| Component | Implementation | Time to build |
|-----------|---------------|---------------|
| **Brain** | Gemini 3.0 Flash (cloud API, function calling) | 2-3 hours |
| **Grab** | ACT model (50-75 demos + 2hr training) | 5-6 hours total |
| **Place in box** | Hardcoded trajectory | 30 min |
| **Throw** | Hardcoded trajectory | 30 min |
| **Navigation** | Timed wheel commands + calibration | 1-2 hours |
| **Narration** | Display Gemini's text output | 30 min |
| **Integration** | Wire everything together | 2-3 hours |
| **Testing** | Full loop debugging | 4-5 hours |
| **Buffer** | Demo prep + fixes | 4-6 hours |

**Total: fits in 24 hours with buffer.**

The winning formula: **proven manipulation (ACT) + novel orchestration (LLM tool-use) + personality (narration) + entertainment (throwing) + audience interaction**. No one else at the hackathon will have a robot that explains what it's thinking while it works.
