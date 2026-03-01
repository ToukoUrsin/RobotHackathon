# VLM + ACT + LeKiwi: Full System Architecture

## This Has Been Done Before (Real-World Proof)

| System | What It Does | Success Rate | Hardware | Open Source? |
|--------|-------------|-------------|----------|-------------|
| **OK-Robot** (NYU) | Drives around homes, finds objects by name, picks them up | **58% cluttered, 82% clean rooms** | Hello Stretch ($25K) | Yes |
| **COME-Robot** (BIGAI) | GPT-4V looks at camera, reasons about scene, sends drive/pick commands | **75% tabletop, 65% mobile** | Kinova arm + mobile base | No |
| **BUMBLE** (UT Austin) | GPT-4o orchestrates building-wide navigation + manipulation | **47%** (15-min multi-room tasks) | PAL TIAGo | Yes |
| **TidyBot** (Stanford) | LLM decides where objects belong, robot tidies room | **85%** | Kinova + mobile base | Yes |
| **Stretch AI** (Hello Robot) | LLM agent controls mobile manipulator for home tasks | Demonstrated | Hello Stretch ($25K) | Yes |
| **OmniFetch** | SO-100 on mobile base using LeRobot ACT policies | Demonstrated | SO-100 + OmniBot (~$500) | Partial |

**Key insight:** OK-Robot gets **82% success in clean rooms** -- and your hackathon setup (no obstacles, same height surfaces) is essentially a clean room. This is very achievable.

**OmniFetch is literally your setup** -- SO-100 arm on an omnidirectional mobile base using LeRobot. They just used teleop for navigation instead of a VLM. Adding a VLM brain would be the natural upgrade.

---

## The Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    CLOUD (H100 / Verda)                  │
│                                                          │
│  ┌──────────────────────────────────────────┐           │
│  │  VLM (Gemini Robotics-ER / GPT-4o /     │           │
│  │  Claude)                                  │           │
│  │                                           │           │
│  │  Receives: camera frame + task command    │           │
│  │  Returns: JSON with action to take        │           │
│  │                                           │           │
│  │  Example output:                          │           │
│  │  {"action": "drive", "direction": "left", │           │
│  │   "distance": 0.3}                        │           │
│  │  or                                       │           │
│  │  {"action": "pick", "object": "red cup"}  │           │
│  └──────────────────────────────────────────┘           │
│                                                          │
└──────────────────────┬──────────────────────────────────┘
                       │ WebSocket / HTTP
                       │ ~100-300ms round-trip
┌──────────────────────▼──────────────────────────────────┐
│               JETSON ORIN NANO (on LeKiwi)               │
│                                                          │
│  ┌─────────────┐  ┌──────────────┐  ┌────────────────┐ │
│  │ Camera      │  │ State Machine│  │ ACT Policy     │ │
│  │ Capture     │──│              │──│ (local, 30Hz)  │ │
│  │ (USB cams)  │  │ IDLE →       │  │                │ │
│  │             │  │ DRIVING →    │  │ Runs when      │ │
│  │ Sends frame │  │ APPROACHING →│  │ state =        │ │
│  │ to cloud    │  │ PICKING →    │  │ PICKING/PLACING│ │
│  │ every ~1s   │  │ PLACING →    │  │                │ │
│  │             │  │ DONE         │  │ Trained on     │ │
│  └─────────────┘  └──────┬───────┘  │ 50-150 demos   │ │
│                          │          └────────────────┘ │
│                   ┌──────▼───────┐                      │
│                   │ Motor Control│                      │
│                   │ - 3 wheels   │                      │
│                   │ - 6 arm DOF  │                      │
│                   │ - 1 gripper  │                      │
│                   └──────────────┘                      │
└─────────────────────────────────────────────────────────┘
```

---

## How It Works Step by Step

### 1. User says: "Clean up the cups from the table"

### 2. VLM SEES THE ROOM (cloud)
- Jetson sends camera frame to cloud VLM
- VLM responds: `{"action": "drive", "target": "table with cups", "direction": "forward", "speed": "slow"}`

### 3. LEKIWI DRIVES (local, scripted)
- State machine translates VLM command into wheel velocities
- Simple: `drive_forward(speed=0.2, duration=2.0)` or `turn_left(angle=30)`
- LeKiwi's 3 omniwheels handle the motion
- No ML needed for this -- just `robot.set_velocity(vx, vy, vtheta)`

### 4. VLM CHECKS POSITION (cloud)
- Send another frame: "Am I close enough to the cups?"
- VLM: `{"action": "pick", "object": "blue cup", "position": "center-left"}`
- Or: `{"action": "drive", "direction": "forward", "distance": 0.1}` (need to get closer)

### 5. ACT PICKS UP THE CUP (local, learned)
- State machine switches to PICKING mode
- ACT policy takes over motor control at 30Hz
- ACT was trained on 150 demos of picking up various objects
- ACT runs entirely on Jetson -- no network latency

### 6. VLM DECIDES WHERE TO PUT IT (cloud)
- Send frame showing robot holding cup
- VLM: `{"action": "drive", "target": "kitchen counter", "direction": "right"}`

### 7. LEKIWI DRIVES TO DROP LOCATION (local, scripted)

### 8. ACT PLACES THE CUP (local, learned)

### 9. VLM CHECKS: "Any more cups?" → Loop or done

---

## What You Need to Build

### Already exists (no work needed):
- LeKiwi hardware + motor control (LeRobot)
- ACT training pipeline (LeRobot)
- Camera capture on Jetson
- Cloud VLM APIs (Gemini, GPT-4o, Claude)

### You need to build:
1. **State machine** (~100 lines of Python) -- routes between VLM planning and ACT execution
2. **VLM client** (~50 lines) -- sends camera frames to cloud API, parses JSON response
3. **Navigation translator** (~50 lines) -- converts VLM commands to LeKiwi wheel velocities
4. **ACT training data** -- 50-150 teleoperation demos of picking/placing objects

### You do NOT need to build:
- SLAM or mapping (VLM handles spatial reasoning from camera)
- Object detection (VLM identifies objects)
- Path planning (simple drive commands, no obstacles)
- Any ML for navigation

---

## VLM API Options

### Gemini Robotics-ER (Best for Robots)
- Purpose-built for robot control
- Returns structured function calls
- Understands spatial coordinates from images
- API: `gemini-robotics-er-1.5-preview`
- [Docs](https://ai.google.dev/gemini-api/docs/robotics-overview)

```python
from google import genai
client = genai.Client()

# Define robot actions as tools
tools = [drive_forward, turn_left, turn_right, pick_object, place_object]

response = client.models.generate_content(
    model="gemini-robotics-er-1.5-preview",
    contents=[camera_image, "Pick up all the cups and put them on the counter"],
    config=types.GenerateContentConfig(temperature=0.3, tools=tools)
)
```

### GPT-4o (Most Proven)
- Used by COME-Robot (75% success) and BUMBLE (47%)
- Strong spatial reasoning
- Reliable function calling

### Claude (Good Alternative)
- Strong reasoning and code generation
- Used in FAEA paper for robot control (85-96% in sim)

---

## Navigation is Simple (No ML Needed)

Since your hackathon room has:
- No obstacles (chairs, etc.)
- Same-height surfaces
- Clear floor space

Navigation is just:
```python
def execute_vlm_drive_command(command):
    if command["direction"] == "forward":
        robot.set_velocity(vx=0.2, vy=0, vtheta=0)
        time.sleep(command.get("duration", 1.0))
    elif command["direction"] == "left":
        robot.set_velocity(vx=0, vy=0.2, vtheta=0)  # omni-wheel strafe
        time.sleep(command.get("duration", 1.0))
    elif command["direction"] == "turn_left":
        robot.set_velocity(vx=0, vy=0, vtheta=0.5)
        time.sleep(command.get("duration", 0.5))
    robot.set_velocity(0, 0, 0)  # stop
```

The VLM handles all the "thinking" -- which direction, how far, when to stop. The robot just executes simple velocity commands.

---

## Data Collection Strategy

Train ACT on **one general skill: pick-and-place diverse objects**

| Demo Category | Count | Objects |
|--------------|-------|---------|
| Picking cups | 25 | Various cups, different positions |
| Picking bottles | 25 | Water bottles, different angles |
| Picking small items | 25 | Pens, markers, small toys |
| Picking misc | 25 | Anything else available |
| Placing on surface | 25 | Place at various target positions |
| Placing in container | 25 | Place into a box/bin |

**Total: ~150 demos** with spatial diversity (6 position bins, orientation variation)

The VLM tells ACT WHEN to pick and WHERE to place. ACT just needs to be good at the physical grasping motion, which generalizes across objects if your demos are diverse enough.

---

## Hackathon Timeline

### Pre-hackathon (at home):
1. Set up Jetson + LeRobot + LeKiwi (test basic teleoperation)
2. Write the state machine + VLM client code (~200 lines total)
3. Test VLM API calls with static images from your cameras
4. Record 150 diverse pick-and-place demos
5. Train ACT on cloud GPU (~2 hours)
6. Test ACT picking on stationary robot

### At hackathon:
1. Set up robot in the room
2. Test VLM navigation (drive around, VLM guides)
3. Test full pipeline: VLM navigates → ACT picks → VLM navigates → ACT places
4. Demo and record video

---

## Why This Wins

1. **Mobile manipulation** -- most teams use stationary arms. A robot driving around a room is way more impressive.
2. **Language-controlled** -- "clean up the cups" is more impressive than pressing a button
3. **Multi-step** -- drive → find → pick → drive → place → repeat
4. **Generalizes** -- works on objects it hasn't seen (VLM identifies, ACT grasps)
5. **Novel architecture** -- no one has done cloud VLM + LeKiwi + ACT before. OmniFetch is the closest but used teleop navigation.

---

## Sources

- [OK-Robot](https://ok-robot.github.io/) -- 82% in clean rooms, open source
- [COME-Robot](https://come-robot.github.io/) -- GPT-4V controlled mobile manipulator, 75%
- [BUMBLE](https://robin-lab.cs.utexas.edu/BUMBLE/) -- GPT-4o building-wide manipulation
- [TidyBot](https://tidybot.cs.princeton.edu/) -- LLM-guided room tidying, 85%
- [Stretch AI](https://github.com/hello-robot/stretch_ai) -- open-source LLM robot agent
- [OmniFetch](https://www.hackster.io/cl-home-team/omnifetch-omnibot-amr-and-lerobot-ai-5591a8) -- SO-100 on mobile base
- [Gemini Robotics-ER API](https://ai.google.dev/gemini-api/docs/robotics-overview)
- [SayCan](https://say-can.github.io/) -- LLM + affordance scoring
- [Code as Policies](https://arxiv.org/abs/2209.07753) -- LLM generates robot control code
