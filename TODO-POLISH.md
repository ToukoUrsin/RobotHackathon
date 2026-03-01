# Demo Polish Plan — Everything Left to Build

## What's Already Working

- [x] Gemini 3 Flash brain with 7 tools (look, move, turn, grab, place_in_box, throw, say)
- [x] MuJoCo sim with navigation (calibrated move/turn), IK grab, hardcoded place/throw
- [x] Full autonomous loop: Gemini sees camera → reasons → calls tools → narrates
- [x] Interactive mode for text commands
- [x] Gemini correctly identifies colored cubes, narrates reasoning, makes sorting decisions
- [x] TTS voice (edge-tts + mpv) with non-blocking speech
- [x] Sound effects (startup chime, grab, success, throw, error)
- [x] Web dashboard (Flask, shadcn-style dark theme, camera feed, narration, action log)
- [x] Audience text commands via dashboard
- [x] Audience voice commands via Web Speech API (mic button on dashboard)
- [x] Startup sequence (wave, look around, narrate)
- [x] Victory sequence (celebrate, 360 spin)
- [x] Personality-rich system prompt (Wall-E meets stand-up comedian)

---

## Priority 1: Robot Voice (TTS) — 1 hour

**The single biggest wow factor.** A robot that talks while it works is 10x more impressive than text on a screen.

### Option A: Edge TTS (RECOMMENDED)
- **Speed:** 0.6s per sentence — fast enough to feel real-time
- **Quality:** Microsoft neural voices, sounds natural
- **Cost:** Free, no API key needed
- **How:** Generate MP3 → play with mpv (async, non-blocking)

### Option B: Gemini TTS
- **Speed:** ~2-3s per sentence — noticeable delay
- **Quality:** Good
- **Use for:** Special moments (intro, victory) where latency is OK

### Implementation
- [ ] Add `speak()` function: text → edge_tts → mpv (non-blocking, fire-and-forget)
- [ ] Hook it into the `say` tool — every `say()` call also speaks
- [ ] Pick a good voice: `en-US-GuyNeural` (friendly male) or `en-US-JennyNeural` (friendly female)
- [ ] Make speech non-blocking so the robot doesn't freeze while talking

```python
# Non-blocking speech — fire and forget
async def speak(text):
    comm = edge_tts.Communicate(text, "en-US-GuyNeural")
    await comm.save("/tmp/robot_speech.mp3")
    subprocess.Popen(["mpv", "--no-video", "/tmp/robot_speech.mp3"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
```

---

## Priority 2: Live Display Dashboard — 2 hours

Show the audience what the robot sees and thinks. This is what makes Gemini's reasoning *visible*.

### Simple Terminal Display (30 min)
Use `rich` (already installed) for a beautiful terminal dashboard:
- Camera feed: save latest frame as image, display path
- Robot status: current action, holding item?
- Gemini thinking: last narration in big text
- Tool history: scrolling log of tool calls

### Web Dashboard (1.5 hours, much cooler)
Simple Flask/FastAPI page showing:

```
┌──────────────────────────────────────────────────┐
│  🤖 CLEANUP ROBOT — Live View                    │
├─────────────────────┬────────────────────────────┤
│                     │                            │
│   [Camera Feed]     │   🧠 Robot Thinking:       │
│   (live updating)   │                            │
│                     │   "I see a green piece     │
│                     │    about 30cm to my left.  │
│                     │    Green goes in the box!" │
│                     │                            │
│                     │   📋 Action Log:           │
│                     │   > look()                 │
│                     │   > say("I see a green..") │
│                     │   > turn(-30)              │
│                     │   > move(20)               │
│                     │   > grab()  ✅             │
│                     │   > place_in_box()  ✅     │
├─────────────────────┴────────────────────────────┤
│  💬 "Clean up that corner!" [Send]               │
└──────────────────────────────────────────────────┘
```

- [ ] Install Flask: `uv pip install flask`
- [ ] Build single-page dashboard with auto-refreshing camera + narration
- [ ] Add text input for audience commands
- [ ] Stream narration updates via Server-Sent Events (SSE) or polling
- [ ] Display on a laptop/tablet next to the robot

---

## Priority 3: Voice Input (Audience Interaction) — 1 hour

Let audience members speak to the robot instead of typing.

### Option A: Google Speech Recognition (simplest)
```bash
uv pip install SpeechRecognition pyaudio
```
- Use laptop microphone
- `speech_recognition` with Google's free API
- On recognized speech → `brain.inject_command(text)`

### Option B: Gemini Live Audio (fancier, if time permits)
- Use Gemini's native audio input capabilities
- Same API, just add audio modality

### Implementation
- [ ] Add a "listen" button or always-on mic mode
- [ ] Speech → text → inject_command()
- [ ] Robot acknowledges: "I heard you say 'clean up the corner'. On it!"

---

## Priority 4: Intro & Outro Sequences — 30 min

### Startup Sequence
When the demo starts, the robot does a little performance:
1. Arm does a wave motion (hardcoded trajectory)
2. Robot speaks: "Hello everyone! I'm the cleanup robot. Give me a task and I'll take care of it!"
3. Looks around (spins slowly)
4. "I see some mess. Let me get to work!"

### Victory Sequence
When area is clean:
1. Robot speaks: "All clean! That's my job done."
2. Arm does a little celebratory wiggle
3. Optional: spins in place

### Failure Recovery
When something goes wrong:
1. "Hmm, that didn't work. Let me try a different approach."
2. Backup, reposition, retry
3. If repeated failure: "This one's tricky! I'll come back to it."

- [ ] Add `wave()` hardcoded trajectory
- [ ] Add `celebrate()` hardcoded trajectory
- [ ] Add startup/victory sequences to main.py
- [ ] Tune system prompt for graceful failure narration

---

## Priority 5: Better System Prompt & Personality — 30 min

The current prompt works but could be more entertaining:

- [ ] Add humor: "Oops, gravity wins again" when drop fails
- [ ] Add commentary: "Red one goes in the recycling... yeet!" before throw
- [ ] Reference audience: "Watch this throw!" before throwing
- [ ] Add curiosity: "Hmm, what's this blue one? I think I'll save it for later"
- [ ] Make sorting reasoning visible: "Green = recycle, red = throw. I don't make the rules!"

---

## Priority 6: Sound Effects — 30 min

Small audio cues make the demo feel polished:

- [ ] Startup chime when robot boots
- [ ] Mechanical whirr sound when moving/turning
- [ ] Grab sound (click/clamp)
- [ ] Success ding when placing in box
- [ ] Whoosh for throw
- [ ] Can use free sounds from freesound.org or generate with Gemini audio

---

## Priority 7: Real Hardware Integration — 2 hours (when friend is ready)

When friend's ACT model is trained and real hardware is available:

- [ ] Create `robot_real.py` mirroring `SimRobot` interface
  - `move()` → timed wheel velocity via Feetech serial
  - `turn()` → timed rotation via Feetech serial
  - `capture_front_camera()` → cv2.VideoCapture → JPEG
  - `grab()` → load ACT checkpoint, run inference loop
  - `place_in_box()` → replay real recorded trajectory
  - `throw()` → replay real recorded trajectory
- [ ] Calibrate real navigation (cm/sec, deg/sec)
- [ ] Record real hardcoded trajectories for place/throw
- [ ] Switch `main.py` to use `--real` flag

---

## Execution Order (Time Budget)

Given limited hackathon time, do these in order:

| # | Task | Time | Impact |
|---|------|------|--------|
| 1 | **TTS voice** (edge-tts) | 30-45 min | 🔥🔥🔥🔥🔥 Biggest single improvement |
| 2 | **Startup/outro sequences** | 30 min | 🔥🔥🔥 Sets the stage |
| 3 | **Better prompt personality** | 15 min | 🔥🔥🔥 Makes narration entertaining |
| 4 | **Web dashboard** | 1-2 hrs | 🔥🔥🔥🔥 Visual wow factor for judges |
| 5 | **Voice input** | 30-45 min | 🔥🔥🔥 Audience interaction |
| 6 | **Sound effects** | 15-30 min | 🔥🔥 Polish |
| 7 | **Real hardware** | 2+ hrs | 🔥🔥🔥🔥🔥 The real deal (when ACT is ready) |

**Minimum viable demo (2 hours):** TTS + startup sequence + tuned prompt = robot that talks, introduces itself, cleans up, narrates everything.

**Full demo (4-5 hours):** All of the above + web dashboard + voice input.

---

## Quick Wins — Do These Right Now

1. **TTS is 20 lines of code** — biggest bang for buck
2. **Prompt tuning is 0 lines of code** — just edit the string
3. **Startup wave is 1 hardcoded trajectory** — 10 minutes
