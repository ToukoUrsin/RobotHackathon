# Hackathon Challenge & Past Projects

## Challenge 2 (Our Challenge)

> **Automate the most impressive task using one LeRobot SO101 arm mounted on an omnidirectional LeKiwi platform, powered by a Jetson Orin Nano using robot learning techniques like (but not limited to) RL, VLA or imitation.**

**Prize:** $5,000
**Key constraint:** No overnight stays -- plan and prep in advance!

---

## Past Hackathon Projects & Winning Ideas

### LeRobot Worldwide Hackathon (June 2025)

[Winners](https://huggingface.co/spaces/LeRobot-worldwide-hackathon/all-winners) | [Blog](https://kamathsblog.com/lerobot-worldwide-hackathon)

- 100+ local events globally, 3,000+ registered participants, 40+ countries
- SO-100 and SO-101 arms were the primary hardware
- SmolVLA was the featured VLA model

**Notable projects:**
- **T-shirt folding** (dual-arm SO-100, ACT, 85 demos) -- [Devpost](https://devpost.com/software/japanese-folding-technique-dual-arm-robot)
- **Medicine sorting** (~70% success rate with SmolVLA)
- **Cube stacking** with SmolVLA fine-tuning
- **Donut packing, pasta making, sushi delivery**
- **Cart moving robots, burger cooking**
- **Zen Garden automation**
- **Robot-assisted food feeding**

### Embodied AI Hackathon (Oct 2025, Shenzhen + Mountain View)

[Seeed Studio Recap](https://www.seeedstudio.com/blog/2025/11/06/2025-embodied-ai-hackathon-recap-we-built-home-cooking-robot/) | [Hackster Winners](https://www.hackster.io/news/embodied-ai-hackathon-winners-announced-2dc69c76942e)

- 700+ developers, 30+ teams across Shenzhen & Mountain View
- Theme: Home task & cooking robots

**Winner:** Team Firebreathing Rubber Duckies -- dual SO-ARM100 collaborative pick-and-place

**Sprinkle Robot:** Multi-step sugar sprinkling -- pick container, sprinkle, rotate plate, place back. SmolVLA fine-tuned on 170 episodes, deployed on Jetson.

**Towel Folding:** Dual-arm SO-ARM101, long-horizon: pick towel, spread flat, fold. RGB camera + LeRobot + Jetson.

**Desktop Tidying:** GR00T N1.5 model -- sequentially gather pens/erasers, wipe desk clean.

### Mistral AI Robotic Hackathon (April 2025)

**2nd Place "LeCopain":** SO-100 arm playing Guess Who? board game -- combines NLP, speech, and robotic control.

### AMD Open Robotics Hackathon

**Pi0 Fine-tune Demo:** 50 trajectories on dual Koch arms, pick-and-place block into mug. 3B Pi0 fine-tuned on AMD MI200, deployed on AMD Ryzen AI PC.

---

## CRITICAL: What Actually Wins (Based on Evidence)

### ACT is the Proven Winner -- Not VLAs

**Every winning or top-placing team used ACT**, not SmolVLA or Pi0:
- **1st US / 2nd Global:** ACT for shirt folding + medicine sorting (50 demos, 85% success)
- **Ninja Folding (LA):** ACT with 85 demos on dual SO-100
- **LeCopain (2nd Mistral):** Custom ACT for Guess Who (96 demos)
- **Tic-Tac-Toe:** ACT on SO-100 with 50 demos

SmolVLA had **poor real-world hackathon results** despite strong paper benchmarks. Multiple teams reported failures. It's harder to tune under time pressure.

### Winning Formula
1. **Use ACT** -- fastest to train, most reliable, best documented
2. **Pick a multi-step task** -- impress judges with complexity
3. **50-150 diverse demos** -- quality + spatial diversity >> quantity
4. **Hybrid: LLM/VLM for planning + ACT for control** -- extra creativity points
5. **Mobile manipulation** (LeKiwi) is underexplored and stands out
6. **Home/cooking tasks** are popular and impressive

### Data Collection is Everything
From [Sherry Chen's detailed retrospective](https://huggingface.co/blog/sherryxychen/train-act-on-so-101):
- **50 demos with poor diversity = 0% success**
- **150 demos with good diversity = 90% success**
- Use stratified spatial bins (6 bins across workspace, 25 episodes each)
- Add orientation perturbations (-45 to +45 degrees yaw)
- Top-down + front camera works best
- Look at camera feeds during teleop, NOT the robot
- Add friction tape to gripper tips

### What Didn't Work at Hackathons
- SmolVLA fine-tuning under time pressure (failed or underperformed ACT)
- Pi0 on consumer GPUs (VRAM issues)
- Pure end-to-end learning for complex games (hybrid classical+learned better)
- Recording demos without spatial diversity (0% success)
- Not separating train/eval data (can't detect overfitting)

---

## Project Ideas

### Manipulation Tasks (SO-101 Arm Only)

- **Pick and place** -- pick objects, place at target locations
- **Sorting** -- sort by color, shape, or size
- **Stacking** -- stack cups, blocks, etc.
- **Insertion** -- peg insertion, USB plugging
- **Pouring** -- controlled liquid transfer
- **Drawing/writing** -- hold a pen and draw
- **Food manipulation** -- arrange items on plates
- **Door/drawer opening** -- manipulate handles

### Mobile Manipulation (LeKiwi + Arm)

- **Fetch and deliver** -- navigate to object, pick up, deliver to location
- **Room tidying** -- pick up objects and put them away
- **Multi-station tasks** -- move between workstations performing different tasks
- **Exploration + manipulation** -- find object in environment, then manipulate it
- **Human following + handover** -- follow a person and hand them objects

### Advanced ML Projects

| Project | Approach |
|---------|----------|
| **Multi-task policy** | Train one ACT/Diffusion model on multiple task datasets |
| **Language-conditioned manipulation** | Fine-tune Pi0 to follow language instructions |
| **Sim-to-real transfer** | Train in ALOHA sim, fine-tune on real data |
| **Visual foundation model features** | Use DINOv2/CLIP features as observation input |
| **Object-centric manipulation** | Combine YOLOv8 detection + policy inference on Jetson |
| **Autonomous mobile manipulation** | End-to-end learned navigation + grasping |
| **VLM-guided task planning** | Use a local LLM on Jetson for high-level planning, LeRobot for execution |
| **Real-time feedback** | Use camera + Jetson for visual feedback during execution |

### Hackathon-Specific Ideas

1. **Smart Fetch Robot:** LeKiwi navigates to objects identified by a VLM, picks them up with SO-101, and delivers them on command
2. **Tabletop Organizer:** SO-101 sorts a messy desk using object detection + learned manipulation
3. **Language-Controlled Arm:** "Pick up the red cup" -> Pi0 fine-tuned on your workspace
4. **Mobile Barista:** LeKiwi moves cups between stations, SO-101 operates simple mechanisms
5. **Imitation Learning Demo:** Record 50 demos of a task, train ACT, show autonomous execution

---

## Community Resources

### XLeRobot -- Dual-Arm Mobile Home Robot ($660)

[GitHub](https://github.com/Vector-Wangel/XLeRobot) | [Docs](https://xlerobot.readthedocs.io/)

- Dual SO-101 arms on LeKiwi-style mobile base
- Built entirely on LeRobot framework
- <4 hours assembly, ~$660 total

### Other Resources

- [LeRobotDepot](https://github.com/maximilienroberti/lerobotdepot) -- Community hardware accessories
- [any4lerobot](https://github.com/Tavish9/any4lerobot) -- Utilities & extensions
- [LeRobot Discord](https://discord.com/invite/s3KuuzsPFb) -- 10,000+ members
- [LeRobot HuggingFace Org](https://huggingface.co/lerobot) -- Models & datasets
