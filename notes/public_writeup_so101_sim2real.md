# Zero-Shot Sim-to-Real Pick-and-Throw on a €150 Robot Arm

Most robotics demos today are built on teleoperation: a human sits with a leader arm or VR controller, records hundreds of demonstrations, and trains an imitation policy. That works surprisingly well, but human time doesn't scale the way compute does.

My bet going into this project was the opposite: **train entirely in simulation with RL, use the real robot only to measure the simulator and test policies, and collect zero human demonstrations.**

To test whether that actually holds outside of a lab with €50k hardware, I 3D-printed the parts for a **SO-101** and bought cheap Feetech STS3215 servos from aliexpress. In addition I had two ordinary USB webcams (a Logitech C920 overhead and a tiny wrist camera) and a 3D-printed scoop cup on the gripper.

Here is what worked, what failed, and what turned out to be the real bottleneck.

---

## Results at a Glance

Every policy below was trained **100% in simulation** with zero real-world demonstrations or fine-tuning on the arm.

| Experiment                    | Task                                                    | Real-Arm Result                                               |
| ----------------------------- | ------------------------------------------------------- | ------------------------------------------------------------- |
| Stock MuJoCo vs. Measured Sim | Fast reaching (1 cm accuracy)                           | **1/20** (stock) vs. **16/20** (measured sim, _p_ = 6×10⁻⁵)   |
| Dynamic Throwing              | Throw a ball into a bowl moved around the table         | **9/10** landed in the bowl                                   |
| Autonomous Pick-and-Throw     | Find ball → scoop → recover if nudged → throw into bowl | **9/11 (82%)** end-to-end (8-in-a-row streak, 1/1 live nudge) |

`[Video: real-arm pick-and-throw + live nudge recovery]`

---

## 1. The Stock Simulator Doesn't Transfer — Measuring the Arm Fixes It

The first thing I tested was the simplest possible question: if I train an RL reaching policy in the off-the-shelf MuJoCo Menagerie model of the SO-101 and run it directly on the real arm, does it work?

It didn't even come close: **1 out of 20** targets hit within 1 cm.

Looking at step responses made the reason obvious. The stock actuator model moved 3–4× faster than the real servos, ignored gravity sag (the shoulder droops ~2 cm at the tip under load), and had no load-dependent friction. On top of that, the base joint zero was off by more than 12°.

So before doing any real manipulation, I spent time doing boring system identification:

- Recorded step responses and 30 Hz streamed trajectories on the real servos, then fitted a physics-based servo model (motion profile, gravity sag, and load-dependent friction). Compared to stock MuJoCo (which was off by **14–139 counts** depending on step size), a first pass cut error by 6–30× (~8 counts on held-out steps), and the v2 model brought held-out step error all the way down to **1.5 counts** (2.2 counts on the shoulder, which wasn't even in the fit), holding around ~3 counts across 30 Hz streamed policy commands.
- Ran a six-joint kinematic calibration using physical touch points on the table, bringing tip accuracy down to **4.2 mm** on held-out points.

Then I ran the exact same RL reaching setup again in the measured simulator. Real-arm success jumped from **1/20 to 16/20**, and the simulator correctly predicted **76 out of 80** real trial outcomes (compared to 33/80 for the stock sim).

That was the first real validation: on cheap hardware, a decent physical model beats throwing domain randomization blindly at a broken simulator.

---

## 2. Throwing a Ball: Where Physics Actually Shows

Reaching a point doesn't prove much, even a basic controller can do that. So the next task was throwing a ball into a bowl placed anywhere in front of the arm. Once the ball leaves the cup, there's no feedback left, if your actuator timing or inertia is wrong, you miss.

I ported the calibrated environment to GPU MuJoCo (MJX/Warp) so I could run thousands of environments in parallel on a cloud GPU (free modal credits), and trained a throwing policy purely in sim. At runtime, the overhead webcam locates the bowl, aims the base, and executes the policy open-loop.

On the real arm, it landed **9 out of 10** throws into the moved bowl — again with zero real throwing episodes used for training.

`[Video: throwing into the moved bowl]`

---

## 3. Full Autonomous Pick-and-Throw (and Why RL Beat Imitation)

Throwing from a pre-loaded cup is nice, but picking up a loose ball on a table, confirming it's actually inside the cup, handing off cleanly, and throwing it into a bowl is a much messier loop.

My first attempt used a hand-engineered pipeline (camera fusion + scripted expert + IK lookup) and imitation learning (DAgger / supervised fine-tuning) to distill it into a neural policy. Both hit a wall:

- Imitation plateaued around ~70% in sim and collapsed whenever the ball moved mid-attempt (only 48% recovery on a 4 cm nudge for the expert stack, and even worse for pure imitation).

Instead of collecting more demos, I warm-started a single small recurrent policy (a GRU that runs in 1.9 ms on CPU) from the scripted sim expert and post-trained it with asymmetric recurrent PPO in MJX. The critic got privileged ground-truth state during training, while the actor only saw what the real robot gets: joint encoders and noisy vision outputs modeled after the real cameras.

On a held-out sim benchmark, RL post-training pushed clean pickup from ~70% to 100%, and mid-pickup nudge recovery from 48% to 98%.

### The Real-World Bugs That Sim Didn't Catch at First

On its first real test, the policy picked up the ball 10/10 times and completed 8/10 full pick-and-throws. But running it in the real room immediately exposed two subtle sim-to-real gaps that never showed up in clean renders:

1. Webcam auto-exposure: When the arm lifted the cup high, the wrist camera stared at a bright white wall. The webcam clamped its exposure down, turning the bright ball grey — and the wrist detector's confidence cratered right when we needed to confirm the ball was seated.
2. Untrained behavior after success: In sim, episodes ended the instant the policy held the ball level for 0.3 seconds. On the real arm, whenever the handoff trigger waited half a second longer, the policy wandered into an untrained state and casually tilted the ball back out.

Both fixes were clean and stayed 100% sim-only:

- Added a simulated auto-exposure / bright-backdrop augmentation to the wrist vision training pipeline.
- Extended the RL training horizon so the policy had to hold the ball calm and level for a full 1.3 seconds (40 steps) while tolerating lift blindness and mid-lift drops.

That dropped spills on the held-out 40-step sim gate from **8/160 to 0/160** (95.6% overall). Back on the real arm, it ran **8/10 main trials + 1/1 live nudge = 9/11 (82%) end-to-end**, with an 8-in-a-row streak, 100% handoffs after pickup, and zero retries needed.

---

## 4. What Failed (and What It Taught Me)

Not everything worked, and the failures were honestly more informative than the successes:

- **Multi-object pick, weigh, and throw (paused):** I tried generalizing the same pipeline to four shapes and estimating each object's mass from servo torque load so the throw policy could adjust for weight. In practice, single-shot servo load readings on these cheap motors had about ±10 g of noise — enough to tell a 28 g ball from an empty cup, but way too noisy for light objects. And the bright-wall + short-hold bugs bit immediately on trial 1 (which is actually what led to fixing them in Step 6).
- **High-arc trick-shot throws (cancelled):** I tried training a steeper, longer "rainbow arc" throw. The shallow 9 mm cup physically lets the ball roll out early on fast swings. Pinching the ball briefly with the jaw before snapping it open _does_ work in physics (~52 cm peak height in sim), but pure cold-start RL never discovered the exact millisecond release timing and collapsed into dropping the ball every episode.

---

## 5. The Real Bottleneck — and What's Next

Going into this, I thought physics accuracy or RL sample efficiency would be the hardest part on a €150 arm. They weren't. Once the servos and kinematics were measured properly, sim-to-real transfer worked surprisingly well.

The real bottleneck turned out to be **human setup per task**:

- Hand-modeling every object's geometry in MuJoCo.
- Training bespoke vision detectors (`c920`, `wrist`, `bowl`) every time the object changes.
- Wiring up task-specific state machines and reward functions.

If sim-first RL is going to scale beyond toy demos, that manual loop has to go.

So the next project is attacking that head-on: **automatic real-to-sim → zero-shot RL**. Put an unseen object on the desk, automatically reconstruct its 3D mesh and pose into the calibrated SO-101 simulator, train a manipulation policy on a GPU in minutes, and run it zero-shot on the real arm — without hand-modeling the object or training a custom detector from scratch.
