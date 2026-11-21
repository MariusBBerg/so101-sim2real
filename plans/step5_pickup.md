# Step 5: autonomous pick-and-throw, trained in sim only

Active project plan (started 2026-11-21, agreed with the user). Results go in `LAB_NOTES.md`; code in
`experiments/pickup/`. Builds on `plans/throw.md` (Steps 4a/4b: v7a seed 2 throws into the bowl, aimed by pan; the
v4 vision model finds the bowl).

## Goal

The user puts the loose 40 mm ball and the red bowl anywhere in their reachable zones on the table. The robot picks
up the ball and throws it into the bowl, with no human help. Trained 100 % in sim, zero real demos. Inputs: the
overhead C920, the wrist USB camera, proprioception.

**Why RL here:** scooping a loose 40 mm ball over the cup's 16 mm lip, with the moving jaw and the table, is
contact-rich. The user's teleop pickups worked with the cup held flat-ish; no scripted IK version is planned (user's
call, 2026-11-21). Trade-off: without a scripted baseline we cannot say RL was *necessary* (STRATEGY.md §7), only
that it works.

## Decisions (2026-11-21)

- **No tee, no scripted IK.** Loose ball on the table.
- **Handoff:** lift → level the wrist (~2600) → open the moving jaw to 3200 → move to v7_start (wrist 2800). A level
  cup has one lowest spot, so the ball should settle there. Hypothesis, tested on the real arm in 5a (cheap).
  Counter-evidence: in the GPU (coarse) cup only 2/8 jittered seats settle at wrist 2800 (`plans/throw.md`).
- **Modular first (5c), pure end-to-end second (5d).** 5c: a visual pickup student + `bowl_xy` → the frozen v7a
  throw (proprio only). Keeps the working 9/10 throw and removes images from the 30 Hz throw loop. 5d: one
  end-to-end network; it must match 5c's real score.
- **Not chasing vision_scene.py's remaining ~8 % forward error now.** Astra's audit of the 4b gate frames: base
  matches CAD to 1.3 %, field of view ~78.6°, encoders steady within 2–3 counts; triangulation puts the real cup +
  fixed jaw ~2.0 cm forward / +0.7 cm left / −0.3 cm down of the sim. 5a.1 checks this with a ruler.
- **The wrist camera is mounted** (visible in `data/throw_4b_throws_v4/throw00.jpg`) and was mounted for the 4b
  throws, so v7a's 9/10 already includes its mass. It is NOT in the sim (the sim's `camera_mount` is the Menagerie
  part; the real one is a different, strapped-on part, LAB_NOTES F3). Model it in 5a.

## Sequence (each step gates the next)

### 5a — pre-flight checks before any GPU RL

Order: cheap and read-only first; the safety upgrade before any script moves the arm near the table; GPU parity last.
Keep 5a.5–5a.7 lightweight (user, 2026-11-21): a few descriptive repeats each, no pre-registration, so 5b starts soon.
(Re-ordered after Neon's review, 2026-11-21.)

1. **Pose probe** (`experiments/pickup/pose_probe.py`, read-only, torque off). 4 propped poses (v7_start + 3 low
   poses: near, far, pan turned): sim cup opening centre (calibrated mapping, ruler frame) vs a ruler. Sim at
   v7_start: (12.9, −0.1, 21.4) cm (= Astra's number). Same error everywhere → base / clamp; growing with reach →
   joint offset or flex. Plus torque-off jaw contact counts: jaw meets the cup (sim ~2129) and a seated ball (sim
   ~2456), with the pose and cup tilt logged. The sim numbers are shown only after the user types the measurement,
   and the pose is re-read afterwards (drift > 10 counts flagged). Light ceremony (a calibration, not a test).
   Limits: torque-off ≠ torque-held sag; ruler ~±0.5 cm.
2. **Reach sweep (sim):** where can the cup be held flat at table height? Defines the pickup zone and checks
   that the probe's low poses are realistic. **Done 2026-11-21** (`experiments/pickup/reach_sweep.py`, roll 2048,
   jaw 3200, Menagerie jaw shape): the **fixed jaw sits ~2.2 cm below a level cup**, so it touches the table
   first; with it touching, the lip's lowest point is 2.9 cm (tilt ≤ 10°), **1.7 cm (≤ 20°, leaning outward)**,
   1.4 cm (≤ 45°), at 15–39 cm from the base edge (opening centre). The ball's centre is at 2.0 cm: the lip gets
   only ~3 mm under it at 20°, so the ball must be pushed over the lip (the open moving jaw is ~4.9 cm up, above the
   ball's top). The jaw rides on the table in every scoop. Check on the real arm: lip height with the jaw resting
   on the table at ~20° (ruler, torque off), since the 2.2 cm comes from the Menagerie jaw mesh.
3. **Wrist camera into the sim:** measure the mount (box + bracket) and camera mass, add as collision + inertia.
   Check its clearance, its cable, and its field of view / occlusion at the low pickup poses.
4. **Safety upgrade:** clearance check with `calibrated=True`, the cup and the wrist camera. Two zones: 5 cm for
   transit and the throw; a slow, capped table descent only in the pickup phase. Pickup gripper floor above the real
   jaw-meets-cup count from 5a.1 (`THROW_RL_GRIPPER_MIN = 2900` stays for the throw). A torque limit during pickup
   (a stalled servo pressing into the table heats up). **Every cap the real script enforces is also in the sim env**,
   or the cap becomes an unmodelled gap.
5. **Handoff static check (real, needs 5a.4):** ball seated in the cup → lift → level → open → v7_start; does it
   settle? ~10 repeats, descriptive. A cheap falsifier of the "one equilibrium" hypothesis.
6. **Torque-on sag and stall at the table (real, needs 5a.4):** the cup's height above the table at a low pose with
   torque on (vs 5a.1's torque-off number), and a slow press of the cup onto the table at the pickup torque limit:
   servo v2 was fitted in free motion, never stalled against a surface.
7. **Ball on the table (real, cheap):** roll / slide tests of the taped ball on the table (distance from a fixed
   ramp) to set the sim's ball–table friction and rolling resistance (now guessed: table friction 0.6,
   `sim/throw_model.py:80`).
8. **Coarse cup fix** (`sim/throw_cup.py:88–119`): with `collision != "fine"`, the table does not collide with the
   cup (`CUP_COLLISION_BIT` not added to the table's conaffinity) and the moving-jaw / cup pairs are skipped. Both
   are needed for scooping. Also check: the cup geoms have `priority=2`, so cup–table contacts use the cup's
   friction (0.35, set for the taped ball) and solref (0.006): set a cup–table pair explicitly. Test that the throw
   results stay identical. **GPU cost:** the Warp buffer is 256 contacts per env for ~222 candidate pairs today
   (`config.py:285`); adding the table and jaws to ~150 cup geoms will overflow it. Prune (only the lip and outer
   wall can touch the table; only near geoms vs the jaw), then re-size the buffers.
9. **Teleop-pickup replay:** log 2–3 flat-cup teleop pickups (the `goal` stream + the ball's start mark, measured)
   and replay the goals in the CPU sim (fine AND coarse cup) and in MJX/Warp (parity + no buffer overflow). A smoke
   test, not validation: an open-loop scoop is sensitive to the ball's start position to the mm. If the fine and
   coarse cups disagree, the GPU env is not trusted for the scoop. (`data/throw_teleop/20261119_112845.json` is
   from before the cup was printed: not usable.)

### 5b — state-based RL pickup teacher (MJX/Warp)

**Built 2026-11-21** (`sim/pickup_env_mjx.py`, `experiments/gpu/ppo_pickup.py`, `experiments/gpu/modal_pickup.py`).
User's calls: all 6 joints free (wrist roll included), no lip-height / roll-sweep / ball-ramp checks, domain
randomization instead. Design (Claude; trade-offs noted):
- Start: the real torque-held probe pose P2 + jitter; ball anywhere 18–33 cm from the base edge, ±35° about the pan
  axis. 6 s episodes (180 steps at 30 Hz), 6 goal deltas per step (40 counts arm, 60 roll / gripper).
- Success = ball in the cup, ≥ 6 cm up, cup tilt < 20°, for 10 steps. The move to v7_start stays **scripted** (after
  the real handoff check 5a.5): shorter episodes, but the teacher does not own the handoff (earlier plan: it did).
- The real screen's pickup rule is applied to every commanded goal; a failing goal is **refused** (the previous goal
  is held, −0.5). The real script does the same. (Ending the episode instead stopped random exploration within ~16
  steps.)
- Randomized: ball–table sliding 0.3–1.0 and rolling friction, jaw friction ×0.6–1.5, joint friction, servo
  acceleration, the torque clip ×0.7–1.3 (the 2.94 N·m stall torque is a datasheet value; servo v2 has no saturation),
  a hidden lift offset −1…+4.5° (5a.1's z sag), the ball observation (4 mm bias, 2 mm noise per step).
- Model: coarse cup + 48 table-proxy capsules + 32 moving-jaw / lip pairs (jaw meets the cup at 2128 vs real 2134);
  the real wrist camera 30 g with an 18 mm lens-deep collision box (estimate). With it, the sweep's best roll-2048
  scoop pose puts the lens box 0.5 cm above the table: the screen refuses it; wrist roll must turn the camera away.
- Real test with the ball's (X, Y) typed in (like Step 4a), isolating pickup physics from vision. Pre-registered.

### 5c — modular visual system

Visual pickup student (C920 + wrist cam + proprio), distilled from the 5b teacher with DAgger in sim (visual DR, wider
joint / mount jitter ±4–5° per Astra's finding), with an auxiliary (ball_xy, bowl_xy) head for torque-off checks.
`bowl_xy` → Step 4a's aim → the frozen v7a throw. Pre-registered 10-trial autonomous real test.

### 5d — pure end-to-end (optional)

One network for pick and throw. Must match 5c's real score. Encoder latency must fit the 30 Hz loop (v7a's control
latency is already 17 ms mean, 37 ms max).

## Open

- Ball colour / how the cameras see it (the taped ball).
- Pickup zone size (from the 5a.2 sweep) and how it overlaps the C920's frame.
- Retry logic: the gripper count as a "ball held" sensor (seated ball ~2456 vs empty)?
- How the ball's start state is randomized in sim (rolling ball on the table: friction, rolling resistance).
