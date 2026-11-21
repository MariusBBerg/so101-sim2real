# Throw: a ball into a target, trained in sim only

Active project plan (roadmap stage 4/5 in `STRATEGY.md`). Results go in `LAB_NOTES.md`; code in
`experiments/throw/`.

## Status (2026-11-20 evening) — START HERE: 1D cup throw done (descriptive), next Step 4

- **Result:** policy `policies/gpu_throw_v7a/seed2.npz` (env v7a: start wrist **2800**, ball noise
  0–0.14 g with 25 % clean episodes, zone mount rule) hit **9/10 within 3 cm** on the real arm (session 3,
  27–39 cm, forecast frozen before; policy chosen by the sim screening rule before any of its real
  data). By the stage's GO rule (≥ 7/10, set for session 1) it would pass; that rule was applied after
  the fact, and the user chose not to run a formal session 4. Session 2 (v5 seed 2): 8/10. Sessions 2–3:
  0/20 early roll-outs. Real landings within ~1.5 cm of the nominal sim. Details: LAB_NOTES 2026-11-20.
- **Sim gate:** NO-GO (78 % under 0.125 g). The calibrated ball noise is pessimistic for these policies
  (expects ~20 % roll-outs, real 0/20) but explains session 1's knife-edge policy (4/8): one constant
  level fits neither. Keep it as a regularizer (it removed the knife edge), expect sim forecasts to be
  too low, and check against the real arm early.
- **What fixed what:** the cup + ball noise removed the early roll-outs; the start pose (level 2600 →
  2800) restored the 27–30 cm range (a 10 cm minimum flight made it unreachable from level); milder
  noise and a noise curriculum + entropy anneal did not help (v6, v7b).
- **Known limits:** 28 cm lands long (sim nominal 32.0, real 33.5 / 30.5); control latency mean 17 ms
  (max 37); only 2/8 jittered seats settle at wrist 2800 in the GPU (coarse) cup; the GPU port drifts
  ~1 mm with batch composition in contact-rich phases (tests use 2 mm for v6).
- **Next: Step 4** (below): rice-filled target cup + pan-to-aim, as the next formal pre-registered test.
  **Step 4a DONE (2026-11-20): 10/10 in the bowl (PASS, rule ≥ 7), pan ±25°, policy unchanged.** Sim: no
  retraining (the ball enters at 72–78°, 7.4 cm window; reachable band ~30–37 cm along the aimed line). 3/10
  touched a rim. Script `python -m experiments.throw.bowl_real`. Code: `sim/throw_bowl.py`,
  `experiments/throw/bowl_{check,plan,real}.py`. **Step 4b DONE (2026-11-21): 8/10 camera-guided throws in the bowl,
  zero-shot** (sim-trained v4 vision model, no real calibration) **at the nominal camera pose only**: the camera was
  not moved, against the pre-registration; moved-camera throws remain untested (gate frames: 1.1–1.3 cm per pose). The torque-off gate
  failed first (v3, a ~13 % scale error: the bowl's size was a depth cue); v4 renders random bowl sizes. A ~9 % scale
  remains (robot appearance, per Neon). Details: LAB_NOTES 2026-11-21.
- **GPU cost levers:** shorter runs (~15M steps: v7a was at 80 % training success by 13M), 1-seed
  screening, stop runs once a verdict is settled; T4/L4 vs A10G benchmark: see LAB_NOTES.

## Step 4b plan (2026-11-20, agreed with the user): the bowl's (X, Y) from one C920 frame

**Goal:** replace the ruler with the camera. One frame → bowl (X, Y) → Step 4a's aim + throw, unchanged. No
retraining of the throw policy: the bowl must lie 30–37 cm along the aimed line (refused outside). Pan may go wider
than ±25° (±35°) if the screen passes, the bowl stays in frame and the table has room (it lacked room on the left
in 4a).
**Error budget:** the entry window is ±3.7 cm; 4a used part of it (3/10 rim touches with ruler placement ±0.5–1 cm).
Vision gate: **median ≤ 1.0 cm, max ≤ 2.0 cm**.
**Photo rule:** always at the start pose (pan 1381, wrist 2800, held by torque): the arm and base are a known rigid
anchor in every frame, and the renderer needs only small joint jitter.
**Data rule (STRATEGY.md §4):** no real frame is ever used for training or fitting. The step-1 snapshots are only
looked at (field of view, framing, lighting, bowl look). The step-4 gate frames stay held out until the first
zero-shot test.
**No classical baseline** (user's call 2026-11-20, to save time): the ArUco marker baseline was dropped. Trade-off:
if the model fails the gate, we cannot tell "these pixels can't give 1 cm" from "sim-to-real gap"; build it then.

Steps, each a gate for the next:
1. **Snapshots** (`experiments/throw/vision_cameras.py` finds the C920's index; `vision_snapshots.py` holds the arm
   at the start pose and saves one frame per bowl place: empty, band edges at 0 / ±35°, and 22 / 45 cm out of band).
   Check: all fit in frame; resolution; the camera's rough pose (ruler) → the camera-pose randomization (±15–20 cm,
   ±15–20° around it) and the field-of-view range for the renderer.
   **Done 2026-11-20** (`data/throw_4b_snapshots/20261120_215441/`): the camera sits in FRONT of the robot looking
   back (the robot's left = the image's right; not mirrored). Lens ~59 cm out, 50 cm up, ~49° down (solved from the
   frames, consistent with the datasheet 78° field of view to ~0.3°): `config.THROW_4B_CAMERA_NOMINAL`. The frame
   ends ~41–44 cm out on the centre line (the 45 cm bowl is cut): the renderer must include partly visible bowls
   with their true position. Strong one-sided light and hard shadows; the user, chair, laptop, cables and a wood
   floor in view. In this run the user placed the left/right bowls on swapped sides (file names wrong for
   near/far_left/right; data kept as is).
2. **Ground truth that beats the gate:** 8 tape marks on the table, each measured once to ~±2 mm, and a paper
   template with a crosshair so the bowl centre lands on a mark repeatably. (Free ruler placement, ±0.5–1 cm, is as
   large as the gate.) Marks stay valid when the camera moves. Positions: `config.THROW_4B_MARKS_CM` (6 in the band
   at 0 / ±15 / ±30°, 2 out of it).
3. **Sim-trained model** (Neon's catches included):
   - Renders: table + arm at the start pose (±2° jitter) **with the printed cup on the jaw** + red bowl with a
     **beige rice plane 3.5 cm below the rim** (random yaw). Bowl places over a **wider range than the band**
     (22–45 cm, ±45°), or the network clamps out-of-band bowls into the band and the refusal check fails.
   - Randomized: camera pose, field of view, lighting, colours, and **aggressive table/background textures**
     (procedural wood, clutter, shadows; MuJoCo's plain floor + black void is the main visual sim-to-real risk).
   - Network: keep the image position (no global average pooling): spatial softmax / CoordConv on a small CNN,
     or frozen DINOv2-small patch tokens + a small spatial head. Output (X, Y).
4. **Torque-off vision gate (pre-registered):** the 8 marks × 3–5 camera poses (the snapshot pose + nudged ones),
   scored against the marks. Gate as above, before any throw.
5. **Throw session (pre-registered):** 10 throws, bowl on new marks, camera nudged between throws; photo → (X, Y) →
   band check → aim → throw; photo and estimate logged. Rule ≥ 7/10 in.
Open: renderer (MuJoCo's own vs a better one); DINOv2 vs a small CNN (try DINOv2 first: cheap if frozen); camera
latency is irrelevant (one frame before the throw).

## Status and next steps (2026-11-19 evening) — superseded by the status above

Where we are (details: LAB_NOTES, newest entries first):
- Bare-gripper throws failed on the real arm 3× (F3, F3b, F3c): the sim got the ball on the jaw wrong.
  Fix: Astra's printed **cup** on the fixed jaw (`hardware/throw_cup/`, STL + same parameters in the
  sim, `ThrowSim(cup=True)`); the ball rests in it and the arm alone throws.
- Env v4 (`sim/throw_env.py`, seat "cup"): calibrated mapping, ruler frame (pan 1381 = straight),
  the moved flour tray (walls 19–42 cm from the base edge, handle from 14.5 cm, rim 6 cm, assumed
  solid: conservative), all audit rules (Astra, Neon). GPU port: `sim/throw_env_mjx.py` (Warp,
  ~10k steps/s on an A10G, `experiments/gpu/`).
- **GPU-trained throw policies: GO in sim** (LAB_NOTES "stage B2 RESULT"): 3/3 seeds, 300/300 within
  3 cm over 27–39 cm in the CPU fine-cup env. Policies: `policies/gpu_throw/seed{0,1,2}.npz`
  (numpy forward pass, `experiments/gpu/numpy_policy.py`; 3 actions, pad a 0 for the env's 4th).
- Reaching on the GPU transferred to the real arm (19/20 within 1 cm).

Next, in order:
1. User prints the cup (~10 g PLA), zip-ties it on (thick end toward the wrist). Check the fit
   and that the moving jaw stays clear; the gripper must never close fully with the cup on.
2. Real-arm script for the RL throw policy (not written yet): like `experiments/reach_real.py`
   (30 Hz closed loop, the 18-value v4 observation from real readings), safety per CLAUDE.md
   (table + tray with handle + camera mount, screened per step), gripper held open at 3200
   (enforce a hard software minimum on motor 6 everywhere, including ramps/returns), tray in place.
   Pre-register first: targets, number of throws, a pass rule (landing within N cm by ruler; the
   sim says ±1 cm, earlier real throws missed by up to 7 cm).
   - **TODO (when writing the Step 2 script):** add a unit test verifying the real-script
     observation builder matches `ThrowEnv._observation()` step-by-step on a sim rollout—especially
     `qvel` (`PRESENT_SPEED * COUNTS_TO_RAD * 0.1` for motors 2–4, NOT `reach_real.py`'s `/ 3.0`;
     stress-test showed zero/broken `qvel` causes +5 cm overshoot and 33% tray hits). Log both
     `PRESENT_SPEED` and finite-diff velocity.
3. Static check first (does the ball rest in the printed cup at the start pose?), then a few throws.
   Potential sim-to-real gaps and the replay diagnostic to isolate them: `notes/throw_sim_to_real_gaps.md`.
4. Later — Step 4 (Neon + Marius thoughts, 2026-11-19; after Step 3 proves the cup throw blind):
   - **Cup target + side targets (typed coordinates first):** switch to a rice-filled target cup
     (account for raised rim height $z > 0$ so RL prefers steeper entry arcs) and add 2D targets
     via pan-to-aim in the pan-axis frame + the planar throw policy. Proves 2D physics before vision.
   - **Straight to end-to-end pixels (skipping explicit camera extrinsic calibration):** distill the
     GPU state teacher into a `pixels + proprio -> actions` student in sim with visual + camera-pose
     domain randomization (pretrained backbone, arm/base + cup both in frame, rough C920 FOV/view
     range bracketed) so nudging/moving the camera still works. Include an **auxiliary `(x, y)` head**
     during distillation so live webcam accuracy can be sanity-checked against a ruler with torque
     off before throwing.
   - **Pickup:** later, starting from a fixed place (pressing the ball into the cup with the moving
     jaw; verify rim/pinch clearance in CAD/sim first).

## Why this task

- **It is where the measured sim should matter most.** A throw is one fast motion with no
  feedback during flight: model errors can't be corrected by a camera loop, so only an accurate
  sim helps. In exp 9 the stock actuator was 3–4x too fast; for a throw that means the ball
  goes the wrong distance.
- **It is a task where a hand-written controller has no easy answer** (release timing and the
  joint motion before it), unlike reaching (exp 9: the simple reference matched RL).
- Clean measurement: landing point (cm error) or hit/miss.

## Physics sketch (to check, not trusted)

- Range R from release speed v at 45°, ignoring release height: R ≈ v²/g. 0.5 m needs ~2.2 m/s;
  1 m needs ~3.1 m/s.
- Tip radius ~0.4 m → 2.2 m/s needs ~5.5 rad/s (~315°/s) at the tip. STS3215 no-load speed at 12 V
  is about 270°/s (datasheet value, not measured here), so several joints must add up.
  Expect 0.3–0.6 m to be reachable; 1 m probably not.
- **Correction (2026-11-18):** the fastest speed measured so far is ~125°/s, on a 400-count step
  (exp 2). That is not a ceiling: v2 says the limit is acceleration (A ≈ 5,200 counts/s²). The
  flat range swings from ~0.18 m (at 123°/s) to ~0.57 m (v2, 1200-count steps). F1 measures it.
- A ping-pong ball (2.7 g) has 5–10% drag effect at 2–3 m/s; a heavier ball much less.

## Known gaps before any training

1. **Servo model at full speed.** v2 was validated up to ~180°/s goal changes (exp 9's 6°/step).
   A throw uses the full speed and acceleration of the motor: needs new step tests (large
   amplitudes, high P), fitted/held-out as in exp 1–11.
2. **Release.** How fast the gripper opens, when the ball leaves the jaws, and whether it spins
   or is pushed sideways. Needs a measurement (camera at high frame rate if possible).
3. **Ball flight.** Drag (MuJoCo fluid model) for light balls; check against a filmed throw.
4. **Payload.** A ball in the gripper changes the arm's load slightly (small for < 30 g).

## Provisional choices (2026-11-18, not confirmed by the user yet)

- Ball: a heavier small ball that fits the gripper (less drag); ping-pong as a later variant.
- Target: measure the landing point on paper first (most information per throw); a wide box,
  then a cup, as harder variants.
- Comparison as in exp 9: RL policy trained in stock sim vs in measured sim, plus a non-learned
  baseline (e.g. a hand-tuned throw + ballistic model), all pre-registered.

## First step: feasibility (before any modelling)

Hand-written throws on the real arm, at full speed, to learn: how far can it throw, how
repeatable is the landing point, does the release work at all. Plus a few fast step tests to see
how far off v2 is above 180°/s. Safety: the fastest motion so far, so a clear area, the throw
motion screened for clearance like every script, and the user holding nothing near the arm's
path during the throw.

## Ball (chosen 2026-11-18)

Hollow plastic practice golf ball (holes), packed full of rice and taped smooth: **28.5 g,
40 mm**. Packed full so nothing shifts during a throw; the tape covers the holes (no jaw snag,
no wiffle-ball curve). Drag ~1 % of its weight at 3 m/s (estimate, Cd ~0.5). Gripper opens
13 cm tip to tip, so there is plenty of room to release. Payload in the sim: +6 % inertia on lift and
elbow, +2 % on the wrist, at the best release pose of the F1 bound.

## Feasibility steps

- **F1 (pre-registered, LAB_NOTES "Throw F1"):** large single-joint steps, no ball:
  `experiments/throw/f1_*.py`. Decides R3: is the range worth it?
- **F2:** gripper open speed (closed → open step, logged), first without a ball, then with one.
- **F3:** a hand-written throw, 10 repeats + 2–3 release times: range, spread, failure rate.

Cameras (checked 2026-11-18): C920 fixed in front of the arm, USB camera on the wrist (sees the
jaws). Both have a **30 fps maximum** (macOS AVFoundation), too slow to time the release. Phone
slow motion is the candidate for that.

## RL env, first version (2026-11-18, provisional: review)

`sim/throw_env.py`, trained by `experiments/throw/train_throw.py` (first run overnight 18→19 Nov).
- Start: throw A's wind-up pose, wrist roll 90°, the ball seated once and the state reused.
- Action at 30 Hz: goal deltas for lift/elbow/wrist (≤ 114 counts = 10° per step, ~300°/s)
  + a latched "open" signal (gripper goal 3200). Pan and roll held.
- Reward at the end only: exp(−d/3 cm) + 0.5·exp(−d/10 cm) for a **throw** (leaves ≥ 10°
  upward, ≥ 15 cm of flight). A drop gets −0.5 plus up to +0.3 for flight (exploration slope,
  capped below any throw). Failures −1: clearance < 5 cm, ball hits the arm, no landing.
  Without the throw rule, carrying the ball over the target and dropping it is the easy optimum
  (reach ~40 cm > targets 25–38 cm). Found while testing the env, before training.
- Randomized: jaw friction ×0.6–1.5, acceleration ±5 %, joint friction ×0.6–1.4, 1-count
  observation noise. Target x ∈ [25, 38] cm, y = 0.
- Baseline in the same sim: the best of 25 simple scripts per target (with hindsight).
- Not yet: gripper-mapping randomization (needs re-seating per episode), target y, a camera.
- Caveat: trained BEFORE F3 validates the release. If F3 fails, retrain after fixing the sim.

## Checklist before any real-arm throw session (added 2026-11-19, after F3/F3b)

Each item would have caught one of the errors that cost a session:
1. **Mapping:** the sim uses the calibrated mapping (`calibrated=True`) for motors 1-5 and the
   measured gripper mapping. (F3b: the old mapping put the gripper ~10 deg off, the pan 12 deg.)
2. **Frame:** the forecast is in the ruler frame: x from the base's front edge, along pan
   `THROW_STRAIGHT_PAN_COUNT`. (F3: origin; F3b: aim.)
3. **Contacts:** render the throw and list what the ball touches: only the jaws, ≥ 2 cm from
   the camera mount. (F3: the mount caught the ball.)
4. **Reachability:** RL targets come from a sweep of what the arm can actually throw. (RL run 1.)
5. **Stop rule:** stop as soon as the decision rule is settled.

## Sim design rules: ready for GPU training (added 2026-11-19)

The CPU MuJoCo sim stays the reference (validated against the real arm). GPU sims (MJX / MuJoCo
Warp) are for mass training, checked against the CPU sim. To keep porting cheap:
1. **Collision from primitives** (sphere, capsule, box) where possible; few pieces. (The first cup
   had ~1450 convex pieces: collision was ~2/3 of every physics step.)
2. **Models as pure array math** (e.g. the servo model): one formula for all joints and envs, no
   Python branching per step.
3. **Env logic vectorizable:** release, contact rules, reward as array computations; no per-step
   Python calls into MuJoCo helpers (e.g. mesh distance queries) that have no GPU equivalent.
4. **An equivalence test from day one:** the same motion in both sims lands within a set tolerance.

## Open choices

- Ball, target, cameras (Logitech fixed for landing / flight; gripper camera unused at first).
- Which joints throw (lift + elbow + wrist flex, pan fixed?), and the release mechanism.
- Success metric and threshold: pre-register after the feasibility numbers exist.
