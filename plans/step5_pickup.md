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

### 5b — state-based RL pickup teacher (MJX/Warp) — DONE 2026-11-22

**Result (sim only):** teacher = pre-grasp lookup "IK" approach (`sim/pickup_ik.py`: the closest of 718 screened claw
poses, pan turned to the ball; hover 8 cm above with the jaw open, straight down, close to 2600, settle) → RL grasp
policy (`policies/gpu_pickup/run8_final.pkl`: pinch against the rim, lift, curl level, open the jaw, ball seated).
**88 % end-to-end** in the randomized MJX env (coarse cup, 128 episodes) and **92 %** on native MuJoCo with the
**fine** cup (`experiments/pickup/teacher_cpu.py`, 64 episodes), from P2, ball 10–25 cm × ±35°, full randomization.
Remaining failures: knock-aways in the grasp, more at 20–25 cm and large sag. Path there (LAB_NOTES 2026-11-21/22):
8 RL runs (hover, seat-hold, tilt-hold and jaw-step traps; a pinched / approached start-state curriculum; the
fresh-eyes audit's fixes), the teleop replay (5a.9) and three teacher-eval fixes (path dip, ball nudging, an own
eval bug). History of the design below.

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

### 5c — visual student (plan, 2026-11-22, agreed with the user)

**Goal:** one visuomotor network runs the pickup on the real arm: **C920 + wrist camera + proprioception → 6 goal
deltas**, distilled from the 5b teacher in sim with DAgger. Zero IK on the real arm (the lookup and the RL policy
exist only in the teacher). After the pickup: `bowl_xy` (aux head) → Step 4a's aim → the frozen v7a throw, as before.
Trained 100 % in sim; real data only measures (camera calibration, tests).

**Decisions (user, 2026-11-22):**
- Ball localization (risk 1: the grasp window is ~1–2 cm; the sim teacher saw ~4 mm ball error; the 4b C920 model
  had 1–3 cm) is solved by the **wrist camera + DAgger**, not by pushing the C920 alone to 4 mm: the C920 brings the
  arm near the ball, the wrist camera closes the last centimetres.
- **Pickup start pose: P2, not v7_start** (user's proposal: start at v7_start, 21 cm up, to avoid a cup graze seen in
  the far + sag video; tested 2026-11-22 on native MuJoCo, fine cup, 64 episodes: **v7_start 45 / 64 = 70 %** (far balls
  1 / 14) vs **P2 59 / 64 = 92 %**: refuted for the current teacher, whose policy and approached pool were built from
  P2). The C920 photo / anchor can still be at v7_start (Step 4b's pose); then a screened transit move to P2. The cause
  is NOT identified (Neon, 2026-11-22): the policy / pool built from P2, a longer transit eating the 230-step budget
  (4 timeouts), or nudges on the way; check the 19 failure modes before relying on either reading.

**Steps (each gates the next):**
1. **Real session 1 (user runs; read-only / slow moves, screened):** (a) wrist-camera calibration snapshots: field of
   view (sim 61° Menagerie vs a possibly ~100° M12 lens: a ruler / checkerboard at a measured distance), the mount
   pose (frames of known table marks from known arm poses; the model's mount was placed by photo, ±2–4 cm), and frames
   of the ball at the claw pre-grasp (is it visible, or hidden by the cup / jaw?); (b) the **5a.5 handoff check**:
   ball seated in the cup at the teacher's success pose → scripted move to v7_start → does it stay seated (~10 repeats,
   descriptive); (c) a **dual-camera FPS test**: both cameras open, 30 paired reads at 640×480 and 640×360 (the real
   simultaneous capture rate and read latency on macOS). Script: `experiments/pickup/real_session1.py`. Light ceremony
   (calibration), but the handoff result is written down before 5c depends on it.
   **DONE 2026-11-22** (LAB_NOTES): handoff 8 / 8 seated (ball seated by hand at P2, not at the policy's end pose);
   ball fully visible in the wrist camera at all 3 pre-grasps; approach 2 / 3 undisturbed; paired capture 30 Hz (the
   wrist camera has no 640×360 mode: it returns 960×540; camera indices change between runs). The FOV ruler shot
   failed (at P2 the wrist camera looks forward at the monitor): fit the FOV and mount from the pre-grasp frames.
1b. **Teacher on the real arm, before any distillation (Neon, 2026-11-22: the biggest gap).** First in sim: the
   teacher with the ball observation FROZEN at its typed start (as a real test without live tracking would give it);
   if that keeps most of the 92 %, a pre-registered real test: the ball placed on a typed mark, the teacher runs
   (approach + RL policy on the frozen observation). Separates contact physics / sag / friction transfer from vision.
   **Sim part DONE 2026-11-22: frozen observation 0 / 64** (tracked 59 / 64, same draws): the policy needs the live
   ball already in the pinch. No real 1b test with this policy. The student must track the ball through the pinch
   and lift: wrist-camera visibility per phase becomes a gate in step 2.
2. **Renderer:** Step 4b's VisionScene (C920 pose / FOV / lighting / texture / clutter randomization) + a wrist camera
   at the measured pose and FOV (randomized around them); the real ball's look (white taped ball) and the cup.
   **First (2026-11-22):** fit the wrist camera's pose and FOV to the real pre-grasp frames (`mark_*_wrist.jpg`, plus
   `v7_start_wrist.jpg` / `p2_wrist.jpg`) using the cup, jaw and 40 mm ball; check with a sim-vs-real overlay. Then
   render the teacher's rollouts from it: the ball's visible fraction in the approach, pinch, lift and seat phases.
   Visual randomization must include the table's specular patch, the zip-tie heads and the jaw / cup shadows.
   **Done 2026-11-22 (LAB_NOTES):** fit in `sim/wrist_camera.py` (3 candidates, vertical FOV 55 / 65 / 70°: the frames
   do not determine it); visibility gate **passed** for all three: the ball is shown fully in the grasp and ~0.9 when
   lifted, never lost in the policy phase; in the approach ~half the steps lose it (C920's job). Open: an intrinsic
   checkerboard calibration (FOV + lens distortion; camera only, no arm) before the renderer's images are trusted.
   **Then (user's call, 2026-11-22):** real wrist frames are undistorted at runtime with a precomputed cv2.remap
   lookup to a centred pinhole (`so101/cameras.load_undistortion`), so MuJoCo stays a plain pinhole camera with the
   calibrated `fovy`; the session-1 frames are undistorted the same way and the mount pose re-fitted (FOV fixed).
   Script: `experiments/pickup/wrist_cam_calib.py`.
   **Done 2026-11-22:** intrinsics (checkerboard: pinhole fovy 43.1°) and pose (hand-eye, Daniilidis) locked in
   `sim/wrist_camera.WRIST_CAMERA`; gate re-run: pass. Renderer: `sim/pickup_scene.PickupScene` (234 pairs/s on 8
   processes). Known gap: the ball through the arm's kinematics is ~1–2 cm off in session 1 (commanded counts, sag).
   Augmentations done (`sim/image_augment.py`). The sim render takes the PHYSICAL qpos (sag applied), the student
   the encoder angles (`sim/pickup_cpu.PickupCPU.encoders`; test: 4.5° sag moves the wrist camera 1.4 cm at reach).
3. **DONE 2026-11-22** (`sim/pickup_ik.py` damped/screened `hover()` with 0 / 718 unsafe hovers or paths;
   `sim/pickup_expert.py` observable-state-driven recovery & noise-robust controller). Pre-registered fresh-seed
   held-out gate (`SEED = 1900`, 64 draws, fine cup): `clean` **63 / 64 (98 %)**, `noise_0.1` **60 / 64 (94 %)**,
   `noise_0.3` **54 / 64 (84 %)**, `noise_0.5` **40 / 64 (62 %)**, `nudge` **53 / 64 (83 %, 64 / 64 re-approached)**,
   `bad_student` **41 / 64 (64 %)**; `teacher_cpu` parity (`SEED = 900`): **61 / 64 (95 %)** (64 / 64 arrived). Ready
   for 5c.4 / DAgger.
4. (status 2026-11-22) Latency: per step ~1 ms (wrist CNN + GRU); DINOv2 12 ms on MPS per async update.
   Rendering cost is the main budget risk: measure frames/s on CPU (parallel workers / Modal CPU) before choosing the
   dataset size.
3. **DAgger expert = the teacher, defined for any state:** approach phase (gripper far from the pre-grasp) → the
   lookup waypoint action from the true ball position; grasp phase → the RL policy on its privileged observation. The
   phase rule must hold off the teacher's path (the student will wander): write it down and test it on perturbed
   states first (the RL policy only trained from handoff states), including a ball nudged away from the pre-grasp:
   the rule must send the arm back to the approach.
4. **Student:** image encoders (DINOv2-small as in 4b for the C920; a small CNN or a shared encoder for the wrist
   camera) + proprioception (encoder angles, goals, last action) → 6 actions, plus auxiliary heads (ball xy, bowl xy).
   Must run at 30 Hz on the Mac (measure the encoder latency first; v7a's loop already has 17 ms mean latency).
   **Encoder budget:** default (Neon, 2026-11-22): the C920 encoded asynchronously at a low rate (not once: the ball
   can roll) and a small CNN on the wrist camera per step; DINOv2 per step only if a benchmark (MPS + both cameras +
   the servo bus together) shows it fits the ~15 ms left of the 33 ms step (v7a's loop: 17 ms mean, 37 ms max). **Memory:** a short history (a small GRU or a frame / proprio stack) for the ball's velocity and
   brief occlusions (the cup / jaw may hide the ball from the wrist camera in the pinch). The teacher's time-based
   settle (10 steps) would also need memory to imitate; better make the DAgger expert's phase switch **state-based**
   (e.g. the arm nearly still at the pre-grasp) and test whether the settle is needed at all.
5. **Training:** behaviour cloning on teacher rollouts, then DAgger rounds (student acts with mixing β, the teacher
   labels, the dataset grows), with visual and dynamics randomization as in 5b.
6. **Sim gate (pre-registered):** the student, on native MuJoCo with the fine cup and full randomization, from the
   pickup start: success ≥ (to set before seeing it; the teacher's 92 % is the ceiling) and the aux ball-xy error.
7. **Real tests (pre-registered):** (a) torque-off / camera-only: the student's ball xy vs a ruler; (b) the
   autonomous pickup, 10 trials (ball placed by the user, then pickup → handoff → throw into the bowl).

**Known risks carried in:** the early cup–ball contact with a sagging arm at far balls (Neon, video); ~27 % of
training worlds hit the solver iteration limit (contact forces less accurate); the jaw / cup touch the table in the
pinch (allowed, bounded by the torque limit: watch wear and noise on the real table); the handoff to the throw is
untested on the real arm; the wrist camera may not see the ball at the pre-grasp (step 1c answers it).

### 5d — pure end-to-end (optional)

One network for pick and throw. Must match 5c's real score. Encoder latency must fit the 30 Hz loop (v7a's control
latency is already 17 ms mean, 37 ms max).

## Open

- Ball colour / how the cameras see it (the taped ball).
- Pickup zone size (from the 5a.2 sweep) and how it overlaps the C920's frame.
- Retry logic: the gripper count as a "ball held" sensor (seated ball ~2456 vs empty)?
- How the ball's start state is randomized in sim (rolling ball on the table: friction, rolling resistance).
