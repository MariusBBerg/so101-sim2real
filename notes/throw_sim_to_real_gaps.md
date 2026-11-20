# Throw: Potential Sim-to-Real Gaps & Diagnostic Checklist

Reference note for `plans/throw.md` (env v4: `sim/throw_env.py`, GPU policies: `policies/gpu_throw/`).
Listed before the first real-arm cup throws so real-world failures can be attributed cleanly instead of guessed at.

> **Sim stress-test update (2026-11-19, `experiments/throw/stress_test_gpu.py`, LAB_NOTES):**
> Tested 19 perturbation conditions across all 3 B2 seeds (5,700 CPU fine-cup episodes, 0% safety failures).
> **Low risk in sim:** `delay` up to 20 ms (`0.72 cm` med), realistic STS3215 `PRESENT_SPEED` lag/quantization (`0.61 cm`) or 33 ms finite-diff (`0.61 cm`), `stiffness ±15%` (`≤0.63 cm`), `accel ±15%` (`≤0.78 cm`), cup sliding friction `×0.4–2.5` (`≤0.66 cm`), `ball mass ±15%` (`≤0.60 cm`), static cup pitch/roll `±2°` (`≤0.96 cm`, only short-target flight-cutoff labels at `-2°`), and `combined_realistic` (`98.7% ≤ 3 cm`, `0.68 cm` med).
> **High risk / must guard:** `qvel` wiring/sign/scaling (`qvel_zero` → `+5.0 cm` overshoot, 33% tray hits, `0% ≤ 3 cm`), plus physical effects sim cannot stress-test (FDM layer ridges catching the ball, dynamic zip-tie flex, frame/pan alignment, moving-jaw clearance). **Conclusion:** no need to retrain before Step 3.

---

## 1. Immediate gaps: printed cup throw (Steps 1–3)

### A. Control loop & observations (not currently randomized in `sim/throw_env.py`)
1. **Velocity observation mismatch (`qvel` vs `PRESENT_SPEED`) — TESTED IN SIM: benign if wired right, fatal if wrong.**
   - Sim gives exact, noiseless instantaneous `d.qvel[1:4] * 0.1` (`sim/throw_env.py`).
   - Real STS3215 `PRESENT_SPEED` (measured from F1 `data/throw_f1/real/motor2_run2_A1200.json`) updates every ~20 ms in discrete 50 counts/s steps.
   - *Sim stress-test result:* Both realistic `qvel_sts3215` (`0.61 cm` med, `100% ≤ 3 cm`) and `qvel_fd_33ms` (`0.61 cm`, `100% ≤ 3 cm`) match exact `qvel` (`0.59 cm`). However, `qvel_zero` fails completely (`0% ≤ 3 cm`, `+5.03 cm` bias, 33% `hit_tray`)—confirming the policy closes the loop on velocity.
   - *Action for Step 2:* Double-check `PRESENT_SPEED` sign and `COUNTS_TO_RAD * 0.1` scaling against sim (`qvel` unit test before torque-on); log both `PRESENT_SPEED` and finite-diff.
2. **Control-loop latency & serial jitter — TESTED IN SIM: low risk up to 20 ms.**
   - `sim/reach_env.py` randomized `RAND_DELAY_S = (0, 12 ms)` and `RAND_STIFFNESS = (0.9, 1.1)`; `sim/throw_env.py` currently randomizes neither.
   - *Sim stress-test result:* `delay_10ms` (`0.59 cm`, `+0.18 cm` bias) and `delay_20ms` (`0.72 cm`, `+0.51 cm` bias) both stay `100% ≤ 3 cm` with 0% safety failures. Still log read/write latency in Step 2 to confirm real delay stays < 15 ms.
3. **High-speed actuator dynamics & payload — TESTED IN SIM: low risk within ±15%.**
   - *Sim stress-test result:* `accel ±15%` (`0.78 cm` med, `-0.63 / +0.26 cm` bias), `stiffness ±15%` (`≤0.63 cm`), and `ball mass ±15%` (`≤0.60 cm`) all stay `100% ≤ 3 cm` with 0% safety failures.

### B. Printed cup & ball–cup release physics
4. **Zip-tie mounting play & angular offset — STATIC TILT TESTED IN SIM (±2° low risk); DYNAMIC FLEX UNTESTED.**
   - *Sim stress-test result:* Static `cup_pitch +2°` (`0.72 cm`, `-0.54 cm` bias), `cup_pitch -2°` (`0.72 cm`, 19/300 short-target throws clipped just under 10 cm flight cutoff while still landing within 0.7–1.8 cm), and `cup_roll 2°` (`0.96 cm`, ~0.4 cm lateral shift) all stay accurate.
   - *Still untested in sim:* Dynamic zip-tie flex/chatter under peak whip acceleration. Verify rigid seating on the jaw steps by hand before Step 3.
5. **3D-printed PLA surface texture & anisotropic friction — UNIFORM FRICTION TESTED IN SIM (`×0.4–2.5` low risk); LAYER-LINE SNAGGING UNTESTED.**
   - *Sim stress-test result:* Smooth sliding friction from `0.14` (`×0.4`) to `0.875` (`×2.5`) stays `100% ≤ 3 cm` (`0.63–0.66 cm` med).
   - *Still untested in sim:* Concentric FDM stair-stepping acting as discrete micro-ridges/snags against the taped ball. Note print orientation; lightly sand the inner bowl if ridges catch the ball.
6. **Ball imperfections.**
   - Tape seams, slight out-of-roundness, or subtle internal rice shift under high acceleration vs a uniform rigid sphere (40 mm, 28.5 g).
7. **Gripper clearance hardware guard.**
   - Sim holds motor 6 open at `OPEN_GOAL_COUNT` (`3200`) and never closes it. On the real arm, enforce a strict software minimum on motor 6 in every motion helper (including ramps and return paths) so the moving jaw cannot strike the mounted cup.

### C. Frame & physical setup
8. **Alignment & tray geometry.**
   - Base/ruler drift relative to `THROW_STRAIGHT_PAN_COUNT = 1381`, actual flour tray position vs `config.py` (`19–42 cm`, handle from `14.5 cm`, rim `6 cm`), and reading first-impact crater vs post-bounce roll in flour.

### D. How to isolate the gap after Step 3
When the first real throws run, separate **arm execution** from **cup release**:
1. **Closed-loop replay in sim:** Compare real joint traces `(q, goal)` against nominal sim rollouts for the same target → exposes observation (`qvel`), latency, or servo-model error.
2. **Open-loop / trajectory-driven replay in sim:** Replay the *actual* recorded real joint trajectory (or real commanded goals) in `ThrowSim(cup=True)` and compare predicted landing vs real ruler landing → isolates **ball–cup contact & mounting error** cleanly from policy/servo error.

---

## 2. Upcoming gaps: Step 4 roadmap

### A. Cup as target (rice-filled)
- **Non-zero target height ($z_{\text{rim}} > 0$) & entry angle:** Current env scores table-plane landing ($z = 0$). A raised cup rim shrinks effective horizontal target width for shallow arcs ($\Delta x \approx h / \tan\theta_{\text{entry}}$). Target the cup opening plane or model the target cup in sim so RL prefers steeper entry angles.
- **Rim contact & bounce:** Even with rice damping floor bounce, grazing the rim deflects the ball unpredictably; wider entry margin beats raw center-point accuracy.

### B. Side targets via pan
- **Frame & lateral offset:** Pan-to-aim + planar throw requires computing $(r, \theta)$ around the **pan axis** (not the base front edge) and calibrating any constant lateral offset $\Delta y$ between the cup centerline and the pan plane (including wrist roll 90° asymmetry).
- **Dynamic pan (if attempted later):** Adds centrifugal lateral roll-off inside the shallow bowl and couples pan dynamics into release timing.

### C. Vision: `camera -> coords` and end-to-end pixels
- **Visual domain gap (e2e pixels):** Lighting, shadows, specular reflections on PLA/tape/table, lens distortion, camera exposure/white-balance drift, and 30 fps motion blur (C920 max 30 fps).
- **Camera pose & observability:**
  - Explicit `camera -> (x, y)` breaks if the camera bumps/moves unless recalibrated (or anchored via base fiducials).
  - An **e2e visuomotor policy** trained with camera-pose domain randomization can stay robust to camera movement *provided the arm/base remains visible in the frame* (so relative arm–target geometry is observable from pixels).
- **Pipeline latency:** Frame capture + USB buffer + neural network inference adds variable delay (often 30–80 ms on a webcam) that must be measured and matched in sim.

### D. Pickup (moving jaw pressing ball into cup)
- **Contact-rich sensitivity:** Ball rolling on the table, table–ball friction, and moving-jaw friction are far more sensitive to small sim errors than free-flight ballistics.
- **Pinch / rim geometry:** Pushing a 40 mm ball over a 9 mm cup rim risks pinching the ball sideways or colliding the moving jaw with the cup wall/tie slots; check CAD/sim geometry before training (a beveled lip/cutout on the moving-jaw side may help).
- **Initial ball pose uncertainty:** A ball on a flat table rolls easily on first contact; start from a fixed ring/tee before unconstrained table pickup.
