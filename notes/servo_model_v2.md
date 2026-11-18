# STS3215 position control from rest-to-rest steps

Across the 26 recorded runs, mean position RMSE fell from **7.58 to 1.48 counts**. Restricting the comparison to the first 0.6 s after each goal change gave **9.47 to 1.85 counts**. V2 improved both measures on every run. At the elbow, it predicts a return stop **21.83 counts above goal at P=16** and **10.85 at P=32**. Measured return stops were +21 to +23 and +9 to +11 counts respectively. All 26 runs informed development. These are training/validation results.

The prospective comparison is frozen in [servo_model_v2_predictions.json](servo_model_v2_predictions.json), Git commit `1207989`, SHA-256 `ef54b8dddde5213f4086b26ea39319f50e6a6d93a327c905ad7a5861117787f7`. It contains both models' forecasts for all eight future runs. No future measurements entered the fit, initialization or forecast. The hardware and sim defaults were left untouched.

## Model

The reference starts at the previous **commanded goal**, accelerates toward the next goal at constant magnitude `A`, then brakes at the same magnitude after traversing half the commanded distance. For a step of size `d` counts, each half takes `sqrt(abs(d)/A)` seconds. A 4× larger step therefore has a 2× higher reference peak speed. This choice came from the approximately triangular speed traces and the near-square-root peak speeds at P=32. The tracking servo can lag the reference, especially at P=16.

Experiment 8 ramped a speed target computed from instantaneous joint error. Its braking point depended on the lagging joint, and large steps overshot. Here the command distance sets the reference's braking point before the joint moves. In experiment 3 the motion limit was on the PD drive. Here the reference bounds acceleration, while a finite-stiffness servo, gravity and friction determine the actual motion and where it stops. This is an effective model of the recordings with the acceleration and goal-speed registers set to zero. The logs cannot establish which firmware or mechanical component produced the observed profile.

For joint angle `q` and reference angle `r` in radians, the moving-joint equation is

```text
K       = K16 × P / 16
F(q)    = F0 + μ × |G(q)|
J × q̈   = K × (r − q) − B × q̇ + G(q) − F(q) × sign(q̇)
```

At rest the joint sticks while `|K × (r − q) + G(q)| ≤ F(q)`. During a slow final approach the signed stop error is approximately `(G − F × sign(q̇)) / K` radians. Gravity nearly cancels friction on the positive elbow step. Their torques add on the return. During the fast part of either move the same profiled reference drives both directions.

| Fitted parameter | Value | Meaning |
| --- | ---: | --- |
| A | 5,214.79 counts/s² | Magnitude of reference acceleration and braking |
| K16 | 17.4944 N·m/rad | Effective proportional stiffness at P=16, doubled at P=32 |
| B | 1.07367 N·m·s/rad | Effective damping, including the fixed D setting and velocity-dependent losses |
| F0 | 0.14912 N·m | Unloaded dry friction torque, also the breakaway threshold |
| μ | 0.41501 | Additional friction torque per unit of absolute gravity torque |

One parameter set serves all poses and gains. With the other joints fixed at the recorded start pose, MuJoCo supplies the diagonal link inertia `J` and signed gravity torque `G`. For this revolute joint, evaluating gravity at the start angle and a quarter turn later gives its cosine and sine coefficients over the sweep. The elbow torque is about +0.30 N·m near the initial goal and reaches about +0.34 N·m during a 400-count step. Base gravity torque is zero. The hypothesis that friction grows with gravity load is identifiable here only as a difference between the base and this elbow setup. A different elbow unit or a new gravity-loaded pose could separate those explanations.

The model integrates at 1 ms with implicit viscous damping and a dry-friction impulse that can stop the joint exactly. It uses the link inertia with the Menagerie reflected armature removed. Effective inertias are 0.00202, 0.01895 and 0.00476 kg·m² for base rest, base extended and elbow. Fitting an additive nonnegative reflected inertia in a development version drove it to the zero boundary. This choice concerns the effective dynamics of the controlled joint. Physical rotor inertia was never measured.

## Fit and comparison

Both models start each **retrospective** edge at the median measured position over the preceding 50 ms with zero speed, just as in experiment 3. V2 fit five shared positive parameters by least squares, giving each of the 52 edges equal weight on a 6 ms grid from 0 through 1.2 s. The baseline is the unchanged stand-alone saturating PD model and parameters from experiment 3, equivalent to the gravity-free H2 comparison on the elbow. Full and motion RMSE below pool the two edges at native log timestamps. The last row averages the 26 run RMSEs equally. All values are encoder counts.

| Recorded run | P | Step | Current, 1.2 s | V2, 1.2 s | Current, 0.6 s | V2, 0.6 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exp 1 base | 16 | 200 | 4.52 | 1.40 | 6.16 | 1.70 |
| Exp 1 base | 32 | 200 | 4.05 | 1.05 | 5.66 | 1.46 |
| Exp 2 base | 16 | 50 | 2.11 | 1.18 | 2.89 | 1.59 |
| Exp 2 base | 16 | 100 | 1.89 | 1.28 | 2.56 | 1.75 |
| Exp 2 base | 16 | 200 | 4.98 | 1.84 | 6.73 | 1.93 |
| Exp 2 base | 16 | 400 | 7.45 | 2.19 | 10.03 | 3.00 |
| Exp 2 base | 32 | 50 | 1.88 | 0.98 | 2.62 | 1.15 |
| Exp 2 base | 32 | 100 | 2.30 | 1.00 | 3.16 | 1.27 |
| Exp 2 base | 32 | 200 | 3.95 | 1.01 | 5.52 | 1.41 |
| Exp 2 base | 32 | 400 | **22.47** | **0.81** | **31.63** | **1.12** |
| Exp 6 extended base | 16 | 50 | 2.22 | 0.94 | 3.13 | 1.21 |
| Exp 6 extended base | 16 | 100 | 3.37 | 0.90 | 4.74 | 1.17 |
| Exp 6 extended base | 16 | 200 | 6.66 | 1.19 | 9.34 | 1.28 |
| Exp 6 extended base | 16 | 400 | 9.62 | 2.57 | 12.89 | 3.26 |
| Exp 6 extended base | 32 | 50 | 1.95 | 1.66 | 2.63 | 2.13 |
| Exp 6 extended base | 32 | 100 | 1.67 | 1.55 | 2.29 | 1.93 |
| Exp 6 extended base | 32 | 200 | 3.30 | 1.06 | 4.67 | 1.51 |
| Exp 6 extended base | 32 | 400 | 22.27 | 1.49 | 31.62 | 1.38 |
| Exp 7 elbow | 16 | 50 | 11.06 | 1.43 | 9.76 | 1.93 |
| Exp 7 elbow | 16 | 100 | 12.00 | 2.23 | 10.79 | 2.48 |
| Exp 7 elbow | 16 | 200 | 13.35 | 2.13 | 13.61 | 2.60 |
| Exp 7 elbow | 16 | 400 | 13.97 | 3.32 | 14.78 | 4.50 |
| Exp 7 elbow | 32 | 50 | 5.57 | 1.66 | 5.52 | 1.69 |
| Exp 7 elbow | 32 | 100 | 5.86 | 1.18 | 5.79 | 1.56 |
| Exp 7 elbow | 32 | 200 | 6.86 | 1.37 | 7.35 | 1.81 |
| Exp 7 elbow | 32 | 400 | 21.84 | 1.08 | 30.43 | 1.24 |
| **Mean** | | | **7.58** | **1.48** | **9.47** | **1.85** |

**Holding.** The signed stop is median position minus actual commanded goal over 1.0–1.2 s. Historical positive elbow steps stop at +1.31 to +1.83 counts in v2 at P=16 and +0.65 to +0.92 at P=32. Measured ranges were −1 to +1 and 0 to +2. The largest positive-step elbow miss was the P=16, 100-count step, measured −1 versus predicted +1.51. Unloaded base stops in the rest pose are ±5.56 at P=16 and ±2.78 at P=32.

**Onset.** V2 has zero explicit command delay. The reference has to move far enough to overcome friction, then the joint must travel one visible count. In exp 2 the positive P=16 steps first moved one count after 73–84 ms, compared with 71–88 ms in v2. At P=32 the corresponding ranges were 72–74 and 62–66 ms. Elbow P=16 returns took 99–110 ms in the logs and 111–119 ms in v2. The measured first-count time remains a constraint, and v2 misses individual edges. Adding 74 ms of pure delay to this reference and refitting the five parameters increased pooled fit-grid RMSE from 1.59 to 9.11. Restoring 0.028 kg·m² of armature with zero delay and refitting gave 3.09. These development checks depend on this reference and friction law.

**Largest remaining errors.** The stretched-base P=32, 100-count run improved by only 0.12 counts in full-window RMSE. The real joint reverses repeatedly during settling. V2 largely sticks after its first approach and misses those oscillations. The elbow P=16, 400-count run has the largest v2 RMSE, 3.32 counts overall and 4.50 during motion. Validation covers two gains, isolated steps and one gravity-loaded pose. It leaves rapid mid-move retargeting, other gravity directions and performance at new amplitudes untested.

## Frozen 150- and 300-count predictions

The sequence for each pose is P16 +150, P16 +300, P32 +150, P32 +300. The protocol has a 0.5 s gain-settle before logging each run, followed by 1.0 s at the initial goal, 1.5 s at the positive step and 1.5 s back at the initial goal. Each model starts the first run at the archived start pose at rest, then carries its own position and speed across all holds, including into the next run. This preserves approach direction. Independent preparation of each amplitude could change its initial position within the holding band.

The base starts at encoder count 1393 with goal 1393. The elbow starts at 1091 with commanded goal 1086. The JSON includes all six nominal joint coordinates. For each edge and both models it contains 241 absolute positions at 5 ms intervals from 0 to 1.2 s inclusive. Predicted peak speed is the largest absolute 20 ms position difference divided by 0.020 s, comparable to the smoothed speed in experiment 2. The return speed below is a magnitude.

| Pose | P | Step size | Step stop | Return stop | Step peak, counts/s | Return peak, counts/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 16 | 150 | −5.56 | +5.56 | 674 | 667 |
| Base | 16 | 300 | −5.56 | +5.56 | 1,035 | 1,035 |
| Base | 32 | 150 | −2.78 | +2.78 | 778 | 778 |
| Base | 32 | 300 | −2.78 | +2.78 | 1,145 | 1,145 |
| Elbow | 16 | 150 | +1.67 | +21.83 | 686 | 661 |
| Elbow | 16 | 300 | +1.90 | +21.83 | 1,043 | 1,042 |
| Elbow | 32 | 150 | +0.84 | +10.85 | 788 | 789 |
| Elbow | 32 | 300 | +0.95 | +10.85 | 1,156 | 1,157 |

## Running the offline comparison

From the worktree root, the first command reproduces the 26-row table. Set `REFIT = True` in the fit module to repeat least squares. The second command checks regeneration against the committed predictions. A discrepancy preserves the registration.

```sh
/Users/Marius/Documents/Prosjekter/Robotics/.venv/bin/python -m experiments.fit_servo_model_v2
/Users/Marius/Documents/Prosjekter/Robotics/.venv/bin/python -m experiments.predict_servo_model_v2
```

For the prospective score, the expected log directories are `data/servo_model_v2_base/` and `data/servo_model_v2_elbow/`, with the usual `pan_step_real_P16_A150.json` naming. For other directories edit `DATA_DIRS` in the scorer. The scorer verifies the registration digest, reads both frozen curves and aligns each edge at the first sample with the changed goal. If the initial commanded count differs, it translates the entire forecast by that known command difference. It uses no measured position to shift the curves, reinitialize the return, or tune the timing.

```sh
/Users/Marius/Documents/Prosjekter/Robotics/.venv/bin/python -m experiments.score_servo_model_v2
/Users/Marius/Documents/Prosjekter/Robotics/.venv/bin/python -m tests.test_servo_model_v2
```

The scorer reports full and motion RMSE per model and run, both signed observed and predicted stops, and predicted minus observed stop for each edge. It lists missing runs and calculates the eight-run mean only when all are present. Synthetic full-protocol replays of each model, including an encoder-origin shift, gave zero trajectory RMSE. The baseline adapter for 1.5 s holds matched the original implementation over its 1.2 s window on all 52 historical edges.

## Frozen shoulder transfer, experiment 10

On the previously unseen shoulder, mean position RMSE was **2.18 counts**. The largest miss was the P=32, 100-count return. V2 stopped +18.95 counts above goal, compared with the observed +15. All four results below use the original five parameters and the stand-alone equations. There was no refit. The observations had already been published in the master lab notes, so this is an out-of-sample joint transfer with a frozen model and a retrospective score.

| P | Step size | Step RMSE | Return RMSE | Pooled RMSE | Step stop, observed / v2 | Return stop, observed / v2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 50 | 2.040 | 0.940 | 1.596 | +9 / +8.93 | +41 / +40.02 |
| 16 | 100 | 2.568 | 2.171 | 2.381 | +9 / +9.52 | +42 / +40.02 |
| 32 | 50 | 1.220 | 1.903 | 1.600 | +5 / +5.25 | +17 / +18.88 |
| 32 | 100 | 1.925 | 4.019 | 3.147 | +7 / +5.46 | +15 / +18.95 |

Positive steps move with gravity, returns against it. Each RMSE uses native timestamp samples from 0–1.2 s after the command edge. Stops are signed median position minus goal over 1.0–1.2 s, in encoder counts. Each run contributes equally to the mean.

The initial goal was 2412 and the recorded initial shoulder position was 2417. The model started at rest in the recorded six-joint pose, held through the gain settle, and carried its own position and speed through all four runs in session order (P16 +50, +100, then P32 +50, +100). The observed step and return positions were used only for scoring. Reproduce from the worktree root with the shared venv and `python -m experiments.servo_v2_shoulder`.

## Six-joint MuJoCo integration

[The MuJoCo controller](../sim/servo_v2.py) uses the same five frozen parameters as the stand-alone model. Across all 38 available runs, including the two exp 1 repeats, mean MuJoCo versus stand-alone position RMSE was **0.185 counts** with continuous command history. The worst was **0.510 counts** on the shoulder, P=16, +100. Every run also passed the 1-count bound when initialized separately at each edge.

### Using the controller

Set the physics timestep before constructing the controller. A scalar P gain applies to all selected joints. A vector sets them individually. At episode reset, pass the last commanded goal in radians, which can differ from the measured joint position. Each call to `torque` advances the reference by one physics tick. The streaming extension preserves reference position and speed when a new goal arrives mid-move and replans the acceleration and braking phases. Its rest-to-rest limit reproduces the frozen triangular reference. Its response to mid-move commands has only been exercised in simulation.

```python
from sim.servo_v2 import ArmServos

model.opt.timestep = 0.001
servos = ArmServos(model, range(6), p_gain=16)
servos.reset(previous_goal_rad)

# Once per physics tick, with a six-element goal vector in radians
servos.update_pose(model, data)
data.ctrl[servos.actuators] = servos.torque(
    goal_rad, data.qpos[servos.qpos_indices], data.qvel[servos.dofs]
)
mujoco.mj_step(model, data)
```

MuJoCo handles multibody inertia, gravity, joint limits and contacts. The controller asks MuJoCo for the **static** gravity torque at the current pose in separate zero-velocity scratch data. That isolates gravity from Coriolis and centrifugal forces. It uses the magnitude only to update each joint's native dry-friction bound, `friction_scale × (F0 + μ |G|)`. Native physics already supplies the signed gravity torque. All replay runs use friction scale one and zero added delay.

The joint motors apply `K(r − q) − Bv`. For physics step `h`, the joint mass diagonal gets a numerical term `hB` in place of the stock rotor armature. In the velocity solve, `(M + hB) Δv = h (drive − Bv + gravity + friction)` is the frozen backward-Euler damping law with friction and inertia coupled in the same solve. Native passive damping on these joints is zero. The class selects MuJoCo's projected Gauss–Seidel solver **for the model**, sets the servo friction constraints' time constant to two timesteps and their impedance to 0.9999. These are integration settings. Early checks with the default solver and native passive damping let loaded joints creep several counts during holding.

### Per-run integration parity

Both columns measure **MuJoCo minus stand-alone trajectory**, in encoder counts RMSE. Each row pools native log timestamps from 0–1.2 s on the positive and return edges. All six MuJoCo joints are free, all six v2 motors are active, and stock collision geometry and limits are enabled. The five neighbours hold their recorded `held_pose` goals at P=32, falling back to `start_pose` for older logs. The stand-alone model uses its usual fixed neighbours at the measured start pose. Differences include physical coupling and small changes in gravity as the MuJoCo neighbours settle. The raw encoder mapping puts the gripper outside its simulated range in these poses, another source of geometry differences.

**Edge reset** starts both models from the same observed pre-edge position at zero speed. **Continuous** starts each dataset once at its recorded pose, then carries each model's own state through gain changes, the initial hold, the positive step and the return. Neither comparison uses observed post-edge positions to move a simulated joint. The clean 150/300 test remains scored against its original registered forecasts. For integration parity, both implementations receive the actual session's geometry and commands.

| Dataset | P | Step | Edge reset | Continuous |
| --- | ---: | ---: | ---: | ---: |
| exp1 | 16 | 200 | 0.0218 | 0.0210 |
| exp1 | 32 | 200 | 0.0161 | 0.0148 |
| exp2 | 16 | 50 | 0.0083 | 0.0103 |
| exp2 | 16 | 100 | 0.0290 | 0.0176 |
| exp2 | 16 | 200 | 0.0454 | 0.0236 |
| exp2 | 16 | 400 | 0.0380 | 0.0300 |
| exp2 | 32 | 50 | 0.0120 | 0.0105 |
| exp2 | 32 | 100 | 0.0140 | 0.0145 |
| exp2 | 32 | 200 | 0.0161 | 0.0163 |
| exp2 | 32 | 400 | 0.0322 | 0.0187 |
| exp5_extended | 16 | 50 | 0.0452 | 0.0472 |
| exp5_extended | 16 | 100 | 0.0739 | 0.0758 |
| exp5_extended | 16 | 200 | 0.1067 | 0.1075 |
| exp5_extended | 16 | 400 | 0.1434 | 0.1448 |
| exp5_extended | 32 | 50 | 0.1252 | 0.1281 |
| exp5_extended | 32 | 100 | 0.1111 | 0.1155 |
| exp5_extended | 32 | 200 | 0.1031 | 0.1067 |
| exp5_extended | 32 | 400 | 0.1080 | 0.1116 |
| exp7_elbow | 16 | 50 | 0.4768 | 0.4522 |
| exp7_elbow | 16 | 100 | 0.4750 | 0.4743 |
| exp7_elbow | 16 | 200 | 0.4891 | 0.4906 |
| exp7_elbow | 16 | 400 | 0.5002 | 0.5073 |
| exp7_elbow | 32 | 50 | 0.2504 | 0.2348 |
| exp7_elbow | 32 | 100 | 0.2613 | 0.2401 |
| exp7_elbow | 32 | 200 | 0.2697 | 0.2473 |
| exp7_elbow | 32 | 400 | 0.2629 | 0.2570 |
| servo_model_v2_base | 16 | 150 | 0.0061 | 0.0059 |
| servo_model_v2_base | 16 | 300 | 0.0084 | 0.0088 |
| servo_model_v2_base | 32 | 150 | 0.0044 | 0.0044 |
| servo_model_v2_base | 32 | 300 | 0.0052 | 0.0053 |
| servo_model_v2_elbow | 16 | 150 | 0.4611 | 0.4683 |
| servo_model_v2_elbow | 16 | 300 | 0.4569 | 0.4880 |
| servo_model_v2_elbow | 32 | 150 | 0.2552 | 0.2418 |
| servo_model_v2_elbow | 32 | 300 | 0.2475 | 0.2453 |
| exp10_lift | 16 | 50 | 0.4597 | 0.4814 |
| exp10_lift | 16 | 100 | 0.4698 | 0.5102 |
| exp10_lift | 32 | 50 | 0.2585 | 0.3287 |
| exp10_lift | 32 | 100 | 0.2644 | 0.3364 |
| **Mean** | | | **0.1824** | **0.1853** |

Reproduce the per-run table with `python -m experiments.servo_v2_mujoco`. It exits with an error if either comparison exceeds one count on any run. The offline regression checks in `python -m tests.test_servo_v2_mujoco` also exercise all six joints retargeting simultaneously, episode reset and gravity-dependent friction with nonzero joint velocities.
