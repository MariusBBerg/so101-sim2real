# Robotics — SO-101 leader + follower

## Results so far (details in `LAB_NOTES.md`, newest first)

| Exp | Question | Answer |
| --- | --- | --- |
| 1–2 | Does the stock MuJoCo (Menagerie) servo match the real STS3215? | No: 3–4x too fast. |
| 3–8 | Can a fitted servo model close the gap? | v1: 6–30x better than stock; cascade model rejected. |
| v2 | Can one model get motion, gravity sag and friction right? | Yes: held-out steps 1.49 vs 8.09 counts; shoulder (never fitted) 2.18. |
| 10 | Shoulder under gravity | Holding error +9 / +41 counts at P=16, ~2 cm sag at the tip. |
| 11 | Does v2 hold for 30 Hz goal streams (what a policy sends)? | 16/16 streams, ~3 counts RMSE, no pure delay. |
| calib. | Where is the gripper really? | Six-joint calibration, 4.2 mm on held-out touches; old pan zero off 12–17°. |
| 9 | **Does a policy trained only in the measured sim work on the real arm?** | **Yes: 16/20 at 1 cm vs 1/20 for the stock sim (p = 6e-5). Sim predicted 76/80 real outcomes.** |
| Step 6 sim | **Does one sim-trained GRU (SFT → asymmetric recurrent PPO, simulated sensors) beat 5c-A's expert stack?** | **Yes, held-out seed 4900: clean 100 vs 78 %, harsh 94 vs 80 %, 4 cm nudge 98 vs 48 % (50 vs 3 paired wins), 1.9 ms CPU.** |
| Step 6 real | Does it pick and throw on the real arm (100 % sim-trained, zero demos)? | **Run 2:** 10/10 pickups, 8/10 E2E, 0 false handoffs (pre-registered GO ≥ 7/10). **Hardened (`ppo_run3` + `wrist_v4` + rim aim, 2026-11-25):** **9/10 pickups, 9/9 handoffs, 8/10 main + 1/1 nudge = 9/11 (82 %) E2E**, 8-in-a-row streak, 0 retries, 0 spills in held-out 40-step sim gate (153/160 vs 145/160). |
| Step 7 (paused) | Multi-object pick → weigh → throw (4 shapes, C920 bg-diff, heft) | Paused after 1 real trial (seated ball on attempt 1, missed bright-wall handoff + 10-step hold limit; heft noise ±10 g). Lessons fed back into Step 6 hardening. |
| GPU A | Does a reach policy trained in the GPU sim (MJX/Warp) work in the CPU reference sim? | Yes: 2/3 seeds pass (0.965, 0.995 at 1 cm); MJX vs CPU ≤ 0.34 counts; 7 min per seed, ~$0.5 total. |

## Layout

| Path | What |
| --- | --- |
| `config.py` | Ports, calibration paths, speed/safety limits, experiment settings. Edit settings here. |
| `calibration/` | LeRobot-format calibrations for both arms (from `goated`, 2026-11-18). |
| `so101/servo_bus.py` | Minimal Feetech STS3215 serial driver. Note: writing a goal switches torque on. |
| `so101/session.py` | Building blocks for real-arm sessions: readiness check, prompts, clearance screening, ramps, 30 Hz goal loop. |
| `so101/teleop.py` | Leader → follower teleoperation, all six joints. |
| `so101/inspect_arm.py`, `which_motor.py`, `pose_check.py` | Read-only: servo settings; which ID a joint is; render the current pose in sim. |
| `sim/arm.py` | Model path, joint names, counts ↔ sim angles (original mapping), calibrated ranges, joint inertia. |
| `sim/robotstudio_so101/` | MuJoCo Menagerie SO-101 model (pinned commit, hashes in `manifest.json`). |
| `sim/servo_v2.py`, `servo_model_v2.py`, `servo_v2_stream.py` | **Current servo model (v2)**, MuJoCo controller for all 6 joints. Notes: `notes/servo_model_v2.md`. |
| `sim/reach_env.py`, `reach_reference.py` | Stage 3 reaching env (stock or v2 actuators) and the non-learned reference controller. |
| `sim/reach_env_mjx.py` | The reach env (fitted_delta) on MJX, batched with vmap; impl "jax" (Mac) or "warp" (GPU). |
| `sim/clearance.py` | Lowest gripper point (mesh vertices): the 5 cm safety rule for every real-arm script. |
| `sim/kinematic_mapping.py` | Calibrated counts → angles (opt-in; most code still uses `experiments/pan_step_sim.counts_to_sim_angles`). |
| `sim/fitted_servo.py`, `servo_params.json` | Servo model **v1** (historical; still used by the old exp 3–8 analyses). |
| `experiments/` | Real-arm scripts, fits, predictions, scoring (flat files = stage 1–3; new projects in `experiments/<project>/`). See below. |
| `policies/` | Trained exp 9 policies (`stock_delta`, `fitted_delta`) with `results.json` (gates, selected seed). |
| `data/` | Raw real-arm measurements and frozen predictions (tracked). `outputs/` holds regenerable plots (ignored). |
| `CLAUDE.md` | Rules for every Claude session here: safety, pre-registration, layout, git. |
| `notes/` | Pre-registrations and model notes. `plans/` project designs. `STRATEGY.md` long term. |

### Scripts by experiment

| Exp | Real arm (you run these) | Analysis |
| --- | --- | --- |
| 1–8 (historical, v1 era) | `pan_step_real.py` | `pan_step_analyze.py`, `pan_step_sim.py`, `servo_model.py`, `servo_model_mujoco.py`, `pose_transfer.py`, `gravity_step.py`, `cascade_model*.py` (rejected) |
| v2, 10 | `pan_step_real.py` (`STEP_PRESET`) | `fit_servo_model_v2.py`, `predict_/score_servo_model_v2.py`, `servo_model_v2_steps.py`, `servo_v2_mujoco.py`, `servo_v2_shoulder.py` |
| 11 | `stream_test_real.py` | `stream_test_commands.py`, `predict_exp11*.py`, `score_exp11*.py`, `v2_residuals.py` |
| calibration | `log_kinematic_calibration.py` | `kinematic_protocol.py`, `fit_/simulate_kinematic_calibration.py` |
| 9 | `reach_real.py` | `train_reach.py`, `reach_env_check.py`, `reference_gain.py`, `cross_sim.py`, `reach_forecast.py` |
| throw F1 | `throw/f1_speed_real.py` | `throw/f1_plan.py`, `f1_forecast.py`, `f1_score.py` |
| throw F2 | `throw/f2_gripper_real.py` | `throw/f2_analyze.py` |
| throw F3 | `throw/f3_throw_real.py` | `throw/f3_design.py`, `f3_forecast.py`, `f3_plan.py`, `f3_score.py`; sim: `sim/throw_model.py`, `throw_sim.py` |
| throw RL | `throw/rl_throw_real.py` (GPU cup policy) | `throw/train_throw.py`; env `sim/throw_env.py`; real-arm forecast + controller `throw/rl_real_plan.py` |
| pickup 5c-B (end-to-end GRU student) | `pickup/real_5cb_pick_and_throw.py` (from v7_start; 5c-A safety rails) | `pickup/expert_v7_check.py`, `e2e_data.py` (round 0 expert, DAgger rounds), `train_e2e.py` + `modal_pickup_e2e.py` (A10G), `eval_5cb_sim.py` (gates), `check_5cb_real_frames.py`; model `sim/pickup_e2e.py`, flare aug `sim/image_augment.augment_wrist_e2e` |
| Step 6 (RL pickup GRU) | `rl_pickup/real_step6_pick_and_throw.py` (5c-B safety rails; actor `ppo_run3.npz`, `wrist_v4.pt`, rim aim table, OR handoff) | sensors: `rl_pickup/sensor_calib_data.py`, `fit_sensor.py`, `fit_blind.py` → `sim/sensor_model.py`; HDR wrist: `rl_pickup/train_wrist_v4.py`, `sim/auto_exposure.py`; SFT: `sft_data.py`, `sft_train.py`; PPO: `sim/pickup_rl_mjx.py`, `rl_pickup/ppo_rnn.py`, `modal_ppo.py` (profile `wynzi2`); gates: `gate1.py`, `mjx_parity.py`, `final_gate.py`; real analysis: `real_replay.py`, `rule_replay.py`, `wrist_v3_check.py`; model `sim/pickup_rl.py` |
| Step 7 (multi-object pick → weigh → throw; CLOSED 2026-11-25, `plans/step7_multi_object.md`) | `multi_obj/real_multi_pick_and_throw.py` (Step 6 rails; refuses until the sim gate and the camera check pass) | camera (read-only): `multi_obj/c920_bgdiff_check.py` → `sim/table_locator.py`; heft: `multi_obj/real_heft_check.py`, `sim/heft_estimator.py`; PPO: `sim/multi_object_mjx.py`, `multi_obj/ppo_rnn_fast.py`, `modal_ppo_multi.py` (compare / train / fetch / select / gate), eval `multi_eval.py`; throw target: `multi_obj/throw_solve.py` (frozen v7a, `sim/multi_object_throw_mjx.py`); wrist net `sim/multi_object_vision.py` |
| GPU A (reach) | — | `gpu/reach_equivalence.py`, `gpu/warp_equivalence.py`, `gpu/modal_reach.py` (train on Modal), `gpu/eval_reach_cpu.py` (key test); PPO `gpu/ppo.py` |

Known issue: `reach_real.py`'s return to the ready pose has no safe path from a goal right at the
clearance limit (exp 9 session aborted once, safely). Fix before reusing it.

## Install and test

```bash
uv venv --python 3.12 && uv pip install -r pyproject.toml pytest   # first time only
.venv/bin/python -m pytest -q            # skips the slow MJX tests
.venv/bin/python -m pytest -q -m slow    # MJX replays and GPU-env equivalence (~6 min)
```

## Start teleop

1. Power: leader on its **5 V** supply, follower on its **12 V** supply. Plug both in over USB.
2. Check the ports: `ls /dev/cu.usbmodem*`. They should match `config.py`.
3. Put both arms in roughly the **same pose**. The follower is mapped *relative to
   its starting pose*. A mismatch at the start becomes an offset, which shrinks toward the joint limits.
4. Run from the repo root:
   ```bash
   .venv/bin/python -m so101.teleop
   ```
5. Stop with **Ctrl+C** (or `touch .stop_teleop`). The follower's torque switches off,
   so **hold the follower arm**, or it will drop.

## Safety checks the script does before moving

- Supply voltage on every joint is within the range set in `config.py`, so a swapped PSU is caught.
- The follower is in position mode and starts inside its calibrated range.
- Speed is capped at `MAX_COUNTS_PER_SECOND`, and goals may not lead the follower
  by more than `MAX_TRACKING_ERROR` counts. Gripper torque is capped.
- If a leader voltage alert lasts longer than 0.25 s, the script stops.
