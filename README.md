# Robotics — SO-101 leader + follower

## Layout

| Path | What |
| --- | --- |
| `config.py` | Ports, calibration paths, speed/safety limits. Edit settings here. |
| `calibration/` | LeRobot-format calibrations for both arms (from `goated`, 2026-11-18). |
| `so101/servo_bus.py` | Minimal Feetech STS3215 serial driver. |
| `so101/teleop.py` | Leader → follower teleoperation, all six joints. |
| `so101/inspect_arm.py`, `so101/which_motor.py` | Read-only checks: servo settings; which ID a joint is. |
| `sim/robotstudio_so101/` | MuJoCo Menagerie SO-101 model (pinned commit, hashes in `manifest.json`). |
| `sim/fitted_servo.py`, `sim/servo_params.json` | Servo model fitted to the real arm, usable in MuJoCo. |
| `sim/reach_env.py` | Stage 3 Gymnasium reaching env (stock or fitted actuators). |
| `experiments/` | Step tests (real + sim), model fitting. See `LAB_NOTES.md`. |
| `data/` | Raw real-arm measurements (tracked). `outputs/` holds regenerable plots (ignored). |
| `STRATEGY.md` | Long term: goals, thesis, roadmap with status, big decisions. |
| `plans/` | The active project's design and open choices. |
| `LAB_NOTES.md` | Experiment log: prediction first, then result. |

## Start teleop

1. Power: leader on its **5 V** supply, follower on its **12 V** supply. Plug both in over USB.
2. Check the ports: `ls /dev/cu.usbmodem*`. They should match `config.py`.
3. Put both arms in roughly the **same pose**. The follower is mapped *relative to
   its starting pose*. A mismatch at the start becomes an offset, which shrinks toward the joint limits.
4. Run from the repo root:
   ```bash
   uv venv --python 3.12 && uv pip install pyserial   # first time only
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
