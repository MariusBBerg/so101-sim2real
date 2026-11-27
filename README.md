# SO-101 Sim-to-Real

Zero-shot sim-to-real RL manipulation on a 3D-printed **SO-101** desktop arm (Feetech STS3215 servos, an overhead Logitech C920, a wrist webcam, and a 3D-printed scoop cup). Every policy was trained **100% in simulation** (MuJoCo / MJX) with zero real-world human demonstrations; the real arm was used only for system identification and evaluation.

## What This Repo Does

1. **System ID & Kinematic Calibration:** The stock MuJoCo Menagerie model moves 3–4× too fast, misses gravity sag (~2 cm at the tip), and had base zero off by >12°. Measuring real step responses and 30 Hz streams produced a physics-based servo model (`servo_v2`: motion profile, gravity sag, load-dependent friction) that dropped step error from **14–139 counts down to 1.5 counts** and brought kinematic tip error to **4.2 mm** — lifting zero-shot RL reaching from **1/20 to 16/20**.
2. **Zero-Shot Dynamic Ball Throwing:** Ported the calibrated arm to GPU MuJoCo (MJX/Warp) and trained an open-loop throwing policy purely in sim. Aimed at a bowl moved around the table via the overhead webcam, it landed **9/10** real throws with zero real throwing data.
3. **Autonomous Pick-and-Throw (with Live Nudge Recovery):** Replaced a brittle scripted/IK + imitation stack (which plateaued at ~70% clean and 48% on mid-pickup nudges) with a single **1.9 ms** recurrent GRU post-trained with asymmetric PPO in MJX using a calibrated camera-noise model. After fixing two real-world sim-to-real gaps purely in sim — webcam auto-exposure washing out the ball against bright walls (`wrist_v4.pt`) and extending the hold horizon past the handoff trigger (`ppo_run3.npz`) — the arm ran **9/11 (82%) end-to-end** on the real desk (8-in-a-row streak, 9/9 handoffs, 1/1 live mid-pickup nudge, 0 retries).
4. **What Didn't Work (Logged Honestly):** A multi-object pick-weigh-throw extension (Step 7) hit ±10 g servo-load weighing noise on light objects, and cold-start RL for a high-arc jaw-pinch throw (`v8`) collapsed into dropping despite being physically viable in sim.

For the full narrative write-up, see [notes/public_writeup_so101_sim2real.md](notes/public_writeup_so101_sim2real.md). Every pre-registered experiment and raw result is logged in [LAB_NOTES.md](LAB_NOTES.md).

## Headline Results

| Milestone | What was tested | Real-arm result |
| --- | --- | --- |
| **System ID & Calibration** | Fitted physics servo model (`servo_v2`) + 6-joint kinematic calibration vs. stock MuJoCo Menagerie | Step RMSE **14–139 → 1.5 counts** (2.2 on unfitted shoulder, ~3 on 30 Hz streams); tip calibration **4.2 mm** held-out |
| **Zero-Shot Reach** | Same RL policy trained in stock vs. measured sim (1 cm target tolerance) | **16/20** (measured sim) vs. **1/20** (stock sim, *p* = 6×10⁻⁵); sim predicted **76/80** real outcomes |
| **Dynamic Ball Throw** | Sim-only GPU RL throwing into a bowl moved around the table, aimed by webcam | **9/10** throws landed in the bowl |
| **Autonomous Pick-and-Throw** | Single recurrent GRU (SFT → asymmetric recurrent PPO, simulated camera noise, 1.9 ms CPU) | **9/11 (82%)** end-to-end (8-in-a-row streak, 9/9 handoffs, 1/1 live mid-pickup nudge, 0 retries) |

## Repo Layout

| Path | Contents |
| --- | --- |
| `so101/` | Feetech STS3215 serial driver, teleop, read-only inspection tools, and real-arm safety rails (`session.py`) |
| `sim/` | MuJoCo Menagerie SO-101 model, fitted servo model (`servo_v2`), clearance screening, MJX/Warp GPU envs, and camera sensor models |
| `experiments/` | System ID, calibration, reaching, throwing, RL pick-and-throw (`rl_pickup/`), GPU training (`gpu/`), and paused multi-object work (`multi_obj/`) |
| `policies/` | Frozen checkpoints (reach, throw, pickup GRU, overhead & wrist vision nets) |
| `data/` | Tracked raw real-arm logs and frozen pre-registered forecasts |
| `plans/`, `notes/` | Project designs, model notes, and [the public write-up](notes/public_writeup_so101_sim2real.md) |
| `STRATEGY.md`, `LAB_NOTES.md`, `config.py` | Long-term thesis & roadmap, chronological experiment log, and shared settings |
