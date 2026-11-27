# Step 6: SFT → asymmetric recurrent PPO pickup (one GRU replaces 5c-A's fusion + expert + IK + run8)

**Status: DONE (2026-11-23; hardened 2026-11-25).** Details and every deviation in LAB_NOTES (Step 6 entries).
- **Initial close (2026-11-23, `ppo_run2.npz` + `wrist.pt` v2):**
  - Sim, held-out seed 4900 (run once): PPO vs 5c-A on the same draws, frames and nudges: clean 100 vs 78 %, harsh 94 vs 80 %, 4 cm nudge 98 vs 48 % (paired: 50 PPO-only wins vs 3 5c-A-only), median 74–76 vs 82–130 steps, 1.9 ms CPU. All pre-registered rules passed.
  - Real arm (pre-registered OR-trigger test, sessions 6 + 7): pickup 10 / 10, handoff 10 / 10, **end-to-end 8 / 10** (both misses short throws), 0 false handoffs, ~2.5 s pickups → GO.
- **Hardening pass (2026-11-25, `ppo_run3.npz` + `wrist_v4.pt` + `THROW_BOWL_AIM_TABLE_RIM`, commit `bd9cc36`):**
  - Directly addressed lessons 1 & 2 below: trained HDR auto-exposure wrist net `wrist_v4.pt` (bright-wall seated-lift 26 % → 50 %, 0/25 empty lift FPs), spent PPO Run 3 with 40-step continuous calm level hold (`hold_still_coef = 0.25`, `drop_p = 0.15`, `zone_angle_deg = 42°`, lift-blindness sensor model), and switched to rim-centered throw aim + 0.25 s post-freeze settle pause.
  - Held-out seed 4900 paired pixel gate (`wrist_v4.pt`, fine cup, 40-step hold, `n=160`): **`ppo_run3.npz` 153 / 160 (95.6 %, 0 spills)** vs `ppo_run2.npz` 145 / 160 (90.6 %, 8 spills).
  - Real arm (`data/pickup_step6_real/20261125_200352/`): **9 / 10 pickups, 9 / 9 handoffs, 8 / 9 throws, 8 / 10 main + 1 / 1 nudge = 9 / 11 (82 %) E2E** (8-in-a-row streak T02–T09, 0 retries needed, 0 `wrist_v4.pt` false positives; wide angles up to `+40.7°`). All frozen originals (`wrist.pt`, `ppo_run2.npz`, `sft.npz`, `c920.pt`, `head_v4.pt`, `plan.json`) remain untouched.
- **Budget:** 3 of 3 PPO runs used (`ppo_run3.npz` selected from it 60).
- **Lessons (verified in the 2026-11-25 hardening pass):**
  1. **Auto-exposure:** the remaining real failures sat in front of bright walls / a white page (failure frames median
     gray 132 vs 106 in successes). The webcam turns its exposure down, the ball goes grey; a fixed-exposure render
     does not show this (wrist v3 failed for this reason, untested hypothesis). Model the exposure, or lock it.
  2. **Post-success hold:** MJX episodes ended on the 10th held step, so the policy never learned to keep holding;
     with a slow handoff trigger the real arm reached that untrained zone and dumped held balls (sim: 35 / 63 lost
     within 240 steps). Train past the success (longer hold, or until the handoff signal).
  3. **The real jaw lags its goal by ~10–15 steps;** any rule on the jaw must read the measured position.
  4. **Learned done heads are weak on real frames;** the measured-jaw + commanded-tilt + wrist rule made 5 of 11 real
     handoffs where the learned head stayed below 0.5.
  5. **Sim checks must score like the real runner** (end on the handoff trigger, judge then), and eval / parity envs
     must not inherit training perturbations (nudges bit twice).

Active project plan (started 2026-11-23 from `94f786c`, agreed with the user). Results go in `LAB_NOTES.md`; code in
`experiments/rl_pickup/` (run with `python -m experiments.rl_pickup.<script>`), library code in `sim/sensor_model.py`
and `sim/pickup_rl.py`. Builds on `plans/step5_pickup.md` (5b teacher, 5c-A factorized pipeline, 5c-B DAgger student).

## Goal

One recurrent policy (GRU) that, on the real arm, takes the frozen perception outputs + proprio and picks up the ball
from v7_start, replacing `PickupPerceptionFusion` + `PickupExpert` + the 718-pose IK lookup + `run8_final.pkl`. It must
beat 5c-A in a paired sim comparison (clean non-inferior, nudge recovery better) and stay < 5 ms on the CPU.

**Why this and not more DAgger:** 5c-B showed `PickupExpert`'s labels are discontinuous off its own path
(`SEGMENT_TOL`), so imitation caps out (r3: 72 % clean, 25 % nudge on 2900). PPO optimizes the outcome directly,
including recovery after a shove, which no labeller has to get right. SFT only gives PPO a start that already
reaches the ball (5b's from-scratch approach runs fell into hover traps).

**Frozen, untouched:** `policies/pickup_vision/wrist.pt`, `policies/pickup_vision/c920.pt`, `sim/pickup_vision.py`,
`experiments/pickup/real_5ca_pick_and_throw.py` (5c-A at `135cece`), `policies/pickup_e2e/student.pt` (5c-B).

## Architecture

- **Actor (real-arm legal):** 42 inputs → MLP 128 → GRU 128 → 6 goal deltas (linear, clipped to ±1 only when executed: the expert's
  labels sit at ±1 on 17.5 % of entries, which a tanh head fits only by saturating) + done logit.
  - `wrist.pt` output: `rel_cup_xyz` (m, /0.10) + `p_vis` (4).
  - `c920.pt` output: `c920_input` as 5c-B (`ball_xy_norm`, `p`, `fresh`, `age`) (5).
  - Proprio from encoders (no sag knowledge) (33): `enc` (6), `qvel·0.1` (6), `(goal−2048)/1000` (6), cup seat point
    in the ruler frame (3, m), cup rotation columns `cr[:,0]`, `cr[:,2]` (6), `q_goal − enc` (6). No previous action
    (5c-B copycat).
  - Weights live in one `.npz`; the same math in torch (SFT), numpy (CPU eval, real arm) and JAX (PPO), with a parity
    test. Trade-off: three implementations of one GRU vs. a cross-framework dependency; the GRU is ~20 lines.
- **Critic (sim only, asymmetric):** the actor inputs + privileged state (true ball xyz / vel, ball in the cup frame,
  hidden lift sag, frictions, torque scale, in_cup, tilt, cup height, the sensor model's hidden state).
- **Simulated sensors** (`sim/sensor_model.py`): replace rendering + `wrist.pt` + `c920.pt` in training. Structure
  and calibration in the LAB_NOTES pre-registration (2026-11-23, Step 6). Per-episode severity mixture
  clean 30 % / moderate 40 % / harsh 30 % (user, so clean accuracy isn't sacrificed to harsh training).

## Sequence (each step gates the next)

0. **Sensor calibration (light ceremony, a measurement):** `experiments/rl_pickup/sensor_calib_data.py` (rendered
   expert episodes from v7_start, wrist.pt on clean + harsh frames, c920.pt on clean + augmented frames, truth) →
   `experiments/rl_pickup/fit_sensor.py` → constants in `sim/sensor_model.py`. Real traces set the moderate / harsh
   widening (dropouts, spikes, seated bias, glare phantoms).
1. **Stage 1 — SFT.** ~2,000 privileged `PickupExpert` episodes from v7_start (CPU fine cup, no rendering), the
   actor sees simulated sensors. Loss averaged per episode, stalled tails capped. Then **Gate 1** (one-sided
   sensor → pixel) + the MJX-coarse vs CPU-fine parity check + the real-trace replay (descriptive).
2. **Stage 2 — recurrent asymmetric PPO on MJX (Modal A10G, profile `wynzi2`).** Warm start from SFT; first a
   critic-only warm-up on SFT rollouts (actor frozen), a decaying KL anchor to SFT, and a short local smoke test that
   does not count as a run. v7_start + jitter, mid-episode nudges (3–6 cm, any direction), sensor severity mixture,
   full dynamics / sag randomization. A small supervised BCE loss on the done logit stays on during PPO (privileged
   done label), so the handoff head doesn't drift. Neon audit of env + reward before the first GPU run. **Budget: 3 PPO runs**,
   then re-decide with the user.
3. **Gate 1b:** sensor vs pixel on the PPO checkpoint (seed 3900), same rule as Gate 1.
4. **Final paired gate** (fresh seed 4900, never used before): 5c-A and the PPO policy, both from v7_start, same
   draws, same geometric nudge trigger, fine cup, rendered pixels through the frozen `wrist.pt` + `c920.pt`.
   Needs a new harness: `eval_5ca_sim.py` starts at P2 (`make_job_data`'s `start`) and nudges on the expert's
   `descend` stage, so it is not comparable as is.
5. Real arm (user's call, after 4).

## Open

- Stage 2 reward: start from 5b's env reward (progress, lift, success, knock-away) on full v7_start episodes; to be
  pre-registered and Neon-audited before run 1.
- 5c-A's real runner starts each attempt at P2, not v7_start; the sim comparison uses v7_start for both.
