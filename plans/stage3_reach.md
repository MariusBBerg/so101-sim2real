# Stage 3: fast reaching, stock sim vs fitted sim

**DONE (2026-11-18).** Result in `LAB_NOTES.md` (Exp 9 REAL RESULT): (b) 16/20 vs (a) 1/20
at 1 cm. This file is kept as the design record; later changes are in the exp 9 change log.

Project plan (roadmap stage 3 in `STRATEGY.md`). Experiment details and results go in
`LAB_NOTES.md`; this file holds the design and open choices while the project runs.

**Scope.** Small on purpose: if it fails, there are few possible causes, so we learn which.
Risk: reaching may be too easy, so both sims transfer equally well. The 1 s time limit reduces
that risk. Equal transfer would mean "the servo model doesn't matter for THIS task", nothing more.

## Design

- **Task.** Gripper to a target point within **1 s**, then stay within ~1 cm. The time limit
  is what makes servo dynamics and the 74 ms delay matter (slow reaching is just IK).
- **Comparison (tests the thesis).** Same RL algorithm (PPO, stable-baselines3, gymnasium env),
  trained twice: (a) stock Menagerie actuators, (b) fitted servo (`sim/fitted_servo.py`,
  acceleration mode, 74 ms delay). Both evaluated on the real arm, ≥ 20 trials each.
- **Control.** 30 Hz joint-position goals (like teleop). Arm joints only; gripper fixed.
- **Real-arm success measure.** Forward kinematics of the real joint readings through the
  sim model. Tests control transfer, not perception; geometry/mapping errors are invisible.
- **Known model gaps to cover by randomization in training:** gravity holding sag (up to ~23
  counts at P=16), friction under load (~2x), base P=32 large-step error, exp-6 ringing.
  The fitted servo was measured on base and elbow only; assumed identical for all joints.

## Open choices

- ~~Success threshold, target distribution, trial protocol, predictions~~: pre-registered in
  LAB_NOTES exp 9 (2026-11-18). Env: `sim/reach_env.py`. Still open: Marius's own prediction.
- Finding before training: in the fitted sim, a non-learned IK oracle succeeds only 35–58%,
  mostly from holding error. So the 1 cm rule tests holding compensation more than the delay.
- 2026-11-18, after arm session (b): "fitted" becomes servo model v2 (exp 9 change log).
  Variant (a) stock may train now; (b) waits for `sim/servo_v2.py`. Open: v2 was only
  validated on steps from rest, not on 30 Hz goal streams (what a policy sends).
- Real eval script requirements: never command the gripper (hold its reading); check
  `REACH_GOAL_BOX` against calibrated ranges; run (a), (b), IK oracle, closed-loop reference.
- Which big project stage 3 leads toward (dog puzzle / industrial task / research question):
  decide before stage 4, since it determines which gaps to close next.

## Parallel work

(Merged into master as servo model v2, `1adf495`.) Branch `servo-model`: another model builds a servo
model that gets both motion and gravity holding right, and pre-registers predictions for new
step tests (150/300 counts, base + elbow) in `notes/servo_model_v2_predictions.json`. It
must not touch the hardware. Scoring needs a new real run (`STEP_AMPLITUDES = (150, 300)`).
