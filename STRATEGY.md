# Strategy

Living document. Started 2026-11-18. Update it when evidence or opinions change,
and log the change in the decision log at the bottom.

## 1. Who I am and what I want

- 4th-year CS student at NTNU, graduating 2028. Part-time at Ardoq (Team AI).
- RL and deep learning from coursework; no hardware experience before the SO-101.
- Long-term: found a Physical AI company, or join an early team in Norway.
  Either way, build deep, real skills.
- **TODO (me):** What does success look like by summer 2027? By graduation 2028?
- **TODO (me):** Hours per week I can realistically spend.

## 2. Core thesis

> Most robot training should happen in simulation. Scaling sim is the path to
> general-purpose ("AGI-level") robotics.

Reasoning behind it:
- RL post-training is what drove the recent leaps in LLMs. RL needs huge numbers of
  rollouts, and only simulation makes rollouts cheap, parallel, safe and resettable.
- Collecting human demonstrations scales linearly with human time. It will not scale.

Clarification still needed: **hand-built physics sim** (MuJoCo/Isaac) vs **learned
world models** (trained on video). The scalable version of the thesis is probably
*automatic* real-to-sim (scan a scene → simulation) or learned world models, not
hand-modeling each scene. **TODO (me):** which is my actual bet?

## 3. Strongest arguments against (keep these honest)

1. **Task diversity, not samples, is the bottleneck.** Every sim task needs assets,
   physics parameters and a reward, written by someone. That scales with human effort,
   like demos.
2. **Physics fidelity.** Contact, friction, deformables and servo behaviour (backlash,
   deadband, firmware PID) are approximated. Small errors grow during contact.
3. **Reward design.** RL exploits flawed rewards (seen in `goated`: "remove reward
   hacking pull bonus").
4. **Large-scale imitation (e.g. Physical Intelligence's π models) currently produces
   much of the impressive manipulation.** That may or may not hold.
5. "A perfect 1:1 sim would work" is true by definition. Whether it is *buildable* and
   *scalable* is the real question.

## 4. Making the thesis testable

"The sim isn't good enough yet" must not explain away every failure. So:

- Define sim fidelity as a number: **sim-vs-real trajectory error** for identical
  joint commands.
- Before each transfer experiment, write down the prediction:
  *"If trajectory error < ε, a policy trained only in sim reaches ≥ X% on the real
  arm on task T, using ≤ N minutes of real data."*
- If fidelity is high and transfer still fails, fidelity was not the bottleneck.
  Record that, and update this document.
- **TODO (me):** What result would make me abandon or seriously change the thesis?

## 5. Working principles

- **Measure before believing.** No claim without a number from the real arm.
- **First principles, small code.** I should understand every line I rely on.
- **`goated` is unverified.** It was mostly written by weaker LLMs. It is a lookup
  only: port a piece only after reviewing it critically.
- Trusted external inputs: the MuJoCo Menagerie SO-101 model, LeRobot.
- Prediction first: write the hypothesis and the expected result *before* running.
  Afterwards, write what happened and why.
- Settings live in config variables, not CLI arguments.

## 6. Roadmap

Each stage has an exit criterion. Don't move on until it is met.

**Status (2026-11-18):** stage 0 partly (custom teleop works; stock LeRobot and camera not
done). Stage 1 done (base + elbow, `LAB_NOTES.md` exp 1–8). Stage 2 deliberately cut short:
the servo model is good enough to try stage 3, and only a transfer test shows which
remaining gaps matter. **Current: stage 3**, see §6a.

| # | Stage | Exit criterion |
| --- | --- | --- |
| 0 | **Plumbing.** Teleop works; stock LeRobot teleop/record works (or I know why not). Camera mounted. | Can record a synchronized log of joints and images. |
| 1 | **One-joint system ID.** Step commands to one joint on the real arm and in MuJoCo; compare. | Plot of real vs sim; trajectory error measured before and after fitting parameters. |
| 2 | **Full-arm system ID.** All joints, including gravity load and the gripper. | Sim-vs-real error per joint, written down as ε. |
| 3 | **Zero-shot sim-to-real, trivial task** (reach a point, push a block). Train in sim only. | Real success rate over ≥ 20 trials, compared with the prediction from §4. |
| 4 | **Gap attribution.** Change one factor at a time (visuals, latency, friction, calibration). | Know which factor costs the most success. |
| 5 | **Harder task.** Contact-rich (e.g. the dog puzzle), with RL in sim. Optionally automatic real-to-sim. | TBD after stage 4. |

## 6a. Stage 3 plan: fast reaching, stock sim vs fitted sim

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
- **Pre-register before training:** success threshold, trial protocol, target distribution,
  and predicted success for (a) and (b).

## Parallel work

Branch `servo-model` in worktree `../Robotics-servo-model`: another model builds a servo
model that gets both motion and gravity holding right, and pre-registers predictions for new
step tests (150/300 counts, base + elbow) in `notes/servo_model_v2_predictions.json`. It
must not touch the hardware. Scoring needs a new real run (`STEP_AMPLITUDES = (150, 300)`).

## 7. Open questions

- Camera setup: C920, USB camera, wrist mount (the first print broke)?
- Does stock `lerobot-teleoperate` work, or does the leader's voltage alert break it?
- Task T and threshold ε for stage 3.
- Hand-built sim vs learned world model (§2).

## 8. Decision log

| Date | Decision | Why |
| --- | --- | --- |
| 2026-11-18 | Start a fresh repo; carry over only teleop + calibrations from `goated`. | `goated` code is unverified; I want code I understand. |
| 2026-11-18 | Thesis: sim-first. Real data used mainly to *measure* the sim (system ID, evaluation). | See §2–§4. |
| 2026-11-18 | First experiment: one-joint system ID. | Smallest possible measurement of the sim-to-real gap. |
| 2026-11-18 | Keep the old servo model (acceleration mode) in the sim; cascade rejected (exp 8). | Best on motion; holding gap documented. |
| 2026-11-18 | Stop model iteration; move to stage 3 (stock vs fitted sim, fast reaching). | Held-out data already steered choices; only a transfer test shows which gaps matter. |
| 2026-11-18 | Servo model v2 delegated to a parallel worktree, offline only. | Keeps data collection separate from model building (clean test). |
