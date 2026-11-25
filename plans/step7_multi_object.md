# Step 7: generalist multi-object pick → weigh → throw

Started 2026-11-24. Status: **CLOSED 2026-11-25 (paused by the user after real trial 1)**: see LAB_NOTES "Step 7 CLOSED"
for what works and the limits it ran into.
Pre-registrations: `LAB_NOTES.md` (Step 7 entries at the top).

## Goal

The Step 6 loop (pick a loose ball, throw it into a bowl) for **any chunky desk object** (~25–45 mm, 5–55 g):
find it with the overhead C920, pick it up with one sim-trained GRU, weigh it mid-air (heft), and throw it into the
bowl with the frozen v7a throw, aimed for that object's mass and size.

## Phase 1 (done, committed before this plan existed; no LAB_NOTES entries were written for it)

| Piece | File | Evidence | Caveat |
| --- | --- | --- | --- |
| Multi-object pickup MJX (4 primitives, drops, empty starts, 40-step hold) | `sim/multi_object_mjx.py` | tests; Modal bench 11.8k steps/s, 0 overflows (`outputs/multi_obj/warp_bench.json`) | actor inputs = the Step 6 sensor model, fitted to wrist.pt + c920.pt on a **ball** |
| Class-agnostic wrist net | `policies/multi_object_vision/wrist_obj.pt` | real Step 6 frames: seated-lift 35 % (v2 26 %), 1/27 empty FP | still weak in the lift; objects lower than the 22 mm lip are hidden |
| Heft estimator | `sim/heft_estimator.py`, `data/multi_obj_heft/20261124_152616/` | slope ≈ 1.00 over 5–28.5 g, scatter ±0.4 g **after a ~14 g offset fitted on the items' true weights** | the **empty cup read 4.7 g**: an empty-cup tare leaves every item ~+9 g heavy (n = 1 empty) |
| Multi-object throw MJX | `sim/multi_object_throw_mjx.py` | Step 4 parity test | built for a future object-aware throw policy; none trained |

## Phase 2 design

1. **C920 object locator: empty-desk background difference** (`sim/table_locator.py`,
   check: `experiments/multi_obj/c920_bgdiff_check.py`, read-only).
   - Reference = median of a few C920 frames with the arm at the start pose and the pickup zone empty.
   - Foreground = colour distance in Lab after a global gain match (auto-exposure shifts), shadow pixels
     (darker, same chroma) removed, restricted to the pickup-zone mask. Largest blob → centroid → table cm through a
     homography fitted from a flat marker on known cm positions → parallax correction with the nominal C920 position
     (59, 0, 50) cm and an assumed centroid height of half the blob diameter (chunky objects: height ≈ width; checked by the camera check).
   - Why not a learned C920 net: background difference has no sim-to-real gap for colour or shape. Its weakness:
     **the moving arm is foreground too.** So during the pickup it reports a fix only when a blob of the start size
     is near the last fix and does not touch the arm; otherwise it repeats the last fix with a low p — what the sim's
     C920 model does when the cup occludes the ball (in distribution for the policy).
   - The bowl stays with frozen `head_v4.pt`.
2. **Multi-object RL pickup** (`experiments/multi_obj/modal_ppo_multi.py`, eval `experiments/multi_obj/multi_eval.py`,
   settings `config.MULTI_OBJ_PPO`). Validation compare of the two warm starts → one ~45 min A10G run (900 × 1024 × 32
   steps) → best checkpoint on validation seed 3900 → **held-out gate on 4900, run once**.
   Note: seed 4900 was used once for Step 6's ball-only gate; nothing in Step 7 was chosen on it, and this env's draws
   differ, so it stays a clean held-out set for this question.
3. **Real runner** (`experiments/multi_obj/real_multi_pick_and_throw.py`): session tare (empty cup + the 28.5 g ball),
   C920 reference, then per trial: locate → pick (wrist_obj.pt + C920 locator → the GRU, handoff = learned trigger OR
   SeatedRule) → heft → throw solve → frozen v7a throw.
   - **Throw solve:** v7a stays frozen. For the measured mass and size, the multi-object throw sim rolls v7a at every
     planned target; the chosen target is the one whose simulated object landing is closest to the simulated **ball**
     landing at the ball's own target for that bowl (`policy_target_cm`). A relative correction: the sim's absolute
     bias (ball calibrated on the real arm) cancels. Shape is not measured, so all 4 shapes are solved and the median
     taken; the spread is logged as the shape uncertainty.

## Open choices (user)

- Heft tare: the runner logs both an empty-cup tare (occupancy) and a known-mass ball tare (mass for the throw).
  Which one the throw should trust is decided by the data, not here.
- Real protocol (number of trials, objects, GO rule) — to pre-register after the sim gate.
