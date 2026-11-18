# SO-101 follower kinematic calibration

**Run once (2026-11-18), passed its checks** (`LAB_NOTES.md`; mapping in
`data/kinematic_calibration/mapping.json`, used via `sim/kinematic_mapping.py`). Opt-in: exp 9
still used the old mapping. Rerun after any reassembly of the arm.

This procedure estimates six encoder signs and six angular zero corrections. It uses a fixed-jaw point you can physically touch, then measures the moving jaw against the fixed jaw. Exp 9’s virtual `gripperframe` is about 22 mm from the fixed-jaw contact point. The fitter uses their individual MJCF coordinates.

## Operator card • target 12 minutes, budget 15

Use the [A4 sheet](kinematic_calibration_sheet.svg), an existing metric ruler, scissors, tape, and a small rigid rectangular box or hardback book with a square vertical corner. A second book can support the ruler. Leave the base clamped in its usual position. The timing is a design estimate; a physical session has yet to be timed.

1. **Print and register the sheet, 3 min.** Print landscape at 100% / actual size. Measure both 100 mm bars; each should be within 0.5 mm. Trim the dashed vertical line. Look from behind the base toward the work area. Forward is model +X, left is +Y. Butt the trimmed edge against the **two forward toes of the stationary printed base plate**, one on either side of the pan axis. A straightedge touching both toes transfers their common tangent if the paper cannot sit flush. Centre the dashed longitudinal line between the widest left and right sides of the printed base. Use a ruler to check equal lateral distances, nominally 55.46 mm each, and sight down the symmetry line for yaw. Tape the paper in place. Use the printed plate itself as the datum; clamps, electronics and rotating shoulder parts have different outlines.
2. **Measure target height and start logging, 1 min.** Measure the box top above the underside of the stationary printed base. Use 40–60 mm, preferably 50 mm. On a common support surface this is simply the height of the box on the sheet. Subtract the height of any spacer under the base. Check the box's top corner is vertically over its bottom corner with the ruler. Support the arm by hand, release other bus sessions, and start the logger with all six torques already OFF. It checks that state and issues only read-register requests. At each prompt, Enter gives four seconds to get both hands back on the arm. The sound or movement of the robot is never required as feedback.
3. **Make 12 corner touches, about 5 min.** At A through F, align the bottom corner of the box to the centre of the cross. Touch the same upper corner with the **centre of the rounded, furthest nose of the fixed finger**. Identify the fixed finger by gently opening the jaw. Leave the moving finger clear. Orient the box so the arm can approach from open space; the box can rotate about that same corner. Keep contact light. Record twice before moving the box. For touch 1 aim the roll shaft diagonally down about 45–50°, with the jaw rolled to one side. For touch 2 aim it down about 70°, with the jaw rolled toward the opposite side. Aim for roughly a quarter-turn difference in roll and a visibly different elbow bend. These are posture guides, not measured input angles. A stable touch triggers seven brief six-joint reads. The logger repeats the prompt if any joint spans more than six counts.
4. **Measure four jaw vectors, about 3 min.** Use the same fixed nose and the centre of the rounded distal nose of the moving finger. Present a ruler face where both are easy to see and support it against a book or the table edge. Put the noses on two tick marks on the **same face and same line**. Their absolute location is free. Use gravity/book edge for vertical and the sheet axes for horizontal. Move and roll the entire hand as needed. J1 puts the moving nose **25 mm above** the fixed nose. J2 puts it **60 mm left** (+Y). J3 puts it **45 mm forward** (+X). J4 puts it **40 mm right** (−Y). For example, use the 10 and 70 mm ticks for J2. Either tick can be near the ruler edge. The arrows always run from fixed nose to moving nose. No assumed hard-stop angle enters the calibration.
5. **Finish and fit, about 1 min.** Data save after each accepted observation. If interrupted, rerun the logger with the same base, sheet and box placement. The offline fit prints all six signs, offsets, individual residuals and checks. Allow the remaining two minutes for repositioning or a repeated capture.

Run from the Robotics checkout. The first command is for the operator at the follower. The other commands use files only.

```sh
.venv/bin/python -m experiments.log_kinematic_calibration
.venv/bin/python -m experiments.fit_kinematic_calibration
.venv/bin/python -m experiments.simulate_kinematic_calibration
```

### Layout and preassigned split

For ruler layout without a printer, mark the following millimetre coordinates. Measure forward distance from the common tangent to the front toes and signed lateral distance from the plate centreline. Mark at the cross centre, then transfer the point vertically with the box corner.

| Mark | Forward, mm | Left, mm | Use of both postures |
| --- | ---: | ---: | --- |
| A | 120 | −66 | Fit |
| B | 135 | +55 | Fit |
| C | 176 | −27 | Fit |
| D | 190 | +52 | Fit |
| E | 143 | −20 | Held out |
| F | 166 | +78 | Held out |

J1, J2 and J3 are fit observations. J4 is held out. E, F and J4 are excluded from sign selection, initialization and offset estimation. The real-session split is fixed before acquisition. The acceptance checks use these held-out rows once. A redesign after inspecting their errors needs fresh check marks.

## Frames, observability and uncertainty

In the current MJCF the transformed `base_so101_v2` visual mesh gives front tangent x = +64.635 mm, width extrema y = ±55.4625 mm and sole z = −2.400 mm. A mark at (u, v) therefore has model position (64.635 + u, v, −2.400 + measured height) in mm. The rounded mesh noses are approximated at (−8.8, −0.218, −104.425) mm in body `gripper`, and (−10.2, −82.0, +18.9) mm in `moving_jaw_so101_v1`. Roll the finger to identify the distal nose rather than selecting a different pad edge for each pose. Worn or modified fingers, a different base print, loose mounting or a visibly tilted base invalidate the assumed landmarks.

The mapping is `q = wrap(sign × (raw − midpoint) × 2π/4096 + offset)` in MJCF joint order, with a fixed encoder scale. Signs 1–5 are enumerated. For each sign choice, bounded nonlinear least squares uses MuJoCo point Jacobians to fit all offsets on the 11 fit rows. For motor 6 the signed count change between the 25 and 60 mm apertures checks the opening direction; separation increases on the model's physical branch for these apertures. The solver searches ±65° of midpoint correction for motors 1–5 and ±140° for motor 6. These are installation assumptions. A solution at a bound fails the quality check.

- Lateral spread constrains pan. Changes in reach and two shaft pitches at each mark distinguish the shoulder, elbow and wrist-pitch columns of the endpoint Jacobian. Repeating nearly identical postures can lose that distinction.
- The fixed nose lies about 8.8 mm from the roll axis. Position-only touches have little leverage on roll and exactly zero leverage on motor 6. The three directed jaw vectors provide longer roll lever arms; their lengths constrain the jaw angle independently of arm placement. Using distances alone would discard the directional information needed for roll.
- At the nominal 50 mm layout, the eight fit touches have Jacobian singular values **990, 539, 231, 65, 19, 0 mm/rad**. Adding the three fitted vectors gives **991, 544, 231, 143, 81, 66 mm/rad**, rank six. This is a local observability check under the fixed geometry. The fitter reports the spectrum at the actual recorded poses and the RMS of the next best enumerated sign choice.
- An unknown yaw of the entire reference frame about the pan axis trades directly against pan zero. Independent registration of the base breaks that ambiguity. A rigid shift/height error, inaccurate link lengths, a mislocated finger nose, gear backlash, or gravity-dependent flex can bias the offsets. This dataset cannot independently calibrate arbitrary link geometry, tool-frame errors and six encoder offsets. The ruler does not establish a true mechanical hard-stop angle. Even a good check on the fixed nose does not directly survey the virtual Exp 9 site.

The fit writes `data/kinematic_calibration/mapping.json` only if the smallest singular value exceeds 10 mm/rad, the sign runner-up costs more than 2 mm extra vector RMS, all offsets are interior, held-out touch RMS is at most 5 mm and J4 vector error is at most 6 mm. RMS here is Euclidean distance per observation. The report includes each mark error; a consistent one-sided residual deserves inspection even when those checks pass. The logger keeps all seven raw snapshots as well as circular medians in `session.json`. Archive a session and mapping together before a new acquisition. Recheck after remounting a horn, changing servo homing offsets or changing the physical base or jaws.

## Offline recovery experiment

Twenty-four seeded synthetic sessions used the same marks, split, read/median path, fit and opt-in mapping as the operator workflow. Numerical IK generated both postures per mark and the prescribed tip vectors, keeping joints at least 4° inside the MJCF ranges. Each session varied the box height over 40–60 mm and varied operator pitch/roll. Known offsets in joint order were **+3, −5, +7, +10, −14, +58°**. Signs alternated by session between **+, −, +, −, −, +** and the reverse of all six.

Noise included a common sheet yaw (0.5° SD), 0.8 mm common translation per axis, repeated-mark errors (0.6 mm horizontal, 0.3 mm vertical), 1 mm independent touch errors per axis and 0.4 mm body-fixed landmark errors per axis. Ruler directions had 1.5° rotation-vector component noise and 0.8 mm separation noise. Encoders had a one-count setting error per observation plus 0.45-count noise per burst sample, then integer rounding and wrap at 4096. These are assumed acquisition errors, not measurements from this operator.

| Offset recovery, degrees | Pan | Lift | Elbow | Wrist flex | Roll | Gripper |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RMS error across sessions | 0.42 | 0.63 | 0.76 | 0.87 | 1.25 | 0.43 |
| 95th percentile absolute error | 0.71 | 1.07 | 1.38 | 1.42 | 2.23 | 0.82 |

All six signs were recovered in **24/24** sessions and all 24 passed the stated checks. Median held-out touch RMS was **2.38 mm**, with a 95th percentile of **2.85 mm**. The held-out jaw vector error was **1.69 / 2.76 mm** (median / 95th percentile). The median fit RMS and runner-up sign RMS were **1.85** and **26.71 mm**. As a separate synthetic transfer check, 32 fresh joint configurations per session gave median **1.65 mm** RMS error at `gripperframe`, with a 95th percentile across sessions of **2.84 mm**. The simulator and estimator share nominal link geometry. Real-world accuracy and operator time remain unmeasured.

## What a mapping change would affect in Exp 9

The opt-in entry point is `sim.kinematic_mapping.calibrated_angles(counts, mapping)`. Omitting the second argument loads the real-session mapping file. It returns radians in motor order, accepts string/integer motor IDs or an ordered six-count vector, and applies no joint-range clipping. Existing callers continue to use their current conversion.

A different mapping changes the joint coordinates reconstructed from raw logs, the physical interpretation of the ready pose and goal box, FK tip distances, threshold crossings, dwell success, clearance and table estimates. A sign change also affects velocity signs and the direction of a Jacobian-based correction. Sending model-angle targets would require the corresponding inverse at that boundary. Model-space targets and scores from simulations already expressed in radians have the same numerical values; their correspondence to the physical arm may change. The moving jaw angle has no direct derivative at the fixed-body `gripperframe`, but does affect opening geometry and clearance. A revised mapping also affects pose-derived gravity and inertia in old servo replays. Preserve raw counts, target definitions and the mapping version with any comparison. This calibration study makes no change to Exp 9.
