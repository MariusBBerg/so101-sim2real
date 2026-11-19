# Servo v2 on JAX and the GPU plant choice

## Backend recommendation

- Use **MuJoCo Warp via `mujoco.mjx` (`impl="warp"`)** for batched cup-throw training. Warp is optimized for scenes with many collision candidates and constraints, and PPO can use it without differentiating the plant. [MJX backends and feature table](https://mujoco.readthedocs.io/en/4.0.1/mjx.html#mjx-implementations)
- Both backends cover the sphere, capsule, box and convex mesh pairs in the stock arm, ball and cup, including `condim=6` with elliptic cones for sliding, torsional and rolling friction. [MJX feature table](https://mujoco.readthedocs.io/en/4.0.1/mjx.html#feature-parity), [Warp collider table](https://mujoco.readthedocs.io/en/4.0.1/mjwarp/index.html#pair-wise-colliders)
- Dynamic pairs use the higher-priority geom's `condim`, friction and solver parameters. Ties take the larger `condim` and elementwise maximum friction. In this model the cup (priority 2) governs ball-cup contact, and the jaws (priority 1) govern dynamic ball-jaw contact. Fine-cup explicit jaw pairs use their own `condim=3` and pair coefficients. [MuJoCo contact parameters](https://mujoco.readthedocs.io/en/4.0.1/modeling.html#contact-parameters)
- Both accelerator backends require a change from the CPU servo's PGS solver. Start the comparison with Newton and recheck holding friction, release time, ball spin and landing. Warp uses float32 and has different contact manifold sizes for some collider pairs. [MJX feature table](https://mujoco.readthedocs.io/en/4.0.1/mjx.html#feature-parity), [Warp numerical differences](https://mujoco.readthedocs.io/en/4.0.1/mjwarp/index.html#why-are-numerical-results-from-mjwarp-and-mujoco-different)
- Standalone Warp became an official release in MuJoCo 4.0.0. For the 4.0.1 stack, pin `mujoco==4.0.1` and `mujoco-mjx[warp]==4.0.1` for the JAX bridge, which uses CUDA. [MuJoCo changelog](https://mujoco.readthedocs.io/en/4.0.1/changelog.html), [MJX 4.0.1 package metadata](https://github.com/google-deepmind/mujoco/blob/4.0.1/mjx/pyproject.toml)
- Run the controller and MJX-JAX (`impl="jax"`) on the Mac CPU. For Warp use a Linux NVIDIA GPU on Modal with compatible CUDA wheels, for example `jax[cuda13]==0.12.1`. Check Warp's contact and constraint buffer usage on the fine cup before scaling the batch. [JAX installation](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu), [CUDA on Modal](https://modal.com/docs/guide/cuda), [Warp overflow detection](https://mujoco.readthedocs.io/en/4.0.1/mjwarp/index.html#overflow-detection)

## Controller integration

`make_config` reads the frozen `FITTED` values and converts acceleration to radians/s². At reset, call `reset(previous_goal_rad)`. Use live joint angles when there is no previous commanded goal. For each physics tick, pass the old state, goal, current position and velocity, and scalar or per-joint P gain to `torque`. Use the returned torque for this tick and carry the returned state to the next one.

```python
import jax

from sim import servo_v2_jax as servo

servo_config = servo.make_config(0.001)
batched_reset = jax.vmap(servo.reset)
batched_torque = jax.jit(jax.vmap(servo.torque, in_axes=(None, 0, 0, 0, 0, 0)))
state = batched_reset(previous_goals_rad)
state, drive = batched_torque(servo_config, state, goals_rad, qpos_rad, qvel_rad_s, p_gains)
```

The plant setup is the one in `ArmServos`, with unit-gain unbounded torque actuators, armature `dt × damping`, zero native damping, and the same joint-friction `solref` and `solimp`. The replay reuses that one-time host setup, then selects Newton for MJX. On each tick `update_pose` returns the bounds to write to the selected `dof_frictionloss` entries. Give it the gravity bias evaluated at the current pose with zero velocity, and the optional per-joint `friction_scale`. `mjx_gravity_bias` provides this calculation for MJX-JAX. The torque already includes viscous damping. The plant supplies signed gravity and solves the bounded dry-friction constraints.

The 1e-6 relative torque comparison uses float64 to match CPU `ArmServos`. Enable `JAX_ENABLE_X64=true` before starting Python if using the module outside the tests for a double-precision comparison. The module leaves JAX precision selection to the caller.

## Step replay results

The 4,096 random six-joint states produced a maximum relative torque difference of **2.37 × 10⁻¹³**. The closed-loop replay followed the existing continuous protocol for all 38 recordings, including the eight prospective 150- and 300-count base/elbow runs and the four frozen shoulder transfer runs. Each session starts from the logged pose and carries its own simulated state through gain changes and both edges of every step. The numbers compare all six joints at every 1 ms physics tick.

The CPU controller comparison uses independent instances of the same CPU MuJoCo plant with PGS. The MJX comparison runs the controller, gravity evaluation, and plant inside a JIT-compiled scan with Newton. A CPU Newton replay measures what changing the solver does on CPU. The MJX replay keeps all narrow-phase collision candidates and caps the solver input at the deepest 32 per contact dimension. The test checks that fewer than 32 per dimension are active on every tick. With the stock arm's zero margins, all active contacts reach the solver. Set `MJX_CONTACT_CAP = None` to also retain every inactive slot in the solver input. [MJX performance tuning](https://mujoco.readthedocs.io/en/4.0.1/mjx.html#performance-tuning)

| Dataset | JAX vs original controller, CPU PGS plant | MJX vs CPU PGS | MJX vs CPU Newton | CPU Newton vs CPU PGS |
| --- | ---: | ---: | ---: | ---: |
| Exp 1 | 5.24e-7 | 4.508 | 8.221 | 8.232 |
| Exp 2 | 8.18e-8 | 4.508 | 8.221 | 8.232 |
| Extended base | 1.88e-12 | 1.157 | 23.510 | 23.510 |
| Exp 7 elbow | 2.53e-10 | 1.200 | 26.182 | 26.182 |
| Prospective base | 3.33e-12 | 1.894 | 13.080 | 13.080 |
| Prospective elbow | 0.005547 | 1.087 | 23.425 | 23.425 |
| Shoulder transfer | 0.006685 | 1.338 | 28.948 | 28.948 |

Each entry is the maximum absolute difference in encoder counts. All CPU plant comparisons passed the one-count bound. The MJX columns are measurements with no trajectory threshold. Peak active contact count was 20 in a single dimension. Replaying Exp 1 with all 502 candidate slots gave the same three plant comparisons to the displayed precision. The shoulder replay reached the largest Newton differences with zero active geom contacts on any of the three plants. Joint friction and limits are part of the plant comparison even in the absence of geom contacts.

## Contact findings for the cup

Both cup variants converted successfully with MJX-JAX and Newton on the Mac. The default fine cup produced **19,678 statically allocated candidate contact slots**, including 11,828 of dimension 3, from a scene with 1,518 geoms and 2,930 explicit pairs. The coarse ball-only cup produced **783 slots** from 203 geoms and zero explicit pairs. MJX warned about lip mesh faces with more than 20 coplanar vertices in both variants, which it flags for collision accuracy and performance.

At one CPU-seated pose in the coarse cup, collision detection in MJX and CPU MuJoCo found the same two ball-wall contacts on the capsule rings, with `condim=6` and the same five effective coefficients `[0.35, 0.35, 0.001, 0.00005, 0.00005]`. The penetration depths differed by at most 0.076 µm. The probe compared one pose. Ball seating dynamics, lip release and landing on the accelerator backends remain unverified.

In the throw scene, different contact points or normals at the segmented lip can change the rolling and torsional impulses even with identical effective coefficients. The fine cup also includes cup-to-table contact, where Warp's plane–mesh collider can emit four points versus MuJoCo's three, and explicit mesh jaw-to-cup pairs with their own parameters. The coarse cup still has lip meshes and uses sphere and capsule proxies for its floor and wall. [Warp collider table](https://mujoco.readthedocs.io/en/4.0.1/mjwarp/index.html#pair-wise-colliders), [Warp contact-count differences](https://mujoco.readthedocs.io/en/4.0.1/mjwarp/index.html#memory)

## Install and run

Python 3.12.13, Apple silicon, existing `.venv`. These pins include all nine packages added and keep the existing MuJoCo, NumPy and SciPy versions.

```sh
uv pip install --python .venv/bin/python \
  mujoco==4.0.1 mujoco-core==4.0.1 numpy==2.2.6 scipy==1.18.1 \
  jax==0.12.1 jaxlib==0.12.1 mujoco-mjx==4.0.1 \
  absl-py==2.5.1 etils==1.15.0 ml-dtypes==0.7.0 opt-einsum==3.4.0 \
  trimesh==5.2.1 zipp==4.1.2

JAX_PLATFORMS=cpu .venv/bin/python -m pytest -qs tests/test_servo_v2_jax.py
```

To run the shorter controller checks and MJX gravity check, add pytest's `-k 'not closed_loop_mjx_report'` selection. The full report takes several minutes on CPU. Tests enable JAX float64 within the module. The JAX tests skip without JAX and the MJX cases additionally require `mujoco-mjx`.

## Stage A: the reach env on MJX (Claude session, 2026-11-19)

This section was added by the stage-A session. Results and pre-registration are in LAB_NOTES ("GPU port stage A").

- `sim/reach_env_mjx.py` is `ReachEnv` fitted_delta on MJX, written as a single env and batched with `jax.vmap`.
  It differs from the CPU env as follows:
  - Newton solver.
  - Only the self-contacts this task has: shoulder vs lower arm, wrist, gripper and jaw (52 pairs), with `max_contact_points` 8.
  - The table check is geometric.
  - Gravity load is computed from kinematics instead of `mjx.rne`, which exists only for impl="jax".
- What was needed for Warp:
  - `make_data(MjModel, impl="warp", naconmax=64 x envs, njmax=128)`.
  - The reset merge must skip Warp's shared contact and constraint buffers, which have no world dimension.
  - Per-env `dof_frictionloss` through `model.replace` inside `vmap` works.
- MJX-JAX 4.0.1 crashes with an elliptic cone and zero possible contacts (float index array in `solver._update_constraint`).
  Contacts made MJX-JAX slow on the Mac: 602 candidate pairs gave ~1 env step/s, and 52 pairs gave 8. Most of the cost is constraint rows, not collision.
  The solver cap helps (6.3 to 1.0 ms per tick).
- Modal: `gpu="L4"` alone queued for more than 20 min. The fallback list `["T4", "L4", "A10G"]` started at once on a T4.
  The image uses `jax[cuda12]==0.12.1`, `mujoco-mjx[warp]==4.0.1` and warp-lang 1.18.0. The driver supports CUDA 13.3.

## Stage B1: the throw env (cup, coarse) on MJX (Claude session, 2026-11-19)

Results and pre-registration are in LAB_NOTES ("GPU port stage B1"). No throw policy was trained.

- `sim/throw_env_mjx.py` is `ThrowEnv(seat="cup", randomize=True, cup_collision="coarse")` on MJX, as one env batched with `vmap`.
  - Seated states come from the CPU (`cpu_constants`).
  - The physics keeps only ball vs jaws/cup and the shoulder self-contacts (222 candidate pairs, max 12 per condim).
  - Ball contacts and the mount distance are geometric and exact: closed form for primitives, convex hulls for meshes.
    They match the CPU on 98k ticks.
- Harness: `experiments/gpu/throw_search.py` (CPU search, `notes/gpu_throw_episodes.json`), `throw_equivalence.py` (yardstick, reference, geometry, MJX replay, score), `throw_gpu.py` (benchmark, profile), `modal_throw.py`.
  The modal CLI's Python has no JAX, so first run `.venv/bin/python -m experiments.gpu.throw_gpu constants`.
- Warp needs `naconmax` ≥ the broadphase candidate pairs × envs. 32/env overflowed silently in the outcomes; now 256/env.
  Turn off `opt._impl.warn_overflow`: the printf halves the speed.
- Speed (T4): 3.6k env steps/s at 1,024 envs. The bookkeeping costs 6× the physics. Next optimisation: the clearance points (73k) and hull triangles (13k).
- CPU Newton with this model is not a useful reference: most episodes end "recaught".
