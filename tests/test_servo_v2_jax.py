"""Offline controller parity and MJX plant comparison on the recorded step protocols."""

import mujoco
import numpy as np
import pytest

import config
from experiments.predict_servo_model_v2 import BACK, GAIN_SETTLE, HOLD, UP
from experiments.servo_model_v2_steps import read_run
from experiments.servo_v2_mujoco import FOLDERS
from sim.arm import COUNTS_TO_RAD, JOINT_NAMES, MODEL_PATH, counts_to_sim_angles
from sim.servo_model_v2 import DT
from sim.servo_v2 import ArmServos

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from sim import servo_v2_jax as servo

CONFIG = servo.make_config(DT)
PGS = mujoco.mjtSolver.mjSOL_PGS
NEWTON = mujoco.mjtSolver.mjSOL_NEWTON
MJX_CONTACT_CAP = 32  # Per condim. Set to None to keep all candidate contact slots.


@pytest.fixture(scope="module", autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def arm_plant(solver=PGS, *, mjx_contact_cap=None):
    spec = mujoco.MjSpec.from_file(str(MODEL_PATH))
    if mjx_contact_cap is not None:
        spec.add_numeric(name="max_contact_points", data=[mjx_contact_cap])
    model = spec.compile()
    model.opt.timestep = DT
    servos = ArmServos(model, range(len(JOINT_NAMES)), 32)
    model.opt.solver = solver
    return model, servos


def test_batched_random_torques_and_next_reference():
    _, cpu = arm_plant()
    rng = np.random.default_rng(5214)
    shape = (4096, len(JOINT_NAMES))
    reference = rng.uniform(-2, 2, shape)
    speed = rng.uniform(-3, 3, shape)
    goal = rng.uniform(-2, 2, shape)
    qpos = reference + rng.normal(0, 0.2, shape)
    qvel = rng.uniform(-4, 4, shape)
    p_gain = rng.choice((0, 16, 32, 48), shape)
    speed[:128] = 0
    goal[:128] = reference[:128] + rng.uniform(-2e-6, 2e-6, goal[:128].shape)

    batched_torque = jax.jit(jax.vmap(servo.torque, in_axes=(None, 0, 0, 0, 0, 0)))
    state, drive = batched_torque(CONFIG, servo.ServoState(reference, speed), goal,
                                 qpos, qvel, p_gain)

    cpu_drive = np.empty_like(reference)
    cpu_next_ref = np.empty_like(reference)
    cpu_next_speed = np.empty_like(reference)
    for i in range(len(reference)):
        cpu.reference = reference[i].copy()
        cpu.speed = speed[i].copy()
        cpu.p_gain[:] = p_gain[i]
        cpu_drive[i] = cpu.torque(goal[i], qpos[i], qvel[i])
        cpu_next_ref[i], cpu_next_speed[i] = cpu.reference, cpu.speed

    np.testing.assert_allclose(drive, cpu_drive, rtol=1e-6, atol=0)
    np.testing.assert_allclose(state.reference, cpu_next_ref, rtol=0, atol=1e-13)
    np.testing.assert_allclose(state.speed, cpu_next_speed, rtol=0, atol=1e-13)
    nonzero = cpu_drive != 0
    relative = np.abs(np.asarray(drive)[nonzero] - cpu_drive[nonzero]) / np.abs(cpu_drive[nonzero])
    print(f"Maximum relative torque difference across {drive.size:,} torques: {relative.max():.3g}")


def test_scalar_goals_and_first_tick():
    _, cpu = arm_plant()
    qpos = np.linspace(-0.3, 0.3, len(JOINT_NAMES))
    qvel = np.linspace(0.05, 0.3, len(JOINT_NAMES))
    torque = jax.jit(servo.torque)

    state, drive = torque(CONFIG, servo.reset(qpos), -0.1, qpos, qvel, 32)
    np.testing.assert_allclose(drive, cpu.torque(-0.1, qpos, qvel), rtol=1e-6, atol=0)
    np.testing.assert_allclose(state.reference, cpu.reference, rtol=0, atol=1e-13)

    cpu.reset(0.4)
    state = servo.reset(0.4)
    np.testing.assert_array_equal(state.reference, cpu.reference)
    np.testing.assert_array_equal(state.speed, cpu.speed)
    state, drive = torque(CONFIG, state, 0.4, qpos, qvel, 32)
    np.testing.assert_allclose(drive, cpu.torque(0.4, qpos, qvel), rtol=1e-6, atol=0)
    np.testing.assert_array_equal(state.speed, cpu.speed)


def static_gravity(model, scratch, bias, qpos):
    scratch.qpos[:] = qpos
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    mujoco.mj_rne(model, scratch, 0, bias)
    return bias


def test_load_friction_uses_static_gravity_and_scale():
    model, cpu = arm_plant()
    scratch = mujoco.MjData(model)
    live = mujoco.MjData(model)
    cpu.friction_scale[:] = np.linspace(0.6, 1.4, model.nv)
    live.qvel[:] = [1, -2, 3, -4, 5, -6]
    update_pose = jax.jit(servo.update_pose)
    for tilt in (-1.0, 0.7):
        live.qpos[:] = [0.4, tilt, 0.6, 0.4, 0.8, 0.5]
        mujoco.mj_forward(model, live)
        bias = static_gravity(model, scratch, np.empty(model.nv), live.qpos)
        assert np.max(np.abs(bias - live.qfrc_bias)) > 1e-3
        cpu.update_pose(model, live)
        np.testing.assert_allclose(update_pose(CONFIG, bias, cpu.friction_scale),
                                   model.dof_frictionloss, rtol=0, atol=1e-14)


@pytest.fixture(scope="module", params=tuple(FOLDERS))
def replay(request):
    folder = request.param
    intervals = []
    for p in (16, 32):
        for amplitude in FOLDERS[folder]:
            suffix = "" if folder == "exp1" else f"_A{amplitude}"
            meta, segments = read_run(config.DATA_DIR / folder / f"pan_step_real_P{p}{suffix}.json")
            step, back = segments
            assert (meta["p_gain"], step.after - step.before) == (p, amplitude)
            pose = {int(key): value for key, value in meta["start_pose"].items()}
            if not intervals:
                start = counts_to_sim_angles(pose)
                motor = meta["motor"]
                joint = motor - 1
                zero = start[joint] - pose[motor] * COUNTS_TO_RAD
                held = {int(key): value for key, value in meta.get("held_pose", pose).items()}
                previous_goal = counts_to_sim_angles(held)
                previous_goal[joint] = zero + step.before * COUNTS_TO_RAD
            else:
                assert meta["motor"] == motor
                np.testing.assert_array_equal(counts_to_sim_angles(pose), start)
            p_gain = np.full(len(JOINT_NAMES), 32.0)
            p_gain[joint] = p
            for duration, target in ((GAIN_SETTLE + HOLD, step.before), (UP, step.after),
                                     (BACK, back.after)):
                goal = previous_goal.copy()
                goal[joint] = zero + target * COUNTS_TO_RAD
                intervals.append((round(duration / DT), goal, p_gain))
    return folder, start, previous_goal, intervals


@jax.jit
def jax_controller_tick(state, goal, qpos, qvel, p_gain, gravity_bias):
    next_state, torque = servo.torque(CONFIG, state, goal, qpos, qvel, p_gain)
    return next_state, torque, servo.update_pose(CONFIG, gravity_bias)


def cpu_trajectory(replay, *, use_jax=False, solver=PGS):
    _, start, previous_goal, intervals = replay
    model, cpu = arm_plant(solver)
    data = mujoco.MjData(model)
    data.qpos[:] = start
    mujoco.mj_forward(model, data)
    cpu.reset(previous_goal)
    if use_jax:
        state = servo.reset(previous_goal)
        scratch = mujoco.MjData(model)
        bias = np.empty(model.nv)

    positions = np.empty((sum(steps for steps, _, _ in intervals), model.nq))
    tick = 0
    for steps, goal, p_gain in intervals:
        cpu.p_gain[:] = p_gain
        for _ in range(steps):
            if use_jax:
                static_gravity(model, scratch, bias, data.qpos)
                state, torque, friction = jax_controller_tick(
                    state, goal, data.qpos, data.qvel, p_gain, bias)
                model.dof_frictionloss[cpu.dofs] = np.asarray(friction)
            else:
                cpu.update_pose(model, data)
                torque = cpu.torque(goal, data.qpos, data.qvel)
            data.ctrl[cpu.actuators] = np.asarray(torque)
            mujoco.mj_step(model, data)
            positions[tick] = data.qpos
            tick += 1
    return positions


@pytest.fixture(scope="module")
def pgs_trajectory(replay):
    return cpu_trajectory(replay)


def max_counts(first, second):
    np.testing.assert_equal(first.shape, second.shape)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    return float(np.max(np.abs(first - second)) / COUNTS_TO_RAD)


@pytest.mark.slow
def test_closed_loop_cpu_plant(replay, pgs_trajectory):
    difference = max_counts(cpu_trajectory(replay, use_jax=True), pgs_trajectory)
    print(f"{replay[0]} CPU plant controller parity: {difference:.6g} counts")
    assert difference <= 1.0


@pytest.fixture(scope="module")
def mjx_plant():
    mjx = pytest.importorskip("mujoco.mjx")
    model, _ = arm_plant(NEWTON, mjx_contact_cap=MJX_CONTACT_CAP)
    # The cap keeps the deepest contacts after narrow phase. All candidates
    # have the same zero margin, so any discarded contacts must be inactive
    # if fewer than the cap have negative distance in each dimension.
    assert model.npair == 0 and not model.geom_margin.any() and not model.geom_gap.any()
    return mjx, model, mjx.put_model(model, impl="jax")


def test_mjx_gravity_at_live_pose(mjx_plant):
    mjx, model, mjx_model = mjx_plant
    qpos = np.array([0.4, -1.0, 0.6, 0.4, 0.8, 0.5])
    qvel = jnp.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0])
    data = mjx.make_data(mjx_model).replace(qpos=jnp.asarray(qpos), qvel=qvel)
    expected = static_gravity(model, mujoco.MjData(model), np.empty(model.nv), qpos)
    actual = jax.jit(servo.mjx_gravity_bias)(mjx_model, data)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def mjx_interval(mjx_plant):
    mjx, _, model = mjx_plant

    @jax.jit(static_argnames=("steps",))
    def roll(state, data, goal, p_gain, steps):
        def tick(carry, _):
            state, data = carry
            gravity_bias = servo.mjx_gravity_bias(model, data)
            state, torque, friction = jax_controller_tick(state, goal, data.qpos, data.qvel,
                                                         p_gain, gravity_bias)
            data = mjx.step(model.replace(dof_frictionloss=friction), data.replace(ctrl=torque))
            contact = data._impl.contact
            active = (contact.dist < 0)[:, None] & (contact.dim[:, None] == jnp.arange(1, 7))
            return (state, data), (data.qpos, jnp.sum(active, axis=0).max())

        return jax.lax.scan(tick, (state, data), None, length=steps)

    return roll


@pytest.mark.slow
def test_closed_loop_mjx_report(replay, pgs_trajectory, mjx_plant, mjx_interval):
    mjx, _, model = mjx_plant
    folder, start, previous_goal, intervals = replay
    state = servo.reset(previous_goal)
    data = mjx.make_data(model).replace(qpos=jnp.asarray(start))
    positions = []
    max_contacts = 0
    for steps, goal, p_gain in intervals:
        (state, data), (angles, contact_counts) = mjx_interval(state, data, goal, p_gain, steps)
        positions.append(np.asarray(angles))
        max_contacts = max(max_contacts, int(contact_counts.max()))
    if MJX_CONTACT_CAP is not None:
        assert max_contacts < MJX_CONTACT_CAP, "MJX contact cap reached; increase MJX_CONTACT_CAP"
    mjx_trajectory = np.concatenate(positions)
    newton_trajectory = cpu_trajectory(replay, solver=NEWTON)
    print(f"{folder} max counts | MJX vs CPU PGS: {max_counts(mjx_trajectory, pgs_trajectory):.6g}"
          f" | MJX vs CPU Newton: {max_counts(mjx_trajectory, newton_trajectory):.6g}"
          f" | CPU Newton vs CPU PGS: {max_counts(newton_trajectory, pgs_trajectory):.6g}"
          f" | active contacts per condim: {max_contacts}")
