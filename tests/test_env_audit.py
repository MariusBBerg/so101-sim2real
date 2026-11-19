"""Offline contract checks. Strict xfails document defects at audit revision 441ce9b."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import config
from experiments.throw import rl_reach_sweep, train_throw
from experiments.throw.audit_env import over_tray, replay
from sim.throw_env import ARM, FLIGHT_STEPS, ThrowEnv
from sim.throw_frame import ruler_heading, to_ruler
from sim.throw_model import counts_to_angles, gripper_count_to_rad
from sim.throw_sim import OPEN_GOAL_COUNT, SQUEEZE_COUNT


@pytest.fixture(scope="module")
def fine():
    return ThrowEnv(seat="cup", randomize=False, cup_collision="fine")


@pytest.fixture(scope="module")
def coarse():
    return ThrowEnv(seat="cup", randomize=False, cup_collision="coarse")


@pytest.mark.parametrize("seat", ["cup", "grip"])
def test_mapping_and_frame(seat):
    env = ThrowEnv(seat=seat, randomize=False)
    obs, info = env.reset(seed=50000)
    axis, angle = ruler_heading()
    np.testing.assert_allclose(axis, env.data.xanchor[0, :2])
    np.testing.assert_allclose(to_ruler(axis + [np.cos(angle), np.sin(angle)]), axis + [1, 0], atol=1e-12)
    assert env.start[1] == config.THROW_STRAIGHT_PAN_COUNT
    count = OPEN_GOAL_COUNT if seat == "cup" else SQUEEZE_COUNT
    assert env.command[5] == pytest.approx(gripper_count_to_rad(count))
    env.step([0.5, -0.5, 0.5, -1])
    pose = {**env.start, **dict(zip(ARM, env.goal_counts)), 6: count}
    np.testing.assert_allclose(env.command, counts_to_angles(pose, calibrated=True))
    assert obs[-1] == pytest.approx(10 * (info["target"][0] - 0.3))


def test_forward_throw_shorter_than_run2_floor(fine):
    info, gap = replay(fine, "short")
    assert info["outcome"] == "landed"
    assert info["flight_m"] >= 0.10 and info["release_angle_deg"] >= 10
    assert (info["landing"][0] - config.THROW_F3_EDGE_X) < 0.27
    assert gap > 0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="matched landings cross the 10-degree decision boundary")
def test_coarse_matches_fine_throw_class(fine, coarse):
    f, _ = replay(fine, "threshold")
    c, _ = replay(coarse, "threshold")
    assert np.linalg.norm(f["landing"] - c["landing"]) < 0.005
    assert f["outcome"] == c["outcome"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="the landing plane has no tray walls")
def test_scored_flight_clears_the_rim(fine):
    info, gap = replay(fine, "rim")
    assert info["outcome"] != "landed" or gap >= 0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="the floor check ignores tray height")
def test_live_arm_clears_the_tray(fine):
    fine.reset(seed=0)
    for _ in range(14):
        _, _, end, cut, _ = fine.step([1, 0, 0, 0])
        if end or cut:
            break
    assert end or cut or over_tray(fine) >= config.THROW_F3_TRAY_RIM_M + config.MIN_CLEARANCE_M


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="real encoder limits map outside XML stops")
def test_goal_box_inside_model_limits(fine):
    for bound in (fine.low, fine.high):
        angle = counts_to_angles({**fine.start, **dict(zip(ARM, bound))}, calibrated=True)[1:4]
        lo, hi = fine.model.jnt_range[1:4].T
        assert np.all((lo <= angle) & (angle <= hi))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="cup jaw channel changes reward with identical physics")
def test_cup_reward_ignores_dummy_action(fine):
    rewards = []
    for signal in (0, 1):
        fine.reset(seed=1)
        _, r, _, _, _ = fine.step([0, 0, 0, signal])
        rewards.append(r)
    assert rewards[0] == rewards[1]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="unsigned displacement accepts a backward target hit")
def test_reverse_flight_is_a_failure(fine):
    # Inject only the terminal event to exercise the production classifier in isolation.
    fine.reset(seed=0)
    ball = fine.data.xpos[fine.sim.ball_body].copy()
    axis, heading = ruler_heading()
    forward = np.array([np.cos(heading), np.sin(heading)])
    ball[:2] = axis + (fine.target[0] - axis[0]) * forward
    fine.data.xpos[fine.sim.ball_body] = ball
    fine.release_pos = ball + [0.12, 0, 0]
    fine.release_vel = np.array([-1, 0, 0.5])
    with patch.object(fine, "_physics", return_value="landed"):
        _, _, _, _, result = fine.step(np.zeros(4))
    assert result["outcome"] != "landed"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="release is counted at table contact and can be overwritten")
def test_catch_after_confirmed_release_is_rejected(fine):
    fine.reset(seed=0)
    cup = fine.sim.cup_body
    contacts = iter([{cup}] + [set()] * 20 + [{cup}])
    # Use the same contact set for both checks within a tick.
    tick = SimpleNamespace(touch=set())
    def advance(*args):
        tick.touch = next(contacts)
    with patch.object(fine.sim, "_step", advance), patch.object(
        fine.sim, "_ball_contacts", lambda: tick.touch
    ), patch.object(fine.sim, "_touches_table", return_value=False):
        assert fine._physics(22) is not None


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="a free-ball margin breach between samples goes unnoticed")
def test_free_margin_applies_between_ticks(fine):
    fine.reset(seed=0)
    distances = iter([0.021, 0.019, 0.021, 0.021, 0.021, 0.021])
    tick = SimpleNamespace(gap=None)
    def advance(*args):
        tick.gap = next(distances)
    with patch.object(fine.sim, "_step", advance), patch.object(fine.sim, "_ball_contacts", set), \
            patch.object(fine.sim, "mount_distance", lambda: tick.gap), \
            patch.object(fine.sim, "_touches_table", return_value=False):
        assert fine._physics(6) == "near_mount"


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="sweep reports an interpolated band with no hits near any target")
def test_sweep_requires_actual_centreline_hits(monkeypatch, capsys):
    class Pool:
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            pass
        def map(self, *args):
            return [([[0.19, 0.12]] * 10 + [[0.40, 0.12]] * 10, {"landed": 20})]
    monkeypatch.setattr(rl_reach_sweep.mp, "Pool", lambda workers: Pool())
    try:
        rl_reach_sweep.main()
    except SystemExit:
        pass  # Refusing an unsupported band is also an acceptable outcome.
    assert "suggested THROW_RL_TARGET_X" not in capsys.readouterr().out


def test_flight_holds_command_and_has_finite_horizon(coarse):
    coarse.reset(seed=0)
    for _ in range(coarse.steps):
        _, _, end, cut, _ = coarse.step(np.zeros(4))
        assert not (end or cut)
    goal = coarse.command.copy()
    for i in range(FLIGHT_STEPS):
        obs, _, end, cut, info = coarse.step(np.ones(4))
        np.testing.assert_array_equal(goal, coarse.command)
        assert (end or cut) == (i == FLIGHT_STEPS - 1)
    assert info["outcome"] == "no_landing"
    assert obs[-2] == pytest.approx((coarse.steps + FLIGHT_STEPS) / coarse.steps)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="evaluation discards truncated")
def test_evaluation_honours_truncation():
    transitions = iter([(None, 0, False, True, {"outcome": "timeout"}),
                        (None, 0, True, False, {"outcome": "stepped_after_timeout"})])
    env = SimpleNamespace(reset=lambda seed: (None, {}), step=lambda action: next(transitions),
                          target=np.zeros(2))
    assert train_throw.episode(env, 1, lambda obs, env: 0)["outcome"] == "timeout"


def test_conditional_slope_does_not_measure_coverage():
    infos = [dict(outcome="clearance") for _ in range(95)]
    for x in np.linspace(0.29, 0.291, 5):
        infos.append(dict(outcome="landed", distance=0., target=[x, 0], landing=[x, 0]))
    summary = train_throw.summarize(infos)
    assert summary["landing_vs_target_slope"] == pytest.approx(1)
    assert summary["median_error_cm"] == 0
    assert summary["within_3cm"] == 0.05


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="nominal and randomized modes draw different evaluation targets")
def test_same_eval_seed_pairs_targets(coarse):
    randomized = ThrowEnv(seat="cup", randomize=True, cup_collision="coarse")
    _, nominal = coarse.reset(seed=50000)
    _, perturbed = randomized.reset(seed=50000)
    np.testing.assert_array_equal(nominal["target"], perturbed["target"])


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="reset uses a private RNG instead of Gymnasium's RNG")
def test_gym_seed_contract(coarse):
    from gymnasium.utils.env_checker import check_reset_seed_determinism
    check_reset_seed_determinism(coarse)


def test_contact_geometry_exclusions(fine):
    model, sim = fine.model, fine.sim
    base = model.geom_bodyid == model.body("base").id
    assert not np.any(model.geom_contype[base] | model.geom_conaffinity[base])
    assert sim.cup_body in sim.jaw_bodies
    assert model.body("gripper").id in sim.jaw_bodies
    assert model.body("camera_mount").id in fine.not_jaws
