"""Step 6 Stage 2: the recurrent pickup actor's env on MJX / Warp (plans/step6_rl_pickup.md). One env; vmap for a batch.

Wraps sim/pickup_env_mjx.PickupMJX and reuses its plant, servo tick, goal screen (refused goals are held), in-cup and
success rules unchanged. What changes for Step 6:
- Start: v7_start + uniform START_JITTER (sim/pickup_e2e.V7_START), the ball anywhere in the pickup zone, the full
  domain randomization of PickupMJX.sample_episode (frictions, servo, torque clip, hidden lift sag -1..+4.5 deg).
- Actor inputs (42): the simulated wrist.pt / c920.pt outputs (sim/sensor_model.py, the same code as the numpy
  model, state carried in the env state) + proprio from the noisy encoders' kinematics: the formulas of
  sim/pickup_rl.ActorInputs. Severity per episode: clean / moderate / harsh (SEVERITY_P).
- Critic inputs (privileged, sim only): the actor inputs + the true ball, its velocity, the ball in the cup frame, the
  hidden sag, frictions, torque scale, in-cup / near / tilt / height, the held and step counters, the sensor
  severity and its hidden state (dropout, burst, phantom, C920 age), the nudge flag, the done label.
- Nudges (a share of the episodes, `nudge_cfg`): the resting ball is moved a per-episode distance in a random
  direction, either when the cup's seat first comes within a per-episode height above it (geometric, as the eval's
  nudge) or at a random step. Run 1: 50 % nudged, half geometric, 3-8 cm above, 3-6 cm. The progress potential is reset to
  the moved ball on that step, so the teleport pays nothing; the knock-away reference moves with it.
- No knock-away ending: a pushed ball can be chased and re-scooped. The episode ends as a failure ("lost") only when
  the ball leaves the reachable area (beyond LOST_X_CM from the base edge, |angle| > LOST_ANGLE_DEG) or the table.
- Done label (privileged; BCE target for the done head): in_cup, >= 6 cm up, tilt <= 20 deg, jaw goal >= 2900.
Reward: PickupMJX's terms (potential-based progress to the seat point, the lift ladder, the first-lift milestone,
stall, action rate, refused goal, success bonus + the remaining steps), a lost ball FAILURE_REWARD.
"""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from sim import pickup_env_mjx as E
from sim import sensor_model as S
from sim.pickup_env_mjx import PickupMJX
from sim.throw_model import BALL_RADIUS

V7_START = (1381, 1168, 2507, 2800, 2048, 3200)     # = sim/pickup_e2e.V7_START (torch-free import here)
EPISODE_STEPS = 240                                  # the real attempt length
NUDGE_P = 0.5
NUDGE_GEOMETRIC_SHARE = 0.5
NUDGE_M = (0.03, 0.06)
NUDGE_ABOVE_M = (0.03, 0.08)                         # geometric trigger: the seat this far above the ball ...
NUDGE_LATERAL_M = 0.05                               # ... and within this sideways
NUDGE_STEP = (15, 150)                               # timed trigger
NUDGE_CLEAR_SEAT_M = 0.045                           # the moved ball's centre at least this far (3D) from the seat point
NUDGE_CLEAR_TIP_M = 0.03                             # ... and from the moving-jaw tip (run 2; run 1: 5 cm horizontal from
                                                     # both, which rejected small shoves even with the cup high above)
LOST_X_CM = 40.0
LOST_ANGLE_DEG = 70.0
OUTCOMES = ("", "success", "lost", "timeout")
CODE = {n: i for i, n in enumerate(OUTCOMES)}
OBS_DIM = 42
PRIV_DIM = 72


class Sensors(NamedTuple):
    wrist: dict
    c920: dict


class RLState(NamedTuple):
    env: E.State
    sensors: Sensors
    sev: jax.Array               # () int
    nudge_mode: jax.Array        # () int: 0 none, 1 geometric, 2 timed
    nudge_step: jax.Array        # () int (timed)
    nudge_above: jax.Array       # () m (geometric)
    nudge_dist: jax.Array        # () m
    nudged: jax.Array            # () bool
    drop_enabled: jax.Array      # () bool (run 3: mid-lift drop guardrail)
    dropped: jax.Array           # () bool
    obs: jax.Array               # (42,) the actor inputs of the current state
    priv: jax.Array              # (72,)
    done_label: jax.Array        # () float


class PickupRLMJX:
    def __init__(self, impl="jax", steps=EPISODE_STEPS, sensor_params=None, lost_ends=True, nudge_p=NUDGE_P,
                 success_steps=E.SUCCESS_STEPS, drop_p=0.0, drop_cup_z_m=0.15, hold_still_coef=0.0,
                 zone_angle_deg=None, **warp_buffers):
        """lost_ends=False: a lost ball does not end the episode (as PickupCPU with end_on_knock=False).
        nudge_p: share of nudged episodes (training); 0 for evaluation and parity checks against unnudged CPU runs.
        Run 3 optional overrides (default = run 1/2): success_steps (held steps for success), drop_p (share of episodes
        where a carried ball is returned to the table past drop_cup_z_m), hold_still_coef (action/tilt stillness shaping
        while held), zone_angle_deg (ball placement half-angle in sample_episode)."""
        self.base = PickupMJX(impl=impl, **warp_buffers)
        self.steps = steps
        self.lost_ends = lost_ends
        self.nudge_p = nudge_p
        self.success_steps = int(success_steps)
        self.drop_p = float(drop_p)
        self.drop_cup_z_m = float(drop_cup_z_m)
        self.hold_still_coef = float(hold_still_coef)
        self.zone_angle_deg = None if zone_angle_deg is None else float(zone_angle_deg)
        # (p, geometric share, trigger height lo, hi, distance lo, hi): run 1's settings by default. reset() takes an
        # override, so a trainer can ramp it without recompiling (run 2).
        self.nudge_cfg = jnp.asarray([nudge_p, NUDGE_GEOMETRIC_SHARE, *NUDGE_ABOVE_M, *NUDGE_M], jnp.float32)
        P = sensor_params if sensor_params is not None else S.load_params()
        self.P = {k: jnp.asarray(v) for k, v in P.items()}
        b = self.base
        self.mount_body = b.model.body("camera_mount").id
        self.v7 = jnp.asarray(V7_START, float)

    # ---- episodes ----

    def sample_episode(self, key):
        """PickupMJX's randomization with the start at v7_start + jitter, the ball on the table (kind 0)."""
        b = self.base
        k_ep, k_jit, k_lift, k_bias, k_x, k_ang = jax.random.split(key, 6)
        e = b.sample_episode(k_ep, 1.0)
        ball_xy = e.ball_xy
        if self.zone_angle_deg is not None:
            x_edge = jax.random.uniform(k_x, (), minval=E.ZONE_X_CM[0], maxval=E.ZONE_X_CM[1]) / 100
            angle = jnp.radians(jax.random.uniform(k_ang, (), minval=-self.zone_angle_deg, maxval=self.zone_angle_deg))
            r = x_edge + b.edge_x - b.axis[0]
            ball_xy = b.from_ruler(b.axis + r * jnp.stack([jnp.cos(angle), jnp.sin(angle)]))
        jitter = jax.random.uniform(k_jit, (6,), minval=-1.0, maxval=1.0) * jnp.asarray(E.START_JITTER, float)
        start = jnp.clip(self.v7 + jitter, b.low, b.high)
        lift = jnp.radians(jax.random.uniform(k_lift, (), minval=E.LIFT_OFFSET_DEG[0], maxval=E.LIFT_OFFSET_DEG[1]))
        return e._replace(ball_xy=ball_xy, start=start, target=start, kind=jnp.array(0, jnp.int32), lift_offset=lift,
                          ball_bias=jax.random.normal(k_bias, (2,)) * E.BALL_BIAS_M)

    def reset(self, key, sev=None, nudge_cfg=None, drop_p=None):
        k_ep, k_rest = jax.random.split(key)
        return self.reset_from(self.sample_episode(k_ep), k_rest, sev, nudge_cfg, drop_p)

    def reset_from(self, episode, key, sev=None, nudge_cfg=None, drop_p=None):
        """sev: None = drawn from SEVERITY_P, else a fixed index (evaluation). nudge_cfg: see __init__."""
        cfg = self.nudge_cfg if nudge_cfg is None else nudge_cfg
        dp = self.drop_p if drop_p is None else drop_p
        b = self.base
        k = jax.random.split(key, 10)
        env_state, _ = b.reset_from(episode, k[0])
        if sev is None:
            sev = jax.random.choice(k[1], 3, p=jnp.asarray(S.SEVERITY_P))
        sev = jnp.asarray(sev, jnp.int32)
        wrist = S.wrist_reset(jnp, self.P, sev, jax.random.uniform(k[2], (S.WRIST_EP_U,)),
                              jax.random.normal(k[3], (S.WRIST_EP_N,)))
        c920 = S.c920_reset(jnp, self.P, sev, jax.random.uniform(k[4], (S.C920_EP_U,)),
                            jax.random.normal(k[5], (S.C920_EP_N,)))
        u = jax.random.uniform(k[6], (6,))
        mode = jnp.where(u[0] < cfg[0], jnp.where(u[1] < cfg[1], 1, 2), 0).astype(jnp.int32)
        drop_enabled = u[5] < dp
        state = RLState(env=env_state, sensors=Sensors(wrist, c920), sev=sev, nudge_mode=mode,
                        nudge_step=jnp.floor(NUDGE_STEP[0] + u[2] * (NUDGE_STEP[1] - NUDGE_STEP[0])).astype(jnp.int32),
                        nudge_above=cfg[2] + u[3] * (cfg[3] - cfg[2]), nudge_dist=cfg[4] + u[4] * (cfg[5] - cfg[4]),
                        nudged=jnp.array(False), drop_enabled=drop_enabled, dropped=jnp.array(False),
                        obs=jnp.zeros(OBS_DIM, jnp.float32),
                        priv=jnp.zeros(PRIV_DIM, jnp.float32), done_label=jnp.array(0.0))
        return self.observe(state, k[7])

    # ---- observation ----

    def _cm(self, world_xy):
        r = self.base.to_ruler(world_xy)
        return jnp.stack([(r[0] - self.base.edge_x) * 100, r[1] * 100])

    def observe(self, state, key):
        """Advance the simulated sensors on the current physical state; build the actor and critic inputs."""
        b, d, e = self.base, state.env.data, state.env.episode
        k = jax.random.split(key, 5)
        rot = d.xmat[b.cup_body]
        seat = d.xpos[b.cup_body] + rot @ b.rest
        ball = d.xpos[b.ball_body]
        ball_cup = rot.T @ (ball - seat)
        m_pos, m_rot = d.xpos[self.mount_body], d.xmat[self.mount_body]
        cam_pos = m_pos + m_rot @ jnp.asarray(S.CAM_POS)
        ball_cam = (m_rot @ jnp.asarray(S.CAM_ROT)).T @ (ball - cam_pos)
        lifted = d.xpos[b.cup_body][2] > S.LIFTED_Z
        ball_cm = self._cm(ball[:2])
        over = jnp.linalg.norm(seat[:2] - ball[:2])
        (rel, p), wrist = S.wrist_step(jnp, self.P, state.sensors.wrist, ball_cup, ball_cam, lifted,
                                       jax.random.uniform(k[0], (S.WRIST_U,)), jax.random.normal(k[1], (S.WRIST_N,)))
        (cx, cy, cp, fresh, age), c920 = S.c920_step(jnp, self.P, state.sensors.c920, ball_cm, over,
                                                     jax.random.uniform(k[2], (S.C920_U,)),
                                                     jax.random.normal(k[3], (S.C920_N,)), ball[2] - BALL_RADIUS)
        c920_vec = jnp.stack([(cx - 18.0) / 12.0, cy / 20.0, cp, fresh, jnp.minimum(age, 30.0) / 30.0])
        # Proprio from the noisy encoders (the hidden sag removed), as PickupCPU.encoders + ActorInputs.
        enc = d.qpos[:6].at[1].add(-e.lift_offset) + jax.random.normal(k[4], (6,)) * (E.OBS_NOISE_COUNTS * E.COUNTS_TO_RAD)
        kin = E.mjx.kinematics(b.mx, b.data0.replace(qpos=b.data0.qpos.at[:6].set(enc)))
        cr = kin.xmat[b.cup_body]
        k_seat = kin.xpos[b.cup_body] + cr @ b.rest
        seat_cm = self._cm(k_seat[:2])
        goal = state.env.goal_counts
        obs = jnp.concatenate([
            rel / 0.10, p[None], c920_vec, enc, d.qvel[:6] * 0.1, (goal - 2048.0) / 1000.0,
            jnp.stack([(seat_cm[0] - 18.0) / 12.0, seat_cm[1] / 20.0, k_seat[2] * 10]), cr[:, 0], cr[:, 2],
            b.counts_to_q(goal, 0.0) - enc]).astype(jnp.float32)
        in_cup, _, tilt = b.ball_in_cup(d)
        height = ball[2] - BALL_RADIUS
        near = (jnp.linalg.norm(ball_cup) < E.NEAR_SEAT_M) & (height > E.NEAR_MIN_HEIGHT_M)
        done = (in_cup & (height >= E.SUCCESS_HEIGHT_M) & (tilt <= math.radians(E.SUCCESS_TILT_DEG))
                & (goal[5] >= E.SUCCESS_GRIPPER_MIN)).astype(jnp.float32)
        v = d.qvel[b.ball_v:b.ball_v + 3]
        priv = jnp.concatenate([
            obs, jnp.concatenate([b.to_ruler(ball[:2]) - b.axis, ball[2:3]]) * 5,
            jnp.concatenate([v[:2] @ b.to_ruler_rot.T, v[2:3]]) * 0.5, ball_cup * 10,
            jnp.stack([jnp.degrees(e.lift_offset) / 5, e.ball_slide, e.ball_roll * 1e3, e.jaw_friction, e.torque_scale,
                       e.acceleration, in_cup.astype(jnp.float32), near.astype(jnp.float32), tilt / jnp.pi, height * 10,
                       state.env.held_steps / 10.0, state.env.step_count / self.steps]),
            jax.nn.one_hot(state.sev, 3),
            jnp.stack([wrist["drop"], (wrist["burst"] > 0).astype(jnp.float32),
                       wrist["phantom"] * (wrist["burst"] > 0), c920["age"] / 30.0,
                       state.nudged.astype(jnp.float32), done])]).astype(jnp.float32)
        return state._replace(sensors=Sensors(wrist, c920), obs=obs, priv=priv, done_label=done)

    # ---- step ----

    def _maybe_nudge(self, state, key):
        """Move the resting ball before the physics of this step (see the module doc). Returns (env state, nudged now,
        the seat distance with the moved ball)."""
        b, s = self.base, state.env
        d = s.data
        rot = d.xmat[b.cup_body]
        seat = d.xpos[b.cup_body] + rot @ b.rest
        ball = d.xpos[b.ball_body]
        on_table = ball[2] < BALL_RADIUS + 0.005
        geometric = ((0.0 < seat[2] - ball[2]) & (seat[2] - ball[2] < state.nudge_above)
                     & (jnp.linalg.norm(seat[:2] - ball[:2]) < NUDGE_LATERAL_M))
        timed = s.step_count >= state.nudge_step
        trigger = jnp.where(state.nudge_mode == 1, geometric, jnp.where(state.nudge_mode == 2, timed, False))
        k1 = key
        ang = jax.random.uniform(k1, (), minval=-jnp.pi, maxval=jnp.pi)
        dist = state.nudge_dist
        new_xy = ball[:2] + dist * jnp.stack([jnp.cos(ang), jnp.sin(ang)])
        tip = d.geom_xpos[b.tip_geom]
        moved3 = jnp.concatenate([new_xy, ball[2:3]])
        clear = ((jnp.linalg.norm(moved3 - seat) > NUDGE_CLEAR_SEAT_M) & (jnp.linalg.norm(moved3 - tip) > NUDGE_CLEAR_TIP_M))
        now = trigger & on_table & clear & ~state.nudged
        qpos = d.qpos.at[b.ball_q:b.ball_q + 2].set(jnp.where(now, new_xy, d.qpos[b.ball_q:b.ball_q + 2]))
        qvel = d.qvel.at[b.ball_v:b.ball_v + 6].set(jnp.where(now, 0.0, d.qvel[b.ball_v:b.ball_v + 6]))
        moved = jnp.concatenate([new_xy, ball[2:3]])
        new_distance = jnp.minimum(jnp.linalg.norm(rot.T @ (moved - d.xpos[b.cup_body]) - b.rest), E.PROGRESS_CLIP_M)
        episode = s.episode._replace(ball_xy=jnp.where(now, new_xy, s.episode.ball_xy))
        s = s._replace(data=d.replace(qpos=qpos, qvel=qvel), episode=episode,
                       seat_distance=jnp.where(now, new_distance, s.seat_distance))
        return s, now

    def _maybe_drop(self, state):
        """Run 3 empty-lift guardrail: in drop_p of episodes, when the cup first rises above drop_cup_z_m while
        carrying the ball, return the ball to the table (matches gate1.py +drop)."""
        b, s = self.base, state.env
        d = s.data
        rot = d.xmat[b.cup_body]
        seat = d.xpos[b.cup_body] + rot @ b.rest
        ball = d.xpos[b.ball_body]
        carrying = jnp.linalg.norm(ball - seat) < E.NEAR_SEAT_M
        now = state.drop_enabled & ~state.dropped & (d.xpos[b.cup_body][2] > self.drop_cup_z_m) & carrying
        reset_pos = jnp.concatenate([s.episode.ball_xy, jnp.array([BALL_RADIUS + 5e-4], jnp.float32)])
        reset_quat = jnp.array([1.0, 0.0, 0.0, 0.0], jnp.float32)
        qpos = d.qpos.at[b.ball_q:b.ball_q + 3].set(jnp.where(now, reset_pos, d.qpos[b.ball_q:b.ball_q + 3]))
        qpos = qpos.at[b.ball_q + 3:b.ball_q + 7].set(jnp.where(now, reset_quat, qpos[b.ball_q + 3:b.ball_q + 7]))
        qvel = d.qvel.at[b.ball_v:b.ball_v + 6].set(jnp.where(now, 0.0, d.qvel[b.ball_v:b.ball_v + 6]))
        new_distance = jnp.minimum(jnp.linalg.norm(rot.T @ (reset_pos - d.xpos[b.cup_body]) - b.rest), E.PROGRESS_CLIP_M)
        s = s._replace(data=d.replace(qpos=qpos, qvel=qvel),
                       seat_distance=jnp.where(now, new_distance, s.seat_distance),
                       held_steps=jnp.where(now, jnp.zeros((), jnp.int32), s.held_steps))
        return s, now

    def step(self, state, action, key):
        """One 30 Hz step. action: 6 goal deltas (clipped to [-1, 1] here). Returns (state, reward, done, info)."""
        b = self.base
        k_nudge, k_obs = jax.random.split(key)
        action = jnp.clip(action, -1.0, 1.0)
        s, nudged_now = self._maybe_nudge(state, k_nudge)
        s, dropped_now = self._maybe_drop(state._replace(env=s))
        e = s.episode
        proposed = jnp.clip(s.goal_counts + action * b.max_delta, b.low, b.high)
        refused = b.goal_unsafe(proposed)
        grip_only = s.goal_counts.at[5].set(proposed[5])
        grip_refused = b.goal_unsafe(grip_only)
        goal = jnp.where(refused, jnp.where(grip_refused, s.goal_counts, grip_only), proposed)
        command = b.counts_to_q(jnp.round(goal), e.lift_offset)
        model = b.episode_model(e)
        servo_config = b.servo_config._replace(acceleration=b.servo_config.acceleration * e.acceleration)
        tau_max = b.torque_max * e.torque_scale
        (data, servo_state, saturated), _ = jax.lax.scan(
            lambda carry, k: b.tick(carry, k, model, e, servo_config, s.command, command, tau_max),
            (s.data, s.servo, jnp.zeros(())), jnp.arange(E.PHYSICS_PER_CONTROL))
        saturated = saturated / E.PHYSICS_PER_CONTROL

        in_cup, seat_distance, tilt = b.ball_in_cup(data)
        ball = data.xpos[b.ball_body]
        height = ball[2] - BALL_RADIUS
        held = (in_cup & (height >= E.SUCCESS_HEIGHT_M) & (tilt <= math.radians(E.SUCCESS_TILT_DEG))
                & (goal[5] >= E.SUCCESS_GRIPPER_MIN))
        held_steps = jnp.where(held, s.held_steps + 1, 0)
        step_count = s.step_count + 1
        distance = jnp.minimum(seat_distance, E.PROGRESS_CLIP_M)
        near = (seat_distance < E.NEAR_SEAT_M) & (height > E.NEAR_MIN_HEIGHT_M)
        carried = in_cup | near
        milestone = carried & (height > E.MILESTONE_HEIGHT_M) & ~s.milestone_paid
        level = in_cup & (tilt <= math.radians(E.SUCCESS_TILT_DEG))
        opening = jnp.clip((goal[5] - E.JAW_RAMP_FROM) / (E.SUCCESS_GRIPPER_MIN - E.JAW_RAMP_FROM), 0.0, 1.0)
        level_rate = E.LEVEL_SHARE + (1.0 - E.LEVEL_SHARE) * opening
        lift_rate = jnp.where(level, level_rate, jnp.where(carried, E.NEAR_SHARE, 0.0))
        reward = (E.PROGRESS_GAIN * (s.seat_distance - distance)
                  + E.MAX_STEP_REWARD * lift_rate * jnp.clip(height / 0.08, 0.0, 1.0)
                  + E.MILESTONE_BONUS * milestone
                  - E.STALL_PENALTY * saturated - E.ACTION_RATE_PENALTY * jnp.mean((action - s.prev_action) ** 2)
                  - E.REFUSED_PENALTY * refused)
        if self.hold_still_coef > 0.0:
            tilt_frac = jnp.minimum(tilt / math.radians(E.SUCCESS_TILT_DEG), 1.0)
            reward = reward - jnp.where(held, self.hold_still_coef * jnp.mean(action ** 2) + 0.15 * tilt_frac ** 2, 0.0)
        success = held_steps >= self.success_steps
        cm = self._cm(ball[:2])
        angle = jnp.degrees(jnp.arctan2(cm[1], cm[0] + (self.base.edge_x - self.base.axis[0]) * 100))
        lost = ~carried & ((cm[0] > LOST_X_CM) | (jnp.abs(angle) > LOST_ANGLE_DEG) | (ball[2] < 0.0)) & self.lost_ends
        outcome = jnp.where(success, CODE["success"], jnp.where(lost, CODE["lost"], 0))
        timeout = (outcome == 0) & (step_count >= self.steps)
        outcome = jnp.where(timeout, CODE["timeout"], outcome).astype(jnp.int32)
        remaining = (self.steps - step_count).astype(jnp.float32)
        reward = reward + jnp.where(outcome == CODE["success"], E.SUCCESS_BONUS + remaining * E.MAX_STEP_REWARD,
                                    jnp.where(outcome == CODE["lost"], E.FAILURE_REWARD, 0.0))
        reward = reward * E.REWARD_SCALE
        env = E.State(data=data, servo=servo_state, episode=e, goal_counts=goal, prev_action=action, command=command,
                      step_count=step_count, held_steps=held_steps, outcome=outcome, seat_distance=distance,
                      milestone_paid=s.milestone_paid | milestone)
        state = self.observe(state._replace(env=env, nudged=state.nudged | nudged_now,
                                            dropped=state.dropped | dropped_now), k_obs)
        info = {"outcome": outcome, "refused": refused, "in_cup": in_cup, "carried": carried, "nudged_now": nudged_now,
                "dropped_now": dropped_now, "saturated": saturated, "height": height}
        return state, reward, outcome != 0, info


def episodes_from_draws(draws):
    """Numpy episode draws (teacher_cpu.make_job_data + pickup_e2e.v7_episodes) -> a batched Episode (kind 0)."""
    stack = lambda k: jnp.asarray(np.stack([np.asarray(d[k]) for d in draws]))    # noqa: E731
    fields = {k: stack(k) for k in E.Episode._fields if k not in ("kind", "target")}
    fields["kind"] = jnp.zeros(len(draws), jnp.int32)
    fields["target"] = fields["start"]
    return E.Episode(**fields)
