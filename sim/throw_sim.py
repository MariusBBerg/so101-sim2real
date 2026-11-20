"""Simulate one scripted throw: servo v2 on all six joints (P = 32), the ball seated in the
jaws, an unprofiled step of motors 1-4 to `goal` at t = 0, and the gripper's open command at
t = t_open. Returns the landing point (first ball-table contact) and safety numbers.

Sequence (mirrors the real script): arm holds `start` with the jaws at GRIP_OPEN_COUNT; the
ball is put between the jaws; the gripper closes to SQUEEZE_COUNT and the ball seats for
SETTLE_S; then the throw. Times are relative to the arm's step command.

Gripper model: v2 unchanged. It predicted the F2 release delays to within 1 ms (288/310 ms),
so it needs no extra delay term.

Contact bookkeeping (added after F3 failed, 2026-11-19; physics unchanged): `touched` = every
body the ball touches before it lands, and `min_mount_distance_m` = the ball's closest approach
to the camera mount (all its geoms, including the bracket mesh, which has NO collision in the
model: a ball can pass through it in the sim). Throw A's sim ball fell onto the mount; the real
one bounced off it. Designs must keep the ball away from it.
`bounce=True` (a perturbation): the ball's contacts with the gripper get damping ratio
BOUNCE_DAMPRATIO instead of 1 (critically damped = no bounce, MuJoCo's default).
"""

import mujoco
import numpy as np

from sim.clearance import clearance_for
from sim.servo_model_v2 import FITTED
from sim.servo_v2 import ArmServos
from sim.throw_model import BALL_RADIUS, apply_drag, ball_ids, build_model, counts_to_angles

GRIP_OPEN_COUNT = 2500     # jaws open while the ball is placed
SQUEEZE_COUNT = 2369       # 10 counts past touching (2379): a light squeeze
OPEN_GOAL_COUNT = 3200     # open command (a far goal clears the ball sooner; strips at 3260)
SETTLE_S = 2.5             # the ball seats in ~2 s (sim)
PIN_S = 0.6                # ball held in place (by hand on the real arm) while the jaws close
P_GAIN = 32
BOUNCE_DAMPRATIO = 0.2     # perturbation: under-damped contact, the ball bounces
MOUNT_CHECK_EVERY = 2      # physics steps between ball-mount distance checks
CATAPULT_SETTLE_S = 2.0    # catapult: the ball settles on the open jaws this long, arm still
CATAPULT_DROP_M = 0.01     # ... dropped from this high above the fixed jaw's tip
CATAPULT_REST_SPEED = 0.01  # m/s: slower than this after settling = at rest


class ThrowSim:
    def __init__(self, params=FITTED, jaw_friction_scale=1.0, bounce=False, calibrated=False,
                 *, mesh_only_fixed_finger=False, cup=False, cup_collision="fine"):
        self.params = params
        self.calibrated = calibrated  # counts -> angles: stage-3 calibrated mapping (see throw_model)
        self.model = build_model(mesh_only_fixed_finger=mesh_only_fixed_finger,
                                 cup=cup, cup_collision=cup_collision)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.ball_body, self.ball_q, self.ball_v = ball_ids(m)
        self.table = m.geom("table").id
        self.ball_geom = m.geom("ball").id
        gripper = m.body("gripper").id
        self.gripper_bodies = {gripper, m.body("moving_jaw_so101_v1").id, m.body("camera_mount").id}
        self.jaw_bodies = {gripper, m.body("moving_jaw_so101_v1").id}  # without the camera mount
        self.cup_body = None
        self.cup_geoms = ()
        if cup:
            from sim.throw_cup import CUP_BODY, CUP_COLLISION_BIT

            self.cup_body = m.body(CUP_BODY).id
            self.cup_geoms = tuple(np.flatnonzero(m.geom_contype == CUP_COLLISION_BIT).tolist())
            self.gripper_bodies.add(self.cup_body)
            self.jaw_bodies.add(self.cup_body)
        mount = m.body("camera_mount").id
        self.mount_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == mount]
        self.arm_bodies = {b for b in range(1, m.nbody) if b != self.ball_body}
        self.tips = (m.geom("fixed_jaw_sph_tip1").id, m.geom("moving_jaw_sph_tip1").id)
        # The exact print surface already covers the cup's convex pieces.
        self.clearance = clearance_for(m, exclude_geoms=self.cup_geoms) if cup else clearance_for(m)
        # The gripper geoms have contact priority, so their friction is the one used.
        jaw = [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.gripper_bodies]
        m.geom_friction[jaw, 0] *= jaw_friction_scale
        if bounce:  # the gripper geoms have priority, so theirs is the contact's solref
            m.geom_solref[jaw + [self.ball_geom], 1] = BOUNCE_DAMPRATIO

    def mount_distance(self):
        """Closest distance (m) between the ball and any camera-mount geom (< 0 = overlap)."""
        m, d = self.model, self.data
        fromto = np.zeros(6)
        return min(mujoco.mj_geomDistance(m, d, g, self.ball_geom, 0.1, fromto) for g in self.mount_geoms)

    def _ball_contacts(self):
        """Bodies the ball touches now (excluding itself)."""
        m, d = self.model, self.data
        out = set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.ball_body in (b1, b2):
                out.add(b2 if b1 == self.ball_body else b1)
        return out

    def _step(self, servos, goal, ball_force=None):
        """One physics step. ball_force: optional extra world-frame force (N) on the ball, added
        to the drag (ThrowEnv's ball noise). None = unchanged behaviour."""
        m, d = self.model, self.data
        servos.update_pose(m, d)
        d.ctrl[servos.actuators] = servos.torque(goal, d.qpos[:6], d.qvel[:6])
        apply_drag(m, d)
        if ball_force is not None:
            d.xfrc_applied[self.ball_body, :3] += ball_force
        mujoco.mj_step(m, d)

    def run(self, start, goal, t_open, duration=2.0, record=False, place_shift=None):
        """start: {motor 1..6: counts} (6 = ignored, jaws are set by the sequence).
        goal: {motor 1..4: counts}. place_shift: optional world-frame offset (m) of where the
        ball is placed before the jaws close (RL seat randomization). Returns a result dict."""
        if self.cup_body is not None:
            raise ValueError("Use run_cup for an open-jaw throw with the cup installed.")
        m, d = self.model, self.data
        dt = m.opt.timestep
        pose = dict(start)
        pose[6] = GRIP_OPEN_COUNT
        q_open_jaw = counts_to_angles(pose, self.calibrated)
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = q_open_jaw
        mujoco.mj_forward(m, d)
        mid = 0.5 * (d.geom_xpos[self.tips[0]] + d.geom_xpos[self.tips[1]])
        base = d.xpos[m.body("gripper").id]
        axis = (mid - base) / np.linalg.norm(mid - base)
        d.qpos[self.ball_q:self.ball_q + 3] = mid - 0.025 * axis
        if place_shift is not None:
            d.qpos[self.ball_q:self.ball_q + 3] += place_shift
        d.qpos[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        servos = ArmServos(m, range(6), P_GAIN, self.params)
        servos.reset(q_open_jaw)
        hold = counts_to_angles({**pose, 6: SQUEEZE_COUNT}, self.calibrated)
        placed = d.qpos[self.ball_q:self.ball_q + 7].copy()
        for k in range(round(SETTLE_S / dt)):
            if k * dt < PIN_S:  # like a hand holding the ball while the jaws close
                d.qpos[self.ball_q:self.ball_q + 7] = placed
                d.qvel[self.ball_v:self.ball_v + 6] = 0
            self._step(servos, hold)
        if self.gripper_bodies.isdisjoint(self._ball_contacts()):
            return {"ok": False, "why": "ball not held after settling"}

        throw = hold.copy()
        throw[:4] = counts_to_angles({**pose, **goal, 6: SQUEEZE_COUNT}, self.calibrated)[:4]
        opened = throw.copy()
        opened[5] = counts_to_angles({**pose, 6: OPEN_GOAL_COUNT}, self.calibrated)[5]
        t0 = min(0.0, t_open)
        hold_open = hold.copy()  # arm still at start, jaw commanded open
        hold_open[5] = opened[5]
        for k in range(round(-t0 / dt)):  # only when the open command comes before the swing
            self._step(servos, hold_open if t0 + k * dt >= t_open else hold)
        result = {"ok": True, "release_t": None, "landing": None, "lowest_gripper_m": np.inf,
                  "ball_hit_arm_after_release": False, "release_velocity": None,
                  "release_position": None, "touched": set(), "min_mount_distance_m": np.inf}
        trace = {"t": [], "ball": [], "qpos": []}
        last_gripper_contact = None
        t = 0.0
        while t < duration:
            command = opened if t >= t_open else throw
            self._step(servos, command)
            t += dt
            touching = self._ball_contacts()
            result["touched"] |= touching - {0}  # 0 = world (the table)
            if round(t / dt) % MOUNT_CHECK_EVERY == 0:
                result["min_mount_distance_m"] = min(result["min_mount_distance_m"], self.mount_distance())
            result["lowest_gripper_m"] = min(result["lowest_gripper_m"], self.clearance.lowest(d))
            if not self.gripper_bodies.isdisjoint(touching):
                last_gripper_contact = t
                result["release_position"] = d.xpos[self.ball_body].copy()
                result["release_velocity"] = d.qvel[self.ball_v:self.ball_v + 3].copy()
            elif last_gripper_contact is not None and touching & self.arm_bodies:
                result["ball_hit_arm_after_release"] = True
            if record:
                trace["t"].append(t)
                trace["ball"].append(d.xpos[self.ball_body].copy())
                trace["qpos"].append(d.qpos[:6].copy())
            if self._touches_table():
                result["landing"] = d.xpos[self.ball_body][:2].copy()
                result["landing_t"] = t
                break
        result["release_t"] = last_gripper_contact
        result["touched"] = sorted(m.body(b).name for b in result["touched"])
        if record:
            result["trace"] = {k: np.array(v) for k, v in trace.items()}
        return result

    def run_catapult(self, start, goal, place_depth, duration=2.0, record=False):
        """Catapult throw (after F3/F3b/F3c: the gripper takes no part in the release).
        The gripper is fully open (OPEN_GOAL_COUNT) the whole time. The ball is dropped from
        CATAPULT_DROP_M above the fixed jaw's tip, moved place_depth toward the palm, and settles
        for CATAPULT_SETTLE_S with the arm still (like a hand placing it and letting go). Then
        motors 1-4 step to goal at t = 0. Returns a result dict; ok = False if the ball does not
        come to rest on the jaws (why = the reason)."""
        if self.cup_body is not None:
            raise ValueError("Use run_cup to place the ball in the installed cup.")
        m, d = self.model, self.data
        dt = m.opt.timestep
        pose = {**start, 6: OPEN_GOAL_COUNT}
        q = counts_to_angles(pose, self.calibrated)
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        tip = d.geom_xpos[self.tips[0]]  # fixed jaw tip
        palm = d.xpos[m.body("gripper").id]
        axis = (palm - tip) / np.linalg.norm(palm - tip)
        d.qpos[self.ball_q:self.ball_q + 3] = tip + place_depth * axis + [0, 0, BALL_RADIUS + CATAPULT_DROP_M]
        d.qpos[self.ball_q + 3:self.ball_q + 7] = [1, 0, 0, 0]
        servos = ArmServos(m, range(6), P_GAIN, self.params)
        servos.reset(q)
        for _ in range(round(CATAPULT_SETTLE_S / dt)):
            self._step(servos, q)
            if self._touches_table():
                return {"ok": False, "why": "ball fell off while settling"}
        touching = self._ball_contacts()
        speed = np.linalg.norm(d.qvel[self.ball_v:self.ball_v + 3])
        if not touching or not touching <= self.jaw_bodies:
            return {"ok": False, "why": f"ball rests on {sorted(m.body(b).name for b in touching)}"}
        if speed > CATAPULT_REST_SPEED:
            return {"ok": False, "why": f"ball still moving ({speed:.3f} m/s)"}
        return self._open_throw(pose, goal, q, servos, duration, record)

    def seat_cup(self, start, place_shift=None):
        """Settle a hand-placed ball in the cup and leave the state in self.data.

        Place the ball on the downhill seat for the given start pose. Optional
        place_shift is a world-frame offset in metres, as in run().
        """
        if self.cup_body is None:
            raise ValueError("seat_cup requires ThrowSim(cup=True).")
        from hardware.throw_cup.geometry import resting_center

        m, d = self.model, self.data
        q = counts_to_angles({**start, 6: OPEN_GOAL_COUNT}, self.calibrated)
        mujoco.mj_resetData(m, d)
        d.qpos[:6] = q
        mujoco.mj_forward(m, d)
        cup = self.cup_body
        rotation = d.xmat[cup].reshape(3, 3)
        centre = resting_center(rotation.T @ m.opt.gravity, BALL_RADIUS * 1000)
        if centre is None:
            return {"ok": False, "why": "cup is tilted past the slope of the lip"}
        centre[2] += 0.15  # mm above the seat for a gentle placement
        d.qpos[self.ball_q:self.ball_q + 3] = d.xpos[cup] + rotation @ (centre / 1000)
        if place_shift is not None:
            d.qpos[self.ball_q:self.ball_q + 3] += place_shift
        d.qpos[self.ball_q + 3] = 1
        mujoco.mj_forward(m, d)

        # Hold the calibrated pose while the ball settles. The contact can flicker
        # at adjacent convex pieces, so check support and drift over the last 0.15 s.
        supported = False
        samples = []
        steps = round(CATAPULT_SETTLE_S / m.opt.timestep)
        final_window = round(0.15 / m.opt.timestep)
        for tick in range(steps):
            d.qpos[:6] = q
            d.qvel[:6] = 0
            mujoco.mj_step(m, d)
            touching = self._ball_contacts()
            if touching - {cup}:
                return {"ok": False, "why": "ball touched another part or the table while seating"}
            if tick >= steps - final_window:
                supported |= cup in touching
                samples.append(d.qpos[self.ball_q:self.ball_q + 3].copy())
        if not supported or np.linalg.norm(np.ptp(samples, axis=0)) > 0.001:
            return {"ok": False, "why": "ball did not settle in the cup"}

        d.qpos[:6] = q
        d.qvel[:6] = 0
        mujoco.mj_forward(m, d)
        hand = m.body("gripper").id
        rest = d.xmat[hand].reshape(3, 3).T @ (d.xpos[self.ball_body] - d.xpos[hand])
        return {"ok": True, "rest_in_gripper_m": rest}

    def run_cup(self, start, goal, duration=2.0, record=False, place_shift=None):
        """Seat the ball and swing with the moving jaw fully open throughout."""
        seated = self.seat_cup(start, place_shift)
        if not seated["ok"]:
            return seated
        pose = {**start, 6: OPEN_GOAL_COUNT}
        q = self.data.qpos[:6].copy()
        servos = ArmServos(self.model, range(6), P_GAIN, self.params)
        servos.reset(q)
        return self._open_throw(pose, goal, q, servos, duration, record)

    def _open_throw(self, pose, goal, q, servos, duration, record):
        m, d = self.model, self.data
        dt = m.opt.timestep
        # where it rests, in the gripper's frame (to compare placements)
        g = m.body("gripper").id
        rest = d.xmat[g].reshape(3, 3).T @ (d.xpos[self.ball_body] - d.xpos[g])
        throw = q.copy()
        throw[:4] = counts_to_angles({**pose, **goal}, self.calibrated)[:4]
        result = {"ok": True, "rest_in_gripper_m": rest, "release_t": None, "landing": None,
                  "lowest_gripper_m": np.inf, "release_velocity": None, "release_position": None,
                  "touched": set(), "min_mount_distance_m": self.mount_distance()}
        trace = {"t": [], "ball": [], "qpos": []}
        t = 0.0
        while t < duration:
            self._step(servos, throw)
            t += dt
            touching = self._ball_contacts()
            result["touched"] |= touching - {0}
            if round(t / dt) % MOUNT_CHECK_EVERY == 0:
                result["min_mount_distance_m"] = min(result["min_mount_distance_m"], self.mount_distance())
            result["lowest_gripper_m"] = min(result["lowest_gripper_m"], self.clearance.lowest(d))
            if touching & self.jaw_bodies:
                result["release_t"] = t
                result["release_position"] = d.xpos[self.ball_body].copy()
                result["release_velocity"] = d.qvel[self.ball_v:self.ball_v + 3].copy()
            if self.cup_body in touching:
                cup = self.cup_body
                result["release_in_cup_m"] = d.xmat[cup].reshape(3, 3).T @ (
                    d.xpos[self.ball_body] - d.xpos[cup])
            if record:
                trace["t"].append(t)
                trace["ball"].append(d.xpos[self.ball_body].copy())
                trace["qpos"].append(d.qpos[:6].copy())
            if self._touches_table():
                result["landing"] = d.xpos[self.ball_body][:2].copy()
                result["landing_t"] = t
                break
        result["touched"] = sorted(m.body(b).name for b in result["touched"])
        if record:
            result["trace"] = {k: np.array(v) for k, v in trace.items()}
        return result

    def _touches_table(self):
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if {c.geom1, c.geom2} == {self.table, self.ball_geom}:
                return True
        return False
