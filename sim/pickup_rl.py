"""Step 6: the recurrent pickup actor (plans/step6_rl_pickup.md): its 42 inputs, the truth the simulated sensors need,
and the GRU itself.

Inputs (42, all real-arm legal; the same function builds them in sim and on the arm):
    wrist.pt (4): rel_cup_xyz / 0.10, p_vis
    c920 (5): sim/pickup_e2e.c920_input layout (x, y normalized as c920.pt's head, p, fresh, age)
    proprio from the encoders' kinematics (33): enc (6), qvel*0.1 (6), (goal-2048)/1000 (6), the cup seat point in
        the C920's normalized frame (x, y as c920_input, z*10) (3), cup rotation columns cr[:,0] and cr[:,2] (6),
        q_goal - enc (6). No previous action (5c-B's copycat finding).
The seat point uses the C920's frame so the GRU can compare the cup and the C920 ball directly.

The GRU is written once over an array module xp (numpy for the CPU eval and the real arm, jax.numpy for PPO); its
weights are torch.nn.GRU's (gate order r, z, n), so the SFT model trained in torch exports unchanged. Parity:
tests/test_pickup_rl.py.
"""

import numpy as np

# sim.pickup_vision (BALL_X0 ...) imports torch: imported inside the functions that need it, so the GPU training image
# (experiments/rl_pickup/modal_ppo.py) needs only JAX, MuJoCo and numpy.

OBS_DIM = 42
N_ACT = 6
EMBED = 128
HIDDEN = 128
WRIST_SCALE_M = 0.10
SL_WRIST = slice(0, 4)
SL_C920 = slice(4, 9)


def c920_vec(x_cm, y_cm, p, fresh, age):
    """The simulated C920 stream (sim/sensor_model.c920_step) in sim/pickup_e2e.c920_input's layout."""
    from sim.pickup_e2e import C920_AGE_MAX
    from sim.pickup_vision import BALL_X0, BALL_XS, BALL_YS
    return np.array([(x_cm - BALL_X0) / BALL_XS, y_cm / BALL_YS, p, fresh, min(age, C920_AGE_MAX) / C920_AGE_MAX],
                    np.float32)


def seat_c920_frame(seat_world):
    """The cup seat point (world m) -> (x, y) normalized as c920_input, z * 10."""
    import config
    from sim.pickup_vision import BALL_X0, BALL_XS, BALL_YS
    from sim.throw_frame import to_ruler
    xy = to_ruler(np.asarray(seat_world[:2], float))
    x_cm, y_cm = (xy[0] - config.THROW_F3_EDGE_X) * 100, xy[1] * 100
    return np.array([(x_cm - BALL_X0) / BALL_XS, y_cm / BALL_YS, seat_world[2] * 10])


class ActorInputs:
    """Builds the 42 inputs from (wrist output, c920_input vector, encoders, qvel, goal counts). numpy, CPU."""

    def __init__(self, model, rest):
        import mujoco
        from sim.throw_cup import CUP_BODY
        self._mj = mujoco
        self.model, self.kin = model, mujoco.MjData(model)
        self.cup = model.body(CUP_BODY).id
        self.rest = np.asarray(rest, float)

    def __call__(self, wrist_rel, wrist_p, c920_in, enc, qvel, goal):
        from sim.throw_model import counts_to_angles
        self.kin.qpos[:6] = enc
        self._mj.mj_kinematics(self.model, self.kin)
        cr = self.kin.xmat[self.cup].reshape(3, 3)
        seat = self.kin.xpos[self.cup] + cr @ self.rest
        q_goal = counts_to_angles({m + 1: float(v) for m, v in enumerate(goal)}, calibrated=True)
        return np.r_[np.asarray(wrist_rel) / WRIST_SCALE_M, wrist_p, c920_in, enc, np.asarray(qvel) * 0.1,
                     (np.asarray(goal) - 2048.0) / 1000.0, seat_c920_frame(seat), cr[:, 0], cr[:, 2],
                     q_goal - enc].astype(np.float32)


def sensor_truth(env, const):
    """What the simulated sensors need from a PickupCPU env's PHYSICAL state (privileged, sim only):
    (ball in the cup seat frame, ball in the wrist camera frame, lifted, ball cm (Step 4 frame), cup-over distance,
    ball height above the table)."""
    from sim.pickup_scene import PickupScene
    from sim.sensor_model import LIFTED_Z, wrist_cam_frame
    d = env.data
    cr = d.xmat[env.cup].reshape(3, 3)
    seat = d.xpos[env.cup] + cr @ const["rest"]
    ball = d.xpos[env.ball]
    mount = env.model.body("camera_mount").id
    ball_cam = wrist_cam_frame(d.xpos[mount], d.xmat[mount].reshape(3, 3), ball)
    from sim.throw_model import BALL_RADIUS
    return (cr.T @ (ball - seat), ball_cam, bool(d.xpos[env.cup][2] > LIFTED_Z),
            np.array(PickupScene._cm(ball[:2])), float(np.linalg.norm(seat[:2] - ball[:2])),
            float(ball[2] - BALL_RADIUS))


# ---------------------------------------------------------------------------------------------------------------
# The GRU actor: obs -> (x - mean) / std -> Linear(42, 128) + tanh -> GRU(128) -> [h, emb] -> Linear(256, 128) + tanh
# -> Linear(128, 7): 6 action means (linear) + done logit.
# The action head is linear, clipped to [-1, 1] only when executed (ActorNP.step; the envs clip too), as
# ppo_pickup.py / run8_final.pkl: PickupExpert's labels sit at exactly +-1 on 17.5 % of entries (76 % of steps have
# one), which a tanh head can only fit by saturating, leaving PPO almost no gradient there.

def actor_step(xp, W, h, obs):
    """One step. W: dict of arrays (export_torch's names); h (..., HIDDEN); obs (..., OBS_DIM).
    Returns (action mean (..., 6), unclipped; done logit (...); new h)."""
    x = (obs - W["obs_mean"]) / W["obs_std"]
    emb = xp.tanh(x @ W["in_w"].T + W["in_b"])
    gi = emb @ W["gru_wih"].T + W["gru_bih"]
    gh = h @ W["gru_whh"].T + W["gru_bhh"]
    H = h.shape[-1]
    r = 1 / (1 + xp.exp(-(gi[..., :H] + gh[..., :H])))
    z = 1 / (1 + xp.exp(-(gi[..., H:2 * H] + gh[..., H:2 * H])))
    n = xp.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
    h = (1 - z) * n + z * h
    y = xp.tanh(xp.concatenate([h, emb], axis=-1) @ W["h1_w"].T + W["h1_b"]) @ W["h2_w"].T + W["h2_b"]
    return y[..., :N_ACT], y[..., N_ACT], h


def load_actor(path):
    with np.load(path) as f:
        return {k: f[k].astype(np.float32) for k in f.files}


class ActorNP:
    """Step-by-step numpy actor for the CPU eval and the real arm (keeps the GRU state)."""

    def __init__(self, path_or_weights):
        self.W = load_actor(path_or_weights) if not isinstance(path_or_weights, dict) else path_or_weights
        self.reset()

    def reset(self):
        self.h = np.zeros(self.W["gru_whh"].shape[1], np.float32)

    def step(self, obs):
        a, done_logit, self.h = actor_step(np, self.W, self.h, np.asarray(obs, np.float32))
        return np.clip(a, -1.0, 1.0).astype(float), float(1 / (1 + np.exp(-done_logit)))


def torch_actor():
    """The same network in torch (SFT). Returns an nn.Module with forward(obs (B, T, 42), h0) -> (a, done_logit, h)."""
    import torch
    import torch.nn as nn

    class Actor(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("obs_mean", torch.zeros(OBS_DIM))
            self.register_buffer("obs_std", torch.ones(OBS_DIM))
            self.inp = nn.Linear(OBS_DIM, EMBED)
            self.gru = nn.GRU(EMBED, HIDDEN, batch_first=True)
            self.h1 = nn.Linear(HIDDEN + EMBED, 128)
            self.h2 = nn.Linear(128, N_ACT + 1)

        def forward(self, obs, h0=None):
            emb = torch.tanh(self.inp((obs - self.obs_mean) / self.obs_std))
            hs, h = self.gru(emb, h0)
            y = self.h2(torch.tanh(self.h1(torch.cat([hs, emb], dim=-1))))
            return y[..., :N_ACT], y[..., N_ACT], h

    return Actor()


def export_torch(net):
    """torch Actor -> dict of float32 arrays (actor_step's names)."""
    g = lambda t: t.detach().cpu().numpy().astype(np.float32)    # noqa: E731
    return {"obs_mean": g(net.obs_mean), "obs_std": g(net.obs_std), "in_w": g(net.inp.weight), "in_b": g(net.inp.bias),
            "gru_wih": g(net.gru.weight_ih_l0), "gru_whh": g(net.gru.weight_hh_l0), "gru_bih": g(net.gru.bias_ih_l0),
            "gru_bhh": g(net.gru.bias_hh_l0), "h1_w": g(net.h1.weight), "h1_b": g(net.h1.bias),
            "h2_w": g(net.h2.weight), "h2_b": g(net.h2.bias)}


class SeatedRule:
    """Step 6 handoff rule without the learned done head (LAB_NOTES Step 6, seated-ball rule; real runner and sim
    checks share this code). Per 30 Hz step, from what the real arm has:
      pose ok  = from the ENCODERS' kinematics: cup tilt <= tilt_max_deg, the cup's seat point (where a seated ball's
                 centre sits) >= height_min above the table (ball radius subtracted), and the MEASURED jaw >= jaw_min
                 (released, not still pinching); and, when the commanded goal is given, its tilt <= tilt_max_deg too
                 (not firing on the way down while the policy already commands a dump);
      wrist ok = wrist.pt p >= p_min and |rel_cup| < rel_max (the ball at the seat).
    Fires (once) when the current frame's pose is ok and at least `need` of the last `window` frames had pose ok AND
    wrist ok.
    The first real version (session 20261123_182017) checked the jaw GOAL and only the measured tilt: it fired with the
    jaw still pinching (measured 2412-2491 vs goal ~3150; T04 dropped when the handoff snapped it open) and on the way
    down (measured 15-20 deg, commanded 30-34 deg; T02, T06 poured out). Both fixed here."""

    def __init__(self, model, rest, window=10, need=5, p_min=0.8, rel_max=0.03, tilt_max_deg=20.0, height_min=0.06,
                 jaw_min=2900):
        import mujoco
        from sim.throw_cup import CUP_BODY
        self._mj, self.model, self.kin = mujoco, model, mujoco.MjData(model)
        self.cup = model.body(CUP_BODY).id
        self.rest = np.asarray(rest, float)
        self.window, self.need, self.p_min, self.rel_max = window, need, p_min, rel_max
        self.tilt_max_deg = tilt_max_deg
        self.height_min, self.jaw_min = height_min, jaw_min
        self.reset()

    def reset(self):
        self.hist, self.fired = [], False

    def _cup(self, q):
        self.kin.qpos[:6] = q
        self._mj.mj_kinematics(self.model, self.kin)
        cr = self.kin.xmat[self.cup].reshape(3, 3)
        return cr, self.kin.xpos[self.cup] + cr @ self.rest

    def tilt_deg(self, q):
        cr, _ = self._cup(q)
        return float(np.degrees(np.arccos(np.clip(cr[2, 2], -1, 1))))

    def pose(self, enc, goal_counts=None):
        """(pose ok, measured tilt deg, seat height above the table m, measured jaw counts) from the encoders, plus
        the commanded goal's tilt when goal_counts is given."""
        from sim.throw_model import BALL_RADIUS, counts_to_angles, gripper_count_to_rad
        tilt = self.tilt_deg(enc)
        _, seat = self._cup(enc)
        height = float(seat[2] - BALL_RADIUS)
        g0 = gripper_count_to_rad(0.0)
        jaw = float((enc[5] - g0) / (gripper_count_to_rad(1.0) - g0))
        ok = tilt <= self.tilt_max_deg and height >= self.height_min and jaw >= self.jaw_min
        if goal_counts is not None:
            q_goal = counts_to_angles({m + 1: float(goal_counts[m]) for m in range(6)}, calibrated=True)
            ok = ok and self.tilt_deg(q_goal) <= self.tilt_max_deg
        return bool(ok), tilt, height, jaw

    def update(self, enc, wrist_rel, wrist_p, goal_counts=None):
        """One step: enc = the measured joint angles (rad, the jaw included); goal_counts = the goal about to be
        commanded (optional). Returns True on the step the rule fires (only once per attempt)."""
        pose_ok = self.pose(enc, goal_counts)[0]
        wrist_ok = wrist_p >= self.p_min and float(np.linalg.norm(wrist_rel)) < self.rel_max
        self.hist = (self.hist + [pose_ok and wrist_ok])[-self.window:]
        if self.fired or not pose_ok or sum(self.hist) < self.need:
            return False
        self.fired = True
        return True
