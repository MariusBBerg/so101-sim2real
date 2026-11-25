"""Step 7: choose the frozen v7a throw's target for a measured object (plans/step7_multi_object.md, Phase 2 item 3).

v7a (policies/gpu_throw_v7a/seed2.npz) was trained and validated on the ball only; there is no object-aware throw
policy. So v7a stays frozen and only its target input changes. For a bowl at `line_cm`, the ball's target is
`policy_target_cm(line_cm)` (the aim table, calibrated on the real arm). The multi-object throw sim
(sim/multi_object_throw_mjx.py) rolls v7a, closed loop, for:
  - the reference: the Step 4 ball (legacy_episode: exact Step 4 parity) at the ball's target;
  - the object, for every planned target and all 4 shapes (the shape is not measured), with the measured mass and size.
The chosen target is the one whose simulated landing (one known shape, or the median over the unknown shape's
candidates that landed) is closest to the ball reference's landing.
This is a RELATIVE correction: the sim's absolute landing bias is shared by ball and object and cancels; what remains
is the sim's estimate of how mass, size and drag change v7a's throw.

Untested assumptions, logged with every solve: drag coefficients per shape (textbook values below, not measured);
the sim's object release physics. With an unknown shape the spread over shapes is reported as its uncertainty; a
target counts only if >= 3 of the 4 shapes land there (a shape that does not land predicts a failed throw).
Only the planned targets (screened goal sequences in the throw plan) can be chosen; a correction past them is refused.
"""

import jax
import jax.numpy as jnp
import numpy as np

from experiments.throw.rl_real_plan import ruler_x
from sim import throw_env_mjx as T
from sim.multi_object_model import SHAPES, make_object
from sim.multi_object_throw_mjx import OBJECT_MASS_KG, MultiObjectThrowMJX

DRAG_CD = {"sphere": 0.47, "box": 1.05, "cylinder": 0.82, "capsule": 0.60}   # textbook bluff-body values (assumed)
MAX_MISMATCH_CM = 2.0          # refuse if no planned target brings the median landing this close to the reference


def _policy_mean(layers, obs):
    x = obs
    for w, b in layers[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = layers[-1]
    return jnp.clip(x @ w + b, -1.0, 1.0)


class ThrowSolver:
    def __init__(self, policy_path, planned_targets_cm):
        self.env = env = MultiObjectThrowMJX()
        with np.load(policy_path) as f:
            self.layers, i = [], 0
            while f"pi_w{i}" in f:
                self.layers.append((jnp.asarray(f[f"pi_w{i}"]), jnp.asarray(f[f"pi_b{i}"])))
                i += 1
        self.targets = sorted(int(t) for t in planned_targets_cm)
        self.base = env.sample_episode(jax.random.PRNGKey(0))
        reset = jax.vmap(env.reset_from, in_axes=(0, None))
        step = jax.vmap(env.step_with_noise, in_axes=(0, 0, None))
        n_steps = env.steps + T.FLIGHT_STEPS
        noise = jnp.zeros(6)

        @jax.jit
        def rollout(episodes):
            states, obs = reset(episodes, noise)
            n = obs.shape[0]

            def body(carry, _):
                states, obs, done, landing, outcome = carry
                action = _policy_mean(self.layers, obs[:, :18])           # v7a reads the Step 4 inputs only
                action = jnp.concatenate([action, jnp.zeros((n, env.action_dim - action.shape[1]))], axis=1)
                states, obs, _, term, _, info = step(states, action, noise)
                first = term & ~done
                landing = jnp.where(first[:, None], info["landing"], landing)
                outcome = jnp.where(first, info["outcome"], outcome)
                return (states, obs, done | term, landing, outcome), None

            init = (states, obs, jnp.zeros(n, bool), jnp.zeros((n, 2)), jnp.zeros(n, jnp.int32))
            (_, _, _, landing, outcome), _ = jax.lax.scan(body, init, None, length=n_steps)
            return landing, outcome

        self.rollout = rollout

    def _throw(self, target_cm):
        return self.base.throw._replace(jaw_friction=jnp.array(1.0), joint_friction=jnp.ones(6),
                                        acceleration=jnp.array(1.0), bounce=jnp.array(False), seat=jnp.array(0),
                                        target_x=jnp.array(ruler_x(target_cm)))

    def object_episode(self, shape, mass_kg, extents_m, target_cm):
        """Upright primitive: the longest measured extent is its height (sphere: the mean extent is its diameter)."""
        ext = np.sort(np.asarray(extents_m, float))
        i = SHAPES.index(shape)
        extent = float(ext.mean()) if shape == "sphere" else float(ext[-1])
        aspect = 1.0 if shape == "sphere" else float(np.clip(ext[-1] / max(ext[0], 1e-3), 1.0, 1.8))
        obj = make_object(i, extent, aspect, float(mass_kg), DRAG_CD[shape])
        return self.base._replace(throw=self._throw(target_cm), obj=obj, yaw=jnp.array(0.0),
                                  slide=jnp.array(0.55), roll=jnp.array(0.0003))

    def solve(self, mass_kg, extents_m, ball_target_cm, shape=None):
        """shape: one of SHAPES, or None (unknown: all 4). -> dict: chosen target (or None = refuse), per-target
        landing, shape spread, reference landing."""
        shapes = SHAPES if shape is None else (shape,)
        need = len(shapes) if shape is not None else 3
        notes = []
        if not OBJECT_MASS_KG[0] <= mass_kg <= OBJECT_MASS_KG[1]:
            notes.append(f"mass {mass_kg * 1000:.1f} g outside the sim's {OBJECT_MASS_KG[0] * 1000:.0f}-"
                         f"{OBJECT_MASS_KG[1] * 1000:.0f} g: clipped")
            mass_kg = float(np.clip(mass_kg, *OBJECT_MASS_KG))
        episodes = [self.env.legacy_episode(self._throw(ball_target_cm))]
        index = []
        for t in self.targets:
            for sh in shapes:
                episodes.append(self.object_episode(sh, mass_kg, extents_m, t))
                index.append((t, sh))
        batch = jax.tree.map(lambda *xs: jnp.stack(xs), *episodes)
        landing, outcome = jax.device_get(self.rollout(batch))
        x_cm = (np.asarray(landing)[:, 0] - ruler_x(0)) * 100                 # cm from the base edge
        landed = np.asarray(outcome) == T.CODE["landed"]
        if not landed[0]:
            return {"target_cm": None, "why": f"reference ball throw did not land ({T.OUTCOMES[outcome[0]]})",
                    "notes": notes}
        ref = float(x_cm[0])
        rows, codes = {}, {}
        for k, (t, sh) in enumerate(index, start=1):
            rows.setdefault(t, {})[sh] = float(x_cm[k]) if landed[k] else None
            codes.setdefault(t, {})[sh] = T.OUTCOMES[int(outcome[k])]
        table = {}
        for t, by_shape in rows.items():
            ok = [v for v in by_shape.values() if v is not None]
            table[t] = {"by_shape": by_shape, "outcomes": codes[t], "landed": len(ok),
                        "median_cm": float(np.median(ok)) if ok else None,
                        "spread_cm": float(max(ok) - min(ok)) if ok else None}
        usable = [t for t, r in table.items() if r["landed"] >= need]
        if not usable:
            return {"target_cm": None, "why": f"no planned target where >= {need} of {len(shapes)} shapes land",
                    "reference_cm": ref,
                    "table": table, "notes": notes}
        best = min(usable, key=lambda t: abs(table[t]["median_cm"] - ref))
        mismatch = table[best]["median_cm"] - ref
        result = {"target_cm": best, "ball_target_cm": ball_target_cm, "reference_cm": ref,
                  "predicted_cm": table[best]["median_cm"], "mismatch_cm": mismatch,
                  "shape_spread_cm": table[best]["spread_cm"], "shape": shape or "unknown", "mass_kg": mass_kg,
                  "extents_m": np.asarray(extents_m, float).tolist(), "table": table, "notes": notes,
                  "drag_cd_assumed": DRAG_CD}
        if abs(mismatch) > MAX_MISMATCH_CM:
            result.update(target_cm=None, why=f"best planned target {best} cm still {mismatch:+.1f} cm off the ball "
                                              f"reference (> {MAX_MISMATCH_CM} cm): outside the planned targets")
        return result
