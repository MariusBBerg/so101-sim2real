"""Passive jaw, no servo controller or port. Print predictions; never replace a forecast."""
import json

import mujoco
import numpy as np

import config
from sim.throw_model import ball_ids, counts_to_angles, throw_spec


def predict(pose, depth_mm, mesh_only, lateral_mm=0):
    spec = throw_spec(mesh_only_fixed_finger=mesh_only)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = counts_to_angles(pose, calibrated=True)
    mujoco.mj_forward(model, data)
    # Bake the calibrated arm pose into static bodies. Only the ball is dynamic.
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for joint in list(spec.joints):
        if joint.name == "ball":
            continue
        child = model.joint(joint.name).bodyid[0]
        parent = model.body_parentid[child]
        parent_rotation = data.xmat[parent].reshape(3, 3)
        body = spec.body(model.body(child).name)
        body.pos = parent_rotation.T @ (data.xpos[child] - data.xpos[parent])
        relative = parent_rotation.T @ data.xmat[child].reshape(3, 3)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, relative.ravel())
        body.quat = quat
        spec.delete(joint)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("gripper").id
    rot = data.xmat[body].reshape(3, 3).copy()
    origin = data.xpos[body].copy()
    _, q, _ = ball_ids(model)
    ball = model.geom("ball").id
    finger = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_contype[g]]
    # Local -z points to tip. Distal end of the fixed finger is z ~= -104 mm.
    local = np.array([0., lateral_mm / 1000, -0.104 + depth_mm / 1000])

    def place(height):
        local[0] = height
        data.qpos[q:q+3] = origin + rot @ local
        mujoco.mj_forward(model, data)
        return min(mujoco.mj_geomDistance(model, data, g, ball, 0.1, None) for g in finger)

    low, high = -0.010, 0.060
    if place(low) >= 0 or place(high) <= 0:
        raise ValueError("No supported starting point at this depth")
    for _ in range(24):
        mid = (low + high) / 2
        if place(mid) > 0:
            high = mid
        else:
            low = mid
    place(low)
    last = None
    for _ in range(round(2 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        for contact in data.contact:
            if ball not in contact.geom:
                continue
            other = next(g for g in contact.geom if g != ball)
            if other in finger:
                last = (data.time, rot.T @ (contact.pos - origin))
            else:
                # Secondary support invalidates a clean fixed-finger departure.
                if other != model.geom("table").id:
                    raise ValueError("Ball touched another part")
        if last and data.time - last[0] > 0.06:
            break
    if last is None:
        raise ValueError("No initial fixed-finger contact")
    if data.time - last[0] <= 0.06:
        return {"outcome": "on jaw at 2 s"}
    t, point = last
    # Distal 4 mm counts as the tip; report location so corner exits are visible.
    return {"outcome": "tip" if point[2] <= -0.100 else "side/interior",
            "release_ms": round(1000*t), "last_contact_depth_mm": round(104+1000*point[2], 1),
            "last_contact_lateral_mm": round(1000*point[1], 1)}


def main():
    for label, (wrist, depth) in config.THROW_JAW_CONDITIONS.items():
        pose = {**config.THROW_JAW_POSE, 4: wrist}
        for mesh in (False, True):
            print(label, mesh, json.dumps(predict(pose, depth, mesh)))


if __name__ == "__main__":
    main()
