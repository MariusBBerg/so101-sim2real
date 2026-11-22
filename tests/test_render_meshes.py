"""sim/render_meshes.py: simplified visual meshes keep their silhouettes (a first version shredded them: STL vertices
not merged; the aggressive settings tore holes)."""

import mujoco
import numpy as np

from sim.pickup_model import pickup_spec
from sim.render_meshes import simplify_visual_meshes
from sim.throw_model import counts_to_angles


def test_silhouettes_unchanged_and_fewer_faces():
    original = pickup_spec(cup_collision="coarse").compile()
    spec = pickup_spec(cup_collision="coarse")
    report = simplify_visual_meshes(spec)
    simple = spec.compile()
    before, after = sum(v[0] for v in report.values()), sum(v[1] for v in report.values())
    assert after < 0.6 * before
    renderers = [mujoco.Renderer(m, 240, 320) for m in (original, simple)]
    for r in renderers:
        r.enable_segmentation_rendering()
    datas = [mujoco.MjData(m) for m in (original, simple)]
    ious = []
    for counts in ({1: 1375, 2: 1814, 3: 2615, 4: 2827, 5: 1948, 6: 2600}, {1: 1500, 2: 1300, 3: 2400, 4: 2000, 5: 2300, 6: 3100}):
        for m, d in zip((original, simple), datas):
            d.qpos[:6] = counts_to_angles(counts, calibrated=True)
            mujoco.mj_kinematics(m, d)                 # each with its own model: mesh offsets differ
        for distance, azimuth, elevation in ((0.6, 140, -20), (0.25, 200, -40)):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = datas[0].xpos[original.body("gripper").id]
            cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
            bodies = []
            for r, m, d in zip(renderers, (original, simple), datas):
                r.update_scene(d, camera=cam)
                seg = r.render()[:, :, 0]
                bodies.append(np.where(seg >= 0, m.geom_bodyid[np.clip(seg, 0, None)], -1))
            for body in range(1, original.nbody):
                a, b = bodies[0] == body, bodies[1] == body
                if a.sum() + b.sum() >= 200:
                    ious.append((a & b).sum() / (a | b).sum())
    assert min(ious) > 0.98, min(ious)
