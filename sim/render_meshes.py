"""Simplified visual meshes for rendering-only models (Step 5c.2 renderer; LAB_NOTES 2026-11-22: the render time is
the arm meshes' ~300k triangles, drawn twice with shadows).

simplify_visual_meshes(spec) replaces, in an UNCOMPILED spec, the mesh of every visual-only geom (contype = conaffinity
= 0) by a decimated copy (fast-simplification via trimesh). Colliding geoms keep their meshes. The decimation works on
the SOURCE vertices (the STL file, or the spec's own vertices), so MuJoCo's compile-time re-centring places the
simplified mesh where the original was.

Use it ONLY for models that are rendered and never stepped: a visual mesh can carry mass (sim/pickup_model.py puts
the wrist camera's 30 g on one), so the same edit in a physics model would change the physics.
"""

from pathlib import Path

import mujoco
import numpy as np
import trimesh

AGGRESSION = 0          # fast-simplification "agg": 0 = careful. 3 and 9 cut more faces but tore holes in the CAD meshes
                        # (per-body silhouette IoU min 0.75 / 0.63 vs 0.993 at 0; LAB_NOTES 2026-11-22)


def _source(spec, mesh):
    """(vertices (n, 3), faces (m, 3)) of a spec mesh, in its source frame, before scale."""
    if len(mesh.uservert):
        vertices = np.asarray(mesh.uservert, float).reshape(-1, 3)
        faces = np.asarray(mesh.userface, int).reshape(-1, 3)
        return vertices, faces
    path = Path(spec.modelfiledir) / spec.meshdir / mesh.file
    loaded = trimesh.load(path, force="mesh", process=False)
    return np.asarray(loaded.vertices, float), np.asarray(loaded.faces, int)


def simplify_visual_meshes(spec, keep=0.1, min_faces=500):
    """Decimate the meshes of visual-only geoms to `keep` of their faces (never below min_faces). In place; returns
    {mesh name: (faces before, faces after)}."""
    visual_meshes = {g.meshname for g in spec.geoms
                     if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 0 and g.conaffinity == 0}
    colliding_meshes = {g.meshname for g in spec.geoms
                        if g.type == mujoco.mjtGeom.mjGEOM_MESH and not (g.contype == 0 and g.conaffinity == 0)}
    report, renamed = {}, {}
    for mesh in list(spec.meshes):
        if mesh.name not in visual_meshes:
            continue
        vertices, faces = _source(spec, mesh)
        if len(faces) <= min_faces:
            continue
        target = max(min_faces, int(len(faces) * keep))
        # process=True merges duplicate vertices: STL files store each triangle with its own 3 vertex copies (a
        # "triangle soup"); decimating that unmerged shreds the mesh (seen, 2026-11-22).
        source = trimesh.Trimesh(vertices, faces, process=True)
        # The careful setting stops early on these CAD meshes (~47 % of the faces kept at keep=0.1; repeated passes
        # gained only ~10 % more): the face target is usually not reached.
        simple = source.simplify_quadric_decimation(face_count=target, aggression=AGGRESSION)
        name = mesh.name + "_render"
        new = spec.add_mesh(name=name, uservert=np.asarray(simple.vertices, float).ravel(),
                            userface=np.asarray(simple.faces, np.int32).ravel(), scale=mesh.scale)
        new.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL   # robust for a decimated (maybe open) surface
        renamed[mesh.name] = name
        report[mesh.name] = (len(faces), len(simple.faces))
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 0 and g.conaffinity == 0 and g.meshname in renamed:
            g.meshname = renamed[g.meshname]
    for name in renamed:
        if name not in colliding_meshes:          # the original stays only if a colliding geom still uses it
            spec.delete(spec.mesh(name))
    return report
