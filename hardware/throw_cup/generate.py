"""Regenerate the print STL from the repo root with python -m hardware.throw_cup.generate."""

import struct
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from config import THROW_CUP
from hardware.throw_cup.geometry import make_mesh

OUT = Path(__file__).with_name("so101_throw_cup.stl")


def validate(vertices, faces):
    assert len(np.unique(vertices, axis=0)) == len(vertices), "Duplicated vertex after export quantization"
    triangles = vertices[faces].astype(np.float64)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    assert (lengths > 1e-10).all(), lengths.min()
    directed_edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, inverse, counts = np.unique(np.sort(directed_edges, axis=1), axis=0,
                                       return_inverse=True, return_counts=True)
    assert (counts == 2).all(), np.bincount(counts)
    assert np.all(np.bincount(inverse, (directed_edges[:, 0] < directed_edges[:, 1]).astype(float)) == 1)
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices), len(vertices)))
    assert connected_components(graph, directed=False)[0] == 1
    assert len(vertices) - len(edges) + len(faces) == 2 - 2 * len(THROW_CUP["tie_centres_mm"])
    volume = np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])).sum() / 6
    assert volume > 0 and np.isfinite(volume)
    grams = volume * THROW_CUP["pla_density_kg_m3"] * 1e-6
    print("Triangles", len(faces), "size mm", (vertices.max(0) - vertices.min(0)).round(3))
    print("Volume mm^3", round(volume), "solid PLA grams", round(grams, 1))
    return normals / lengths[:, None]


def stl(vertices, faces, normals):
    records = np.zeros(len(faces), dtype=[("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attr", "<u2")])
    records["normal"] = normals
    records["points"] = vertices[faces]
    opening, depth = THROW_CUP["opening_diameter_mm"], THROW_CUP["depth_mm"]
    header = f"SO-101 fixed-jaw throw cup | millimeters | {opening:g} mm x {depth:g} mm bowl | two tie tunnels"
    OUT.write_bytes(header.encode("ascii")[:80].ljust(80, b" ") + struct.pack("<I", len(faces)) + records.tobytes())


if __name__ == "__main__":
    vertices, faces = make_mesh()
    normals = validate(vertices, faces)
    stl(vertices, faces, normals)
