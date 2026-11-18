"""Locked target layout in mm relative to the base footprint's front tangent and centreline."""

from dataclasses import dataclass

import numpy as np

import config

SESSION = config.DATA_DIR / "kinematic_calibration" / "session.json"
PROTOCOL = "fixed-tip-and-jaw-vector-v1"
FRONT_X_MM = 64.635
SOLE_Z_MM = -2.400
MARKS = {"A": (120, -66), "B": (135, 55), "C": (176, -27), "D": (190, 52),
         "E": (143, -20), "F": (166, 78)}
# Vector from fixed to moving tip (mm). Free placement of the ruler's origin.
VECTORS = {"J1": (0, 0, 25), "J2": (0, 60, 0), "J3": (45, 0, 0), "J4": (0, -40, 0)}


@dataclass(frozen=True)
class Observation:
    name: str
    split: str
    hint: str

    @property
    def is_jaw(self):
        return self.name in VECTORS

    def target(self, height_mm):
        if self.is_jaw:
            return np.array(VECTORS[self.name], dtype=float)
        u, y = MARKS[self.name[0]]
        return np.array([FRONT_X_MM + u, y, SOLE_Z_MM + height_mm])


OBSERVATIONS = [
    Observation(letter + str(n), "check" if letter in "EF" else "fit", hint)
    for letter in MARKS for n, hint in enumerate(
        ("shaft shallow, roll toward one side", "shaft steep, roll toward the other side"), 1)
] + [Observation(key, "check" if key == "J4" else "fit", hint) for key, hint in zip(
    VECTORS, ("moving tip 25 mm above fixed", "moving tip 60 mm left (+Y) of fixed",
              "moving tip 45 mm forward (+X) of fixed", "moving tip 40 mm right (-Y) of fixed"))]
