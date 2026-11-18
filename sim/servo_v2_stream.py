"""Stand-alone v2 for a stream of absolute goals, with fixed neighbours (counts, s)."""

import math

from sim.fitted_servo import COUNTS_TO_RAD
from sim.servo_model_v2 import DT, FITTED


class StreamServo:
    def __init__(self, load, p_gain, initial_goal, initial_position, params=FITTED):
        self.load = load
        self.p_gain = p_gain
        self.params = params
        self.reference = float(initial_goal)
        self.reference_speed = 0.0
        self.position = float(initial_position)
        self.speed = 0.0

    def _advance_reference(self, goal, dt):
        """Integrate both constant-acceleration arcs, including a switch within dt."""
        r, v, a = self.reference, self.reference_speed, self.params.acceleration
        stop = r + v * abs(v) / (2 * a)
        direction = 1 if goal >= stop else -1
        peak = math.sqrt(max(0, a * direction * (goal - r) + v * v / 2))
        first = max(0, (peak - direction * v) / a)
        second = peak / a
        if first + second <= dt:
            self.reference, self.reference_speed = float(goal), 0.0
            return
        t1 = min(dt, first)
        t2 = dt - t1
        accel = direction * a
        r += v * t1 + accel * t1**2 / 2
        v += accel * t1
        self.reference = r + v * t2 - accel * t2**2 / 2
        self.reference_speed = v - accel * t2

    def step(self, goal, dt=DT):
        """Apply the goal for one tick. Return the resulting joint position."""
        if dt <= 0:
            raise ValueError("Physics timestep must be positive")
        p, load = self.params, self.load
        angle = (self.position - load.origin) * COUNTS_TO_RAD
        gravity = load.gravity_cos * math.cos(angle) + load.gravity_sin * math.sin(angle)
        drive = p.stiffness * (self.p_gain / 16) * (self.reference - self.position) * COUNTS_TO_RAD
        mass = load.link_inertia * COUNTS_TO_RAD
        impulse = mass * self.speed + dt * (drive + gravity)
        friction = dt * (p.friction + p.load_friction * abs(gravity))
        net = math.copysign(max(0.0, abs(impulse) - friction), impulse)
        self.speed = net / (mass + dt * p.damping * COUNTS_TO_RAD)
        self.position += dt * self.speed
        self._advance_reference(goal, dt)
        return self.position
