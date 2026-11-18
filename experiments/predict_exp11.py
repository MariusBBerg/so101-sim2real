"""Offline, deterministic batch registration. Run with python -m experiments.predict_exp11."""

from collections import deque
import hashlib
import json
import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np

import config
from experiments.pan_step_sim import counts_to_sim_angles
from sim.fitted_servo import ArmServos as V1, COUNTS_TO_RAD, MODEL_PATH, load_params
from sim.servo_model_v2 import DT
from sim.servo_v2 import ArmServos as V2

SOURCE = "eb46c29"  # committed commands, logger and Exp 11 freeze entry
BATCH = "batch1"
ROOT = Path("data/stream_test")
SAMPLE_DT = 0.005
RAMP_SPEED = 200.0


def git(*args):
    return subprocess.check_output(["git", *args], cwd=config.ROOT)


class Forecast:
    def __init__(self, version, ready, p):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)
        self.zero = counts_to_sim_angles(dict.fromkeys(range(1, 7), 0))
        # Unmeasured torque-on roll and gripper angles: use the nominal sim hold.
        self.held = np.rint(-self.zero[4:] / COUNTS_TO_RAD)
        pose = self.angles(ready)
        gains = np.array([p] * 4 + [32, 32])
        if version == "v1":
            params = load_params()
            self.servo = V1(self.model, range(6), gains, params)
            delay = round(params["delay_s"] / DT)
            self.queue = deque([pose.copy() for _ in range(delay)])
        else:
            self.servo = V2(self.model, range(6), gains)
            self.servo.reset(pose)
            self.queue = deque()
        self.data.qpos[:] = pose
        mujoco.mj_forward(self.model, self.data)

    def angles(self, goal):
        return self.zero + COUNTS_TO_RAD * np.r_[goal, self.held]

    def counts(self):
        return (self.data.qpos - self.zero) / COUNTS_TO_RAD

    def tick(self, target):
        if self.queue:
            self.queue.append(target)
            target = self.queue.popleft()
        self.servo.update_pose(self.model, self.data)
        self.data.ctrl[:] = self.servo.torque(target, self.data.qpos, self.data.qvel)
        mujoco.mj_step(self.model, self.data)

    def play(self, goals, rate, duration):
        targets = [self.angles(g) for g in goals]
        times = np.arange(math.ceil(duration / DT - 1e-10) + 1) * DT
        q = np.empty((len(times), 6))
        q[0] = self.counts()
        for i, t in enumerate(times[:-1]):
            self.tick(targets[min(int(t * rate + 1e-10), len(targets) - 1)])
            q[i + 1] = self.counts()
        return times, q


def registration():
    revision = git("rev-parse", SOURCE).decode().strip()
    paths = git("ls-tree", "-r", "--name-only", revision, str(ROOT / "commands")).decode().splitlines()
    commands = {}
    for path in paths:
        if not path.endswith(".json"):
            continue
        raw = git("show", f"{revision}:{path}")
        c = json.loads(raw)
        key = f"{c['batch']}/{c['name']}"
        if path != str(ROOT / "commands" / (key + ".json")):
            raise ValueError(path)
        commands[key] = c, hashlib.sha256(raw).hexdigest()
    order = sorted(commands, key=lambda k: (k.split("/")[0], commands[k][0]["kind"] == "policy", k))
    if not any(commands[k][0]["batch"] == BATCH for k in order):
        raise ValueError("No committed files for batch")
    first = commands[order[0]][0]
    ready = np.array(first["start"])  # first batch starts at ready
    sims = {name: Forecast(name, ready, first["p_gain"]) for name in ("v1", "v2")}
    for sim in sims.values():
        sim.play([ready], 30, 2.0)
    previous = ready
    result = {"source_commit": revision, "batch": BATCH, "order": order,
              "joint_ids": list(range(1, 7)), "position_unit": "absolute encoder counts",
              "nominal_held_counts_5_6": sims["v2"].held.tolist(), "files": {}}
    for key in order:
        c, digest = commands[key]
        rate = c["rate_hz"]
        if c["motors"] != [1, 2, 3, 4] or c["p_gain"] != first["p_gain"]:
            raise ValueError("Unexpected command motors or gain")
        start = np.array(c["start"])
        n = math.ceil(np.max(abs(start - previous)) * rate / RAMP_SPEED)
        ramp = [np.rint(previous + (start - previous) * (k + 1) / n) for k in range(n)]
        end = len(c["goals"]) / rate + c["post_hold_s"]
        grid = np.r_[np.arange(0, end - 1e-10, SAMPLE_DT), end]
        entry = {"command_sha256": digest, "p_gain": c["p_gain"], "t_s": grid.round(9).tolist(),
                 "primary_motors": [c["source"]["motor"]] if c["kind"] == "synthetic" else c["motors"]}
        for name, sim in sims.items():
            if n:
                sim.play(ramp, rate, n / rate)
            sim.play([start], rate, c["pre_hold_s"])
            t, q = sim.play(c["goals"], rate, end)
            entry[name] = np.column_stack([np.interp(grid, t, col) for col in q.T]).round(5).tolist()
        if c["batch"] == BATCH:
            result["files"][key] = entry
        previous = np.array(c["goals"][-1])
    return result


def main():
    out = config.ROOT / ROOT / "predictions" / f"{BATCH}.json"
    result = registration()
    content = (json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n").encode()
    digest = hashlib.sha256(content).hexdigest()
    out.parent.mkdir(exist_ok=True, parents=True)
    for path, payload in [(out, content), (out.with_suffix(".sha256"), (digest + "\n").encode())]:
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"Existing registration differs: {path}")
        else:
            with path.open("xb") as stream:
                stream.write(payload)
    print(BATCH, len(result["files"]), "files", digest)


if __name__ == "__main__":
    main()
