"""Step 5a.1 (plans/step5_pickup.md): READ-ONLY pose probe. Torque stays off; nothing moves by itself.

Two questions, both measurements (no prediction needed):
1. Where is the real cup compared with the sim? At 4 hand-held poses the script reads the encoders and prints the
   sim's cup opening centre (calibrated mapping, ruler frame). You measure the real one with a ruler and type it.
   Same error at every pose -> base / clamp offset. Error growing with reach -> joint offset or flex.
   Limits: a propped, torque-off arm does not sag like a torque-held one, and a ruler in the air is ~+-0.5 cm.
   Enough to answer "is the cup ~2 cm off?" (Astra's estimate from the 4b frames), not more. The sim's numbers
   are shown only after the measurement is typed; the pose is re-read after measuring to catch drift.
2. Where does the moving jaw touch the cup, and a seated ball? You close the jaw slowly by hand until it just
   touches and press Enter. Sim: ~2129 (cup), ~2456 (ball). Sets the pickup gripper floor (plan 5a.4).

Safety: the script only READS registers (positions, torque flags). It never writes a goal (writing a goal
switches torque on). It refuses to start if any motor has torque on.

Run from the repo root:  .venv/bin/python -m experiments.pickup.pose_probe
Output: data/pickup_pose_probe/<timestamp>.json (new file each run; partial results saved on Ctrl-C).
"""

import json
import time

import mujoco
import numpy as np
import serial

import config
from hardware.throw_cup.geometry import rim
from sim.throw_cup import CUP_BODY, CUP_VISUAL
from sim.throw_env import v7_start
from sim.throw_frame import to_ruler
from sim.throw_model import build_model, counts_to_angles
from so101.servo_bus import BAUDRATE, MOTORS, ServoBus

P = config.PICKUP_POSE_PROBE
# Cup body frame = the CAD frame: bowl axis = z through (0, 0). The opening centre = the axis at the lip's top.
OPENING_MM = float(rim(21)[:, 1].max())


class SimCup:
    """The sim's cup for a pose in counts: opening centre (ruler frame, cm), tilt from level, lowest cup point."""

    def __init__(self):
        self.model = build_model(cup=True)
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body(CUP_BODY).id
        self.geom = self.model.geom(CUP_VISUAL).id
        mesh = self.model.mesh(CUP_VISUAL).id
        start, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
        # MuJoCo stores mesh vertices in the mesh's own (re-centred) frame: place them with the geom's pose.
        self.vertices = self.model.mesh_vert[start:start + count].copy()

    def at(self, pose):
        self.data.qpos[:6] = counts_to_angles(pose, calibrated=True)
        mujoco.mj_kinematics(self.model, self.data)
        origin = self.data.xpos[self.body]
        rotation = self.data.xmat[self.body].reshape(3, 3)
        opening = origin + rotation @ np.array([0, 0, OPENING_MM / 1000])
        x, y = to_ruler(opening[:2])
        geom_rotation = self.data.geom_xmat[self.geom].reshape(3, 3)
        lowest = (self.data.geom_xpos[self.geom] + self.vertices @ geom_rotation.T)[:, 2].min()
        tilt = np.degrees(np.arccos(np.clip(rotation[2, 2], -1, 1)))
        return {"x_cm": (x - config.THROW_F3_EDGE_X) * 100, "y_cm": y * 100, "z_cm": opening[2] * 100,
                "tilt_deg": tilt, "cup_lowest_cm": lowest * 100}


def read_median(bus, n):
    reads = [bus.positions() for _ in range(n)]
    return {m: int(np.median([r[m] for r in reads])) for m in MOTORS}


def ask_xyz():
    """Typed ruler measurement 'x y z' in cm, or blank to skip."""
    while True:
        text = input("  Measured cup opening centre 'x y z' in cm (blank = skip): ").strip()
        if not text:
            return None
        try:
            x, y, z = (float(v) for v in text.split())
            return {"x_cm": x, "y_cm": y, "z_cm": z}
        except ValueError:
            print("  Type three numbers, e.g. '13.2 -0.4 21.0'.")


def probe_poses(bus, cup, start, record):
    print("\n=== Part 1: cup position at 4 poses ===")
    print("Prop the arm (a block or box under the gripper) so it stays still by itself while you measure.")
    print("Measure the CENTRE OF THE CUP'S OPENING (the rim circle): x = from the base's front edge along the")
    print("centre line, y = sideways from the centre line (+ = the robot's LEFT, seen from behind), z = height")
    print("above the table. The sim's numbers are shown only AFTER you type yours (so they can't steer the ruler).")
    for name, description in P["poses"]:
        print(f"\n{name}: {description}")
        pose = None
        while True:
            answer = input("  Enter = read the counts, m = measure now, s = skip this pose: ").strip().lower()
            if answer == "s":
                break
            if answer == "m":
                if pose is None:
                    print("  Read the counts first.")
                    continue
                measured = ask_xyz()
                after = read_median(bus, P["reads_per_pose"])  # did the arm move while you measured?
                drift = max(abs(after[m] - pose[m]) for m in (1, 2, 3, 4, 5))
                sim = cup.at(pose)
                entry = {"name": name, "pose": pose, "pose_after": after, "drift_counts": drift, "sim": sim,
                         "measured": measured}
                print(f"  sim cup opening: x {sim['x_cm']:.1f}, y {sim['y_cm']:+.1f}, z {sim['z_cm']:.1f} cm; "
                      f"tilt {sim['tilt_deg']:.0f} deg; lowest cup point {sim['cup_lowest_cm']:.1f} cm above the table")
                if measured:
                    entry["real_minus_sim_cm"] = {k: measured[k] - sim[k] for k in ("x_cm", "y_cm", "z_cm")}
                    d = entry["real_minus_sim_cm"]
                    print(f"  real - sim: x {d['x_cm']:+.1f}, y {d['y_cm']:+.1f}, z {d['z_cm']:+.1f} cm")
                print(f"  drift while measuring: {drift} counts (max over motors 1-5)")
                if drift > P["max_drift_counts"]:
                    print(f"  WARNING: more than {P['max_drift_counts']} counts: the arm moved. Kept but flagged; "
                          f"consider redoing this pose.")
                record["poses"].append(entry)
                break
            pose = read_median(bus, P["reads_per_pose"])
            print("  counts:", " ".join(f"{m}:{pose[m]}" for m in MOTORS))
            if name == "P1":
                print("  vs v7_start:", " ".join(f"{m}:{pose[m] - start[m]:+d}" for m in (1, 2, 3, 4, 5)))


def probe_jaw(bus, cup, record):
    print("\n=== Part 2: where the moving jaw touches (gripper counts) ===")
    print("The sim's counts are shown after the readings.")
    targets = (
        ("cup", P["sim_jaw_cup_count"], "No ball. Close the moving jaw SLOWLY by hand until it just touches the cup. "
                                        "Hold it there (no squeeze) and press Enter."),
        ("ball", P["sim_jaw_ball_count"], "Prop the arm so the cup is roughly level (a box under the gripper) and put "
                                          "the ball in the cup. Close the jaw slowly until it just touches the ball, "
                                          "hold it there and press Enter."),
    )
    for name, sim_count, instruction in targets:
        print(f"\nJaw meets the {name}: {instruction}")
        readings = []
        for i in range(P["jaw_repeats"]):
            answer = input(f"  Reading {i + 1}/{P['jaw_repeats']}: open the jaw, close to touch, Enter "
                           f"(s = skip): ").strip().lower()
            if answer == "s":
                break
            pose = bus.positions()
            tilt = cup.at(pose)["tilt_deg"]  # the ball's seat (and so the touch count) depends on the cup's tilt
            readings.append({"pose": pose, "cup_tilt_deg": tilt})
            print(f"  gripper {pose[6]}, cup tilt {tilt:.0f} deg")
        counts = [r["pose"][6] for r in readings]
        if counts:
            median = int(np.median(counts))
            print(f"  median {median}; sim ~{sim_count}; real - sim {median - sim_count:+d} counts")
        record["jaw"][name] = {"counts": counts, "readings": readings, "sim_count": sim_count}


def main():
    P["dir"].mkdir(parents=True, exist_ok=True)
    path = P["dir"] / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    start = v7_start()
    record = {"script": "experiments/pickup/pose_probe.py", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "v7_start": start, "point": "cup opening centre, ruler frame (cm)", "poses": [], "jaw": {}}
    cup = SimCup()
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        bus.verify_torque(0)  # raises if any motor has torque on: this script must never hold the arm
        print("Torque is off on all motors. Nothing will move by itself.")
        print("Target counts for P1 (v7_start):", " ".join(f"{m}:{start[m]}" for m in (1, 2, 3, 4, 5)))
        try:
            probe_poses(bus, cup, start, record)
            probe_jaw(bus, cup, record)
        finally:
            if record["poses"] or record["jaw"]:
                with open(path, "x") as f:  # "x": never overwrite a data log
                    json.dump(record, f, indent=1)
                print("\nSaved:", path)


if __name__ == "__main__":
    main()
