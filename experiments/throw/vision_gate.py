"""Step 4b, step 4: CAPTURE the torque-off vision gate frames (pre-registered: config.THROW_4B_GATE, LAB_NOTES).

The arm holds the throw's start pose (experiments/throw/vision_snapshots.held_at_start: screened, Enter before torque,
you hold the arm before torque off). Per camera pose (P1-P4): you move the camera as described, check the live view
(the base and every tape mark in the frame), then one empty-table frame and one frame per mark (bowl centred on the
mark with the template, template removed, one side facing the arm, no ruler, hands out of the frame).
No estimates are shown here (seeing them could change how you place the bowl). Score afterwards:
    .venv/bin/python -m experiments.throw.vision_gate_score
Run (your own terminal):  .venv/bin/python -m experiments.throw.vision_gate
Output: data/throw_4b_gate/<pose>_<mark or empty>.jpg + .json (never overwritten). A stopped session continues where
it left off. The frozen model must be set (config.THROW_4B_GATE["head_sha256"]) before the first frame.
"""

import hashlib
import json
import time

import cv2

import config
from experiments.throw.f1_speed_real import read_pose
from experiments.throw.vision_snapshots import held_at_start, open_camera, save_jpeg

GATE = config.THROW_4B_GATE
HEAD = config.POLICY_DIR / "vision_4b" / "head.pt"


def check_frozen(spec=GATE):
    if spec["head_sha256"] == "any":           # the validation set: any model may be scored
        return
    if spec["head_sha256"] is None:
        raise SystemExit("The gate's model is not frozen yet (config.THROW_4B_GATE['head_sha256']).")
    if hashlib.sha256(HEAD.read_bytes()).hexdigest() != spec["head_sha256"]:
        raise SystemExit(f"{HEAD} is not the pre-registered model (sha256 differs).")


def shots(spec=GATE):
    """The pre-registered frames in order: (pose, name, mark (x, y) cm or None)."""
    out = []
    for pose, _ in spec["poses"]:
        out.append((pose, "empty", None))
        out += [(pose, mark, spec["marks"][mark]) for mark in spec["orders"][pose]]
    return out


def live_view(camera, title):
    """Framing check in the terminal (2026-11-21: an OpenCV window opened out of view and waited for a key there).
    Saves a preview frame (not a gate frame, never scored) and opens it in Preview. Returns False on q."""
    import subprocess
    preview = config.ROOT / "outputs" / "vision_preview.jpg"
    preview.parent.mkdir(exist_ok=True)
    while True:
        cv2.imwrite(str(preview), camera.frame())
        subprocess.run(["open", str(preview)], check=False)
        print(f"  Preview ({title}) opened: check that the robot's base and ALL tape marks are in the frame.")
        try:
            answer = input(">>> Enter = framing OK, 'r' + Enter = new preview (after moving the camera), "
                           "'q' + Enter = stop: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print()
            return False
        if answer.startswith("q"):
            return False
        if not answer.startswith("r"):
            return True


def main(spec=GATE):
    check_frozen(spec)
    spec["dir"].mkdir(parents=True, exist_ok=True)
    todo = [s for s in shots(spec) if not (spec["dir"] / f"{s[0]}_{s[1]}.jpg").exists()]
    print(f"Frames in {spec['dir'].name}: {len(shots(spec)) - len(todo)} of {len(shots(spec))} exist; {len(todo)} to take.")
    if not todo:
        return
    camera = open_camera()
    descriptions = dict(spec["poses"])
    marks = list(spec["marks"].values())

    def body(bus, held):
        pose_done = None
        for pose, name, mark in todo:
            if pose != pose_done:
                print(f"\n=== Camera pose {pose}: {descriptions[pose]}")
                print("  Do not touch the arm. Take the bowl off the table first.")
                if not live_view(camera, f"C920 pose {pose}"):
                    return
                try:
                    note = input(">>> Roughly where is the camera now (x out, y sideways, z up, cm)? ").strip()
                except (KeyboardInterrupt, EOFError):
                    print()
                    return
                pose_done = pose
            where = ("NO bowl on the table (and no template)" if mark is None else
                     f"bowl on mark {name} at x {mark[0]:.1f}, y {mark[1]:+.1f} cm (template, then REMOVE the "
                     "template), one side facing the arm")
            try:
                answer = input(f">>> {pose} {name}: {where}. No ruler, hands out of the frame. Enter "
                               "('q' + Enter to stop): ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print()
                return
            if answer.startswith("q"):
                return
            image = camera.frame()
            stem = spec["dir"] / f"{pose}_{name}"
            save_jpeg(stem.with_suffix(".jpg"), image)
            with open(stem.with_suffix(".json"), "x") as f:
                json.dump({"pose": pose, "mark": name, "bowl_cm": mark, "camera_note": note, "arm": read_pose(bus),
                           "size": [image.shape[1], image.shape[0]], "head_sha256": spec["head_sha256"],
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
            print(f"  saved {stem.name}.jpg")

    held_at_start(camera, marks, body)


if __name__ == "__main__":
    main()
