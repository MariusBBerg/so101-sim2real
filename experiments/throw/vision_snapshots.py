"""Step 4b, step 1: C920 snapshots with the arm HELD at the throw's start pose (plans/throw.md "Step 4b").

Purpose: framing only (does the arm + base + bowl fit, resolution, rough field of view, lighting, how the bowl
and rice look), to set the renderer's ranges. These frames are NEVER training data (plans/throw.md).
Run it in your own terminal, from the repo root:
    .venv/bin/python -m experiments.throw.vision_snapshots
Output: data/throw_4b_snapshots/<time>/<name>.jpg + snapshots.json (pose read at each frame). A new folder per
run; nothing is overwritten.

Sequence (the safety steps of experiments/throw/bowl_real.py, without throws or pan moves):
  1. The camera is opened and tested first (config.THROW_4B_CAMERA_INDEX), before any torque.
  2. You open the gripper by hand (>= THROW_RL_GRIPPER_MIN) and hold the arm HIGH, no bowl on the table. The
     moves to the start pose are screened (whole arm, table + 5 cm), and the start pose against every bowl place.
  3. Torque on at the held pose (acceleration and goal speed 0, P 32), slow moves to the start pose (pan straight),
     roll, gripper open. The arm then only holds.
  4. Per snapshot you place the bowl (or skip it), hands out of the frame, Enter: one frame is saved.
  5. Slow moves back to the held pose, you hold the arm, torque off, settings restored.
"""

import json
import time

import cv2
import serial

import config
from experiments.throw.bowl_plan import make_env
from experiments.throw.bowl_real import screen
from experiments.throw.f1_speed_real import go, read_pose
from experiments.throw.f3_throw_real import slow_motor
from experiments.throw.rl_throw_real import GRIPPER, OPEN, ROLL, check_goals_pose, slow_gripper
from experiments.throw.vision_cameras import SETTLE_FRAMES
from so101.servo_bus import ACCELERATION, BAUDRATE, GOAL_SPEED, MOTORS, P_GAIN, ServoBus, word
from so101.session import ask, check_ready

# (name, bowl centre (x cm from the base's front edge, y cm, + = left) or None). The usable band (30-37 cm along
# the aimed line) at 0 and +-35 deg, plus two out-of-band places (the renderer covers 22-45 cm).
SNAPSHOTS = (("empty", None), ("mid_33_0", (33.0, 0.0)),
             ("near_left", (24.0, 18.5)), ("near_right", (24.0, -18.5)),
             ("far_left", (30.0, 22.5)), ("far_right", (30.0, -22.5)),
             ("out_near_22", (22.0, 0.0)), ("out_far_45", (45.0, 0.0)))


class Camera:
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            raise SystemExit(f"Camera index {index} does not open (run experiments.throw.vision_cameras).")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    def frame(self):
        """The newest frame after SETTLE_FRAMES reads (flushes the buffer, lets exposure settle)."""
        image = None
        for _ in range(SETTLE_FRAMES):
            ok, read = self.cap.read()
            if ok:
                image = read
        if image is None:
            raise RuntimeError("The camera gave no frame.")
        return image

    def release(self):
        self.cap.release()


def open_camera():
    if config.THROW_4B_CAMERA_INDEX is None:
        raise SystemExit("Set config.THROW_4B_CAMERA_INDEX first (run experiments.throw.vision_cameras).")
    camera = Camera(config.THROW_4B_CAMERA_INDEX)
    test = camera.frame()
    print(f"Camera {config.THROW_4B_CAMERA_INDEX}: {test.shape[1]} x {test.shape[0]}.")
    return camera


def held_at_start(camera, bowls, body):
    """The safety sequence around body(bus, held): screen (whole arm, table + 5 cm, the start pose against every bowl
    place in bowls), torque on at the held pose, slow moves to the start pose, body() while the arm only holds, slow
    return, you hold the arm, torque off, settings restored (also on errors). Shared by the snapshot and gate scripts."""
    env = make_env()
    start = dict(env.start)
    ready = {**start, GRIPPER: OPEN}
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        check_ready(bus)
        original = {m: bus.read(m, ACCELERATION, 7) for m in MOTORS}
        original_p = {m: bus.read(m, P_GAIN, 1) for m in MOTORS}

        while True:
            if not ask(f"Open the gripper by hand (count >= {config.THROW_RL_GRIPPER_MIN}) and hold the arm HIGH: "
                       "gripper well above the table. NO bowl on the table yet."):
                camera.release()
                return
            held = read_pose(bus)
            at_start = {**held, **{m: start[m] for m in (1, 2, 3, 4)}}
            rolled = {**at_start, ROLL: start[ROLL]}
            problems = screen([(held, at_start, "arm to the start pose", []),
                               (at_start, rolled, "wrist roll to the start's", []),
                               (rolled, {**rolled, GRIPPER: OPEN}, "gripper open", []),
                               (ready, ready, "holding at the start pose", bowls)])
            if held[GRIPPER] < config.THROW_RL_GRIPPER_MIN:
                problems.append(f"gripper reads {held[GRIPPER]}: open it to >= {config.THROW_RL_GRIPPER_MIN}")
            if not problems:
                break
            print("\n".join(problems) + "\nRefused (no torque). Change how you hold it and retry.")

        torque_on = False
        try:
            if not ask("Keep holding. Torque switches ON next (the arm holds where it is)."):
                return
            bus.sync_write(ACCELERATION, {m: b"\x00" for m in MOTORS})
            bus.sync_write(GOAL_SPEED, {m: word(0) for m in MOTORS})
            bus.sync_write(P_GAIN, {m: bytes((config.THROW_RL_REAL_P_GAIN,)) for m in MOTORS})
            for m in MOTORS:
                if bus.read(m, P_GAIN, 1)[0] != config.THROW_RL_REAL_P_GAIN:
                    raise RuntimeError(f"P gain did not take effect on motor {m}")
            bus.goals(check_goals_pose(held))
            bus.torque(1)
            bus.verify_torque(1)
            torque_on = True
            if not ask("Torque is ON. Let go gently. Slow moves to the start pose follow. "
                       "Hands and face out of the arm's reach while it moves."):
                return
            go(bus, held, at_start)
            slow_motor(bus, ROLL, held[ROLL], start[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
            slow_gripper(bus, held[GRIPPER], OPEN)
            print("The arm now only holds the start pose (pan straight). No ball in the cup.")

            body(bus, held)

            now = read_pose(bus)
            unrolled = {**now, ROLL: held[ROLL]}
            home = {**unrolled, **{m: held[m] for m in (1, 2, 3, 4)}}
            print("Take the bowl off the table.")
            if screen([(now, unrolled, "roll back", []), (unrolled, home, "arm back to the held pose", [])]):
                print("The way back to the held pose is not safe: staying here.")
            elif ask("Bowl off the table? Slow return to the held pose next."):
                slow_motor(bus, ROLL, now[ROLL], held[ROLL], config.THROW_F3_ROLL_COUNTS_PER_S)
                go(bus, unrolled, home)
        finally:
            camera.release()
            if torque_on:
                ask("Finished or stopped. HOLD THE ARM: torque switches off next.")
            bus.torque(0)
            bus.sync_write(P_GAIN, original_p)
            bus.sync_write(ACCELERATION, {m: data[:1] for m, data in original.items()})
            bus.sync_write(GOAL_SPEED, {m: data[5:7] for m, data in original.items()})
            bus.verify_torque(0)
            print("Done. Torque off, original settings restored.", flush=True)


def save_jpeg(path, image):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(path, "xb") as f:   # never overwrite
        f.write(data.tobytes())


def main():
    camera = open_camera()
    out = config.THROW_4B_SNAPSHOT_DIR / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)   # a new folder per run: never overwrites
    bowls = [b for _, b in SNAPSHOTS if b is not None]
    records, meta = [], {}

    def body(bus, held):
        meta["held"] = held
        for name, bowl in SNAPSHOTS:
            where = ("NO bowl on the table" if bowl is None else
                     f"bowl centre at x {bowl[0]:.1f} cm (out from the base's front edge), y {bowl[1]:+.1f} cm "
                     "(+ = LEFT seen from behind), one side facing the arm")
            try:
                answer = input(f">>> {name}: {where}. No ruler on the table. Hands out of the frame, then Enter "
                               "(or 's' + Enter to skip, 'q' + Enter to stop): ").strip().lower()
            except (KeyboardInterrupt, EOFError):
                print()
                return
            if answer.startswith("q"):
                return
            if answer.startswith("s"):
                records.append({"name": name, "bowl_cm": bowl, "skipped": True})
                continue
            image = camera.frame()
            save_jpeg(out / f"{name}.jpg", image)
            records.append({"name": name, "bowl_cm": bowl, "file": f"{name}.jpg", "pose": read_pose(bus),
                            "size": [image.shape[1], image.shape[0]], "time": time.strftime("%H:%M:%S")})
            print(f"  saved {out / name}.jpg")

    try:
        held_at_start(camera, bowls, body)
    finally:
        if records:
            with open(out / "snapshots.json", "x") as f:
                json.dump({"camera_index": config.THROW_4B_CAMERA_INDEX, "held": meta.get("held"),
                           "snapshots": records}, f, indent=1)
        print(f"Frames: {out}")


if __name__ == "__main__":
    main()
