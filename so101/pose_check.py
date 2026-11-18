"""Read-only: render the MuJoCo arm in the follower's CURRENT pose, to check the mapping.

Put the follower in a clearly asymmetric pose by hand (e.g. upper arm forward, elbow bent,
wrist tilted), run this, and compare the real arm with the images. Torque stays off.

Also prints the base joint's effective inertia in this pose (the stretched-out test needs a
pose where it is clearly larger than in the rest pose, 0.030 kg*m^2).

Run from the repo root:  .venv/bin/python -m so101.pose_check
Output: outputs/pose_check_side.png, outputs/pose_check_front.png
"""

import mujoco
import numpy as np
import PIL.Image
import serial

import config
from experiments.pan_step_sim import JOINT_NAMES, counts_to_sim_angles
from sim.clearance import lowest_gripper_point
from sim.fitted_servo import MODEL_PATH, effective_inertia
from so101.servo_bus import BAUDRATE, ServoBus

REST_POSE_INERTIA = 0.03002


def main():
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        pose = bus.positions()
    angles = counts_to_sim_angles(pose)

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    data.qpos[:6] = angles
    inertia = effective_inertia(model, data, 0)  # also runs mj_forward

    print("Raw counts:", pose)
    for name, angle, (low, high) in zip(JOINT_NAMES, angles, model.jnt_range[:6]):
        flag = "" if low <= angle <= high else "   <-- outside the sim joint range"
        print(f"  {name:>13}: {np.degrees(angle):7.1f} deg{flag}")
    print(f"Base effective inertia: {inertia:.4f} kg*m^2 "
          f"({inertia / REST_POSE_INERTIA:.2f}x the rest pose)")

    # Preview of the planned step test (config.STEP_MOTOR, STEP_DIRECTION, STEP_AMPLITUDES)
    motor = config.STEP_MOTOR
    furthest = config.STEP_DIRECTION * max(config.STEP_AMPLITUDES)
    now, gravity = lowest_gripper_point(pose, motor, 0)
    worst, _ = lowest_gripper_point(pose, motor, furthest)
    verdict = "OK" if worst >= config.MIN_CLEARANCE_M else "TOO LOW: raise the arm"
    print(f"\nStep preview, motor {motor}, {furthest:+d} counts:")
    print(f"  gravity pulls motor {motor} with {gravity:+.2f} N*m (+ = toward increasing counts)")
    print(f"  gripper lowest point: now {now * 100:.1f} cm, at largest step {worst * 100:.1f} cm "
          f"(minimum {config.MIN_CLEARANCE_M * 100:.0f} cm) -> {verdict}")

    renderer = mujoco.Renderer(model, 480, 640)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.1, 0, 0.12]
    camera.distance = 0.75
    camera.elevation = -15
    for azimuth, tag in ((90, "side"), (180, "front")):
        camera.azimuth = azimuth
        renderer.update_scene(data, camera)
        path = config.ROOT / "outputs" / f"pose_check_{tag}.png"
        PIL.Image.fromarray(renderer.render()).save(path)
        print("Image:", path)


if __name__ == "__main__":
    main()
