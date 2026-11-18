"""Operator-run, torque-off acquisition. The only servo bus operation used is READ."""

import json
import os
import tempfile
import time

import numpy as np

import config
from experiments.kinematic_protocol import OBSERVATIONS, PROTOCOL, SESSION
from sim.kinematic_mapping import center_counts

SAMPLES = 7
SETUP_SECONDS = 4
MOTORS = range(1, 7)


def require_off(bus):
    for motor in MOTORS:
        if bus.read(motor, 40, 1) != b"\x00":
            raise RuntimeError(f"Motor {motor} torque is enabled. Capture stopped.")


def capture(bus, wait=time.sleep):
    require_off(bus)
    burst = []
    for _ in range(SAMPLES):
        pose = []
        for motor in MOTORS:
            word = int.from_bytes(bus.read(motor, 56, 2), "little")
            signed = -(word & 0x7fff) if word & 0x8000 else word
            pose.append(signed % 4096)
        burst.append(pose)
        wait(0.015)
    require_off(bus)
    raw = np.array(burst)
    local = (raw - raw[0] + 2048) % 4096 - 2048
    if np.max(np.ptp(local, axis=0)) > 6:
        return None, burst
    return ((raw[0] + np.median(local, axis=0)).astype(int) % 4096).tolist(), burst


def save(session):
    with tempfile.NamedTemporaryFile("w", dir=SESSION.parent, delete=False) as f:
        json.dump(session, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, SESSION)


def main():
    if SESSION.exists():
        session = json.loads(SESSION.read_text())
        if session["protocol"] != PROTOCOL or session["center_counts"] != center_counts().tolist():
            raise ValueError("Saved session has a different protocol or encoder calibration")
        print("Resuming with the original sheet placement and box height", session["height_mm"], "mm")
    else:
        height = float(input("Box top above the fixed base underside, mm (typically 40–60): "))
        if not 40 <= height <= 60:
            raise ValueError("Use the planned 40–60 mm target height")
        session = dict(protocol=PROTOCOL, height_mm=height, center_counts=center_counts().tolist(),
                       counts={}, bursts={})
    remaining = [o for o in OBSERVATIONS if o.name not in session["counts"]]
    if not remaining:
        print("All calibration observations are present.")
        return

    # Imported only in the operator entry point. No automatic bus initialization.
    import serial
    from so101.servo_bus import BAUDRATE, ServoBus
    SESSION.parent.mkdir(parents=True, exist_ok=True)
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        require_off(bus)
        for o in remaining:
            while True:
                answer = input(f"{o.name} — {o.hint}. Enter for a {SETUP_SECONDS} s countdown, q to save and exit: ")
                if answer.strip().lower() == "q":
                    return
                time.sleep(SETUP_SECONDS)
                median, burst = capture(bus)
                if median is None:
                    print("Movement exceeded 6 counts; repeat this observation.")
                    continue
                session["counts"][o.name] = median
                session["bursts"][o.name] = burst
                save(session)
                print("Recorded", o.name, median, flush=True)
                break


if __name__ == "__main__":
    main()
