"""Read-only: move one follower joint by hand, see which servo ID it is.

Torque stays off. Watches for WATCH_SECONDS, then reports how far each ID moved.
Run from the repo root:  .venv/bin/python -m so101.which_motor
"""

import json
import time

import serial

import config
from so101.servo_bus import BAUDRATE, MOTORS, ServoBus

WATCH_SECONDS = 10


def main():
    calibration = json.loads(config.FOLLOWER_CALIBRATION.read_text())
    names = {item["id"]: name for name, item in calibration.items()}
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        bus.verify_torque(0)
        start = bus.positions()
        moved = {motor: 0 for motor in MOTORS}
        print(f"Move ONE joint by hand now. Watching for {WATCH_SECONDS} s ...", flush=True)
        end = time.monotonic() + WATCH_SECONDS
        while time.monotonic() < end:
            for motor, position in bus.positions().items():
                moved[motor] = max(moved[motor], abs(position - start[motor]))
            time.sleep(0.05)
    print("\nMax movement per servo ID (counts, 4096 = one turn):")
    for motor in MOTORS:
        print(f"  ID {motor} ({names[motor]:>13}): {moved[motor]:5d}")
    winner = max(moved, key=moved.get)
    print(f"\nYou moved ID {winner}, which the software calls '{names[winner]}'.")


if __name__ == "__main__":
    main()
