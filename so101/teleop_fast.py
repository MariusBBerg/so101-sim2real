"""Fast leader -> follower teleop, for trying throws by hand (2026-11-19).

Run from the repo root (your own terminal):  .venv/bin/python -m so101.teleop_fast
Stop with Ctrl+C: the follower's torque switches OFF at once, so the arm drops. Hold the leader
so the follower is in a low, safe pose (or hold the follower) before you stop.

Same checks and loop as so101/teleop.py, with config.TELEOP_FAST_* caps instead of the calm
ones: no acceleration limit, ~4x the speed, a larger allowed lead. Nothing is screened for
clearance: you are in control. Start slowly; keep the follower's gripper well above the table
and the tray; keep hands and face out of its reach (~45 cm).
Every session is logged at ~30 Hz (leader, follower, goals) to data/throw_teleop/<time>.json.
"""

import json
import signal
import time

import serial

import config
from so101 import teleop
from so101.servo_bus import BAUDRATE, ServoBus


def main():
    config.STOP_FILE.unlink(missing_ok=True)
    signal.signal(signal.SIGINT, teleop.stop_on_signal)
    signal.signal(signal.SIGTERM, teleop.stop_on_signal)
    config.TELEOP_FAST_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TELEOP_FAST_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    log = {"t": [], "leader": [], "follower": [], "goal": [],
           "caps": {"max_speed": config.TELEOP_FAST_MAX_COUNTS_PER_SECOND,
                    "acceleration": config.TELEOP_FAST_ACCELERATION,
                    "max_tracking_error": config.TELEOP_FAST_MAX_TRACKING_ERROR}}
    print(f"FAST teleop: up to {config.TELEOP_FAST_MAX_COUNTS_PER_SECOND} counts/s, no acceleration limit.\n"
          "Start slowly. Ctrl+C switches the follower OFF (it drops): lower it first.", flush=True)
    try:
        with (
            serial.Serial(config.LEADER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as leader_port,
            serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as follower_port,
        ):
            teleop.run(ServoBus(leader_port), ServoBus(follower_port),
                       max_speed=config.TELEOP_FAST_MAX_COUNTS_PER_SECOND,
                       acceleration=config.TELEOP_FAST_ACCELERATION,
                       max_tracking_error=config.TELEOP_FAST_MAX_TRACKING_ERROR, log=log)
    finally:
        if log["t"]:
            with open(path, "x") as f:  # never overwrite
                json.dump(log, f)
            print(f"Logged {len(log['t'])} samples to {path}", flush=True)


if __name__ == "__main__":
    main()
