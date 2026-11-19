"""User-run, torque-off pose logger. Only READ packets go to the follower."""
import json
import time
from datetime import datetime, timezone

import serial

import config
from so101.servo_bus import BAUDRATE, ServoBus


def main():
    label = input("Condition A, B or H (H only after fit selection): ").strip().upper()
    wrist, depth = config.THROW_JAW_CONDITIONS[label]
    target = {**config.THROW_JAW_POSE, 4: wrist}
    folder = config.THROW_JAW_DIR / "real"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{label}_{stamp}.jsonl"
    with serial.Serial(config.FOLLOWER_PORT, BAUDRATE, timeout=0.06, exclusive=True) as port:
        bus = ServoBus(port)
        bus.verify_torque(0)
        print(f"Hand targets {target}, depth {depth} mm. Ctrl-C ends logging.")
        with path.open("x") as log:
            print("Recording to", path)
            print(json.dumps({"condition": label, "target": target, "depth_mm": depth}), file=log)
            start = time.monotonic()
            try:
                while True:
                    bus.verify_torque(0)
                    pose = bus.positions()
                    elapsed = round(time.monotonic() - start, 3)
                    print(json.dumps({"elapsed_s": elapsed, "counts": pose}), file=log, flush=True)
                    print(f"{elapsed:7.2f} s  {list(pose.values())}", end="\r", flush=True)
                    time.sleep(0.15)
            except KeyboardInterrupt:
                print("\nClosed log", path)


if __name__ == "__main__":
    main()
