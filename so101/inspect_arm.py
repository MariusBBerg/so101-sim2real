"""Read-only dump of every servo's settings and state on both arms.

Writes nothing to the servos, so nothing moves.
Run from the repo root:  .venv/bin/python -m so101.inspect_arm
"""

import serial

import config
from so101.servo_bus import BAUDRATE, MOTORS, ServoBus, ServoStatusError

# (name, address, size in bytes). Feetech STS3215 memory table.
REGISTERS = [
    ("max_volt", 14, 1),     # 0.1 V units
    ("min_volt", 15, 1),     # 0.1 V units
    ("max_torque", 16, 2),
    ("P", 21, 1),
    ("D", 22, 1),
    ("I", 23, 1),
    ("mode", 33, 1),         # 0 = position mode
    ("torque_on", 40, 1),
    ("accel", 41, 1),
    ("goal_speed", 46, 2),
    ("torque_lim", 48, 2),
    ("position", 56, 2),
    ("load", 60, 2),
    ("volt", 62, 1),         # 0.1 V units
    ("temp_C", 63, 1),
    ("status", 65, 1),       # error bits; 0x01 = voltage out of range
]


def read_all(bus, motor):
    values = {}
    for name, address, size in REGISTERS:
        try:
            values[name] = int.from_bytes(bus.read(motor, address, size), "little")
        except ServoStatusError as error:
            values[name] = f"err{error.status:#x}"
    return values


def main():
    for arm, port_name in (("LEADER", config.LEADER_PORT), ("FOLLOWER", config.FOLLOWER_PORT)):
        with serial.Serial(port_name, BAUDRATE, timeout=0.06, exclusive=True) as port:
            bus = ServoBus(port)
            names = [name for name, _, _ in REGISTERS]
            print(f"\n{arm}  ({port_name})")
            print("motor " + " ".join(f"{n:>10}" for n in names))
            for motor in MOTORS:
                values = read_all(bus, motor)
                print(f"{motor:>5} " + " ".join(f"{str(values[n]):>10}" for n in names))


if __name__ == "__main__":
    main()
