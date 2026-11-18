"""Minimal driver for the Feetech STS3215 servo bus used by the SO-101.

Copied from the working /private/tmp/so101_supported_motion.py (2026-11-18).
Register addresses (Feetech STS memory table):
  33 mode, 40 torque enable, 41 acceleration, 42 goal position,
  44 goal time, 46 goal speed, 48 torque limit, 56 present position, 62 voltage.

Quirk (observed 2026-11-18): writing a goal position (42) switches torque ON
automatically, even if it was off. Never write goals to "test" a servo with torque off.
"""

import time

BAUDRATE = 1_000_000
MOTORS = tuple(range(1, 7))  # 1 shoulder_pan ... 6 gripper
ARM = (1, 2, 3, 4)  # the joints policies command; roll (5) and gripper (6) are held

# Register addresses (Feetech STS3215)
P_GAIN = 21
MODE = 33
TORQUE_ENABLE = 40
ACCELERATION = 41
GOAL_POSITION = 42
GOAL_SPEED = 46
PRESENT_POSITION = 56  # followed by present speed (58) and present load (60)
VOLTAGE = 62


def word(value):
    return value.to_bytes(2, "little")


def signed(raw, sign_bit):
    """Feetech stores signed values as sign bit + magnitude, not two's complement."""
    magnitude = raw & ((1 << sign_bit) - 1)
    return -magnitude if raw & (1 << sign_bit) else magnitude


class ServoStatusError(RuntimeError):
    def __init__(self, motor, status):
        self.motor = motor
        self.status = status
        super().__init__(f"Servo {motor}, status {status:#x}")


class ServoBus:
    def __init__(self, port):
        self.port = port

    def send(self, motor, instruction, data):
        body = bytes((motor, len(data) + 2, instruction)) + data
        self.port.reset_input_buffer()
        self.port.write(bytes((255, 255)) + body + bytes((~sum(body) & 255,)))
        self.port.flush()

    def read(self, motor, address, size):
        for _ in range(3):
            self.send(motor, 2, bytes((address, size)))
            reply = self.port.read(size + 6)
            if reply:
                break
        header = bytes((255, 255, motor, size + 2))
        if (
            len(reply) != size + 6
            or reply[:4] != header
            or sum(reply[2:]) & 255 != 255
        ):
            raise RuntimeError(f"Servo {motor}, register {address}: {reply.hex()}")
        if reply[4]:
            raise ServoStatusError(motor, reply[4])
        return reply[5:-1]

    def write(self, motor, address, data):
        """Write to one servo and wait for its status reply (~1 ms over USB).
        Unlike sync_write, single-servo writes get a reply. If we don't consume it,
        it arrives late and corrupts the next read."""
        self.send(motor, 3, bytes((address,)) + data)
        reply = self.port.read(6)
        if len(reply) != 6 or reply[:4] != bytes((255, 255, motor, 2)) or sum(reply[2:]) & 255 != 255:
            raise RuntimeError(f"Servo {motor}, write to {address}: {reply.hex()}")
        if reply[4]:
            raise ServoStatusError(motor, reply[4])

    def sync_write(self, address, values):
        size = len(next(iter(values.values())))
        data = bytes((address, size))
        data += b"".join(bytes((motor,)) + value for motor, value in values.items())
        self.send(254, 0x83, data)
        time.sleep(0.02)

    def positions(self):
        return {motor: int.from_bytes(self.read(motor, 56, 2), "little") for motor in MOTORS}

    def goals(self, positions):
        self.sync_write(42, {motor: word(position) for motor, position in positions.items()})

    def torque(self, enabled):
        self.sync_write(40, {motor: bytes((enabled,)) for motor in MOTORS})

    def verify_torque(self, enabled):
        states = {motor: self.read(motor, 40, 1)[0] for motor in MOTORS}
        if any(state != enabled for state in states.values()):
            raise RuntimeError(f"Torque states: {states}")
        return states
