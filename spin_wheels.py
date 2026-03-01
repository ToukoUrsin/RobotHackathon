#!/usr/bin/env python3
"""
Spin LeKiwi wheel motors (STS3215, IDs 7/8/9) briefly to test connectivity.
Uses the feetech scservo_sdk.
"""
import time
import sys

from scservo_sdk import PortHandler, PacketHandler, GroupSyncWrite
from scservo_sdk import SCS_LOBYTE, SCS_HIBYTE, COMM_SUCCESS

# --- Config ---
SERIAL_PORT  = "/dev/ttyACM0"
BAUDRATE     = 1_000_000
PROTOCOL_VER = 0  # STS/SMS series

WHEEL_IDS = [7, 8, 9]  # left, back, right

# Register addresses
ADDR_OPERATING_MODE = 33   # 1 byte, EEPROM
ADDR_TORQUE_ENABLE  = 40   # 1 byte
ADDR_ACCELERATION   = 41   # 1 byte
ADDR_GOAL_VELOCITY  = 46   # 2 bytes, sign-magnitude (bit15 = direction)
ADDR_LOCK           = 55   # 1 byte

MODE_VELOCITY = 1


def encode_speed(speed: int) -> int:
    """Encode signed speed to STS3215 sign-magnitude format."""
    if speed < 0:
        return (1 << 15) | abs(speed)
    return abs(speed)


def main():
    port = PortHandler(SERIAL_PORT)
    pkt = PacketHandler(PROTOCOL_VER)

    if not port.openPort():
        print(f"ERROR: Could not open {SERIAL_PORT}")
        print("Try: sudo chmod 666 /dev/ttyACM0")
        sys.exit(1)
    if not port.setBaudRate(BAUDRATE):
        print(f"ERROR: Could not set baud rate {BAUDRATE}")
        sys.exit(1)

    print(f"Connected to {SERIAL_PORT} @ {BAUDRATE} bps")

    # Configure each wheel motor for velocity mode
    for sid in WHEEL_IDS:
        # Disable torque (required before changing EEPROM)
        result, error = pkt.write1ByteTxRx(port, sid, ADDR_TORQUE_ENABLE, 0)
        if result != COMM_SUCCESS:
            print(f"  [ID {sid}] Comm error: {pkt.getTxRxResult(result)}")
            continue

        # Unlock EEPROM
        pkt.write1ByteTxRx(port, sid, ADDR_LOCK, 0)

        # Set velocity (wheel) mode
        pkt.write1ByteTxRx(port, sid, ADDR_OPERATING_MODE, MODE_VELOCITY)

        # Set acceleration ramp (0=instant, 50=moderate)
        pkt.write1ByteTxRx(port, sid, ADDR_ACCELERATION, 50)

        # Lock EEPROM
        pkt.write1ByteTxRx(port, sid, ADDR_LOCK, 1)

        # Enable torque
        pkt.write1ByteTxRx(port, sid, ADDR_TORQUE_ENABLE, 1)

        print(f"  [ID {sid}] Ready (wheel mode, torque on)")

    sync_write = GroupSyncWrite(port, pkt, ADDR_GOAL_VELOCITY, 2)

    def set_all_wheels(speed: int):
        raw = encode_speed(speed)
        for sid in WHEEL_IDS:
            sync_write.addParam(sid, [SCS_LOBYTE(raw), SCS_HIBYTE(raw)])
        sync_write.txPacket()
        sync_write.clearParam()

    # Spin forward briefly
    SPEED = 300  # ~26 deg/s, gentle
    print(f"\nSpinning forward at {SPEED} steps/s for 1.5s...")
    set_all_wheels(SPEED)
    time.sleep(1.5)

    # Reverse briefly
    print(f"Reversing at {SPEED} steps/s for 1.5s...")
    set_all_wheels(-SPEED)
    time.sleep(1.5)

    # Stop
    print("Stopping...")
    set_all_wheels(0)
    time.sleep(0.2)

    # Disable torque
    for sid in WHEEL_IDS:
        pkt.write1ByteTxRx(port, sid, ADDR_TORQUE_ENABLE, 0)

    port.closePort()
    print("Done!")


if __name__ == "__main__":
    main()
