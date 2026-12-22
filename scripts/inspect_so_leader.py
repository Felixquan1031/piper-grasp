#!/usr/bin/env python3
"""Read SO-100/101 servo identity and registers; never command motor motion."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import termios


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PORT = '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A46084281-if00'
BAUDRATES = (1_000_000, 500_000, 250_000, 128_000, 115_200, 57_600, 38_400, 19_200)
EXPECTED_ROLES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
# Register addresses: LeRobot v0.4.4 motors/feetech/tables.py (STS3215).
REGISTERS = {
    'firmware_major': (0, 1), 'firmware_minor': (1, 1),
    'configured_id': (5, 1), 'baud_index': (6, 1),
    'min_position_limit': (9, 2), 'max_position_limit': (11, 2),
    'homing_offset_raw': (31, 2), 'operating_mode': (33, 1),
    'torque_enabled': (40, 1), 'present_position_raw': (56, 2),
    'voltage_tenths_v': (62, 1), 'temperature_c': (63, 1),
}


def read_only_write(send, packet):
    data = bytes(packet)
    if not (len(data) >= 6 and data[:2] == b'\xff\xff'
            and len(data) == data[3] + 4 and data[2] <= 252
            and data[4] in (1, 2) and sum(data[2:]) & 255 == 255):
        raise ValueError('只读探测仅允许有效的 PING / READ 数据包')
    return send(data)


def inspect_one(handler, port, ident):
    model, result, error = handler.ping(port, ident)
    row = {'id': ident, 'expected_role': EXPECTED_ROLES[ident-1],
           'communication_result': result, 'device_error': error,
           'responded': result == 0, 'model_number': model if result == 0 else None}
    if result != 0 or model != 777:
        return row
    row['model_name'] = 'sts3215'
    row['registers'] = {}
    for name, (address, size) in REGISTERS.items():
        read = handler.read1ByteTxRx if size == 1 else handler.read2ByteTxRx
        value, result, error = read(port, ident, address)
        row['registers'][name] = {
            'value': value if result == 0 else None,
            'communication_result': result, 'device_error': error,
        }
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=DEFAULT_PORT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    import serial
    import scservo_sdk as sdk

    output = args.output or ROOT / 'results/so_leader' / (
        datetime.now().strftime('so_probe_%Y%m%d_%H%M%S_%f.json'))
    report = {'device': args.port, 'attempts': [], 'servos': [], 'tx_packets': [],
              'register_write_commands_sent': 0, 'can_opened': False,
              'role_labels': 'expected SO-101 ID ordering, not physically verified',
              'positions': 'raw counts; no joint calibration applied',
              'control_table_source': 'https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/motors/feetech/tables.py'}
    try:
        with serial.Serial(port=None, baudrate=BAUDRATES[0], timeout=0,
                           write_timeout=.5, exclusive=True) as ser:
            ser.dtr = False
            ser.rts = False
            ser.port = args.port
            ser.open()
            settings = termios.tcgetattr(ser.fileno())
            settings[2] &= ~termios.HUPCL
            termios.tcsetattr(ser.fileno(), termios.TCSANOW, settings)
            port = sdk.PortHandler(args.port)
            port.ser, port.is_open = ser, True
            handler = sdk.PacketHandler(0)

            def write(packet):
                sent = read_only_write(ser.write, packet)
                report['tx_packets'].append({'baud': ser.baudrate, 'hex': bytes(packet).hex(' ')})
                return sent

            port.writePort = write
            for baud in BAUDRATES:
                ser.baudrate = port.baudrate = baud
                port.tx_time_per_byte = 10_000. / baud
                ser.reset_input_buffer()
                rows = [inspect_one(handler, port, ident) for ident in range(1, 7)]
                report['attempts'].append({'baud': baud, 'results': rows})
                found = [row for row in rows if row['responded']]
                print(f"baud={baud}: responding IDs={[row['id'] for row in found]}", flush=True)
                if found:
                    report.update(working_baud=baud, servos=found)
                    for row in found:
                        print(json.dumps(row, ensure_ascii=False), flush=True)
                    break
    except Exception as exc:
        report['error'] = str(exc)
        print(f'串口探测失败：{exc}', flush=True)
    report['status'] = ('error' if 'error' in report else
                        'response_received' if report['servos'] else 'no_servo_response')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(f'只读检查记录：{output}', flush=True)
    return 0 if report['servos'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
