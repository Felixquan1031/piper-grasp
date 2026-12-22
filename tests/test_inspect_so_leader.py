import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


path = Path(__file__).resolve().parents[1] / 'scripts/inspect_so_leader.py'
spec = importlib.util.spec_from_file_location('inspect_so_leader', path)
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def packet(opcode, params=()):
    data = bytes([1, len(params)+2, opcode, *params])
    return b'\xff\xff' + data + bytes([~sum(data) & 255])


@pytest.mark.parametrize('message', [packet(1), packet(2, (56, 2))])
def test_identity_and_position_reads_are_forwarded(message):
    sent = []
    assert app.read_only_write(lambda data: sent.append(data) or len(data), message) == len(message)
    assert sent == [message]


@pytest.mark.parametrize('opcode', [3, 4, 5, 6, 8, 131])
def test_motor_writes_actions_and_reset_never_reach_uart(opcode):
    sent = []
    with pytest.raises(ValueError, match='只读'):
        app.read_only_write(sent.append, packet(opcode, (40, 1)))
    assert sent == []


@pytest.mark.parametrize('message', [b'', packet(1)[:-1], packet(1)[:-1]+b'\x00',
                                     b'\xfe\xff'+packet(1)[2:], b'\xff\xff\xfe\x02\x01\xfe'])
def test_malformed_and_broadcast_packets_never_reach_uart(message):
    with pytest.raises(ValueError):
        app.read_only_write(lambda data: pytest.fail('invalid request sent'), message)


def test_servo_timeout_is_not_reported_as_model_zero():
    handler = SimpleNamespace(ping=lambda port, ident: (0, -6, 0))
    row = app.inspect_one(handler, object(), 1)
    assert not row['responded'] and row['model_number'] is None
    assert 'registers' not in row


def test_unknown_model_does_not_use_the_sts3215_control_table():
    handler = SimpleNamespace(ping=lambda port, ident: (1234, 0, 0))
    row = app.inspect_one(handler, object(), 2)
    assert row['responded'] and row['model_number'] == 1234
    assert 'registers' not in row


def test_sts3215_identity_position_and_torque_are_read_without_writes():
    reads = []
    def read(port, ident, address):
        reads.append((ident, address))
        return {0: 3, 1: 10, 40: 0, 56: 2048}.get(address, 0), 0, 0
    handler = SimpleNamespace(ping=lambda port, ident: (777, 0, 0),
                              read1ByteTxRx=read, read2ByteTxRx=read)
    row = app.inspect_one(handler, object(), 6)
    assert row['model_name'] == 'sts3215'
    assert row['expected_role'] == 'gripper'
    assert row['registers']['present_position_raw']['value'] == 2048
    assert row['registers']['torque_enabled']['value'] == 0
    assert len(reads) == len(app.REGISTERS)


def test_failed_register_read_is_not_reported_as_position_zero():
    handler = SimpleNamespace(ping=lambda port, ident: (777, 0, 0),
                              read1ByteTxRx=lambda *args: (0, -6, 0),
                              read2ByteTxRx=lambda *args: (0, -6, 0))
    row = app.inspect_one(handler, object(), 1)
    assert row['registers']['present_position_raw']['value'] is None


def test_serial_access_error_is_distinct_from_an_unpowered_servo_bus(monkeypatch, tmp_path):
    def denied(**kwargs):
        raise PermissionError('serial access denied')
    monkeypatch.setitem(sys.modules, 'serial', SimpleNamespace(Serial=denied))
    monkeypatch.setitem(sys.modules, 'scservo_sdk', SimpleNamespace())
    output = tmp_path / 'probe.json'
    assert app.main(['--port', '/fake/serial', '--output', str(output)]) == 1
    report = json.loads(output.read_text())
    assert report['status'] == 'error'
    assert report['error'] == 'serial access denied'
    assert report['tx_packets'] == [] and report['can_opened'] is False
