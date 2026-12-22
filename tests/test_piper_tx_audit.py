"""No CAN socket is created by these tests."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from piper_tx_audit import audit_transmit


def test_send_bytes_unchanged_and_original_restored():
    sent=[];records=[]
    def send(*args):sent.append(args);return 'ok'
    port=SimpleNamespace(SendCanMessage=send,send_bus=SimpleNamespace(),
                         CAN_STATUS=SimpleNamespace(SEND_MESSAGE_SUCCESS='ok'))
    robot=SimpleNamespace(_C_PiperInterface_V2__arm_can=port)
    with audit_transmit(robot,records.append):
        assert port.SendCanMessage(0x157,bytes.fromhex('ffffff3800000000'))=='ok'
    assert port.SendCanMessage is send
    assert sent==[(0x157,bytes.fromhex('ffffff3800000000'))]
    assert records[0]['data']=='ffffff3800000000'


def test_sdk_send_failure_propagates_instead_of_silent_success():
    original=lambda *args:'failed'
    port=SimpleNamespace(SendCanMessage=original,send_bus=SimpleNamespace(),
                         CAN_STATUS=SimpleNamespace(SEND_MESSAGE_SUCCESS='ok'))
    robot=SimpleNamespace(_C_PiperInterface_V2__arm_can=port)
    with pytest.raises(RuntimeError,match='CAN 发送失败'):
        with audit_transmit(robot,lambda _:None):port.SendCanMessage(0x157,b'12345678')
    assert port.SendCanMessage is original
