"""Record SDK transport results; Linux local echo is not robot feedback."""
import contextlib
import socket
import time


@contextlib.contextmanager
def audit_transmit(robot, record):
    port = getattr(robot, '_C_PiperInterface_V2__arm_can', None)
    if port is None:
        raise RuntimeError('无法检查当前 SDK 的 CAN 发送接口')
    original = port.SendCanMessage
    sock = getattr(port.send_bus, 'socket', None)
    loopback = None
    if sock is not None:
        loopback = sock.getsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK)
        sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK, 1)

    def checked_send(arbitration_id, data, *args, **kwargs):
        result = original(arbitration_id, data, *args, **kwargs)
        record({'time': time.time(), 'can_id': hex(arbitration_id),
                'data': bytes(data).hex(), 'sdk_result': str(result)})
        if result != port.CAN_STATUS.SEND_MESSAGE_SUCCESS:
            raise RuntimeError(f'CAN 发送失败 {hex(arbitration_id)}: {result}')
        return result

    port.SendCanMessage = checked_send
    try:
        yield
    finally:
        port.SendCanMessage = original
        if sock is not None and loopback is not None:
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_LOOPBACK, loopback)
