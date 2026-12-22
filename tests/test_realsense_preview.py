"""Small viewer decoding tests without desktop, camera, or CAN connections."""
import io
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ui'))
import realsense_preview as preview
from realsense_preview import SharedRealSenseSource, read_mjpeg_frame, select_view


def test_mjpeg_reader_accepts_consecutive_frames():
    stream = io.BytesIO(
        b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 4\r\n\r\njpeg\r\n'
        b'--frame\r\nContent-Length: 3\r\n\r\nnew\r\n')
    assert read_mjpeg_frame(stream) == b'jpeg'
    assert read_mjpeg_frame(stream) == b'new'


@pytest.mark.parametrize('data', [
    b'--frame\r\nContent-Length: 9000000\r\n\r\n',
    b'--frame\r\nContent-Length: 0\r\n\r\n',
    b'--frame\r\nContent-Type: image/jpeg\r\n\r\n',
    b'invalid\r\n',
])
def test_mjpeg_reader_rejects_invalid_frames(data):
    with pytest.raises(ValueError):
        read_mjpeg_frame(io.BytesIO(data))


def test_mjpeg_reader_rejects_truncated_frames():
    with pytest.raises(EOFError):
        read_mjpeg_frame(io.BytesIO(b'--frame\r\nContent-Length: 5\r\n\r\nx'))


def test_view_switch_uses_one_shared_frame():
    frame = np.zeros((4, 12, 3), dtype=np.uint8)
    frame[:, 6:] = 255
    assert not select_view(frame, 'color').any()
    assert select_view(frame, 'depth').all()
    assert select_view(frame, 'both') is frame
    source = SharedRealSenseSource('http://127.0.0.1:8766')
    source.latest = (frame, time.time())
    source.set_mode('depth')
    latest, _, _ = source.snapshot()
    assert latest[0].all()
    assert latest[1] == source.latest[1]
    with pytest.raises(ValueError):
        source.set_mode('invalid')


def test_power_on_reuses_live_service(monkeypatch):
    monkeypatch.setattr(preview, 'camera_status', lambda _url: {'ok': True})
    monkeypatch.setattr(preview.subprocess, 'run', lambda *_args, **_kwargs: pytest.fail('reopened camera'))
    preview.change_camera_power('http://127.0.0.1:8766', True)


def test_power_on_starts_service_and_waits_for_real_frames(monkeypatch):
    statuses = iter([None, {'ok': False}, {'ok': True}])
    monkeypatch.setattr(preview, 'camera_status', lambda _url: next(statuses))
    monkeypatch.setattr(preview.time, 'sleep', lambda _delay: None)
    calls = []
    def run(command, **_kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1 if command[0] == 'systemctl' else 0, stderr='')
    monkeypatch.setattr(preview.subprocess, 'run', run)
    preview.change_camera_power('http://127.0.0.1:8766', True)
    assert calls[0] == ['systemctl', '--user', 'is-active', '--quiet', 'realsense-live-view']
    assert calls[1][0] == 'systemd-run'
    assert '--unit=realsense-live-view' in calls[1]
    assert calls[1][-2:] == ['--port', '8766']


def test_power_off_waits_for_service_to_release_device(monkeypatch):
    statuses = iter([{'ok': True}, {'ok': True}, None])
    monkeypatch.setattr(preview, 'camera_status', lambda _url: next(statuses))
    monkeypatch.setattr(preview.time, 'sleep', lambda _delay: None)
    requests = []
    commands = []
    def open_url(request, **_kwargs):
        requests.append(request)
        return io.BytesIO(b'{"stopped": true}')
    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(preview, 'urlopen', open_url)
    monkeypatch.setattr(preview.subprocess, 'run', run)
    preview.change_camera_power('http://127.0.0.1:8766', False)
    assert requests[0].get_method() == 'POST'
    assert requests[0].full_url == 'http://127.0.0.1:8766/stop'
    assert commands == [['systemctl', '--user', 'stop', 'realsense-live-view']]


def test_power_control_rejects_remote_service():
    with pytest.raises(ValueError, match='仅支持本机'):
        preview.change_camera_power('http://untrusted.example:8766', True)


def test_power_control_runs_in_background_and_prevents_duplicate_requests(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    def change_power(_url, enabled):
        assert not enabled
        entered.set()
        assert release.wait(2)
    monkeypatch.setattr(preview, 'change_camera_power', change_power)
    source = SharedRealSenseSource('http://127.0.0.1:8766')
    source.camera_on = True
    source.latest = (np.zeros((4, 12, 3), np.uint8), time.time())
    try:
        assert source.set_camera_power(False)
        assert entered.wait(1)
        assert source.power_snapshot()[:3] == (True, True, False)
        assert source.latest is None
        assert not source.set_camera_power(True)
    finally:
        release.set()
        source.control_thread.join(timeout=2)
    assert source.power_snapshot() == (False, False, False, '')
    assert source.latest is None


def test_failed_power_change_does_not_claim_camera_is_on(monkeypatch):
    def fail(_url, _enabled):
        raise RuntimeError('USB unavailable')
    monkeypatch.setattr(preview, 'change_camera_power', fail)
    source = SharedRealSenseSource('http://127.0.0.1:8766')
    source.camera_on = False
    assert source.set_camera_power(True)
    source.control_thread.join(timeout=2)
    enabled, busy, _, error = source.power_snapshot()
    assert enabled is False and not busy
    assert 'USB unavailable' in error
