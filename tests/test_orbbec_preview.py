"""Orbbec preview sharing/lifecycle tests, without USB access or robot motion."""
import fcntl
from pathlib import Path
import sys
import threading
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'ui'), str(ROOT / 'scripts')]
import orbbec_preview as orbbec
from realsense_preview import CameraHub, SharedRealSenseSource


def snapshot(stamp=None):
    return {
        'color': np.full((4, 6, 3), 80, np.uint8),
        'depth': np.full((4, 6), 1.25, np.float32),
        'timestamp_s': np.array(time.time() if stamp is None else stamp),
    }


def test_orbbec_preview_uses_depth_meters_and_keeps_capture_timestamp():
    frame = snapshot()
    frame['depth'][0, :3] = [0, np.nan, -1]
    image, stamp = orbbec.compose_orbbec_frame(frame)
    assert image.shape == (4, 12, 3)
    np.testing.assert_array_equal(image[:, :6], frame['color'])
    assert not image[0, 6:9].any()
    assert image[1, 6:].any()
    assert stamp == float(frame['timestamp_s'])


@pytest.mark.parametrize('age', [2, -2])
def test_orbbec_preview_rejects_stale_or_future_frames(age):
    with pytest.raises(ValueError, match='过期'):
        orbbec.compose_orbbec_frame(snapshot(time.time() - age))


def test_orbbec_preview_rejects_mismatched_depth():
    frame = snapshot()
    frame['depth'] = np.zeros((2, 3))
    with pytest.raises(ValueError, match='格式'):
        orbbec.compose_orbbec_frame(frame)


def test_orbbec_polling_does_not_open_a_missing_camera(monkeypatch):
    def absent(*_args, **_kwargs):
        raise FileNotFoundError()
    monkeypatch.setattr(orbbec.ipc, 'socket_request', absent)
    monkeypatch.setattr(orbbec.ipc, 'PersistentJsonWorker',
                        lambda *_args: pytest.fail('polling started the camera'))
    backend = orbbec.ResidentOrbbec()
    assert backend.status() is None
    with pytest.raises(RuntimeError, match='关闭'):
        next(backend.frames(threading.Event()))


def test_orbbec_control_refuses_unrecognized_worker(monkeypatch):
    monkeypatch.setattr(orbbec.ipc, 'socket_request',
                        lambda *_args, **_kwargs: {'ok': True, '_worker': {'command': ['other-worker']}})
    with pytest.raises(RuntimeError, match='拒绝'):
        orbbec.ResidentOrbbec().stop()


def test_orbbec_ready_recovers_a_disconnected_resident_camera(monkeypatch, tmp_path):
    responses = iter([
        {'ok': False, 'error': 'previous camera disconnected'},
        {'ok': True, 'result': {'frame_path': str(tmp_path / 'frame.npz'), 'started_at': time.time()}},
    ])
    class Worker:
        def request(self, payload, **_kwargs):
            assert payload == {'action': 'ready'}
            return next(responses)
    monkeypatch.setattr(orbbec.ipc, 'PersistentJsonWorker', lambda *_args: Worker())
    backend = orbbec.ResidentOrbbec()
    result = backend.ready()
    assert backend.frame_path == tmp_path / 'frame.npz'
    assert result['frame_path'] == str(backend.frame_path)


def test_orbbec_reader_never_restarts_camera_after_a_shutdown(monkeypatch):
    monkeypatch.setattr(orbbec.ipc, 'PersistentJsonWorker',
                        lambda *_args: pytest.fail('reader reopened USB camera'))
    monkeypatch.setattr(orbbec.ipc, 'socket_request',
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(ConnectionRefusedError()))
    with pytest.raises(ConnectionRefusedError):
        orbbec.ResidentOrbbec().ready(allow_start=False)


def test_orbbec_reader_rejects_snapshot_from_a_previous_session(monkeypatch, tmp_path):
    backend = orbbec.ResidentOrbbec()
    backend.frame_path = tmp_path / 'frame.npz'
    frame = snapshot()
    np.savez(backend.frame_path, **frame)
    monkeypatch.setattr(backend, 'host_status', lambda: {'ok': True})
    def ready(*, allow_start):
        assert not allow_start
        return {'started_at': float(frame['timestamp_s']) + .1}
    monkeypatch.setattr(backend, 'ready', ready)
    with pytest.raises(ValueError, match='残留'):
        next(backend.frames(threading.Event()))


def test_orbbec_shutdown_waits_for_worker_cleanup(monkeypatch, tmp_path):
    backend = orbbec.ResidentOrbbec()
    backend.socket_path = tmp_path / 'camera.sock'
    lock = backend.socket_path.with_suffix('.host.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    commands = []
    def request(path, payload, **_kwargs):
        assert path == backend.socket_path
        commands.append(payload)
        return {'ok': True, '_worker': {'command': backend.command}}
    monkeypatch.setattr(orbbec.ipc, 'socket_request', request)
    done = threading.Event()
    def stop():
        backend.stop()
        done.set()
    worker = threading.Thread(target=stop, daemon=True)
    worker.start()
    try:
        assert not done.wait(.1)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    worker.join(timeout=2)
    assert done.is_set()
    assert commands == [{'_worker_control': 'status'}, {'_worker_control': 'shutdown'}]


def test_switching_camera_and_power_keeps_other_camera_unchanged(monkeypatch):
    realsense = SharedRealSenseSource('http://127.0.0.1:8766')
    realsense.camera_on = True
    realsense.latest = (np.zeros((4, 12, 3), np.uint8), time.time())
    source = orbbec.SharedOrbbecSource()
    source.camera_on = True
    source.latest = (np.full((4, 12, 3), 100, np.uint8), time.time())
    monkeypatch.setattr(source.backend, 'stop', lambda: None)
    hub = CameraHub({'realsense': realsense, 'orbbec': source})
    assert not hub.snapshot()[0][0].any()
    hub.select('orbbec')
    assert hub.snapshot()[0][0].all()
    hub.set_mode('depth')
    assert source.mode == realsense.mode == 'depth'
    assert source.set_camera_power(False)
    source.control_thread.join(timeout=2)
    assert source.camera_on is False
    assert source.latest is None
    assert realsense.camera_on is True
    assert realsense.latest is not None
    hub.select('realsense')
    assert hub.snapshot()[0] is not None
    with pytest.raises(ValueError):
        hub.select('missing-camera')
