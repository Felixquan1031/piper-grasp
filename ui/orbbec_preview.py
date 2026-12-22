"""Read and explicitly control the project's resident Orbbec RGB-D worker."""
from __future__ import annotations

import fcntl
from pathlib import Path
import sys
import time
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import persistent_worker_client as ipc
from realsense_live_view import depth_preview
from realsense_preview import SharedCameraSource


def compose_orbbec_frame(frame):
    stamp = float(frame['timestamp_s'])
    if not 0 <= time.time() - stamp < .8:
        raise ValueError('奥比相机画面已过期，请检查连接')
    color, depth = frame['color'], frame['depth']
    if (color.dtype != np.uint8 or color.ndim != 3 or color.shape[2] != 3 or
            depth.shape != color.shape[:2] or not color.size):
        raise ValueError('奥比 RGB-D 帧格式不正确')
    distance = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    return np.hstack((color, depth_preview(distance, 1.))), stamp


class ResidentOrbbec:
    def __init__(self):
        self.socket_path = ipc.PERSISTENT_ROOT / 'camera.sock'
        self.command = [str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/camera_worker.py')]
        self.frame_path = ROOT / 'runtime/grasp/latest_rgbd.npz'

    def host_status(self):
        try:
            response = ipc.socket_request(self.socket_path, {'_worker_control': 'status'}, timeout_s=1)
        except (FileNotFoundError, ConnectionRefusedError):
            return None
        if not response.get('ok') or response.get('_worker', {}).get('command') != self.command:
            raise RuntimeError('奥比采集服务不属于本项目，拒绝接管或关闭')
        return response

    def status(self):
        if self.host_status() is None:
            return None
        error = '奥比采集服务已开启，正在等待新帧'
        try:
            with np.load(self.frame_path, allow_pickle=False) as frame:
                stamp = float(frame['timestamp_s'])
            if 0 <= time.time() - stamp < .8:
                return {'ok': True}
            error = '奥比采集服务没有新帧，请检查连接或重新开启'
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pass
        return {'ok': False, 'error': error}

    def ready(self, *, allow_start=True):
        worker = ipc.PersistentJsonWorker('camera', self.command) if allow_start else None
        for _ in range(2):
            if worker is None:
                response = ipc.socket_request(self.socket_path, {'action': 'ready'}, timeout_s=22)
            else:
                response = worker.request({'action': 'ready'}, timeout_s=22)
            if response.get('ok'):
                result = response['result']
                self.frame_path = Path(result['frame_path'])
                return result
        raise RuntimeError(response.get('error', '奥比相机未准备好'))

    def stop(self, timeout_s=8):
        if self.host_status() is None:
            return
        response = ipc.socket_request(self.socket_path, {'_worker_control': 'shutdown'}, timeout_s=3)
        if not response.get('ok'):
            raise RuntimeError(response.get('error', '奥比相机未接受关闭请求'))
        deadline = time.monotonic() + timeout_s
        with self.socket_path.with_suffix('.host.lock').open('a') as lock:
            while time.monotonic() < deadline:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(.05)
                    continue
                fcntl.flock(lock, fcntl.LOCK_UN)
                return
        raise TimeoutError('奥比相机正在释放设备，请稍后重试')

    def frames(self, stop):
        if self.host_status() is None:
            raise RuntimeError('奥比相机已关闭')
        info = self.ready(allow_start=False)
        previous = None
        while not stop.is_set():
            try:
                with np.load(self.frame_path, allow_pickle=False) as data:
                    frame = {key: data[key] for key in ('color', 'depth', 'timestamp_s')}
            except (OSError, KeyError, EOFError, BadZipFile) as error:
                raise ValueError(f'无法读取奥比 RGB-D 数据：{error}') from error
            stamp = float(frame['timestamp_s'])
            if stamp < info['started_at']:
                raise ValueError('拒绝显示上次奥比采集残留的画面')
            if stamp != previous:
                yield compose_orbbec_frame(frame)
                previous = stamp
            elif not 0 <= time.time() - stamp < .8:
                raise ValueError('奥比相机画面中断，等待恢复')
            stop.wait(.025)


class SharedOrbbecSource(SharedCameraSource):
    def __init__(self, start_camera=False):
        self.backend = ResidentOrbbec()
        super().__init__('Orbbec Gemini 305g', start_camera)

    def service_status(self):
        return self.backend.status()

    def change_power(self, enabled):
        if enabled:
            self.backend.ready()
        else:
            self.backend.stop()

    def frames(self):
        yield from self.backend.frames(self.quit)
