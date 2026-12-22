"""Standard-library controller for the read-only recording subprocess."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from eye_in_hand_toolkit.grasp_tasks import grasp_task


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


class DualCameraCapture:
    def __init__(self, root=ROOT, *, action='grasp_bag'):
        self.root = Path(root)
        self.action = action
        kind = grasp_task(action)['object_kind']
        name = time.strftime('%Y%m%d_%H%M%S') + '_' + kind + '_' + uuid.uuid4().hex[:8]
        self.directory = self.root / 'results/dual_camera_episodes' / name
        self.process = None
        self.log = None
        self.lock = None

    def start(self, timeout=15):
        lock_path = self.root / 'runtime/handoff_dual_camera.lock'
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = lock_path.open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock.close()
            self.lock = None
            raise RuntimeError('已有抓取双相机采集在运行；不会重复启动任务或采集') from error
        try:
            self.directory.mkdir(parents=True)
            self.log = (self.directory / 'recorder.log').open('x', encoding='utf-8')
            command = [str(self.root / '.venv/bin/python'), '-u',
                       str(self.root / 'scripts/record_dual_camera_episode.py'),
                       '--output', str(self.directory), '--parent-pid', str(os.getpid()),
                       '--action', self.action]
            self.process = subprocess.Popen(command, cwd=self.root, stdin=subprocess.DEVNULL,
                                            stdout=self.log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
            print('双相机采集目录：' + str(self.directory), flush=True)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                self.ensure_running()
                if (self.directory / 'ready.json').exists():
                    print('头部 RGB、腕部 RGB 与只读 CAN 反馈采集已就绪。', flush=True)
                    return
                time.sleep(.1)
            raise RuntimeError('双相机同步采集预检超时；没有启动新的抓取任务')
        except BaseException:
            self.finish('同步采集启动失败')
            raise

    def ensure_running(self):
        if self.process is None or self.process.poll() is not None:
            path = self.directory / 'episode.json'
            metadata = json.loads(path.read_text()) if path.exists() else {}
            raise RuntimeError('双相机采集未运行：' + metadata.get('reason', '请检查 recorder.log'))

    def bind(self, job, *, resumed=False):
        self.ensure_running()
        if job.get('action', self.action) != self.action:
            raise ValueError('采集物品类型与机械臂任务不一致')
        write_json(self.directory / 'binding.json', {
            'job_id': job['job_id'], 'request_id': job['request_id'],
            'action': self.action,
            'bound_at_s': time.time(), 'resumed_existing_job': resumed,
            'trajectory_coverage': 'partial_resume' if resumed else 'before_submit_through_home',
        })

    def finish(self, reason='调用方结束；不向机械臂发送停止或运动指令', *, normal=False):
        try:
            if self.process is not None:
                if normal and self.process.poll() is None:
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                if self.process.poll() is None:
                    write_json(self.directory / 'stop.json', {'reason': reason})
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            self.process.kill()
                            self.process.wait(timeout=3)
                path = self.directory / 'episode.json'
                metadata = json.loads(path.read_text()) if path.exists() else {}
                if metadata.get('status') in (None, 'recording'):
                    metadata.update(status='incomplete', reason=reason,
                                    finished_at_s=time.time(), training_ready=False)
                    write_json(path, metadata)
                return metadata
            return {}
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None
            if self.lock is not None:
                self.lock.close()
                self.lock = None
