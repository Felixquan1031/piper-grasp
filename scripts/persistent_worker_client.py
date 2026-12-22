"""Cancellable local IPC; closing a task leaves its inference models resident."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PERSISTENT_ROOT = ROOT / 'runtime/grasp/persistent'


def socket_request(path, payload, *, timeout_s=90., cancel=lambda: None):
    """Send exactly one request on its own connection, polling cancellation."""
    deadline = time.monotonic() + timeout_s

    def check():
        cancel()
        if time.monotonic() >= deadline:
            raise TimeoutError('常驻 worker 请求超过时间预算')

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(.1)
        check()
        connection.connect(str(path))
        pending = memoryview((json.dumps(payload, ensure_ascii=False) + '\n').encode())
        while pending:
            check()
            try:
                sent = connection.send(pending)
                if not sent:
                    raise RuntimeError('常驻 worker 连接已关闭')
                pending = pending[sent:]
            except socket.timeout:
                continue
        chunks = bytearray()
        while True:
            check()
            try:
                data = connection.recv(65536)
            except socket.timeout:
                continue
            if not data:
                raise RuntimeError('常驻 worker 进程退出或连接已关闭')
            chunks.extend(data)
            if b'\n' in data:
                check()
                return json.loads(chunks.split(b'\n', 1)[0])


class PersistentJsonWorker:
    def __init__(self, name: str, command: list[str], *, timeout_s=90.):
        self.name = name
        self.command = command
        self.timeout_s = timeout_s
        PERSISTENT_ROOT.mkdir(parents=True, exist_ok=True)
        self.socket_path = PERSISTENT_ROOT / f'{name}.sock'
        self.log_path = PERSISTENT_ROOT / f'{name}.log'
        self.process = None

    def _connect(self):
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            connection.settimeout(.1)
            connection.connect(str(self.socket_path))
            return connection
        except BaseException:
            connection.close()
            raise

    def _ready(self):
        try:
            connection = self._connect()
        except (FileNotFoundError, ConnectionRefusedError):
            return False
        connection.close()
        info_path = self.socket_path.with_suffix('.json')
        if info_path.exists():
            info = json.loads(info_path.read_text())
            if info.get('command') != self.command:
                raise RuntimeError(f'{self.name} 服务使用其他环境/命令；请先显式停止该服务再切换')
        return True

    def _ensure_started(self, deadline, cancel):
        cancel()
        if self._ready():
            return
        # Serialize startup across independent CLI invocations. Do not unlink
        # a live socket, and never stop another task's existing service.
        with self.socket_path.with_suffix('.start.lock').open('a') as lock:
            while True:
                cancel()
                if time.monotonic() >= deadline:
                    raise TimeoutError('等待常驻 worker 启动锁超时')
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(.05)
            if self._ready():
                return
            with self.log_path.open('a') as log:
                self.process = subprocess.Popen([
                    sys.executable, str(ROOT/'scripts/persistent_worker.py'),
                    '--socket', str(self.socket_path), '--cwd', str(ROOT),
                    '--command-json', json.dumps(self.command)],
                    cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
            while time.monotonic() < deadline:
                cancel()
                if self._ready():
                    return
                if self.process.poll() is not None:
                    break
                time.sleep(.05)
        raise RuntimeError(f'{self.name} 常驻服务启动失败，详见 {self.log_path}')

    def request(self, payload, *, timeout_s=None, cancel=lambda: None):
        timeout_s = self.timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + timeout_s
        self._ensure_started(deadline, cancel)
        return socket_request(self.socket_path, payload,
            timeout_s=max(0., deadline-time.monotonic()), cancel=cancel)

    def close(self):
        # Explicit stop_persistent_workers.py releases the model and GPU memory.
        pass
