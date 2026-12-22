#!/usr/bin/env python3
"""Own a JSON-lines inference process across independent local task clients."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import traceback


def serve(socket_path: Path, command: list[str], cwd: Path) -> None:
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    lock = socket_path.with_suffix('.host.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return
    child = None
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.settimeout(.5)
    worker_log = socket_path.with_suffix('.worker.log').open('a')
    pid_path = socket_path.with_suffix('.pid')
    info_path = socket_path.with_suffix('.json')
    info = {'host_pid': os.getpid(), 'command': command,
            'command_sha256': hashlib.sha256(json.dumps(command).encode()).hexdigest(),
            'requests': 0}

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    unexpected_child_exit = None
    try:
        socket_path.unlink(missing_ok=True)
        server.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        server.listen(16)
        pid_path.write_text(str(os.getpid()) + '\n')
        # The host is ready before the GPU worker finishes importing/loading.
        # Worker stdout is reserved for IPC; imports/logs go to its own file.
        child = subprocess.Popen(command, cwd=str(cwd), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=worker_log, text=True, bufsize=1,
            env={**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONNOUSERSITE': '1'})
        info['worker_pid'] = child.pid
        info_temp=info_path.with_suffix('.json.tmp')
        info_temp.write_text(json.dumps(info) + '\n')
        info_temp.replace(info_path)
        shutting_down = False
        while not shutting_down:
            if child.poll() is not None:
                unexpected_child_exit = child.returncode
                break
            try:connection, _ = server.accept()
            except socket.timeout:continue
            with connection, connection.makefile('rb') as stream:
                try:
                    raw = stream.readline()
                    if not raw:
                        continue
                    request = json.loads(raw)
                    control = request.get('_worker_control')
                    if control in ('status', 'shutdown'):
                        response = {'ok': True, '_worker': info.copy()}
                        shutting_down = control == 'shutdown'
                    else:
                        if child.poll() is not None:
                            raise RuntimeError(f'worker exited with code {child.returncode}')
                        child.stdin.write(raw.decode('utf-8'))
                        child.stdin.flush()
                        line = child.stdout.readline()
                        if not line:
                            raise RuntimeError('worker closed stdout; see ' + str(worker_log.name))
                        response = json.loads(line)
                        info['requests'] += 1
                        response['_worker'] = info.copy()
                    connection.sendall((json.dumps(response, ensure_ascii=False) + '\n').encode())
                except (BrokenPipeError, ConnectionResetError):
                    # Cancellation disconnects this task only. The completed
                    # result is discarded; another client receives its own reply.
                    if child.poll() is not None:
                        unexpected_child_exit = child.returncode
                        break
                    continue
                except (RuntimeError, ValueError, OSError) as error:
                    traceback.print_exc(file=worker_log)
                    try:
                        connection.sendall((json.dumps({'ok': False, 'error': str(error)}) + '\n').encode())
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    if child.poll() is not None:
                        unexpected_child_exit = child.returncode
                        break
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        for path in (socket_path, pid_path, info_path):
            path.unlink(missing_ok=True)
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        worker_log.close()
        lock.close()
    if unexpected_child_exit is not None:
        raise RuntimeError(f'worker exited with code {unexpected_child_exit}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--cwd', type=Path, required=True)
    parser.add_argument('--command-json', required=True)
    args = parser.parse_args()
    command = json.loads(args.command_json)
    if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
        raise ValueError('--command-json must contain a command list')
    serve(args.socket, command, args.cwd)


if __name__ == '__main__':
    main()
