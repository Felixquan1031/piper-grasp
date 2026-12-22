#!/usr/bin/env python3
"""Small RGB-D window with independent RealSense and Orbbec camera controls."""
from __future__ import annotations

import argparse
from collections import deque
from http.client import HTTPException
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np

from aobi import AobiWindow

MODES = {'彩色': 'color', '深度': 'depth', '并排': 'both'}
ROOT = Path(__file__).resolve().parents[1]


def camera_status(url):
    try:
        with urlopen(url.rstrip('/') + '/status', timeout=1) as response:
            return json.load(response)
    except (OSError, HTTPException):
        return None


def change_camera_power(url, enabled, timeout_s=12):
    address = urlsplit(url)
    if (address.scheme != 'http' or address.hostname != '127.0.0.1' or
            address.username or address.password or address.path not in ('', '/') or
            address.query or address.fragment):
        raise ValueError('相机开关仅支持本机 http://127.0.0.1 预览服务')
    status = camera_status(url)
    port = address.port or 80
    unit = 'realsense-live-view' if port == 8766 else f'realsense-live-view-{port}'
    if enabled:
        if status is not None and status.get('ok'):
            return
        if status is None:
            active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', unit],
                                    capture_output=True, timeout=3)
            if active.returncode != 0:
                log = ROOT / 'runtime/realsense_live/preview.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                result = subprocess.run([
                    'systemd-run', '--user', f'--unit={unit}', '--collect',
                    '--description=RealSense D435i local live preview',
                    f'--working-directory={ROOT}',
                    f'--property=StandardOutput=append:{log}',
                    '--property=StandardError=inherit',
                    str(ROOT / '.venv/bin/python'), '-u',
                    str(ROOT / 'scripts/realsense_live_view.py'), '--port', str(port),
                ], capture_output=True, text=True, timeout=5)
                if result.returncode != 0:
                    raise RuntimeError(result.stderr.strip() or '无法启动相机采集服务')
    else:
        if status is not None:
            with urlopen(Request(url.rstrip('/') + '/stop', method='POST'), timeout=3) as response:
                response.read()
        subprocess.run(['systemctl', '--user', 'stop', unit], capture_output=True, timeout=6)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = camera_status(url)
        if enabled and status is not None and status.get('ok'):
            return
        if not enabled and status is None:
            return
        time.sleep(.1)
    detail = status.get('error', '') if status else '采集服务没有响应'
    raise TimeoutError(f'相机{"开启" if enabled else "关闭"}超时：{detail}')


def read_mjpeg_frame(stream):
    while True:
        line = stream.readline(1024)
        if not line:
            raise EOFError('相机视频连接已关闭')
        if line.strip() == b'--frame':
            break
        if line.strip():
            raise ValueError('无效的 MJPEG 帧边界')
    length = None
    for _ in range(16):
        line = stream.readline(1024)
        if not line:
            raise EOFError('相机视频帧头不完整')
        if line == b'\r\n':
            break
        key, _, value = line.partition(b':')
        if key.lower() == b'content-length':
            length = int(value.strip())
    else:
        raise ValueError('相机视频帧头过长')
    if length is None or not 0 < length <= 8 * 1024 * 1024:
        raise ValueError('无效的相机帧长度')
    data = stream.read(length)
    if len(data) != length:
        raise EOFError('相机视频帧不完整')
    return data


def select_view(frame, mode):
    middle = frame.shape[1] // 2
    if mode == 'color':
        return frame[:, :middle]
    if mode == 'depth':
        return frame[:, middle:]
    return frame


class SharedCameraSource:
    def __init__(self, camera_name, start_camera=False):
        self.camera_name = camera_name
        self.offline = False
        self.quit = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.error = f'正在连接 {camera_name}…'
        self.mode = 'color'
        self.fps = 0.
        self.thread = None
        self.status_thread = None
        self.control_thread = None
        self.auto_start = start_camera
        self.camera_on = None
        self.power_busy = False
        self.power_target = None
        self.power_error = ''
        self.power_revision = 0

    def start(self):
        self.thread = threading.Thread(target=self.run, name='camera-preview', daemon=True)
        self.status_thread = threading.Thread(target=self.watch_power, name='camera-status', daemon=True)
        self.thread.start()
        self.status_thread.start()
        if self.auto_start:
            self.set_camera_power(True)

    def power_snapshot(self):
        with self.lock:
            return self.camera_on, self.power_busy, self.power_target, self.power_error

    def set_camera_power(self, enabled):
        with self.lock:
            if self.power_busy or self.quit.is_set():
                return False
            self.power_busy = True
            self.power_target = bool(enabled)
            self.power_error = ''
            self.power_revision += 1
            if not enabled:
                self.latest = None
        self.control_thread = threading.Thread(target=self.apply_power, args=(bool(enabled),),
                                               name='camera-power', daemon=True)
        self.control_thread.start()
        return True

    def apply_power(self, enabled):
        try:
            self.change_power(enabled)
            with self.lock:
                self.camera_on = enabled
                self.error = '' if enabled else '相机已关闭，点击“开启相机”恢复画面'
                if not enabled:
                    self.latest = None
                    self.fps = 0.
        except Exception as error:
            with self.lock:
                self.power_error = f'相机开关操作失败：{error}'
        finally:
            with self.lock:
                self.power_busy = False
                self.power_revision += 1

    def watch_power(self):
        while not self.quit.is_set():
            with self.lock:
                revision = self.power_revision
            try:
                status = self.service_status()
                with self.lock:
                    if not self.power_busy and revision == self.power_revision:
                        self.camera_on = status is not None
                        if status is None:
                            self.latest = None
                            self.error = '相机已关闭，点击“开启相机”恢复画面'
                        elif not status.get('ok'):
                            self.latest = None
                            self.error = status.get('error') or '正在等待相机首帧'
            except (OSError, RuntimeError, ValueError, TypeError) as error:
                with self.lock:
                    if not self.power_busy and revision == self.power_revision:
                        self.latest = None
                        self.error = f'无法读取相机状态：{error}'
            self.quit.wait(.5)

    def set_mode(self, mode):
        if mode not in MODES.values():
            raise ValueError('未知的相机视图')
        with self.lock:
            self.mode = mode

    def snapshot(self):
        with self.lock:
            latest = self.latest
            if latest is not None:
                latest = (select_view(latest[0], self.mode), latest[1])
            return latest, f'{self.camera_name} · {self.fps:.1f} FPS', self.error

    def run(self):
        while not self.quit.is_set():
            with self.lock:
                paused = self.camera_on is False or (self.power_busy and not self.power_target)
            if paused:
                self.quit.wait(.2)
                continue
            try:
                timestamps = deque(maxlen=60)
                for frame, stamp in self.frames():
                    if self.quit.is_set():
                        break
                    if not 0 <= time.time() - stamp < 1.5:
                        raise ValueError('相机画面已过期')
                    timestamps.append(time.monotonic())
                    elapsed = timestamps[-1] - timestamps[0]
                    with self.lock:
                        if self.camera_on is False or (self.power_busy and not self.power_target):
                            break
                        self.latest = (frame, stamp)
                        self.fps = (len(timestamps) - 1) / elapsed if elapsed > 0 else 0.
                        self.error = ''
            except (OSError, EOFError, RuntimeError, ValueError, HTTPException) as error:
                with self.lock:
                    self.latest = None
                    self.error = ('相机已关闭，点击“开启相机”恢复画面' if self.camera_on is False
                                  else f'等待实时相机，自动重连：{error}')
                self.quit.wait(1)


class SharedRealSenseSource(SharedCameraSource):
    def __init__(self, url, start_camera=False):
        self.url = url.rstrip('/')
        super().__init__('RealSense D435i', start_camera)

    def change_power(self, enabled):
        change_camera_power(self.url, enabled)

    def service_status(self):
        return camera_status(self.url)

    def frames(self):
        with urlopen(self.url + '/stream.mjpg', timeout=2) as stream:
            while not self.quit.is_set():
                jpeg = read_mjpeg_frame(stream)
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError('相机图像解码失败')
                yield frame, time.time()


class CameraHub:
    def __init__(self, sources, selected='realsense'):
        self.sources = sources
        self.selected = selected
        self.offline = False
        self.quit = threading.Event()
        self.thread = None
        self.select(selected)

    def select(self, camera):
        if camera not in self.sources:
            raise ValueError('未知的相机')
        self.selected = camera

    def start(self):
        for source in self.sources.values():
            source.start()
        self.thread = threading.Thread(target=self.wait_for_readers, name='camera-readers', daemon=True)
        self.thread.start()

    def wait_for_readers(self):
        self.quit.wait()
        for source in self.sources.values():
            source.quit.set()
        for source in self.sources.values():
            for worker in (source.thread, source.status_thread, source.control_thread):
                if worker is not None:
                    worker.join()

    def snapshot(self):
        return self.sources[self.selected].snapshot()

    def set_mode(self, mode):
        for source in self.sources.values():
            source.set_mode(mode)


class DepthCameraWindow(AobiWindow):
    def __init__(self, root, source):
        super().__init__(root, source, name=source.selected, heading='RGB-D 双相机',
                         geometry='720x590-36+84')
        root.title('RGB-D Cameras - RealSense + Orbbec')
        root.minsize(600, 400)
        self.topmost.set(True)
        root.attributes('-topmost', True)
        self.mode = tk.StringVar(value='彩色')
        selection_row = ttk.Frame(root, padding=(10, 4))
        selection_row.pack(fill='x', before=self.canvas)
        self.camera_labels = {item.camera_name: key for key, item in source.sources.items()}
        self.camera = tk.StringVar(value=source.sources[source.selected].camera_name)
        ttk.Label(selection_row, text='当前画面：').pack(side='left')
        camera_selector = ttk.Combobox(selection_row, textvariable=self.camera,
                                       values=list(self.camera_labels), state='readonly', width=26,
                                       font=self.font)
        camera_selector.pack(side='left', padx=(0, 8))
        camera_selector.bind('<<ComboboxSelected>>', lambda _event: self.switch_camera())
        selector = ttk.Combobox(selection_row, textvariable=self.mode,
                               values=list(MODES), state='readonly', width=5, font=self.font)
        selector.pack(side='right', padx=5)
        selector.bind('<<ComboboxSelected>>', lambda _event: source.set_mode(MODES[self.mode.get()]))
        ttk.Label(selection_row, text='画面模式：').pack(side='right')
        power_row = ttk.Frame(root, padding=(10, 4))
        power_row.pack(fill='x', before=self.canvas)
        self.power_buttons = {}
        self.power_labels = {}
        for key, item in source.sources.items():
            controls = ttk.Frame(power_row)
            controls.pack(side='left', fill='x', expand=True, padx=(0, 10))
            label = ttk.Label(controls, text=item.camera_name)
            label.pack(anchor='w')
            button = ttk.Button(controls, text='读取状态…', state='disabled',
                                command=lambda camera=key: self.toggle_camera(camera))
            button.pack(side='left', pady=4)
            state_label = ttk.Label(controls, text='正在连接…')
            state_label.pack(side='left', padx=8)
            self.power_buttons[key] = button
            self.power_labels[key] = state_label
        root.bind('<Key-1>', lambda _event: self.switch_mode('彩色'))
        root.bind('<Key-2>', lambda _event: self.switch_mode('深度'))
        root.bind('<Key-3>', lambda _event: self.switch_mode('并排'))

    def switch_mode(self, mode):
        self.mode.set(mode)
        self.source.set_mode(MODES[mode])

    def switch_camera(self):
        self.source.select(self.camera_labels[self.camera.get()])
        self.name = self.source.selected
        self.draw_key = None
        self.notice_until = 0.

    def toggle_camera(self, camera):
        source = self.source.sources[camera]
        enabled, busy, _, _ = source.power_snapshot()
        if not busy:
            if camera == 'orbbec' and enabled and not messagebox.askyesno(
                    '关闭奥比相机', '奥比相机与抓取程序共用 RGB-D 采集。\n'
                    '关闭会释放设备并中断共享画面；请先确认没有抓取任务。\n是否关闭？', parent=self.root):
                return
            source.set_camera_power(not enabled)

    def tick(self):
        if self.closing:
            return
        super().tick()
        for camera, source in self.source.sources.items():
            enabled, busy, target, error = source.power_snapshot()
            label = ('正在开启…' if target else '正在关闭…') if busy else (
                '关闭相机' if enabled else '开启相机')
            self.power_buttons[camera].configure(text=label,
                state='disabled' if busy or enabled is None else 'normal')
            latest, _, stream_error = source.snapshot()
            live = latest is not None and 0 <= time.time() - latest[1] < 1.5
            summary = '实时传输' if live else '等待画面' if enabled else '已关闭'
            if error or enabled and stream_error:
                summary = '连接异常'
            self.power_labels[camera].configure(text='切换中…' if busy else summary)
        active = self.source.sources[self.source.selected]
        enabled, busy, target, error = active.power_snapshot()
        if busy or enabled is False:
            self.canvas.itemconfigure(self.image_item, state='hidden')
            self.canvas.coords(self.message_item, self.canvas.winfo_width() / 2,
                               self.canvas.winfo_height() / 2)
            message = ('正在开启相机…' if target else '正在关闭相机，释放设备…') if busy else (
                '相机已关闭\n点击“开启相机”即可恢复实时画面')
            self.canvas.itemconfigure(self.message_item, state='normal', text=message)
            self.status.configure(text=message.replace('\n', ' · '))
            self.save_button.configure(state='disabled')
        if error:
            self.status.configure(text=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8766')
    parser.add_argument('--start-camera', action='store_true', help='打开窗口时自动开启相机')
    parser.add_argument('--start-orbbec', action='store_true', help='打开窗口时自动开启奥比相机')
    parser.add_argument('--camera', choices=('realsense', 'orbbec'), default='realsense',
                        help='最先显示哪台相机，不影响其他相机的开关状态')
    args = parser.parse_args()
    try:
        root = tk.Tk(className='rgbd-cameras')
    except tk.TclError as error:
        print(f'无法打开相机小窗口，请在图形桌面运行：{error}', file=sys.stderr)
        return 1
    from orbbec_preview import SharedOrbbecSource

    source = CameraHub({
        'realsense': SharedRealSenseSource(args.url, start_camera=args.start_camera),
        'orbbec': SharedOrbbecSource(start_camera=args.start_orbbec),
    }, selected=args.camera)
    window = DepthCameraWindow(root, source)
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: root.after(0, window.close))
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
