#!/usr/bin/env python3
"""Standalone Orbbec preview. No robot connection or motion commands."""
from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from datetime import datetime
from pathlib import Path
from tkinter import ttk
from zipfile import BadZipFile

import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
SHARED_PATHS = (
    ROOT / 'runtime/grasp/latest_rgbd.npz',
    ROOT / 'results/bottle_observation_20260911/latest_rgbd.npz',
)
MAX_AGE = 1.5


def read_shared(paths=SHARED_PATHS):
    """Return only fresh color frames; never display old captures as live."""
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as data:
                stamp = float(data['timestamp_s'])
                if not 0 <= time.time() - stamp < MAX_AGE:
                    continue
                color = data['color'].copy()
            if color.dtype != np.uint8 or color.ndim != 3 or color.shape[2] != 3:
                continue
            if min(color.shape[:2]) == 0:
                continue
            return color, stamp
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            continue
    return None


class PreviewSource:
    def __init__(self, offline=False):
        self.offline = offline
        self.quit = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.source = ''
        self.error = '离线界面检查' if offline else '正在连接相机…'
        self.thread = None

    def start(self):
        if not self.offline:
            self.thread = threading.Thread(target=self.run, name='aobi-camera', daemon=True)
            self.thread.start()

    def snapshot(self):
        with self.lock:
            return self.latest, self.source, self.error

    def publish(self, color, stamp, source):
        with self.lock:
            self.latest = (color, stamp)
            self.source = source
            self.error = ''

    def fail(self, error):
        with self.lock:
            self.latest = None
            self.error = str(error)

    def run(self):
        # Import the camera adapter only here; no grasp engine or CAN interface.
        from eye_in_hand_toolkit.hardware import OrbbecCamera

        while not self.quit.is_set():
            shared = read_shared()
            if shared is not None:
                self.publish(*shared, '共享实时画面')
                self.quit.wait(.06)
                continue
            try:
                with OrbbecCamera(timeout_ms=300) as camera:
                    while not self.quit.is_set():
                        frame = camera.read()
                        self.publish(frame.color_bgr, frame.timestamp_s, '直连 Gemini 305g')
            except Exception as exc:
                self.fail(f'等待相机，自动重试：{exc}')
                self.quit.wait(2)


class AobiWindow:
    def __init__(self, root, source, *, name='aobi', heading='aobi  ·  相机视野',
                 geometry='680x500'):
        self.root = root
        self.source = source
        self.name = name
        self.photo = None
        self.draw_key = None
        self.notice = ''
        self.notice_until = 0.
        self.closing = False
        root.title(name)
        root.geometry(geometry)
        root.minsize(400, 320)
        root.configure(bg='#eef2f6')
        line = tkfont.Font(root=root, family='Sans', size=-14).metrics('linespace')
        font = ('Sans', -max(7, round(14 * min(1., 18. / line))))
        self.font = font
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TFrame', background='#eef2f6')
        style.configure('TLabel', background='#eef2f6', font=font)
        style.configure('TButton', font=font, padding=(8, 5))
        style.configure('TCheckbutton', background='#eef2f6', font=font)
        toolbar = ttk.Frame(root, padding=(10, 8))
        self.toolbar = toolbar
        toolbar.pack(fill='x')
        ttk.Label(toolbar, text=heading).pack(side='left')
        self.topmost = tk.BooleanVar(value=False)
        ttk.Checkbutton(toolbar, text='置顶', variable=self.topmost,
                        command=lambda: root.attributes('-topmost', self.topmost.get())).pack(side='right')
        self.save_button = ttk.Button(toolbar, text='截图', command=self.save, state='disabled')
        self.save_button.pack(side='right', padx=8)
        self.canvas = tk.Canvas(root, bg='#111c26', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=10)
        self.image_item = self.canvas.create_image(0, 0, anchor='center')
        self.message_item = self.canvas.create_text(0, 0, fill='#d5e1ec', font=font, justify='center')
        self.status = ttk.Label(root, text='正在准备…', padding=(10, 8), wraplength=640)
        self.status.pack(fill='x')
        root.bind('<Escape>', lambda _event: self.close())
        root.bind('<Control-s>', lambda _event: self.save())
        root.protocol('WM_DELETE_WINDOW', self.close)
        source.start()
        root.after(50, self.tick)

    def tick(self):
        if self.closing:
            return
        latest, source, error = self.source.snapshot()
        width, height = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        self.status.configure(wraplength=max(200, self.root.winfo_width() - 24))
        live = latest is not None and 0 <= time.time() - latest[1] < MAX_AGE
        self.save_button.configure(state='normal' if live else 'disabled')
        if live:
            color, stamp = latest
            key = (stamp, width, height)
            if key != self.draw_key:
                img = Image.fromarray(color[:, :, ::-1])
                img.thumbnail((width, height), Image.Resampling.BILINEAR)
                self.photo = ImageTk.PhotoImage(img, master=self.root)
                self.canvas.itemconfigure(self.image_item, image=self.photo, state='normal')
                self.canvas.coords(self.image_item, width / 2, height / 2)
                self.draw_key = key
            self.canvas.itemconfigure(self.message_item, state='hidden')
            text = f'实时  ·  {source}  ·  {color.shape[1]} × {color.shape[0]}'
        else:
            self.draw_key = None
            self.canvas.itemconfigure(self.image_item, state='hidden')
            self.canvas.coords(self.message_item, width / 2, height / 2)
            self.canvas.itemconfigure(self.message_item, state='normal', width=max(100, width - 40),
                                      text='离线界面检查' if self.source.offline else '等待实时画面…\n请检查相机连接；若被其他程序占用，请先释放相机。')
            text = error or '画面已中断，正在等待新帧…'
        self.status.configure(text=self.notice if time.monotonic() < self.notice_until else text)
        self.root.after(60, self.tick)

    def save(self):
        latest, _, _ = self.source.snapshot()
        if latest is None or not 0 <= time.time() - latest[1] < MAX_AGE:
            return
        try:
            folder = ROOT / 'results' / self.name
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{self.name}_{datetime.now():%Y%m%d_%H%M%S_%f}.png'
            Image.fromarray(latest[0][:, :, ::-1]).save(path)
            self.notice = f'截图已保存：results/{self.name}/{path.name}'
        except OSError as exc:
            self.notice = f'截图保存失败：{exc}'
        self.notice_until = time.monotonic() + 5

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.source.quit.set()
        self.root.withdraw()
        # The worker owns and closes the SDK pipeline; never stop it during read().
        self.wait_for_camera()

    def wait_for_camera(self):
        if self.source.thread is not None and self.source.thread.is_alive():
            self.root.after(100, self.wait_for_camera)
        else:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description='aobi：独立奥比中光相机预览小窗口')
    parser.add_argument('--offline', action='store_true', help='只检查窗口，不连接相机')
    args = parser.parse_args()
    try:
        root = tk.Tk(className='aobi')
    except tk.TclError as exc:
        print(f'aobi 无法打开窗口，请在图形桌面运行：{exc}', file=sys.stderr)
        return 1
    window = AobiWindow(root, PreviewSource(args.offline))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: root.after(0, window.close))
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
