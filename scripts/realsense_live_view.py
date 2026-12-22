#!/usr/bin/env python3
"""Local-only RealSense RGB/depth preview; never imports robot or CAN code."""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np


class LiveFrames:
    def __init__(self, stop):
        self.stop = stop
        self.condition = threading.Condition()
        self.jpeg = None
        self.sequence = 0
        self.received_at = None
        self.timestamps = deque(maxlen=90)
        self.metadata = {}
        self.error = '正在连接相机'
        self.color_frames = deque(maxlen=60)

    def publish(self, jpeg, metadata, *, color_jpeg=None, timestamp_s=None,
                device_timestamp_ms=None):
        with self.condition:
            self.jpeg = jpeg
            self.metadata = metadata
            self.sequence += 1
            self.received_at = time.monotonic()
            self.timestamps.append(self.received_at)
            self.error = ''
            if color_jpeg is not None:
                self.color_frames.append((time.time() if timestamp_s is None else timestamp_s,
                                          self.sequence, color_jpeg, device_timestamp_ms))
            self.condition.notify_all()

    def fail(self, error):
        with self.condition:
            self.error = str(error)
            self.condition.notify_all()

    def status(self):
        with self.condition:
            age = None if self.received_at is None else time.monotonic() - self.received_at
            elapsed = self.timestamps[-1] - self.timestamps[0] if len(self.timestamps) > 1 else 0
            return {
                'ok': not self.stop.is_set() and not self.error and age is not None and age < 2,
                'error': self.error,
                'frame_count': self.sequence,
                'age_s': age,
                'fps': (len(self.timestamps) - 1) / elapsed if elapsed > 0 else 0,
                'metadata': self.metadata,
                'color_recording_api_version': 1,
            }

    def latest(self, previous=-1):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence != previous or self.stop.is_set(), timeout=1)
            fresh = self.received_at is not None and time.monotonic() - self.received_at < 2
            if self.stop.is_set() or self.error or not fresh or self.sequence == previous:
                return self.sequence, None
            return self.sequence, self.jpeg

    def color_frame(self, target=None):
        with self.condition:
            if (self.stop.is_set() or self.error or self.received_at is None or
                    time.monotonic() - self.received_at >= 2 or not self.color_frames):
                return None
            if target is None:
                return self.color_frames[-1]
            return min(self.color_frames, key=lambda frame: abs(frame[0] - target))


def depth_preview(depth, scale):
    distance = depth.astype(np.float32) * scale
    normalized = np.clip((distance - .2) / 9.8, 0, 1)
    image = cv2.applyColorMap(((1 - normalized) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[depth == 0] = 0
    return image


def acquire(state, serial, width, height, fps):
    import pyrealsense2 as rs

    while not state.stop.is_set():
        pipeline = None
        started = False
        try:
            pipeline = rs.pipeline()
            devices = list(rs.context().query_devices())
            if not devices:
                raise RuntimeError('未找到 RealSense，请检查 USB 连接')
            if not serial:
                if len(devices) != 1:
                    raise RuntimeError('检测到多个 RealSense，请用 --serial 指定相机')
                serial = devices[0].get_info(rs.camera_info.serial_number)
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            profile = pipeline.start(config)
            started = True
            device = profile.get_device()
            scale = device.first_depth_sensor().get_depth_scale()
            metadata = {
                'name': device.get_info(rs.camera_info.name),
                'serial': device.get_info(rs.camera_info.serial_number),
                'firmware': device.get_info(rs.camera_info.firmware_version),
                'usb': device.get_info(rs.camera_info.usb_type_descriptor),
                'resolution': [width, height],
                'configured_fps': fps,
                'depth_scale_m': scale,
                'depth_aligned_to_color': False,
                'robot_commands': False,
            }
            print(json.dumps(metadata, ensure_ascii=False), flush=True)
            while not state.stop.is_set():
                frames = pipeline.wait_for_frames(1000)
                color_frame = frames.get_color_frame()
                depth_frame = frames.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                timestamp_s = time.time()
                color = np.asanyarray(color_frame.get_data())
                depth = np.asanyarray(depth_frame.get_data())
                preview = np.hstack((color, depth_preview(depth, scale)))
                success, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 85])
                color_ok, color_encoded = cv2.imencode('.jpg', color, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if success and color_ok:
                    state.publish(encoded.tobytes(), metadata, color_jpeg=color_encoded.tobytes(),
                                  timestamp_s=timestamp_s,
                                  device_timestamp_ms=color_frame.get_timestamp())
        except Exception as error:
            state.fail(error)
            print(f'CAMERA_ERROR: {error}', flush=True)
        finally:
            if started:
                pipeline.stop()
        state.stop.wait(2)


def create_server(state, port):
    page = Path(__file__).with_suffix('.html').read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_body(self, status, content_type, body, headers=None):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
            for name, value in (headers or {}).items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path == '/':
                    self.send_body(200, 'text/html; charset=utf-8', page)
                elif path == '/status':
                    self.send_body(200, 'application/json', json.dumps(state.status()).encode())
                elif path == '/frame.jpg':
                    _, jpeg = state.latest()
                    self.send_body(200 if jpeg else 503, 'image/jpeg' if jpeg else 'text/plain',
                                   jpeg or b'No fresh camera frame')
                elif path == '/color.jpg':
                    query = parse_qs(urlsplit(self.path).query)
                    try:
                        target = float(query['timestamp_s'][0]) if 'timestamp_s' in query else None
                        if target is not None and not math.isfinite(target):
                            raise ValueError('non-finite timestamp')
                    except (ValueError, IndexError):
                        self.send_error(400)
                        return
                    frame = state.color_frame(target)
                    if frame is None:
                        self.send_error(503)
                        return
                    stamp, sequence, jpeg, device_stamp = frame
                    self.send_body(200, 'image/jpeg', jpeg, {
                        'X-Capture-Timestamp': repr(stamp), 'X-Frame-Number': sequence,
                        'X-Device-Timestamp-Ms': '' if device_stamp is None else device_stamp,
                    })
                elif path == '/stream.mjpg':
                    sequence, jpeg = state.latest()
                    if jpeg is None:
                        self.send_body(503, 'text/plain', b'No fresh camera frame')
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
                    self.end_headers()
                    while not state.stop.is_set():
                        header = (f'--frame\r\nContent-Type: image/jpeg\r\n'
                                  f'Content-Length: {len(jpeg)}\r\n'
                                  f'X-Frame-Number: {sequence}\r\n\r\n').encode()
                        self.wfile.write(header + jpeg + b'\r\n')
                        self.wfile.flush()
                        sequence, jpeg = state.latest(sequence)
                        if jpeg is None:
                            break
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            expected_host = f'127.0.0.1:{self.server.server_port}'
            origin = self.headers.get('Origin')
            if (self.headers.get('Host') != expected_host or
                    origin not in (None, f'http://{expected_host}')):
                self.send_error(403)
                return
            if self.path != '/stop':
                self.send_error(404)
                return
            self.send_body(200, 'application/json', b'{"stopped": true}')
            state.stop.set()
            with state.condition:
                state.condition.notify_all()
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', default='')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()
    stop = threading.Event()
    state = LiveFrames(stop)
    server = create_server(state, args.port)
    worker = threading.Thread(target=acquire,
                              args=(state, args.serial, args.width, args.height, args.fps),
                              daemon=True)

    def shutdown(*_):
        stop.set()
        with state.condition:
            state.condition.notify_all()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, shutdown)
    worker.start()
    print(f'CAMERA_URL=http://127.0.0.1:{server.server_port}', flush=True)
    try:
        server.serve_forever(poll_interval=.2)
    finally:
        stop.set()
        with state.condition:
            state.condition.notify_all()
        worker.join(timeout=5)
        server.server_close()


if __name__ == '__main__':
    main()
