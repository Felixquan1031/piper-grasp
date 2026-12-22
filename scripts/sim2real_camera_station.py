#!/usr/bin/env python3
"""Read-only RGB-D station for scene measurements. No robot/CAN imports."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import signal
import sys
import threading
import time
from zoneinfo import ZoneInfo

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from eye_in_hand_toolkit.hardware import OrbbecCamera


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    lock = threading.Lock()
    state = {'error': '正在连接相机', 'timestamp_s': 0., 'jpeg': None, 'metadata': {}}
    frames = deque(maxlen=45)

    def acquire():
        try:
            with OrbbecCamera(timeout_ms=500, align_depth=True) as camera:
                # This SDK exposes AlignFilter's rectified-depth default as read-only.
                # Rectify RGB into the SAME pinhole grid before pairing the streams.
                if camera.align_filter.get_config_value('TargetDistortion') != 0:
                    raise RuntimeError('Expected rectified aligned depth')
                aligned_set = None
                for _ in range(30):
                    raw_set = camera.pipeline.wait_for_frames(1000)
                    if raw_set is None:
                        continue
                    processed = camera.align_filter.process(raw_set)
                    if processed is None:
                        continue
                    candidate = processed.as_frame_set()
                    if candidate.get_depth_frame() is not None and candidate.get_color_frame() is not None:
                        aligned_set = candidate
                        break
                if aligned_set is None:
                    raise RuntimeError('No complete RGB-D frames for metadata verification')
                profile = aligned_set.get_depth_frame().get_stream_profile().as_video_stream_profile()
                intr = profile.get_intrinsic()
                aligned_K = np.array([[intr.fx, 0., intr.cx], [0., intr.fy, intr.cy], [0., 0., 1.]])
                if not np.allclose(aligned_K, camera.camera_matrix, atol=1e-5):
                    raise RuntimeError('Aligned depth intrinsics differ from configured RGB grid')
                aligned_D = profile.get_distortion()
                if any(abs(getattr(aligned_D, k)) > 1e-8 for k in ('k1','k2','p1','p2','k3','k4','k5','k6')):
                    raise RuntimeError('Aligned depth distortion is not zero')
                metadata = {'device': camera.device_info,
                            'camera_matrix': camera.camera_matrix.tolist(),
                            'distortion': np.zeros(8).tolist(),
                            'factory_color_distortion': camera.distortion.tolist(),
                            'alignment': 'depth_to_color_TargetDistortion_0; RGB rectified to same K',
                            'aligned_depth_intrinsics_verified': True,
                            'aligned_depth_distortion_verified_zero': True,
                            'resolution': [intr.width, intr.height],
                            'robot_commands': False,
                            'coordinate_system': 'OpenCV optical: x right, y down, z forward; meters'}
                (args.output / 'camera_metadata.json').write_text(json.dumps(metadata, indent=2))
                count = 0
                while not stop.is_set():
                    frame = camera.read()
                    stamp = frame.timestamp_s
                    color = cv2.undistort(frame.color_bgr, frame.camera_matrix,
                                         frame.distortion, None, frame.camera_matrix)
                    ok, encoded = cv2.imencode('.jpg', color, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    if not ok:
                        continue
                    entry = (stamp, color, frame.depth_m)
                    with lock:
                        frames.append(entry)
                        state.update(timestamp_s=stamp, jpeg=encoded.tobytes(), metadata=metadata, error='')
                    count += 1
                    if count % 10 == 0:
                        tmp = args.output / 'live_color.tmp.jpg'
                        cv2.imwrite(str(tmp), color)
                        tmp.replace(args.output / 'live_color.jpg')
        except Exception as exc:
            with lock:
                state['error'] = str(exc)
            print(f'CAMERA_ERROR: {exc}', flush=True)

    def capture():
        with lock:
            entries = list(frames)
            metadata = dict(state['metadata'])
        if len(entries) < 10 or time.time() - entries[-1][0] > 1.5:
            raise RuntimeError('没有足够的新鲜 RGB-D 帧')
        folder = args.output / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('capture_%Y%m%d_%H%M%S_%f')
        folder.mkdir()
        np.savez_compressed(folder / 'rgbd.npz',
                            color=entries[-1][1],
                            depth_m=np.stack([x[2] for x in entries]),
                            timestamps_s=np.array([x[0] for x in entries]),
                            camera_matrix=np.array(metadata['camera_matrix']),
                            distortion=np.array(metadata['distortion']))
        cv2.imwrite(str(folder / 'color.png'), entries[-1][1])
        metadata.update(frames=len(entries), captured_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                        timestamp_start_s=entries[0][0], timestamp_end_s=entries[-1][0])
        (folder / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
        (args.output / 'latest_capture.json').write_text(json.dumps({'path': str(folder.resolve())}))
        return {'path': str(folder.resolve()), 'frames': len(entries)}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == '/':
                body = '''<!doctype html><meta charset="utf-8"><title>四瓶实物测量 · RGB-D</title>
<style>body{background:#101820;color:#e8eff5;font:16px sans-serif;margin:24px}img{max-width:100%;max-height:80vh;object-fit:contain}button{padding:10px;margin:10px}#s{color:#7de8b5}</style>
<h2>Gemini 305g · 四瓶实物测量</h2><div id="s">正在连接实时画面…</div>
<img id="v"><br><button onclick="fetch('/capture',{method:'POST'}).then(r=>r.json()).then(x=>document.querySelector('#c').textContent=JSON.stringify(x))">保存 RGB-D 多帧</button><span id="c"></span>
<script>let busy=false;setInterval(async()=>{if(busy)return;busy=true;try{let s=await(await fetch('/status',{cache:'no-store'})).json();let live=s.age_s<1.5&&!s.error;document.querySelector('#s').textContent=live?'实时 RGB-D · 848 × 530 · '+new Date(s.timestamp_s*1000).toLocaleTimeString('zh-CN',{timeZone:'Asia/Shanghai'}):'画面中断：'+s.error;document.querySelector('#v').style.visibility=live?'visible':'hidden';if(live){let b=await(await fetch('/frame.jpg?t='+s.timestamp_s)).blob();let v=document.querySelector('#v');let old=v.src;v.src=URL.createObjectURL(b);if(old)URL.revokeObjectURL(old)}}catch(e){document.querySelector('#s').textContent='连接中断';document.querySelector('#v').style.visibility='hidden'}finally{busy=false}},120);</script>'''.encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
            elif self.path.startswith('/frame.jpg'):
                with lock:
                    body = state['jpeg'] if time.time() - state['timestamp_s'] < 1.5 else None
                if body is None:
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
            elif self.path == '/status':
                with lock:
                    body = json.dumps({k: v for k, v in state.items() if k != 'jpeg'} |
                                      {'age_s': time.time()-state['timestamp_s'], 'buffer_frames': len(frames)}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
            elif self.path == '/rgbd.npz':
                with lock:
                    entry = frames[-1] if frames else None
                    metadata = dict(state['metadata'])
                if entry is None or time.time()-entry[0] > .8:
                    self.send_error(503)
                    return
                stream = io.BytesIO()
                np.savez(stream, timestamp_s=np.array(entry[0]), color=entry[1], depth=entry[2],
                         camera_matrix=np.array(metadata['camera_matrix']),
                         distortion=np.array(metadata['distortion']))
                body = stream.getvalue()
                self.send_response(200)
                self.send_header('Content-Type', 'application/octet-stream')
            else:
                self.send_error(404)
                return
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != '/capture':
                self.send_error(404)
                return
            try:
                result = capture()
                status = 200
            except Exception as exc:
                result, status = {'error': str(exc)}, 503
            body = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    worker = threading.Thread(target=acquire, daemon=True)
    worker.start()
    def shutdown(*_):
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, shutdown)
    print(f'CAMERA_URL=http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever(poll_interval=.2)
    finally:
        stop.set()
        worker.join(timeout=5)
        server.server_close()


if __name__ == '__main__':
    main()
