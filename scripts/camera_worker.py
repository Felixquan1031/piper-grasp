#!/usr/bin/env python3
"""Keep one RGB-D source open across tasks; stdout is JSON IPC only."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]

class ResidentCamera:
    def __init__(self,camera_factory=None):
        if camera_factory is None:
            from grasp_camera import CameraSource
            camera_factory=lambda:CameraSource(persistent=False,snapshot_path=os.environ.get('PIPER_SHARED_RGBD'))
        self.camera=camera_factory()
        self.started_at=time.time();self.started=time.monotonic();self.open_seconds=None;self.requests=0
        self.camera.start()

    def ready(self):
        started=time.monotonic()
        while True:
            try:
                stamp=self.camera.health()
                # In-memory publish precedes the atomic snapshot replacement.
                if not self.camera.snapshot_path.exists():raise RuntimeError('等待首帧写入')
                import numpy as np
                with np.load(self.camera.snapshot_path,allow_pickle=False) as frame:
                    if float(frame['timestamp_s'])<self.started_at:raise RuntimeError('等待本次服务的新帧')
                break
            except RuntimeError as error:
                elapsed=time.monotonic()-started
                stale=str(error)=='相机帧已过期，请检查连接'
                if self.camera.failed or elapsed>=15. or (stale and elapsed>=1.):raise
                time.sleep(.02)
        if self.open_seconds is None:self.open_seconds=time.monotonic()-self.started
        reused=self.requests>0;self.requests+=1
        return {'source':self.camera.source,'frame_path':str(self.camera.snapshot_path.resolve()),
            'metadata':self.camera.metadata,'timestamp_s':stamp,'started_at':self.started_at,
            'camera_pid':os.getpid(),'worker_reused':reused,'camera_open_seconds':self.open_seconds,
            'request_ready_seconds':time.monotonic()-started}

    def close(self):self.camera.close()


def serve(camera_factory=None,*,input_stream=None,output_stream=None):
    camera=None
    try:
        for line in input_stream or sys.stdin:
            try:
                request=json.loads(line)
                if request.get('action')!='ready':raise ValueError('Unknown camera request')
                if camera is None:camera=ResidentCamera(camera_factory)
                try:
                    result=camera.ready()
                except RuntimeError as error:
                    if str(error)!='相机帧已过期，请检查连接':raise
                    # Reopen the camera once after USB re-enumeration or a
                    # frozen feed. The replacement must pass the same fresh
                    # frame and calibration checks before any caller proceeds.
                    camera.close();camera=None
                    camera=ResidentCamera(camera_factory)
                    result=camera.ready()
                    result['reopened_after_stale']=True
                response={'ok':True,'result':result}
            except Exception as error:
                response={'ok':False,'error':str(error)}
                if camera is not None and camera.camera.failed:
                    camera.close();camera=None
            print(json.dumps(response),file=output_stream or sys.stdout,flush=True)
    finally:
        if camera is not None:camera.close()


def main():
    # Orbbec's native SDK may log directly to file descriptor 1. Keep those
    # messages out of the protocol as well as Python-level print statements.
    protocol=os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    def stop(*_):raise SystemExit(0)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    serve(output_stream=protocol)


if __name__=='__main__':main()
