"""Resident camera lifecycle with synthetic frames; never opens USB or CAN."""
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import grasp_camera as camera
import persistent_worker_client as ipc


@pytest.fixture
def synthetic_service(monkeypatch):
    with tempfile.TemporaryDirectory(prefix='camera-ipc-') as folder:
        root=Path(folder);monkeypatch.setattr(ipc,'PERSISTENT_ROOT',root)
        script=root/'synthetic.py'
        script.write_text('''import json,os,signal,sys,time
from pathlib import Path
import numpy as np
import camera_worker
from grasp_camera import CameraSource,PROFILE,guard
root=Path(__file__).parent
class Synthetic(CameraSource):
    def __init__(self):
        super().__init__(persistent=False,snapshot_path=root/'frames.npz')
        self.source='synthetic test only; no USB'
        os.write(1,b'synthetic native camera SDK log\\n')
        with (root/'opens').open('a') as f:f.write('opened\\n')
    def loop(self):
        while not self.quit.is_set():
            self.publish({'color':np.zeros((530,848,3),np.uint8),
                'depth':np.ones((530,848),np.float32),'timestamp_s':np.array(time.time()),
                'camera_matrix':guard.K,'distortion':guard.D},
                {'device':{'serial':PROFILE['camera_serial']},'distortion_policy':'test'})
            self.quit.wait(.03)
    def close(self):
        super().close()
        with (root/'closes').open('a') as f:f.write('closed\\n')
original=camera_worker.ResidentCamera
camera_worker.ResidentCamera=lambda *args:original(Synthetic)
camera_worker.main()
''')
        original=ipc.PersistentJsonWorker
        command=[sys.executable,'-u',str(script)]
        # The subprocess imports production code, but every frame is synthetic
        # and its output stays in this temporary test directory.
        import os
        monkeypatch.setenv('PYTHONPATH',str(ROOT/'scripts')+':'+str(ROOT/'src')+':'+os.environ.get('PYTHONPATH',''))
        monkeypatch.setattr(ipc,'PersistentJsonWorker',lambda name,cmd:original(name,command,timeout_s=5.))
        yield root
        socket=root/'camera.sock'
        if socket.exists():
            try:ipc.socket_request(socket,{'_worker_control':'shutdown'},timeout_s=2.)
            except (OSError,RuntimeError,TimeoutError):pass
        end=time.monotonic()+4
        while socket.exists() and time.monotonic()<end:time.sleep(.02)


def wait_ready(source):
    end=time.monotonic()+5
    while True:
        try:source.health();return
        except RuntimeError:
            if source.failed or time.monotonic()>end:raise
            time.sleep(.02)


def test_camera_stays_open_and_supplies_new_frames_to_the_next_task(synthetic_service):
    first=camera.CameraSource(persistent=True);first.start()
    try:
        wait_ready(first);initial=first.frame();info=first.service_info
        assert not info['worker_reused']
    finally:first.close()
    assert (synthetic_service/'camera.sock').exists()
    time.sleep(.08)
    # An ordinary legacy client automatically shares an existing service.
    second=camera.CameraSource();second.start()
    try:
        wait_ready(second);fresh=second.frame()
        assert second.service_info['worker_reused']
        assert second.service_info['camera_pid']==info['camera_pid']
        assert float(fresh['timestamp_s'])>float(initial['timestamp_s'])
        assert (synthetic_service/'opens').read_text().splitlines()==['opened']
        assert not (synthetic_service/'closes').exists()
        assert 'synthetic native camera SDK log' in (synthetic_service/'camera.worker.log').read_text()
    finally:second.close()
    ipc.socket_request(synthetic_service/'camera.sock',{'_worker_control':'shutdown'})
    end=time.monotonic()+4
    while not (synthetic_service/'closes').exists() and time.monotonic()<end:time.sleep(.02)
    assert (synthetic_service/'closes').read_text().splitlines()==['closed']


def test_resident_reader_rejects_stale_frames_using_original_rules(monkeypatch,tmp_path):
    path=tmp_path/'stale.npz'
    np.savez(path,color=np.zeros((530,848,3),np.uint8),depth=np.ones((530,848)),
             timestamp_s=time.time()-5,camera_matrix=camera.guard.K,distortion=camera.guard.D)
    class Worker:
        def request(self,*args,**kwargs):return {'ok':True,'result':{
            'source':'test','started_at':time.time()-10,'frame_path':str(path),
            'metadata':{'device':{'serial':camera.PROFILE['camera_serial']}}}}
    monkeypatch.setattr(ipc,'PersistentJsonWorker',lambda *a:Worker())
    source=camera.CameraSource(persistent=True);source.resident_loop()
    assert source.failed and source.latest is None
    assert '过期' in source.error


def test_offline_source_does_not_launch_a_resident_device(monkeypatch):
    monkeypatch.setattr(ipc,'PersistentJsonWorker',lambda *a:pytest.fail('offline source opened a service'))
    source=camera.CameraSource(offline=True,persistent=True);source.start()
    assert source.thread is None


def test_explicit_direct_source_preserves_direct_loop(monkeypatch):
    calls=[];source=camera.CameraSource(persistent=False)
    monkeypatch.setattr(source,'loop',lambda:calls.append('direct'))
    monkeypatch.setattr(source,'resident_loop',lambda:pytest.fail('direct mode used the resident camera'))
    source.start();source.thread.join(1.)
    assert calls==['direct']
