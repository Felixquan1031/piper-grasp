"""Startup data flow and unchanged observation acceptance, without hardware."""
import contextlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import bottle_pick as pick


def test_joint_initial_state_never_captures_or_saves_a_zero_pose_image(monkeypatch,tmp_path):
    state={'joints_mdeg':[0]*6,'timestamps':[123.]*3}
    arm=SimpleNamespace(run=tmp_path,state=lambda **kw:state,event=lambda *a:None,
                        capture=lambda:pytest.fail('zero pose captured RGB-D'))
    monkeypatch.setattr(pick,'save_frame',lambda *a:pytest.fail('zero pose image saved'))
    frame,q=pick.initial_observation_state(arm,tmp_path,joint_feedback=True)
    assert frame is None
    np.testing.assert_array_equal(q,np.zeros(6))
    assert json.loads((tmp_path/'initial_state.json').read_text())['state']==state


@pytest.mark.parametrize('problem',[None,'table:link7','self:link3:link7','camera:table'])
def test_gpu_observation_path_uses_same_samples_and_rejects_original_problems(monkeypatch,problem):
    config=pick.load_config(pick.CONFIG);seen=[]
    def check(path,opening,cancel):
        cancel();seen.append(np.asarray(path))
        assert opening==config['actual_max_opening_m']
        rows=[{'problems':[]} for _ in path]
        if problem:rows[len(rows)//2]['problems']=[problem]
        return {'samples':rows,'backend':'warp_home_sweep_float64','geometry_seconds':.01}
    monkeypatch.setattr('go_zero.make_home_scene',lambda *a:pytest.fail('GPU observation instantiated FCL'))
    backend=SimpleNamespace(observation_path=check)
    if problem:
        with pytest.raises(RuntimeError,match=problem):
            pick.plan_configured_observation(np.zeros(6),config,geometry_backend=backend)
    else:
        result=pick.plan_configured_observation(np.zeros(6),config,geometry_backend=backend)
        expected=pick.segment(np.zeros(6),pick.configured_observation(config))
        assert result['sample_count']==len(expected)
        assert result['checks']==['joint_limits','robot','table']
        np.testing.assert_allclose(seen[0],expected)


def test_gpu_observation_still_requires_original_zero_start():
    backend=SimpleNamespace(observation_path=lambda *a,**kw:pytest.fail('nonzero start reached GPU'))
    with pytest.raises(RuntimeError,match='零位'):
        pick.plan_configured_observation(np.ones(6),pick.load_config(pick.CONFIG),geometry_backend=backend)


def test_observation_uses_measured_home_pose_after_small_wrist_drift():
    config=pick.load_config(pick.CONFIG)
    offset=np.array([0.,0.,0.,0.,.652,0.])
    route=pick.plan_configured_observation(offset,config)
    assert route['start_deg']==offset.tolist() and route['sample_count']>0
    route=pick.plan_configured_observation(pick.configured_observation(config)+offset,config)
    assert route['already_at_observation']


@pytest.mark.parametrize('already_there',[False,True])
@pytest.mark.parametrize('feedback_only',[False,True])
def test_auto_observation_captures_after_arrival_and_keeps_initial_capture_rollback(
        monkeypatch,tmp_path,already_there,feedback_only):
    config=pick.load_config(pick.CONFIG);target=pick.configured_observation(config)
    calls=[];q=target.copy() if already_there else np.zeros(6)
    class Camera:
        quit=threading.Event();thread=None
        def start(self):pass
        def health(self):pass
    class Arm:
        def __init__(self,*a,**kw):self.run=tmp_path
        @contextlib.contextmanager
        def connection(self):yield
        def cancel_check(self):pass
        def state(self,**kw):return {'joints_mdeg':np.rint(q*1000).astype(int).tolist()}
        def event(self,*a,**kw):pass
        def capture(self):calls.append('capture');return {'joint_deg':q.copy()},q.copy()
        def go(self,to):
            if feedback_only:assert 'capture' not in calls
            calls.append('go');q[:]=to
    def route(current,c,cancel,**kw):
        return {'sample_count':0 if already_there else 106,'already_at_observation':already_there}
    monkeypatch.setattr(pick,'CameraSource',Camera)
    monkeypatch.setattr(pick,'Controller',Arm)
    monkeypatch.setattr(pick,'go_bottle_observation',lambda arm,target:arm.go(target))
    monkeypatch.setattr(pick,'Viewer',lambda *a:SimpleNamespace(start=lambda:None,finish=lambda:None))
    monkeypatch.setattr(pick,'VisionClient',lambda:SimpleNamespace(close=lambda:None))
    monkeypatch.setattr(pick,'context',lambda *a:(threading.Event(),tmp_path))
    monkeypatch.setattr(pick,'plan_configured_observation',route)
    monkeypatch.setattr(pick,'save_frame',lambda run,name,f:calls.append('save:'+name))
    for name in ('require_desktop_closed','check_calibration','publish'):
        monkeypatch.setattr(pick,name,lambda *a,**kw:None)
    args=['bottle_pick.py','--execute','--auto-observe','--stage','observe','--no-view']
    if not feedback_only:args+=['--no-observe-from-joint-feedback']
    monkeypatch.setattr(sys,'argv',args);pick.main()
    assert calls.count('capture')==(1 if feedback_only or already_there else 2)
    assert ('save:initial' in calls)==(not feedback_only)
    assert 'save:observation' in calls
    assert calls.count('go')==(0 if already_there else 1)
    report=json.loads((tmp_path/'startup_timing.json').read_text())
    assert report['initial_rgbd_capture_skipped']==feedback_only
