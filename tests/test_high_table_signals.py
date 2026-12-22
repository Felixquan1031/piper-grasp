"""Replay image jitter and interrupted feedback using files and a virtual clock only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_controller as ctrl
import bottle_high_table as high
import bottle_high_table_start as ht
import bottle_high_table_geometry as geo
import common


@pytest.mark.parametrize('m12,p12,m13,p13,m23,p23,ok',[
    (.586,.794,.169,.214,.404,.696,True),
    (.75,.9,.22,.28,.71,.89,True),
    (.76,.85,.22,.28,.73,.87,False),
    (.56,.91,.17,.21,.41,.7,False),
    (.58,.79,.55,.72,.1,.2,False),
    (.2,.3,.52,.68,.34,.5,False),
    (.59,.81,.22,.31,.71,.94,False),
    (.59,.81,.22,.31,.76,.88,False),
    (.59,.81,.22,.31,np.nan,.88,False),
])
def test_jitter_is_only_accepted_in_middle(monkeypatch,tmp_path,m12,p12,m13,p13,m23,p23,ok):
    frames=[dict(color=np.array([i])) for i in (1,2,3,3)]
    flows={(1,2):(m12,p12),(1,3):(m13,p13),(2,3):(m23,p23)}
    def compare(a,b):
        m,p=flows[a.item(),b.item()]
        return dict(median_px=m,p90_px=p,points=120)
    monkeypatch.setattr(ht.bp,'stationary_image_check',compare)
    c=ht.bp.load_config(ht.bp.CONFIG)
    if ok:
        assert ht.check_capture_motion(frames,c,tmp_path)['middle_jitter']
    else:
        with pytest.raises(RuntimeError,match='静止图像'):
            ht.check_capture_motion(frames,c,tmp_path)
    assert json.loads((tmp_path/'capture_motion.json').read_text())['accepted'] is ok


def test_jitter_fit_keeps_physical_limits_and_group_weighting():
    a=np.random.default_rng(69).uniform(-.05,.05,(24,3))
    b=a+[.003,.01,.012]
    b[0]+=[.006,.011,-.004]
    r,t=geo.registration(a,b,jitter_groups=1)
    r3,t3=geo.registration(np.tile(a,(3,1)),np.tile(b,(3,1)),jitter_groups=3)
    assert np.allclose(r,r3,atol=1.e-6) and np.allclose(t,t3,atol=1.e-6)
    assert np.linalg.norm(t-[.003,.01,.012])<.0001
    for shifted in (a+[.024,0,0], Rotation.from_euler('x',6,degrees=True).apply(a)):
        with pytest.raises(RuntimeError,match='跨视角变换'):
            geo.registration(a,shifted,jitter_groups=1)


def test_recorded_signal_jitter_recovers_near_geometry(tmp_path):
    folders=[ROOT/'results/go2_gpu_link/jetson/151717',ROOT/'results/user_samples/20261214_151717_bottle']
    d=next((x for x in folders if (x/'secondary/observed.npz').is_file()),None)
    if d is None: pytest.skip('缺少 15:17:17 实测文件')
    ref=geo.read_frame(d/'observed.npz')
    mask=geo.read_frame(d/'network/masks.npz')['object_1']
    ref.update(minimum_depth_m=.05,can_mask=cv2.erode(mask.astype('uint8')*255,np.ones((5,5),np.uint8)))
    g=json.loads((d/'primary/geometry.json').read_text())
    q=np.asarray(json.loads((d/'primary/plan.json').read_text())['pregrasp_deg'])
    frames=[geo.read_frame(d/'secondary'/(stem+'.npz')) for stem in ('near_1','near_2','near_3','observed')]
    # The historical sensor fixture exercises the optional multi-group checks.
    c=ht.ht.config_for_resume(ht.bp.load_config(ht.bp.CONFIG))
    c.update(bottle_fit_quality_check_enabled=True,bottle_body_coverage_check_enabled=True)
    result,_=ht.relocate(tmp_path,g,ref,frames,q,c)
    audit=json.loads((tmp_path/'capture_motion.json').read_text())
    assert audit['accepted'] and audit['middle_jitter']
    assert .5<audit['pairs']['1-2']['median_px']<.75
    assert result['radius_m']*2000==pytest.approx(56.83,abs=.2)
    assert len(result['surface_components'])==len(g['surface_components'])==6
    assert not result.get('reviewed_low_patches')


@pytest.mark.parametrize('fault',[ctrl.CAN_STALE,ctrl.GRIPPER_STALE,'夹爪驱动故障','取消'])
def test_retake_is_read_only_and_limited_to_one_batch(monkeypatch,fault):
    history=[]
    arm=SimpleNamespace(cancel_check=lambda:None,wait=lambda _:None)
    def window(*args):
        history.append(True)
        raise RuntimeError(fault)
    monkeypatch.setattr(high,'_capture_once',window)
    with pytest.raises(RuntimeError,match=fault):
        high.capture(arm,{})
    assert len(history)==(2 if fault in (ctrl.CAN_STALE,ctrl.GRIPPER_STALE) else 1)


def test_hold_needs_a_complete_window_after_distinct_dropouts(monkeypatch):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(high,'time',SimpleNamespace(monotonic=lambda:clock.t))
    arm=SimpleNamespace(cancel_check=lambda:None,wait=lambda dt:setattr(clock,'t',clock.t+dt))
    calls=[]
    def read():
        calls.append(clock.t)
        clock.t+=.45
        if len(calls)==1: raise ValueError(ctrl.CAN_STALE)
        if len(calls)==2: raise RuntimeError(ctrl.GRIPPER_STALE)
        return 'whole window'
    assert high.stationary_window(arm,'hold',read)=='whole window'
    assert len(calls)==3


@pytest.mark.parametrize('case',['can','grip','driver','moving','outside','persistent','twice',
                                  'slipped','wrong_goal','old_stamp','no_scene','cancelled'])
def test_high_table_arrival_starts_over_without_resending(tmp_path,monkeypatch,case):
    from test_bottle_synchronized_motion import virtual_arm
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    target=geo.VIEW.copy()
    if case=='wrong_goal':target[0]+=1.
    clock.q=target.copy()
    if case=='outside':clock.q[2]-=.8
    clock.goal=clock.q.copy()
    arm.bottle_hold_command=dict(effort_mNm=500)
    arm.high_table_scene=None if case=='no_scene' else object()
    original=arm.state
    events=[]
    arm.event=lambda name,*args,**kw:events.append(name)
    arm.require_fresh_feedback_after_pause=ctrl.BottleController.require_fresh_feedback_after_pause.__get__(arm)
    calls=[]
    def state(holding=None):
        calls.append(clock.t)
        n=len(calls)
        if n==7 or (n>7 and case=='persistent') or (case=='twice' and n==10):
            if case=='driver':raise RuntimeError('夹爪驱动故障')
            if case=='grip':raise RuntimeError(ctrl.GRIPPER_STALE)
            if case=='cancelled':arm.stopped.set()
            raise ValueError(ctrl.CAN_STALE)
        s=original(holding)
        s['motion_status']=int(case=='moving')
        if case=='slipped' and n>7:s['joints_mdeg'][1]+=450
        if case=='old_stamp' and n>7:s['timestamps'][1]-=.1
        return s
    arm.state=state
    def finish():
        common.Controller.go(arm,target,holding=62.,retry_stopped_short=False,target_sent_at_s=99.)
    if case in ('can','grip'):
        finish()
        assert events.count('held_arrival_refresh')==1 and events[-1]=='arrived'
        assert len(calls[7:])>=10 and clock.t-calls[7]>=.4
    else:
        with pytest.raises((RuntimeError,ValueError)):
            finish()
        assert 'arrived' not in events
        if case in ('driver','moving','outside','wrong_goal','no_scene'):
            assert len(calls)==7
    assert not clock.commands
