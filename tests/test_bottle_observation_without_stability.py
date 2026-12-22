"""Observation arrival and depth sampling with synthetic feedback only."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import common
import bottle_controller as controller
import bottle_pick as pick
import grasp_engine as engine


def observation_arm(monkeypatch,tmp_path,case='arrives'):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(common.time,'time',lambda:100.+clock.t)
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    arm=common.Controller(common.NoCamera(),threading.Event(),tmp_path)
    commands=[];events=[]
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *args:None,
                              JointCtrl=lambda *args:commands.append(list(args)))
    def state(**kwargs):
        arm.cancel_check()
        if case=='fault' and clock.t>=.1:raise RuntimeError('driver fault')
        q=[10000,0,0,0,0,0] if commands and clock.t>=.1 and case!='misses' else [0]*6
        stamp=100. if case=='cached' else 100.+clock.t
        return {'joints_mdeg':q,'timestamps':[stamp]*3}
    def wait(seconds):
        clock.t+=seconds
        if case=='stop' and clock.t>=.1:arm.stopped.set()
    arm.state=state;arm.wait=wait
    arm.event=lambda phase,message,**data:events.append((phase,message,data))
    arm.arrival_stable=lambda *args:pytest.fail('observation tested a stationary window')
    return arm,clock,commands,events


def test_observation_confirms_target_without_stationary_window(monkeypatch,tmp_path):
    arm,clock,commands,events=observation_arm(monkeypatch,tmp_path)
    controller.go_bottle_observation(arm,[10,0,0,0,0,0])
    assert 2.5<=clock.t<2.8
    assert len(commands)>50
    assert commands[0]==[0,0,0,0,0,0]
    assert commands[-1]==[10000,0,0,0,0,0]
    steps=np.diff(np.asarray(commands)[:,0])
    assert max(steps[:5])<max(steps)
    assert max(steps[-5:])<max(steps)
    arrived=[row for row in events if row[0]=='arrived']
    assert arrived[0][1]=='关节已到位'
    assert arrived[0][2]['settling_required'] is False
    assert arm.endpoint_settle_check is True
    assert not arm.endpoint_motion_active


@pytest.mark.parametrize('case',['misses','cached','fault','stop'])
def test_observation_still_requires_target_fresh_feedback_and_health(monkeypatch,tmp_path,case):
    arm,clock,commands,events=observation_arm(monkeypatch,tmp_path,case)
    with pytest.raises(RuntimeError):
        controller.go_bottle_observation(arm,[10,0,0,0,0,0])
    assert commands and commands[0]==[0,0,0,0,0,0]
    assert commands[-1]==[10000,0,0,0,0,0] if case in ('misses','cached') else commands[-1][0]<10000
    assert not any(row[0]=='arrived' for row in events)
    assert arm.endpoint_settle_check is True
    assert not arm.endpoint_motion_active


def test_observation_checks_live_motion_guard_during_stream(monkeypatch,tmp_path):
    arm,clock,commands,events=observation_arm(monkeypatch,tmp_path)
    checked=[]
    def guard(q):
        checked.append(clock.t)
        if clock.t>=.12:raise RuntimeError('blocked view path')
    arm.motion_guard=guard
    with pytest.raises(RuntimeError,match='blocked view path'):
        controller.go_bottle_observation(arm,[10,0,0,0,0,0])
    assert len(checked)>=3
    assert commands[-1][0]<10000
    assert not arm.endpoint_motion_active


def test_bottle_capture_skips_motion_tests_but_keeps_five_frame_depth(monkeypatch,tmp_path):
    clock=SimpleNamespace(t=0.,reads=0,frames=0)
    monkeypatch.setattr(common.time,'time',lambda:100.+clock.t)
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    def frame():
        clock.frames+=1
        depth=np.full((4,4),.200+clock.frames*.0002)
        depth[0,0]=.1 if clock.frames%2 else .3
        return {'timestamp_s':100.+clock.t,'color':np.full((4,4,3),clock.frames,np.uint8),
                'depth':depth}
    arm=controller.BottleController(SimpleNamespace(frame=frame),threading.Event(),tmp_path)
    def state(**kwargs):
        clock.reads+=1
        return {'joints_mdeg':[clock.reads*1000,0,0,0,0,0],
                'timestamps':[100.+clock.t]*3}
    arm.state=state
    arm.wait=lambda seconds:setattr(clock,'t',clock.t+seconds)
    events=[];arm.event=lambda *args,**data:events.append((args,data))
    monkeypatch.setattr(engine,'stationary_image_check',lambda *args:pytest.fail('optical flow ran'))
    monkeypatch.setattr(engine,'joint_window_stable',lambda *args:pytest.fail('joint motion gate ran'))
    result,q=arm.capture()
    assert clock.frames==5 and clock.t<.75
    assert int(result['capture_frame_count'])==5
    assert not result['capture_stability_checked']
    assert 'capture_image_motion_px' not in result
    assert result['joint_span_mdeg'][0]==4000
    assert q[0]==clock.reads and result['color'][0,0,0]==5
    assert result['depth'][1,1]==pytest.approx(.2006)
    assert result['depth_consensus_m'][1,1]==pytest.approx(.2006)
    assert result['depth_support_count'][1,1]==5
    assert result['depth_consensus_m'][0,0]==0
    assert events[-1][0]==('capture_ready','RGB-D 采图完成')
    _,extra,_,report=pick.capture_bottle_observation_set(
        arm,result,q,{},threading.Event())
    assert not extra and report['stability_checked'] is False
    assert report['raw_frame_count']==5
    assert json.loads((tmp_path/'bottle_capture_quality.json').read_text())['capture_policy']=='depth_only'


def test_bottle_capture_does_not_reuse_a_cached_frame_five_times(monkeypatch,tmp_path):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(common.time,'time',lambda:100.+clock.t)
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    frame={'timestamp_s':100.,'color':np.zeros((4,4,3),np.uint8),'depth':np.full((4,4),.2)}
    arm=controller.BottleController(SimpleNamespace(frame=lambda:frame),threading.Event(),tmp_path)
    arm.state=lambda **kwargs:{'joints_mdeg':[0]*6,'timestamps':[100.+clock.t]*3}
    arm.wait=lambda seconds:setattr(clock,'t',clock.t+seconds)
    with pytest.raises(RuntimeError,match='五张持续更新的新帧'):arm.capture()


def test_capture_preserves_driver_fault_and_stop(monkeypatch,tmp_path):
    arm=controller.BottleController(common.NoCamera(),threading.Event(),tmp_path)
    arm.state=lambda **kwargs:(_ for _ in ()).throw(RuntimeError('driver fault'))
    with pytest.raises(RuntimeError,match='driver fault'):arm.capture()
    arm.stopped.set()
    with pytest.raises(common.StopRequested):arm.capture()


def test_explicit_capture_stability_opt_in_uses_shared_capture(monkeypatch,tmp_path):
    arm=controller.BottleController(common.NoCamera(),threading.Event(),tmp_path)
    arm.require_fresh_feedback_after_pause=lambda:None
    arm.bottle_capture_stability_checks=True
    expected=object()
    monkeypatch.setattr(common.Controller,'capture',lambda self:expected)
    assert arm.capture() is expected
