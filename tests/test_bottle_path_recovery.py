"""Bounded bottle path correction using simulated feedback, never hardware."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_controller as controller
import gbag_motion as motion


def guard_fixture(tmp_path,monkeypatch,safety=None):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(controller.time,'monotonic',lambda:clock.t)
    events=[]
    arm=SimpleNamespace(run=tmp_path,event=lambda phase,*a:events.append(phase))
    start=np.array([0.,0.,0.,0.,20.,0.]);target=start.copy();target[1]=10.
    guard=controller.PathRecoveryGuard(arm,start,target,safety_check=safety)
    return clock,events,guard,start,target


@pytest.mark.parametrize('offset',[.555,1.])
def test_one_degree_is_accepted_and_geometry_is_still_checked(tmp_path,monkeypatch,offset):
    checked=[]
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch,lambda q:checked.append(q.copy()))
    actual=start.copy();actual[1]=5.;actual[4]+=offset
    assert guard(actual) and not guard.recovering
    assert checked and not events


def test_transient_deviation_waits_and_resumes_with_hysteresis(tmp_path,monkeypatch):
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch)
    actual=start.copy();actual[4]+=1.2
    assert not guard(actual)
    clock.t=.2;actual[4]=20.9
    assert not guard(actual)  # Avoid restarting repeatedly around one degree.
    clock.t=.3;actual[4]=20.8
    assert guard(actual) and not guard.recovering
    assert events==['path_recovery','path_recovered']
    rows=[json.loads(x) for x in (tmp_path/'path_recovery.jsonl').read_text().splitlines()]
    assert [row['status'] for row in rows]==['waiting','waiting','resumed']
    assert rows[-1]['elapsed_recovery_s']==pytest.approx(.3)


def test_persistent_deviation_times_out_and_records_the_triggering_pose(tmp_path,monkeypatch):
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch)
    actual=start.copy();actual[4]+=1.2
    guard(actual);clock.t=3.
    with pytest.raises(RuntimeError,match='3 秒内恢复'):guard(actual)
    report=json.loads((tmp_path/'path_recovery_failure.json').read_text())
    assert report['status']=='timeout' and report['joint']==5
    assert report['actual_deg']==actual.tolist()
    assert report['maximum_deviation_deg']==pytest.approx(1.2)


def test_excessive_deviation_stops_after_three_new_feedback_samples(tmp_path,monkeypatch):
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch)
    actual=start.copy();actual[4]+=2.001
    assert not guard(actual)
    assert not guard(actual)  # Recomputing the same sample cannot confirm a trip.
    clock.t=.02;assert not guard(actual)
    clock.t=.04
    with pytest.raises(RuntimeError,match='2° 恢复上限'):guard(actual)
    assert events==['path_recovery']
    assert json.loads((tmp_path/'path_recovery_failure.json').read_text())['status']=='hard_stop'


def test_recovery_cannot_resume_after_the_timeout(tmp_path,monkeypatch):
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch)
    actual=start.copy();actual[4]+=1.2
    guard(actual);clock.t=3.1
    with pytest.raises(RuntimeError,match='3 秒内恢复'):guard(start)
    assert 'path_recovered' not in events


@pytest.mark.parametrize('reason',['collision','gripper load'])
def test_safety_failure_is_not_treated_as_recoverable_path_drift(tmp_path,monkeypatch,reason):
    def reject(q):raise RuntimeError(reason)
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch,reject)
    actual=start.copy();actual[4]+=1.2
    with pytest.raises(RuntimeError,match=reason):guard(actual)
    assert not guard.recovering and not events


def test_endpoint_move_keeps_original_18_percent_target_during_correction(tmp_path,monkeypatch):
    clock=SimpleNamespace(t=0.,command=None)
    monkeypatch.setattr(controller.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(controller.time,'time',lambda:100.+clock.t)
    start=np.array([0.,0.,0.,0.,20.,0.]);target=start.copy();target[1]=5.
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    modes=[];commands=[];events=[]
    def command(*q):commands.append(list(q));clock.command=np.asarray(q,float)/1000
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:modes.append(a),JointCtrl=command)
    arm.event=lambda phase,*a,**kw:events.append(phase)
    def state(**kw):
        arm.cancel_check()
        actual=start.copy() if clock.command is None else clock.command.copy()
        if clock.command is not None:
            actual[4]+=.555 if clock.t<.1 else 1.2 if clock.t<.25 else 0.
        return {'joints_mdeg':np.rint(actual*1000).astype(int).tolist(),
                'timestamps':[100.+clock.t]*3}
    arm.state=state;arm.wait=lambda dt:setattr(clock,'t',clock.t+dt)
    guard=controller.PathRecoveryGuard(arm,start,target)
    arm.motion_guard=arm.pose_guard=guard
    arm.go(target)
    assert commands==[np.rint(target*1000).astype(int).tolist()]
    assert modes==[(1,1,18,0)]
    assert 'path_recovery' in events and 'path_recovered' in events
    assert events[-1]=='arrived' and not guard.recovering


def test_stream_freezes_commands_and_virtual_time_then_finishes(tmp_path,monkeypatch):
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch)
    arm=guard.arm;arm.speed=18;arm.active_segment=None;arm.motion_guard=arm.pose_guard=guard
    clock.command=start.copy()
    arm.cancel_check=lambda:None
    arm.wait=lambda dt:setattr(clock,'t',clock.t+dt)
    arm.event=lambda phase,*a,**kw:events.append(phase)
    def command(*q):clock.command=np.asarray(q,float)/1000
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:None,JointCtrl=command)
    def state(**kw):
        actual=clock.command.copy()
        if .1<=clock.t<.3:actual[4]+=1.2
        guard(actual)
        return {'joints_mdeg':np.rint(actual*1000).astype(int).tolist(),
                'timestamps':[100.+clock.t]*3}
    arm.state=state
    motion.stream_to_landmark(arm,target,tracking_pause_deg=.3,tracking_resume_deg=.2,
                             command_error_budget_deg=.48)
    rows=[json.loads(x) for x in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    recovering=[row for row in rows if row['path_recovery_active']]
    assert len(recovering)>2
    assert len({row['path_time_s'] for row in recovering})==1
    assert len({tuple(row['command_mdeg']) for row in recovering})==1
    assert clock.command==pytest.approx(target)
    assert 'path_recovered' in events


def test_bottle_stream_does_not_hit_the_shared_point_eight_degree_guard(tmp_path,monkeypatch):
    clock,events,guard,start,target=guard_fixture(tmp_path,monkeypatch)
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    arm.active_segment=(start,target)
    checked=[];arm.pose_guard=lambda q:checked.append(q.copy())
    actual=start.copy();actual[4]+=1.
    arm.check_pose(actual)
    assert checked and not arm._stream_path_guard.recovering
    actual[4]=21.2;arm.check_pose(actual)
    assert arm._stream_path_guard.recovering


def test_joint_limits_are_not_recoverable_path_errors(tmp_path,monkeypatch):
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    start=np.zeros(6);target=np.zeros(6);target[1]=10.
    arm.active_segment=(start,target)
    for stamp in (100.,100.02):
        arm.last_feedback_state={'timestamps':[stamp]*3}
        arm.check_pose(np.array([0.,0.,0.,0.,70.5,0.]))
        assert arm._stream_path_guard is None
    arm.last_feedback_state={'timestamps':[100.04]*3}
    with pytest.raises(ValueError,match='名义范围'):
        arm.check_pose(np.array([0.,0.,0.,0.,70.5,0.]))
    assert arm._stream_path_guard is None
