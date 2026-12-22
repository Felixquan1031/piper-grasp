"""Fixed-time bottle approach and end-only acceptance, without hardware."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import bottle_controller as controller
import bottle_pick as bottle
import common


def virtual_arm(monkeypatch,tmp_path,*,frozen=False,read_cost=0.,synchronized=False):
    clock=SimpleNamespace(t=0.,q=np.array([0.,10.,-50.,0.,20.,0.]),
                          commands=[],events=[],fail=None)
    clock.goal=clock.q.copy()
    monkeypatch.setattr(controller.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(controller.time,'time',lambda:100.+clock.t)
    cls=controller.SynchronizedBottleController if synchronized else controller.BottleController
    arm=cls(common.NoCamera(),threading.Event(),tmp_path,18)
    arm.bottle_motion_checks='endpoint_only'
    arm.bottle_motion_profile='synchronized' if synchronized else 'endpoint'
    arm.approach_opening=84.4
    def command(*values):
        clock.goal=np.asarray(values)/1000
        clock.commands.append((clock.t,clock.goal.copy()))
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *args:None,JointCtrl=command)
    arm.event=lambda phase,*args,**kwargs:clock.events.append(phase)
    def state(holding=None):
        arm.cancel_check()
        if clock.fail and clock.commands:raise RuntimeError(clock.fail)
        clock.t+=read_cost
        values=np.rint(clock.q*1000).astype(int)
        arm.check_pose(values/1000)
        return {'joints_mdeg':values.tolist(),'timestamps':[100.+clock.t]*3}
    def wait(dt):
        arm.cancel_check();clock.t+=dt
        if not frozen:
            velocity=np.array([30.,10.,8.,20.,5.,10.])
            clock.q+=np.clip(clock.goal-clock.q,-velocity*dt,velocity*dt)
    arm.state,arm.wait=state,wait
    arm.require_fresh_feedback_after_pause=lambda holding=None:state(holding)
    return arm,clock


def trace(tmp_path):
    return [json.loads(row) for row in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]


@pytest.mark.parametrize('read_cost',[0.,.011])
def test_encoder_lag_never_pauses_or_slows_common_clock(monkeypatch,tmp_path,read_cost):
    arm,clock=virtual_arm(monkeypatch,tmp_path,frozen=True,read_cost=read_cost)
    start=clock.q.copy();target=start+[3.,20.,-20.,0.,-30.,2.]
    def forbidden_guard(q):pytest.fail('intermediate geometry/path guard ran')
    arm.pose_guard=arm.motion_guard=forbidden_guard
    # A frozen encoder is deliberately allowed to finish the time curve;
    # endpoint arrival is checked separately before closing or moving on.
    controller.stream_bottle_fixed_time(arm,target)
    rows=trace(tmp_path)
    assert len(rows)>50
    assert all(not row['tracking_hold'] and not row['intermediate_tracking_guard']
               and not row['intermediate_geometry_checks'] for row in rows)
    assert all(row['command_error_budget_deg'] is None for row in rows)
    assert all(row['path_time_s']==pytest.approx(min(row['elapsed_s'],row['duration_s']))
               for row in rows)
    duration=rows[-1]['duration_s']
    assert clock.commands[-1][0]-clock.commands[0][0]<=duration+.04
    commands=np.asarray([q for _,q in clock.commands])
    changing=abs(target-start)>1e-9
    progress=(commands[:,changing]-start[changing])/(target-start)[changing]
    assert np.max(np.ptp(progress,axis=1))<.001
    np.testing.assert_allclose(commands[-1],target)
    np.testing.assert_allclose(clock.q,start)
    assert arm.active_segment is None and not arm.endpoint_motion_active
    assert arm.pose_guard is arm.motion_guard is forbidden_guard
    assert 'tracking_wait' not in clock.events and 'path_recovery' not in clock.events


@pytest.mark.parametrize('fault',['stale CAN','driver fault'])
def test_health_fault_still_stops_setpoint_transmission(monkeypatch,tmp_path,fault):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    clock.fail=fault
    with pytest.raises(RuntimeError,match=fault):
        controller.stream_bottle_fixed_time(arm,clock.q+[0,10,-10,0,-10,0])
    assert len(clock.commands)==1
    assert arm.active_segment is None and not arm.endpoint_motion_active


def test_stop_request_still_interrupts_fixed_clock(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    wait=arm.wait
    def stop(dt):
        wait(dt);arm.stopped.set()
    arm.wait=stop
    with pytest.raises(common.StopRequested):
        controller.stream_bottle_fixed_time(arm,clock.q+[0,10,-10,0,-10,0])
    assert len(clock.commands)==1
    assert not arm.endpoint_motion_active


@pytest.mark.parametrize('synchronized',[False,True])
def test_controller_checks_motion_only_guard_once_at_arrival(monkeypatch,tmp_path,synchronized):
    arm,clock=virtual_arm(monkeypatch,tmp_path,synchronized=synchronized)
    target=clock.q+[1,3,-3,0,-3,1]
    checked=[]
    def guard(actual):
        np.testing.assert_allclose(actual,target,atol=.3)
        checked.append(actual.copy())
    arm.motion_guard=guard
    arm.go(target,retry_stopped_short=False)
    assert len(checked)==1
    assert arm.motion_guard is guard and arm.pose_guard is None
    assert arm.active_segment is None and not arm.endpoint_motion_active


@pytest.mark.parametrize('bad_endpoint',[False,True])
def test_approach_skips_live_geometry_but_rejects_bad_endpoint(monkeypatch,tmp_path,bad_endpoint):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    target=clock.q+[1,3,-3,0,-3,1]
    planned=[];checked=[]
    monkeypatch.setattr(bottle,'robot_collision',lambda *args,**kwargs:planned.append(True))
    def clearance(scene,q,table):
        checked.append(np.asarray(q).copy())
        np.testing.assert_allclose(q,target,atol=.3)
        return .010 if bad_endpoint else .1
    monkeypatch.setattr(bottle,'finger_table_clearance',clearance)
    class Scene:
        def __init__(self,*args,**kwargs):pass
        def check(self,*args,**kwargs):return {'problems':[]}
    monkeypatch.setattr(bottle,'Scene',Scene)
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],
       'height_m':.17,'radius_m':.028,'table':{}}
    if bad_endpoint:
        with pytest.raises(RuntimeError,match='到位后夹爪离桌'):
            bottle.approach_bottle(arm,{},clock.q.copy(),target,g,.07,'grasp')
        assert not (tmp_path/'grasp_motion.json').exists()
        assert (tmp_path/'approach_clearance_failure.json').exists()
    else:
        bottle.approach_bottle(arm,{},clock.q.copy(),target,g,.07,'grasp')
        report=json.loads((tmp_path/'grasp_motion.json').read_text())
        assert report['validation_policy']=='endpoint_only'
        assert report['execution_profile']=='fixed_time_synchronized'
        assert report['fixed_time_synchronized'] and not report['feedback_synchronized']
        assert not report['intermediate_geometry_checks']
    assert len(checked)==(3 if bad_endpoint else 1) and planned
    assert arm.pose_guard is None and arm.motion_guard is None


def test_unreached_endpoint_never_passes_or_runs_final_geometry(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path,frozen=True)
    target=clock.q+[1,3,-3,0,-3,1]
    arm.pose_guard=lambda q:pytest.fail('unreached endpoint accepted')
    # Skip the pre-move readiness read's pose callback, as approach_bottle
    # scopes its final geometry check outside the motion callbacks too.
    arm.require_fresh_feedback_after_pause=lambda holding=None:None
    with pytest.raises(RuntimeError,match='关节到位超时'):
        arm.go(target,retry_stopped_short=False)
    assert not arm.endpoint_motion_active


def test_default_config_enables_endpoint_only_checks():
    assert bottle.load_config(bottle.CONFIG)['bottle_motion_checks']=='endpoint_only'


@pytest.mark.parametrize('invalid',[False,None,'unchecked'])
def test_invalid_check_policy_is_rejected(tmp_path,invalid):
    config=json.loads(bottle.CONFIG.read_text());config['bottle_motion_checks']=invalid
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='运动检查策略'):bottle.load_config(path)


@pytest.mark.parametrize('distance',[.5,5.,76.243])
@pytest.mark.parametrize('speed',[5,18])
@pytest.mark.parametrize('factor',[.25,.60,1.0])
def test_approach_duration_uniformly_scales_long_and_short_segments(distance,speed,factor):
    reference=max(2.,1.875*distance/(.60*speed))
    duration=controller.bottle_approach_duration(distance,speed,factor)
    assert duration==pytest.approx(reference*.60/factor)
    assert 1.875*distance/duration<=factor*speed+1e-9


@pytest.mark.parametrize('curved',[False,True])
def test_speedup_preserves_path_joint_ratios_and_controller_18_percent(monkeypatch,tmp_path,curved):
    durations={};peaks={}
    for factor in (.60,1.0):
        run=tmp_path/str(factor);run.mkdir()
        arm,clock=virtual_arm(monkeypatch,run,frozen=True)
        start=clock.q.copy();target=start+[8.,41.,13.,2.,-76.,-2.]
        path=np.vstack([start,start+[4.,20.,8.,0.,-30.,-1.],target]) if curved else None
        modes=[];arm.robot.MotionCtrl_2=lambda *args:modes.append(args)
        controller.stream_bottle_fixed_time(arm,target,speed_factor=factor,trajectory=path)
        rows=trace(run)
        commands=np.asarray([r['command_mdeg'] for r in rows])/1000
        times=np.asarray([r['path_time_s'] for r in rows])
        assert modes==[(1,1,18,0)]
        assert all(r['trajectory_time_scale']==pytest.approx(.60/factor) for r in rows)
        np.testing.assert_allclose(commands[0],start)
        np.testing.assert_allclose(commands[-1],target)
        # Every point remains on the original line/polyline; only the clock changes.
        if curved:
            progress=np.r_[0.,np.cumsum(np.max(abs(np.diff(path,axis=0)),axis=1))]
        else:
            path=np.vstack([start,target]);progress=np.array([0.,76.])
        for r,q in zip(rows,commands):
            u=r['path_time_s']/r['duration_s'];s=u**3*(10.+u*(-15.+6.*u))
            expected=np.array([np.interp(s*progress[-1],progress,path[:,axis]) for axis in range(6)])
            np.testing.assert_allclose(q,expected,atol=.000501)
        durations[factor]=rows[-1]['duration_s']
        peaks[factor]=np.max(abs(np.diff(commands,axis=0)/np.diff(times)[:,None]))
        assert peaks[factor]<=factor*18.+.05  # Integer millidegree setpoint quantisation.
    assert durations[1.0]/durations[.60]==pytest.approx(.60)
    assert peaks[1.0]/peaks[.60]==pytest.approx(1/.60,abs=.015)


@pytest.mark.parametrize('factor',[None,.60,1.0])
def test_fixed_time_wrapper_passes_selected_approach_factor(monkeypatch,factor):
    arm=SimpleNamespace(bottle_motion_checks='endpoint_only')
    if factor is not None:arm.bottle_approach_speed_factor=factor
    monkeypatch.setattr(bottle,'fresh_bottle_state',lambda *a,**kw:None)
    seen={}
    monkeypatch.setattr(bottle,'stream_bottle_fixed_time',lambda *a,**kw:seen.update(kw))
    bottle.stream_bottle_approach(arm,np.zeros(6),holding=84.4)
    assert seen['speed_factor']==(1.0 if factor is None else factor)
    assert seen['command_period_s']==.04


@pytest.mark.parametrize('factor',['nan','inf','0','0.24','1.01'])
def test_invalid_approach_factor_is_rejected_before_device_access(monkeypatch,factor):
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--approach-speed-factor',factor])
    monkeypatch.setattr(bottle,'CameraSource',lambda:pytest.fail('invalid option must not connect hardware'))
    with pytest.raises(SystemExit) as error:bottle.main()
    assert error.value.code==2
