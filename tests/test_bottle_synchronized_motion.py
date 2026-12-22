"""Coordinated bottle trajectories, exercised without CAN or camera access."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import bottle_controller
import bottle_pick as bottle
import common


def geometry():
    return {'bottom_center_m':[.4,0,0],'axis':[0.,0.,1.],
            'height_m':.17,'radius_m':.028,'table':{}}


def synchronized_config():
    return {**bottle.load_config(bottle.CONFIG),'bottle_motion_profile':'synchronized',
            'bottle_motion_checks':'continuous'}


def test_coordinated_approach_has_no_wrist_or_elbow_only_landmark(monkeypatch):
    class Scene:
        def __init__(self,*args,**kwargs):assert kwargs['can_radius_margin']>=.004
        def check(self,q,allowed_can_contacts=(),*,stop_on_first=False):
            assert stop_on_first
            # A wrist-first command is forbidden; the coordinated line is clear.
            return {'problems':['camera:can'] if q[1]<10 and q[4]<-30 else []}
    monkeypatch.setattr(bottle,'Scene',Scene)
    monkeypatch.setattr(bottle,'finger_table_clearance',lambda *args:.06)
    start=np.array([0.,0.,-50.,0.,38.,0.])
    pre=np.array([3.,66.,-22.,0.,-54.,-2.]);grasp=pre+[0,10,-5,0,-5,0]
    route=bottle.plan_approach_waypoints(start,pre,grasp,geometry(),synchronized_config())
    assert [x['name'] for x in route['waypoints']]==['pregrasp','grasp']
    assert all(x['execution_profile']=='feedback_synchronized' for x in route['waypoints'])
    assert route['joint_progress']=='shared_quintic_clock'
    assert route['minimum_required_clearance_m']==.020


@pytest.mark.parametrize('failure',['collision','table'])
def test_unsafe_coordinated_path_stops_without_single_axis_fallback(monkeypatch,failure):
    class Scene:
        def __init__(self,*args,**kwargs):pass
        def check(self,q,**kwargs):
            return {'problems':['camera:can'] if failure=='collision' and 20<q[1]<30 else []}
    monkeypatch.setattr(bottle,'Scene',Scene)
    monkeypatch.setattr(bottle,'finger_table_clearance',
            lambda scene,q,table:.019 if failure=='table' and 20<q[1]<30 else .06)
    start=np.array([0.,0.,-50.,0.,38.,0.])
    pre=np.array([3.,66.,-22.,0.,-54.,-2.])
    with pytest.raises(RuntimeError,match='同步插值路径'):
        bottle.plan_approach_waypoints(start,pre,pre+[0,10,-5,0,-5,0],
                                       geometry(),synchronized_config())


def virtual_arm(monkeypatch,tmp_path):
    clock=SimpleNamespace(t=0.,q=np.array([0.,10.,-50.,0.,20.,0.]),
                          goal=None,commands=[])
    clock.goal=clock.q.copy()
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(common.time,'time',lambda:100.+clock.t)
    arm=bottle_controller.SynchronizedBottleController(common.NoCamera(),threading.Event(),tmp_path,18)
    def command(*values):
        clock.commands.append(np.asarray(values)/1000)
        clock.goal=np.asarray(values)/1000
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *args:None,JointCtrl=command)
    arm.event=lambda *args,**kwargs:None
    def state(holding=None):
        arm.cancel_check()
        values=np.rint(clock.q*1000).astype(int)
        arm.check_feedback_targets(values)
        arm.check_pose(values/1000)
        return {'joints_mdeg':values.tolist(),'timestamps':[100.+clock.t]*3}
    def wait(dt):
        clock.t+=dt
        # Unequal physical axis rates must not turn a distant endpoint into
        # an independently timed six-axis MOVEJ.
        velocity=np.array([30.,10.,8.,20.,5.,10.])
        clock.q+=np.clip(clock.goal-clock.q,-velocity*dt,velocity*dt)
    arm.state,arm.wait=state,wait
    arm.require_fresh_feedback_after_pause=lambda holding=None:state(holding)
    return arm,clock


def test_all_changing_axes_share_progress_even_with_unequal_virtual_axis_rates(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    start=clock.q.copy();target=np.array([3.,30.,-70.,0.,-10.,2.])
    arm.go(target,retry_stopped_short=False)
    commands=np.asarray(clock.commands)
    moving=abs(target-start)>1e-8
    progress=(commands[:,moving]-start[moving])/(target-start)[moving]
    assert len(commands)>50
    # Command rounding is 0.001 degrees, including on short-travel axes.
    assert np.max(np.ptp(progress,axis=1))<.001
    assert np.all(commands[:,~moving]==start[~moving])
    np.testing.assert_allclose(clock.q,target,atol=.001)
    assert arm.active_segment is None
    trace=[json.loads(x) for x in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    assert all(x['command_error_budget_deg']==.48 for x in trace)
    # The shared command-error budget absorbs isolated feedback lag without
    # freezing the virtual clock, which prevents visible stop-start jitter.
    assert not any(x['tracking_hold'] for x in trace)


def test_motion_only_guard_is_enforced_during_stream_and_restored_on_failure(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    def guard(q):
        if q[0]>.5:raise RuntimeError('observed camera collision')
    arm.motion_guard=guard
    with pytest.raises(RuntimeError,match='observed camera collision'):
        arm.go([3.,30.,-70.,0.,-10.,2.])
    assert arm.pose_guard is None and arm.motion_guard is guard
    assert arm.active_segment is None
    assert len(clock.commands)>1 and clock.commands[-1][0]<3


@pytest.mark.parametrize('dip',[False,True])
def test_synchronized_lift_has_one_full_joint_target_and_rejects_downward_dip(monkeypatch,dip):
    target=np.array([10.,20.,-20.,1.,-10.,1.])
    monkeypatch.setattr(bottle,'model_pose',lambda *args:np.eye(4))
    monkeypatch.setattr(bottle,'solve_ik',lambda *args:target.copy())
    monkeypatch.setattr(bottle,'robot_collision',lambda *args,**kwargs:None)
    def clearance(q,*args):
        return -.005 if dip and 3<q[0]<6 else .001+q[0]*.004
    monkeypatch.setattr(bottle,'attached_bottle_table_clearance',clearance)
    if dip:
        with pytest.raises(RuntimeError,match='同步提起路径会使瓶底下探'):
            bottle.plan_guarded_lift(np.zeros(6),geometry(),synchronized_config())
    else:
        route=bottle.plan_guarded_lift(np.zeros(6),geometry(),synchronized_config())
        assert [x['name'] for x in route['waypoints']]==['synchronized_lift']
        assert route['waypoints'][0]['joint_deg']==target.tolist()


def test_config_selects_controller_endpoint_for_native_entry(monkeypatch,tmp_path):
    monkeypatch.setattr(bottle,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(bottle,'check_calibration',lambda:None)
    monkeypatch.setattr(bottle,'context',lambda *args:(threading.Event(),tmp_path))
    monkeypatch.setattr(bottle,'CameraSource',lambda:None)
    monkeypatch.setattr(bottle,'VisionClient',lambda:None)
    monkeypatch.setattr(bottle,'Viewer',lambda *args:None)
    class Selected:
        def __init__(self,*args,**kwargs):raise RuntimeError('endpoint controller selected')
    monkeypatch.setattr(bottle,'Controller',Selected)
    monkeypatch.setattr(bottle,'SynchronizedBottleController',
                        lambda *args, **kwargs: pytest.fail('legacy synchronized controller selected'))
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--config',
        str(ROOT/'examples/piper_samples/config.json'),'--no-view'])
    with pytest.raises(RuntimeError,match='endpoint controller selected'):bottle.main()


def test_final_grasp_uses_shared_stream_and_settled_arrival(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    arm.approach_opening=84.4
    monkeypatch.setattr(bottle,'robot_collision',lambda *args,**kwargs:None)
    monkeypatch.setattr(bottle,'finger_table_clearance',lambda *args:.1)
    class Scene:
        def __init__(self,*args,**kwargs):pass
        def check(self,*args,**kwargs):return {'problems':[]}
    monkeypatch.setattr(bottle,'Scene',Scene)
    bottle.approach_bottle(arm,{},clock.q.copy(),np.array([3.,30.,-70.,0.,-10.,2.]),
                           geometry(),.07,'grasp')
    report=json.loads((tmp_path/'grasp_motion.json').read_text())
    assert report['execution_profile']=='feedback_synchronized'
    assert report['feedback_synchronized'] and report['settling_required']
    assert len(clock.commands)>50
