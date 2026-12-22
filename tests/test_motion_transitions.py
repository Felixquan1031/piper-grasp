"""Continuous route math and virtual CAN execution; no hardware connections."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import common
import motion_transitions as mt


POINTS=np.array([[10.,40.,-60.,0.,10.,0.],
                 [30.,60.,-80.,4.,20.,-2.],
                 [45.,90.,-100.,2.,15.,-4.]])


@pytest.mark.parametrize('waypoint_speed_factor', [1., .1])
def test_route_is_c2_and_passes_exact_waypoints_without_joint_overshoot(waypoint_speed_factor):
    route=mt.JointRoute(POINTS,[18.,14.],waypoint_speed_factor=waypoint_speed_factor)
    for i,t in enumerate(route.times):
        np.testing.assert_allclose(route.at(t),POINTS[i],atol=1e-10)
    for t in route.times[1:-1]:
        for order in (0,1,2):
            np.testing.assert_allclose(route.at(t-1e-8,order),route.at(t+1e-8,order),atol=1e-5)
        assert np.linalg.norm(route.at(t,1))>waypoint_speed_factor
    for t in (0.,route.duration):
        np.testing.assert_allclose(route.at(t,1),0.,atol=1e-9)
        np.testing.assert_allclose(route.at(t,2),0.,atol=1e-9)
    samples=list(route.samples(.5))
    for (index,q),(next_index,following) in zip(samples,samples[1:]):
        assert np.max(abs(following-q))<=.500001
        assert np.all(q>=np.minimum(POINTS[index],POINTS[index+1])-1e-9)
        assert np.all(q<=np.maximum(POINTS[index],POINTS[index+1])+1e-9)
    assert np.all(route.derivative_peaks(1)<=route.velocity_limits+1e-8)
    assert route.derivative_peaks(2).max()<=mt.MAX_ACCELERATION_DEG_S2+1e-8
    assert route.derivative_peaks(3).max()<=mt.MAX_JERK_DEG_S3+1e-8


def test_short_legs_are_retimed_for_acceleration_and_jerk():
    route=mt.JointRoute([POINTS[0],POINTS[0]+[.5,0,0,0,0,0]],100.)
    assert route.duration>.25
    assert route.derivative_peaks(2).max()<=mt.MAX_ACCELERATION_DEG_S2+1e-8
    assert route.derivative_peaks(3).max()<=mt.MAX_JERK_DEG_S3+1e-8


def test_curve_collision_preserves_checked_lines_without_intermediate_dwell():
    checked=[]
    def check(q,index):
        checked.append(index)
        delta=POINTS[index+1]-POINTS[index]
        along=np.clip((q-POINTS[index])@delta/(delta@delta),0,1)
        if np.max(abs(q-POINTS[index]-along*delta))>.001:
            raise RuntimeError('outside original corridor')
    route=mt.prepare_route(POINTS[0],POINTS[1:],[18.,14.],check_pose=check)
    assert not route.blend and route.fallback_reason=='outside original corridor'
    assert set(checked)=={0,1}


def test_stop_during_preparation_is_not_a_geometry_fallback():
    def stop():raise common.StopRequested('stop')
    with pytest.raises(common.StopRequested):
        mt.prepare_route(POINTS[0],POINTS[1:],[18.,14.],cancel=stop)


@pytest.fixture
def virtual(monkeypatch,tmp_path):
    clock=SimpleNamespace(t=0.,q=POINTS[0].copy(),goal=POINTS[0].copy(),
                          commands=[],modes=[],events=[],fault=None)
    monkeypatch.setattr(mt.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(mt.time,'time',lambda:100.+clock.t)
    arm=common.Controller(common.NoCamera(),threading.Event(),tmp_path,speed=10)
    def command(*q):
        clock.goal=np.asarray(q)/1000
        clock.commands.append((clock.t,list(q)))
    arm.robot=SimpleNamespace(JointCtrl=command,MotionCtrl_2=lambda *args:clock.modes.append(args))
    def state(holding=None):
        arm.cancel_check()
        if clock.fault is not None and clock.commands:raise clock.fault
        result={'joints_mdeg':np.rint(clock.q*1000).astype(int).tolist(),
                'timestamps':[100.+clock.t]*3,'motion_status':0}
        arm.last_feedback_state=result
        arm.check_pose(clock.q)
        return result
    def wait(dt):
        clock.t+=dt
        clock.q+=np.clip(clock.goal-clock.q,-100*dt,100*dt)
    arm.state,arm.wait=state,wait
    arm.event=lambda phase,message,**kwargs:clock.events.append(phase)
    return arm,clock


def test_virtual_route_has_one_clock_and_no_reissued_final_goal(virtual,tmp_path):
    arm,clock=virtual;passed=[]
    actual=mt.execute_route(arm,POINTS[1:],velocities=18.,
        on_waypoint=lambda i,q:passed.append((i,clock.t)),label='test_route')
    np.testing.assert_allclose(actual,POINTS[-1],atol=.001)
    assert [i for i,t in passed]==[0,1]
    assert clock.events.count('arrived')==1
    assert len(clock.modes)==1
    goal=np.rint(POINTS[-1]*1000).astype(int).tolist()
    assert sum(q==goal for t,q in clock.commands)==1
    times=np.array([t for t,q in clock.commands])
    near=[t for t in times if abs(t-passed[0][1])<.3]
    assert len(near)>5 and max(np.diff(near))<.081
    report=json.loads((tmp_path/'test_route_trajectory.json').read_text())
    assert not report['intermediate_settling_required']
    assert clock.t-report['duration_s']<.4
    assert arm.speed==10 and not arm.endpoint_motion_active and arm.active_segment is None


@pytest.mark.parametrize('prepared', [False, True])
@pytest.mark.parametrize('collision', [False, True])
def test_route_rechecks_latest_start_after_small_drift(virtual, tmp_path, prepared, collision):
    arm, clock = virtual
    shifted = POINTS[0] + [0, 0, 0, 0, .380, 0]
    checked = []

    def check(q, index):
        assert not clock.commands and not clock.modes
        checked.append(q.copy())
        if collision and np.array_equal(q, shifted):
            raise RuntimeError('collision at updated start')

    route = mt.prepare_route(clock.q, POINTS[1:], 18., check_pose=check) if prepared else None

    def disturb():
        clock.q = shifted.copy()
        clock.goal = shifted.copy()

    def run():
        return mt.execute_route(arm, POINTS[1:], velocities=18., check_pose=check,
                                before_motion=disturb, prepared_route=route)

    if collision:
        with pytest.raises(RuntimeError, match='collision at updated start'):
            run()
        assert not clock.commands and not clock.modes
    else:
        np.testing.assert_allclose(run(), POINTS[-1], atol=.001)
        report = json.loads((tmp_path / 'route_trajectory.json').read_text())
        assert report['waypoints_deg'][0] == pytest.approx(shifted)
        assert report['start_replans'] == 1
    assert any(np.array_equal(q, shifted) for q in checked)


def test_route_start_accepts_one_encoder_step_on_j4_and_j6(virtual,tmp_path):
    arm,clock=virtual
    route=mt.prepare_route(clock.q,POINTS[1:],18.)

    def disturb():
        clock.q+=np.array([0.,0.,0.,.341,0.,.307])
        clock.goal=clock.q.copy()

    actual=mt.execute_route(arm,POINTS[1:],prepared_route=route,before_motion=disturb)
    np.testing.assert_allclose(actual,POINTS[-1],atol=.001)
    report=json.loads((tmp_path/'route_trajectory.json').read_text())
    assert report.get('start_replans',0)==0


def test_place_only_stream_confirms_the_sent_endpoint_without_reissuing_it(virtual, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scheduler_runner_as2w_20261019.placement_only import stream_configured_path
    from bottle_controller import stream_bottle_fixed_time

    arm, clock = virtual
    final = stream_configured_path(arm, POINTS.tolist(), stream_bottle_fixed_time)
    assert final == pytest.approx(POINTS[-1])
    assert len(clock.modes) == 1 and clock.events.count('arrived') == 1
    rows = [json.loads(line) for line in (tmp_path / 'joint_motion.jsonl').read_text().splitlines()]
    assert all(row['transmissions'] == 0 for row in rows)


@pytest.mark.parametrize('fault',[RuntimeError('driver fault'),common.StopRequested('stop')])
@pytest.mark.parametrize('budget',[None,1.5])
def test_virtual_fault_never_sends_remaining_targets(virtual,fault,budget):
    arm,clock=virtual;clock.fault=fault
    with pytest.raises(type(fault),match=str(fault)):
        mt.execute_route(arm,POINTS[1:],velocities=18.,feedback_progress_budget_deg=budget)
    assert len(clock.commands)==1
    assert arm.speed==10 and not arm.endpoint_motion_active


@pytest.mark.parametrize('budget',[None,1.5])
def test_slow_fifth_joint_uses_one_shared_feedback_progress(virtual,tmp_path,budget):
    arm,clock=virtual
    limits=np.array([80.,80.,80.,80.,3.,80.])
    def wait(dt):
        clock.t+=dt
        clock.q+=np.clip(clock.goal-clock.q,-limits*dt,limits*dt)
    arm.wait=wait
    actual=mt.execute_route(arm,[POINTS[1]],velocities=18.,
                            feedback_progress_budget_deg=budget,label='slow_joint')
    np.testing.assert_allclose(actual,POINTS[1],atol=.001)
    rows=[json.loads(line) for line in (tmp_path/'joint_transition.jsonl').read_text().splitlines()]
    command=np.asarray([row['command_mdeg'] for row in rows])/1000
    measured=np.asarray([row['actual_mdeg'] for row in rows])/1000
    error=np.max(abs(command-measured))
    if budget is None:
        assert error>3.  # Reproduces a common send clock without physical synchrony.
    else:
        assert error<=budget+.001
        assert any(row['clock_rate']<.9 for row in rows)
        assert rows[-1]['wall_elapsed_s']>rows[-1]['path_time_s']+.2
        # Every outgoing six-axis vector stays on the same certified line.
        delta=POINTS[1]-POINTS[0]
        progress=(command-POINTS[0])/delta
        assert np.max(np.ptp(progress,axis=1))<.001
        report=json.loads((tmp_path/'slow_joint_trajectory.json').read_text())
        assert report['clock_policy']=='shared_six_axis_feedback_progress'
        assert report['execution_status']=='completed'


def test_stalled_joint_cannot_be_left_behind_by_the_other_five(virtual,tmp_path):
    arm,clock=virtual
    def wait(dt):
        clock.t+=dt
        limits=np.array([80.,80.,80.,80.,0.,80.])
        clock.q+=np.clip(clock.goal-clock.q,-limits*dt,limits*dt)
    arm.wait=wait
    with pytest.raises(RuntimeError,match='没有运动进展'):
        mt.execute_route(arm,[POINTS[1]],velocities=18.,feedback_progress_budget_deg=1.5)
    assert clock.q[4]==POINTS[0,4]
    assert np.max(abs(clock.goal-clock.q))<=1.501
    assert 'arrived' not in clock.events
    assert np.rint(POINTS[1]*1000).astype(int).tolist() not in [q for t,q in clock.commands]


def test_geometry_failure_blocks_every_command(virtual):
    arm,clock=virtual
    def check(q,index):raise RuntimeError('collision')
    with pytest.raises(RuntimeError,match='collision'):
        mt.execute_route(arm,POINTS[1:],velocities=18.,check_pose=check)
    assert not clock.commands and not clock.modes


def test_route_preserves_different_stage_speed_caps(virtual):
    arm,clock=virtual
    mt.execute_route(arm,POINTS[1:],speeds=[10,8])
    assert clock.modes==[(1,1,10,0),(1,1,8,0)]
    assert arm.speed==10


def test_before_second_segment_runs_after_first_motion_and_before_contact_command(virtual):
    arm,clock=virtual
    joined=[]
    def before_segment(phase):
        joined.append((phase,clock.t,len(clock.commands)))
        return 84.4
    mt.execute_route(arm,POINTS[1:],velocities=18.,before_segment=before_segment)
    assert len(joined)==1 and joined[0][0]==1
    assert joined[0][2]>0
    assert clock.commands[joined[0][2]-1][0]<=joined[0][1]
    assert all(t>=joined[0][1] for t,_ in clock.commands[joined[0][2]:])


@pytest.mark.parametrize('case',['stationary','moving','wrong_target','stale'])
def test_arrival_reuses_only_current_matching_stable_feedback(virtual,case):
    arm,clock=virtual;target=POINTS[-1];clock.q=target.copy();clock.goal=target.copy();clock.t=.5
    states=[]
    for index,stamp in enumerate(np.linspace(100.05,100.5,10)):
        q=target.copy()
        if case=='moving':q[0]-=(9-index)*.2
        states.append({'timestamps':[stamp]*3,'joints_mdeg':np.rint(q*1000).astype(int).tolist()})
    if case=='stale':
        for row in states:row['timestamps']=[stamp-1. for stamp in row['timestamps']]
    arm._stream_arrival_feedback={'target_mdeg':np.rint(
        (POINTS[1] if case=='wrong_target' else target)*1000).astype(int).tolist(),'states':states}
    started=clock.t
    arm.go(target,retry_stopped_short=False,target_sent_at_s=100.49)
    assert not clock.commands and not clock.modes
    if case=='stationary':assert clock.t==started
    else:assert clock.t-started>=.35


def test_position_only_arrival_requires_fresh_feedback_inside_original_tolerance(virtual, tmp_path):
    arm, clock = virtual
    target = POINTS[-1]
    clock.q = target.copy()

    def wait(dt):
        clock.t += dt
        clock.q[0] = target[0] - (.31 if clock.t < .1 else .29)

    arm.wait = wait
    with common.position_only_arrival(arm):
        arm.go(target, target_sent_at_s=100.)

    rows = [json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert [row['error_mdeg'][0] for row in rows] == [0, 310, 290]
    assert rows[-1]['elapsed_s'] == pytest.approx(.10)
    assert not rows[-1]['settling_required']
    assert arm.endpoint_settle_check


def test_bag_approach_batches_pregrasp_and_grasp_with_existing_contact_rules(virtual,monkeypatch):
    import gbag
    arm,clock=virtual;arm.smooth_motion_transitions=True
    checked=[]
    scene=SimpleNamespace(check=lambda q,opening,**kw:checked.append(kw))
    monkeypatch.setattr(gbag,'BagScene',lambda *a:scene)
    monkeypatch.setattr(gbag,'capture_target_recheck',lambda *a:(None,POINTS[0],None))
    monkeypatch.setattr(gbag,'publish',lambda *a,**kw:None)
    arm.open_empty=lambda *a,**kw:85.4
    config={'actual_max_opening_m':.07,'open_feedback_mm':85.4,'approach_speed_percent':10}
    plan={'T_base_grasp_flange':np.eye(4),'pregrasp_deg':POINTS[1],'grasp_deg':POINTS[2]}
    gbag.execute(arm,None,None,{},plan,config,None,'approach')
    assert clock.q==pytest.approx(POINTS[-1])
    assert clock.events.count('arrived')==1
    assert any(row.get('contact') is False for row in checked)
    assert any(row.get('contact') is True for row in checked)


def test_bag_placement_batches_transfer_and_lowering_before_release(virtual,monkeypatch):
    import gbag_table_return as returning
    arm,clock=virtual;arm.smooth_motion_transitions=True
    scene=SimpleNamespace(check=lambda *a,**kw:None)
    source=SimpleNamespace(swept=lambda **kw:scene)
    monkeypatch.setattr(returning,'reusable_route_proof',lambda *a:None)
    monkeypatch.setattr(returning,'placement_evidence',lambda *a:{'verified':True})
    def opening(*a,**kw):
        assert clock.q==pytest.approx(POINTS[-1])
        clock.events.append('open');return 85.4
    arm.open_empty=opening
    arm.grip=lambda:dict(opening_mm=85.4,effort_nm=0.,enabled=True)
    def capture():raise RuntimeError('offline capture')
    arm.capture=capture
    release={'target_deg':POINTS[-1].tolist(),'waypoints_deg':[POINTS[-1].tolist()],
             'landmarks':['lower_to_table'],'placement_verification':'calibrated_joint_endpoint',
             'reference_run':'test'}
    config={'transfer_speed_percent':10,'release_speed_percent':8,'open_feedback_mm':85.4}
    result=returning.finish(arm,{},config,{'release_tilt':release},.7,source,np.eye(4),
                            prefix_waypoints=[POINTS[1].tolist()])
    assert result['released']
    assert [e for e in clock.events if e in ('arrived','open')]==['arrived','open']
    assert result['return_path_execution']==['continuous_certified_curve']*2


@pytest.mark.parametrize('join_at_boundary',[False,True])
@pytest.mark.parametrize('prepared',[False,True])
def test_bottle_approach_batches_waypoints_and_retains_final_geometry(virtual,monkeypatch,tmp_path,join_at_boundary,prepared):
    import bottle_pick as pick
    arm,clock=virtual;arm.smooth_motion_transitions=True
    arm.bottle_motion_profile='endpoint';arm.bottle_motion_checks='endpoint_only'
    arm.approach_opening=None
    checked=[]
    def check(q,**kw):
        checked.append(np.asarray(q).copy());return {'problems':[]}
    scene=SimpleNamespace(check=check)
    monkeypatch.setattr(pick,'bottle_approach_scene',lambda *a:scene)
    monkeypatch.setattr(pick,'Scene',lambda *a,**kw:scene)
    monkeypatch.setattr(pick,'finger_table_clearance',lambda *a:.05)
    monkeypatch.setattr(pick,'robot_collision',lambda *a,**kw:None)
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.17,
       'radius_m':.028,'table':{'normal':[0,0,1],'offset':0.}}
    route={'waypoints':[{'name':'pregrasp','joint_deg':POINTS[1].tolist()},
                        {'name':'grasp','joint_deg':POINTS[2].tolist()}]}
    prepared_route=None
    if prepared:
        route['waypoints'][0]['trajectory_deg']=[POINTS[0].tolist(),POINTS[1].tolist()]
        prepared_route=pick.prepare_bottle_approach_route(
            arm,POINTS[0],g,{'actual_max_opening_m':.07},route)
        assert prepared_route.blend
        assert np.linalg.norm(prepared_route.at(prepared_route.times[1],1))>1.
    def ready():
        assert checked and bool(clock.commands)==join_at_boundary
        arm.approach_opening=85.4
        return arm.approach_opening
    _,actual=pick.approach_bottle_route(arm,None,g,{'actual_max_opening_m':.07},route,
        prepared_route=prepared_route,
        **({'before_grasp_segment':ready} if join_at_boundary else {'before_motion':ready}))
    assert actual==pytest.approx(POINTS[-1])
    assert clock.events.count('arrived')==1 and len(clock.modes)==1
    motion=json.loads((tmp_path/'grasp_motion.json').read_text())
    assert not motion['settling_required'] and motion['actual_deg']==pytest.approx(POINTS[-1])
    passage=json.loads((tmp_path/'pregrasp_motion.json').read_text())
    assert passage['continuous_passage'] and not passage['settling_required']
