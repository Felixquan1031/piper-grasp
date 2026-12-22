"""Exercise the real endpoint controller with asynchronous virtual joints only."""
import contextlib
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_controller
import bottle_resume_release as release


def virtual_cycle(monkeypatch,tmp_path,*,fixed=False):
    start=np.array([-149.3,40.,-45.,0.,45.,0.])
    target=np.array([-149.3,114.305,-112.758,1.547,22.976,0.])
    retreat=np.array([-149.3,115.,-132.5,1.42,42.,.14])
    if fixed:
        config=release.bottle.load_config(release.bottle.CONFIG)
        config['bottle_transfer']['speed_percent']=18
        # This fixture covers the retained endpoint mode. Continuous-mode
        # tests below explicitly enable its controller flag.
        config['smooth_motion_transitions']=False
        # Historical route regressions keep their two outbound waypoints.
        # Observation-transition cases explicitly enable the new route below.
        config['bottle_transfer']['via_observation_before_path1']=False
        config['bottle_transfer'].pop('stop_at_observation_transition',None)
        start=np.array([30.,80.,-55.,0.,-50.,0.])
        retreat,target=release.fixed_waypoint_settings(config)
    clock=SimpleNamespace(t=0.,q=start.copy(),goal=start.copy(),opened=False,
                          commands=[],modes=[],events=[],max_deviation=0.)
    monkeypatch.setattr(release.common.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(release.common.time,'time',lambda:100.+clock.t)
    monkeypatch.setattr('gbag_motion.stream_to_landmark',
                        lambda *a,**kw:pytest.fail('intermediate target stream invoked'))
    arm=bottle_controller.BottleController(release.common.NoCamera(),threading.Event(),tmp_path)
    old_motion=lambda q:None
    old_pose=lambda q:None
    arm.motion_guard,arm.pose_guard=old_motion,old_pose

    def moving():return np.max(abs(clock.q-clock.goal))>1e-9
    def command(*q):
        clock.commands.append(list(q));clock.goal=np.asarray(q,float)/1000
    arm.robot=SimpleNamespace(
        MotionCtrl_2=lambda *a:clock.modes.append(a),JointCtrl=command)
    def state(holding=None):
        arm.cancel_check()
        joints=np.rint(clock.q*1000).astype(int).tolist()
        arm.check_feedback_targets(joints)
        arm.check_pose(np.asarray(joints)/1000)
        return {'joints_mdeg':joints,'timestamps':[100.+clock.t]*3}
    arm.state=state
    arm.require_fresh_feedback_after_pause=lambda holding=None:state(holding)
    arm.grip=lambda:dict(opening_mm=85.4 if clock.opened else 61.4,
                        effort_nm=.04 if clock.opened else -.528,
                        enabled=True,timestamp_s=100.+clock.t,status_code=64)
    def wait(dt):
        clock.t+=dt
        # Different axis speeds deliberately leave the former joint corridor.
        clock.q+=np.clip(clock.goal-clock.q,
                         -np.array([80,60,35,30,25,20])*dt,
                         np.array([80,60,35,30,25,20])*dt)
        if len(clock.commands)==1:
            delta=clock.goal-start
            u=np.clip((clock.q-start)@delta/(delta@delta),0.,1.)
            clock.max_deviation=max(clock.max_deviation,
                                    float(max(abs(clock.q-(start+u*delta)))))
    arm.wait=wait
    arm.event=lambda phase,*a,**kw:clock.events.append(phase)
    def opening(value,**kw):
        assert not moving() and clock.q==pytest.approx(target)
        clock.opened=True;clock.events.append('open');return value
    arm.open_empty=opening
    def geometry_check(*a,**kw):
        assert not moving(),'geometry checked before endpoint arrival'
        return .04
    monkeypatch.setattr(release,'check_transfer_pose',geometry_check)
    monkeypatch.setattr(release.common,'robot_collision',geometry_check)
    home={'waypoints':[
        {'name':'retreat_raise','coordinated':True,'joint_deg':retreat.tolist()},
        {'name':'direct_home','coordinated':True,'joint_deg':[0.]*6}],
        'stationary_object':None,'retreat_raise_m':.08,'speed_percent':18}
    if not fixed:monkeypatch.setattr(release,'plan_home',lambda *a:home)
    if fixed:
        config['bottle_transfer']['close_gripper_after_home']=False
    else:
        config={'actual_max_opening_m':.07,'open_feedback_mm':85.4,
                'bottle_transfer':{'home_speed_percent':18,'close_gripper_after_home':False}}
    # An old stored plan must also execute with the new endpoint policy.
    plan={'waypoints':[{'name':'basket_release_direct','coordinated':True,
                       'execution_profile':'feedback_paced_synchronized_stream',
                       'tracking_pause_deg':.3,'joint_deg':target.tolist()}],
          'release_deg':target.tolist(),'home_plan':home}
    return arm,clock,plan,config,target,retreat,old_motion,old_pose


def test_release_retreat_home_send_exactly_three_endpoints_and_check_after_arrival(monkeypatch,tmp_path):
    arm,clock,plan,config,target,retreat,old_motion,old_pose=virtual_cycle(monkeypatch,tmp_path)
    result=release.transfer_and_release(arm,plan,61.4,{},np.eye(4),config)
    assert clock.commands==[
        np.rint(target*1000).astype(int).tolist(),
        np.rint(retreat*1000).astype(int).tolist(),[0]*6]
    assert clock.modes==[(1,1,18,0)]*3
    assert clock.max_deviation>2.  # Intermediate asynchrony no longer trips a corridor.
    assert clock.events.count('arrived')==3
    assert clock.events.index('arrived')<clock.events.index('open')
    assert not {'streaming','tracking_wait','path_recovery','joint_retry'}&set(clock.events)
    assert not (tmp_path/'joint_stream.jsonl').exists()
    rows=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert all(row['transmissions']==1 and not row['endpoint_retry_enabled'] for row in rows)
    assert result['homing']['status']=='zero_reached'
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


@pytest.mark.parametrize('case',['arrive','stall','collision','transient_collision'])
def test_final_grasp_sends_one_sdk_endpoint_without_stream_or_reissue(monkeypatch,tmp_path,case):
    arm,clock,_,_,_,_,old_motion,old_pose=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    bottle=release.bottle
    arm.approach_opening=84.4
    target=np.array([30.,96.,-69.,-5.,-60.,5.])
    start=clock.q.copy();checked=[]
    monkeypatch.setattr(bottle,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(bottle,'finger_table_clearance',lambda *a:.1)
    class Scene:
        def __init__(self,*a,**kw):pass
        def check(self,q,**kw):
            checked.append(np.asarray(q).copy())
            bad=(case=='collision' and 85<q[1]<98) or (case=='transient_collision' and 85<q[1]<92)
            return {'problems':['table:link8'] if bad else []}
    monkeypatch.setattr(bottle,'Scene',Scene)
    if case=='stall':arm.wait=lambda dt:setattr(clock,'t',clock.t+dt)
    geometry={'bottom_center_m':[.4,0,0],'axis':[0,0,1],
              'radius_m':.03,'height_m':.17,'table':{}}
    frame={}
    # Even a short forbidden table intersection must interrupt the live move.
    if case=='arrive':
        returned,actual=bottle.approach_bottle(arm,frame,start,target,geometry,.07,'grasp')
        assert returned is frame and actual==pytest.approx(target)
        assert clock.events.count('arrived')==1
        motion=json.loads((tmp_path/'grasp_motion.json').read_text())
        assert motion['execution_profile']=='single_endpoint_then_check'
        assert not motion['feedback_synchronized'] and not motion['settling_required']
    else:
        with pytest.raises(RuntimeError,match='关节到位超时' if case=='stall' else '碰撞风险'):
            bottle.approach_bottle(arm,frame,start,target,geometry,.07,'grasp')
        assert 'arrived' not in clock.events and not (tmp_path/'grasp_motion.json').exists()
    assert clock.commands==[np.rint(target*1000).astype(int).tolist()]
    assert clock.modes==[(1,1,18,0)]
    assert not {'streaming','tracking_wait','joint_retry'}&set(clock.events)
    assert not (tmp_path/'joint_stream.jsonl').exists()
    assert checked  # Live geometry is still checked throughout a direct MOVEJ.
    if case!='stall':assert any(np.max(abs(q-start))>.1 for q in checked)
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


def test_user_recorded_six_step_descent_now_has_only_the_final_grasp_endpoint():
    root=Path(__file__).resolve().parents[1]
    fixture=json.loads((root/'tests/fixtures/bottle_single_grasp_20261013.json').read_text())
    bottle=release.bottle
    config={**bottle.load_config(bottle.CONFIG),'bottle_motion_profile':'staged'}
    route=bottle.plan_approach_waypoints(np.asarray(fixture['start_deg']),
        np.asarray(fixture['pregrasp_deg']),np.asarray(fixture['grasp_deg']),
        fixture['geometry'],config)
    names=[row['name'] for row in route['waypoints']]
    assert fixture['old_profile']=='aligned_split' and route['profile']=='aligned_direct'
    assert names==['wrist_orientation','align_before_descent','pregrasp','grasp']
    assert names[names.index('pregrasp')+1:]==['grasp']
    assert route['waypoints'][-1]['joint_deg']==fixture['grasp_deg']
    assert route['grasp_intermediate_targets']==0
    assert route['minimum_finger_table_clearance_m']>=.02


@pytest.mark.parametrize('failed_leg',[1,2])
def test_failed_endpoint_geometry_blocks_release_or_next_home_leg(monkeypatch,tmp_path,failed_leg):
    arm,clock,plan,config,*_=virtual_cycle(monkeypatch,tmp_path)
    def reject_at_endpoint(*a,**kw):
        if len(clock.commands)==failed_leg:
            assert clock.q==pytest.approx(clock.goal)
            raise RuntimeError('endpoint collision')
        return .04
    if failed_leg==1:
        monkeypatch.setattr(release,'check_transfer_pose',reject_at_endpoint)
    else:
        monkeypatch.setattr(release.common,'robot_collision',reject_at_endpoint)
    with pytest.raises(RuntimeError,match='endpoint collision'):
        release.transfer_and_release(arm,plan,61.4,{},np.eye(4),config)
    assert len(clock.commands)==failed_leg
    assert clock.opened==(failed_leg==2)
    assert not (tmp_path/'result.json').exists()


@pytest.mark.parametrize('clutter',[False,True])
@pytest.mark.parametrize('entry',['pick','resume'])
def test_fixed_points_send_image_1_image_2_release_image_1_zero_once(monkeypatch,tmp_path,clutter,entry):
    arm,clock,_,config,target,intermediate,old_motion,old_pose=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    for name in ('plan_transfer','plan_home','check_transfer_pose'):
        monkeypatch.setattr(release,name,lambda *a,**kw:pytest.fail('post-lift planner invoked'))
    monkeypatch.setattr(release.common,'segment',lambda *a,**kw:pytest.fail('post-lift path sampled'))
    monkeypatch.setattr(release.common,'robot_collision',lambda *a,**kw:pytest.fail('fixed-point geometry checked'))
    monkeypatch.setattr(release.bottle,'model_pose',lambda *a,**kw:pytest.fail('post-lift pose solved'))
    monkeypatch.setattr(release.bottle,'object_transform',lambda *a,**kw:pytest.fail('post-lift attachment solved'))
    def gpu_call(*a,**kw):pytest.fail('post-lift GPU planner or geometry invoked')
    arm.gpu_geometry_backend=SimpleNamespace(kinematics=gpu_call,scene_transit=gpu_call)
    geometry={'scene_obstacles':[{'id':'bottle_1'}]} if clutter else {}
    # A plan saved by the slower version must not reinstate its execution path.
    saved={**release.fixed_placement(config),'neighbour_cycle':{'transfer':'obsolete','home':'obsolete'}}
    checks=[];original_check=release.TransferGripMonitor.check
    def grip_check(monitor,q,phase):
        assert clock.q==pytest.approx(clock.goal)
        checks.append(len(clock.commands))
        return original_check(monitor,q,phase)
    monkeypatch.setattr(release.TransferGripMonitor,'check',grip_check)
    if entry=='pick':
        result=release.bottle.transfer_behind_and_release(
            arm,clock.q.copy(),clock.q.copy(),61.4,geometry,config,saved)
    else:
        result=release.transfer_and_release(arm,saved,61.4,geometry,np.eye(4),config)
    assert clock.commands==[
        np.rint(intermediate*1000).astype(int).tolist(),
        np.rint(target*1000).astype(int).tolist(),
        np.rint(intermediate*1000).astype(int).tolist(),[0]*6]
    assert [event for event in clock.events if event in ('arrived','open')]==[
        'arrived','arrived','open','arrived','arrived']
    assert clock.modes==[(1,1,18,0)]*2+[(1,1,release.configured_home_speed(config),0)]*2
    assert checks==[1,2]
    assert not {'streaming','tracking_wait','path_recovery','joint_retry'}&set(clock.events)
    assert not (tmp_path/'joint_stream.jsonl').exists()
    rows=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert all(row['transmissions']==1 and not row['endpoint_retry_enabled'] for row in rows)
    assert result['homing']['status']=='zero_reached'
    assert result['homing']['retreat_raise_m']==0 and not result['post_lift_path_planned']
    assert not result['geometry_checked']
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


@pytest.mark.parametrize('failed_leg',[1,2,3,4])
def test_fixed_endpoint_failure_stops_all_following_commands(monkeypatch,tmp_path,failed_leg):
    arm,clock,_,config,_,_,old_motion,old_pose=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    original_wait=arm.wait;arm.speed=10
    def stall(dt):
        if len(clock.commands)==failed_leg:clock.t+=dt
        else:original_wait(dt)
    arm.wait=stall
    with pytest.raises(RuntimeError,match='关节到位超时|路径1运动未完成'):
        release.fixed_transfer_and_release(arm,61.4,config)
    assert len(clock.commands)==failed_leg
    assert clock.opened==(failed_leg>2)
    assert not (tmp_path/'result.json').exists()
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose and arm.speed==10


def test_loaded_gripper_after_release_blocks_return_and_home(monkeypatch,tmp_path):
    arm,clock,_,config,*_=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    original_grip=arm.grip
    def grip():
        row=original_grip()
        if clock.opened:row['effort_nm']=.3
        return row
    arm.grip=grip
    with pytest.raises(RuntimeError,match='仍有负载'):
        release.fixed_transfer_and_release(arm,61.4,config)
    assert len(clock.commands)==2 and clock.opened
    assert not (tmp_path/'home_result.json').exists()


@pytest.mark.parametrize('initial_point',['image_1','image_2'])
def test_fixed_home_only_uses_image_1_before_zero_without_old_retreat(monkeypatch,tmp_path,initial_point):
    arm,clock,_,config,release_point,intermediate,*_=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    clock.q=(intermediate if initial_point=='image_1' else release_point).copy()
    clock.goal=clock.q.copy();clock.opened=True
    arm.connection=lambda:contextlib.nullcontext()
    monkeypatch.setattr(release.bottle,'load_config',lambda path:config)
    monkeypatch.setattr(release.bottle,'Controller',lambda *a:arm)
    monkeypatch.setattr(release.common,'context',lambda name:(None,tmp_path))
    monkeypatch.setattr(release.common,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(release.common,'check_calibration',lambda:None)
    monkeypatch.setattr(release.common,'segment',lambda *a,**kw:pytest.fail('home path sampled'))
    monkeypatch.setattr(release.common,'fail',lambda *a:pytest.fail('home failed'))
    assert release.home_only(SimpleNamespace(config='unused',execute=True,speed=18))==0
    expected=([np.rint(intermediate*1000).astype(int).tolist()] if initial_point=='image_2' else [])
    assert clock.commands==[*expected,[0]*6]
    result=json.loads((tmp_path/'home_result.json').read_text())
    assert result['status']=='zero_reached' and result['retreat_raise_m']==0


@pytest.mark.parametrize('changed', ['missing_image_1','different_return','wrong_lift','no_home'])
def test_fixed_settings_reject_incomplete_or_different_sequences(tmp_path,changed):
    config=release.bottle.load_config(release.bottle.CONFIG)
    if changed=='missing_image_1':config['placement']['approach_joint_deg']=None
    if changed=='different_return':config['placement']['retreat_joint_deg'][0]+=1.
    if changed=='wrong_lift':config['lift_m']=.03
    if changed=='no_home':config['bottle_transfer']['return_home_after_release']=False
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError):release.bottle.load_config(path)


def test_fixed_waypoint_report_only_checks_joint_limits_for_manual_targets(monkeypatch):
    import go_zero
    config=release.bottle.load_config(release.bottle.CONFIG)
    seen=[]
    def scene_check(q):
        seen.append(np.asarray(q).tolist())
        assert seen[-1]==config['observe_joint_deg']
        return {'problems':[]}
    monkeypatch.setattr(go_zero,'make_home_scene',lambda *a:SimpleNamespace(check=scene_check))
    monkeypatch.setattr(release.bottle,'plan_configured_observation',lambda *a:{'checks':['robot','table']})
    report=release.bottle.waypoint_report(config)
    assert report['status']=='fixed_targets_valid'
    assert [row['joint_deg'] for row in report['waypoints']]==[config['observe_joint_deg']]*2
    assert len(seen)==1
    assert all(row['checks']==['joint_limits'] for row in report['waypoints'][1:])
    assert report['post_lift_path_planned'] is False and not report['motion_commanded']


@pytest.mark.parametrize('smooth',[True,False])
def test_bottle_stops_loaded_at_first_observation(monkeypatch,tmp_path,smooth):
    arm,clock,*_=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    bottle=release.bottle
    config=bottle.load_config(bottle.CONFIG)
    config['bottle_transfer']['return_via_placement_trace']=True
    arm.smooth_motion_transitions=smooth
    arm.bottle_motion_profile=config['bottle_motion_profile']
    arm.bottle_motion_checks=config['bottle_motion_checks']
    target=config['observe_joint_deg']
    lifted=clock.q.copy()
    monkeypatch.setattr(bottle,'check_closure_geometry',lambda *a:[])
    monkeypatch.setattr(bottle,'model_pose',lambda *a:np.eye(4))
    monkeypatch.setattr(bottle,'solve_ik',lambda *a:lifted)
    monkeypatch.setattr(bottle,'object_transform',lambda *a:np.eye(4))
    monkeypatch.setattr(bottle,'plan_guarded_lift',lambda *a:{'lift_deg':lifted.tolist()})
    monkeypatch.setattr(bottle,'close_bottle_continuous',lambda *a:(61.4,{}))
    monkeypatch.setattr(bottle,'lift_bottle_direct',lambda *a:({}, {}, np.array([0.,0.,.04]), []))
    result=bottle.execute_grasp(arm,{},lifted,{},config,continuous=True,transfer_release=True)
    assert result['status']=='bottle_held_at_transition'
    assert result['automatic_release'] is False and result['automatic_home'] is False
    assert result['transfer_release'] is None and result['model_lift_mm']==[0.,0.,40.]
    assert result['actual_deg']==pytest.approx(target)
    assert clock.events[-1]=='holding_at_transition' and not clock.opened
    assert clock.commands[-1]==np.rint(np.asarray(target)*1000).astype(int).tolist()
    route=json.loads((tmp_path/'transfer_plan.json').read_text())
    assert [node['joint_deg'] for node in route['waypoints']]==[target]
    assert route['waypoints'][0]['position_accuracy_checked']
    assert 'home_plan' not in route and 'release_deg' not in route
    arrival=json.loads((tmp_path/'joint_motion.jsonl').read_text().splitlines()[-1])
    assert arrival['settling_required'] and arrival['position_accuracy_checked']
    assert not any((tmp_path/name).exists() for name in (
        'placement_outbound_path.json','release_ready.json','release_completed.json','home_plan.json','home_result.json'))


@pytest.mark.parametrize('fault',['position','force','moving'])
def test_transition_hold_requires_actual_arrival(monkeypatch,tmp_path,fault):
    arm,clock,*_=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    config=release.bottle.load_config(release.bottle.CONFIG)
    if fault=='position':
        original=arm.robot.JointCtrl
        def miss_target(*values):
            original(*values)
            clock.goal[0]+=4.
        arm.robot.JointCtrl=miss_target
        error='关节到位超时'
    elif fault=='force':
        grip=arm.grip
        arm.grip=lambda:dict(grip(),effort_nm=.8)
        error='转运夹持力矩连续超过'
    else:
        state=arm.state
        arm.state=lambda holding=None:dict(state(holding),motion_status=1)
        error='过渡位停稳或夹持反馈未确认'
    with pytest.raises(RuntimeError,match=error):
        release.fixed_transfer_and_release(arm,61.4,config)
    assert len(clock.commands)==1 and not clock.opened
    assert not (tmp_path/'result.json').exists()


def reverse_virtual_cycle(monkeypatch, tmp_path):
    import gbag_motion
    stream = gbag_motion.stream_to_landmark
    cycle = virtual_cycle(monkeypatch, tmp_path, fixed=True)
    monkeypatch.setattr(gbag_motion, 'stream_to_landmark', stream)
    arm, _, _, config, *_ = cycle
    arm.bottle_motion_checks = 'endpoint_only'
    arm.bottle_motion_profile = 'endpoint'
    config['bottle_transfer']['return_via_placement_trace'] = True
    return cycle


@pytest.mark.parametrize('reverse', [False, True])
def test_fixed_cycle_accepts_path1_error_and_preserves_actual_return_start(monkeypatch, tmp_path, reverse):
    cycle = (reverse_virtual_cycle(monkeypatch, tmp_path) if reverse else
             virtual_cycle(monkeypatch, tmp_path, fixed=True))
    arm, clock, _, config, _, intermediate, old_motion, old_pose = cycle
    actual_path1 = intermediate + [1., 0., 0., 0., 0., 0.]
    original = arm.robot.JointCtrl

    def command(*values):
        original(*values)
        if np.array_equal(values, np.rint(intermediate * 1000).astype(int)):
            clock.goal = actual_path1.copy()

    arm.robot.JointCtrl = command
    result = release.fixed_transfer_and_release(arm, 61.4, config)
    rows = [json.loads(line) for line in (tmp_path / 'joint_motion.jsonl').read_text().splitlines()]
    assert any(not row['position_accuracy_checked'] and abs(row['error_mdeg'][0]) == 1000 for row in rows)
    if reverse:
        plan = json.loads((tmp_path / 'placement_return_plan.json').read_text())
        assert plan['target_deg'] == actual_path1.tolist()
        assert plan['joint_path_deg'][-1] == actual_path1.tolist()
        assert result['placement_return']['status'] == 'path1_motion_completed'
    assert result['homing']['return_actual_deg'] == actual_path1.tolist()
    assert result['homing']['status'] == 'zero_reached'
    assert clock.commands[-1] == [0] * 6 and clock.q == pytest.approx(np.zeros(6))
    assert clock.opened and arm.endpoint_position_check is True
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


@pytest.mark.parametrize('failed_phase', ['release', 'home'])
def test_path1_exemption_does_not_relax_release_or_zero(monkeypatch, tmp_path, failed_phase):
    arm, clock, _, config, target, _, old_motion, old_pose = virtual_cycle(monkeypatch, tmp_path, fixed=True)
    failed_target = target if failed_phase == 'release' else np.zeros(6)
    original = arm.robot.JointCtrl

    def command(*values):
        original(*values)
        if np.array_equal(values, np.rint(failed_target * 1000).astype(int)):
            clock.goal[0] += .8

    arm.robot.JointCtrl = command
    with pytest.raises(RuntimeError, match='关节到位超时'):
        release.fixed_transfer_and_release(arm, 61.4, config)
    assert len(clock.commands) == (2 if failed_phase == 'release' else 4)
    assert clock.opened is (failed_phase == 'home')
    assert not (tmp_path / 'home_result.json').exists()
    assert not (tmp_path / 'result.json').exists()
    assert arm.endpoint_position_check is True
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


@pytest.mark.parametrize('via_observation', [False, True])
def test_bottle_release_replays_measured_bend_to_path1_before_home(monkeypatch, tmp_path, via_observation):
    arm, clock, _, config, target, intermediate, old_motion, old_pose = reverse_virtual_cycle(monkeypatch, tmp_path)
    config['bottle_transfer']['via_observation_before_path1'] = via_observation
    observed = []
    previous_observer = lambda point: observed.append(point.copy())
    arm.joint_feedback_observer = previous_observer
    result = release.fixed_transfer_and_release(arm, 61.4, config)
    trace = json.loads((tmp_path / 'placement_outbound_path.json').read_text())
    plan = json.loads((tmp_path / 'placement_return_plan.json').read_text())
    points = np.asarray([row['joint_deg'] for row in trace['samples']])
    assert points[0] == pytest.approx(intermediate)
    assert points[-1] == pytest.approx(target)
    assert len(points) > 20
    assert np.max(np.diff([row['elapsed_s'] for row in trace['samples']])) <= .35
    assert plan['joint_path_deg'] == points[::-1].tolist()
    delta = target - intermediate
    fraction = np.clip((points - intermediate) @ delta / (delta @ delta), 0., 1.)
    chord_error = np.max(abs(points - (intermediate + fraction[:, None] * delta)), axis=1)
    assert np.max(chord_error) > 2.
    rows = [json.loads(line) for line in (tmp_path / 'joint_stream.jsonl').read_text().splitlines()]
    vertices = np.asarray(plan['joint_path_deg'])
    vertices = vertices[np.r_[True, np.any(np.diff(vertices, axis=0) != 0, axis=1)]]
    segments = np.diff(vertices, axis=0)
    for row in rows:
        assert row['path_profile'] == 'recorded_joint_polyline'
        point = np.asarray(row['command_mdeg']) / 1000
        projection = np.clip(np.sum((point - vertices[:-1]) * segments, axis=1) /
                             np.sum(segments * segments, axis=1), 0., 1.)
        errors = np.max(abs(point - (vertices[:-1] + projection[:, None] * segments)), axis=1)
        assert np.min(errors) < .0011
    prefix = ([np.rint(np.asarray(config['observe_joint_deg']) * 1000).astype(int).tolist()]
              if via_observation else [])
    prefix += [np.rint(intermediate * 1000).astype(int).tolist(),
               np.rint(target * 1000).astype(int).tolist()]
    assert clock.commands[:len(prefix)] == prefix
    assert clock.commands[-2:] == [np.rint(intermediate * 1000).astype(int).tolist(), [0] * 6]
    assert result['placement_return']['status'] == 'path1_motion_completed'
    assert result['placement_return']['position_accuracy_checked'] is False
    assert result['homing']['status'] == 'zero_reached'
    assert observed and arm.joint_feedback_observer is previous_observer
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


def test_bottle_smooth_handoff_keeps_measured_return_with_two_endpoint_checks(monkeypatch, tmp_path):
    arm, clock, _, config, target, _, old_motion, old_pose = reverse_virtual_cycle(monkeypatch, tmp_path)
    arm.smooth_motion_transitions = True
    config['bottle_transfer']['via_observation_before_path1'] = True
    observed = []
    previous_observer = lambda q: observed.append(q.copy())
    arm.joint_feedback_observer = previous_observer
    def check_return(samples, opening, cancel):
        assert opening == config['actual_max_opening_m']
        assert not clock.opened
        return {'samples': [{'problems': []} for _ in samples]}
    arm.gpu_geometry_backend = SimpleNamespace(observation_path=check_return)

    result = release.fixed_transfer_and_release(arm, 61.4, config)
    outbound = json.loads((tmp_path / 'placement_outbound_path.json').read_text())
    returned = json.loads((tmp_path / 'placement_return_plan.json').read_text())
    outbound_points = [sample['joint_deg'] for sample in outbound['samples']]
    assert returned['joint_path_deg'] == outbound_points[::-1]
    assert outbound_points[-1] == pytest.approx(target, abs=.001)
    assert result['homing']['continuous_home_transition']
    assert result['placement_return']['status'] == 'path1_motion_completed'
    assert clock.events.count('streaming') == 2
    assert clock.events.count('arrived') == 2
    assert clock.events.index('arrived') < clock.events.index('open') < len(clock.events)-1
    assert len(clock.modes) == 2
    for label in ('bottle_transfer', 'bottle_return_home'):
        route = json.loads((tmp_path / (label + '_trajectory.json')).read_text())
        assert route['clock_policy'] == 'shared_six_axis_feedback_progress'
        assert not route['intermediate_settling_required']
    assert route['path1_blend_checked'] and route['path1_overlap_s'] > 0.
    rows = [json.loads(line) for line in (tmp_path / 'joint_motion.jsonl').read_text().splitlines()]
    assert all(row['transmissions'] == 0 and not row['settling_required'] for row in rows)
    assert observed and arm.joint_feedback_observer is previous_observer
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


@pytest.mark.parametrize('fault', ['gap', 'j5'])
@pytest.mark.parametrize('smooth', [False, True])
def test_bottle_invalid_placement_trace_prevents_opening(monkeypatch, tmp_path, fault, smooth):
    import bag_return_path
    arm, clock, _, config, *_ = reverse_virtual_cycle(monkeypatch, tmp_path)
    arm.smooth_motion_transitions = smooth
    original = bag_return_path.PlacementTrace.record

    def invalid(trace, point):
        original(trace, point)
        if len(trace.samples) == 3:
            if fault == 'gap':
                trace.samples[-1]['elapsed_s'] += 1.
            else:
                trace.samples[-1]['joint_deg'][4] = 50.001

    monkeypatch.setattr(bag_return_path.PlacementTrace, 'record', invalid)
    with pytest.raises((RuntimeError, ValueError), match='轨迹|J5'):
        release.fixed_transfer_and_release(arm, 61.4, config)
    assert (len(clock.commands) > 2 if smooth else len(clock.commands) == 2)
    assert not clock.opened
    assert not (tmp_path / 'release_completed.json').exists()
    assert not (tmp_path / 'home_result.json').exists()


def test_bottle_return_failure_never_shortcuts_to_home(monkeypatch, tmp_path):
    import bag_return_path
    arm, clock, _, config, _, _, old_motion, old_pose = reverse_virtual_cycle(monkeypatch, tmp_path)

    def reject(*args):
        raise RuntimeError('reverse failed')

    monkeypatch.setattr(bag_return_path, 'execute_reverse_return', reject)
    with pytest.raises(RuntimeError, match='reverse failed'):
        release.fixed_transfer_and_release(arm, 61.4, config)
    assert len(clock.commands) == 2 and clock.opened
    assert not (tmp_path / 'home_result.json').exists()
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


@pytest.mark.parametrize('phase', ['stream', 'settle'])
def test_bottle_open_gripper_loss_during_reverse_blocks_home(monkeypatch, tmp_path, phase):
    arm, clock, _, config, *_ = reverse_virtual_cycle(monkeypatch, tmp_path)
    original_grip = arm.grip
    original_command = arm.robot.JointCtrl
    lost = False

    def command(*values):
        nonlocal lost
        original_command(*values)
        if clock.opened and (len(clock.modes) == 4 if phase == 'settle' else len(clock.commands) > 3):
            lost = True

    def grip():
        row = original_grip()
        if lost:
            row['enabled'] = False
        return row

    arm.robot.JointCtrl = command
    arm.grip = grip
    with pytest.raises(RuntimeError, match='松爪反馈'):
        release.fixed_transfer_and_release(arm, 61.4, config)
    assert clock.opened
    assert clock.events.count('arrived') == 2
    assert not (tmp_path / 'home_result.json').exists()
    assert arm.joint_feedback_observer is None


@pytest.mark.parametrize('fault', ['invalid_flag', 'path1_j5', 'release_j5'])
def test_bottle_reverse_config_rejected_before_any_motion(monkeypatch, tmp_path, fault):
    arm, clock, _, config, *_ = reverse_virtual_cycle(monkeypatch, tmp_path)
    if fault == 'invalid_flag':
        config['bottle_transfer']['return_via_placement_trace'] = 'true'
    else:
        key = 'approach_joint_deg' if fault == 'path1_j5' else 'release_joint_deg'
        config['placement'][key][4] = 50.001
    with pytest.raises(ValueError, match='布尔|J5'):
        release.fixed_transfer_and_release(arm, 61.4, config)
    assert not clock.commands and not clock.opened


@pytest.mark.parametrize('entry',['pick','resume'])
@pytest.mark.parametrize('transfer_speed',[18,28])
def test_continuous_fixed_cycle_only_stops_at_release_and_home(monkeypatch,tmp_path,entry,transfer_speed):
    arm,clock,_,config,target,intermediate,old_motion,old_pose=virtual_cycle(
        monkeypatch,tmp_path,fixed=True)
    arm.smooth_motion_transitions=True
    config['bottle_transfer']['speed_percent']=transfer_speed
    config['bottle_transfer']['via_observation_before_path1']=True
    observation=np.asarray(config['observe_joint_deg'])
    endpoint_targets=[]
    original_go=release.common.Controller.go
    def final_endpoint(arm,target,**kw):
        endpoint_targets.append(np.asarray(target).copy())
        return original_go(arm,target,**kw)
    monkeypatch.setattr(release.common.Controller,'go',final_endpoint)
    arm.capture=lambda:pytest.fail('transfer observation must not capture an image')
    monkeypatch.setattr(release.common,'robot_collision',
                        lambda *a,**kw:pytest.fail('transfer geometry check added'))
    monkeypatch.setattr(release,'check_transfer_pose',
                        lambda *a,**kw:pytest.fail('transfer geometry check added'))
    if entry=='pick':
        saved=release.fixed_placement(config)
        result=release.bottle.transfer_behind_and_release(
            arm,clock.q.copy(),clock.q.copy(),61.4,{},config,saved)
    else:result=release.fixed_transfer_and_release(arm,61.4,config)
    assert clock.opened and result['homing']['status']=='zero_reached'
    assert [e for e in clock.events if e in ('arrived','open')]==['arrived','open','arrived']
    assert len(clock.modes)==2
    assert clock.modes==[(1,1,transfer_speed,0),(1,1,release.configured_home_speed(config),0)]
    assert clock.commands.count(np.rint(target*1000).astype(int).tolist())==1
    assert clock.commands.count([0]*6)==1
    np.testing.assert_allclose(endpoint_targets,[target,np.zeros(6)])
    route=json.loads((tmp_path/'transfer_plan.json').read_text())
    assert [node['name'] for node in route['waypoints']]==[
        'observation_transition','image_1','image_2_release']
    assert [node['speed_percent'] for node in route['waypoints']]==[transfer_speed]*3
    assert route['waypoints'][0]['joint_deg']==observation.tolist()
    assert observation.tolist()!=config['bottle_active_perception']['observation_joint_deg']
    assert not route['waypoints'][0]['position_accuracy_checked']
    assert not route['waypoints'][0]['visual_check_required']
    for name in ('bottle_transfer','bottle_home'):
        trajectory=json.loads((tmp_path/(name+'_trajectory.json')).read_text())
        assert trajectory['profile']=='c2_six_joint_route'
        expected=([observation,intermediate,target] if name=='bottle_transfer'
                  else [intermediate,np.zeros(6)])
        np.testing.assert_allclose(trajectory['waypoints_deg'][1:],expected)
        assert not trajectory['intermediate_settling_required']
        if name=='bottle_transfer':
            assert max(max(row) for row in trajectory['maximum_velocity_deg_s'])<=2*transfer_speed+1e-6
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


def test_observation_transition_accepts_loose_pose_and_adds_no_arrival_check(monkeypatch,tmp_path):
    arm,clock,_,config,target,intermediate,old_motion,old_pose=virtual_cycle(
        monkeypatch,tmp_path,fixed=True)
    config['bottle_transfer']['via_observation_before_path1']=True
    observation=np.asarray(config['observe_joint_deg'])
    original_command=arm.robot.JointCtrl
    def command(*values):
        original_command(*values)
        if np.array_equal(values,np.rint(observation*1000).astype(int)):
            clock.goal[0]+=4.  # Transit does not require the former 0.3-degree acceptance.
    arm.robot.JointCtrl=command
    arm.capture=lambda:pytest.fail('transfer observation must not capture an image')
    checks=[]
    original_check=release.TransferGripMonitor.check
    def check(monitor,q,phase):
        checks.append(phase)
        return original_check(monitor,q,phase)
    monkeypatch.setattr(release.TransferGripMonitor,'check',check)
    result=release.fixed_transfer_and_release(arm,61.4,config)
    assert clock.commands==[
        np.rint(observation*1000).astype(int).tolist(),
        np.rint(intermediate*1000).astype(int).tolist(),
        np.rint(target*1000).astype(int).tolist(),
        np.rint(intermediate*1000).astype(int).tolist(),[0]*6]
    assert clock.modes==[(1,1,18,0)]*3+[(1,1,release.configured_home_speed(config),0)]*2
    assert checks==['image_1','image_2_release']
    rows=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert any(not row['position_accuracy_checked'] and abs(row['error_mdeg'][0])==4000
               for row in rows)
    assert clock.opened and result['homing']['status']=='zero_reached'
    assert arm.endpoint_position_check is True
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose


def test_continuous_fixed_transfer_fault_cannot_release_or_home(monkeypatch,tmp_path):
    arm,clock,_,config,_,_,old_motion,old_pose=virtual_cycle(monkeypatch,tmp_path,fixed=True)
    arm.smooth_motion_transitions=True
    grip=arm.grip
    def faulty():
        sample=grip()
        if len(clock.commands)>10:sample['enabled']=False
        return sample
    arm.grip=faulty
    with pytest.raises(RuntimeError,match='夹持反馈无效'):
        release.fixed_transfer_and_release(arm,61.4,config)
    assert not clock.opened and [0]*6 not in clock.commands
    assert arm.motion_guard is old_motion and arm.pose_guard is old_pose
