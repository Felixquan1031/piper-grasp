"""Exercise the actual bag controllers on virtual CAN, without hardware."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from test_bag_latest_sync import virtual_arm, approach_plan, bag, optimized
import common
import motion_transitions as motion
from bag_return_path import RecordedReturnRoute


def enable_smooth(arm):
    arm.config['smooth_motion_transitions']=True
    arm.smooth_motion_transitions=True
    return optimized.configure(arm.config,optimized.parser().parse_args([]))


def endpoints(monkeypatch):
    targets=[]
    original=common.Controller.go
    def go(arm,target,**kwargs):
        targets.append(np.asarray(target).copy())
        return original(arm,target,**kwargs)
    monkeypatch.setattr(common.Controller,'go',go)
    return targets


@pytest.mark.parametrize('shift_deg',[0.,.4])
def test_gpu_approach_has_one_final_stop_and_certifies_both_contact_phases(monkeypatch,tmp_path,shift_deg):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    config=enable_smooth(arm)
    source_joints=clock.q.copy()
    plan=approach_plan(source_joints)
    clock.q[0]+=shift_deg
    checked=[];events=[];modes=[]
    arm.event=lambda phase,*args,**kw:events.append((phase,clock.t,kw))
    arm.robot.MotionCtrl_2=lambda *args:modes.append(args)
    final_targets=endpoints(monkeypatch)
    class Scene(optimized.GpuBagScene):
        def __init__(self):pass
        def validate(self,points,opening,**kwargs):
            assert not clock.commands,'geometry must finish before the first command'
            checked.append((np.asarray(points),kwargs['contact']))
        def check(self,q,*args,**kwargs):
            np.testing.assert_allclose(q,plan['grasp_deg'],atol=.001)
            assert kwargs['contact']
    optimized.execute_gpu(arm,{},None,{'source_joint_deg':source_joints.tolist()},plan,config,
        None,'approach',SimpleNamespace(scene=lambda *args:Scene()))
    np.testing.assert_allclose(final_targets,[plan['grasp_deg']])
    assert {contact for _,contact in checked}=={False,True}
    assert modes==[(1,1,18,0)]
    arrivals=[event for event in events if event[0]=='arrived']
    assert len(arrivals)==1 and not arrivals[0][2]['settling_required']
    passage=next(event for event in events if event[2].get('continuous_passage') is True)
    times=[row[1] for row in clock.commands if row[0]=='joint' and abs(row[1]-passage[1])<.2]
    assert len(times)>5 and max(np.diff(times))<.041
    report=json.loads((tmp_path/'bag_approach_trajectory.json').read_text())
    assert not report['intermediate_settling_required']
    assert report['clock_policy']=='shared_six_axis_feedback_progress'
    assert report['waypoints_deg'][0][0]==pytest.approx(source_joints[0]+shift_deg)
    assert np.max(report['maximum_velocity_deg_s'])<=18.+1e-6
    assert np.max(report['maximum_acceleration_deg_s2'])<=motion.MAX_ACCELERATION_DEG_S2+1e-6
    assert np.max(report['maximum_jerk_deg_s3'])<=motion.MAX_JERK_DEG_S3+1e-6
    assert arm.approach_opening_task is None and arm.speed==18


def test_fast_timeopt_clocks_retime_the_continuous_approach(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    config=enable_smooth(arm)
    plan=approach_plan(clock.q.copy())
    plan.update(timeopt_enabled=True,
                pregrasp_trajectory_time_s=[0.,.3,.7],
                grasp_trajectory_time_s=[0.,.4])
    class Scene(optimized.GpuBagScene):
        def __init__(self):pass
        def validate(self,*args,**kwargs):pass
        def check(self,*args,**kwargs):pass
    optimized.execute_gpu(arm,{},None,{'source_joint_deg':clock.q.tolist()},plan,config,
        None,'approach',SimpleNamespace(scene=lambda *args:Scene()))
    timing=json.loads((tmp_path/'approach_motion.json').read_text())
    route=json.loads((tmp_path/'bag_approach_trajectory.json').read_text())
    assert timing['timing_policy']=='curobo_fast_timeopt'
    assert timing['timeopt_trajectory_s']==pytest.approx(1.1)
    assert timing['timeopt_execution_scale']>=1.
    assert route['duration_s']==pytest.approx(timing['planned_trajectory_s'])


@pytest.mark.parametrize('fault',['collision','worker'])
def test_curve_validation_fault_sends_no_gripper_or_joint_command(monkeypatch,tmp_path,fault):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    config=enable_smooth(arm);plan=approach_plan(clock.q.copy());calls=[]
    class Scene(optimized.GpuBagScene):
        def __init__(self):pass
        def validate(self,points,*args,**kwargs):
            calls.append(1)
            error=RuntimeError(fault)
            if fault=='collision':error.collision_joint_deg=np.asarray(points[0]).tolist()
            raise error
    with pytest.raises(RuntimeError,match=fault):
        optimized.execute_gpu(arm,{},None,{'source_joint_deg':clock.q.tolist()},plan,config,
            None,'approach',SimpleNamespace(scene=lambda *args:Scene()))
    assert not clock.commands and arm.approach_opening_task is None
    if fault=='worker':assert len(calls)==1  # Worker failures are never geometry fallbacks.


@pytest.mark.parametrize('j5_deg',[0.,.652])
def test_observation_reuses_stream_feedback_without_reissuing_the_target(monkeypatch,tmp_path,j5_deg):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    enable_smooth(arm);clock.q=np.zeros(6)
    clock.q[4]=j5_deg
    final_targets=endpoints(monkeypatch)
    target=bag.configured_observation(arm.config)
    arm.go_observation(target)
    commands=[row[2] for row in clock.commands if row[0]=='joint']
    expected=tuple(np.rint(target*1000).astype(int))
    assert commands.count(expected)==1
    np.testing.assert_allclose(final_targets,[target])
    report=json.loads((tmp_path/'bag_observation_trajectory.json').read_text())
    assert report['waypoints_deg'][0][4]==pytest.approx(j5_deg)
    assert report['duration_s']==pytest.approx(2.03,abs=.02)
    arrivals=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert arrivals[-1]['settling_required'] is False
    assert arm.endpoint_settle_check is True
    assert clock.t<2.3
    assert arm.speed==18


def cycle(monkeypatch,tmp_path,*,fault=None):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    config=enable_smooth(arm)
    clock.opened=False;clock.closed=False;clock.holds=[];clock.modes=[]
    arm.grip=lambda:dict(opening_mm=-.6 if clock.closed else 85.4 if clock.opened else .7,
                        effort_nm=.02 if clock.opened else .1,enabled=True,
                        timestamp_s=100.+clock.t,status_code=64)
    def gripper(target,effort,*args):
        clock.holds.append((clock.t,target,effort,clock.q.copy()))
    arm.robot.GripperCtrl=gripper
    arm.robot.MotionCtrl_2=lambda *args:clock.modes.append(args)
    path1,path2=bag.configured_waypoints(config)
    def opening(target,**kwargs):
        np.testing.assert_allclose(clock.q,path2,atol=.001)
        clock.opened=True
        return target
    arm.open_empty=opening
    def close(arm,config,*,home_verified=False):
        assert home_verified
        np.testing.assert_allclose(clock.q,np.zeros(6),atol=.001)
        clock.closed=True
        return {'settled_feedback_mm':-.6}
    monkeypatch.setattr('bottle_resume_release.close_empty_at_home',close)
    monkeypatch.setattr(bag,'publish',lambda *args,**kwargs:None)
    final_targets=endpoints(monkeypatch)
    original_wait=arm.wait
    def wait(dt):
        original_wait(dt)
        if fault=='forward_stop' and clock.t>.25:arm.stopped.set()
        if fault=='return_can' and clock.opened:clock.failure='CAN'
    arm.wait=wait
    class LiftScene:
        def swept(self,**kwargs):return self
        def validate(self,points,opening,**kwargs):
            assert not clock.commands and not clock.holds
            assert opening==0. and kwargs=={'attached':True,'contact':True}
    lift=clock.q+[0.,4.,-3.,0.,0.,0.]
    return arm,clock,config,path1,path2,lift,LiftScene(),final_targets


def test_lift_transfer_and_recorded_return_home_have_only_release_and_zero_stops(monkeypatch,tmp_path):
    arm,clock,config,path1,path2,lift,scene,final_targets=cycle(monkeypatch,tmp_path)
    result=bag.finish_fixed_waypoints(arm,.7,config,{},lift_target=lift,lift_scene=scene)
    np.testing.assert_allclose(final_targets,[path2,np.zeros(6)])
    assert clock.opened and clock.closed
    assert len(clock.holds)==1 and clock.holds[0][1:3]==(0,250)
    np.testing.assert_allclose(clock.holds[0][3],lift,atol=.5)
    assert clock.modes==[(1,1,18,0),(1,1,36,0)]
    assert result['placement_return']['continuous_home_transition']
    trace=json.loads((tmp_path/'placement_outbound_path.json').read_text())
    plan=json.loads((tmp_path/'placement_return_plan.json').read_text())
    assert len(trace['samples'])>10
    assert plan['joint_path_deg']==[sample['joint_deg'] for sample in reversed(trace['samples'])]
    route=json.loads((tmp_path/'bag_transfer_trajectory.json').read_text())
    np.testing.assert_allclose(route['waypoints_deg'][1:],[lift,path1,path2])
    assert not route['intermediate_settling_required']
    returned=json.loads((tmp_path/'bag_return_home_trajectory.json').read_text())
    assert returned['path1_blend_checked'] and returned['path1_overlap_s'] > 0.
    assert not returned['intermediate_settling_required']
    assert plan['clearance_joint_path_deg'][0]==plan['joint_path_deg'][0]
    assert result['home']['status']=='zero_reached'
    arrivals=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert all(row['position_accuracy_checked'] and not row['settling_required'] for row in arrivals)


def test_fast_timeopt_lift_path_reaches_transfer_without_intermediate_stop(monkeypatch,tmp_path):
    arm,clock,config,path1,path2,lift,scene,final_targets=cycle(monkeypatch,tmp_path)
    middle=(clock.q+lift)/2
    middle[3]=1.
    bag.finish_fixed_waypoints(arm,.7,config,{},lift_target=lift,lift_scene=scene,
        lift_path=[clock.q.tolist(),middle.tolist(),lift.tolist()],
        lift_time_s=[0.,.5,1.])
    route=json.loads((tmp_path/'bag_transfer_trajectory.json').read_text())
    transfer=json.loads((tmp_path/'transfer_plan.json').read_text())
    np.testing.assert_allclose(route['waypoints_deg'][1:3],[middle,lift])
    assert transfer['lift_timeopt_duration_s']==1.
    assert transfer['lift_execution_duration_s']>=1.
    np.testing.assert_allclose(final_targets,[path2,np.zeros(6)])


def test_path1_feedback_error_never_blocks_outbound_or_return_passage(monkeypatch,tmp_path):
    arm,clock,config,path1,path2,lift,scene,final_targets=cycle(monkeypatch,tmp_path)
    original=arm.robot.JointCtrl
    def command(*values):
        original(*values)
        target=np.asarray(values)/1000
        # Inject a two-degree encoder deviation near path1 in both directions.
        # The release and zero endpoints continue to receive exact feedback.
        if np.max(abs(target[1:]-path1[1:]))<.4:
            clock.q[0]+=2.
    arm.robot.JointCtrl=command
    result=bag.finish_fixed_waypoints(arm,.7,config,{},lift_target=lift,lift_scene=scene)
    np.testing.assert_allclose(final_targets,[path2,np.zeros(6)])
    trace=json.loads((tmp_path/'placement_outbound_path.json').read_text())
    assert np.max(abs(np.asarray(trace['samples'][0]['joint_deg'])-path1))>1.
    returned=result['placement_return']
    assert not returned['position_accuracy_checked']
    assert np.max(abs(np.asarray(returned['actual_deg'])-returned['target_deg']))>1.
    for name in ('bag_transfer', 'bag_return_home'):
        report=json.loads((tmp_path/(name+'_trajectory.json')).read_text())
        assert report['clock_policy']=='shared_six_axis_feedback_progress'
        assert report['maximum_joint_feedback_error_deg']>1.5
        assert report['tracking_hold_ticks']==0
    assert clock.opened and clock.closed and result['home']['status']=='zero_reached'


def test_main_close_completion_enters_the_combined_lift_transfer_route(monkeypatch,tmp_path):
    arm,clock,config,path1,path2,lift,scene,final_targets=cycle(monkeypatch,tmp_path)
    reported_warnings = []
    original_event = arm.event
    def event(phase, message, **fields):
        if phase == 'task_warnings':
            assert clock.opened and clock.closed
            np.testing.assert_allclose(clock.q, np.zeros(6), atol=.001)
            reported_warnings.extend(fields['warnings'])
        original_event(phase, message, **fields)
    arm.event = event
    calibrated_release=path2+[3.,-1.,0.,0.,0.,0.]
    above=path1.copy();above[0]=calibrated_release[0]
    # Mimic the scheduler installing this order's target at the wait boundary.
    finish=bag.finish_fixed_waypoints
    def after_recipient_arrives(arm,width,config,*args,**kwargs):
        config['placement']={**config['placement'],'release_joint_deg':calibrated_release.tolist()}
        return finish(arm,width,config,*args,**kwargs)
    monkeypatch.setattr(bag,'finish_fixed_waypoints',after_recipient_arrives)
    def plan(start,prefix,lift_clock,first,release,c,geometry,grasp,cancel,*,lift_scene):
        assert not clock.commands and not clock.holds
        assert lift_scene is scene
        assert geometry['grasp_j1_deg']==clock.q[0]
        np.testing.assert_allclose(release,calibrated_release)
        targets=[*prefix,first,above,release]
        route=motion.prepare_route(start,targets,36.)
        def check(actual, *args, **kwargs):
            np.testing.assert_allclose(actual,calibrated_release,atol=.001)
        return route,[18]*len(targets),SimpleNamespace(check=check),{
            'above_release_index':len(prefix)+1,'camera_handle_warning_samples':2,
            'camera_handle_overlap_warning_samples':3}
    monkeypatch.setattr('bag_release_entry.plan_release_entry',plan)
    def opening(target,**kwargs):
        np.testing.assert_allclose(clock.q,calibrated_release,atol=.001)
        clock.opened=True
        return target
    arm.open_empty=opening
    q=clock.q.copy()
    result=bag.finish_after_close(arm,{},None,{}, {'lift_deg':[lift.tolist()]},config,
                                  None,q,.7,scene)
    np.testing.assert_allclose(final_targets,[calibrated_release,np.zeros(6)])
    assert result['lift']['status']=='lift_position_check_skipped'
    assert result['post_lift_geometry_checked']
    assert result['sequence'][2:5]==['image_1','above_release','image_2']
    assert reported_warnings == result['warnings']
    assert {item['code']:item['sample_count'] for item in reported_warnings} == {
        'CAMERA_HANDLE_CLEARANCE':2,'CAMERA_HANDLE_OVERLAP':3}
    assert json.loads((tmp_path/'result.json').read_text())['warnings'] == reported_warnings
    sent=json.loads((tmp_path/'bag_transfer_trajectory.json').read_text())
    np.testing.assert_allclose(sent['waypoints_deg'][1:],[lift,path1,above,calibrated_release])
    outbound=json.loads((tmp_path/'placement_outbound_path.json').read_text())
    returning=json.loads((tmp_path/'placement_return_plan.json').read_text())
    assert returning['joint_path_deg']==[sample['joint_deg'] for sample in reversed(outbound['samples'])]
    assert min(np.max(abs(np.asarray(returning['joint_path_deg'])-above),axis=1))<.5
    assert clock.opened and clock.closed


def test_deferred_bag_enters_wait_only_after_lift_endpoint(monkeypatch,tmp_path):
    from scheduler_runner_as2w_20261019 import deferred_grasp

    arm,clock,config,_,_,_,scene,final_targets=cycle(monkeypatch,tmp_path)
    q=clock.q.copy()
    lifted=bag.model_pose(q,bag.guard.CAL['robot_model']).copy()
    lifted[2,3]+=config['lift_m']
    lift=bag.solve_ik(lifted,q,bag.guard.CAL)

    def wait(controller,width,settings,control,*,phase):
        assert controller is arm and width==.7 and settings is config
        assert phase=='waiting_for_placement'
        np.testing.assert_allclose(final_targets,[lift],atol=.001)
        np.testing.assert_allclose(clock.q,lift,atol=.001)
        assert len(clock.holds)==1 and clock.holds[0][2]==250
        evidence=json.loads((tmp_path/'lift_check.json').read_text())
        assert evidence['position_verified']
        assert evidence['position_feedback_source']=='fresh_joint_feedback'
        assert evidence['measured_tcp_lift_m']==pytest.approx(.04,abs=.001)
        arrivals=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
        assert arrivals[-1]['position_accuracy_checked'] and not arrivals[-1]['settling_required']
        raise bag.StopRequested('stop while waiting')

    monkeypatch.setattr(deferred_grasp,'wait_for_recipient',wait)
    monkeypatch.setattr(bag,'finish_fixed_waypoints',bag.finish_fixed_waypoints)
    deferred_grasp.install_boundary('grasp_bag',bag,tmp_path/'recipient.json')
    with pytest.raises(bag.StopRequested,match='stop while waiting'):
        bag.finish_after_close(arm,{},None,{}, {'lift_deg':[lift.tolist()]},config,None,q,.7,scene)
    assert not (tmp_path/'transfer_plan.json').exists() and not clock.opened


def test_blocked_release_entry_does_not_start_lift_transfer_or_release(monkeypatch,tmp_path):
    arm,clock,config,_,_,lift,scene,_=cycle(monkeypatch,tmp_path)
    def blocked(*args,**kwargs):
        raise RuntimeError('带袋转运受阻')
    monkeypatch.setattr('bag_release_entry.plan_release_entry',blocked)
    with pytest.raises(RuntimeError,match='带袋转运受阻'):
        bag.finish_after_close(arm,{},None,{}, {'lift_deg':[lift.tolist()]},config,
                               None,clock.q.copy(),.7,scene)
    assert not clock.commands and not clock.holds and not clock.opened
    assert json.loads((tmp_path/'transfer_plan.json').read_text())['status']=='blocked'


def test_enabled_visual_lift_proof_keeps_its_own_stop(monkeypatch,tmp_path):
    arm,clock,config,_,_,lift,scene,_=cycle(monkeypatch,tmp_path)
    config['visual_lift_verification']=True
    phases=[]
    monkeypatch.setattr(bag,'move_checked',lambda *args,**kwargs:phases.append('lift'))
    def verify(*args,**kwargs):
        phases.append('visual_proof')
        return {'status':'bag_lift_observed'}
    monkeypatch.setattr(bag,'verify_lift',verify)
    def finish(*args,attachment,lift_scene):
        assert attachment[0]['grasp_j1_deg']==clock.q[0]
        assert lift_scene is scene
        phases.append('transfer')
    monkeypatch.setattr(bag,'finish_fixed_waypoints',finish)
    bag.finish_after_close(arm,{},None,{}, {'lift_deg':[lift.tolist()]},config,
                           None,clock.q.copy(),.7,scene)
    assert phases==['lift','visual_proof','transfer']


@pytest.mark.parametrize('fault',['forward_stop','return_can'])
def test_continuous_cycle_fault_never_starts_the_following_action(monkeypatch,tmp_path,fault):
    arm,clock,config,_,_,lift,scene,final_targets=cycle(monkeypatch,tmp_path,fault=fault)
    with pytest.raises((RuntimeError,ValueError)):
        bag.finish_fixed_waypoints(arm,.7,config,{},lift_target=lift,lift_scene=scene)
    assert not clock.closed and not (tmp_path/'home_result.json').exists()
    assert not (tmp_path/'result.json').exists()
    if fault=='forward_stop':assert not clock.opened and not final_targets
    else:assert clock.opened and len(final_targets)==1
    assert arm.speed==18 and arm.joint_feedback_observer is None


def test_return_keeps_the_measured_bend_and_has_no_dwell_at_path1():
    path=np.asarray([[35.,60.,-90.,2.,15.,3.],
                     [24.,55.,-85.,6.,18.,2.],
                     [20.,30.,-70.,1.,15.,0.]])
    route=RecordedReturnRoute(path,[27.,72.])
    for t in np.linspace(0,route.times[1],300):
        point=route.at(t)
        delta=np.diff(path,axis=0)
        u=np.clip(np.sum((point-path[:-1])*delta,axis=1)/np.sum(delta*delta,axis=1),0,1)
        distance=np.min(np.max(abs(point-(path[:-1]+u[:,None]*delta)),axis=1))
        assert distance<1e-8
    boundary=route.times[1]
    np.testing.assert_allclose(route.at(boundary),path[-1],atol=1e-9)
    for t in (boundary-.01,boundary+.01):
        assert np.max(abs(route.at(t)-path[-1]))>0.
        assert np.max(abs(route.at(t)-path[-1]))<.001
