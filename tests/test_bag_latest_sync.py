"""Bag startup/opening synchronization, with simulated CAN and cameras only."""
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
import bag_pick as bag
import bag_graspgenx_pick as optimized
import bottle_controller
import grasp_engine


def virtual_arm(monkeypatch,tmp_path,*,opening_seconds=.7):
    clock=SimpleNamespace(t=0.,q=np.array([0.,10.,-50.,0.,20.,0.]),
                          jaw_start=None,jaw_target=None,commands=[],failure=None)
    monkeypatch.setattr(optimized.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(optimized.time,'time',lambda:100.+clock.t)
    config={**bag.load_config(bag.CONFIG),'smooth_motion_transitions':False}
    arm=optimized.OptimizedBagController(bottle_controller.common.NoCamera(),
        threading.Event(),tmp_path,18,config=config)
    def grip():
        if clock.failure=='gripper_fault':raise RuntimeError('夹爪驱动故障')
        if clock.failure=='stale_gripper':raise RuntimeError('夹爪反馈未更新或已过期')
        progress=0. if clock.jaw_start is None else min(1.,(clock.t-clock.jaw_start)/opening_seconds)
        opening=-.6 if clock.jaw_target is None else -.6+progress*(clock.jaw_target-.7+.6)
        return {'opening_mm':opening,'effort_nm':.1,'enabled':clock.failure!='disabled',
                'timestamp_s':100.+clock.t,'status_code':64}
    def gripper(target,effort,*args):
        clock.commands.append(('gripper',clock.t,target,effort))
        if clock.jaw_start is None:clock.jaw_start=clock.t
        clock.jaw_target=target/1000
    def joint(*values):
        clock.commands.append(('joint',clock.t,values))
        clock.q=np.asarray(values)/1000
    def health(state):
        if clock.failure=='CAN':raise ValueError('CAN feedback failure')
    arm.robot=SimpleNamespace(GripperCtrl=gripper,JointCtrl=joint,MotionCtrl_2=lambda *a:None)
    arm.grip=grip
    arm.wait=lambda dt:(arm.cancel_check(),setattr(clock,'t',clock.t+dt))
    arm.event=lambda *a,**kw:None
    monkeypatch.setattr(grasp_engine,'read_state',lambda robot:{
        'joints_mdeg':np.rint(clock.q*1000).astype(int).tolist(),
        'timestamps':[100.+clock.t]*3,'move_mode':1})
    monkeypatch.setattr(grasp_engine,'check_state',health)
    return arm,clock


def test_opening_and_joint_motion_share_clock_at_original_bag_effort(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    arm.start_approach_opening(arm.config)
    bottle_controller.stream_bottle_fixed_time(arm,clock.q+[2.,20.,-20.,0.,-20.,1.])
    ended=clock.t
    arm.cancel_approach_opening()
    joints=[row for row in clock.commands if row[0]=='joint']
    gripper=[row for row in clock.commands if row[0]=='gripper']
    assert any(joints[0][1]<row[1]<joints[-1][1] for row in gripper)
    assert all(row[2:]==(85400,150) for row in gripper)
    rows=[json.loads(line) for line in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    assert joints[-1][1]-joints[0][1]==pytest.approx(rows[-1]['duration_s'])
    assert all(not row['tracking_hold'] for row in rows)
    assert clock.t==ended and arm.approach_opening_task is None
    report=json.loads((tmp_path/'parallel_opening.json').read_text())
    assert report['status']=='opened_during_approach'
    assert not report['wait_for_opening_feedback'] and report['wait_before_grasp_s']==0.


def test_short_path_does_not_restore_deleted_opening_arrival_wait(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path,opening_seconds=8.)
    arm.start_approach_opening(arm.config)
    bottle_controller.stream_bottle_fixed_time(arm,clock.q+[0.,1.,-1.,0.,-1.,0.])
    before=clock.t
    assert arm.approach_opening_task.completed_at is None
    arm.cancel_approach_opening()
    assert clock.t==before
    report=json.loads((tmp_path/'parallel_opening.json').read_text())
    assert report['status']=='opening_wait_disabled' and report['wait_before_grasp_s']==0.


@pytest.mark.parametrize('failure',['CAN','gripper_fault','stale_gripper','disabled','stop'])
def test_motion_failure_leaves_no_open_command_writer(monkeypatch,tmp_path,failure):
    arm,clock=virtual_arm(monkeypatch,tmp_path,opening_seconds=5.)
    arm.start_approach_opening(arm.config)
    original_wait=arm.wait
    def wait(dt):
        original_wait(dt)
        if clock.t>.2:
            if failure=='stop':arm.stopped.set()
            else:clock.failure=failure
    arm.wait=wait
    try:
        with pytest.raises((RuntimeError,ValueError)):
            bottle_controller.stream_bottle_fixed_time(arm,clock.q+[0.,20.,-20.,0.,-20.,0.])
    finally:
        arm.cancel_approach_opening()
    count=len(clock.commands)
    clock.failure=None;arm.stopped.clear();clock.t+=1.
    arm.state()
    assert len(clock.commands)==count and arm.approach_opening_task is None


def test_close_cannot_be_followed_by_an_old_open_target(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path,opening_seconds=8.)
    arm.start_approach_opening(arm.config)
    arm.cancel_approach_opening()
    arm.robot.GripperCtrl(700,150,1,0)
    count=len(clock.commands)
    for _ in range(10):
        clock.t+=.1;arm.state()
    assert len(clock.commands)==count
    assert clock.commands[-1][2:]==(700,150)


def approach_plan(start):
    pre=start+[35.,75.,-70.,0.,20.,1.]
    grasp=pre+[0.,5.,-5.,0.,-5.,0.]
    return {'T_base_grasp_flange':np.eye(4).tolist(),
            'pregrasp_deg':pre.tolist(),'grasp_deg':grasp.tolist(),
            'pregrasp_trajectory_deg':[start.tolist(),
                (start+[0.,40.,-20.,3.,15.,0.]).tolist(),pre.tolist()],
            'grasp_trajectory_deg':[pre.tolist(),grasp.tolist()]}


def test_seven_second_approach_preserves_paths_with_position_only_grasp_arrival(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    plan=approach_plan(clock.q.copy())
    config=optimized.configure(arm.config,optimized.parser().parse_args([]))
    modes=[];checked=[]
    arm.robot.MotionCtrl_2=lambda *args:modes.append(args)
    class Scene(optimized.GpuBagScene):
        def __init__(self):pass
        def validate(self,*args,**kw):clock.t+=.02
        def check(self,q,*args,**kw):
            checked.append(np.asarray(q).copy());clock.t+=.01
    worker=SimpleNamespace(scene=lambda *args:Scene())
    optimized.execute_gpu(arm,{},None,{'source_joint_deg':clock.q.tolist()},
                          plan,config,None,'approach',worker)
    report=json.loads((tmp_path/'approach_motion.json').read_text())
    assert report['status']=='arrived'
    assert report['target_elapsed_s']==7.
    assert report['planned_trajectory_s']==pytest.approx(6.)
    assert report['elapsed_s']==pytest.approx(6.55,abs=.15)
    rows=[json.loads(line) for line in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    arrivals=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    for name in ('pregrasp','grasp'):
        segment=report['segments'][name]
        assert segment['duration_s']/segment['previous_duration_s']==pytest.approx(
            report['trajectory_time_scale_from_previous'])
        target=np.rint(np.asarray(plan[name+'_deg'])*1000).astype(int).tolist()
        assert {row['settling_required'] for row in arrivals if row['target_mdeg']==target}=={name=='pregrasp'}
        commands=np.asarray([row['command_mdeg'] for row in rows if row['final_target_mdeg']==target])/1000
        # Retiming must retain every detour edge, including all six joint coordinates.
        path=np.asarray(plan[name+'_trajectory_deg'])
        edges=path[1:]-path[:-1]
        fractions=np.clip(np.sum((commands[:,None]-path[:-1])*edges,axis=2)/
                          np.sum(edges*edges,axis=1),0.,1.)
        nearest=path[:-1]+fractions[:,:,None]*edges
        assert np.max(np.min(np.linalg.norm(commands[:,None]-nearest,axis=2),axis=1))<.002
        np.testing.assert_allclose(commands[-1],plan[name+'_deg'],atol=.001)
    np.testing.assert_allclose(checked[-1],plan['grasp_deg'],atol=.001)
    assert modes and all(args[2]==18 for args in modes)
    assert arm.speed==18 and arm.approach_opening_task is None
    assert all(row[3]==150 for row in clock.commands if row[0]=='gripper')


def test_approach_budget_can_restore_legacy_timing_and_never_lengthens_a_short_path():
    config=optimized.configure(bag.load_config(bag.CONFIG),optimized.parser().parse_args([]))
    config['smooth_motion_transitions']=False
    start=np.array([0.,10.,-50.,0.,20.,0.]);plan=approach_plan(start)
    legacy=optimized.approach_timing(plan,{**config,'bag_approach_duration_s':0.})
    assert legacy['timing_policy']=='legacy'
    assert legacy['trajectory_time_scale_from_previous']==1.
    slow=optimized.approach_timing(plan,{**config,'bag_approach_speed_factor':.6})
    assert slow['planned_trajectory_s']==pytest.approx(10.)
    short=approach_plan(start)
    for name in ('pregrasp','grasp'):
        short[name+'_trajectory_deg']=np.linspace(start,start+[0.,1.,-1.,0.,0.,0.],2)
    report=optimized.approach_timing(short,config)
    assert report['trajectory_time_scale_from_previous']==1.
    assert report['planned_trajectory_s']==pytest.approx(2.4)


@pytest.mark.parametrize('failure',['CAN','stop'])
def test_compressed_approach_fault_restores_speed_guards_and_cancels_opening(monkeypatch,tmp_path,failure):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    config=optimized.configure(arm.config,optimized.parser().parse_args([]))
    plan=approach_plan(clock.q.copy());start=clock.q.copy()
    pose_guard=arm.pose_guard=lambda q:None
    motion_guard=arm.motion_guard=lambda q:None
    class Scene(optimized.GpuBagScene):
        def __init__(self):pass
        def validate(self,*args,**kw):pass
        def check(self,*args,**kw):pass
    original_wait=arm.wait
    def wait(dt):
        original_wait(dt)
        if clock.t>.2:
            if failure=='stop':arm.stopped.set()
            else:clock.failure=failure
    arm.wait=wait
    with pytest.raises((ValueError,RuntimeError),match='CAN|已停止'):
        optimized.execute_gpu(arm,{},None,{'source_joint_deg':start.tolist()},
            plan,config,None,'approach',SimpleNamespace(scene=lambda *args:Scene()))
    assert arm.speed==18 and arm.pose_guard is pose_guard and arm.motion_guard is motion_guard
    assert arm.approach_opening_task is None and not arm.endpoint_motion_active
    report=json.loads((tmp_path/'approach_motion.json').read_text())
    assert report['status']=='failed' and report['elapsed_s']<7.
    assert not (tmp_path/'contact.json').exists()


@pytest.mark.parametrize('invalid',[0.,-1.,float('nan'),float('inf'),True])
def test_explicit_stream_duration_rejected_before_any_hardware_access(invalid):
    arm=SimpleNamespace(speed=18,state=lambda **kw:pytest.fail('unexpected feedback read'))
    with pytest.raises(ValueError,match='指定时长'):
        bottle_controller.stream_bottle_fixed_time(arm,[0.,10.,-50.,0.,20.,0.],duration_s=invalid)


@pytest.mark.parametrize('duration',[1.2,8.786245664192839])
def test_stream_reaches_nonzero_absolute_deadline_without_rounding_spin(monkeypatch,tmp_path,duration):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    clock.t=.02;target=clock.q+[0.,10.,-10.,0.,-5.,0.]
    original_state=arm.state;calls=0
    def state(**kw):
        nonlocal calls
        calls+=1
        assert calls<500, 'stream stalled at final wall-clock deadline'
        return original_state(**kw)
    arm.state=state
    bottle_controller.stream_bottle_fixed_time(arm,target,duration_s=duration)
    assert clock.t==pytest.approx(.02+duration)
    np.testing.assert_allclose(clock.q,target,atol=.001)
    rows=[json.loads(line) for line in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    assert rows[-1]['path_time_s']==duration


def test_fixed_observation_initial_pose_uses_only_fresh_joint_feedback(tmp_path):
    class Arm:
        def require_fresh_feedback_after_pause(self):return {'joints_mdeg':[0]*6}
        def capture(self):pytest.fail('must not capture RGB-D before observation move')
        def event(self,*a,**kw):pass
    frame,q=optimized.initial_observation_state(Arm(),tmp_path,bag.load_config(bag.CONFIG),
                                               execute=True,auto_observe=True)
    assert frame is None and np.array_equal(q,np.zeros(6))
    assert json.loads((tmp_path/'initial_state.json').read_text())['initial_rgbd_capture_skipped']


def test_observation_two_second_profile_preserves_path_and_restores_pickup_speed(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    clock.q=np.zeros(6)
    target=bag.configured_observation(arm.config)
    modes=[]
    arm.robot.MotionCtrl_2=lambda *args:modes.append(args)
    arm.go_observation(target)
    rows=[json.loads(line) for line in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    assert all(row['duration_s']==2. for row in rows)
    assert all(row['intermediate_tracking_guard'] for row in rows)
    assert all(row['tracking_pause_deg']==2. and row['tracking_resume_deg']==1. for row in rows)
    commands=np.array([row['command_mdeg'] for row in rows])/1000
    progress=commands@target/(target@target)
    assert np.max(abs(commands-progress[:,None]*target))<.001
    np.testing.assert_allclose(commands[-1],target)
    report=json.loads((tmp_path/'observation_motion.json').read_text())
    assert report['status']=='arrived'
    assert report['stream_elapsed_s']==pytest.approx(2.,abs=.05)
    assert report['elapsed_s']-report['stream_elapsed_s']>=.4
    assert report['controller_speed_percent']==63
    assert all(mode[2]==63 for mode in modes[:-1])
    assert modes[-1][2]==18
    assert arm.speed==18 and arm.active_segment is None and not arm.endpoint_motion_active
    # Later pickup commands use the original 18% limit.
    arm.go(target,retry_stopped_short=False)
    assert modes[-1][2]==18


@pytest.mark.parametrize('failure',['stall','CAN','stop'])
def test_fast_observation_still_stops_on_tracking_fault_or_cancel(monkeypatch,tmp_path,failure):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    clock.q=np.zeros(6)
    if failure=='stall':
        send=arm.robot.JointCtrl
        def frozen_j3(*q):
            send(*q);clock.q[2]=0.
        arm.robot.JointCtrl=frozen_j3
    else:
        wait=arm.wait
        def fail(dt):
            wait(dt)
            if clock.t>.2:
                if failure=='stop':arm.stopped.set()
                else:clock.failure=failure
        arm.wait=fail
    with pytest.raises((RuntimeError,ValueError),match='跟随停滞' if failure=='stall' else '已停止|CAN'):
        arm.go_observation(bag.configured_observation(arm.config))
    assert arm.speed==18 and arm.active_segment is None and not arm.endpoint_motion_active
    assert json.loads((tmp_path/'observation_motion.json').read_text())['status']=='failed'
    if failure=='stall':
        assert json.loads((tmp_path/'joint_stream_tracking_failure.json').read_text())['blocked_joint']==3


@pytest.mark.parametrize('nonzero_start,wrong_target',[(True,False),(False,True)])
def test_observation_speed_override_cannot_accelerate_another_route(monkeypatch,tmp_path,
                                                                 nonzero_start,wrong_target):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    clock.q=np.zeros(6)
    if nonzero_start:clock.q[1]=1.
    target=bag.configured_observation(arm.config)
    if wrong_target:target[4]+=1.
    with pytest.raises((ValueError,RuntimeError),match='零位|固定观察位'):
        arm.go_observation(target)
    assert not clock.commands and arm.speed==18


@pytest.mark.parametrize('execute,auto_observe,enabled',[(False,True,True),(True,False,True),(True,True,False)])
def test_preview_and_explicit_capture_fallback_keep_initial_rgbd(monkeypatch,tmp_path,execute,auto_observe,enabled):
    class Arm:
        def capture(self):return {'test_frame':True},np.zeros(6)
        def require_fresh_feedback_after_pause(self):pytest.fail('should use the capture path')
    saved=[]
    monkeypatch.setattr(bag,'save_frame',lambda run,name,frame:saved.append(name))
    config={**bag.load_config(bag.CONFIG),'observe_from_joint_feedback':enabled}
    frame,q=optimized.initial_observation_state(Arm(),tmp_path,config,execute=execute,auto_observe=auto_observe)
    assert frame['test_frame'] and saved==['initial']


@pytest.mark.parametrize('j5_deg',[0.,.652])
def test_gpu_observation_keeps_route_and_never_builds_cpu_scene(monkeypatch,j5_deg):
    import go_zero
    monkeypatch.setattr(go_zero,'make_home_scene',lambda *a,**kw:pytest.fail('unexpected FCL fallback'))
    calls=[]
    class Backend:
        def observation_path(self,path,c,cancel=lambda:None):
            calls.append(np.asarray(path))
            return {'samples':[{'problems':[]} for _ in path],
                    'backend':'warp_bag_home_sweep_float64','geometry_seconds':.004}
    config=bag.load_config(bag.CONFIG)
    start=np.array([0.,0.,0.,0.,j5_deg,0.])
    route=bag.plan_observation_reposition(start,config,geometry_backend=Backend())
    assert route['collision_backend']=='warp_bag_home_sweep_float64'
    assert len(route['path_deg'])==102
    assert np.array_equal(calls[0][0],start)
    assert np.array_equal(calls[0][-1],bag.configured_observation(config))


def test_gpu_observation_collision_rejects_before_motion():
    class Backend:
        def observation_path(self,path,c,cancel=lambda:None):
            return {'samples':[{'problems':['self:link3:link6']} for _ in path],
                    'backend':'test_cuda','geometry_seconds':0.}
    with pytest.raises(RuntimeError,match='self:link3:link6'):
        bag.plan_observation_reposition(np.zeros(6),bag.load_config(bag.CONFIG),geometry_backend=Backend())


def test_new_entry_wires_camera_controller_and_rollback_options(monkeypatch):
    def main(runtime):
        assert runtime['controller_factory'] is optimized.OptimizedBagController
        assert runtime['initial_state'] is optimized.initial_observation_state
        probe=SimpleNamespace(go_observation=lambda target:('observed',target))
        assert runtime['move_observation'](probe,'target')==('observed','target')
        assert runtime['camera_factory']()=={'persistent':False}
        c=runtime['configure'](bag.load_config(bag.CONFIG))
        assert not c['bag_parallel_open'] and not c['observe_from_joint_feedback']
        assert not c['gpu_bag_observation']
        assert c['bag_observe_duration_s']==2.
        return 17
    monkeypatch.setattr(bag,'main',main)
    monkeypatch.setattr(bag,'CameraSource',lambda **kw:kw)
    assert optimized.main(['--no-persistent-camera','--no-observe-from-joint-feedback',
        '--no-gpu-observation','--no-parallel-open'])==17


@pytest.mark.parametrize('already_at_observation',[False,True])
@pytest.mark.parametrize('dedicated_observation',[False,True])
def test_live_main_captures_first_stable_image_at_observation(monkeypatch,tmp_path,already_at_observation,
                                                           dedicated_observation):
    config=bag.load_config(bag.CONFIG);target=bag.configured_observation(config)
    events=[];stop=threading.Event()
    class Camera:
        persistent=True;service_info={'worker':{'worker_pid':123}}
        thread=None;quit=threading.Event()
        def start(self):pass
        def health(self):pass
    class Viewer:
        def __init__(self,*a):pass
        def start(self):pass
        def finish(self):pass
    class Geometry:
        def close(self):pass
    class Client:
        def close(self):pass
    observed=target+[0.,0.,0.,0.,.652,0.]
    class Arm:
        pose_guard=None
        def __init__(self,*a,**kw):self.q=observed.copy() if already_at_observation else np.zeros(6)
        @contextlib.contextmanager
        def connection(self):yield
        def require_fresh_feedback_after_pause(self):
            return {'joints_mdeg':np.rint(self.q*1000).astype(int).tolist()}
        def event(self,*a,**kw):pass
        def cancel_check(self):pass
        def go(self,q):
            events.append('move');self.q=np.asarray(q)
            if self.pose_guard is not None:self.pose_guard(self.q)
        def capture(self):
            np.testing.assert_allclose(self.q,observed if already_at_observation else target)
            events.append('capture');return {'test_frame':True},self.q
    import bottle_pick
    monkeypatch.setattr(bottle_pick,'observation_gripper',lambda *a,**kw:None)
    monkeypatch.setattr(bag,'check_calibration',lambda:None)
    monkeypatch.setattr(bag,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(bag,'context',lambda name:(stop,tmp_path))
    monkeypatch.setattr(bag,'Viewer',Viewer)
    monkeypatch.setattr(bag,'save_frame',lambda run,name,frame:events.append('saved_'+name))
    monkeypatch.setattr(sys,'argv',['bag_pick.py','--execute','--auto-observe','--stage','observe'])
    def move_observation(arm,target):
        events.append('two_second_observation');arm.go(target)
    motion={'move_observation':move_observation} if dedicated_observation else {}
    result=bag.main({'task_name':'test_bag','camera_factory':Camera,'controller_factory':Arm,
        'vision_factory':Client,'geometry_factory':lambda cancel:Geometry(),
        'initial_state':optimized.initial_observation_state,
        'plan_observation':lambda q,c,cancel:{'path_deg':[q.tolist(),target.tolist()]},
        'observation_check':lambda q,c:[],**motion})
    assert result is None and events.count('capture')==1
    assert ('move' in events) is (not already_at_observation)
    assert ('two_second_observation' in events)==(dedicated_observation and not already_at_observation)
    assert 'saved_initial' not in events and 'saved_observation' in events
    assert json.loads((tmp_path/'startup_timing.json').read_text())['initial_rgbd_capture_skipped']
    assert json.loads((tmp_path/'camera_service.json').read_text())['worker']['worker_pid']==123


@pytest.mark.parametrize('scenario', ['first_pass', 'recognition', 'planning', 'second_fails',
    'both_plans_fail', 'second_view_retries', 'unset', 'blocked', 'stop', 'vision_service'])
def test_fixed_second_view_in_bag_entry(monkeypatch,tmp_path,scenario):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    c=bag.load_config(bag.CONFIG)
    first=bag.configured_observation(c)
    second=first+[6.,0.,0.,0.,-2.,0.]
    c['second_observe_joint_deg']=None if scenario=='unset' else second.tolist()
    config_path=tmp_path/'task_config.json'
    config_path.write_text(json.dumps(c))
    clock.q=first.copy()
    arm.connection=contextlib.nullcontext
    captures=[];recognitions=[];plans=[];executed=[];checked_geometry=[]

    def capture():
        q=clock.q.copy()
        captures.append(q)
        return {'view':len(captures)},q
    arm.capture=capture

    def recognize(frame,run,client,config,pixel,cancel,artifact='observed'):
        recognitions.append(artifact)
        if scenario=='stop':raise bag.StopRequested('cancelled during recognition')
        if scenario=='vision_service':raise RuntimeError('vision worker unavailable')
        if scenario=='second_fails' or (frame['view']==1 and scenario in
                ('recognition','unset','blocked','second_view_retries')):
            raise bag.BagRecognitionFailure(f'no handle at view {frame["view"]}')
        return {'view':frame['view']},f'mask {frame["view"]}'

    def plan(q,g,config,timeout):
        plans.append(g['view'])
        if (scenario=='both_plans_fail' or (g['view']==1 and scenario=='planning')
                or (scenario=='second_view_retries' and len(plans)==1)):
            raise bag.BagPlanningFailure('unreachable handle',{'status':'no_feasible_handle_grasp'})
        return {'view':g['view']}

    def execute(arm,frame,mask,g,plan,config,client,stage,worker):
        assert frame['view']==g['view']==plan['view']
        assert mask==f'mask {frame["view"]}'
        executed.append(frame['view'])

    make_check=bag.fixed_second_view_pose_check
    def pose_check(config,geometry):
        checked_geometry.append(geometry)
        check=make_check(config)
        def validate(q,index):
            if scenario=='blocked' and first[0]+2 < q[0] < second[0]-2:
                raise RuntimeError('blocked view corridor')
            check(q,index)
        return validate

    inert=lambda *args,**kwargs:None
    camera=SimpleNamespace(start=inert,health=inert,quit=threading.Event(),thread=None)
    client=SimpleNamespace(close=inert)
    worker=SimpleNamespace(plan=plan,close=inert)
    monkeypatch.setattr(bag,'check_calibration',inert)
    monkeypatch.setattr(bag,'require_desktop_closed',inert)
    monkeypatch.setattr(bag,'fail',inert)
    monkeypatch.setattr(bag,'context',lambda name:(arm.stopped,tmp_path))
    monkeypatch.setattr(bag,'Viewer',lambda *args:SimpleNamespace(start=inert,finish=inert))
    monkeypatch.setattr(bag,'first_view_planning_readiness',lambda *args:{'ready':True})
    monkeypatch.setattr(bag,'fixed_second_view_pose_check',pose_check)
    monkeypatch.setattr(sys,'argv',['graspgenx-bag-pick','--execute','--auto-observe','--config',str(config_path)])
    runtime={'camera_factory':lambda:camera,'vision_factory':lambda:client,
        'controller_factory':lambda *args,**kw:arm,'geometry_factory':lambda cancel:worker,
        'initial_state':lambda *args,**kw:(None,clock.q.copy()),'require_waypoints_clear':inert,
        'recognize':recognize,'execute':execute}

    errors={'blocked':'blocked view corridor','second_fails':'no handle at view 2',
            'both_plans_fail':'unreachable handle',
            'unset':'no handle at view 1','vision_service':'vision worker unavailable'}
    if scenario in errors:
        with pytest.raises(RuntimeError,match=errors[scenario]):bag.main(runtime)
    else:
        assert bag.main(runtime)==(130 if scenario=='stop' else None)

    retried=scenario in ('recognition','planning','second_fails','both_plans_fail','second_view_retries')
    assert recognitions==(['observed','observed_view2'] if retried else ['observed'])
    assert len(captures)==(2 if retried else 1)
    assert executed==([2] if scenario in ('recognition','planning','second_view_retries')
                     else [1] if scenario=='first_pass' else [])
    assert not any(row[0]=='gripper' for row in clock.commands)
    assert bool(clock.commands)==retried
    if retried:
        np.testing.assert_allclose(captures[1],second)
        goal=tuple(np.rint(second*1000).astype(int))
        assert sum(row[2]==goal for row in clock.commands)==1
        report=json.loads((tmp_path/'fixed_second_view.json').read_text())
        assert report['first_view_stage']==('planning' if scenario in ('planning','both_plans_fail')
                                           else 'recognition')
        assert report['status']==('captured' if scenario in ('second_fails','both_plans_fail') else 'planned')
    if scenario in ('planning','both_plans_fail'):
        assert plans==[1,2] and checked_geometry==[{'view':1}]
        assert (tmp_path/'initial_planning_failure.json').is_file()
    if scenario=='both_plans_fail':
        failure=json.loads((tmp_path/'planning_failure.json').read_text())
        rounds=failure['candidate_rounds']
        assert [row['round'] for row in rounds]==[1,2]
        assert all(row['status']=='no_feasible_handle_grasp' for row in rounds)
        np.testing.assert_allclose([row['observation_joint_deg'] for row in rounds],[first,second])
    if scenario=='second_view_retries':
        assert plans==[2,2]
        report=json.loads((tmp_path/'plan.json').read_text())
        assert report['winning_candidate_round']==2
        np.testing.assert_allclose([row['observation_joint_deg'] for row in report['candidate_rounds']],
                                   [second,second])
