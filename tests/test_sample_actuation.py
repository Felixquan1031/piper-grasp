"""Virtual controller regressions: no CAN, camera, or physical actuation."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import common
import bottle_pick as pick


def test_controller_allows_only_feedback_quantisation_at_joint_boundary():
    arm = object.__new__(common.Controller)
    arm.arrival_tolerance_mdeg = 300
    arm.check_feedback_targets([0, -300, 300, 0, 0, 0])
    for stamp in (100.,100.02):
        arm.last_feedback_state={'timestamps':[stamp]*3}
        arm.check_feedback_targets([0,-301,0,0,0,0])
    arm.last_feedback_state={'timestamps':[100.04]*3}
    with pytest.raises(ValueError, match='反馈超出名义范围'):
        arm.check_feedback_targets([0, -301, 0, 0, 0, 0])
    # Command endpoints are still checked by the strict target validator.
    with pytest.raises(ValueError, match='普通小步运动已锁定'):
        common.check_targets([0, -1, 0, 0, 0, 0])


def test_live_geometry_confirms_new_poses_and_resets_after_recovery(tmp_path):
    from types import SimpleNamespace
    arm=SimpleNamespace(run=tmp_path,last_feedback_state={'timestamps':[100.]*3})
    def check(actual):
        if actual[0]:raise RuntimeError('simulated collision')
    validate=common.live_geometry_guard(arm,'geometry_test',check)
    assert validate(np.ones(6)) is False
    for _ in range(5):assert validate(np.ones(6)) is False
    arm.last_feedback_state={'timestamps':[100.02]*3}
    assert validate(np.zeros(6)) is True
    for stamp in (100.04,100.06):
        arm.last_feedback_state={'timestamps':[stamp]*3}
        assert validate(np.ones(6)) is False
    arm.last_feedback_state={'timestamps':[100.08]*3}
    with pytest.raises(RuntimeError,match='simulated collision'):validate(np.ones(6))
    assert arm.feedback_failure['consecutive_samples']==3


def test_live_geometry_does_not_debounce_operator_stop(tmp_path):
    from types import SimpleNamespace
    arm=SimpleNamespace(run=tmp_path,last_feedback_state={'timestamps':[100.]*3})
    def stop(actual):raise common.StopRequested('STOP')
    validate=common.live_geometry_guard(arm,'geometry_test',stop)
    with pytest.raises(common.StopRequested):validate(np.zeros(6))
    assert not common.feedback_monitor(arm).conditions


def test_static_collision_scene_reused_but_every_pose_checked(monkeypatch):
    made=[];checked=[]
    class Scene:
        def __init__(self,*a,**kw):made.append(1)
        def check(self,q,**kw):
            checked.append(list(q))
            return {'problems':['test collision'] if q[0]==2 else []}
    monkeypatch.setattr(common,'Scene',Scene)
    with pytest.raises(RuntimeError,match='test collision'):
        common.robot_collision([[i,0,0,0,0,0] for i in range(4)])
    assert len(made)==1 and len(checked)==3


@pytest.mark.parametrize('name',['prepare','wrist_orientation','pregrasp','grasp_step_01','grasp'])
def test_approach_uses_single_solved_pose_without_recapture(monkeypatch,tmp_path,name):
    commands=[];q=np.zeros(6);before={'source':'single_rgbd'}
    monkeypatch.setattr(pick,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(pick,'finger_table_clearance',lambda *a:1.)
    class Scene:
        def __init__(self,*a,**kw):pass
        def check(self,q):return {'problems':[]}
    monkeypatch.setattr(pick,'Scene',Scene)
    policies=[]
    def go(target,holding,*,retry_stopped_short=False):
        assert holding==84.4
        assert not retry_stopped_short
        # The staged controller sends a single grasp endpoint. The go()
        # method also serves position-only arrivals, so inspect its policy.
        assert not arm.endpoint_settle_check
        policies.append('single_endpoint')
        commands.append(target.copy());q[:]=target
    def advance(arm,target,holding):
        assert holding==84.4
        policies.append('position_only')
        commands.append(target.copy());q[:]=target
        return q.copy()
    monkeypatch.setattr(pick,'move_bottle_approach',advance)
    arm=SimpleNamespace(run=tmp_path,approach_opening=84.4,pose_guard=None,
                        cancel_check=lambda:None,event=lambda *a,**kw:None,go=go,
                        state=lambda **kw:{'joints_mdeg':(q*1000).tolist()})
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.15,'radius_m':.028}
    returned,actual=pick.approach_bottle(arm,before,q.copy(),np.array([5,0,0,0,0,0]),g,.07,name)
    assert returned is before and len(commands)==1 and actual[0]==5 and arm.pose_guard is None
    assert policies==(['single_endpoint'] if name=='grasp' else ['position_only'])
    report=json.loads((tmp_path/(name+'_motion.json')).read_text())
    assert report['settling_required'] is False


def test_bottle_motion_guard_checks_measured_trajectory(monkeypatch,tmp_path):
    arm,commands=joint_fixture(monkeypatch,tmp_path,'jam',motion='smooth')
    checked=[]
    arm.motion_guard=lambda q:checked.append(q.copy())
    with pytest.raises(RuntimeError):arm.go([0,0,0,4,0,0])
    assert commands and len(checked)>1


def test_bottle_motion_guard_can_abort_before_arrival(monkeypatch,tmp_path):
    arm,commands=joint_fixture(monkeypatch,tmp_path,'jam',motion='smooth')
    arm.motion_guard=lambda q:(_ for _ in ()).throw(RuntimeError('live clearance'))
    with pytest.raises(RuntimeError,match='live clearance'):
        arm.go([0,0,0,4,0,0])
    assert commands==[[0,0,0,4000,0,0]]
    assert not arm.endpoint_motion_active


def test_approach_refresh_uses_depth_and_preserves_geometry(monkeypatch):
    f={'depth':np.ones((40,40)), 'depth_consensus_m':np.ones((40,40))}
    y,x=np.mgrid[10:30,10:30];uv=np.c_[x.ravel(),y.ravel()]
    points=np.c_[(x.ravel()-20)*.0005,(y.ravel()-20)*.0005,np.full(x.size,.1)]
    monkeypatch.setattr(pick,'masked_cloud',lambda frame,*a:(points,uv,1.))
    monkeypatch.setattr(pick.guard,'camera',lambda q:np.eye(4))
    g={'axis':[0,0,1],'bottom_center_m':[0,0,0],'height_m':.15,'radius_m':.028,
       'reference_roi':[14,14,25,25]}
    pick.refresh_approach_mask(f,np.zeros(6),g)
    assert f['can_mask'][20,20]==255 and not f['can_mask'][0,0]
    assert g['bottom_center_m']==[0,0,0] and g['radius_m']==.028
    points[:,0]+=.1
    with pytest.raises(RuntimeError,match='深度前景'):
        pick.refresh_approach_mask(f,np.zeros(6),g)


def joint_fixture(monkeypatch,tmp_path,case,motion='step'):
    clock=SimpleNamespace(t=0.,q=np.zeros(6,dtype=int),target=None)
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(common.time,'time',lambda:100+clock.t)
    arm=common.Controller(common.NoCamera(),threading.Event(),tmp_path,motion=motion);commands=[]
    def command(*target):
        commands.append(list(target));clock.target=np.array(target)
        if case=='retry' and len(commands)>=2:clock.q=clock.target.copy()
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:None,JointCtrl=command)
    def state(**kw):
        arm.cancel_check()
        if case=='fault' and clock.t>.6:raise RuntimeError('driver fault')
        if case=='corridor' and clock.t>.6:arm.check_pose(np.array([0,2,0,0,0,0]))
        q=clock.q.copy()
        if case=='boundary' and commands:q=clock.target-np.array([0,0,0,300,0,0])
        if case=='frozen' and commands:q=clock.target.copy()
        return {'joints_mdeg':q.tolist(),'timestamps':[100 if case=='frozen' else 100+clock.t]*3}
    arm.state=state
    def wait(dt):
        clock.t+=dt
        if case=='stop' and clock.t>.6:arm.stopped.set()
    arm.wait=wait;arm.event=lambda *a,**kw:None
    return arm,commands


def test_joint_retry_recovers_unaccepted_command_without_changing_target(monkeypatch,tmp_path):
    arm,commands=joint_fixture(monkeypatch,tmp_path,'retry')
    arm.go([0,0,0,.305,0,0])
    assert commands==[[0,0,0,305,0,0]]*2
    assert arm.active_segment is None


@pytest.mark.parametrize('case',['jam','retry','frozen','stop','fault'])
def test_single_send_endpoint_never_retries_or_advances_after_failure(monkeypatch,tmp_path,case):
    arm,commands=joint_fixture(monkeypatch,tmp_path,case)
    with pytest.raises(RuntimeError):
        arm.go([0,0,0,4,0,0],retry_stopped_short=False)
    assert commands==[[0,0,0,4000,0,0]]
    assert not arm.endpoint_motion_active and arm.active_segment is None
    if case in ('jam','retry','frozen'):
        report=json.loads((tmp_path/'joint_motion_failure.json').read_text())
        assert report['transmissions']==1
        assert report['endpoint_retry_enabled'] is False


@pytest.mark.parametrize('case',['jam','boundary','frozen','stop','fault'])
def test_joint_failure_never_advances_to_next_endpoint(monkeypatch,tmp_path,case):
    arm,commands=joint_fixture(monkeypatch,tmp_path,case)
    with pytest.raises(RuntimeError):arm.go([0,0,0,4,0,0])
    assert commands and all(c==[0,0,0,4000,0,0] for c in commands)
    assert len(commands)==(4 if case in ('jam','boundary') else 1)
    if case in ('jam','boundary','frozen'):
        report=json.loads((tmp_path/'joint_motion_failure.json').read_text())
        assert report['target_mdeg']==commands[0]
        assert report['transmissions']==len(commands)
        assert 'state' in report and 'recent_timestamps_s' in report


def test_joint_real_failure_feedback_keeps_original_tolerance():
    target=[30,9960,-9550,205,-23737,-100]
    actual=[8,9898,-9504,0,-23728,0]
    assert common.joint_window_stable([actual]*10)
    assert not common.joint_window_stable([actual]*10,target)


@pytest.mark.parametrize('axis,error',[(3,202),(5,222),(3,299)])
def test_grasp_arrival_accepts_user_requested_small_error(monkeypatch,tmp_path,axis,error):
    arm,commands=joint_fixture(monkeypatch,tmp_path,'jam')
    target=np.zeros(6);target[axis]=error/1000
    arm.go(target)
    assert len(commands)==1 and arm.active_segment is None
    assert not (tmp_path/'joint_motion_failure.json').exists()
    rows=[json.loads(line) for line in (tmp_path/'joint_motion.jsonl').read_text().splitlines()]
    assert rows[-1]['arrival_tolerance_mdeg']==300
    assert rows[-1]['elapsed_s']>=.4


def test_relaxed_arrival_still_rejects_joint_drift():
    samples=np.zeros((10,6));samples[:,3]=np.arange(10)*20
    assert not common.joint_window_stable(samples,np.zeros(6),arrival_tolerance_mdeg=300)


def test_grasp_arrival_accepts_measured_wrist_encoder_quantization_only():
    samples=np.zeros((10,6));samples[[0,1,4],3]=341;samples[::2,5]=307
    target=np.array([0,0,0,298,0,0])
    assert common.grasp_joint_window_stable(samples,target)
    samples[:,1]=np.arange(10)*20
    assert not common.grasp_joint_window_stable(samples,target)


@pytest.mark.parametrize('case',['jam','boundary','frozen','stop','fault'])
def test_smooth_move_keeps_feedback_and_stop_guards(monkeypatch,tmp_path,case):
    arm,commands=joint_fixture(monkeypatch,tmp_path,case,motion='smooth')
    with pytest.raises(RuntimeError):arm.go([0,0,0,30,0,0])
    assert commands and all(c==[0,0,0,30000,0,0] for c in commands)
    assert len(commands)==(4 if case in ('jam','boundary') else 1)
    if case=='jam':
        report=json.loads((tmp_path/'joint_motion_failure.json').read_text())
        assert report['reason']=='no_progress'
        assert 8<=report['elapsed_s']<8.1


@pytest.mark.parametrize('motion,target,expected_commands',[
    ('smooth',[12,0,0,0,0,0],1),
    ('step',[12,6,-3,0,0,0],1),
    ('smooth',[12,6,-3,0,0,0],1),
])
def test_continuous_travel_sends_one_target_without_midpath_waits(monkeypatch,tmp_path,motion,target,expected_commands):
    clock=SimpleNamespace(t=0.,q=np.zeros(6,dtype=int),target=np.zeros(6,dtype=int))
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(common.time,'time',lambda:100+clock.t)
    arm=common.Controller(common.NoCamera(),threading.Event(),tmp_path,motion=motion)
    commands=[];modes=[];events=[]
    def command(*target):
        commands.append((clock.t,list(target)));clock.target=np.array(target)
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:modes.append(a),JointCtrl=command)
    def state(**kw):
        arm.cancel_check();arm.check_pose(clock.q/1000)
        assert kw['holding']==84.7
        return {'joints_mdeg':clock.q.tolist(),'timestamps':[100+clock.t]*3}
    def wait(dt):
        clock.t+=dt
        # Simulate synchronized travel at 1 degree/s, longer than the old
        # eight-second per-endpoint timeout. No hardware is connected.
        delta=clock.target-clock.q
        if max(abs(delta)):
            clock.q+=np.rint(delta*min(1.,dt*1000/max(abs(delta)))).astype(int)
    arm.state=state;arm.wait=wait
    arm.event=lambda phase,*a,**kw:events.append((phase,clock.t))
    arm.go(target,holding=84.7)
    assert len(commands)==expected_commands
    assert all(mode==(1,1,5,0) for mode in modes)
    assert commands[-1][1]==(np.array(target)*1000).tolist()
    assert sum(phase=='arrived' for phase,_ in events)==expected_commands
    assert arm.active_segment is None
    assert max(abs(clock.q-clock.target))<200
    if expected_commands==1:
        assert 12.3<=clock.t<12.6  # Only the final stability window.
        assert not any(phase=='joint_retry' for phase,_ in events)
    else:
        assert clock.t>14  # Original intermediate stops remain opt-in.


def test_smooth_is_default_and_bad_modes_fail_before_connection(tmp_path):
    assert common.Controller(common.NoCamera(),threading.Event(),tmp_path).motion=='smooth'
    with pytest.raises(ValueError):
        common.Controller(common.NoCamera(),threading.Event(),tmp_path,motion='invalid')


def test_failure_saves_diagnostic_frame_and_joint_details(tmp_path,monkeypatch):
    monkeypatch.setattr('visualization.publish',lambda *a,**kw:None)
    frame={'color':np.zeros((10,10,3),np.uint8),'timestamp_s':123.}
    arm=common.Controller(SimpleNamespace(frame=lambda:frame),threading.Event(),tmp_path)
    arm.motion_failure={'target_mdeg':[0]*6}
    common.fail(arm,RuntimeError('joint timeout'))
    report=json.loads((tmp_path/'ERROR.json').read_text())
    assert report['joint_motion']==arm.motion_failure
    assert report['image_timestamp_s']==123.
    assert (tmp_path/'error_frame.png').exists()


def opening_fixture(monkeypatch,tmp_path,offset=.7,disabled=False,frozen=False,
                    controller_type=common.Controller,starting_opening=-.5):
    clock=SimpleNamespace(t=0.,position=starting_opening,target=None,due=0.)
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(common.time,'time',lambda:100+clock.t)
    arm=controller_type(common.NoCamera(),threading.Event(),tmp_path);commands=[]
    def command(value,effort,code,zero):
        commands.append((value,effort,code,zero));clock.target=value/1000
        clock.due=clock.t+.1
    arm.robot=SimpleNamespace(GripperCtrl=command,ArmParamEnquiryAndConfig=lambda *a:None,
        GetGripperTeachingPendantParamFeedback=lambda:SimpleNamespace(time_stamp=100+clock.t,arm_gripper_teaching_param_feedback=SimpleNamespace(max_range_config=100)))
    arm.state=lambda **kw:{'joints_mdeg':[0]*6}
    def grip():
        if clock.target is not None and clock.t>=clock.due:clock.position=clock.target-offset
        return {'opening_mm':clock.position,'effort_nm':.12,'enabled':not(disabled and commands),
                'timestamp_s':100 if frozen else 100+clock.t}
    arm.grip=grip;arm.wait=lambda dt:setattr(clock,'t',clock.t+dt)
    arm.event=lambda *a,**kw:None
    return arm,commands


@pytest.mark.parametrize('failure',['bad_range','stop',None])
def test_bottle_release_discards_loaded_hold_only_at_first_open_command(monkeypatch,tmp_path,failure):
    arm,commands=opening_fixture(monkeypatch,tmp_path,controller_type=pick.Controller,
                                 starting_opening=63.6)
    held={'target_feedback_mm':62.55,'effort_mNm':500,'reference_opening_mm':63.3}
    arm.bottle_hold_command=held
    if failure=='bad_range':
        arm.robot.GetGripperTeachingPendantParamFeedback=lambda:SimpleNamespace(time_stamp=0.)
    elif failure=='stop':(tmp_path/'STOP').write_text('stop')
    if failure:
        with pytest.raises(RuntimeError):pick.open_bottle_gripper(arm,{'open_feedback_mm':85.4},release=True)
        assert not commands and arm.bottle_hold_command==held
    else:
        send=arm.robot.GripperCtrl
        def command(*args):
            assert arm.bottle_hold_command is None
            send(*args)
        arm.robot.GripperCtrl=command
        assert pick.open_bottle_gripper(arm,{'open_feedback_mm':85.4},release=True)==pytest.approx(84.7)
        assert commands and arm.bottle_hold_command is None


def test_open_accepts_observed_tracking_offset_and_refreshes_target(monkeypatch,tmp_path):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    actual=arm.open_empty(85.4)
    assert abs(actual-84.7)<1e-9
    assert commands and all(x[0]==85400 for x in commands)
    assert all(effort==200 and code==1 and zero==0 for _,effort,code,zero in commands)
    report=json.loads((tmp_path/'gripper_open_result.json').read_text())
    assert report['settled_feedback_mm']==actual and report['continuous_direct_target'] is True


def test_open_can_disable_unreliable_effort_trip_for_deformable_release(monkeypatch,tmp_path):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    original=arm.grip
    def grip():
        result=original();result['effort_nm']=.8;return result
    arm.grip=grip
    assert arm.open_empty(85.4,effort_mNm=150,
                          initial_effort_limit_nm=None)==pytest.approx(84.7)
    report=json.loads((tmp_path/'gripper_open_result.json').read_text())
    assert report['torque_trip_enabled'] is False
    assert report['initial_effort_limit_nm'] is None
    assert commands


@pytest.mark.parametrize('release',[False,True])
def test_bottle_opening_completes_progressing_motion_despite_torque_peak(monkeypatch,tmp_path,release):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(common.time,'time',lambda:100+clock.t)
    arm.wait=lambda dt:setattr(clock,'t',clock.t+dt)
    # The first six preparation rows reproduce the last saved live trace.
    # The later peak and final arrival simulate continuation past the old trip.
    trace=[(-.6,.046),(.5,.114),(5.4,.165),(14.2,.134),(24.5,.168),
           (36.8,.216),(50.,.240),(65.,.280),(79.,.200),(84.7,.050)]
    def grip():
        index=min(max(0,round((clock.t-.2)/.05)),len(trace)-1)
        opening,effort=trace[index]
        if release:
            opening=64.2+(opening+.6)*(84.7-64.2)/85.3
            if index==0:effort=-.52
        return {'opening_mm':opening,'effort_nm':effort,'enabled':True,
                'timestamp_s':100+clock.t,'status_code':64}
    arm.grip=grip
    actual=pick.open_bottle_gripper(arm,{'open_feedback_mm':85.4},release=release)
    assert actual==pytest.approx(84.7)
    assert commands and all(row==(85400,100 if release else 200,1,0) for row in commands)
    report=json.loads((tmp_path/'gripper_open_result.json').read_text())
    assert report['torque_trip_enabled'] is False
    assert report['peak_abs_effort_nm']==pytest.approx(.52 if release else .28)
    assert common.opening_settled(report['samples'],85.4)
    rows=[json.loads(line) for line in (tmp_path/'gripper_open.jsonl').read_text().splitlines()]
    assert any(row['opening_mm']<80 and abs(row['effort_nm'])>.22 for row in rows)


def test_default_opening_trip_preserves_actual_trigger_feedback(monkeypatch,tmp_path):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    original=arm.grip
    def grip():
        row=original()
        if commands:row['effort_nm']=.23
        return row
    arm.grip=grip
    with pytest.raises(RuntimeError,match='张爪力矩超过 0.22'):arm.open_empty(85.4)
    failure=json.loads((tmp_path/'gripper_open_failure.json').read_text())
    last=json.loads((tmp_path/'gripper_open.jsonl').read_text().splitlines()[-1])
    assert failure==last and failure['effort_nm']==.23
    assert not (tmp_path/'gripper_open_result.json').exists()


@pytest.mark.parametrize('field',['opening_mm','effort_nm','timestamp_s'])
def test_bottle_opening_rejects_nonfinite_feedback_before_command(monkeypatch,tmp_path,field):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    original=arm.grip
    def grip():
        row=original();row[field]=float('nan');return row
    arm.grip=grip
    with pytest.raises(RuntimeError,match='无效数值'):
        pick.open_bottle_gripper(arm,{'open_feedback_mm':85.4})
    assert not commands


@pytest.mark.parametrize('stationarity_option',[None,False,True])
@pytest.mark.parametrize('joint',range(6))
def test_opening_never_aborts_for_arm_motion_even_with_legacy_flag(monkeypatch,tmp_path,stationarity_option,joint):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    calls=[0]
    def state(**kw):
        calls[0]+=1
        q=[0]*6;q[joint]=700 if calls[0]>1 else 0
        return {'joints_mdeg':q}
    arm.state=state
    options={} if stationarity_option is None else {'require_arm_stationary':stationarity_option}
    assert arm.open_empty(85.4,initial_effort_limit_nm=None,**options)==pytest.approx(84.7)
    report=json.loads((tmp_path/'gripper_open_result.json').read_text())
    assert report['arm_stationarity_trip_enabled'] is False
    assert commands and calls[0]>1
    assert common.opening_settled(report['samples'],85.4)


def test_open_ignores_recorded_static_wrist_encoder_step(monkeypatch,tmp_path):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    calls=[0]
    def state(**kw):
        calls[0]+=1
        return {'joints_mdeg':[0,0,0,341 if calls[0]%2 else 0,0,
                               307 if calls[0]%2 else 0]}
    arm.state=state
    assert arm.open_empty(85.4)==pytest.approx(84.7)
    assert commands


@pytest.mark.parametrize('case',['jam','disabled','frozen'])
@pytest.mark.parametrize('bottle_policy',[False,True])
def test_open_does_not_accept_blocked_disabled_or_repeated_feedback(monkeypatch,tmp_path,case,bottle_policy):
    arm,commands=opening_fixture(monkeypatch,tmp_path,offset=2 if case=='jam' else .7,
                                   disabled=case=='disabled',frozen=case=='frozen')
    with pytest.raises(RuntimeError):
        if bottle_policy:pick.open_bottle_gripper(arm,{'open_feedback_mm':85.4})
        else:arm.open_empty(85.4)
    assert commands and all(x[0]==85400 and x[1:]==(200,1,0) for x in commands)
    assert not (tmp_path/'gripper_open_result.json').exists()


@pytest.mark.parametrize('bottle_policy',[False,True])
def test_stop_prevents_open_command(monkeypatch,tmp_path,bottle_policy):
    arm,commands=opening_fixture(monkeypatch,tmp_path)
    (tmp_path/'STOP').write_text('stop')
    with pytest.raises(RuntimeError):
        if bottle_policy:pick.open_bottle_gripper(arm,{'open_feedback_mm':85.4})
        else:arm.open_empty()
    assert commands==[]


def test_forty_mm_offsets_are_bounded():
    assert np.allclose(pick.lift_offsets(.040),[.005,.010,.015,.020,.025,.030,.035,.040])
    assert np.allclose(pick.lift_offsets(.012),[.005,.010,.012])
    for bad in (0,.041,float('nan')):
        with pytest.raises(ValueError):pick.lift_offsets(bad)
    assert pick.load_config(pick.CONFIG)['lift_m']==.040


def seating_samples(width,effort=.58,start=100.):
    return [{'opening_mm':width,'effort_nm':effort,'enabled':True,
             'timestamp_s':start+i*.05} for i in range(10)]


def test_two_sided_seating_requires_motion_after_first_contact():
    samples=seating_samples(67.7)
    assert not pick.two_sided_seating_evidence(samples,66.2,67.8,67.7)
    assert pick.two_sided_seating_evidence(samples,66.2,68.0,67.7)


@pytest.mark.parametrize('width,effort,target',[(55.5,.58,54.0),(68.3,.58,66.2),(67.7,.54,66.2),(67.7,.63,66.2),(67.7,.58,67.2)])
def test_two_sided_seating_rejects_outside_diameter_load_or_preload(width,effort,target):
    assert not pick.two_sided_seating_evidence(seating_samples(width,effort),target,68.0,67.7)


@pytest.mark.parametrize('fail_at',[None,1])
def test_lift_checks_once_at_final_height(monkeypatch,tmp_path,fail_at):
    commands=[];q=np.zeros(6);checks=[]
    def pose(q,*a):
        t=np.eye(4);t[2,3]=q[0]/1000;return t
    def solve(t,seed,*a):
        out=seed.copy();out[0]=t[2,3]*1000;return out
    monkeypatch.setattr(pick,'model_pose',pose);monkeypatch.setattr(pick,'solve_ik',solve)
    monkeypatch.setattr(pick,'object_transform',lambda g:np.eye(4))
    monkeypatch.setattr(pick,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(pick,'save_frame',lambda *a:None)
    def verify(*a,**kw):
        checks.append(len(commands))
        if len(checks)==fail_at:raise RuntimeError('simulated slipping bottle')
        return {'median_error_mm':0.,'p90_error_mm':0.}
    monkeypatch.setattr(pick,'verify_object',verify)
    monkeypatch.setattr('paper_can_lift_test.background_flow',lambda *a:{'points':20,'median_flow_px':4})
    def go(target,**kw):commands.append(target.copy());q[:]=target
    before={'color':np.zeros((10,10,3),np.uint8)}
    arm=SimpleNamespace(run=tmp_path,event=lambda *a,**kw:None,cancel_check=lambda:None,
                        go=go,capture=lambda:(before.copy(),q.copy()))
    g={'radius_m':.025,'reference_roi':[0,0,10,10]}
    if fail_at:
        with pytest.raises(RuntimeError,match='slipping'):pick.lift_bottle(arm,before,np.zeros(6),50,g,{'lift_m':.02})
        assert len(commands)==fail_at
    else:
        _,_,d,steps=pick.lift_bottle(arm,before,np.zeros(6),50,g,{'lift_m':.02})
        assert np.allclose([x[0] for x in commands],[20]) and len(steps)==1
        assert d[2]==.020 and checks==[1]


@pytest.mark.parametrize('endpoint_failure',[False,True])
def test_pose_guard_runs_only_after_arrival(monkeypatch,tmp_path,endpoint_failure):
    arm,commands=joint_fixture(monkeypatch,tmp_path,'retry',motion='smooth')
    checked=[]
    original_state=arm.state
    def state(**kw):
        s=original_state(**kw)
        arm.check_pose(np.asarray(s['joints_mdeg'])/1000)
        return s
    arm.state=state
    def guard(q):
        checked.append(q.copy())
        assert not arm.endpoint_motion_active
        if endpoint_failure:raise RuntimeError('endpoint geometry')
    arm.pose_guard=guard
    if endpoint_failure:
        with pytest.raises(RuntimeError,match='endpoint geometry'):arm.go([0,0,0,4,0,0])
    else:arm.go([0,0,0,4,0,0])
    assert len(checked)==1
    np.testing.assert_allclose(checked[0],[0,0,0,4,0,0])
    assert not arm.endpoint_motion_active
