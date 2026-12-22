"""Recorded pregrasp lag and bounded continuation, entirely offline."""
import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick as bottle
import bottle_resume_after_approach_collision as resume
import common


@pytest.fixture
def recorded():
    return json.loads((ROOT/'tests/fixtures/bottle_approach_20261005.json').read_text())


def source_for_geometry(recorded):
    return {'anchor_deg':recorded['stop_deg'],'opening_mm':recorded['opening_mm'],
            'geometry':recorded['geometry'],'plan':{'pregrasp_deg':recorded['pregrasp_deg']}}


@pytest.fixture
def recorded_grasp_precheck():
    return json.loads((ROOT/'tests/fixtures/bottle_grasp_precheck_20261010.json').read_text())


def test_recorded_grasp_precheck_reproduces_failure_and_accepts_only_finger_contacts(recorded_grasp_precheck):
    r=recorded_grasp_precheck
    path=bottle.segment(r['start_deg'],r['target_deg'])
    with pytest.raises(RuntimeError,match='can:link8'):
        common.robot_collision(path,r['geometry'],opening=r['opening_m'])
    common.robot_collision(path,r['geometry'],opening=r['opening_m'],
                           allowed_can_contacts=bottle.approach_allowed_contacts('grasp'))


@pytest.mark.parametrize('name',['grasp_step_07','grasp'])
def test_recorded_last_grasp_leg_passes_precheck_and_live_guard_without_hardware(
        monkeypatch,tmp_path,recorded_grasp_precheck,name):
    r=recorded_grasp_precheck;q=np.asarray(r['start_deg']);stages=[]
    def stream(arm,target,holding):
        assert holding==r['opening_feedback_mm']
        for actual in np.linspace(q,target,10):arm.motion_guard(actual)
        q[:]=target;stages.append('stream')
    def acknowledge(arm,target,holding):
        arm.pose_guard(q);stages.append('position');return q.copy()
    def settle(target,holding,*,retry_stopped_short):
        assert retry_stopped_short is False
        for actual in np.linspace(q,target,10):arm.motion_guard(actual)
        q[:]=target
        arm.pose_guard(q);stages.append('settled')
    monkeypatch.setattr(bottle,'stream_bottle_approach',stream)
    monkeypatch.setattr(bottle,'move_bottle_approach',acknowledge)
    old_pose=lambda q:None;old_motion=lambda q:None
    arm=SimpleNamespace(run=tmp_path,approach_opening=r['opening_feedback_mm'],
        pose_guard=old_pose,motion_guard=old_motion,cancel_check=lambda:None,
        event=lambda *a,**kw:None,go=settle,
        state=lambda **kw:{'joints_mdeg':np.rint(q*1000).astype(int).tolist()})
    frame={}
    returned,actual=bottle.approach_bottle(arm,frame,q.copy(),np.asarray(r['target_deg']),
                                         r['geometry'],r['opening_m'],name)
    assert returned is frame and actual==pytest.approx(r['target_deg'],abs=.0005)
    assert stages==(['settled'] if name=='grasp' else ['stream','position'])
    assert arm.pose_guard is old_pose and arm.motion_guard is old_motion


@pytest.mark.parametrize('name',['prepare','wrist_orientation','align_before_descent',
                                 'pregrasp','elbow_clearance','grasp_unrecognised'])
def test_recorded_finger_margin_still_blocks_non_grasp_stages_before_movement(
        tmp_path,recorded_grasp_precheck,name):
    r=recorded_grasp_precheck
    arm=SimpleNamespace(run=tmp_path,cancel_check=lambda:None)
    with pytest.raises(RuntimeError,match='can:link8'):
        bottle.approach_bottle(arm,{},np.asarray(r['start_deg']),np.asarray(r['target_deg']),
                              r['geometry'],r['opening_m'],name)


@pytest.mark.parametrize('problem',['can:link6','camera:can','table:link8','self:link7:link6'])
def test_grasp_contact_exception_still_rejects_other_collisions(monkeypatch,problem):
    checked=[]
    class Scene:
        def __init__(self,*a,**kw):pass
        def check(self,q,allowed_can_contacts=()):
            checked.append(list(q))
            problems=['can:link7','can:link8']+([problem] if q[0]==1 else [])
            return {'problems':[p for p in problems
                                if p not in ['can:'+n for n in allowed_can_contacts]]}
    monkeypatch.setattr(common,'Scene',Scene)
    with pytest.raises(RuntimeError,match=problem):
        common.robot_collision([[i,0,0,0,0,0] for i in range(3)],
                               allowed_can_contacts=bottle.approach_allowed_contacts('grasp'))
    assert len(checked)==2  # Interior samples are still inspected.


@pytest.mark.parametrize('contact',['link6','camera','base_link'])
def test_object_contact_exception_cannot_be_extended_beyond_fingers(contact):
    with pytest.raises(ValueError,match='仅限两侧夹指'):
        common.robot_collision([],allowed_can_contacts=(contact,))


def test_recorded_axis_lag_hits_margin_but_synchronized_approach_clears_it(recorded):
    expanded,measured=resume.exit_scenes(recorded['geometry'],bottle.load_config(bottle.CONFIG))
    stopped=expanded.check(recorded['stop_deg'])
    assert stopped['problems']==['can:link8']
    actual=measured.check(recorded['stop_deg'])
    assert not actual['problems']
    assert actual['closest_arm_can_m']==pytest.approx(.00289618,abs=1e-7)
    points=[expanded.check(q) for q in bottle.segment(
        recorded['wrist_actual_deg'],recorded['pregrasp_deg'],spacing=.25)]
    assert all(not row['problems'] for row in points)
    assert min(row['closest_arm_can_m'] for row in points)>.004


@pytest.mark.parametrize('name',['pregrasp','grasp'])
def test_grasp_is_single_endpoint_and_pregrasp_keeps_synchronized_preparation(monkeypatch,tmp_path,name):
    q=np.zeros(6);stages=[]
    monkeypatch.setattr(bottle,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(bottle,'finger_table_clearance',lambda *a:.1)
    class Scene:
        def __init__(self,*a,**kw):pass
        def check(self,*a,**kw):return {'problems':[]}
    monkeypatch.setattr(bottle,'Scene',Scene)
    target=np.array([0,10.,-10.,0,0,0])
    def stream(arm,target,holding):
        assert holding==84.4 and arm.motion_guard is not None
        for actual in np.linspace(q,target,5):arm.motion_guard(actual)
        stages.append('stream');q[:]=target
    def acknowledge(arm,target,holding):
        assert stages==['stream']
        stages.append('position');return q.copy()
    def settle(target,holding,*,retry_stopped_short):
        assert not stages and retry_stopped_short is False
        for actual in np.linspace(q,target,5):arm.motion_guard(actual)
        q[:]=target
        stages.append('settled')
    monkeypatch.setattr(bottle,'stream_bottle_approach',stream)
    monkeypatch.setattr(bottle,'move_bottle_approach',acknowledge)
    arm=SimpleNamespace(run=tmp_path,approach_opening=84.4,pose_guard=None,motion_guard=None,
        cancel_check=lambda:None,event=lambda *a,**kw:None,go=settle,
        state=lambda **kw:{'joints_mdeg':np.rint(q*1000).tolist()})
    frame={};geometry={'bottom_center_m':[.4,0,0],'axis':[0,0,1],
                       'radius_m':.03,'height_m':.17,'table':{}}
    returned,actual=bottle.approach_bottle(arm,frame,q.copy(),target,geometry,.07,name)
    assert returned is frame and actual==pytest.approx(target)
    assert stages==(['settled'] if name=='grasp' else ['stream','position'])
    assert arm.pose_guard is None and arm.motion_guard is None
    motion=json.loads((tmp_path/(name+'_motion.json')).read_text())
    assert motion['feedback_synchronized']==(name!='grasp')
    if name=='grasp':assert motion['execution_profile']=='single_endpoint_then_check'


def test_live_collision_during_stream_records_pose_and_prevents_endpoint(monkeypatch,tmp_path):
    monkeypatch.setattr(bottle,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(bottle,'finger_table_clearance',lambda *a:.1)
    class Scene:
        def __init__(self,*a,**kw):pass
        def check(self,q,**kw):return {'problems':['can:link8']}
    monkeypatch.setattr(bottle,'Scene',Scene)
    stopped=np.array([0.,5.,-5.,0.,0.,0.])
    def stream(arm,*a,**kw):arm.motion_guard(stopped)
    monkeypatch.setattr(bottle,'stream_bottle_approach',stream)
    monkeypatch.setattr(bottle,'move_bottle_approach',lambda *a,**kw:pytest.fail('must not acknowledge'))
    old_pose=lambda q:None;old_motion=lambda q:None
    arm=SimpleNamespace(run=tmp_path,approach_opening=84.4,pose_guard=old_pose,motion_guard=old_motion,
                        cancel_check=lambda:None)
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'radius_m':.03,'height_m':.17,'table':{}}
    with pytest.raises(RuntimeError,match='can:link8'):
        bottle.approach_bottle(arm,{},np.zeros(6),[0,10,-10,0,0,0],g,.07,'pregrasp')
    assert arm.pose_guard is old_pose and arm.motion_guard is old_motion
    failure=json.loads((tmp_path/'approach_collision_failure.json').read_text())
    assert failure['actual_deg']==stopped.tolist() and failure['waypoint']=='pregrasp'


def test_recorded_rejoin_only_omits_artificial_finger_margin_and_recovers_full_margin(recorded):
    source=source_for_geometry(recorded);config=bottle.load_config(bottle.CONFIG)
    plan=resume.plan_exit(recorded['stop_deg'],source,config)
    assert plan['minimum_measured_bottle_clearance_m']>.0028
    assert plan['minimum_finger_table_clearance_m']>.099
    expanded,_=resume.exit_scenes(recorded['geometry'],config)
    assert not expanded.check(plan['target_deg'])['problems']


def test_bottle_approach_uses_encoder_deadband_that_accepts_j4_quantisation(monkeypatch):
    seen={}
    monkeypatch.setattr(bottle,'fresh_bottle_state',lambda *a,**kw:None)
    monkeypatch.setattr('gbag_motion.stream_to_landmark',lambda *a,**kw:seen.update(kw))
    bottle.stream_bottle_approach(SimpleNamespace(),np.zeros(6),holding=84.4)
    assert seen==dict(tracking_pause_deg=.30,tracking_resume_deg=.20,
                      wrist_tracking_allowance_deg=.15,command_error_budget_deg=.48,
                      trajectory_speed_factor=.60,command_period_s=.04)


def test_j4_encoder_quantisation_no_longer_enters_bottle_pause_window(monkeypatch,tmp_path):
    import gbag_motion
    clock=[0.];monkeypatch.setattr(gbag_motion.time,'monotonic',lambda:clock[0])
    target=np.array([0.,2.,-2.,.3,0.,0.])
    class Arm:
        run=tmp_path;speed=5;active_segment=None;touched_arm=False
        def __init__(self):self.q=np.zeros(6);self.robot=self;self.commands=[]
        def state(self,**kw):return {'joints_mdeg':np.rint(self.q*1000).astype(int).tolist()}
        def cancel_check(self):pass
        def MotionCtrl_2(self,*args):pass
        def JointCtrl(self,*q):
            self.commands.append(np.asarray(q)/1000);cmd=np.asarray(q)/1000;self.q[:]=cmd
            self.q[3]=0.0 if abs(cmd[3])<.341 else .341
        def event(self,*a,**kw):pass
        def wait(self,dt):clock[0]+=.02
    arm=Arm()
    gbag_motion.stream_to_landmark(arm,target,tracking_pause_deg=.30,
        tracking_resume_deg=.20,wrist_tracking_allowance_deg=.15,
        command_error_budget_deg=.48)
    assert arm.commands and np.allclose(arm.commands[-1],target)


def test_rejoin_executes_synchronously_then_restores_full_guard(monkeypatch,tmp_path,recorded):
    source=source_for_geometry(recorded);config=bottle.load_config(bottle.CONFIG)
    plan=resume.plan_exit(recorded['stop_deg'],source,config)
    q=np.array(recorded['stop_deg']);commands=[]
    old_pose=lambda q:None;old_motion=lambda q:None
    def stream(arm,target,holding):
        assert holding==84.4
        for pose in np.linspace(q,target,50):arm.motion_guard(pose)
        commands.append('stream');q[:]=target
    monkeypatch.setattr(bottle,'stream_bottle_approach',stream)
    def settle(target,holding):
        assert commands==['stream'] and holding==84.4
        commands.append('endpoint');q[:]=target
    arm=SimpleNamespace(run=tmp_path,pose_guard=old_pose,motion_guard=old_motion,
        approach_opening=84.4,event=lambda *a,**kw:None,go=settle,
        state=lambda **kw:{'joints_mdeg':np.rint(q*1000).tolist()})
    actual=resume.execute_exit(arm,plan,source,config)
    assert commands==['stream','endpoint']
    assert actual==pytest.approx(np.rint(np.array(recorded['pregrasp_deg'])*1000)/1000)
    assert arm.pose_guard is old_pose and arm.motion_guard is old_motion
    assert (tmp_path/'approach_rejoin_completed.json').is_file()


@pytest.mark.parametrize('kind',['measured_collision','other_expanded_pair','reduced_clearance','table'])
def test_margin_rejoin_never_waives_actual_or_other_collisions(monkeypatch,kind):
    monkeypatch.setattr(bottle,'finger_table_clearance',lambda *a:.03 if kind=='table' else .1)
    expanded=SimpleNamespace(check=lambda *a,**kw:{
        'problems':['camera:can'] if kind=='other_expanded_pair' else []})
    measured=SimpleNamespace(check=lambda *a,**kw:{
        'problems':['can:link8'] if kind=='measured_collision' else [],
        'closest_arm_can_m':.001 if kind=='reduced_clearance' else .004})
    with pytest.raises(RuntimeError):resume.exit_check(np.zeros(6),expanded,measured,{'table':{}},.002)


@pytest.mark.parametrize('change',['pose','width','force','disabled','nan'])
def test_rejoin_rejects_changed_live_state(recorded,change):
    source=source_for_geometry(recorded);q=np.array(recorded['stop_deg'])
    grip={'enabled':True,'opening_mm':84.4,'effort_nm':.04}
    if change=='pose':q[0]+=.41
    if change=='width':grip['opening_mm']=83.
    if change=='force':grip['effort_nm']=.23
    if change=='disabled':grip['enabled']=False
    if change=='nan':grip['effort_nm']=float('nan')
    with pytest.raises(RuntimeError):resume.verify_live(source,q,grip)


def source_fixture(monkeypatch,tmp_path,recorded):
    monkeypatch.setattr(resume.common,'ROOT',tmp_path)
    source=tmp_path/'results/user_samples/recorded';source.mkdir(parents=True)
    plan={'pregrasp_deg':recorded['pregrasp_deg'],
          'placement':{'release_deg':[0]*6,'approach_deg':[0]*6,'retreat_deg':[0]*6}}
    values={'ERROR.json':{'error':resume.SIGNATURE,'time':100.},
            'stop_hold.json':{'arm_hold_sent':True},'geometry.json':recorded['geometry'],
            'plan.json':plan,'gripper_open_result.json':{'settled_feedback_mm':84.4}}
    for name,value in values.items():(source/name).write_text(json.dumps(value))
    np.savez(source/'observed.npz',joint_deg=np.zeros(6))
    (source/'events.jsonl').write_text(json.dumps({'phase':'moving',
        'target_mdeg':np.rint(np.array(recorded['pregrasp_deg'])*1000).astype(int).tolist()})+'\n')
    packets=[]
    for i,can_id in enumerate(('0x155','0x156','0x157')):
        pair=np.rint(np.array(recorded['stop_deg'][i*2:i*2+2])*1000).astype(int)
        data=b''.join(int(q).to_bytes(4,'big',signed=True) for q in pair).hex()
        packets.append({'can_id':can_id,'time':99.99+i*.001,'data':data,
                        'sdk_result':'SEND_MESSAGE_SUCCESS (100016)'})
    (source/'can_transmit.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in packets))
    return source


def test_source_anchor_comes_from_successful_stop_hold_commands(monkeypatch,tmp_path,recorded):
    source=source_fixture(monkeypatch,tmp_path,recorded)
    loaded=resume.load_source(source)
    assert loaded['anchor_deg']==pytest.approx(recorded['stop_deg'])


@pytest.mark.parametrize('artifact',[resume.CLAIM,'contact.json','gripper_close_commands.jsonl','lift_progress.json'])
def test_source_rejects_replay_or_started_closure(monkeypatch,tmp_path,recorded,artifact):
    source=source_fixture(monkeypatch,tmp_path,recorded);(source/artifact).write_text('{}')
    with pytest.raises(RuntimeError):resume.load_source(source)


@pytest.mark.parametrize('change',['signature','waypoint','failed_hold','old_hold'])
def test_source_rejects_other_stop_signatures_and_unproven_anchor(monkeypatch,tmp_path,recorded,change):
    source=source_fixture(monkeypatch,tmp_path,recorded)
    if change=='signature':(source/'ERROR.json').write_text(json.dumps({'error':'can:link7','time':100.}))
    if change=='waypoint':(source/'events.jsonl').write_text(json.dumps({'phase':'moving','target_mdeg':[0]*6})+'\n')
    if change in ('failed_hold','old_hold'):
        rows=[json.loads(line) for line in (source/'can_transmit.jsonl').read_text().splitlines()]
        if change=='failed_hold':rows[0]['sdk_result']='failure'
        else:rows[0]['time']=99.
        (source/'can_transmit.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(RuntimeError):resume.load_source(source)


@pytest.mark.parametrize('planning_fails,quantisation',[(False,False),(True,False),(False,True)])
def test_execute_entry_plans_before_motion_and_claims_source_once(monkeypatch,tmp_path,recorded,planning_fails,quantisation):
    source_path=source_fixture(monkeypatch,tmp_path,recorded)
    run=tmp_path/'run';run.mkdir();q=np.array(recorded['stop_deg']);actions=[]
    class Camera:
        thread=None
        quit=SimpleNamespace(set=lambda:None)
        def start(self):pass
    class Arm:
        pose_guard=motion_guard=None
        @contextlib.contextmanager
        def connection(self):yield
        def capture(self):return {},q.copy()
        def grip(self):return {'opening_mm':84.4,'effort_nm':.04,'enabled':True}
        def state(self,**kwargs):return {'joints_mdeg':np.rint(q*1000).tolist(),
                                        'timestamps':[100.,100.,100.]}
        def cancel_check(self):pass
    arm=Arm()
    monkeypatch.setattr(bottle,'CameraSource',Camera)
    monkeypatch.setattr(resume.bottle,'Controller',lambda *a:arm)
    monkeypatch.setattr(resume.common,'context',lambda *a:(None,run))
    for name in ('require_desktop_closed','check_calibration','save_frame'):
        monkeypatch.setattr(resume.common,name,lambda *a:None)
    monkeypatch.setattr(bottle,'upper_object_mask',lambda *a:None)
    def plan(*a,**kw):
        assert not actions and not (source_path/resume.CLAIM).exists()
        if planning_fails:raise RuntimeError('simulated planning failure')
        actions.append('planned')
        if quantisation:q[5]+=.307
        return {'pregrasp_deg':recorded['pregrasp_deg'],
                'grasp_deg':recorded['grasp_deg'],'placement':{}}
    monkeypatch.setattr(bottle,'plan_pick',plan)
    monkeypatch.setattr(bottle,'plan_approach_waypoints',lambda *a:{'waypoints':[]})
    def rejoin(arm,rejoin_plan,*a):
        assert actions==['planned'] and (source_path/resume.CLAIM).is_file()
        assert rejoin_plan['start_deg']==pytest.approx(q)
        actions.append('rejoin');return np.array(recorded['pregrasp_deg'])
    monkeypatch.setattr(resume,'execute_exit',rejoin)
    monkeypatch.setattr(bottle,'execute_grasp',lambda *a:actions.append('grasp_cycle'))
    failures=[]
    monkeypatch.setattr(resume.common,'fail',lambda arm,error:failures.append(str(error)))
    monkeypatch.setattr(sys,'argv',['resume','--source-run',str(source_path),'--execute'])
    code=resume.main()
    if planning_fails:
        assert code==1 and not actions and failures==['simulated planning failure']
        assert not (source_path/resume.CLAIM).exists()
    else:
        assert code==0 and actions==['planned','rejoin','grasp_cycle'] and not failures,failures
        with pytest.raises(RuntimeError):resume.load_source(source_path)
