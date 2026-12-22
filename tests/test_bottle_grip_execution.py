"""Offline feedback and full-grasp acceptance tests; no device access."""
import json
import contextlib
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick


def test_operator_target_confirmation_is_only_valid_for_in_place_resume(monkeypatch):
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--execute','--confirm-target-in-gripper'])
    monkeypatch.setattr(pick,'CameraSource',lambda:pytest.fail('invalid mode must not connect a device'))
    with pytest.raises(SystemExit) as error:pick.main()
    assert error.value.code==2


def test_existing_grip_is_revalidated_at_lower_hold_effort_before_lift(monkeypatch,tmp_path):
    clock=SimpleNamespace(t=0.,commands=[],reads=0)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    def command(target,effort,*args):clock.commands.append((target,effort))
    def grip():
        clock.reads+=1
        return {'opening_mm':64.,'effort_nm':(-.69 if clock.reads==2 else -.50),
                'enabled':True,'timestamp_s':100+clock.t,'status_code':64}
    arm=SimpleNamespace(run=tmp_path,cancel_check=lambda:None,
        state=lambda:{'joints_mdeg':[0]*6},robot=SimpleNamespace(GripperCtrl=command),
        grip=grip,wait=lambda dt:setattr(clock,'t',clock.t+dt),
        event=lambda *args,**kwargs:None,touched_grip=False)
    config=pick.load_config(pick.CONFIG)
    width,evidence=pick.stabilize_existing_bottle_hold(
        arm,61.3,66.2,68.321,config,{'source_run':'fixture'})
    assert width==64. and evidence['status']=='post_contact_centering_seated'
    assert evidence['median_abs_effort_nm']==pytest.approx(.5)
    assert evidence['source_evidence']['source_run']=='fixture'
    assert clock.commands==[(61300,500)] and arm.touched_grip


def test_existing_grip_still_has_a_hard_instantaneous_force_trip(monkeypatch,tmp_path):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    arm=SimpleNamespace(run=tmp_path,cancel_check=lambda:None,
        state=lambda:{'joints_mdeg':[0]*6},
        robot=SimpleNamespace(GripperCtrl=lambda *args:None),
        grip=lambda:{'opening_mm':64.,'effort_nm':-.76,'enabled':True,
                     'timestamp_s':100+clock.t,'status_code':64},
        wait=lambda dt:setattr(clock,'t',clock.t+dt),event=lambda *args:None,
        touched_grip=False)
    with pytest.raises(RuntimeError,match='0.750'):
        pick.stabilize_existing_bottle_hold(arm,61.3,66.2,68.321,pick.load_config(pick.CONFIG))


@pytest.mark.parametrize('args',[
    ['--resume-complete-cycle'],
    ['--execute','--resume-run','unused','--resume-complete-cycle'],
])
def test_full_resume_requires_in_place_source_and_operator_confirmation(monkeypatch,args):
    monkeypatch.setattr(sys,'argv',['bottle_pick.py',*args])
    monkeypatch.setattr(pick,'CameraSource',lambda:pytest.fail('invalid resume must not connect'))
    with pytest.raises(SystemExit):pick.main()


def test_full_resume_rejects_missing_release_or_previously_used_source(tmp_path):
    config=pick.load_config(pick.CONFIG)
    with pytest.raises(RuntimeError,match='缺少'):pick.validate_complete_resume_source(tmp_path,{},config)
    plan={'placement':{'release_source':'calibrated_joint_deg',
        'release_deg':[-149.3,114.305,-112.758,1.547,22.976,0.],
        'transfer_route':{'automatic_home':True}}}
    pick.validate_complete_resume_source(tmp_path,plan,config)
    (tmp_path/'bottle_complete_resume_claim.json').write_text('{}')
    with pytest.raises(RuntimeError,match='禁止重复'):pick.validate_complete_resume_source(tmp_path,plan,config)


def test_recorded_sideways_push_is_rejected_against_preclose_anchor():
    root=Path(__file__).resolve().parents[1]/'results/user_samples/20260912_175749_bottle'
    if not (root/'close_view_012.npz').exists():pytest.skip('local RGB-D regression fixture not installed')
    def load(name):
        with np.load(root/(name+'.npz'),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    anchor=load('before_contact');after=load('close_view_012')
    g=json.loads((root/'geometry.json').read_text())
    pick.upper_object_mask(anchor,anchor['joint_deg'],g)
    with pytest.raises(pick.ObjectConsistencyError) as got:
        pick.verify_object(anchor,after,after['joint_deg'],g,median=2,p90=5)
    assert got.value.vision_evidence['matched_points']>=12
    assert got.value.vision_evidence['median_error_mm']>3.


@pytest.mark.parametrize('problem',[None,'one_finger','camera','mid_sweep'])
def test_closure_sweep_checks_both_fingers_and_forbidden_contacts(monkeypatch,problem):
    checked=[]
    class Scene:
        def __init__(self,*a,opening,**kw):self.opening=opening
        def check(self,q):
            checked.append(self.opening)
            contacts=[] if self.opening>=.069 else ['can:link7','can:link8']
            if problem=='one_finger':contacts=[x for x in contacts if x!='can:link8']
            if problem=='camera':contacts+=['camera:can']
            if problem=='mid_sweep' and .063<self.opening<.065:contacts+=['table:link7']
            return {'problems':contacts}
    monkeypatch.setattr(pick,'Scene',Scene)
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.15,'radius_m':.028}
    if problem:
        with pytest.raises(RuntimeError):pick.check_closure_geometry(np.zeros(6),g,pick.load_config(pick.CONFIG))
    else:
        rows=pick.check_closure_geometry(np.zeros(6),g,pick.load_config(pick.CONFIG))
        assert set(rows[-1]['problems'])=={'can:link7','can:link8'}
        assert max(abs(np.diff(checked)))<=.001+1e-9


@pytest.mark.parametrize('failure',[None,'contact','lift_baseline','baseline_pose','holding_lost','lift','hold'])
def test_success_requires_contact_lift_and_hold_in_order(monkeypatch,tmp_path,failure):
    stages=[];clock=SimpleNamespace(t=0.);q=np.zeros(6);baseline={'source':'after_contact'}
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *a:[])
    monkeypatch.setattr(pick,'model_pose',lambda *a:np.eye(4))
    monkeypatch.setattr(pick,'object_transform',lambda *a:np.eye(4))
    monkeypatch.setattr(pick,'solve_ik',lambda *a:q.copy())
    monkeypatch.setattr(pick,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(pick,'upper_object_mask',lambda *a:None)
    monkeypatch.setattr(pick,'save_frame',lambda *a:None)
    monkeypatch.setattr(pick,'publish',lambda *a,**kw:None)
    def stage(name):
        stages.append(name)
        if failure==name:raise RuntimeError(name)
    def close(*a):
        stage('contact');return 60.,{}
    def lift(*a):
        assert a[1] is baseline
        stage('lift');return {},{},np.array([0.,0.,.02]),[{'target_lift_mm':i} for i in (5,10,15,20)]
    def verify(*a,**kw):
        assert a[0] is baseline
        stage('hold');return {}
    monkeypatch.setattr(pick,'close_bottle',close)
    monkeypatch.setattr(pick,'lift_bottle',lift)
    monkeypatch.setattr(pick,'verify_object',verify)
    def capture():
        if 'lift' not in stages:
            stage('lift_baseline')
            if failure=='baseline_pose':return baseline,np.ones(6)
        return baseline,q.copy()
    def state(**kw):
        assert kw['holding']==60.
        if failure=='holding_lost':raise RuntimeError('holding_lost')
        return {}
    arm=SimpleNamespace(run=tmp_path,cancel_check=lambda:None,event=lambda *a:None,
                        capture=capture,state=state,grip=lambda:{},
                        wait=lambda dt:setattr(clock,'t',clock.t+dt))
    if failure:
        with pytest.raises(RuntimeError,match='位置改变' if failure=='baseline_pose' else failure):pick.execute_grasp(arm,{},q,{'radius_m':.028},pick.load_config(pick.CONFIG))
        assert not (tmp_path/'result.json').exists()
        if failure in ('contact','lift_baseline','baseline_pose','holding_lost'):assert 'lift' not in stages
    else:
        result=pick.execute_grasp(arm,{},q,{'radius_m':.028},pick.load_config(pick.CONFIG))
        assert stages==['contact','lift_baseline','lift','hold'] and clock.t>=3
        assert result['status']=='bottle_pick_verified' and result['model_lift_mm']==[0,0,20]


@pytest.mark.parametrize('args,expected',[
    ([],['recognize','plan']),
    (['--execute'],['recognize','plan','open','prepare','wrist_orientation','pregrasp','grasp','grasp_and_lift']),
    (['--execute','--stage','approach'],['recognize','plan','open','prepare','wrist_orientation','pregrasp','grasp']),
])
@pytest.mark.parametrize('direct',[False,True])
@pytest.mark.parametrize('parallel',[False,True])
@pytest.mark.parametrize('descent_step',[False,True])
def test_terminal_entry_connects_the_full_workflow(monkeypatch,tmp_path,args,expected,direct,parallel,descent_step):
    expected=list(expected)
    if direct:expected=[stage for stage in expected if stage!='prepare']
    if descent_step and '--execute' in args:expected.insert(expected.index('grasp'),'grasp_step_01')
    if parallel and '--execute' in args:
        expected=['open_start' if stage=='open' else stage for stage in expected]
        expected.insert(expected.index('grasp_step_01' if descent_step else 'grasp'),'open')
    stages=[];q=np.zeros(6);frame={'color':np.zeros((530,848,3),np.uint8)}
    class Camera:
        def __init__(self):self.quit=threading.Event();self.thread=None
        def start(self):pass
        def health(self):pass
    class Arm:
        def __init__(self,*a,**kw):pass
        @contextlib.contextmanager
        def connection(self):yield
        def capture(self):return frame,q.copy()
        def cancel_check(self):pass
        def state(self):return {'joints_mdeg':[0]*6}
        def open_empty(self,*a,**kw):
            assert kw['initial_effort_limit_nm'] is None
            assert kw['effort_mNm']==200
            stages.append('open');return 84.4
        def start_approach_opening(self,target,on_open=None):
            self.approach_opening=None;self.on_open=on_open
            stages.append('open_start')
        def finish_approach_opening(self):
            if self.approach_opening is None:
                stages.append('open');self.approach_opening=84.4
                self.on_open()
        def cancel_approach_opening(self):pass
    def recognize(*a,**kw):
        assert isinstance(kw['target_search'],pick.BottleTargetSearch)
        stages.append('recognize');return {}
    def plan(*a,**kw):
        assert kw['reference'] is frame
        stages.append('plan');return {'prepare_required':not direct,**{name+'_deg':q.tolist() for name in ('prepare','pregrasp','grasp')}}
    def approach(*a):stages.append(a[-1]);return frame,q.copy()
    monkeypatch.setattr(pick,'CameraSource',Camera)
    monkeypatch.setattr(pick,'Controller',Arm)
    monkeypatch.setattr(pick,'SynchronizedBottleController',Arm)
    monkeypatch.setattr(pick,'VisionClient',lambda:SimpleNamespace(close=lambda:None))
    monkeypatch.setattr(pick,'Viewer',lambda *a:SimpleNamespace(start=lambda:None,finish=lambda:None))
    monkeypatch.setattr(pick,'context',lambda *a:(threading.Event(),tmp_path))
    for name in ('require_desktop_closed','check_calibration','save_frame','publish','stationary_image_check','verify_object','robot_collision'):
        monkeypatch.setattr(pick,name,lambda *a,**kw:None)
    monkeypatch.setattr(pick,'recognize',recognize)
    monkeypatch.setattr(pick,'plan_pick',plan)
    waypoint_names=['wrist_orientation','pregrasp',*(['grasp_step_01'] if descent_step else []),'grasp']
    monkeypatch.setattr(pick,'plan_approach_waypoints',lambda *a,**kw:{'waypoints':[
        {'name':name,'joint_deg':q.tolist()} for name in waypoint_names]})
    monkeypatch.setattr(pick,'approach_bottle',approach)
    monkeypatch.setattr(pick,'execute_grasp',lambda *a:stages.append('grasp_and_lift'))
    config=pick.load_config(pick.CONFIG)
    config['smooth_motion_transitions']=False  # This test mocks each approach waypoint separately.
    config['grasp_table_contact_reviewed']=True  # Mocked hardware workflow only.
    config['placement']={'release_joint_deg':[-149.3,114.305,-112.758,1.547,22.976,0.]}
    monkeypatch.setattr(pick,'load_config',lambda path:config)
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--no-view',*args,
                                  *([] if parallel else ['--no-parallel-open'])])
    pick.main()
    assert stages==expected
