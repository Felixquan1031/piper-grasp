"""Run the task dispatcher without an arm, CAN, camera or battery."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_high_table_start as ht
import high_table_task as task
from bottle_controller import GRIPPER_STALE
from bottle_high_table_geometry import PatchClearanceError
from common import StopRequested


@pytest.fixture
def arm(tmp_path):
    return SimpleNamespace(run=tmp_path,event=lambda *a,**k:None)


@pytest.mark.parametrize('phase,error,code',[
    ('near_plan',task.PlanRejected('任意文字'),'planning'),
    ('return_review',RuntimeError(GRIPPER_STALE),'stale'),
    ('lift',PatchClearanceError('local geometry'),'clearance'),
    ('closing',RuntimeError('drive fault'),'error'),
    ('grasp_review',StopRequested('stop'),'cancelled')])
def test_stop_uses_phase_and_typed_reason(arm,phase,error,code):
    with pytest.raises(type(error)):
        with task.attempt(arm,True):
            task.stage(arm,phase)
            raise error
    record=task.read_task(arm.run)
    assert record['reason']==code and record['stage']==phase
    assert task.stopped_at(arm.run,phase)==(code!='cancelled')
    assert not task.stopped_at(arm.run,'return')
    assert not hasattr(arm,'battery_check') and arm.additional_scene_check is None
    (arm.run/'STOP').touch()
    assert not task.stopped_at(arm.run,phase)


@pytest.mark.parametrize('entry',['resume_at_grasp','resume_at_pregrasp','new'])
def test_entry_does_not_fall_through(arm,monkeypatch,entry):
    actions=[]
    origin=arm.run/'source'
    origin.mkdir()
    (origin/'task.json').write_text(json.dumps(dict(task_id='original')))
    args=SimpleNamespace(prepare_closed_view=False,execute=True,stage='grasp',gpu_view_reference=None,
                         resume_at_grasp=None,resume_at_pregrasp=None,reviewed_return_patch='abc',
                         confirm_single_bottle=True,reobserve_from=None,restore_empty_look=False,planning_timeout=10)
    if entry!='new':setattr(args,entry,origin)
    monkeypatch.setattr(ht,'resume_aligned',lambda *a:actions.append('aligned'))
    monkeypatch.setattr(ht,'observe',lambda *a:actions.append('observe') or [{}])
    monkeypatch.setattr(ht,'pick',lambda *a,**kw:actions.append('near' if kw.get('stopped') else 'pick'))
    client=SimpleNamespace(analyze_bottle=lambda *a,**kw:actions.append('detect') or dict(objects=[]))
    arm.cancel_check=lambda:None
    with task.attempt(arm,True,origin):
        ht.run_task(arm,{},args,client,False)
    assert actions==dict(resume_at_grasp=['aligned'],resume_at_pregrasp=['near'],
                         new=['observe','detect','pick'])[entry]
    item=task.read_task(arm.run)
    assert item['status']=='completed' and item['task_id']=='original'
    assert not task.stopped_at(arm.run,item['stage'])


def test_preview_has_no_live_monitor(arm,monkeypatch):
    assert not hasattr(task,'monitor')
    with task.attempt(arm,False):
        task.stage(arm,'localize')
    assert task.read_task(arm.run)['status']=='preview'
    assert not task.stopped_at(arm.run,'localize')


def test_static_camera_and_jaw_are_retried_as_one_observation(arm):
    frames=iter([1,2])
    def grip():
        if not getattr(arm,'retried',False):
            arm.retried=True
            raise RuntimeError(GRIPPER_STALE)
        return 'fresh'
    arm.capture=lambda:(next(frames),'same pose')
    arm.grip=grip
    arm.wait=lambda dt:None
    arm.cancel_check=lambda:None
    assert ht.ht.stationary_snapshot(arm)==(2,'same pose','fresh')


def test_gpu_proof_is_not_tied_to_clearance_exception():
    proposal=dict(generator='graspgenx',model_index=12)
    plan=dict(motion_planner=dict(backend='curobo'),grasp_proposal=proposal)
    receipt=dict(near=True,origin='workstation',host_audit=dict(proposal=proposal))
    ht.ht.gpu_proof(plan,receipt)
    with pytest.raises(RuntimeError):
        ht.ht.gpu_proof(plan,receipt,near=False)
    with pytest.raises(RuntimeError):
        ht.ht.gpu_proof(dict(plan,motion_planner=dict(backend='native')),receipt)


def test_full_pick_has_no_duplicate_reviews_or_extra_jaw_motion(arm,monkeypatch):
    import numpy as np
    import high_table_gpu as gpu
    actions=[]
    grip=dict(opening_mm=84.5,enabled=True,effort_nm=0.)
    q=ht.LOOK.copy()
    frame=dict(joint_deg=q)
    arm.grip=lambda:grip
    arm.cancel_check=lambda:None
    arm.state=lambda **kwargs:dict(joints_mdeg=q*1000)
    arm.bottle_motion_checks='endpoint_only'
    arm.open_empty=lambda *a,**kw:pytest.fail('already open')
    arm.open_empty_steps=arm.open_empty
    c=ht.configuration(ht.bp.load_config(ht.bp.CONFIG),9)
    c['gpu_high_table_socket']='offline'
    monkeypatch.setattr(ht,'localize',lambda *a:({'reference_roi':[]},[]))
    monkeypatch.setattr(ht,'view_plan',lambda *a:(lambda pose:None,None,{}))
    monkeypatch.setattr(ht,'stationary_start',lambda *args:q)
    monkeypatch.setattr(ht,'empty_window',lambda *a:dict(samples=[grip]*10))
    def plan(*args,near=False):
        actions.append('plan_near' if near else 'plan_far')
        names=['pregrasp','grasp'] if near else ['pregrasp']
        return dict(approach_route=dict(waypoints=[dict(name=k,joint_deg=q) for k in names])),object()
    monkeypatch.setattr(ht,'plan_pick',plan)
    monkeypatch.setattr(ht,'verify_target',lambda *a:actions.append(a[-1]) or (frame,q))
    monkeypatch.setattr(gpu,'recheck',lambda *a:(np.array([q,q]),[]))
    def approach(*a,**kw):
        assert kw['checked_gpu_path'] is False and len(kw['trajectory'])==2
        actions.append(a[-1])
    monkeypatch.setattr(ht.bp,'approach_bottle',approach)
    monkeypatch.setattr(ht,'capture_scene',lambda *a,**kw:[frame])
    monkeypatch.setattr(ht,'relocate',lambda *a,**kw:({},None))
    monkeypatch.setattr(ht.ht,'verify_stationary',lambda *a:pytest.fail('duplicate review'))
    monkeypatch.setattr(ht.ht,'finish_aligned',lambda *a,**kw:actions.append('finish'))
    with task.attempt(arm,True):
        ht.pick(arm,c,[frame],True,30)
    assert actions==['plan_far','pregrasp','plan_near','pregrasp','grasp','finish']
