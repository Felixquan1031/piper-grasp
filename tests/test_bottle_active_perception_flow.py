"""Bottles only: bounded recovery orchestration with no device connections."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick


def recovery_fixture(monkeypatch,tmp_path,case='single'):
    clock=SimpleNamespace(t=0.,q=np.zeros(6))
    calls=[];moves=[];planned=[];fused=[]
    mask=np.ones((12,12),np.uint8)
    frame={'joint_deg':clock.q.copy(),'color':np.zeros((12,12,3),np.uint8),
           'timestamp_s':100.}
    selected={'bbox':[1,1,10,10],'id':'original','mask_key':'object_1',
              'category':'bottle','score':.9,'mask_score':.99}
    np.savez(tmp_path/'masks.npz',object_1=mask)
    network={'objects':[selected],'masks_path':str(tmp_path/'masks.npz')}
    rejected={'objects':[],'rejected':[{'reason':'depth uncertainty',
              'reason_code':'fit_uncertain','retryable':True}]}
    error=pick.BottleGeometryFailure(rejected,frame,mask,selected)
    class ViewPlanningFailure(RuntimeError):
        def __init__(self):self.report={'reason':'unknown_space'};super().__init__('unknown space')
    class FusionFailure(RuntimeError):
        def __init__(self):self.report={'reason':'insufficient'};super().__init__('insufficient')
    def plan(f,m,side,cal,settings,cancel):
        cancel();planned.append(side)
        if case=='blocked' or (case=='left_blocked' and side=='left'):raise ViewPlanningFailure()
        if case=='plan_stop':raise pick.StopRequested('STOP')
        if case=='timeout':clock.t=61.;cancel()
        target=np.zeros(6);target[0]=2 if side=='left' else -2
        return {'path_deg':[target.tolist()],'target_deg':target.tolist()}
    def plan_observation(f,m,cal,settings,cancel):
        result=plan(f,m,'observation_2',cal,settings,cancel)
        result.update(path_deg=[settings['observation_joint_deg']],
                      target_deg=settings['observation_joint_deg'])
        return result
    def make(f,m,cal):return {'frame':f,'mask':m}
    def associate(a,b):
        if case=='moved':raise RuntimeError('target moved')
        return {'status':'same_target'}
    def fuse(evidences,cancel):
        cancel();fused.append(len(evidences))
        if case=='exhausted':raise FusionFailure()
        return {'accepted':'fused'},{'view_count':len(evidences)}
    monkeypatch.setitem(sys.modules,'bottle_active_view',SimpleNamespace(
        validate_settings=lambda s:s,plan_lateral_view=plan,
        plan_observation_view=plan_observation,
        make_view_guard=lambda *a,**kw:lambda q:None,ViewPlanningFailure=ViewPlanningFailure))
    monkeypatch.setitem(sys.modules,'bottle_multiview',SimpleNamespace(
        make_evidence=make,associate_views=associate,fuse_views=fuse,FusionFailure=FusionFailure,
        select_associated_bottle=lambda *a,**kw:(selected,{'passed':True})))
    monkeypatch.setattr(pick.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    def recognize(f,run,*args,**kwargs):
        calls.append(f)
        search=kwargs.get('target_search')
        if search is not None:
            search.initialize(f,network,[],args[1],None)
        if len(calls)==1:raise error
        f['bottle_target_mask']=mask;f['bottle_target_bbox']=np.asarray(selected['bbox'])
        if case in ('fuse','exhausted'):
            raise pick.BottleGeometryFailure(rejected,f,mask,selected)
        if case=='fatal_geometry':
            bad={'objects':[],'rejected':[{'reason':'non-cylinder','retryable':False}]}
            raise pick.BottleGeometryFailure(bad,f,mask,selected)
        return {'accepted':'single'}
    monkeypatch.setattr(pick,'recognize',recognize)
    monkeypatch.setattr(pick,'finish_bottle_recognition',lambda f,g,*a:g)
    monkeypatch.setattr(pick,'observation_gripper',lambda *a:{'opening_mm':85.})
    def go(q,holding):
        moves.append(q.copy())
        if case=='motion_fault':raise RuntimeError('driver fault')
        clock.q=np.asarray(q).copy()
    def capture():
        clock.t+=1.
        return {**frame,'joint_deg':clock.q.copy(),'timestamp_s':100+clock.t},clock.q.copy()
    arm=SimpleNamespace(state=lambda **kw:{'joints_mdeg':(clock.q*1000).tolist()},
        cancel_check=lambda:None,go=go,capture=capture,event=lambda *a:None,
        pose_guard=None,motion_guard=None,speed=10)
    monkeypatch.setattr(pick,'go_bottle_observation',
                        lambda arm,target,holding=None:arm.go(target,holding))
    config={'actual_max_opening_m':.07,'open_feedback_mm':85.4,
        'bottle_active_perception':{'enabled':True,'total_budget_s':60.,
                                   'max_extra_views':2,'speed_percent':5}}
    def run(execute=True,pixel=None,target_search=None):
        return pick.recognize_with_view_retry(arm,frame,frame['joint_deg'],tmp_path,None,
                    config,pixel,threading.Event(),execute=execute,target_search=target_search)
    return SimpleNamespace(run=run,arm=arm,frame=frame,calls=calls,moves=moves,
                           planned=planned,fused=fused,config=config,network=network,error=error,mask=mask)


@pytest.mark.parametrize('case',['single','left_blocked','fuse'])
def test_recovery_accepts_fresh_view_and_returns_its_pose(monkeypatch,tmp_path,case):
    f=recovery_fixture(monkeypatch,tmp_path,case)
    g,frame,q=f.run()
    assert len(f.moves)==1 and frame is f.calls[-1] and frame is not f.frame
    np.testing.assert_allclose(q,frame['joint_deg'])
    assert g['accepted']==('fused' if case=='fuse' else 'single')
    assert f.fused==([2] if case=='fuse' else [])
    assert f.planned==(['left','right'] if case=='left_blocked' else ['left'])
    report=json.loads((tmp_path/'active_perception.json').read_text())
    assert report['status']=='accepted' and not report['gripper_commands']
    assert f.arm.speed==10 and f.arm.pose_guard is None and f.arm.motion_guard is None


def test_geometry_recovery_passes_disabled_quality_policy_to_fusion(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path,'fuse')
    f.config['bottle_fit_quality_check_enabled']=False
    module=sys.modules['bottle_multiview'];original=module.fuse_views;options=[]
    def fuse(evidences,cancel,**kwargs):
        options.append(kwargs)
        return original(evidences,cancel)
    monkeypatch.setattr(module,'fuse_views',fuse)
    geometry,_,_=f.run()
    assert geometry['accepted']=='fused'
    assert options==[{'require_fit_quality':False}]


@pytest.mark.parametrize('case,movement_count',[('blocked',0),('exhausted',2),
    ('moved',1),('motion_fault',1),('fatal_geometry',1),('plan_stop',0),('timeout',0)])
def test_recovery_is_bounded_and_never_moves_after_unsafe_failure(monkeypatch,tmp_path,case,movement_count):
    f=recovery_fixture(monkeypatch,tmp_path,case)
    with pytest.raises(RuntimeError):f.run()
    assert len(f.moves)==movement_count and len(f.planned)<=2
    if case in ('moved','motion_fault','fatal_geometry'):assert f.planned==['left']
    assert f.arm.speed==10 and f.arm.pose_guard is None and f.arm.motion_guard is None
    report=json.loads((tmp_path/'active_perception.json').read_text())
    assert report['status'] in ('stopped','exhausted')


@pytest.mark.parametrize('execute,pixel,enabled',[(False,None,True),(True,[4,4],True),(True,None,False)])
def test_preview_click_and_disabled_profiles_never_start_active_motion(monkeypatch,tmp_path,execute,pixel,enabled):
    f=recovery_fixture(monkeypatch,tmp_path)
    f.config['bottle_active_perception']['enabled']=enabled
    with pytest.raises(pick.BottleGeometryFailure):f.run(execute,pixel)
    assert not f.moves and not f.planned and len(f.calls)==1


def test_nonretryable_measurement_is_not_promoted_to_active_search(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path)
    err=pick.BottleGeometryFailure({'objects':[],'rejected':[{'reason':'bad model','retryable':False}]},
                                 f.frame,np.ones((12,12)),{'bbox':[1,1,10,10]})
    monkeypatch.setattr(pick,'recognize',lambda *a,**kw:(_ for _ in ()).throw(err))
    with pytest.raises(pick.BottleGeometryFailure):f.run()
    assert not f.moves and not f.planned


def test_initial_success_never_initializes_recovery(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(pick,'recognize',lambda *a,**kw:{'accepted':'initial'})
    geometry,frame,q=f.run()
    assert geometry['accepted']=='initial' and frame is f.frame
    assert not f.moves and not f.planned


def test_blocked_side_does_not_consume_the_one_remaining_capture(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path,'left_blocked')
    f.config['bottle_active_perception']['max_extra_views']=1
    f.run()
    assert f.planned==['left','right'] and len(f.moves)==1


def test_live_config_enables_geometry_recovery_with_nine_percent_side_motion():
    config=pick.load_config(pick.CONFIG)
    assert config['allow_observation_reposition'] is True
    assert config['bottle_active_perception']['enabled'] is True
    assert config['bottle_active_perception']['speed_percent']==9
    assert config['bottle_active_perception']['max_extra_views']==2
    assert config['bottle_active_perception']['target_visibility_check_enabled'] is False
    assert config['bottle_active_perception']['swept_visibility_check_enabled'] is False
    assert config['observe_joint_deg']==[-81.36,44.92,-63.78,3.10,11.29,-9.70]
    assert config['bottle_active_perception']['observation_joint_deg']==[
        -31.054,41.055,-52.400,-2.133,12.847,2.257]
    assert config['lift_speed_percent']==9


@pytest.mark.parametrize('case',['single','fuse'])
def test_accepted_view_replaces_parent_search_and_preserves_original_target(monkeypatch,tmp_path,case):
    f=recovery_fixture(monkeypatch,tmp_path,case)
    parent=pick.BottleTargetSearch()
    geometry,frame,_=f.run(target_search=parent)
    assert parent.matches(frame) and parent.view_reference['frame'] is f.frame
    assert parent.report('checking')['policy']=='active_view_locked'
    assert parent.report('checking')['selected_id']=='original'
    assert not parent.advance()
    assert geometry['target_selection']['status']=='geometry_ready'
    assert parent.recover_geometry_before_next_target is False
    if case=='fuse':
        measured=json.loads((tmp_path/'measurement.json').read_text())
        assert measured['rejected']==[] and measured['multiview']['view_count']==2


def test_blocked_view_error_keeps_actual_planning_reason(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path,'blocked')
    with pytest.raises(RuntimeError,match='补拍观察路径均未通过.*unknown space'):f.run()
    report=json.loads((tmp_path/'active_perception.json').read_text())
    assert report['failure_stage']=='view_planning'
    assert not report['motion_commanded'] and not f.moves


def test_active_view_does_not_increase_a_lower_requested_speed(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path)
    f.arm.speed=4;f.config['bottle_active_perception']['speed_percent']=9
    go=f.arm.go;speeds=[]
    def observed_go(target,holding):
        speeds.append(f.arm.speed);return go(target,holding)
    f.arm.go=observed_go
    f.run()
    assert speeds==[4] and f.arm.speed==4


def test_taught_second_view_replaces_automatic_lateral_search(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path)
    target=[-27.651,64.594,-24.246,7.803,-49.024,.335]
    f.config['bottle_active_perception']['observation_joint_deg']=target
    old_speed=f.arm.speed
    geometry,frame,q=f.run()
    assert f.planned==['observation_2'] and len(f.moves)==1
    np.testing.assert_allclose(f.moves[0],target)
    np.testing.assert_allclose(q,target)
    assert geometry['accepted']=='single' and frame is f.calls[-1]
    assert f.arm.speed==old_speed and f.arm.pose_guard is None
    report=json.loads((tmp_path/'active_perception.json').read_text())
    assert report['observation_mode']=='configured_second_view'
    assert report['policy']=='first_observation_then_independent_second_observation'
    assert report['cross_view_association_required'] is False
    assert report['cross_view_fusion_enabled'] is False
    assert report['accepted_view'].endswith('01_observation_2')


def test_blocked_taught_second_view_does_not_try_unconfigured_sides(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path,'blocked')
    f.config['bottle_active_perception']['observation_joint_deg']=[0,2,-2,0,0,0]
    with pytest.raises(RuntimeError,match='observation_2.*unknown space'):f.run()
    assert f.planned==['observation_2'] and not f.moves
    report=json.loads((tmp_path/'active_perception.json').read_text())
    assert not report['motion_commanded'] and report['failure_stage']=='view_planning'


def test_configured_second_view_is_unused_when_initial_geometry_succeeds(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path)
    f.config['bottle_active_perception']['observation_joint_deg']=[0,2,-2,0,0,0]
    monkeypatch.setattr(pick,'recognize',lambda *a,**kw:{'accepted':'initial'})
    geometry,frame,q=f.run()
    assert geometry['accepted']=='initial' and frame is f.frame
    assert not f.moves and not f.planned


def test_geometry_recovery_enable_does_not_restore_legacy_single_joint_search(monkeypatch,tmp_path):
    f=recovery_fixture(monkeypatch,tmp_path)
    f.config['allow_observation_reposition']=True
    f.config['observe_joint_deg']=[-31.,41.,-52.,-2.,13.,2.]
    monkeypatch.setattr(pick,'recognize',lambda *a,**kw:(_ for _ in ()).throw(pick.NoBottleDetected('no bottle')))
    with pytest.raises(pick.NoBottleDetected):f.run()
    assert not f.moves and not f.planned
    assert json.loads((tmp_path/'view_retry.json').read_text())['motion_commanded'] is False


@pytest.mark.parametrize('method',pick.HEIGHT_ENVELOPE_METHODS)
def test_manual_height_crosscheck_treats_fused_height_as_bound_not_exact(method):
    g={'height_m':.140,'bottom_center_m':[.4,0,0],'axis':[0,0,1],
       'height_estimation':{'method':method,'height_lower_bound_m':.140,'height_upper_bound_m':.195}}
    config={'verified_bottle_height_m':.170,'verified_bottle_height_uncertainty_m':.010,
            'verified_bottle_height_source':'same bottle measured by operator'}
    result=pick.apply_verified_bottle_height(g,config)
    assert result['height_m']==.170 and result['collision_height_m']==pytest.approx(.180)
    assert result['height_estimation']['rgbd_height_envelope']['method']==method
