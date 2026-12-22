"""Recorded-frame regressions for body-only bottle grasp selection; no CAN."""
import json
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick
import bottle_perception
from grasp_preference import rank_middle_candidates


def recorded_measurement(name):
    run=ROOT/'results/user_samples'/f'20260922_{name}_bottle'
    if not (run/'observed.npz').exists():pytest.skip('recorded RGB-D frame not installed')
    with np.load(run/'observed.npz') as archive:frame={key:archive[key] for key in archive.files}
    network=json.loads((run/'network/network.json').read_text())
    bottle=next(item for item in network['objects'] if item['category']=='bottle')
    with np.load(run/'network/masks.npz') as archive:mask=archive[bottle['mask_key']].copy()
    result=bottle_perception.measure_scene(frame,bottle_pick.guard.camera(frame['joint_deg']),
        [{'bbox':bottle['bbox'],'confidence':bottle['score']}],object_mask=mask)
    assert len(result['objects'])==1, result['rejected']
    return result['objects'][0]


@pytest.mark.parametrize('name',('151340','151951','152149'))
def test_recorded_bottle_body_does_not_require_flat_cap_depth(name):
    geometry=recorded_measurement(name)
    assert geometry['height_estimation']['method']=='rgb_mask_cylinder_height_envelope'
    assert geometry['collision_height_m']>=geometry['height_m']
    assert geometry['silhouette_diagnostics']['depth_agreement_fraction']>.9
    assert .053<2*geometry['radius_m']<.058
    bottom=np.asarray(geometry['bottom_center_m']);axis=np.asarray(geometry['axis'])
    heights=[float((np.asarray(center)-bottom)@axis) for center in geometry['grip_centers_m']]
    assert any(.070<=height<=.100 for height in heights)
    assert geometry['grip_band_evidence']
    assert all(item['points']>=40 and min(item['slice_points'])>=6
               for item in geometry['grip_band_evidence'])


def test_absolute_body_height_policy_ignores_uncertain_cap_height():
    config={**bottle_pick.load_config(bottle_pick.CONFIG),
            'tcp_m':[0,0,0],'grasp_standoff_m':0.,'grasp_height_range_m':[.070,.100]}
    def candidate(height):
        pose=np.eye(4);pose[2,3]=height
        return {'T_base_flange':pose}
    candidates=[candidate(.085),candidate(.140)]
    for height in (.170,.230):
        geometry={'bottom_center_m':[0,0,0],'axis':[0,0,1],'height_m':height}
        ranked,report=rank_middle_candidates(candidates,geometry,config)
        assert report['height_mode']=='absolute_m'
        assert report['allowed_body_band_m']==[.070,.100]
        assert ranked[0]['grasp_location']['in_allowed_body_band']
        assert not ranked[1]['grasp_location']['in_allowed_body_band']


def test_physical_height_only_replaces_wide_rgb_envelope_when_cross_checked():
    geometry=recorded_measurement('152149')
    config={'verified_bottle_height_m':.180,
            'verified_bottle_height_uncertainty_m':.002,
            'verified_bottle_height_source':'test ruler reading'}
    verified=bottle_pick.apply_verified_bottle_height(geometry,config)
    assert verified['height_m']==pytest.approx(.180)
    assert verified['collision_height_m']==pytest.approx(.182)
    assert verified['height_estimation']['method']=='verified_physical_height_with_rgbd_crosscheck'
    assert geometry['height_estimation']['method']=='rgb_mask_cylinder_height_envelope'
    with pytest.raises(RuntimeError,match='不一致'):
        bottle_pick.apply_verified_bottle_height(geometry,{**config,'verified_bottle_height_m':.155})


def test_reported_table_contact_blocks_cycle_before_homing(monkeypatch,tmp_path):
    source=ROOT/'tools/pick_and_place/bottle_cycle.py'
    spec=importlib.util.spec_from_file_location('bottle_cycle_contact_interlock_test',source)
    cycle=importlib.util.module_from_spec(spec);spec.loader.exec_module(cycle)
    blocked=tmp_path/'blocked.json'
    blocked.write_text(json.dumps({'grasp_table_contact_reviewed':False}))
    monkeypatch.setattr(cycle,'load_config',lambda path:{'task_config_path':blocked,
                                                        'planning_timeout_s':120.,'headless':True})
    monkeypatch.setattr(cycle,'run',lambda command:pytest.fail('interlock must precede all subprocesses'))
    with pytest.raises(RuntimeError,match='碰桌'):
        cycle.main(['--execute','--config',str(ROOT/'unused.json')])


def test_recorded_async_j5_lag_is_eliminated_by_staged_bottle_route():
    run=ROOT/'results/user_samples/20260922_155829_bottle'
    if not (run/'joint_motion.jsonl').exists():pytest.skip('recorded motion trace not installed')
    g=json.loads((run/'geometry.json').read_text())
    plan=json.loads((run/'plan.json').read_text())
    config={**bottle_pick.load_config(bottle_pick.CONFIG),'bottle_motion_profile':'staged'}
    scene=bottle_pick.Scene(bottle_pick.guard.CAL,[10,10,.01],opening=.07,
                              gripper_offset_m=[0,.0027,0])
    target=np.rint(np.asarray(plan['pregrasp_deg'])*1000).astype(int)
    trace=[json.loads(line) for line in (run/'joint_motion.jsonl').read_text().splitlines()]
    actual=[np.asarray(row['actual_mdeg'])/1000 for row in trace
            if np.max(abs(np.asarray(row['target_mdeg'])-target))<1]
    assert actual
    assert min(bottle_pick.finger_table_clearance(scene,q,g['table']) for q in actual)<0
    route=bottle_pick.plan_approach_waypoints(np.asarray(plan['initial_deg']),
            plan['pregrasp_deg'],plan['grasp_deg'],g,config)
    names=[row['name'] for row in route['waypoints']]
    assert names[0]=='wrist_orientation'
    assert names.index('pregrasp')<names.index('grasp')
    # A stricter live-matched object margin may require orientation alignment
    # before descent; that does not remove the J5-before-shoulder staging.
    for row in route['waypoints'][:names.index('pregrasp')]:
        assert row['joint_deg'][1:3]==pytest.approx(np.asarray(plan['initial_deg'])[1:3])
    assert route['minimum_finger_table_clearance_m']>=.040
    assert len(route['waypoints'])>=3


def test_resume_requires_unchanged_pose_opening_and_bottle_depth():
    run=ROOT/'results/user_samples/20260922_155829_bottle'
    if not (run/'error_frame.npz').exists():pytest.skip('recorded grasp frame not installed')
    geometry,plan,motion,failure,reference=bottle_pick.load_resume_evidence(run)
    current={key:value.copy() if hasattr(value,'copy') else value
             for key,value in reference.items()}
    q=reference['joint_deg'].copy()
    opening=failure['last_feedback']['opening_mm']
    evidence=bottle_pick.verify_resume_frame(reference,current,q,geometry,opening,opening)
    assert evidence['matched_bottle_pixels']>3000
    with pytest.raises(RuntimeError,match='姿态已改变'):
        bottle_pick.verify_resume_frame(reference,current,q+np.array([0,0,0,0,.5,0]),
                                        geometry,opening,opening)
    with pytest.raises(RuntimeError,match='开口已改变'):
        bottle_pick.verify_resume_frame(reference,current,q,geometry,opening-2,opening)
    current['depth']=current['depth']+.04
    with pytest.raises(RuntimeError,match='画面或深度已改变'):
        bottle_pick.verify_resume_frame(reference,current,q,geometry,opening,opening)


def test_recorded_close_range_depth_can_use_explicit_operator_confirmation():
    source=ROOT/'results/user_samples/20260922_155829_bottle'
    live=ROOT/'results/user_samples/20260922_163300_bottle/resume_current.npz'
    if not live.exists():pytest.skip('recorded near-field resume frame not installed')
    g,plan,motion,failure,reference=bottle_pick.load_resume_evidence(source)
    with np.load(live) as archive:current={key:archive[key] for key in archive.files}
    q=current['joint_deg'];opening=failure['last_feedback']['opening_mm']
    with pytest.raises(RuntimeError,match='有效深度不足'):
        bottle_pick.verify_resume_frame(reference,current,q,g,opening,opening)
    c={**bottle_pick.load_config(bottle_pick.CONFIG),'bottle_motion_profile':'staged'}
    result=bottle_pick.verify_operator_confirmed_resume(reference,q,g,c,opening,opening)
    assert result['verification']=='operator_confirmed_target_between_jaws'
    assert result['visual_depth_verified'] is False
    assert result['finger_table_clearance_mm']>40
    with pytest.raises(RuntimeError,match='姿态已改变'):
        bottle_pick.verify_operator_confirmed_resume(reference,q+.5,g,c,opening,opening)
    with pytest.raises(RuntimeError,match='开口已改变'):
        bottle_pick.verify_operator_confirmed_resume(reference,q,g,c,opening-2,opening)
    elevated_table={**g,'table':{**g['table'],'offset':g['table']['offset']-.1}}
    with pytest.raises(RuntimeError,match='净空检查未通过'):
        bottle_pick.verify_operator_confirmed_resume(reference,q,elevated_table,c,opening,opening)


def test_recorded_resume_lift_raises_before_wrist_can_dip_the_bottle():
    source=ROOT/'results/user_samples/20260922_155829_bottle'
    live=ROOT/'results/user_samples/20260922_163300_bottle/resume_current.npz'
    if not live.exists():pytest.skip('recorded near-field resume frame not installed')
    g,_,_,_,_=bottle_pick.load_resume_evidence(source)
    with np.load(live) as archive:q=archive['joint_deg']
    c={**bottle_pick.load_config(bottle_pick.CONFIG),'bottle_motion_profile':'staged'}
    route=bottle_pick.plan_guarded_lift(q,g,c)
    clear=np.asarray(route['waypoints'][0]['joint_deg'])
    assert np.flatnonzero(abs(clear-q)>1e-8).tolist()==[1]
    attached=np.asarray(route['T_flange_object'])
    old_async=q.copy();old_async[3:]=np.asarray(route['lift_deg'])[3:]
    assert bottle_pick.attached_bottle_table_clearance(old_async,attached,g)<-.020
    assert route['second_leg_minimum_support_clearance_m']>.020
    heights=[bottle_pick.attached_bottle_table_clearance(w,attached,g)
             for w in bottle_pick.segment(q,clear)]
    assert np.all(np.diff(heights)>0)
    assert heights[-1]>.040


def test_guarded_lift_executes_two_legs_with_live_geometry_guard(tmp_path):
    source=ROOT/'results/user_samples/20260922_155829_bottle'
    live=ROOT/'results/user_samples/20260922_163300_bottle/resume_current.npz'
    if not live.exists():pytest.skip('recorded near-field resume frame not installed')
    g,_,_,_,_=bottle_pick.load_resume_evidence(source)
    with np.load(live) as archive:q=archive['joint_deg']
    current=q.copy();commands=[];c={**bottle_pick.load_config(bottle_pick.CONFIG),
                                    'bottle_motion_profile':'staged'}
    arm=SimpleNamespace(run=tmp_path,pose_guard=None,motion_guard=None,
                        cancel_check=lambda:None,event=lambda *a,**kw:None)
    def go(target,holding):
        assert holding==67. and arm.motion_guard is not None
        for actual in bottle_pick.segment(current,target,spacing=1.):
            arm.motion_guard(actual)
        commands.append(target.copy());current[:]=target
    arm.go=go
    arm.state=lambda **kw:{'joints_mdeg':np.rint(current*1000).astype(int).tolist()}
    relative,flow,displacement,steps=bottle_pick.lift_bottle_direct(arm,{},q,67.,g,c)
    assert len(commands)==2 and np.flatnonzero(abs(commands[0]-q)>1e-8).tolist()==[1]
    assert displacement[2]==pytest.approx(.040,abs=.0015)
    assert arm.motion_guard is None and arm.pose_guard is None
    assert steps[0]['lift_motion_policy']=='j2_clearance_then_wrist_alignment'
