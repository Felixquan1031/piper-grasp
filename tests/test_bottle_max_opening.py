"""Maximum-opening bottle commissioning, without camera or CAN access."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import bottle_pick as pick
import bottle_resume_release as transfer
from bottle_planning import grasp_candidates


def recorded_geometry():
    run=ROOT/'results/user_samples/20260930_145521_bottle'
    if not (run/'measurement.json').exists():pytest.skip('recorded bottle unavailable')
    geometry=json.loads((run/'measurement.json').read_text())['objects'][0]
    with np.load(run/'observed.npz') as z:frame={key:z[key] for key in z.files}
    obj=next(o for o in json.loads((run/'network/network.json').read_text())['objects']
             if o['category']=='bottle')
    with np.load(run/'network/masks.npz') as z:mask=z[obj['mask_key']].copy()
    return geometry,frame,obj,mask


def test_full_opening_admits_planning_without_shrinking_bottle_or_hardware_limit(tmp_path):
    geometry,frame,obj,mask=recorded_geometry();radius=geometry['radius_m']
    config=pick.load_config(pick.CONFIG);measured={'objects':[geometry]}
    result=pick.finish_bottle_recognition(frame,geometry,tmp_path,config,obj,mask,measured)
    assert result['radius_m']==radius
    assert result['required_opening_m']==.070 and result['fits_gripper']
    assert measured['opening_policy']['diameter_plus_margin_m']>.070
    assert measured['opening_policy']['status']=='requires_full_opening_mesh_check'
    assert measured['opening_policy']['full_path_and_closure_checks_still_required']


@pytest.mark.parametrize('diameter',[.070,.072])
def test_max_opening_still_rejects_bottles_that_cannot_fit(tmp_path,diameter):
    g,frame,obj,mask=recorded_geometry();g['radius_m']=diameter/2
    with pytest.raises(RuntimeError,match='不小于实际最大开口'):
        pick.finish_bottle_recognition(frame,g,tmp_path,pick.load_config(pick.CONFIG),
                                      obj,mask,{'objects':[g]})


@pytest.mark.parametrize('problem',['open_collision','camera','table','one_finger',None])
def test_max_opening_never_skips_full_closure_sweep(monkeypatch,problem):
    seen=[]
    class Scene:
        def __init__(self,*args,opening,**kwargs):
            self.opening=opening
            assert kwargs['can_radius_margin']==.003
        def check(self,q):
            seen.append(self.opening)
            contacts=[] if self.opening>=.068 else ['can:link7','can:link8']
            if problem=='open_collision' and self.opening==.070:contacts=['can:link7']
            if problem=='camera':contacts+=['camera:can']
            if problem=='table' and .052<self.opening<.055:contacts+=['table:link8']
            if problem=='one_finger':contacts=[v for v in contacts if v!='can:link8']
            return {'problems':contacts,'camera_can_clearance_m':.012}
    monkeypatch.setattr(pick,'Scene',Scene)
    monkeypatch.setattr(pick,'predict_two_pad_contact_opening',lambda *args:{
        'contact_opening_m':.057,'minimum_sweep_opening_m':.047})
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.17,'radius_m':.0306,
       'bottle_opening_policy':'maximum_opening_checked_sweep'}
    if problem:
        with pytest.raises(RuntimeError):pick.check_closure_geometry(np.zeros(6),g,pick.load_config(pick.CONFIG))
        assert 'grasp_contact_geometry' not in g
    else:
        rows=pick.check_closure_geometry(np.zeros(6),g,pick.load_config(pick.CONFIG))
        assert seen[0]==.070 and seen[-1]==.047
        assert max(abs(np.diff(seen)))<=.001+1e-9
        assert set(rows[-1]['problems'])=={'can:link7','can:link8'}
        assert g['grasp_contact_geometry']['contact_opening_m']==.057


def test_axis_aligned_fingers_are_orthogonal_to_measured_bottle_axis():
    g,_,_,_=recorded_geometry();g['fits_gripper']=True;g['required_opening_m']=.070
    candidates=grasp_candidates(g,pick.guard.CAL,pitches=(15,20),align_to_object_axis=True)
    assert candidates
    for row in candidates:
        pose=row['T_base_flange'];r=pose[:3,:3]
        np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-12)
        assert np.linalg.det(r)==pytest.approx(1)
        assert abs(r[:,1]@np.asarray(g['axis']))<1e-12


def test_default_candidate_alignment_remains_the_legacy_horizontal_closing_axis():
    g,_,_,_=recorded_geometry();g['fits_gripper']=True;g['required_opening_m']=.070
    for row in grasp_candidates(g,pick.guard.CAL,pitches=(20,)):
        assert row['T_base_flange'][2,1]==0


def test_extended_low_preparation_family_is_opt_in_and_bounded():
    config=pick.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json");original=copy.deepcopy(config)
    values,margin=transfer.preparation_candidates(config)
    assert values.tolist()==[80,76,72,68,64,60,56] and margin==.020
    assert config==original
    config['bottle_transfer'].pop('minimum_prepare_j2_deg')
    with pytest.raises(ValueError,match='70–85'):
        transfer.preparation_candidates(config)
    for value in (54,71,float('nan'),True):
        with pytest.raises(ValueError):transfer.minimum_preparation_angle({'minimum_prepare_j2_deg':value})


def test_recorded_pose_contact_opening_is_not_the_widest_bottle_diameter():
    path=ROOT/'results/bottle_max_open_validation_20260930/plan.json'
    if not path.exists():pytest.skip('validated grasp unavailable')
    g,_,_,_=recorded_geometry();q=np.array(json.loads(path.read_text())['grasp_deg'])
    config=pick.load_config(pick.CONFIG);config['minimum_pad_insertion_m']=0.
    result=pick.predict_two_pad_contact_opening(q,g,config)
    assert .055<result['contact_opening_m']<.059
    assert result['contact_opening_m']<2*g['radius_m']
    assert result['minimum_sweep_opening_m']<result['contact_opening_m']
    assert result['not_a_physical_contact_confirmation'] is True


def test_original_32_mm_pose_is_rejected_as_a_shallow_tip_grasp():
    source=ROOT/'results/user_samples/20260930_160220_bottle'
    if not (source/'geometry.json').exists():pytest.skip('recorded failure unavailable')
    g=json.loads((source/'geometry.json').read_text())
    q=np.array(json.loads((source/'grasp_motion.json').read_text())['actual_deg'])
    with pytest.raises(RuntimeError,match='拒绝浅抓'):
        pick.predict_two_pad_contact_opening(q,g,pick.load_config(pick.CONFIG))


def test_corrected_grasp_places_bottle_axis_inside_both_finger_spans():
    source=ROOT/'results/bottle_deep_grasp_validation_20260930'
    if not (source/'plan.json').exists():pytest.skip('deep grasp offline plan unavailable')
    plan=json.loads((source/'plan.json').read_text());g=json.loads((source/'geometry.json').read_text())
    config=pick.load_config(pick.CONFIG);config['minimum_pad_insertion_m']=.008
    result=pick.predict_two_pad_contact_opening(np.array(plan['grasp_deg']),g,config)
    assert result['pad_insertion_geometry']['pad_insertion_m']>=.008
    assert result['contact_opening_m']>=2*g['radius_m']-.002


@pytest.mark.parametrize('key,value',[
    ('minimum_pad_insertion_m',True),('minimum_pad_insertion_m',.016),
    ('minimum_pad_insertion_m',float('nan')),('pregrasp_distance_m',.009),
    ('pregrasp_distance_m',.081),('pregrasp_distance_m',True)])
def test_insertion_and_approach_distances_are_bounded(tmp_path,key,value):
    c=json.loads(pick.CONFIG.read_text());c[key]=value
    source=tmp_path/'config.json';source.write_text(json.dumps(c))
    with pytest.raises(ValueError):pick.load_config(source)


@pytest.mark.parametrize('policy,offset,valid',[
    ('diameter_plus_margin',.012,True),('diameter_plus_margin',.013,False),
    ('maximum_opening_checked_sweep',.040,True),('maximum_opening_checked_sweep',.041,False),
    ('skip_collision',.012,False),
])
def test_grasp_offset_and_opening_policy_are_explicitly_bounded(tmp_path,policy,offset,valid):
    c=json.loads(pick.CONFIG.read_text());c.update(bottle_opening_policy=policy,grasp_standoff_m=offset)
    source=tmp_path/'config.json';source.write_text(json.dumps(c))
    if valid:assert pick.load_config(source)['grasp_standoff_m']==offset
    else:
        with pytest.raises(ValueError):pick.load_config(source)
