"""Hardware-free checks for the high-table adapter in bottle_pick."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick as bottle
import bottle_high_table as high
from bottle_base_state import check_report


def config():
    return high.config_for_resume(bottle.load_config(bottle.CONFIG))


def test_native_policy_checks_measured_width_without_counting_margin_twice():
    c=config()
    g=dict(radius_m=.028665)
    assert bottle.apply_bottle_opening_policy(g,c,np.float64(.069))
    assert g['fits_gripper'] is True and g['required_opening_m']==.069
    assert g['bottle_opening_policy']=='maximum_opening_checked_sweep'
    bottle.apply_bottle_opening_policy(g,c,.057)
    assert not g['fits_gripper']
    c['bottle_opening_policy']='diameter_plus_margin'
    assert not bottle.apply_bottle_opening_policy(g,c,.069)
    assert not g['fits_gripper']


def test_feedback_never_assumes_commanded_width():
    source={}
    high.use_settled_opening(source,config(),[dict(opening_mm=w) for w in (84.4,84.5,84.5,84.5,84.5)])
    assert source['opening_m']==.069
    assert source['opening_mm']==84.5
    with pytest.raises(RuntimeError):
        high.use_settled_opening(source,config(),[dict(opening_mm=w) for w in (84.4,84.5,85.4,85.4,85.4)])


@pytest.mark.parametrize('gap,problems',[
    (.0028,['can:link7']),(.005,['can:link7','can:link8']),(.005,['camera:can'])])
def test_unsafe_rejoin_rejected_even_when_diameter_fits(gap,problems):
    g=dict(planning_object_margin_m=.003,table=dict(normal=[0,0,1],offset=-.20,edge=dict(guard_y_m=-.4)))
    source=dict(high_table_verified=True,geometry=g,prior=g)
    expanded=SimpleNamespace(check=lambda q:dict(problems=problems))
    actual=SimpleNamespace(check=lambda q:dict(problems=[],closest_arm_can_m=gap))
    with pytest.raises(RuntimeError,match='退让'):
        high.prepare_exit_scenes(source,np.zeros(6),expanded,actual)


def test_rejoin_accepts_only_padding_when_physical_separation_is_present():
    g=dict(planning_object_margin_m=.003,table=dict(normal=[0,0,1],offset=-.20,edge=dict(guard_y_m=-.4)))
    source=dict(high_table_verified=True,geometry=g,prior=g)
    expanded=SimpleNamespace(check=lambda q:dict(problems=['can:link7']))
    actual=SimpleNamespace(check=lambda q:dict(problems=[],closest_arm_can_m=.004205))
    assert high.prepare_exit_scenes(source,np.zeros(6),expanded,actual)=='link7'
    actual.check=lambda q:dict(problems=['can:link7'],closest_arm_can_m=.001)
    with pytest.raises(RuntimeError,match='退让'):
        high.prepare_exit_scenes(source,np.zeros(6),expanded,actual)


def test_resume_keeps_native_proposals_and_camera_geometry():
    c=config()
    original=bottle.load_config(bottle.CONFIG)
    for key in ('planning_camera_clearance_m','planning_object_margin_m','grasp_pitch_candidates_deg',
                'pregrasp_distance_m','minimum_pad_insertion_m'):
        assert c[key]==original[key]
    assert c['bottle_camera_clearance_check_enabled'] is True


def test_only_observation_hold_is_accepted():
    c=config()
    assert c['bottle_transfer']['stop_at_observation_transition'] is True
    assert c['bottle_parallel_open'] is False and c['lift_m']==.04
    c['bottle_transfer']['stop_at_observation_transition']=False
    with pytest.raises(RuntimeError):
        high.config_for_resume(c)


@pytest.mark.parametrize('change',[dict(stamp=4.1),dict(stamp=3.),dict(soc=29),dict(soc=101)])
def test_stale_or_invalid_power_stops(change):
    report=dict(valid=True,stamp=3.95,soc=74,delta_deg=.1)
    check_report(report,4.)
    with pytest.raises(RuntimeError):
        check_report({**report,**change},4.)


def test_opening_preview_never_consumes_claim_or_sends_motion(tmp_path,monkeypatch):
    # The preview arm has no motor API. Calling even one would fail this test.
    arm=SimpleNamespace(run=tmp_path)
    monkeypatch.setattr(high,'capture',lambda *a:[])
    monkeypatch.setattr(high,'opening_sweep',lambda *a:(np.zeros(6),{}))
    bottle.resume_high_table(arm,dict(source=tmp_path),config(),45,False,True)
    assert (tmp_path/'preview.json').exists() and not (tmp_path/high.CLAIM).exists()


def test_claim_blocks_second_opening(tmp_path,monkeypatch):
    (tmp_path/high.CLAIM).write_text('{}')
    arm=SimpleNamespace(run=tmp_path,cancel_check=lambda:None)
    monkeypatch.setattr(high,'capture',lambda *a:[])
    monkeypatch.setattr(high,'opening_sweep',lambda *a:(np.zeros(6),{}))
    with pytest.raises(FileExistsError):
        bottle.resume_high_table(arm,dict(source=tmp_path),config(),45,True,True)
