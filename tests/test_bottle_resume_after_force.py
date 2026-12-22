"""Offline checks for the bounded post-force-stop bottle continuation."""
import sys
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_resume_after_force as resume


def recorded_source():
    source=ROOT/'results/user_samples/20260923_122915_bottle'
    if not (source/'gripper_close_failure.json').exists():
        pytest.skip('recorded force-stop fixture not installed')
    if (source/resume.CLAIM).exists():
        pytest.skip('physical continuation has already claimed the recorded run')
    return resume.checked_source(source)


def test_recorded_force_stop_has_centering_evidence_and_full_safe_route():
    source=recorded_source();config=resume.effective_config(source,ROOT/'tests/fixtures/bottle_low_v2_config.json')
    report=resume.offline_plan(source,config)
    assert source['force_stop_peak_nm']==pytest.approx(.69)
    assert report['recorded_centered_median_effort_nm']==pytest.approx(.617)
    assert report['lower_hold_effort_mNm']==500
    assert report['lift']['waypoints'][0]['name']=='raise_clearance'
    assert report['transfer']['preparation_search']['selected_j2_deg']==72
    assert report['transfer']['minimum_support_clearance_m']>.010
    assert report['transfer']['automatic_home']


def test_live_resume_requires_same_grasp_pose_and_bounded_opening():
    source=recorded_source()
    grip={'enabled':True,'opening_mm':65.8,'effort_nm':-.097}
    evidence=resume.verify_live(source,source['joint_deg']+[.1,0,0,0,0,0],grip)
    assert evidence['joint_max_change_deg']==pytest.approx(.1)
    with pytest.raises(RuntimeError,match='0.5°'):
        resume.verify_live(source,source['joint_deg']+[.6,0,0,0,0,0],grip)
    with pytest.raises(RuntimeError,match='夹爪反馈'):
        resume.verify_live(source,source['joint_deg'],{**grip,'opening_mm':70.})
