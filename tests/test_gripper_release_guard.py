"""Release evidence, noise rejection and confirmed failures without devices."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import gripper_release_guard as guard
import bottle_resume_release as release


@pytest.fixture
def clock(monkeypatch):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(guard.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(guard.time,'time',lambda:100.+clock.t)
    return clock


def feedback(clock,*,opening=84.9,effort=.05,stamp=None):
    return {'opening_mm':opening,'effort_nm':effort,'timestamp_s':100.+clock.t if stamp is None else stamp,
            'enabled':True,'status_code':64}


def test_one_force_spike_recovers_with_open_jaws(clock):
    monitor=guard.ReleaseOpeningMonitor(85.4)
    monitor.update(feedback(clock))
    clock.t=.02
    assert monitor.update(feedback(clock,effort=.4))['status']=='pending'
    clock.t=.04
    report=monitor.update(feedback(clock))
    assert report['status']=='clear' and report['recovered']


def test_sustained_effort_is_confirmed_even_with_jaws_still_open(clock):
    monitor=guard.ReleaseOpeningMonitor(85.4)
    for stamp in (0.,.08,.16,.24):
        clock.t=stamp
        assert monitor.update(feedback(clock,effort=-.24))['status']=='pending'
    clock.t=.32
    with pytest.raises(guard.ReleaseFeedbackError) as caught:
        monitor.update(feedback(clock,effort=-.24))
    report=caught.value.release_evidence
    assert report['reason_code']=='sustained_empty_gripper_effort'
    assert report['gripper']['opening_mm']==84.9
    assert report['pending']['effort']['samples']==5
    assert len(report['recent_samples'])==5


@pytest.mark.parametrize('effort',[.05,.24])
def test_opening_loss_requires_shorter_confirmation_and_new_samples(clock,effort):
    monitor=guard.ReleaseOpeningMonitor(85.4)
    for stamp in (0.,.08):
        clock.t=stamp
        assert monitor.update(feedback(clock,opening=70.,effort=effort))['status']=='pending'
    clock.t=.16
    with pytest.raises(guard.ReleaseFeedbackError) as caught:
        monitor.update(feedback(clock,opening=70.,effort=effort))
    assert caught.value.release_evidence['reason_code']=='opening_not_maintained'


def test_duplicate_device_frames_do_not_count_as_continuous_opening_loss(clock):
    monitor=guard.ReleaseOpeningMonitor(85.4)
    row=feedback(clock,opening=70.)
    monitor.update(row)
    for stamp in (.05,.10,.16,.20,.25):
        clock.t=stamp
        report=monitor.update(row)
        assert not report['new_feedback']
        assert report['pending']['opening']=={'samples':1,'duration_s':0.}


def test_polling_gap_resets_sustained_evidence(clock):
    monitor=guard.ReleaseOpeningMonitor(85.4)
    monitor.update(feedback(clock,effort=.24))
    clock.t=.4
    row=monitor.update(feedback(clock,effort=.24))
    assert row['status']=='pending' and row['pending']['effort']['samples']==1


@pytest.mark.parametrize('fault',['disabled','driver','opening_nan','effort_nan','timestamp_nan','stale'])
def test_invalid_and_hardware_faults_still_stop_immediately(clock,fault):
    monitor=guard.ReleaseOpeningMonitor(85.4)
    row=feedback(clock)
    if fault=='disabled':row['enabled']=False
    elif fault=='driver':row['status_code']=65
    elif fault=='stale':row['timestamp_s']=99.
    else:row[{'opening_nan':'opening_mm','effort_nan':'effort_nm','timestamp_nan':'timestamp_s'}[fault]]=float('nan')
    with pytest.raises(guard.ReleaseFeedbackError):monitor.update(row)


def test_bad_preflight_waits_for_confirmation_without_moving_and_saves_trigger(clock,tmp_path):
    arm=SimpleNamespace(run=tmp_path,grip=lambda:feedback(clock,opening=70.),
        cancel_check=lambda:None,wait=lambda delay:setattr(clock,'t',clock.t+delay))
    with pytest.raises(guard.ReleaseFeedbackError):release._empty_gripper_check(arm,{'open_feedback_mm':85.4})
    assert .15<=clock.t<.19
    report=json.loads((tmp_path/'empty_gripper_failure.json').read_text())
    assert report['reason_code']=='opening_not_maintained'
    assert report['gripper']['opening_mm']==70.
    assert report['pending']['opening']['samples']>=3


def test_motion_poll_is_nonblocking_and_endpoint_resolves_pending_feedback(clock,tmp_path):
    arm=SimpleNamespace(run=tmp_path,grip=lambda:feedback(clock,effort=.3),
        cancel_check=lambda:None,wait=lambda delay:setattr(clock,'t',clock.t+delay))
    report=release._empty_gripper_check(arm,{'open_feedback_mm':85.4},confirm=False)
    assert report['status']=='pending' and clock.t==0.
    with pytest.raises(guard.ReleaseFeedbackError):release._empty_gripper_check(arm,{'open_feedback_mm':85.4})
    assert .30<=clock.t<.34


def test_transient_at_preflight_clears_without_false_failure(clock,tmp_path):
    arm=SimpleNamespace(run=tmp_path,grip=lambda:feedback(clock,effort=.3 if clock.t<.06 else .05),
        cancel_check=lambda:None,wait=lambda delay:setattr(clock,'t',clock.t+delay))
    assert release._empty_gripper_check(arm,{'open_feedback_mm':85.4})['status']=='clear'
    assert clock.t==pytest.approx(.06)
    assert not (tmp_path/'empty_gripper_failure.json').exists()
