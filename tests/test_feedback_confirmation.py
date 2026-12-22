"""Distinct-feedback trip confirmation; no hardware or motor commands."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import feedback_confirmation as confirmation


def clock_fixture(monkeypatch):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(confirmation.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(confirmation.time,'time',lambda:100.+clock.t)
    return clock


@pytest.mark.parametrize('required',[1,3,4])
def test_requires_at_least_three_distinct_consecutive_samples(monkeypatch,required):
    clock=clock_fixture(monkeypatch); monitor=confirmation.FeedbackConfirmation()
    count=max(3,required)
    for index in range(count):
        clock.t=.02*index
        report=monitor.update('force',True,{'timestamp_s':100.+clock.t},minimum_samples=required)
        assert (report['status']=='confirmed')==(index==count-1)
        assert report['consecutive_samples']==index+1


def test_duplicate_reads_cannot_count_or_confirm_by_elapsed_time(monkeypatch):
    clock=clock_fixture(monkeypatch); monitor=confirmation.FeedbackConfirmation()
    for index in range(20):
        clock.t=.01*index
        report=monitor.update('opening',True,{'timestamp_s':100.})
        assert report['consecutive_samples']==1
        assert report['status']=='pending'


@pytest.mark.parametrize('gap',[.34,1.])
def test_feedback_gap_discards_previous_bad_evidence(monkeypatch,gap):
    clock=clock_fixture(monkeypatch); monitor=confirmation.FeedbackConfirmation()
    for t in (0.,.02,gap):
        clock.t=t; report=monitor.update('opening',True,{'timestamp_s':100.+t})
    assert report['consecutive_samples']==1


def test_one_healthy_sample_resets_only_its_own_condition(monkeypatch):
    clock=clock_fixture(monkeypatch); monitor=confirmation.FeedbackConfirmation()
    for t in (0.,.02):
        clock.t=t
        monitor.update('force',True,{'timestamp_s':100.+t})
        monitor.update('opening',True,{'timestamp_s':100.+t})
    clock.t=.04
    report=monitor.update('force',False,{'timestamp_s':100.04})
    assert report['recovered'] and report['consecutive_samples']==0
    assert monitor.pending('opening') and not monitor.pending('force')
    report=monitor.update('force',True,{'timestamp_s':100.04})
    assert report['consecutive_samples']==0  # Same frame cannot reverse the recovery.


def test_preserves_existing_duration_requirement(monkeypatch):
    clock=clock_fixture(monkeypatch); monitor=confirmation.FeedbackConfirmation()
    for t in (0.,.02,.04,.10):
        clock.t=t
        assert monitor.update('force',True,{'timestamp_s':100.+t},minimum_duration_s=.15)['status']=='pending'
    clock.t=.16
    assert monitor.update('force',True,{'timestamp_s':100.16},minimum_duration_s=.15)['status']=='confirmed'


def test_slow_fresh_feedback_cannot_stop_after_only_two_samples(monkeypatch,tmp_path):
    import math
    clock=clock_fixture(monkeypatch)
    arm=SimpleNamespace(run=tmp_path,cancel_check=lambda:None,
        wait=lambda seconds:setattr(clock,'t',clock.t+seconds))
    def read():
        stamp=100.+math.floor((clock.t+1e-9)/.2)*.2
        return {'timestamp_s':stamp,'opening_mm':90.}
    with pytest.raises(confirmation.FeedbackTripError) as got:
        confirmation.confirm_feedback(arm,'opening',read,lambda s:True,'opening out of range')
    assert got.value.feedback_evidence['consecutive_samples']==3
    assert .4-1e-9<=clock.t<.7


@pytest.mark.parametrize('mode',['spike','persistent','duplicate','stop'])
def test_precondition_waits_in_place_and_records_actual_evidence(monkeypatch,tmp_path,mode):
    clock=clock_fixture(monkeypatch); calls=[]
    def cancel():
        if mode=='stop' and clock.t:
            raise RuntimeError('STOP')
    arm=SimpleNamespace(run=tmp_path,cancel_check=cancel,
        wait=lambda seconds:setattr(clock,'t',clock.t+seconds))
    def read():
        calls.append(clock.t)
        return {'timestamp_s':100. if mode=='duplicate' else 100.+clock.t,
                'opening_mm':90. if mode!='spike' or not clock.t else 85.}
    action=lambda:confirmation.confirm_feedback(arm,'opening',read,
        lambda s:s['opening_mm']>86,'opening out of range')
    if mode=='spike':
        assert action()['opening_mm']==85.
        assert len(calls)==2 and clock.t==pytest.approx(.02)
    else:
        with pytest.raises(RuntimeError,match='STOP' if mode=='stop' else
                           '反馈' if mode=='duplicate' else 'opening out of range'):
            action()
        if mode=='persistent':
            assert len(calls)==3
            assert arm.feedback_failure['consecutive_samples']==3
            assert (tmp_path/'feedback_guard_failure.json').is_file()
        if mode=='duplicate':assert clock.t>=.3
