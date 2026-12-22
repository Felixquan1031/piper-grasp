"""Stationary empty-gripper checks with synthetic, timestamped CAN feedback."""
import json
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_controller as ctrl
import bottle_high_table_start as ht


def arm_with_samples(monkeypatch,tmp_path,samples):
    arm=ctrl.BottleController(ctrl.common.NoCamera(),threading.Event(),tmp_path,5)
    arm.poses=[]
    arm.waits=[]
    arm.cancel_check=lambda:None
    arm.wait=arm.waits.append
    arm.additional_scene_check=ctrl.StationaryOpening(np.zeros(6),arm.poses.append)
    frames=iter(samples)
    def read(self,open_required=False,holding=None):
        frame=next(frames)
        if isinstance(frame,Exception):
            raise frame
        stamp,j4,j6=frame
        return dict(timestamps=[stamp/1000],joints_mdeg=[0,0,0,j4,0,j6])
    monkeypatch.setattr(ctrl.common.Controller,'state',read)
    return arm


@pytest.mark.parametrize('j4,j6',[(0,325),(155,0),(-175,0),(0,-310)])
def test_brief_departure_rechecks_without_sending(monkeypatch,tmp_path,j4,j6):
    arm=arm_with_samples(monkeypatch,tmp_path,[(0,j4,j6),(20,j4,j6),(40,65,20)])
    assert arm.state()['joints_mdeg'][5]==20
    assert len(arm.poses)==3 and arm.waits==[.02,.02]
    log=[json.loads(l) for l in (tmp_path/'feedback_guard.jsonl').read_text().splitlines()]
    assert [x['status'] for x in log]==['pending','pending','clear']
    assert log[-1]['recovered']


@pytest.mark.parametrize('j4,j6',[(0,300),(150,0)])
def test_sustained_departure_requires_distinct_samples(monkeypatch,tmp_path,j4,j6):
    arm=arm_with_samples(monkeypatch,tmp_path,[(s,j4,j6) for s in [0,0,20,40]])
    with pytest.raises(RuntimeError,match='张爪时 J'):
        arm.state()
    assert len(arm.poses)==4
    assert json.loads((tmp_path/'feedback_guard_failure.json').read_text())['consecutive_samples']==3


@pytest.mark.parametrize('j4,j6',[(300,0),(0,-400)])
def test_large_jump_fails_on_first_sample(monkeypatch,tmp_path,j4,j6):
    arm=arm_with_samples(monkeypatch,tmp_path,[(0,j4,j6)])
    with pytest.raises(RuntimeError,match='突变'):
        arm.state()
    assert not arm.waits


def test_collision_during_confirmation_interrupts_immediately(monkeypatch,tmp_path):
    arm=arm_with_samples(monkeypatch,tmp_path,[(0,0,320),(20,0,40)])
    def verify(q):
        if q[-1]<.1:
            raise RuntimeError('碰撞')
    arm.additional_scene_check=ctrl.StationaryOpening(np.zeros(6),verify)
    with pytest.raises(RuntimeError,match='碰撞'):
        arm.state()
    assert arm.waits==[.02]


def test_driver_fault_is_not_retried(monkeypatch,tmp_path):
    arm=arm_with_samples(monkeypatch,tmp_path,[(0,0,320),RuntimeError('驱动异常')])
    with pytest.raises(RuntimeError,match='驱动异常'):
        arm.state()
    assert len(arm.poses)==1


def test_recorded_wrist_burst_still_requires_full_settling(monkeypatch,tmp_path):
    # 2026-12-14 passive trace with 20 ms rechecks and 45 ms settling reads.
    j6=[178,178,178,178,94,94,24,24,24,24,24,24]
    samples=[(0,65,325),(20,65,300)]+[(40+i*45,65,v) for i,v in enumerate(j6)]
    arm=arm_with_samples(monkeypatch,tmp_path,samples)
    assert np.allclose(ht.stationary_start(arm,np.zeros(6)),[0,0,0,.065,0,.024])
    assert len(arm.poses)==14


def test_bottle_motion_has_no_debounce(monkeypatch,tmp_path):
    arm=arm_with_samples(monkeypatch,tmp_path,[(0,0,310)])
    def live(q):
        raise RuntimeError('运动检查')
    arm.additional_scene_check=live
    with pytest.raises(RuntimeError,match='运动检查'):
        arm.state()
    assert not arm.waits
