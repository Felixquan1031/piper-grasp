"""Offline high-table feedback windows. The fake has no motor API."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_high_table as high
from bottle_controller import CAN_STALE, GRIPPER_STALE


Q=np.array([-83.,74.,-76.,10.,-27.,-18.])


@pytest.fixture
def arm(tmp_path,monkeypatch):
    device=SimpleNamespace(run=tmp_path,clock=0.,tick=0,refreshes=[],cancel_check=lambda:None,
                           q=Q.copy(),gripper=dict(enabled=True,opening_mm=62.9,effort_nm=-.31))
    def state(holding):
        assert holding==62.9
        device.tick+=1
        return dict(joints_mdeg=device.q*1000,timestamps=[device.clock+1.]*3)
    def refresh(holding):
        device.refreshes.append(device.clock+1.)
        return device.state(holding)
    device.state=state
    device.require_fresh_feedback_after_pause=refresh
    device.grip=lambda:dict(device.gripper,timestamp_s=device.clock+1.)
    device.wait=lambda seconds:setattr(device,'clock',device.clock+seconds)
    monkeypatch.setattr(high,'time',SimpleNamespace(monotonic=lambda:device.clock))
    return device


@pytest.mark.parametrize('fault',['can','grip','long_poll','stamp_jump'])
def test_one_stale_read_discards_the_whole_window(arm,fault):
    read=arm.state
    def state(holding):
        row=read(holding)
        if arm.tick==8:
            if fault=='can':raise ValueError(CAN_STALE)
            if fault=='grip':raise RuntimeError(GRIPPER_STALE)
            if fault=='long_poll':arm.clock+=.4
            if fault=='stamp_jump':row['timestamps'][0]+=.4
        return row
    arm.state=state
    high.fresh_hold(arm,62.9,Q)
    assert len(arm.refreshes)==2
    samples=np.array(json.loads((arm.run/'held_can_check.json').read_text())['samples'])
    assert samples[0,0]==arm.refreshes[-1]
    assert np.min(np.ptp(samples,axis=0))>=1.-1e-9
    assert np.max(np.diff(samples,axis=0))<.30


def test_second_stale_window_stops_before_transfer(arm):
    def stale():
        raise RuntimeError(GRIPPER_STALE)
    arm.grip=stale
    with pytest.raises(RuntimeError,match=GRIPPER_STALE):
        high.fresh_hold(arm,62.9,Q)
    assert len(arm.refreshes)==2
    assert not (arm.run/'held_can_check.json').exists()


@pytest.mark.parametrize('fault',['driver','backwards','frozen','invalid','too_few'])
def test_no_continuation_on_fault_or_discontinuous_data(arm,fault):
    read=arm.state
    def state(holding):
        row=read(holding)
        if fault=='driver':raise ValueError('主控制器报告异常')
        if fault=='backwards' and arm.tick==4:row['timestamps'][0]-=.1
        if fault=='frozen':row['timestamps'][1]=1.
        if fault=='invalid':row['timestamps'][1]=np.nan
        if fault=='too_few':row['timestamps'][2]=1.+min(int(arm.clock/.24),4)*.24
        return row
    arm.state=state
    with pytest.raises((ValueError,RuntimeError)):
        high.fresh_hold(arm,62.9,Q)
    assert len(arm.refreshes)==1
    assert not (arm.run/'held_can_check.json').exists()


def test_resumed_hold_checks_both_the_grasp_and_the_current_anchor(arm):
    source=dict(joint_deg=Q,result=dict(gripper=dict(opening_mm=62.5)))
    arm.gripper['opening_mm']=63.4  # Close to current width, too far from original.
    with pytest.raises(RuntimeError,match='成功抬升记录'):high.fresh_hold(arm,62.9,Q,source)
    arm.gripper['opening_mm']=62.0  # Near original, too far from current.
    with pytest.raises(RuntimeError,match='夹持反馈变化'):high.fresh_hold(arm,62.9,Q,source)
    arm.gripper.update(opening_mm=62.9,effort_nm=.66)
    with pytest.raises(RuntimeError,match='成功抬升记录'):high.fresh_hold(arm,62.9,Q,source)


@pytest.mark.parametrize('change',[dict(enabled=False),dict(effort_nm=.751),dict(effort_nm=.049),
                                  dict(opening_mm=63.71),dict(opening_mm=np.nan)])
def test_current_hold_stops_without_retry_on_load_or_width_change(arm,change):
    arm.gripper.update(change)
    with pytest.raises(RuntimeError):high.fresh_hold(arm,62.9,Q)
    assert len(arm.refreshes)==1


def test_hold_uses_one_refresh_and_inclusive_encoder_limits(arm):
    arm.q[0]+=.4
    arm.gripper['opening_mm']+=.8
    high.fresh_hold(arm,62.9,Q)
    assert arm.refreshes==[1.]
    arm.q[0]+=.001
    with pytest.raises(RuntimeError):high.fresh_hold(arm,62.9,Q)


@pytest.mark.parametrize('change',[dict(enabled=False),dict(effort_nm=.221),
                                   dict(opening_mm=84.1),dict(opening_mm=86.1)])
def test_stationary_and_capture_share_open_jaw_checks(arm,change):
    source=dict(anchor_deg=Q,opening_mm=84.5)
    arm.gripper.update(dict(enabled=True,effort_nm=.1,opening_mm=84.5),**change)
    arm.capture=lambda:({},Q.copy())
    with pytest.raises(RuntimeError):high.verify(source,Q,arm.grip())
    with pytest.raises(RuntimeError):high.verify_stationary(arm,source,'grasp',Q)


def test_open_jaw_floor_matches_the_collision_model():
    source=dict(anchor_deg=Q)
    config=high.config_for_resume(high.bottle.load_config(high.bottle.CONFIG))
    high.use_settled_opening(source,config,[dict(opening_mm=84.2)]*5)
    assert source['opening_m']==high.LOW
    grip=dict(enabled=True,effort_nm=.1,opening_mm=84.2)
    high.verify(source,Q,grip)
    with pytest.raises(RuntimeError):high.verify(source,Q+.31,grip)
    high.use_settled_opening(source,config,[dict(opening_mm=84.5)]*5)
    with pytest.raises(RuntimeError):high.verify(source,Q,grip)
