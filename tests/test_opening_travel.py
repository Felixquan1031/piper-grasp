"""Single acceptance of the empty-jaw stroke and propagation to GPU checks."""
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_high_table as high
import bottle_high_table_start as ht
import bottle_high_table_geometry as geo
import high_table_gpu as gpu
import go_zero
from test_continuous_homing import fixture


def config():
    return ht.configuration(ht.bp.load_config(ht.bp.CONFIG),9,return_speed=9)


def test_ready_at_first_crossing_but_target_is_unchanged(monkeypatch,tmp_path):
    assert high.open_ready_mm(dict(closed_feedback_mm=0,open_feedback_mm=100))==90
    threshold=high.open_ready_mm(config())
    assert threshold==76.8
    arm,clock,commands,grips=fixture(monkeypatch,tmp_path,'grip_stall')
    arm._start_gripper_home(dict(go_zero.gripper_home_config(),open_ready_mm=threshold))
    assert not arm.gripper_ready
    clock.opening=76.799
    arm.wait(.05)
    arm.update_gripper()
    assert not arm.gripper_ready
    clock.opening=76.8
    arm.wait(.05)
    arm.update_gripper()
    assert arm.gripper_ready
    assert len(grips)==1 and grips[0][1:]==(85400,200,1,0)
    assert not commands


def test_other_homing_still_needs_its_endpoint(monkeypatch,tmp_path):
    arm,clock,_,_=fixture(monkeypatch,tmp_path,'grip_stall')
    arm._start_gripper_home(go_zero.gripper_home_config())
    clock.opening=76.8
    for _ in range(7):
        arm.wait(.05)
        arm.update_gripper()
    assert not arm.gripper_ready


@pytest.mark.parametrize('reading,minimum',[(76.8,.063),(80.,.0654),(84.5,.069)])
def test_measured_width_reaches_both_planners_and_fresh_start(reading,minimum):
    c=config()
    grip=dict(enabled=True,opening_mm=reading,effort_nm=.02)
    source={}
    high.use_settled_opening(source,c,[grip]*10,measured_scene=True)
    c['prepared_opening']=source
    q=geo.VIEW.copy()
    high.verify(dict(source,anchor_deg=q),q,grip)
    g=dict(radius_m=.028)
    ht.check_opening(g,c)
    assert g['required_opening_m']==minimum
    widths=geo.approach_widths(g,c)
    assert widths[0]==minimum and widths[-1]==.070 and np.max(np.diff(widths))<=.00100001
    seen=[]
    scene=SimpleNamespace(g=g,c=c,segment=lambda *a,**kw:seen.append(kw['empty_opening']) or {'samples':2})
    gpu._approach_checks(scene,'pregrasp',np.array([q,q]),lambda:None)
    assert seen==widths
    seen.clear()
    geo.Check.approach(scene,'pregrasp',q,q,lambda:None)
    assert seen==widths
    with pytest.raises(RuntimeError):
        high.verify(dict(source,anchor_deg=q),q,dict(grip,opening_mm=reading-1.5))
    with pytest.raises(RuntimeError,match='开度不足'):
        ht.check_opening(dict(radius_m=.5*minimum+.0001),c)


def test_prepare_already_open_skips_actuation(monkeypatch,tmp_path):
    arm,clock,commands,grips=fixture(monkeypatch,tmp_path)
    c=dict(config(),prepare_empty_gripper=True,gpu_high_table_socket='offline')
    clock.q=np.rint(geo.VIEW*1000).astype(int)
    clock.opening=76.8
    monkeypatch.setattr(ht,'stationary_start',lambda *args:geo.VIEW)
    gpu.prepare_empty(arm,c,geo.VIEW,lambda _:None)
    assert not commands and not grips


def test_no_second_open_or_full_open_gate_in_pick(monkeypatch,tmp_path):
    c=dict(config(),prepare_empty_gripper=True,gpu_high_table_socket='offline')
    grip=dict(enabled=True,opening_mm=76.8,effort_nm=.02)
    q=ht.LOOK.copy()
    arm=SimpleNamespace(run=tmp_path,event=lambda *a,**kw:None,cancel_check=lambda:None,
        grip=lambda:grip,state=lambda:None,open_empty=lambda *a,**kw:pytest.fail('second opening'))
    frame=dict(joint_deg=q)
    opening={}
    high.use_settled_opening(opening,c,[grip]*10,measured_scene=True)
    c['prepared_opening']=opening
    monkeypatch.setattr(ht,'empty_window',lambda *a:pytest.fail('duplicate threshold window'))
    monkeypatch.setattr(ht,'localize',lambda *a:({'reference_roi':[]},[]))
    monkeypatch.setattr(ht,'view_plan',lambda *a:(lambda pose:None,None,{}))
    monkeypatch.setattr(ht,'plan_pick',lambda *a,**kw:({'approach_route':{'waypoints':[dict(name='pregrasp',joint_deg=q)]}},object()))
    def reached_approach(*args):
        assert args[-1]==grip['opening_mm']
        raise RuntimeError('at approach')
    monkeypatch.setattr(ht.bp,'fresh_bottle_state',reached_approach)
    with pytest.raises(RuntimeError,match='at approach'):
        ht.pick(arm,c,[frame],True,30)
