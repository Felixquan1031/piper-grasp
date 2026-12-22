"""Simulated jaw and arm feedback. No real camera, GPU worker, or CAN bus."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_controller as ctrl
import bottle_high_table_start as ht
import high_table_gpu as gpu
from test_continuous_homing import fixture


def simulate(monkeypatch,tmp_path,width,failure=None):
    fake,clock,joints,grips=fixture(monkeypatch,tmp_path,failure)
    arm=ctrl.BottleController(fake.camera_source,fake.stopped,tmp_path,speed=5)
    arm.robot,arm.grip,arm.wait,arm.event=fake.robot,fake.grip,fake.wait,fake.event
    arm.grip=lambda:dict(fake.grip(),opening_mm=float(clock.opening))
    arm.bottle_motion_checks='continuous'
    clock.q[:]=0
    clock.opening=width
    cfg=ht.configuration(ht.bp.load_config(ht.bp.CONFIG),5)
    cfg.update(prepare_open_view=True,gpu_high_table_socket='offline')
    return arm,clock,joints,grips,cfg


@pytest.mark.parametrize('at_zero',[True,False])
@pytest.mark.parametrize('width',[1.2,43.,76.8,83.4])
def test_prepare_empty_only_if_needed(monkeypatch,tmp_path,width,at_zero):
    arm,clock,joints,grips,c=simulate(monkeypatch,tmp_path,width)
    q=np.zeros(6) if at_zero else gpu.VIEW
    clock.q=np.rint(q*1000).astype(int)
    c.update(prepare_empty_gripper=not at_zero,prepare_open_view=at_zero)
    checked=[]
    gpu.prepare_empty(arm,c,q,checked.append,at_zero=at_zero)
    assert bool(grips)==(width<76.8)
    assert all(cmd[1:]==(85400,200,1,0) for cmd in grips)
    assert checked and clock.opening>=76.8
    assert not joints and getattr(arm,"additional_scene_check",None) is None


@pytest.mark.parametrize('case',['payload','effort','unconfirmed','fault','collision','wrong_pose','too_fast'])
def test_no_open_on_failure(monkeypatch,tmp_path,case):
    arm,clock,joints,grips,c=simulate(monkeypatch,tmp_path,41.)
    def check(q):
        if case=='collision':raise RuntimeError('collision')
    if case=='unconfirmed':c['prepare_open_view']=False
    if case=='payload':arm.bottle_hold_command=(42100,200)
    if case=='effort':
        read=arm.grip
        arm.grip=lambda:dict(read(),effort_nm=.4)
    if case=='too_fast':arm.speed=9
    if case=='fault':
        def fault():raise RuntimeError('driver fault')
        arm.grip=fault
    if case=='wrong_pose':clock.q[0]=5000
    with pytest.raises(RuntimeError):
        gpu.prepare_empty(arm,c,np.zeros(6),check,at_zero=True)
    assert not joints and not grips and getattr(arm,"additional_scene_check",None) is None


@pytest.mark.parametrize('case',['drift','disabled','overload'])
def test_no_automatic_retry_in_motion(monkeypatch,tmp_path,case):
    arm,clock,joints,grips,c=simulate(monkeypatch,tmp_path,83.4)
    reference=arm.grip()
    changes=dict(drift=dict(opening_mm=63.),disabled=dict(enabled=False),overload=dict(effort_nm=.8))
    arm.grip=lambda:dict(reference,**changes[case])
    with pytest.raises(RuntimeError):
        gpu.read_view_grip(arm,reference,closed=False)
    assert not grips and not joints


def test_stop_on_opening_force(monkeypatch,tmp_path):
    arm,clock,joints,grips,c=simulate(monkeypatch,tmp_path,1.2)
    read=arm.grip
    arm.grip=lambda:dict(read(),effort_nm=.8 if grips else .1)
    with pytest.raises(RuntimeError,match='过力'):
        gpu.prepare_empty(arm,c,np.zeros(6),lambda q:None,at_zero=True)
    assert len(grips)==1 and not joints and getattr(arm,"additional_scene_check",None) is None


@pytest.mark.parametrize('width,execute',[(1.2,True),(83.4,True),(41.,False)])
def test_view_task(monkeypatch,tmp_path,width,execute):
    arm,clock,joints,grips,c=simulate(monkeypatch,tmp_path,width)
    moves=[]
    def move(controller,target,checked_zero_start):
        assert controller is arm and checked_zero_start and clock.opening>=76.8
        assert np.allclose(target,gpu.VIEW)
        sent=len(grips)
        for q in np.linspace(np.zeros(6),target,12):
            clock.q=np.rint(q*1000).astype(int)
            arm.wait(.05)
            arm.state()
        assert sent==len(grips)
        moves.append(target)
    arm.capture=lambda:({},gpu.VIEW)
    monkeypatch.setattr(gpu,'view_assessment',lambda *a:dict(xmin_y=-.39))
    monkeypatch.setattr(ht.bp,'save_frame',lambda *a:None)
    monkeypatch.setattr(ht.bp,'go_bottle_observation',move)
    args=SimpleNamespace(prepare_closed_view=False,execute=execute)
    ht.run_task(arm,c,args,None,True)
    assert bool(moves)==execute and bool(grips)==(execute and width<76.8)
    assert not joints and getattr(arm,"additional_scene_check",None) is None


def test_no_other_mode_or_conflicting_jaw_options(monkeypatch):
    for flags in ([],['--prepare-closed-view']):
        monkeypatch.setattr(sys,'argv',['bottle_pick','--prepare-open-view',*flags])
        with pytest.raises(SystemExit) as ex:
            ht.bp.main()
        assert ex.value.code==2
