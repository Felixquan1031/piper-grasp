"""Dry-run checks for the optional empty-jaw preparation. No camera or CAN."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as bp
import bottle_high_table_start as ht
import high_table_gpu as gpu
import feedback_confirmation


class Trial:
    speed=5
    bottle_motion_checks='continuous'
    additional_scene_check=None
    def __init__(self,run):
        self.run=run
        self.now=100.
        self.q=np.array([0.,0.,-3.83,0.,3.162,1.1])
        self.commands=[]
        self.enabled=True
        self.width=-.6
        self.force=-.04
        self.robot=SimpleNamespace(GripperCtrl=lambda *a:pytest.fail('unexpected gripper command'))

    def grip(self):
        return dict(timestamp_s=self.now,opening_mm=self.width,enabled=self.enabled,
                    effort_nm=self.force,status_code=64)

    def state(self,**kwargs):
        if self.additional_scene_check:
            self.additional_scene_check(self.q)
        return dict(joints_mdeg=np.rint(self.q*1000).astype(int).tolist(),timestamps=[self.now]*3)

    def wait(self,dt): self.now+=dt
    def cancel_check(self): pass
    def event(self,*args,**kwargs): pass
    def before_gripper_open_command(self): pass
    def require_fresh_feedback_after_pause(self,**kwargs):return self.state()


@pytest.fixture
def setup(tmp_path,monkeypatch):
    arm=Trial(tmp_path)
    clock=SimpleNamespace(monotonic=lambda:arm.now,time=lambda:arm.now)
    for mod in (bp.common,gpu,ht,bp,feedback_confirmation):
        monkeypatch.setattr(mod,'time',clock)
    return arm


@pytest.mark.parametrize('case',['ok','zero','preview','too_far','speed','payload','open','disabled','moved'])
def test_closed_view_prefix(setup,monkeypatch,case):
    arm=setup
    if case=='too_far':arm.q[2]=-4.5
    if case=='speed':arm.speed=6
    if case=='payload':arm.force=.4
    if case=='open':arm.width=55.
    if case=='disabled':arm.enabled=False
    if case=='zero':arm.q[:]=0
    if case=='ok':arm.force=.13
    moved=[]
    def home(controller,target,holding):
        assert controller is arm and holding==arm.width
        assert np.array_equal(target,np.zeros(6))
        for point in np.linspace(arm.q,target,10):
            arm.q=point
            if case=='moved':arm.width=6.
            arm.state()
        moved.append(True)
    monkeypatch.setattr(bp,'go_bottle_observation',home)
    c=ht.configuration(bp.load_config(bp.CONFIG),5)
    if case in ('ok','preview','zero'):
        gpu.prepare_closed_view(arm,c,case!='preview')
    else:
        with pytest.raises(RuntimeError):
            gpu.prepare_closed_view(arm,c,True)
    assert bool(moved)==(case=='ok')
    assert not arm.commands and arm.additional_scene_check is None


def test_static_peak_confirmed_without_moving(setup):
    read=setup.grip
    values=iter([.247,.0])
    setup.grip=lambda:dict(read(),effort_nm=next(values))
    assert gpu.read_closed(setup)['effort_nm']==0
    assert setup.now>100.


def test_unscoped_preparation_cannot_access_hardware(monkeypatch):
    monkeypatch.setattr(sys,'argv',['bottle_pick','--prepare-closed-view','--execute'])
    monkeypatch.setattr(bp,'require_desktop_closed',lambda:pytest.fail('reached hardware setup'))
    with pytest.raises(SystemExit) as ex:
        bp.main()
    assert ex.value.code==2


@pytest.mark.parametrize('width,effort',[(60,0),(-2,.25),(-6,0),(float('nan'),0),(-1,.8)])
def test_closed_empty_rejects_load_or_width(setup,width,effort):
    setup.width,setup.force=width,effort
    with pytest.raises((RuntimeError,ValueError)):
        gpu.read_closed(setup)
    if effort==.25:assert setup.now>100.
    if effort==.8:assert setup.now==100.


def test_transient_peak_during_observation(setup):
    read=setup.grip
    initial=read()
    values=iter([.247,0.])
    setup.grip=lambda:dict(read(),effort_nm=next(values))
    assert gpu.read_closed(setup,initial)['effort_nm']==0.


@pytest.mark.parametrize('blocked', [False, True])
def test_near_zero_checks_real_pose_including_stop_hold(setup, monkeypatch, blocked):
    import go_zero
    arm=setup
    # 17:29:22. The last stream sample and the later hold target are distinct.
    arm.q=np.array([0.,0.,-3.880,0.,3.166,1.124])
    last=np.array([0.,0.,-.622,0.,0.,0.])
    hold=np.array([0.,.036,-.248,0.,-.676,0.])
    seen=[]
    make_scene=go_zero.make_home_scene
    def instrument(*args):
        scene=make_scene(*args)
        check=scene.check
        def inspect(q):
            seen.append(q.copy())
            info=check(q)
            if blocked and np.array_equal(q,hold):
                return dict(info,problems=['table'])
            return info
        scene.check=inspect
        return scene
    def replay(controller,target,holding):
        for point in (last,hold):
            controller.q=point
            controller.state()
    monkeypatch.setattr(go_zero,'make_home_scene',instrument)
    monkeypatch.setattr(bp,'go_bottle_observation',replay)
    cfg=ht.configuration(bp.load_config(bp.CONFIG),5)
    if blocked:
        with pytest.raises(RuntimeError,match='全开口扫掠'):
            gpu.prepare_closed_view(arm,cfg,True)
    else:
        gpu.prepare_closed_view(arm,cfg,True)
    np.testing.assert_array_equal(seen[-2:],[last,hold])
    assert arm.additional_scene_check is None
