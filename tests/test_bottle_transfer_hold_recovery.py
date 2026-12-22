"""Replay the recorded post-lift hold stop without accessing the robot."""
import contextlib
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'tests')]
import bottle_resume_release as release
import grasp_engine as engine
from test_bottle_single_endpoint import virtual_cycle


def source_fixture(monkeypatch,tmp_path):
    recording=json.loads((ROOT/'tests/fixtures/bottle_transfer_hold_stop_20261012.json').read_text())
    source=tmp_path/recording['source_run'];source.mkdir()
    for name,value in recording['files'].items():
        text=('\n'.join(json.dumps(row) for row in value)+'\n' if name.endswith('.jsonl')
              else json.dumps(value))
        (source/name).write_text(text)
    monkeypatch.setattr(release,'checked_run',lambda p:Path(p).resolve())
    return source


def test_recorded_pre_transfer_hold_stop_restores_only_after_verified_lift(monkeypatch,tmp_path):
    path=source_fixture(monkeypatch,tmp_path);source=release.load_source(path)
    assert source['restore_torque_hold']
    assert source['joint_deg']==pytest.approx([26.337,86.625,-53.923,0.,-48.001,-3.107])
    grip={'opening_mm':63.6,'effort_nm':-.04,'enabled':True}
    assert release.verify_held(source,source['joint_deg'],grip)==63.6
    quantized=source['joint_deg'].copy();quantized[3]=-.431
    assert release.verify_held(source,quantized,grip)==63.6
    moved=source['joint_deg'].copy();moved[1]+=.5
    with pytest.raises(RuntimeError):release.verify_held(source,moved,grip)
    with pytest.raises(RuntimeError):release.verify_held(source,source['joint_deg'],{**grip,'opening_mm':66.})
    with pytest.raises(RuntimeError):release.verify_held(source,source['joint_deg'],{**grip,'effort_nm':-.751})
    wrong_side=source['joint_deg'].copy();wrong_side[3]=.431
    with pytest.raises(RuntimeError):release.verify_held(source,wrong_side,grip)


@pytest.mark.parametrize('values,axis,stable',[
    ([-431,0]*5,3,True),([-431]*5+[0]*5,3,False),
    (np.linspace(-431,0,10),3,False),([-601,0]*5,3,False),
    ([10000,10431]*5,3,False),(np.linspace(0,150,10),1,False)])
def test_stationary_resume_window_accepts_only_discrete_near_zero_wrist_reports(values,axis,stable):
    samples=np.zeros((10,6));samples[:,axis]=values
    assert release.holding_joint_window_stable(samples) is stable


@pytest.mark.parametrize('kind',['other_error','released','not_lifted','stale_packet',
                                 'failed_stop','bad_attachment','invalid_grasp','claimed'])
def test_other_stops_or_completed_actions_cannot_enter_this_recovery(monkeypatch,tmp_path,kind):
    source=source_fixture(monkeypatch,tmp_path)
    if kind=='released':(source/'release_completed.json').write_text('{}')
    elif kind=='claimed':(source/release.CLAIM).write_text('{}')
    elif kind=='stale_packet':
        path=source/'can_transmit.jsonl';rows=[json.loads(s) for s in path.read_text().splitlines()]
        rows[0]['time']-=1.;path.write_text('\n'.join(json.dumps(row) for row in rows))
    else:
        name={'other_error':'ERROR.json','not_lifted':'lift_progress.json','failed_stop':'stop_hold.json',
              'bad_attachment':'lift_plan.json','invalid_grasp':'contact.json'}[kind]
        data=json.loads((source/name).read_text())
        if kind=='other_error':data['error']='路径碰撞'
        if kind=='not_lifted':data['steps'][-1]['model_displacement_mm'][2]=10.
        if kind=='failed_stop':data['arm_hold_sent']=False
        if kind=='bad_attachment':data['T_flange_object'][0][0]=5.
        if kind=='invalid_grasp':data['confirmed_abs_effort_nm']=.5
        (source/name).write_text(json.dumps(data))
    with pytest.raises(RuntimeError):release.load_source(source)


def test_execution_requires_held_bottle_confirmation_before_loading(monkeypatch):
    monkeypatch.setattr(release,'load_source',lambda p:pytest.fail('must not load source'))
    with pytest.raises(SystemExit):release.main(['--source-run','unused','--execute'])


@pytest.mark.parametrize('force',[.305,.10])
@pytest.mark.parametrize('quantized',[False,True])
def test_recovery_restores_hold_once_then_only_four_fixed_endpoints(monkeypatch,tmp_path,force,quantized):
    source_path=source_fixture(monkeypatch,tmp_path)
    source=release.load_source(source_path)
    output=tmp_path/'replay';output.mkdir()
    arm,clock,_,config,target,intermediate,*_=virtual_cycle(monkeypatch,output,fixed=True)
    clock.q=source['joint_deg'].copy();clock.goal=clock.q.copy();clock.hold_effort=100
    if quantized:
        original_state=arm.state
        state_reads=0
        def state(holding=None):
            nonlocal state_reads
            state_reads+=1
            row=original_state(holding)
            if not clock.commands:row['joints_mdeg'][3]=-431 if state_reads%2==0 else 0
            return row
        arm.state=state
    gripper_commands=[]
    def hold(*args):
        gripper_commands.append(args);clock.hold_effort=args[1]
    arm.robot.GripperCtrl=hold
    arm.grip=lambda:dict(opening_mm=85.4 if clock.opened else 63.6,
        effort_nm=.04 if clock.opened or clock.hold_effort==100 else -force,
        timestamp_s=100.+clock.t,enabled=True,status_code=64)
    arm.connection=lambda:contextlib.nullcontext()
    monkeypatch.setattr(release.bottle,'Controller',lambda *a,**kw:arm)
    monkeypatch.setattr(release.bottle,'load_config',lambda p:config)
    monkeypatch.setattr(release.common,'context',lambda label:(threading.Event(),output))
    monkeypatch.setattr(release.common,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(release.common,'check_calibration',lambda:None)
    monkeypatch.setattr(engine,'read_state',lambda robot:arm.state())
    monkeypatch.setattr(engine,'check_state',lambda state:None)
    result=release.main(['--source-run',str(source_path),'--execute','--confirm-held'])
    assert gripper_commands and all(command==(62850,500,1,0) for command in gripper_commands)
    if force<.25:
        assert result==1 and not clock.commands and not clock.opened
    else:
        assert gripper_commands==[(62850,500,1,0)]
        assert result in (None,0)
        assert clock.commands==[
            np.rint(intermediate*1000).astype(int).tolist(),
            np.rint(target*1000).astype(int).tolist(),
            np.rint(intermediate*1000).astype(int).tolist(),[0]*6]
        assert clock.opened
        assert json.loads((output/'home_result.json').read_text())['status']=='zero_reached'
    assert (source_path/release.CLAIM).exists()
