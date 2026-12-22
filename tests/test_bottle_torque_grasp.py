"""Torque-only bottle grasp acceptance; simulated feedback, no hardware."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick
from piper_gripper import contact as jaw
import bottle_resume_release as release


def fixture(monkeypatch,tmp_path,force=None,opening=None):
    clock=SimpleNamespace(t=0.,commands=[],effort=0)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    def command(target,effort,*args):
        clock.commands.append((clock.t,target,effort))
        clock.effort=effort
    def grip():
        return {'opening_mm':opening(clock) if opening else 68.,
                'effort_nm':force(clock) if force else (-.51 if clock.commands else .02),
                'timestamp_s':100+clock.t,'enabled':True,'status_code':64}
    arm=SimpleNamespace(run=tmp_path,touched_grip=False,
        cancel_check=lambda:None,state=lambda **kw:{'joints_mdeg':[0]*6},
        robot=SimpleNamespace(GripperCtrl=command),grip=grip,
        wait=lambda dt:setattr(clock,'t',clock.t+dt),event=lambda *a:None)
    return arm,clock,pick.load_config(pick.CONFIG)


def close(arm,config,continuous=True,geometry=None):
    if continuous:
        return pick.close_bottle_continuous(arm,np.zeros(6),geometry or {},config)
    frame={'original':True}
    width,returned=pick.close_bottle(arm,frame,np.zeros(6),{},config)
    assert returned is frame
    return width,json.loads((arm.run/'contact.json').read_text())


@pytest.mark.parametrize('continuous',[False,True])
@pytest.mark.parametrize('effort',[-.501,.501,-.70,.70])
@pytest.mark.parametrize('close_motion',['incremental','fast'])
def test_first_above_threshold_sample_succeeds_without_other_contact_gates(monkeypatch,tmp_path,continuous,effort,close_motion):
    arm,clock,config=fixture(monkeypatch,tmp_path,
        force=lambda c:effort if c.commands else .02,
        opening=lambda c:84.4 if not c.commands else 80.8)
    config['bottle_close_motion']=close_motion
    forbidden=lambda *a,**kw:pytest.fail('removed grasp gate must not run')
    monkeypatch.setattr(pick,'fresh_grip_window',forbidden)
    monkeypatch.setattr(pick,'two_sided_seating_evidence',forbidden)
    arm.capture=forbidden
    width,evidence=close(arm,config,continuous,
        geometry={'radius_m':.01,'bottle_opening_policy':'maximum_opening_checked_sweep'})
    assert width==80.8  # Outside the old diameter/encoder/centering band.
    assert clock.t==pytest.approx(.02)
    assert evidence['status']=='torque_threshold_grasped'
    assert evidence['confirmed_abs_effort_nm']==pytest.approx(abs(effort))
    assert evidence['confirmation']=='absolute_torque_threshold'
    assert evidence['threshold_comparison']=='strictly_greater_than'
    assert len(evidence['samples'])==1
    assert pick.grasp_contact_confirmed(evidence)
    assert [c[2] for c in clock.commands]==[620,500]
    assert clock.commands[-1][1]==80050
    assert not (tmp_path/'gripper_close_failure.json').exists()


def test_equal_to_threshold_does_not_succeed_until_strictly_above(monkeypatch,tmp_path):
    arm,clock,config=fixture(monkeypatch,tmp_path,
        force=lambda c:-.5 if c.t<.1 else -.501)
    config['bottle_close_motion']='incremental'
    _,evidence=close(arm,config)
    assert clock.t==pytest.approx(.1)
    assert evidence['confirmed_abs_effort_nm']==pytest.approx(.501)
    assert len(clock.commands)==2


@pytest.mark.parametrize('effort',[0.,-.499,-.5])
def test_no_threshold_crossing_never_reports_success(monkeypatch,tmp_path,effort):
    arm,clock,config=fixture(monkeypatch,tmp_path,force=lambda c:effort)
    monkeypatch.setattr(jaw,'BOTTLE_CLOSE_TIMEOUT_S',1.)
    with pytest.raises(RuntimeError,match='未大于 0.5'):
        close(arm,config)
    assert clock.t>=1.
    assert not (tmp_path/'contact.json').exists()
    failure=json.loads((tmp_path/'gripper_close_failure.json').read_text())
    assert failure['contact_confirmed'] is False
    assert failure['last_feedback']['effort_nm']==effort
    assert all(row[2]==620 for row in clock.commands)


def test_stalled_low_torque_jaw_gets_more_preload_without_old_stall_rejection(monkeypatch,tmp_path):
    arm,clock,config=fixture(monkeypatch,tmp_path,
        force=lambda c:-.10 if len(c.commands)<3 else -.51)
    config['bottle_close_motion']='incremental'
    width,evidence=close(arm,config)
    assert width==68.
    assert [row[1] for row in clock.commands]==[67500,67000,66500,67250]
    assert evidence['confirmed_abs_effort_nm']==pytest.approx(.51)


def test_initial_load_is_not_a_contact(monkeypatch,tmp_path):
    arm,clock,config=fixture(monkeypatch,tmp_path,force=lambda c:-.51)
    with pytest.raises(RuntimeError,match="闭爪前已有持续负载"):
        close(arm,config)
    assert not clock.commands and not (tmp_path/'contact.json').exists()


@pytest.mark.parametrize('close_motion',['incremental','fast'])
@pytest.mark.parametrize('bad_samples',[1,2,3])
def test_overload_needs_three_new_samples_and_never_certifies_a_grasp(
        monkeypatch,tmp_path,close_motion,bad_samples):
    arm,clock,config=fixture(monkeypatch,tmp_path,
        force=lambda c:-.76 if c.t<bad_samples*.02-1e-9 else -.51)
    config['bottle_close_motion']=close_motion
    if bad_samples==3:
        with pytest.raises(RuntimeError,match='0.750'):close(arm,config)
        assert clock.t==pytest.approx(.04) and not clock.commands
        assert not (tmp_path/'contact.json').exists()
        assert arm.feedback_failure['consecutive_samples']==3
    else:
        with pytest.raises(RuntimeError,match="闭爪前已有持续负载"):
            close(arm,config)
        assert not clock.commands and not (tmp_path/'contact.json').exists()


@pytest.mark.parametrize('continuous',[False,True])
@pytest.mark.parametrize('failure',['STOP','driver fault','stale arm feedback','nominal limit'])
@pytest.mark.parametrize('close_motion',['incremental','fast'])
def test_closing_keeps_live_arm_health_and_stop_checks(monkeypatch,tmp_path,continuous,failure,close_motion):
    arm,clock,config=fixture(monkeypatch,tmp_path)
    config['bottle_close_motion']=close_motion
    def state(**kw):
        if clock.commands:raise RuntimeError(failure)
        return {'joints_mdeg':[0]*6}
    arm.state=state
    with pytest.raises(RuntimeError,match=failure):close(arm,config,continuous)
    assert len(clock.commands)==1
    assert not (tmp_path/'contact.json').exists()


@pytest.mark.parametrize('change',[{'enabled':False},{'timestamp_s':99.},
    {'status_code':65},{'effort_nm':float('nan')},{'effort_nm':-.751}])
@pytest.mark.parametrize('close_motion',['incremental','fast'])
def test_invalid_or_hard_overload_feedback_cannot_certify_grasp(monkeypatch,tmp_path,change,close_motion):
    arm,clock,config=fixture(monkeypatch,tmp_path,force=lambda c:-.51)
    config['bottle_close_motion']=close_motion
    grip=arm.grip
    arm.grip=lambda:{**grip(),**change}
    with pytest.raises(RuntimeError):close(arm,config)
    assert not clock.commands
    assert not (tmp_path/'contact.json').exists()
    failure=json.loads((tmp_path/'gripper_close_failure.json').read_text())
    assert failure['contact_confirmed'] is False
    if 'effort_nm' in change and not np.isfinite(change['effort_nm']):
        assert failure['last_feedback']['effort_nm'] is None


@pytest.mark.parametrize('close_motion',['incremental','fast'])
def test_cached_packet_cannot_supply_a_new_threshold_crossing(monkeypatch,tmp_path,close_motion):
    arm,clock,config=fixture(monkeypatch,tmp_path)
    config['bottle_close_motion']=close_motion
    monkeypatch.setattr(jaw,'BOTTLE_CLOSE_TIMEOUT_S',.1)
    monkeypatch.setattr(jaw,'BOTTLE_FAST_CLOSE_TIMEOUT_S',.1)
    grip=arm.grip
    arm.grip=lambda:{**grip(),'timestamp_s':100.}
    with pytest.raises(RuntimeError,match='未大于 0.5'):close(arm,config)
    assert not (tmp_path/'contact.json').exists()
    assert len(clock.commands)==1


def test_fast_closing_advances_under_load_without_half_second_waits(monkeypatch,tmp_path):
    arm,clock,config=fixture(monkeypatch,tmp_path,
        force=lambda c:-.10 if len(c.commands)<3 else -.51)
    config['bottle_close_motion']='fast'
    width,evidence=close(arm,config)
    assert width==68. and clock.t==pytest.approx(.06)
    assert [row[1] for row in clock.commands]==[67500,66700,65900,67250]
    assert [row[2] for row in clock.commands]==[620,620,620,500]
    assert evidence['close_motion']=='fast'
    assert evidence['target_rate_feedback_mm_s']==40.


def test_fast_target_uses_elapsed_time_and_original_endpoint(monkeypatch,tmp_path):
    arm,clock,config=fixture(monkeypatch,tmp_path,force=lambda c:0.,opening=lambda c:84.6)
    config['bottle_close_motion']='fast'
    monkeypatch.setattr(jaw,'BOTTLE_FAST_CLOSE_TIMEOUT_S',3.)
    def wait(dt):clock.t+=.06 if len(clock.commands)%3==0 else dt
    arm.wait=wait
    with pytest.raises(RuntimeError,match='未大于 0.5'):close(arm,config)
    assert clock.commands[0][1]==84100
    assert clock.commands[-1][1]==5000
    assert all(5000<=target<=84100 and effort==620 for _,target,effort in clock.commands)
    assert all(b[1]<a[1] for a,b in zip(clock.commands,clock.commands[1:]))
    for elapsed,target,_ in clock.commands:
        assert target==pytest.approx(round(max(5.,84.1-40.*elapsed)*1000),abs=1.)


def test_fast_close_stops_at_two_seconds_without_claiming_grasp(monkeypatch,tmp_path):
    arm,clock,config=fixture(monkeypatch,tmp_path,force=lambda c:-.51 if c.t>=2.2 else -.10)
    config['bottle_close_motion']='fast'
    with pytest.raises(RuntimeError,match='闭爪等待 2 秒'):
        close(arm,config)
    assert 2.<=clock.t<2.1
    assert not (tmp_path/'contact.json').exists()
    failure=json.loads((tmp_path/'gripper_close_failure.json').read_text())
    assert failure['contact_confirmed'] is False


def test_fast_profile_removes_software_delay_in_a_simulated_jaw(monkeypatch,tmp_path):
    """Exercise real command/feedback timing; this is not a hardware speed claim."""
    durations={}
    for mode in ('incremental','fast'):
        run=tmp_path/mode;run.mkdir()
        arm,clock,config=fixture(monkeypatch,run)
        config['bottle_close_motion']=mode
        jaw=SimpleNamespace(width=84.6,target=84.6,effort=0)
        command=arm.robot.GripperCtrl
        def send(target,effort,*args):
            command(target,effort,*args);jaw.target=target/1000; jaw.effort=effort
        def wait(dt):
            travel=(jaw.target-jaw.width)*(1.-np.exp(-dt/.03))
            jaw.width=max(64.5,jaw.width+float(np.clip(travel,-60.*dt,60.*dt)))
            clock.t+=dt
        arm.robot.GripperCtrl=send;arm.wait=wait
        arm.grip=lambda:{'opening_mm':jaw.width,
            'effort_nm':-min(.62,.04+.25*max(0.,jaw.width-jaw.target)),
            'timestamp_s':100+clock.t,'enabled':True,'status_code':64}
        width,evidence=close(arm,config)
        assert width==pytest.approx(64.5)  # No unloaded torque false positive in this model.
        assert clock.commands[-1][2]==500
        assert evidence['confirmed_abs_effort_nm']>.5
        durations[mode]=evidence['elapsed_s']
    assert durations['fast']<2.
    assert durations['incremental']>4.


@pytest.mark.parametrize('mode',[None,'incremental','fast'])
def test_close_mode_cli_only_overrides_runtime_configuration(monkeypatch,mode):
    args=['bottle_pick.py','--check-waypoints']
    if mode is not None:args+=['--gripper-close-mode',mode]
    monkeypatch.setattr(sys,'argv',args)
    seen=[]
    monkeypatch.setattr(pick,'waypoint_report',lambda c:seen.append(c.get('bottle_close_motion','incremental')) or {})
    monkeypatch.setattr(pick,'CameraSource',lambda:pytest.fail('offline option must not connect hardware'))
    pick.main()
    assert seen==[mode or 'fast']


def test_torque_grasp_preserves_its_existing_hold_without_second_force_reduction(monkeypatch,tmp_path):
    arm,clock,config=fixture(monkeypatch,tmp_path,
        force=lambda c:{0:.02,620:-.51,500:-.42,400:-.23}[c.effort])
    width,evidence=close(arm,config)
    held=release.prepare_transfer_hold(arm,width,evidence,config)
    assert held==width
    assert [row[2] for row in clock.commands]==[620,500]
    report=json.loads((tmp_path/'transfer_hold.json').read_text())
    assert report['status']=='existing_torque_hold_preserved'
    assert report['effort_mNm']==500 and report['extra_gripper_command_sent'] is False


@pytest.mark.parametrize('force',[.5,.499,float('nan'),.751])
def test_new_grasp_record_cannot_claim_success_without_valid_crossing(force):
    assert not pick.grasp_contact_confirmed({'status':'torque_threshold_grasped',
                                           'confirmed_abs_effort_nm':force})


def test_historical_seated_grasp_record_remains_readable():
    assert pick.grasp_contact_confirmed({'status':'post_contact_centering_seated'})
