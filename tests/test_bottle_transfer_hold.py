"""Bottle-only transfer force handling; simulated feedback, never hardware."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'examples/piper_samples'))
import bottle_resume_release as release
import bottle_resume_after_transfer_corridor as interrupted
import bottle_resume_after_transfer_force as recovery


CONTACT = {'status': 'post_contact_centering_seated', 'target_feedback_mm': 61.7,
           'median_opening_feedback_mm': 64.2}
TORQUE_CONTACT = {**CONTACT,'status':'torque_threshold_grasped','target_feedback_mm':63.45,
                  'confirmed_abs_effort_nm':.501,'hold_effort_mNm':500}
CONFIG = {'continuous_hold_effort_mNm': 500,
          'bottle_transfer': {'hold_effort_mNm': 400, 'hold_preload_feedback_mm': .75}}


def fixture(monkeypatch, tmp_path, force=lambda t: -.42, opening=lambda t: 64.2):
    clock = SimpleNamespace(t=0., commands=[])
    monkeypatch.setattr(release.time, 'time', lambda: 100.+clock.t)
    monkeypatch.setattr(release.time, 'monotonic', lambda: clock.t)
    def command(*args): clock.commands.append(args)
    arm = SimpleNamespace(run=tmp_path, touched_grip=False,
        state=lambda: {'joints_mdeg': [-149302,66170,-68854,503,37096,0]},
        grip=lambda: {'opening_mm': opening(clock.t), 'effort_nm': force(clock.t),
                      'timestamp_s': 100.+clock.t, 'enabled': True, 'status_code': 64},
        cancel_check=lambda: None, event=lambda *args: None,
        wait=lambda dt: setattr(clock,'t',clock.t+dt),
        robot=SimpleNamespace(GripperCtrl=command))
    return arm, clock


def test_reduce_old_preload_and_hold_force_once_before_motion(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path)
    width = release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    assert width == pytest.approx(64.2)
    assert clock.commands == [(63450,400,1,0)]
    report = json.loads((tmp_path/'transfer_hold.json').read_text())
    assert report['previous_target_feedback_mm'] == 61.7
    assert report['preload_feedback_mm'] == pytest.approx(.75)
    assert report['median_abs_effort_nm'] == pytest.approx(.42)
    assert report['hard_limit_nm'] == .75
    assert report['independent_left_right_force_sensors'] is False


def test_new_torque_hold_is_reused_without_dwell_or_another_gripper_command(monkeypatch,tmp_path):
    arm,clock=fixture(monkeypatch,tmp_path,force=lambda t:-.305)
    width=release.prepare_transfer_hold(arm,64.2,TORQUE_CONTACT,CONFIG)
    assert width==64.2 and clock.t==0 and clock.commands==[]
    assert arm.bottle_hold_command['effort_mNm']==500
    assert json.loads((tmp_path/'transfer_hold.json').read_text())['legacy_preparation_skipped']


@pytest.mark.parametrize('problem',['force','opening'])
def test_pretransfer_resolves_one_bad_read_without_sending_a_hold_command(monkeypatch,tmp_path,problem):
    arm,clock=fixture(monkeypatch,tmp_path,
        force=lambda t:-.76 if problem=='force' and not t else -.42,
        opening=lambda t:66.3 if problem=='opening' and not t else 64.2)
    assert release.prepare_transfer_hold(arm,64.2,TORQUE_CONTACT,CONFIG)==pytest.approx(64.2)
    assert clock.t==pytest.approx(.02) and not clock.commands


@pytest.mark.parametrize('change',[{'enabled':False},{'timestamp_s':99.},
    {'status_code':65},{'effort_nm':-.751},{'effort_nm':-.651},{'opening_mm':66.201}])
def test_reused_torque_hold_keeps_live_driver_opening_and_overload_guards(monkeypatch,tmp_path,change):
    arm,clock=fixture(monkeypatch,tmp_path)
    grip=arm.grip;arm.grip=lambda:{**grip(),**change}
    with pytest.raises(RuntimeError):release.prepare_transfer_hold(arm,64.2,TORQUE_CONTACT,CONFIG)
    assert not clock.commands and not (tmp_path/'transfer_hold.json').exists()


@pytest.mark.parametrize('axis,start,end,accepted',[
    (3,-431,0,True),(5,0,-431,True),(1,0,431,False),
    (3,10000,10431,False),(3,0,501,False)])
def test_legacy_hold_tolerates_only_bounded_near_zero_wrist_quantization(
        monkeypatch,tmp_path,axis,start,end,accepted):
    arm,clock=fixture(monkeypatch,tmp_path)
    def state():
        q=[0]*6;q[axis]=start if clock.t==0 else end
        return {'joints_mdeg':q,'motion_status':0}
    arm.state=state
    if accepted:
        release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    else:
        with pytest.raises(RuntimeError,match='关节离开原停位'):
            release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
        failure=json.loads((tmp_path/'transfer_hold_failure.json').read_text())
        assert failure['reason']=='joint_drift' and failure['joint_deviation_deg'][axis]>.4


def test_recorded_stable_low_torque_plateau_is_accepted(monkeypatch,tmp_path):
    # First ten feedback samples from 20261010_185758_bottle, previously rejected
    # despite fresh timestamps and a 0.2 mm opening spread.
    recorded = [(64.3,-.451),(64.4,-.290),(64.4,-.261),(64.4,-.272),
                (64.5,-.277),(64.5,-.257),(64.5,-.280),(64.5,-.268),
                (64.5,-.267),(64.5,-.276)]
    index = lambda t: min(round(t/.05),len(recorded)-1)
    arm, clock = fixture(monkeypatch,tmp_path,
        force=lambda t: recorded[index(t)][1],
        opening=lambda t: recorded[index(t)][0])
    contact = {**CONTACT,'target_feedback_mm':62.485,
               'median_opening_feedback_mm':64.8}
    width = release.prepare_transfer_hold(arm,64.8,contact,CONFIG)
    assert width == pytest.approx(64.5)
    assert clock.t == pytest.approx(.45)
    assert clock.commands == [(63550,400,1,0)]
    report = json.loads((tmp_path/'transfer_hold.json').read_text())
    assert report['median_abs_effort_nm'] == pytest.approx(.274)
    assert report['minimum_hold_effort_nm'] == .25
    assert report['maximum_hold_effort_nm'] == .62


@pytest.mark.parametrize('effort',[.25,.28,.62])
def test_transfer_hold_accepts_new_window_bounds(monkeypatch,tmp_path,effort):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t:-effort)
    release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    assert clock.t >= .4
    assert len(clock.commands) == 1


def test_below_new_minimum_still_times_out_with_measured_evidence(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t:-.249)
    with pytest.raises(RuntimeError,match='中位数 0.249.*0.25–0.62'):
        release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    assert clock.t >= 4.
    assert len(clock.commands) == 1
    assert not (tmp_path/'transfer_hold.json').exists()
    failure = json.loads((tmp_path/'transfer_hold_failure.json').read_text())
    assert failure['reason'] == 'stable_hold_timeout'
    assert failure['median_abs_effort_nm'] == pytest.approx(.249)
    assert failure['minimum_hold_effort_nm'] == .25
    assert failure['stable_window'] is True
    assert len(failure['recent_samples']) == 10


def test_acceptable_torque_without_stable_opening_is_rejected(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t:-.28,
        opening=lambda t:64.2 if round(t/.05)%2==0 else 64.5)
    with pytest.raises(RuntimeError,match='开口稳定窗口=False'):
        release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    failure = json.loads((tmp_path/'transfer_hold_failure.json').read_text())
    assert failure['median_abs_effort_nm'] == pytest.approx(.28)
    assert failure['stable_window'] is False
    assert failure['opening_spread_mm'] == pytest.approx(.3)


def test_existing_hard_overload_sends_no_new_hold(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t: -.76)
    with pytest.raises(RuntimeError,match='仍有过载'):
        release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    assert not clock.commands


def test_new_hard_overload_still_stops_and_records_sample(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t: -.42 if t<.05 else -.76)
    with pytest.raises(RuntimeError,match='0.75'):
        release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    assert len(clock.commands) == 1
    assert json.loads((tmp_path/'transfer_hold_failure.json').read_text())['effort_nm'] == -.76


def test_sustained_overload_stops_below_hard_trip(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t: -.42 if t==0 else -.7)
    with pytest.raises(RuntimeError,match='持续超过'):
        release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    assert clock.t < .5


def test_short_subhard_transient_is_not_stable_hold_evidence(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,
        force=lambda t: -.69 if .049<t<.099 else -.42)
    release.prepare_transfer_hold(arm,64.2,CONTACT,CONFIG)
    report = json.loads((tmp_path/'transfer_hold.json').read_text())
    assert all(abs(row['effort_nm'])<=.65 for row in report['samples'])


@pytest.mark.parametrize('kind',['weak','opening','stale','disabled','moved','missing'])
def test_prepare_never_moves_on_invalid_hold(monkeypatch,tmp_path,kind):
    arm, clock = fixture(monkeypatch,tmp_path)
    contact = CONTACT
    if kind=='weak': arm.grip = lambda: dict(opening_mm=64.2,effort_nm=-.1,
        timestamp_s=100+clock.t,enabled=True,status_code=64)
    if kind=='opening': arm.grip = lambda: dict(opening_mm=64.2 if clock.t==0 else 65.,
        effort_nm=-.42,timestamp_s=100+clock.t,enabled=True,status_code=64)
    if kind=='stale': arm.grip = lambda: dict(opening_mm=64.2,effort_nm=-.42,
        timestamp_s=99.,enabled=True,status_code=64)
    if kind=='disabled': arm.grip = lambda: dict(opening_mm=64.2,effort_nm=-.42,
        timestamp_s=100+clock.t,enabled=False,status_code=64)
    if kind=='moved': arm.state = lambda: {'joints_mdeg':[0,500 if clock.t else 0,0,0,0,0]}
    if kind=='missing': contact = {}
    with pytest.raises(RuntimeError): release.prepare_transfer_hold(arm,64.2,contact,CONFIG)
    assert not (tmp_path/'transfer_hold.json').exists()


@pytest.mark.parametrize('effort,preload',[(501,.75),(299,.75),(True,.75),(400,1.01),(400,.49)])
def test_hold_parameters_cannot_raise_force_or_unbounded_preload(effort,preload):
    with pytest.raises(ValueError):
        release.transfer_hold_settings({'bottle_transfer': {
            'hold_effort_mNm':effort,'hold_preload_feedback_mm':preload}})


def test_monitor_retains_hard_trip_and_actual_trigger(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t:-.751)
    monitor = release.TransferGripMonitor(arm,64.2)
    assert monitor.check(np.zeros(6),'basket_release_direct') is False
    assert monitor.check(np.zeros(6),'basket_release_direct') is False
    clock.t=.02;assert monitor.check(np.zeros(6),'basket_release_direct') is False
    clock.t=.04
    with pytest.raises(RuntimeError,match='实测 -0.751'):
        monitor.check(np.zeros(6),'basket_release_direct')
    error = json.loads((tmp_path/'transfer_failure.json').read_text())
    assert error['effort_nm'] == -.751 and error['phase'] == 'basket_release_direct'
    assert error['recent_samples'][-1]['effort_nm'] == -.751
    assert not clock.commands


@pytest.mark.parametrize('offset',[1.,2.,-2.,2.001,-2.001])
def test_transfer_monitor_uses_the_same_two_mm_opening_limit(monkeypatch,tmp_path,offset):
    arm,clock=fixture(monkeypatch,tmp_path,opening=lambda t:64.2+offset)
    monitor=release.TransferGripMonitor(arm,64.2)
    if abs(offset)<=2.:
        monitor.check(np.zeros(6),'basket_release_direct')
    else:
        for t in (0.,.02):
            clock.t=t
            assert monitor.check(np.zeros(6),'basket_release_direct') is False
        clock.t=.04
        with pytest.raises(RuntimeError,match='偏差超过 2 mm'):
            monitor.check(np.zeros(6),'basket_release_direct')
        error=json.loads((tmp_path/'transfer_failure.json').read_text())
        assert error['opening_tolerance_mm']==2.
        assert error['opening_deviation_mm']==pytest.approx(abs(offset))


def test_monitor_distinguishes_short_subhard_peak_from_sustained_overload(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t:-.7 if t<.1 else -.42)
    monitor = release.TransferGripMonitor(arm,64.2)
    for t in [0.,.05,.1,.2]:
        clock.t=t; monitor.check(np.zeros(6),'basket_release_direct')
    arm.grip = lambda: dict(opening_mm=64.2,effort_nm=-.7,
        timestamp_s=100+clock.t,enabled=True,status_code=64)
    for t in [.3,.35,.4]:
        clock.t=t; monitor.check(np.zeros(6),'basket_release_direct')
    clock.t=.5
    with pytest.raises(RuntimeError,match='持续超过'):
        monitor.check(np.zeros(6),'basket_release_direct')


def force_source():
    path=ROOT/'results/user_samples/20260930_165553_bottle'
    if not (path/'ERROR.json').is_file(): pytest.skip('recorded force fixture unavailable')
    return interrupted.load_source(path,allow_force_stop=True)


def test_recorded_stop_comes_from_stop_bundle_not_completed_turn():
    source = force_source()
    assert source['force_stop']
    assert source['stopped_deg'] == pytest.approx([-149.302,66.17,-68.854,.503,37.096,0])
    assert np.max(abs(source['stopped_deg']-source['turn_deg'])) > 20
    assert source['release_deg'] == pytest.approx([-149.3,114.305,-112.758,1.547,22.976,0])


def test_force_recovery_readonly_accepts_low_force_after_generic_stop_but_not_overload():
    source = force_source()
    grip = dict(opening_mm=64.1,effort_nm=-.1,enabled=True)
    assert interrupted.verify_live(source,source['stopped_deg'],grip) == 64.1
    with pytest.raises(RuntimeError,match='夹持反馈'):
        interrupted.verify_live(source,source['stopped_deg'],{**grip,'effort_nm':-.7})
    with pytest.raises(RuntimeError,match='0.4°'):
        interrupted.verify_live(source,source['stopped_deg']+[0,1,0,0,0,0],grip)


def test_remaining_plan_never_regrasp_lifts_or_repeats_j1(monkeypatch):
    source = force_source()
    monkeypatch.setattr(release,'check_transfer_pose',lambda *args:.02)
    monkeypatch.setattr(release,'plan_home',lambda *args:{'waypoints': ['raise','zero']})
    config = {**CONFIG,'bottle_transfer':{**CONFIG['bottle_transfer'],'return_home_after_release':True}}
    plan = interrupted.plan_resume(source,source['stopped_deg'],config)
    assert [row['name'] for row in plan['waypoints']] == ['basket_release_direct']
    assert plan['release_deg'] == pytest.approx(source['release_deg'])
    assert plan['automatic_home'] and plan['hold_contact'] == source['contact']


def test_execution_requires_on_site_confirmation_before_loading(monkeypatch):
    monkeypatch.setattr(interrupted,'load_source',lambda *a,**kw:pytest.fail('must not load'))
    with pytest.raises(SystemExit): recovery.main(['--source-run','unused','--execute'])


@pytest.mark.parametrize('contact',[
    CONTACT,
    TORQUE_CONTACT])
def test_bounded_hold_remaining_release_raise_home_in_order(monkeypatch,tmp_path,contact):
    arm, clock = fixture(monkeypatch,tmp_path)
    target = np.array([-149.3,114.305,-112.758,1.547,22.976,0.])
    arm.q = np.array([-149.302,66.17,-68.854,.503,37.096,0.])
    arm.opened = False; arm.motion_guard = arm.pose_guard = None
    arm.state = lambda holding=None: {'joints_mdeg':np.rint(arm.q*1000).astype(int).tolist()}
    arm.grip = lambda: {'opening_mm':85.4 if arm.opened else 64.2,
                       'effort_nm':.04 if arm.opened else -.42,
                       'timestamp_s':100.+clock.t,'enabled':True,'status_code':64}
    events = []
    arm.event = lambda *a,**kw:None
    arm.robot.GripperCtrl = lambda *args: events.append(('hold',args))
    def go(q, holding=None, *, retry_stopped_short=True):
        assert arm.motion_guard is None and retry_stopped_short is False
        arm.q = np.asarray(q)
        arm.pose_guard(arm.q)
        events.append(('joint',arm.q.tolist()))
    def opening(value,**kwargs):
        assert arm.q == pytest.approx(target)
        arm.opened = True; events.append(('open',value)); return value
    arm.go = go; arm.open_empty = opening
    retreat = target.copy(); retreat[1]-=1
    home = {'waypoints':[
        {'name':'retreat_raise','coordinated':True,'joint_deg':retreat.tolist()},
        {'name':'direct_home','coordinated':True,'joint_deg':[0.]*6}],
        'stationary_object':None,'retreat_raise_m':.08}
    monkeypatch.setattr(release,'check_transfer_pose',lambda *args:.02)
    monkeypatch.setattr(release.common,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(release,'plan_home',lambda *a:home)
    monkeypatch.setattr('gbag_motion.stream_to_landmark',
                        lambda *a,**kw:pytest.fail('must not stream intermediate goals'))
    config = {**CONFIG,'open_feedback_mm':85.4,'actual_max_opening_m':.07,
              'bottle_transfer':{**CONFIG['bottle_transfer'],'close_gripper_after_home':False}}
    plan = {'waypoints':[{'name':'basket_release_direct','coordinated':True,
                         'joint_deg':target.tolist()}], 'release_deg':target.tolist(),
            'home_plan':home,'hold_contact':contact}
    result = release.transfer_and_release(arm,plan,64.2,{},np.eye(4),config)
    if contact['status']=='torque_threshold_grasped':
        assert [event[0] for event in events]==['joint','open','joint','joint']
    else:
        assert [event[0] for event in events]==['hold','joint','open','joint','joint']
        assert events[0][1]==(63450,400,1,0)
    assert result['homing']['status'] == 'zero_reached'
    assert result['state']['joints_mdeg'] == [0]*6


def test_unstable_lower_hold_prevents_every_joint_and_release_command(monkeypatch,tmp_path):
    arm, clock = fixture(monkeypatch,tmp_path,force=lambda t:-.1)
    arm.motion_guard = arm.pose_guard = None
    arm.go = lambda *a,**kw: pytest.fail('must not move')
    arm.open_empty = lambda *a,**kw: pytest.fail('must not release')
    plan = {'waypoints':[], 'release_deg':[0.]*6, 'hold_contact':CONTACT}
    with pytest.raises(RuntimeError,match='未形成稳定转运保持'):
        release.transfer_and_release(arm,plan,64.2,{},np.eye(4),CONFIG)
