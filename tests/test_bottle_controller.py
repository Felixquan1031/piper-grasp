"""Bottle CAN readiness retries; no hardware access."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_controller as controller
import grasp_engine as engine


def test_bottle_controller_defaults_to_18_without_changing_shared_limit(tmp_path):
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    assert arm.speed==18
    assert controller.common.Controller.max_speed_percent==10
    for speed in (19,0,True,18.5):
        with pytest.raises(ValueError,match='1–18'):
            controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path,speed)


@pytest.mark.parametrize('loaded',[True,False])
def test_stop_keeps_bounded_loaded_hold_and_retains_empty_gripper_policy(monkeypatch,tmp_path,loaded):
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    commands=[]
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:None,JointCtrl=lambda *a:None,
                              GripperCtrl=lambda *a:commands.append(a))
    arm.touched_arm=arm.touched_grip=True
    monkeypatch.setattr(engine,'read_state',lambda r:{'joints_mdeg':[0]*6})
    monkeypatch.setattr(engine,'check_state',lambda s:None)
    monkeypatch.setattr(controller.time,'time',lambda:100.)
    arm.grip=lambda:dict(opening_mm=63.6,effort_nm=-.305,enabled=True,timestamp_s=100.,status_code=64)
    if loaded:
        arm.bottle_hold_command={'target_feedback_mm':62.55,'effort_mNm':500,'reference_opening_mm':63.3}
    arm.hold_after_stop()
    assert commands==[(62550,500,1,0)] if loaded else commands==[(63600,100,1,0)]
    evidence=json.loads((tmp_path/'stop_hold.json').read_text())
    assert evidence['arm_hold_sent'] and evidence['gripper_hold_sent']


@pytest.mark.parametrize('change',[{'enabled':False},{'timestamp_s':99.},
                                 {'opening_mm':66.},{'effort_nm':-.751}])
def test_loaded_stop_does_not_replace_faulty_gripper_with_empty_hold(monkeypatch,tmp_path,change):
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    commands=[];arm.touched_arm=arm.touched_grip=True
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:None,JointCtrl=lambda *a:None,
                              GripperCtrl=lambda *a:commands.append(a))
    monkeypatch.setattr(engine,'read_state',lambda r:{'joints_mdeg':[0]*6})
    monkeypatch.setattr(engine,'check_state',lambda s:None)
    monkeypatch.setattr(controller.time,'time',lambda:100.)
    arm.grip=lambda:{'opening_mm':63.6,'effort_nm':-.305,'enabled':True,
                    'timestamp_s':100.,'status_code':64,**change}
    arm.bottle_hold_command={'target_feedback_mm':62.55,'effort_mNm':500,'reference_opening_mm':63.3}
    arm.hold_after_stop()
    assert not commands
    assert not json.loads((tmp_path/'stop_hold.json').read_text())['gripper_hold_sent']


@pytest.mark.parametrize('reference,actual',[(84.5,85.5),(84.5,86.5),(84.3,86.3),(61.4,59.4)])
def test_bottle_holding_accepts_up_to_two_mm_including_recorded_opening_drift(
        monkeypatch,tmp_path,reference,actual):
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    state={'joints_mdeg':[0]*6,'move_mode':1}
    monkeypatch.setattr(engine,'read_state',lambda robot:state)
    monkeypatch.setattr(engine,'check_state',lambda state:None)
    arm.grip=lambda:{'opening_mm':actual,'enabled':True}
    assert arm.state(holding=reference) is state
    assert controller.common.Controller.holding_opening_tolerance_mm==.8


@pytest.mark.parametrize('actual,enabled,reason',[(86.501,True,'偏差超过 2 mm'),
                                                (82.499,True,'偏差超过 2 mm'),
                                                (84.5,False,'夹爪失能')])
def test_bottle_holding_still_rejects_large_drift_or_disabled_gripper(
        monkeypatch,tmp_path,actual,enabled,reason):
    arm=controller.BottleController(controller.common.NoCamera(),threading.Event(),tmp_path)
    monkeypatch.setattr(engine,'read_state',lambda robot:{'joints_mdeg':[0]*6,'move_mode':1})
    monkeypatch.setattr(engine,'check_state',lambda state:None)
    clock=[0.]
    arm.grip=lambda:{'opening_mm':actual,'enabled':enabled,'timestamp_s':100.+clock[0]}
    if enabled:
        for stamp in (0.,.02):
            clock[0]=stamp;arm.state(holding=84.5)
        for _ in range(5):arm.state(holding=84.5)  # Cached frame is not a third sample.
        clock[0]=.04
    with pytest.raises(RuntimeError,match=reason):arm.state(holding=84.5)
    if enabled:assert arm.feedback_failure['consecutive_samples']==3


def fake_arm(tmp_path,sequence):
    arm=object.__new__(controller.BottleController)
    arm.run=tmp_path;arm.stopped=threading.Event();arm.camera_source=SimpleNamespace(failed=False,health=lambda:None)
    arm.events=[];arm.wait=lambda seconds:None;arm.cancel_check=lambda:None
    rows=iter(sequence);arm.state=lambda **kw:next(rows)
    arm.event=lambda *args,**kw:arm.events.append((args,kw))
    return arm


def good_state():
    return {'timestamps':[100.,100.,100.],'joints_mdeg':[0]*6}


def test_fresh_feedback_retries_only_stale_can_and_records_success(monkeypatch,tmp_path):
    clock=[100.];monkeypatch.setattr(controller.time,'time',lambda:clock[0]);calls=[0]
    def state(**kw):
        calls[0]+=1
        if calls[0]<3:raise ValueError(controller.CAN_STALE)
        return good_state()
    arm=fake_arm(tmp_path,[]);arm.state=state;arm.wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds)
    result=arm.require_fresh_feedback_after_pause()
    assert result['joints_mdeg']==[0]*6 and calls[0]==3
    report=json.loads((tmp_path/'can_feedback_refresh.json').read_text())
    assert report['status']=='fresh' and report['attempts']==3 and arm.events


def test_fresh_feedback_does_not_retry_controller_fault(tmp_path):
    arm=fake_arm(tmp_path,[]);arm.state=lambda **kw:(_ for _ in ()).throw(ValueError('主控制器报告异常'))
    with pytest.raises(ValueError,match='主控制器报告异常'):arm.require_fresh_feedback_after_pause()
    assert json.loads((tmp_path/'can_feedback_refresh.json').read_text())['status']=='rejected'


def test_fresh_feedback_timeout_reports_last_state_without_motion(monkeypatch,tmp_path):
    clock=[100.];monkeypatch.setattr(controller.time,'time',lambda:clock[0])
    arm=fake_arm(tmp_path,[]);arm.state=lambda **kw:(_ for _ in ()).throw(ValueError(controller.CAN_STALE))
    arm.wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds)
    with pytest.raises(RuntimeError,match='在 0.3 秒内未等到'):arm.require_fresh_feedback_after_pause(timeout_s=.3)
    report=json.loads((tmp_path/'can_feedback_refresh.json').read_text())
    assert report['status']=='timeout' and report['motion_commanded'] is False


def test_startup_allows_camera_starting_and_retries_longer(monkeypatch,tmp_path):
    clock=[100.];monkeypatch.setattr(controller.time,'time',lambda:clock[0]);arm=fake_arm(tmp_path,[]);attempts=[0]
    def state(**kw):
        attempts[0]+=1
        if attempts[0]<4:raise RuntimeError('相机正在启动')
        return good_state()
    arm.state=state;arm.wait=lambda seconds:clock.__setitem__(0,clock[0]+seconds)
    assert arm.wait_for_connection_feedback()['joints_mdeg']==[0]*6 and attempts[0]==4
    report=json.loads((tmp_path/'can_feedback_refresh.json').read_text())
    assert report['stage']=='startup' and report['status']=='fresh'


def test_startup_preserves_camera_failure_as_hard_error(tmp_path):
    arm=fake_arm(tmp_path,[]);arm.camera_source.failed=True;arm.state=lambda **kw:(_ for _ in ()).throw(RuntimeError('相机正在启动'))
    with pytest.raises(RuntimeError,match='相机正在启动'):arm.wait_for_connection_feedback()


def test_bottle_gripper_separates_driver_fault_from_stale(monkeypatch,tmp_path):
    arm=object.__new__(controller.BottleController);arm.run=tmp_path;now=[100.];monkeypatch.setattr(controller.time,'time',lambda:now[0])
    class Robot:
        def __init__(self,status,stamp):self.msg=SimpleNamespace(time_stamp=stamp,gripper_state=SimpleNamespace(status_code=status,grippers_angle=84400,grippers_effort=0,foc_status=SimpleNamespace(driver_enable_status=True)))
        def GetArmGripperMsgs(self):return self.msg
    arm.robot=Robot(1,100.)
    with pytest.raises(RuntimeError,match='驱动故障'):arm.grip()
    arm.robot=Robot(0,99.)
    with pytest.raises(RuntimeError,match='夹爪反馈过期'):arm.grip()
