"""Joint/gripper command overlap with simulated feedback; no device access."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_controller as controller
import grasp_engine as engine


def virtual_arm(monkeypatch,tmp_path,*,opening_seconds=.7,synchronized=False):
    clock=SimpleNamespace(t=0.,q=np.array([0.,10.,-50.,0.,20.,0.]),
                          jaw_start=None,jaw_target=None,commands=[],events=[],failure=None,
                          offset=.7,drift=False)
    monkeypatch.setattr(controller.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(controller.time,'time',lambda:100.+clock.t)
    cls=controller.SynchronizedBottleController if synchronized else controller.BottleController
    arm=cls(controller.common.NoCamera(),threading.Event(),tmp_path,18)
    arm.bottle_motion_checks='endpoint_only'
    arm.bottle_motion_profile='synchronized' if synchronized else 'endpoint'
    def gripper_command(target,effort,*args):
        clock.commands.append(('gripper',clock.t,target,effort))
        if clock.jaw_start is None:clock.jaw_start=clock.t
        clock.jaw_target=target/1000
    def joint_command(*values):
        clock.commands.append(('joint',clock.t,values))
        clock.q=np.asarray(values)/1000
    def gripper_feedback():
        if clock.failure=='gripper_fault':raise RuntimeError('夹爪驱动故障')
        if clock.failure=='stale_gripper':raise RuntimeError(controller.GRIPPER_STALE)
        progress=(0. if clock.jaw_start is None else
                  min(1.,(clock.t-clock.jaw_start)/opening_seconds))
        opening=-.5 if clock.jaw_target is None else -.5+progress*(clock.jaw_target-clock.offset+.5)
        if clock.drift and clock.t>1.6:opening-=3.
        return {'opening_mm':opening,'effort_nm':.28,'enabled':clock.failure!='disabled',
                'timestamp_s':100.+clock.t,'status_code':64}
    arm.grip=gripper_feedback
    arm.robot=SimpleNamespace(GripperCtrl=gripper_command,JointCtrl=joint_command,
        MotionCtrl_2=lambda *args:None,ArmParamEnquiryAndConfig=lambda *args:None,
        GetGripperTeachingPendantParamFeedback=lambda:SimpleNamespace(time_stamp=100.+clock.t,
            arm_gripper_teaching_param_feedback=SimpleNamespace(max_range_config=100)))
    monkeypatch.setattr(engine,'read_state',lambda robot:{
        'joints_mdeg':np.rint(clock.q*1000).astype(int).tolist(),
        'timestamps':[100.+clock.t]*3,'move_mode':1})
    def check_state(state):
        if clock.failure=='CAN':raise RuntimeError(controller.CAN_STALE)
    monkeypatch.setattr(engine,'check_state',check_state)
    def wait(dt):
        arm.cancel_check();clock.t+=dt
    arm.wait=wait
    arm.event=lambda phase,*args,**kwargs:clock.events.append((phase,clock.t))
    return arm,clock


@pytest.mark.parametrize('synchronized',[False,True])
@pytest.mark.parametrize('gpu_trajectory',[False,True])
def test_opening_overlaps_joint_stream_without_changing_its_clock(monkeypatch,tmp_path,synchronized,gpu_trajectory):
    arm,clock=virtual_arm(monkeypatch,tmp_path,synchronized=synchronized)
    callbacks=[]
    arm.start_approach_opening(85.4,on_open=lambda:callbacks.append(clock.t))
    assert clock.jaw_start is not None and arm.approach_opening is None
    start=clock.q.copy();target=start+[2,20,-20,0,-20,1]
    options={'trajectory':np.linspace(start,target,30)} if gpu_trajectory else {}
    controller.stream_bottle_fixed_time(arm,target,holding=arm.approach_opening,**options)
    end=clock.t
    actual=arm.finish_approach_opening()
    joints=[row for row in clock.commands if row[0]=='joint']
    gripper=[row for row in clock.commands if row[0]=='gripper']
    opened=next(t for name,t in clock.events if name=='open')
    assert joints[0][1]<opened<joints[-1][1]
    assert any(joints[0][1]<row[1]<joints[-1][1] for row in gripper)
    assert callbacks==[opened] and actual==pytest.approx(84.7)
    assert clock.t==end and arm.approach_opening_task is None
    assert all(row[2:]==(85400,200) for row in gripper)
    rows=[json.loads(row) for row in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    assert joints[-1][1]-joints[0][1]==pytest.approx(rows[-1]['duration_s'])
    assert all(row['path_time_s']==pytest.approx(min(row['elapsed_s'],row['duration_s'])) for row in rows)
    opening=json.loads((tmp_path/'gripper_open_result.json').read_text())
    assert opening['stability_required'] is False
    assert opening['settled_feedback_mm']>=84.4
    assert not opening['arm_stationarity_trip_enabled'] and not opening['torque_trip_enabled']
    assert json.loads((tmp_path/'parallel_opening.json').read_text())['wait_before_grasp_s']==0.


def test_parallel_open_accepts_first_target_feedback_without_stability_window(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path,opening_seconds=.01)
    arm.start_approach_opening(85.4)
    arm.wait(.05)
    arm.state()
    assert arm.finish_approach_opening()>=84.4
    report=json.loads((tmp_path/'gripper_open_result.json').read_text())
    assert report['stability_required'] is False
    assert len(report['samples'])<5
    assert clock.t<.5


def test_short_approach_waits_for_existing_opening_acceptance_at_pregrasp(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path,opening_seconds=2.8)
    arm.start_approach_opening(85.4)
    controller.stream_bottle_fixed_time(arm,clock.q+[0,1,-1,0,-1,0])
    assert arm.approach_opening is None
    before=clock.t;commands=len(clock.commands)
    arm.finish_approach_opening()
    assert clock.t>before+1.
    assert all(row[0]=='gripper' for row in clock.commands[commands:])
    assert ('opening_wait',before) in clock.events
    assert arm.approach_opening==pytest.approx(84.7)
    assert json.loads((tmp_path/'parallel_opening.json').read_text())['wait_before_grasp_s']>1.


def test_opening_drift_check_resumes_inside_same_approach_segment(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    clock.drift=True
    arm.start_approach_opening(85.4)
    try:
        with pytest.raises(RuntimeError,match='开口偏差超过 2 mm'):
            controller.stream_bottle_fixed_time(arm,clock.q+[0,30,-30,0,-30,0])
        assert any(name=='open' for name,_ in clock.events)
    finally:arm.cancel_approach_opening()


@pytest.mark.parametrize('failure',['CAN','gripper_fault','stale_gripper','disabled','stop','motion_error'])
def test_failure_cancels_opening_without_a_background_command_writer(monkeypatch,tmp_path,failure):
    arm,clock=virtual_arm(monkeypatch,tmp_path,opening_seconds=2.)
    arm.start_approach_opening(85.4)
    original_wait=arm.wait
    def wait(dt):
        original_wait(dt)
        if failure=='stop':arm.stopped.set()
        elif failure=='motion_error':raise RuntimeError('motion_error')
        else:clock.failure=failure
    arm.wait=wait
    try:
        with pytest.raises(RuntimeError):
            controller.stream_bottle_fixed_time(arm,clock.q+[0,20,-20,0,-20,0])
    finally:arm.cancel_approach_opening()
    count=len(clock.commands)
    clock.failure=None;arm.stopped.clear();clock.t+=10.
    arm.state()
    assert len(clock.commands)==count
    assert arm.approach_opening_task is None
    assert not (tmp_path/'gripper_open_result.json').exists()


def test_jammed_opening_retains_original_timeout_and_never_passes_join(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    clock.offset=2.
    arm.start_approach_opening(85.4)
    controller.stream_bottle_fixed_time(arm,clock.q+[0,1,-1,0,-1,0])
    with pytest.raises(RuntimeError,match='夹爪连续张开未到位'):arm.finish_approach_opening()
    assert clock.t>=25.2 and arm.approach_opening_task is None
    assert not (tmp_path/'parallel_opening.json').exists()


def test_range_failure_precedes_first_joint_or_gripper_command(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    arm.robot.GetGripperTeachingPendantParamFeedback=lambda:SimpleNamespace(time_stamp=0.)
    try:
        with pytest.raises(RuntimeError,match='夹爪量程反馈缺失'):arm.start_approach_opening(85.4)
    finally:arm.cancel_approach_opening()
    assert not clock.commands


def test_failed_opening_operation_cannot_be_lost_by_feedback_retry(monkeypatch,tmp_path):
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    def operation(*args,**kwargs):
        yield .05
        raise RuntimeError(controller.CAN_STALE)
    arm.open_empty_steps=operation
    arm.start_approach_opening(85.4)
    clock.t+=.1
    with pytest.raises(RuntimeError,match=controller.CAN_STALE):arm.state()
    # A caller may retry stale CAN reads. The failed generator must still
    # surface its error, rather than becoming a pending task with no work.
    with pytest.raises(RuntimeError,match=controller.CAN_STALE):arm.state()
    with pytest.raises(RuntimeError,match=controller.CAN_STALE):arm.finish_approach_opening()
    assert arm.approach_opening_task is None
