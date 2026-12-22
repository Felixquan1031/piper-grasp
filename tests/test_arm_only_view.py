"""No physical devices. Exercise the Go2 observation path without a jaw API."""
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_controller as ctrl
import bottle_high_table_start as ht
import grasp_engine
import high_table_gpu as gpu


@pytest.fixture
def simulation(monkeypatch,tmp_path):
    clock=SimpleNamespace(t=100.,q=[0]*6,commands=[],jaw_calls=[],fault=False)
    def wait(dt):
        clock.t+=max(float(dt),.00001)
    def unexpected(*args):
        clock.jaw_calls.append(args)
        pytest.fail('observation accessed gripper')
    def command(*q):
        clock.q=list(q)
        clock.commands.append(clock.q)
    def read(robot):
        return dict(joints_mdeg=clock.q[:],timestamps=[clock.t]*3,
                    mode=1,arm_status=0,move_mode=1,motion_status=0,teach_status=0,error_code=0,
                    motors=[dict(enabled=True,fault=clock.fault and i==0) for i in range(6)])
    monkeypatch.setattr(time,'time',lambda:clock.t)
    monkeypatch.setattr(time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(grasp_engine,'read_state',read)
    camera=SimpleNamespace(health=lambda:None,frame=lambda:dict(timestamp_s=clock.t,
        color=np.zeros((8,8,3),dtype=np.uint8),depth=np.full((8,8),.5)))
    arm=ctrl.BottleController(camera,threading.Event(),tmp_path,speed=5)
    arm.robot=SimpleNamespace(JointCtrl=command,MotionCtrl_2=lambda *a:None,
        GetArmGripperMsgs=unexpected,GripperCtrl=unexpected,ArmParamEnquiryAndConfig=unexpected,
        GetGripperTeachingPendantParamFeedback=unexpected)
    arm.wait=wait
    arm.event=lambda *a,**kw:None
    arm.arm_only_observation=True
    cfg=ht.configuration(ht.bp.load_config(ht.bp.CONFIG),5)
    arm.bottle_motion_checks=cfg['bottle_motion_checks']
    arm.bottle_motion_profile=cfg['bottle_motion_profile']
    cfg.update(gpu_high_table_socket='offline',prepare_open_view=False)
    monkeypatch.setattr(gpu,'view_assessment',lambda *a:dict(xmin_y=-.39))
    monkeypatch.setattr(ht.bp,'save_frame',lambda *a:None)
    return arm,clock,cfg


@pytest.mark.parametrize('speed',[5,7])
def test_zero_to_view_no_gripper_even_at_start_capture_and_stop(simulation,speed):
    arm,clock,cfg=simulation
    arm.speed=speed
    requested=[]
    arm.robot.MotionCtrl_2=lambda mode,kind,percent,*args:requested.append(percent)
    arm.wait_for_connection_feedback()
    ht.run_task(arm,cfg,SimpleNamespace(prepare_closed_view=False,execute=True),None,True)
    assert requested and set(requested)=={speed}
    trace=json.loads((arm.run/'joint_stream.jsonl').read_text().splitlines()[-1])
    assert trace['duration_s']==pytest.approx(ctrl.observation_duration(max(abs(gpu.VIEW)),speed))
    assert trace['intermediate_geometry_checks']
    assert (arm.run/'view_arrival.json').is_file()
    assert json.loads((arm.run/'observe_plan.json').read_text())['arm_only']
    assert np.allclose(clock.commands[-1],np.rint(gpu.VIEW*1000))
    assert len(clock.commands)>100
    arm.hold_after_stop()
    hold=json.loads((arm.run/'stop_hold.json').read_text())
    assert hold['arm_hold_sent'] and not hold['gripper_hold_sent']
    assert not clock.jaw_calls and not arm.touched_grip


def test_near_zero_no_gripper(simulation):
    arm,clock,cfg=simulation
    arm.speed=7
    clock.q=[0,0,-1000,0,500,0]
    gpu.prepare_view_start(arm,cfg,True)
    assert clock.commands[-1]==[0]*6
    assert not clock.jaw_calls and not arm.touched_grip


@pytest.mark.parametrize('arm_only,speed',[(True,8),(False,6)])
def test_observation_speed_limit_by_entry(simulation,arm_only,speed):
    arm,clock,cfg=simulation
    arm.arm_only_observation=arm_only
    arm.speed=speed
    with pytest.raises(RuntimeError,match='1 号位准备'):
        gpu.prepare_view_start(arm,cfg,True)
    with pytest.raises(RuntimeError,match='观察路径设置变化'):
        gpu.observe_from_zero(arm,cfg,True)
    assert not clock.commands


def test_joint_fault_still_blocks(simulation):
    arm,clock,cfg=simulation
    clock.fault=True
    with pytest.raises(ValueError,match='驱动异常'):
        arm.wait_for_connection_feedback()
    assert not clock.commands and not clock.jaw_calls


def test_grasp_still_checks_gripper(simulation):
    arm,clock,cfg=simulation
    arm.arm_only_observation=False
    def fault():raise RuntimeError('gripper fault')
    arm.grip=fault
    with pytest.raises(RuntimeError,match='gripper fault'):
        arm.state()


@pytest.mark.parametrize('options',[[],['--prepare-open-view'],['--prepare-closed-view'],
                                    ['--high-table','--stage','grasp','--execute']])
def test_arm_only_not_available_for_grasp_or_jaw_preparation(monkeypatch,options):
    monkeypatch.setattr(sys,'argv',['bottle_pick','--arm-only-view',*options])
    with pytest.raises(SystemExit) as error:
        ht.bp.main()
    assert error.value.code==2
