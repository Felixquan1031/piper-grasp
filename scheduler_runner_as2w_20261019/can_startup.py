"""Grasp startup preparation with injected feedback; importing opens no hardware."""
from piper_gripper import sdk as jaw_sdk
import copy
import json
from pathlib import Path
import time

FEEDBACK_TIMEOUT_S=1.2
ENABLE_TIMEOUT_S=3.
MODE_TIMEOUT_S=1.2
COMMAND_INTERVAL_S=.05


def prepare_can_movej(arm,read_state,check_state,*,clock=time):
    """Reuse existing health/ownership checks, then confirm live CAN/MOVEJ.

    Only drive-enable and control-mode commands are used. Joint targets,
    homing, gripper targets and the original grasp routine are not run here.
    """
    report=dict(status='starting',enable_attempts=0,can_mode_commands=0,
                joint_targets_sent=False,gripper_commands_sent=False)
    started=clock.monotonic()

    def sample():
        deadline=clock.monotonic()+FEEDBACK_TIMEOUT_S
        while True:
            arm.cancel_check();state=read_state(arm.robot)
            low=arm.robot.GetArmLowSpdInfoMsgs()
            missing=[i for i in range(1,7) if getattr(low,f'motor_{i}').can_id!=0x260+i]
            stamps=[*state['timestamps'],jaw_sdk.timestamp(arm.robot)]
            if not missing and all(stamp>0 and 0<=clock.time()-stamp<=.3 for stamp in stamps):
                # The original checker admits healthy standby/CAN only. Faults,
                # emergency stop and teaching/other control modes still fail.
                check_state(state,require_enabled=False,allow_standby=True,now=clock.time())
                arm.check_feedback_targets(state['joints_mdeg'])
                return state
            if clock.monotonic()>=deadline:
                raise RuntimeError('抓取启动未收到完整新鲜 CAN 反馈，未继续启动')
            arm.wait(.01)

    def disabled(state):return [i+1 for i,motor in enumerate(state['motors']) if not motor['enabled']]

    try:
        state=sample();report['initial_state']=copy.deepcopy(state)
        deadline=clock.monotonic()+ENABLE_TIMEOUT_S
        if disabled(state):arm.event('startup_auto_enable','抓取启动：等待六轴驱动使能反馈')
        while disabled(state):
            arm.cancel_check()
            if clock.monotonic()>=deadline:raise RuntimeError('抓取启动自动使能超时，未继续抓取')
            arm.robot.EnablePiper();report['enable_attempts']+=1
            arm.wait(COMMAND_INTERVAL_S);state=sample()

        if state['mode']!=1 or state['move_mode']!=1:
            arm.event('startup_can_control','抓取启动：正在切换 CAN / MOVEJ')
            deadline=clock.monotonic()+MODE_TIMEOUT_S
            while True:
                arm.cancel_check()
                if clock.monotonic()>=deadline:raise RuntimeError('抓取启动切换 CAN / MOVEJ 超时，未继续抓取')
                command_time=clock.time()
                arm.robot.MotionCtrl_2(1,1,arm.speed,0);report['can_mode_commands']+=1
                arm.wait(COMMAND_INTERVAL_S);state=sample()
                if disabled(state):raise RuntimeError('切换 CAN / MOVEJ 期间驱动失能，未继续抓取')
                if state['mode']==1 and state['move_mode']==1 and state['timestamps'][1]>command_time:break

        check_state(state,require_enabled=True,allow_standby=False,now=clock.time())
        report.update(status='ready',final_state=copy.deepcopy(state))
        arm.event('startup_can_ready','CAN / MOVEJ 与六轴使能反馈已确认，继续原抓取就绪检查')
        return report
    except Exception as error:
        report.update(status='rejected',error=str(error));raise
    finally:
        report['elapsed_s']=clock.monotonic()-started
        (Path(arm.run)/'startup_can_movej.json').write_text(
            json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


def install_startup(controller_classes,prepare):
    """Add startup preparation before each original connection readiness gate."""
    for cls in controller_classes:
        original=cls.wait_for_connection_feedback
        if getattr(original,'scheduler_can_startup',False):continue

        def ready(self,_original=original):
            if getattr(self,'_scheduler_can_starting',False):return _original(self)
            self._scheduler_can_starting=True
            try:
                prepare(self)
                return _original(self)
            finally:self._scheduler_can_starting=False

        ready.scheduler_can_startup=True
        cls.wait_for_connection_feedback=ready
