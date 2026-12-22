"""One bounded PiPER jog step for the calibration page.

Launched only by runner.py (`jog` message). Reuses the project's audited
Controller (strict joint limits, fresh-feedback, stopped confirmation) and the
same CAN/MOVEJ startup as grasping. Never touches the gripper, never disables
drives. Teaching / fault / e-stop states are rejected by the original checker.

    python jog_step.py --project '/home/user/Eye in hand' --mode joint --joint 3 --delta 2 --execute
    python jog_step.py --project ... --mode cartesian --axis z --delta 5 --execute   # delta in mm, arm-base frame
"""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__:
    from .can_startup import install_startup, prepare_can_movej
else:
    from can_startup import install_startup, prepare_can_movej

STATUS = 'jog_step_reached'
SPEED_PERCENT = 10
MAX_JOINT_STEP_DEG = 5.
MAX_CARTESIAN_STEP_MM = 10.
MAX_IK_JOINT_CHANGE_DEG = 8.
AXES = {'x': 0, 'y': 1, 'z': 2}


def validate(mode, joint, axis, delta):
    if mode == 'joint':
        if joint not in range(1, 7): raise ValueError('关节编号须为 1–6')
        if not 0 < abs(delta) <= MAX_JOINT_STEP_DEG: raise ValueError('单步关节点动不超过 5°')
    elif mode == 'cartesian':
        if axis not in AXES: raise ValueError('末端点动轴须为 x / y / z')
        if not 0 < abs(delta) <= MAX_CARTESIAN_STEP_MM: raise ValueError('单步末端点动不超过 10 mm')
    else: raise ValueError('点动模式无效')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--mode', choices=('joint', 'cartesian'), required=True)
    p.add_argument('--joint', type=int); p.add_argument('--axis'); p.add_argument('--delta', type=float, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args(); validate(a.mode, a.joint, a.axis, a.delta)
    if not a.execute:
        print(json.dumps({'valid': True, 'hardware_opened': False, 'motion_commands_sent': False})); return
    project = a.project.resolve()
    sys.path[:0] = [str(project / 'examples/piper_samples'), str(project / 'scripts'), str(project / 'src')]
    import numpy as np
    import yaml
    import common
    from common import Controller, NoCamera, context, check_calibration, write_json, fail
    from eye_in_hand_toolkit.jog_control import read_state, check_state, LIMITS_MDEG
    from eye_in_hand_toolkit.joint_model import model_pose
    from bottle_planning import solve_ik

    install_startup((common.Controller,), lambda arm: prepare_can_movej(arm, read_state, check_state))

    class JogController(Controller):
        max_speed_percent = SPEED_PERCENT
        allowed = None

        def go(self, target, holding=None):
            target = np.asarray(target, float)
            if self.allowed is None or not np.array_equal(target, self.allowed): raise ValueError('未配置的点动目标')
            Controller.go(self, target, holding=holding, retry_stopped_short=False)
            return np.asarray(self.state()['joints_mdeg'], float) / 1000

    check_calibration()
    calibration = yaml.safe_load((project / 'results/eye_in_hand.yaml').read_text())
    stop, run = context('calibration_jog')
    arm = JogController(NoCamera(), stop, run, SPEED_PERCENT, motion='smooth')
    with arm.connection():
        try:
            current = np.asarray(arm.state()['joints_mdeg'], float) / 1000
            target = current.copy()
            if a.mode == 'joint':
                target[a.joint - 1] += a.delta
            else:
                flange = np.asarray(model_pose(current, calibration['robot_model']), float)
                goal = flange.copy(); goal[AXES[a.axis], 3] += a.delta / 1000.
                target = np.asarray(solve_ik(goal, current, calibration), float)
                change = np.abs(target - current)
                if change.max() > MAX_IK_JOINT_CHANGE_DEG:
                    raise RuntimeError('该方向逆解需要关节大幅翻转（%.1f°），未执行；请改用关节点动' % change.max())
            target = np.round(target, 3)
            for i, (q, (low, high)) in enumerate(zip(target, LIMITS_MDEG)):
                if not low <= q * 1000 <= high: raise RuntimeError('关节 %d 将超出限位，未执行点动' % (i + 1))
            arm.allowed = target
            write_json(run / 'plan.json', {'initial_deg': current.tolist(), 'target_deg': target.tolist(), 'mode': a.mode,
                       'joint': a.joint, 'axis': a.axis, 'delta': a.delta, 'speed_percent': SPEED_PERCENT,
                       'gripper_commands_sent': False})
            final = arm.go(target)
            result = {'status': STATUS, 'initial_deg': current.tolist(), 'target_deg': target.tolist(),
                      'final_deg': final.tolist(), 'mode': a.mode, 'delta': a.delta, 'finished_at': time.time(),
                      'gripper_commands_sent': False, 'drives_left_enabled': True}
            write_json(run / 'result.json', result)
            print('JOG_RESULT ' + json.dumps(result), flush=True)
        except Exception as error:
            fail(arm, error); raise


if __name__ == '__main__': main()
