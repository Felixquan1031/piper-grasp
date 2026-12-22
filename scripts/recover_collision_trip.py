#!/usr/bin/env python3
"""Inspect and manually acknowledge a Piper collision protective stop.

This tool never changes collision thresholds, enables motors, or sends motion.
Without --clear it is read-only. With --clear it sends the SDK's one-shot
clear-joint-error command only after a typed operator acknowledgement, then
verifies feedback and exits without resuming the interrupted task.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from piper_sdk import C_PiperInterface_V2
from eye_in_hand_toolkit.jog_control import read_state


FAULT_NAMES = {
    'voltage_too_low': '欠压',
    'motor_overheating': '电机过温',
    'driver_overcurrent': '驱动过流',
    'driver_overheating': '驱动过温',
    'collision_status': '碰撞保护',
    'driver_error_status': '驱动错误',
    'stall_status': '堵转保护',
}
ACTIVE_CONTROLLER_NAMES = {
    'bag_pick.py', 'bag_graspgenx_pick.py', 'bottle_pick.py',
    'bottle_graspgenx_pick.py', 'go_zero.py', 'grasp_with_startup.py',
    'deferred_grasp.py', 'gpu_deferred_grasp.py', 'adjustment_worker.py',
    'local_can_servo.py', 'guarded_can_approach.py',
    'execute_factory8_approach.py', 'paper_can_close.py',
}
ACTIVE_JOB_STATES = {'queued', 'running'}


def ensure_no_project_controller():
    """Avoid opening a second CAN controller while a project motion job runs."""
    for proc in Path('/proc').glob('[0-9]*'):
        if int(proc.name) == os.getpid():
            continue
        try:
            argv = [part.decode(errors='replace') for part in
                    (proc / 'cmdline').read_bytes().split(b'\0') if part]
        except OSError:
            continue
        if any(Path(arg).name in ACTIVE_CONTROLLER_NAMES for arg in argv[1:]):
            raise RuntimeError('检测到机械臂控制进程仍在运行：PID %s；请先停止该任务，再单独执行故障复位' % proc.name)

    jobs_path = ROOT / 'results/scheduler_runner_as2w/jobs.json'
    if jobs_path.is_file():
        try:
            jobs = json.loads(jobs_path.read_text(encoding='utf-8')).get('jobs', [])
        except (OSError, ValueError) as exc:
            raise RuntimeError('无法读取机械臂任务状态，拒绝并行复位：' + str(exc)) from exc
        active = [job for job in jobs if job.get('state') in ACTIVE_JOB_STATES]
        if active:
            raise RuntimeError('调度服务仍有活动任务，拒绝并行复位：' +
                               ', '.join(str(job.get('job_id')) for job in active))


def validate_feedback(state):
    now = time.time()
    if any(t <= 0 or not 0 <= now - t <= .5 for t in state['timestamps']):
        raise RuntimeError('CAN 反馈未更新或已过期；未发送复位命令')
    if state['arm_status'] not in (0, 7):
        raise RuntimeError('主控状态不是正常或碰撞停机（arm_status=%s）；不清除其他故障' %
                           state['arm_status'])
    if state['error_code']:
        raise RuntimeError('存在关节通信/限位错误码 0x%04X；先排查该错误，未复位' %
                           state['error_code'])
    other = []
    collision_joints = []
    for index, motor in enumerate(state['motors'], 1):
        reasons = motor['fault_reasons']
        if 'collision_status' in reasons:
            collision_joints.append(index)
        other.extend((index, reason) for reason in reasons if reason != 'collision_status')
    if other:
        details = ', '.join('J%d %s' % (joint, FAULT_NAMES.get(reason, reason))
                            for joint, reason in other)
        raise RuntimeError('检测到非碰撞故障（%s）；本工具不会清除此类故障' % details)
    if state['arm_status'] == 7 and not collision_joints:
        # Firmware reports a global collision stop but not a per-motor bit.
        collision_joints = list(range(1, 7))
    return collision_joints


def stable_joint_feedback(robot, samples=4, interval=.15, tolerance_deg=.20):
    rows = []
    for _ in range(samples):
        state = read_state(robot)
        validate_feedback(state)
        rows.append(state)
        time.sleep(interval)
    columns = zip(*(row['joints_mdeg'] for row in rows))
    spans = [max(values) - min(values) for values in columns]
    if max(spans, default=0) > tolerance_deg * 1000:
        raise RuntimeError('关节反馈仍在变化（最大 %.3f°）；未发送复位命令' %
                           (max(spans) / 1000))
    return rows[-1]


def protection_levels(robot, *, newer_than=None, timeout=2.0):
    before = float(robot.GetCrashProtectionLevelFeedback().time_stamp)
    robot.ArmParamEnquiryAndConfig(param_enquiry=0x02)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        feedback = robot.GetCrashProtectionLevelFeedback()
        stamp = float(feedback.time_stamp)
        if stamp > max(before, newer_than or 0):
            data = feedback.crash_protection_level_feedback
            levels = [int(getattr(data, 'joint_%d_protection_level' % i)) for i in range(1, 7)]
            if any(level < 0 or level > 8 for level in levels):
                raise RuntimeError('机械臂返回无效碰撞保护等级：' + repr(levels))
            return stamp, levels
        time.sleep(.05)
    raise RuntimeError('未收到新的碰撞保护等级反馈；未发送复位命令')


def describe(state, levels):
    print('主控状态: %d；错误码: 0x%04X；模式: %d；运动状态: %d' %
          (state['arm_status'], state['error_code'], state['mode'], state['motion_status']))
    print('关节角度 (°): ' + ', '.join('J%d %.3f' % (i, q / 1000)
                                      for i, q in enumerate(state['joints_mdeg'], 1)))
    print('碰撞保护等级 (J1-J6): ' + ', '.join(str(x) for x in levels) + '（0 表示关闭）')
    for i, motor in enumerate(state['motors'], 1):
        reasons = [FAULT_NAMES.get(name, name) for name in motor['fault_reasons']]
        if reasons:
            print('J%d 故障: %s；电机温度 %d°C；驱动器温度 %d°C' %
                  (i, '、'.join(reasons), motor['motor_temp_c'], motor['driver_temp_c']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--can', default='can0', help='PiPER CAN 接口，默认 can0')
    parser.add_argument('--clear', action='store_true',
                        help='人工确认后，仅清除碰撞停机的关节错误码；不使能、不运动')
    args = parser.parse_args()

    lock_path = ROOT / '.piper_collision_recovery.lock'
    with lock_path.open('a', encoding='utf-8') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('另一个碰撞复位程序正在运行') from exc
        ensure_no_project_controller()

        robot = C_PiperInterface_V2(args.can, judge_flag=False)
        robot.ConnectPort(piper_init=False)
        try:
            time.sleep(.8)
            state = stable_joint_feedback(robot)
            collision_joints = validate_feedback(state)
            stamp, levels = protection_levels(robot)
            describe(state, levels)
            if not collision_joints:
                print('未检测到碰撞保护停机；没有发送复位命令。')
                return 0
            if any(level == 0 for level in levels):
                raise RuntimeError('至少一个关节的碰撞保护等级为 0；请先在 PiPER 上核对保护设置，未复位')
            print('检测到碰撞停机，涉及关节: ' + ', '.join('J%d' % j for j in collision_joints))
            if not args.clear:
                print('当前为只读检查。排除卡阻/接触原因并确保工作区清空后，使用 --clear 请求人工确认复位。')
                return 0
            if not sys.stdin.isatty():
                raise RuntimeError('--clear 必须在交互式终端运行')
            print('复位只清除关节错误码，不改变碰撞保护等级；不会使能电机、移动机械臂或恢复原任务。')
            acknowledgement = input('确认已排除碰撞原因、机械臂静止且工作区清空后，输入 CLEAR COLLISION FAULT：')
            if acknowledgement.strip() != 'CLEAR COLLISION FAULT':
                print('确认文字不匹配；未发送复位命令。')
                return 1

            # 0x7FFF marks acceleration as invalid, so this command changes
            # only the selected joint error latch and leaves other settings alone.
            for joint in collision_joints:
                robot.JointConfig(joint_num=joint, set_zero=0,
                                  acc_param_is_effective=0, max_joint_acc=0x7FFF,
                                  clear_err=0xAE)
                time.sleep(.12)
            time.sleep(.8)
            after = read_state(robot)
            after_joints = validate_feedback(after)
            _, levels_after = protection_levels(robot, newer_than=stamp)
            if levels_after != levels:
                raise RuntimeError('复位前后碰撞保护等级发生变化；停止，不发送任何运动命令')
            if after_joints or after['arm_status'] == 7:
                raise RuntimeError('控制器仍报告碰撞保护；没有重试或自动使能，请检查现场和控制器')
            print('碰撞停机错误码已清除；保护等级保持不变。机械臂仍不会自动使能或运动。')
            return 0
        finally:
            robot.DisconnectPort()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        print('未复位：' + str(exc), file=sys.stderr)
        raise SystemExit(2)
