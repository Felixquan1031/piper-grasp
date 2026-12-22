#!/usr/bin/env python3
"""Direct zero and waypoint-then-zero programs for all six axes."""
from piper_gripper import sdk as jaw_sdk
import argparse
import json
import time
from pathlib import Path
import fcl
import numpy as np
import trimesh
from common import (Controller, NoCamera, context, require_desktop_closed, segment,
                    write_json, check_calibration, fail, Scene, guard,
                    joint_window_stable, opening_settled, check_live_boundary_feedback)
from gbag_motion import check_boundary_feedback
from feedback_confirmation import check_feedback, confirm_feedback, feedback_monitor
from eye_in_hand_toolkit.jog_control import read_state, check_state, LIMITS_MDEG

CONFIG = Path(__file__).with_name('config.json')

# Screenshot values are radians rounded to three decimals. -2.618 denotes
# the -150 degree slider limit, not an out-of-range -150.00035 degree goal.
HOME_WAYPOINT_RAD = np.array([-2.618, 1.115, -1.877, 0., 0., 0.])
HOME_WAYPOINT_DEG = np.round(np.degrees(HOME_WAYPOINT_RAD), 3)
HOME_WAYPOINT_DEG[0] = -150.
FEEDBACK_LIMIT_TOLERANCE_MDEG = 300
CONNECTION_FEEDBACK_TIMEOUT_S = 1.2
AUTO_ENABLE_TIMEOUT_S = 3.0
CAN_MODE_TIMEOUT_S = 1.2
STARTUP_COMMAND_INTERVAL_S = .05
from piper_gripper.home import GRIPPER_AUTO_ENABLE_TIMEOUT_S
# The encoder can report a small negative value at the mechanical closed stop
# after power-up.  This is a plausible raw-feedback envelope, not an arrival
# threshold.  Closed/open arrival is decided separately by opening_settled().
from piper_gripper.home import GRIPPER_FEEDBACK_PLAUSIBLE_RANGE_MM
# Only the two gravity-loaded joints are permitted outside the task envelope
# during an automatic startup recovery. These are recovery admission bounds,
# never normal command limits. Every commanded target remains in LIMITS_MDEG.
RECOVERY_LIMITS_MDEG = (
    (LIMITS_MDEG[0][0] - FEEDBACK_LIMIT_TOLERANCE_MDEG,
     LIMITS_MDEG[0][1] + FEEDBACK_LIMIT_TOLERANCE_MDEG),
    (-30000, LIMITS_MDEG[1][1] + FEEDBACK_LIMIT_TOLERANCE_MDEG),
    (LIMITS_MDEG[2][0] - FEEDBACK_LIMIT_TOLERANCE_MDEG, 10000),
    (LIMITS_MDEG[3][0] - FEEDBACK_LIMIT_TOLERANCE_MDEG,
     LIMITS_MDEG[3][1] + FEEDBACK_LIMIT_TOLERANCE_MDEG),
    (LIMITS_MDEG[4][0] - FEEDBACK_LIMIT_TOLERANCE_MDEG,
     LIMITS_MDEG[4][1] + FEEDBACK_LIMIT_TOLERANCE_MDEG),
    (LIMITS_MDEG[5][0] - FEEDBACK_LIMIT_TOLERANCE_MDEG,
     LIMITS_MDEG[5][1] + FEEDBACK_LIMIT_TOLERANCE_MDEG),
)
RECOVERY_PROGRESS_TOLERANCE_MDEG = 300


def boundary_violations_mdeg(values):
    values = np.asarray(values, float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError('关节反馈必须是六个有限数值')
    return np.array([
        max(low-value, 0., value-high)
        for value, (low, high) in zip(values, LIMITS_MDEG)
    ])


def check_recovery_feedback(values):
    """Admit a bounded gravity-sagged start; never validate a command target."""
    values = np.asarray(values, float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError('关节反馈必须是六个有限数值')
    bad = [str(index + 1) for index, (value, (low, high)) in
           enumerate(zip(values, RECOVERY_LIMITS_MDEG))
           if value < low or value > high]
    if bad:
        raise ValueError('关节 ' + ', '.join(bad) +
                         ' 超出自动下垂恢复包络，不自动使能或运动')
    return boundary_violations_mdeg(values)


def segment_from_feedback(current, target, spacing=.5, allow_recovery=False):
    """Plan from measured feedback while keeping commanded targets strict."""
    current, target = np.asarray(current, float), np.asarray(target, float)
    if current.shape != (6,) or not np.isfinite(current).all():
        raise ValueError('关节反馈必须是六个有限数值')
    current_mdeg = np.rint(current * 1000).astype(int)
    if allow_recovery:
        violations = check_recovery_feedback(current_mdeg)
    else:
        check_boundary_feedback(current_mdeg, FEEDBACK_LIMIT_TOLERANCE_MDEG)
        violations = np.zeros(6)
    # ``segment`` validates the command endpoint against the strict nominal limits.
    checked_target = segment(target, target, spacing)[0]
    path = np.linspace(current, checked_target,
                       max(2, int(np.ceil(max(abs(checked_target-current)) / spacing)) + 1))
    if allow_recovery and np.any(violations):
        path_violations = np.array([
            boundary_violations_mdeg(np.rint(row * 1000)) for row in path
        ])
        if (np.any(path_violations[-1] > FEEDBACK_LIMIT_TOLERANCE_MDEG)
                or np.any(np.diff(path_violations, axis=0) > 1)):
            raise RuntimeError('越界回零路径未持续向名义关节范围内收敛')
    return path


def home_path(current, via_waypoint=True, allow_recovery=False):
    if not via_waypoint:
        return segment_from_feedback(current, np.zeros(6), allow_recovery=allow_recovery)
    first = segment_from_feedback(current, HOME_WAYPOINT_DEG,
                                  allow_recovery=allow_recovery)
    second = segment(HOME_WAYPOINT_DEG, np.zeros(6))
    return np.vstack([first, second[1:]])



def gripper_home_config(close=False):
    config = json.loads(CONFIG.read_text())
    target = float(config['closed_feedback_mm'] if close else config['open_feedback_mm'])
    opening = float(config['actual_max_opening_m'])
    valid_target = -1 <= target <= 20 if close else 0 < target <= 100
    if not np.isfinite(target) or not valid_target:
        label = '闭合' if close else '最大开口'
        raise ValueError(f'回零夹爪{label}反馈超出本机允许范围')
    if not np.isfinite(opening) or not 0 < opening <= .070:
        raise ValueError('回零夹爪实际最大开口不得超过本机已测量的 70 mm')
    return {'zero_definition': 'full_close' if close else 'full_open', 'logical_target_mm': 0.,
            'target_feedback_mm': target, 'actual_max_opening_m': opening,
            'effort_mNm': 200, 'encoder_zero_changed': False}


def make_home_scene(max_opening, table_geometry=None):
    """Enclose each finger's entire opening travel in a convex solid.

    Prismatic finger motion is a straight translation in its own frame. The
    convex hull of both endpoint meshes encloses every intermediate position.
    This replaces 15 full-robot checks with one conservative swept-volume check.
    """
    scene = Scene(guard.CAL, [10., 10., .01], opening=0.,
                  gripper_offset_m=[0, .0027, 0], table_geometry=table_geometry,
                  check_can=False)
    # Asset dictionaries are cached and shared with other planners.
    scene.meshes = dict(scene.meshes)
    scene.vertices = dict(scene.vertices)
    closed = scene.transforms(np.zeros(6))
    scene.opening = max_opening
    opened = scene.transforms(np.zeros(6))
    scene.opening = 0.
    for name in ('link7', 'link8'):
        shift = closed[name][:3, :3].T @ (opened[name][:3, 3] - closed[name][:3, 3])
        vertices = scene.vertices[name]
        hull = trimesh.convex.convex_hull(np.vstack([vertices, vertices + shift]))
        faces = np.column_stack([np.full(len(hull.faces), 3), hull.faces]).ravel()
        scene.meshes[name] = fcl.Convex(hull.vertices, len(hull.faces), faces)
        scene.vertices[name] = np.asarray(hull.vertices)
    scene.refresh_collision_objects()
    return scene


def check_home_path(path, gripper, cancel):
    """Check both homing legs, allowing only an improving initial escape.

    The arm can start with the conservative gripper model already below the
    table plane. The base and both fingers must each move monotonically upward
    until the model is clear. No new table contact may join this escape. Any other
    collision, worsening clearance, or later re-entry still rejects the path.
    """
    cancel()
    scene = make_home_scene(gripper['actual_max_opening_m'])
    escape_links = ('gripper_base', 'link7', 'link8')
    initial_allowed = {'table:' + name for name in escape_links}
    initial_contacts = set()
    escaping = None
    previous_minimum_z = None
    escape_samples = 0
    for index, q in enumerate(path):
        cancel()
        problems = scene.check(q)['problems']
        if index == 0:
            escaping = bool(problems) and set(problems) <= initial_allowed
            initial_contacts = set(problems) if escaping else set()
        if escaping:
            transforms = scene.transforms(q)
            minimum_z = np.array([float(np.min(scene.vertices[name] @ transforms[name][2, :3]
                                               + transforms[name][2, 3]))
                                  for name in escape_links])
            if set(problems) - initial_contacts:
                raise RuntimeError('回零起始退出段出现新碰撞：' + ', '.join(problems))
            if previous_minimum_z is not None and np.any(minimum_z < previous_minimum_z - .0005):
                raise RuntimeError('回零起始退出段未持续远离桌面')
            escape_samples += 1
            previous_minimum_z = minimum_z
            if not problems:
                escaping = False
            continue
        if problems:
            raise RuntimeError('回零路径碰撞检查未通过：' + ', '.join(problems))
    if escaping:
        raise RuntimeError('回零初始退出路径未离开桌面占用区')
    return {'initial_escape_samples': escape_samples,
            'initial_escape_from_table': bool(escape_samples),
            'initial_escape_links': sorted(initial_contacts),
            'per_link_monotonic_escape_checked': True}


# Fit the middle 5..25 degrees of the recorded J1 sweep, excluding startup,
# deceleration and final settling. MOVEJ exposes an integer global percentage,
# not six independent deg/s targets. Scaling it preserves existing axis ratios.
REFERENCE_RUN = 'results/desktop_grasp/j1_30deg_20260912_131252_31182f'
REFERENCE_PERCENT = 5
REFERENCE_J1_DEG_S = 8.514749534115445
PREVIOUS_HOMING_PERCENT = 18
HOMING_SPEED_SCALE = 1.
REQUESTED_J1_DEG_S = 30. * HOMING_SPEED_SCALE
HOMING_PERCENT = round(PREVIOUS_HOMING_PERCENT * HOMING_SPEED_SCALE)
MAX_HOMING_PERCENT = 30


def speed_plan(percent):
    return {'requested_j1_deg_s': REQUESTED_J1_DEG_S * percent / HOMING_PERCENT,
            'speed_percent': percent,
            'previous_homing_percent': PREVIOUS_HOMING_PERCENT,
            'joint_speed_scale_from_previous': percent / PREVIOUS_HOMING_PERCENT,
            'joint_speed_scale_from_5_percent': percent / REFERENCE_PERCENT,
            'estimated_j1_cruise_deg_s': REFERENCE_J1_DEG_S * percent / REFERENCE_PERCENT,
            'reference_percent': REFERENCE_PERCENT,
            'reference_j1_cruise_deg_s': REFERENCE_J1_DEG_S,
            'reference_run': REFERENCE_RUN,
            'reference_fit': 'linear least squares, 5 <= measured J1 <= 25 deg',
            'policy': 'preserve existing joint speed ratios; integer MOVEJ percentage',
            'validation': 'estimate from prior 5% sweep; new speed not physically verified'}


from piper_gripper.home import HomingJaw


class HomingController(HomingJaw, Controller):
    """The homing speed is restricted to the waypoint and six-axis zero."""
    arrival_tolerance_mdeg = 200
    max_speed_percent = MAX_HOMING_PERCENT

    def __init__(self, camera, stop, run, speed=HOMING_PERCENT, motion='smooth',
                 auto_enable=False):
        super().__init__(camera, stop, run, speed, motion)
        if type(auto_enable) is not bool:
            raise ValueError('auto_enable 必须为布尔值')
        self.auto_enable = auto_enable
        self.boundary_recovery_active = False
        self.boundary_recovery_initial_mdeg = None
        self.boundary_recovery_best_violation_mdeg = None
        self.gripper_home = None

    def check_feedback_targets(self, joints_mdeg):
        # Encoder reports can quantise just beyond a hard limit.  Commands remain
        # subject to the strict nominal limits in Controller._go_endpoint.
        if self.boundary_recovery_active:
            check_recovery_feedback(joints_mdeg)
            return
        state=getattr(self,'last_feedback_state',{'joints_mdeg':joints_mdeg})
        return check_live_boundary_feedback(self,{**state,'joints_mdeg':joints_mdeg},
                                            FEEDBACK_LIMIT_TOLERANCE_MDEG)

    def _begin_boundary_recovery(self, state):
        joints = np.asarray(state['joints_mdeg'], int)
        violations = check_recovery_feedback(joints)
        if not np.any(violations):
            return
        self.boundary_recovery_active = True
        self.boundary_recovery_initial_mdeg = joints.copy()
        self.boundary_recovery_best_violation_mdeg = violations.copy()
        rows = [{'joint': int(index) + 1,
                 'feedback_deg': float(joints[index]) / 1000,
                 'outside_by_deg': float(violations[index]) / 1000}
                for index in np.flatnonzero(violations)]
        self.event('startup_boundary_recovery',
                   '检测到失能下垂，将先使能保持当前姿态，再沿专用路径回零',
                   joints=rows)

    def _check_boundary_recovery_progress(self, joints_mdeg):
        if not self.boundary_recovery_active:
            return
        violations = check_recovery_feedback(joints_mdeg)
        best = self.boundary_recovery_best_violation_mdeg
        if best is None:
            best = violations.copy()
        worsening = np.flatnonzero(
            violations > best + RECOVERY_PROGRESS_TOLERANCE_MDEG)
        names = '、'.join(f'J{index + 1}' for index in worsening)
        check_feedback(self,'homing_boundary_progress',bool(len(worsening)),
            f'越界回零期间 {names} 继续向名义范围外移动，已停止',
            getattr(self,'last_feedback_state',None))
        self.boundary_recovery_best_violation_mdeg = np.minimum(best, violations)

    @staticmethod
    def _disabled_joints(state):
        motors = state.get('motors')
        if not isinstance(motors, list) or len(motors) != 6:
            raise RuntimeError('六轴驱动反馈不完整，未发送使能或运动指令')
        return [index + 1 for index, motor in enumerate(motors)
                if not isinstance(motor, dict) or motor.get('enabled') is not True]

    def _check_startup_state(self, state):
        """Accept healthy Slave standby while still rejecting faults/other masters."""
        check_state(state, require_enabled=False, allow_standby=True, now=time.time())
        violations = boundary_violations_mdeg(state['joints_mdeg'])
        if (np.any(violations > FEEDBACK_LIMIT_TOLERANCE_MDEG)
                and not self.boundary_recovery_active):
            if not self.auto_enable:
                check_boundary_feedback(state['joints_mdeg'], FEEDBACK_LIMIT_TOLERANCE_MDEG)
            self._begin_boundary_recovery(state)
        self.check_feedback_targets(state['joints_mdeg'])
        self._check_boundary_recovery_progress(state['joints_mdeg'])

    def _enable_disabled_joints(self, state):
        """Enable all six drives and prove the result using fresh CAN feedback."""
        attempts = 0
        deadline = time.monotonic() + AUTO_ENABLE_TIMEOUT_S
        disabled = self._disabled_joints(state)
        self.event('startup_auto_enable',
                   '检测到六轴未全部使能，正在通过 CAN 自动使能',
                   disabled_joints=disabled)
        while disabled:
            self.cancel_check()
            if time.monotonic() >= deadline:
                names = '、'.join(f'J{index}' for index in disabled)
                raise RuntimeError(f'自动使能超时，仍未使能：{names}')
            # SDK EnablePiper reads the current enable flags and sends EnableArm(7).
            # Its Boolean return describes the pre-command sample, so live low-speed
            # motor feedback below is the only acceptance criterion.
            self.robot.EnablePiper()
            attempts += 1
            self.wait(STARTUP_COMMAND_INTERVAL_S)
            state = read_state(self.robot)
            self._check_startup_state(state)
            disabled = self._disabled_joints(state)
        self.event('startup_auto_enable', '六轴驱动已自动使能', attempts=attempts)
        return state, attempts

    def _select_can_movej(self, state):
        """Select CAN/MOVEJ without sending a joint target or causing motion."""
        if state['mode'] == 1 and state['move_mode'] == 1:
            return state, 0
        deadline = time.monotonic() + CAN_MODE_TIMEOUT_S
        commands = 0
        self.event('startup_can_control', '正在切换到 CAN / MOVEJ 控制模式')
        while True:
            self.cancel_check()
            if time.monotonic() >= deadline:
                raise RuntimeError('自动切换 CAN / MOVEJ 模式超时；未发送关节运动指令')
            self.robot.MotionCtrl_2(1, 1, self.speed, 0)
            commands += 1
            self.wait(STARTUP_COMMAND_INTERVAL_S)
            state = read_state(self.robot)
            self._check_startup_state(state)
            disabled = self._disabled_joints(state)
            if disabled:
                names = '、'.join(f'J{index}' for index in disabled)
                raise RuntimeError(f'切换 CAN 模式期间驱动失能：{names}')
            if state['mode'] == 1 and state['move_mode'] == 1:
                self.event('startup_can_control', '已进入 CAN / MOVEJ 控制模式',
                           commands=commands)
                return state, commands

    def wait_for_connection_feedback(self):
        started = time.monotonic()
        deadline = time.monotonic() + CONNECTION_FEEDBACK_TIMEOUT_S
        while True:
            self.cancel_check()
            state = read_state(self.robot)
            # The SDK's aggregate low-speed timestamp advances for ANY axis.
            # Its other motor entries still contain disabled defaults until
            # their first CAN messages arrive. Check receipt of all six IDs.
            low = self.robot.GetArmLowSpdInfoMsgs()
            missing = [i for i in range(1, 7) if getattr(low, f'motor_{i}').can_id != 0x260+i]
            grip_stamp = jaw_sdk.timestamp(self.robot)
            stamps = [*state['timestamps'], grip_stamp]
            now = time.time()
            if not missing and all(stamp > 0 and 0 <= now-stamp <= .3 for stamp in stamps):
                state = read_state(self.robot)
                initial_state = state
                disabled = self._disabled_joints(state)
                initial_violations = (boundary_violations_mdeg(state['joints_mdeg'])
                                      if 'joints_mdeg' in state else np.zeros(6))
                report = {'elapsed_s': time.monotonic()-started,
                          'state': initial_state, 'initial_state': initial_state,
                          'missing_motor_feedback': missing,
                          'disabled_joints': disabled,
                          'initial_disabled_joints': disabled,
                          'initial_boundary_violations_deg':
                              (initial_violations / 1000).tolist(),
                          'boundary_recovery_required': bool(np.any(
                              initial_violations > FEEDBACK_LIMIT_TOLERANCE_MDEG)),
                          'auto_enable_requested': self.auto_enable,
                          'enable_attempts': 0, 'can_mode_commands': 0}
                try:
                    if self.auto_enable:
                        # Health and ownership are checked before the first write.
                        # Emergency stop, controller errors, motor protection and
                        # Ethernet/Wi-Fi/offline control remain hard failures.
                        self._check_startup_state(state)
                        if disabled:
                            state, report['enable_attempts'] = self._enable_disabled_joints(state)
                        state, report['can_mode_commands'] = self._select_can_movej(state)
                    # Final normal state validation also checks MOVEJ, camera/gripper
                    # feedback and the homing controller's joint envelope.
                    self.state()
                    # Re-read the raw complete state for the audit record. Test or
                    # task-specific state validators may intentionally return a
                    # reduced view, while read_state always contains six motors.
                    final_state = read_state(self.robot)
                except (ValueError, RuntimeError) as error:
                    message = str(error)
                    if disabled and not self.auto_enable:
                        message += '：' + '、'.join(f'J{i}' for i in disabled) + '；请在上位机使能后关闭上位机，再运行回零'
                    write_json(self.run/'startup_feedback.json', {**report, 'status': 'rejected', 'error': message})
                    raise RuntimeError(message) from error
                final_disabled = self._disabled_joints(final_state)
                write_json(self.run/'startup_feedback.json', {
                    **report, 'status': 'ready', 'final_state': final_state,
                    'final_disabled_joints': final_disabled,
                    'auto_enabled': bool(report['enable_attempts'])})
                return
            if time.monotonic() >= deadline:
                message = '回零启动未收到有效关节及夹爪反馈，请检查 CAN'
                if missing:
                    message += '；缺少 ' + '、'.join(f'J{i}' for i in missing) + ' 的驱动反馈'
                write_json(self.run/'startup_feedback.json', {'status': 'timeout', 'error': message,
                           'missing_motor_feedback': missing, 'timestamps': stamps, 'state': state})
                raise RuntimeError(message)
            self.wait(.01)

    def state(self, *args, **kwargs):
        state = super().state(*args, **kwargs)
        self._check_boundary_recovery_progress(state['joints_mdeg'])
        if self.gripper_home is not None:
            self.update_gripper()
        return state

    def home(self, gripper, via_waypoint=True, gripper_after_zero=False):
        """Reach joint zero, optionally delaying the gripper command until then."""
        self.state()
        self.check_jaw_range(gripper)
        if not gripper_after_zero:
            self._start_gripper_home(gripper)
        if via_waypoint:
            self.event('homing_waypoint', '六轴整体移动到指定标点，到位后再回零')
            self.go(HOME_WAYPOINT_DEG.copy())
            self.event('homing_zero', '六轴已到标点并停稳，开始整体回零')
        else:
            self.event('homing_zero', '六轴从当前位置整体回零')
        self.go(np.zeros(6))
        if gripper_after_zero:
            self.event('gripper_close', '六轴已到零位并停稳，开始闭合夹爪')
            self._start_gripper_home(gripper)
        while True:
            state = self.state()
            zero_clear=check_feedback(self,'homing_gripper_joint_zero',
                max(abs(np.asarray(state['joints_mdeg'])))>=200,
                '等待夹爪回零期间关节离开零位',state)
            if self.gripper_ready and zero_clear:
                break
            self.wait(.05)
        actual = self.gripper_samples[-1]['opening_mm']
        closing = gripper['zero_definition'] == 'full_close'
        logical_position = actual - gripper['target_feedback_mm'] if closing else gripper['target_feedback_mm'] - actual
        result = {**gripper, 'actual_feedback_mm': actual,
                  'logical_position_mm': logical_position}
        write_json(self.run / 'gripper_home_result.json', result)
        self.gripper_home = None
        return result

    def arrival_stable(self, samples, target=None):
        return joint_window_stable(samples, target,
                                   arrival_tolerance_mdeg=self.arrival_tolerance_mdeg)

    def go(self, target, holding=None):
        target = np.asarray(target, float)
        if (target.shape != (6,) or not np.isfinite(target).all()
                or not (np.array_equal(target, HOME_WAYPOINT_DEG) or np.all(target == 0))):
            raise ValueError('归位速度仅用于指定标点和六轴零位')
        recovering = self.boundary_recovery_active
        super().go(target, holding=holding)
        result = np.asarray(self.state(holding=holding)['joints_mdeg'], float) / 1000
        if recovering:
            check_boundary_feedback(np.rint(result * 1000).astype(int),
                                    FEEDBACK_LIMIT_TOLERANCE_MDEG)
            report = {
                'status': 'recovered_to_nominal_range',
                'initial_mdeg': self.boundary_recovery_initial_mdeg.tolist(),
                'final_mdeg': np.rint(result * 1000).astype(int).tolist(),
                'target_deg': target.tolist(),
                'policy': 'bounded J2/J3 gravity-sag recovery; strictly inward; normal limits restored',
            }
            write_json(self.run / 'boundary_recovery.json', report)
            self.boundary_recovery_active = False
            self.boundary_recovery_initial_mdeg = None
            self.boundary_recovery_best_violation_mdeg = None
            self.event('startup_boundary_recovery',
                       '已回到名义关节范围，恢复正常严格限位', **report)
        return result


def main():
    parser=argparse.ArgumentParser(description='六轴回零；默认先到指定标点，--direct 从当前位置直接回零。')
    parser.add_argument('--execute',action='store_true',help='实际回零，先放稳夹持物并清空运动区域')
    parser.add_argument('--direct',action='store_true',help='从当前位置整体回零，不经过指定标点')
    parser.add_argument('--close-gripper-after-zero',action='store_true',
                        help='六轴到零并停稳后再闭合夹爪（供 0 程序使用）')
    parser.add_argument('--auto-enable',action='store_true',
                        help='反馈健康且处于 Slave 待机/CAN 模式时，自动使能六轴并切换 CAN/MOVEJ')
    parser.add_argument('--speed',type=int,choices=range(1,MAX_HOMING_PERCENT+1),default=HOMING_PERCENT,
                        help=f'归位全轴统一速度百分比，默认 {HOMING_PERCENT}%%；任务配置最高 30%%')
    parser.add_argument('--motion',choices=['smooth','step'],default='smooth',help='兼容原参数；两种取值均整段运动，仅在指定标点和零位确认到位')
    args=parser.parse_args();require_desktop_closed();check_calibration()
    via_waypoint = not args.direct
    stop,run=context('upzero' if via_waypoint else 'zero');arm=HomingController(
        NoCamera(),stop,run,args.speed,motion=args.motion,auto_enable=args.auto_enable)
    speed = speed_plan(args.speed)
    gripper = gripper_home_config(close=args.close_gripper_after_zero)
    with arm.connection():
        try:
            preflight_started = time.monotonic()
            current=np.array(arm.state()['joints_mdeg'])/1000
            boundary_recovery = getattr(arm, 'boundary_recovery_active', False)
            print('正在快速检查回零路径，检查通过即开始执行…' if args.execute else '正在检查回零路径…',flush=True)
            path=home_path(current,via_waypoint,allow_recovery=boundary_recovery)
            path_check=check_home_path(path,gripper,arm.cancel_check) or {}
            path_check['boundary_recovery'] = boundary_recovery
            path_check['initial_boundary_violations_deg'] = (
                boundary_violations_mdeg(np.rint(current * 1000)) / 1000).tolist()
            preflight_s = time.monotonic() - preflight_started
            write_json(run/'plan.json',{'initial_deg':current.tolist(),'target_deg':[0]*6,'path_deg':path.tolist(),
                       'mode':'waypoint_then_zero' if via_waypoint else 'direct_zero',
                       'waypoint_deg':HOME_WAYPOINT_DEG.tolist() if via_waypoint else None,
                       'source_waypoint_rad':HOME_WAYPOINT_RAD.tolist(),
                       'arrival_checks':'waypoint_then_zero' if via_waypoint else 'zero_only',
                       'speed_profile':speed,
                       'motion':args.motion,'gripper_home':gripper,
                       'auto_enable':args.auto_enable,
                       'gripper_sequence':'after_joint_zero' if args.close_gripper_after_zero else 'concurrent',
                       'path_check_s':preflight_s,'path_check':path_check,
                       'boundary_recovery':boundary_recovery,
                       'collision_policy':'full_finger swept volumes; bounded boundary recovery strictly inward; monotonic initial table escape only',
                       'scope':'机器人自身、桌面和相机模型；外部物体由现场清空，回零不是避障导航'})
            if via_waypoint:
                print('当前:',current.tolist(),'；标点:',HOME_WAYPOINT_DEG.tolist(),'；最终零位: [0, 0, 0, 0, 0, 0]')
            else:
                print('当前:',current.tolist(),'；直接目标: [0, 0, 0, 0, 0, 0]')
            if args.close_gripper_after_zero:
                print(f'夹爪时序：六轴到零并停稳后闭合，底层目标反馈 {gripper["target_feedback_mm"]:.1f} mm；未改写编码器零点。')
            else:
                print(f'夹爪同时张开：程序零位 0，底层目标反馈 {gripper["target_feedback_mm"]:.1f} mm；未改写编码器零点。')
            print(f'归位速度 {args.speed}%，各轴相对参考 18% 回零档统一乘 {speed["joint_speed_scale_from_previous"]:.2f}；'
                  f'J1 稳定运动速度估计 {speed["estimated_j1_cruise_deg_s"]:.2f}°/s，起停及短分段不保证达到此速度。')
            if not args.execute: print('路径检查通过，未运动。加 --execute 执行。');return
            if max(abs(np.asarray(arm.state()['joints_mdeg'])/1000-current)) > .2:
                raise RuntimeError('路径检查期间关节位置发生变化，请重新启动回零')
            grip_result=arm.home(gripper,via_waypoint=via_waypoint,
                                 gripper_after_zero=args.close_gripper_after_zero)
            result={'status':'zero_reached','state':arm.state(),'gripper_commanded':True,
                    'gripper_home':grip_result,'mode':'waypoint_then_zero' if via_waypoint else 'direct_zero',
                    'motion':args.motion,'speed_profile':speed}
            write_json(run/'result.json',result)
            if args.close_gripper_after_zero:
                print('回零完成：六轴零位，夹爪已闭合。')
            else:
                print('回零完成：六轴零位，夹爪最大开口（程序零位 0）。')
        except Exception as error: fail(arm,error);raise


if __name__=='__main__': main()
