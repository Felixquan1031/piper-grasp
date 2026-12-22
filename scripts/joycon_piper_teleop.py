#!/usr/bin/env python3
"""Low-speed, safety-gated Joy-Con teleoperation for the local PiPER arm.

Default mode is a read-only preview.  Real endpoint commands require both
``--execute`` and ``--confirm-risk``.  The arm must already be enabled and in
CAN control mode; this script never enables it automatically.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eye_in_hand_toolkit.joycon_teleop import (  # noqa: E402
    JoyconPoseSource,
    JoyconInputStaleError,
    JoyconSample,
    PiperTeleopBridge,
    PoseLimits,
    TeleopFeedbackError,
    bound_pose_step,
    check_cartesian_start,
    check_joint_feedback,
    orientation_distance_deg,
)
from eye_in_hand_toolkit.teleop_start_pose import (  # noqa: E402
    START_JOINTS_DEG, check_start_corridor, make_start_path, next_start_target,
)
from eye_in_hand_toolkit.jog_control import read_state  # noqa: E402
from feedback_confirmation import check_feedback, feedback_monitor  # noqa: E402


DEFAULT_CONFIG = ROOT / "configs/joycon_piper_teleop.yaml"
TELEMETRY_ROOT = ROOT / "results/joycon_teleop"
FEEDBACK_CONFIRM_S = 1.0


def _record(stream, event, **data):
    if stream is not None:
        stream.write(json.dumps({'at': time.time(), 'monotonic_s': time.monotonic(),
                                 'event': event, **data}, ensure_ascii=False) + '\n')


def _sample_or_wait(bridge, source, telemetry=None):
    try:
        sample = source.sample()
    except JoyconInputStaleError as exc:
        since = getattr(bridge, '_joycon_wait_since', None)
        if since is None:
            bridge.pause()
            since = bridge._joycon_wait_since = time.monotonic()
            print('Joy-Con 输入暂时中断，已暂停；等待 1 秒恢复。', flush=True)
            _record(telemetry, 'input_wait', error=str(exc))
        bridge.health(allow_standby=False)
        if time.monotonic() - since >= 1.0:
            raise JoyconInputStaleError('Joy-Con 输入暂停后 1 秒仍未恢复，请检查蓝牙连接') from exc
        return None
    if getattr(bridge, '_joycon_wait_since', None) is not None:
        bridge._joycon_wait_since = None
        print('Joy-Con 输入已恢复，重新对齐后继续。', flush=True)
        _record(telemetry, 'input_recovered')
    return sample


def _feedback_check(bridge, key, state, validate):
    result = None
    error = None
    try:
        result = validate()
    except TeleopFeedbackError as exc:
        error = exc
    ready = check_feedback(
        bridge, key, error is not None,
        f"反馈连续 {FEEDBACK_CONFIRM_S:g} 秒未恢复，停止本次遥操：{error}",
        state, minimum_duration_s=FEEDBACK_CONFIRM_S,
    )
    report = feedback_monitor(bridge).last_report
    if error is not None and report['new_feedback'] and report['consecutive_samples'] == 1:
        print(f"{error}；等待新反馈确认（{FEEDBACK_CONFIRM_S:g} 秒），暂不增加目标。", flush=True)
    elif report['recovered']:
        print("反馈已恢复，继续当前会话。", flush=True)
    return ready, result


def _triple(value, name: str) -> tuple[float, float, float]:
    result = tuple(float(item) for item in value)
    if len(result) != 3 or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain three finite values")
    return result


def _load_config(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise RuntimeError(f"cannot read teleop config: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("teleop config must contain a YAML mapping")
    return value


def _make_limits(config: dict, initial_pose: np.ndarray) -> PoseLimits | None:
    teleop = config.get("teleop", {})
    if not teleop.get("workspace_enabled", False):
        return None
    workspace = teleop.get("workspace_m", {})
    try:
        xyz_min = [float(workspace[axis][0]) for axis in ("x", "y", "z")]
        xyz_max = [float(workspace[axis][1]) for axis in ("x", "y", "z")]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("teleop.workspace_m must define x/y/z [min,max]") from exc
    half_range = np.asarray(
        _triple(teleop.get("orientation_half_range_deg", [35, 35, 45]), "orientation_half_range_deg"),
        dtype=np.float64,
    )
    orientation_min = initial_pose[3:] - half_range
    orientation_max = initial_pose[3:] + half_range
    limits = PoseLimits(
        tuple(np.r_[xyz_min, orientation_min]),
        tuple(np.r_[xyz_max, orientation_max]),
    )
    if not limits.contains(initial_pose):
        raise TeleopFeedbackError(
            "PiPER 当前末端位姿不在 teleop.workspace_m 内；请先安全移动机械臂，"
            "或收紧/调整 configs/joycon_piper_teleop.yaml 的工作空间。"
        )
    return limits


def _button(sample: JoyconSample, name: str) -> bool:
    return bool(sample.buttons.get(name, False))


def _print_sample(sample: JoyconSample, *, active: bool, clipped: bool = False) -> None:
    pose = np.round(sample.pose_xyz_deg, 4).tolist()
    pressed = [name for name, value in sample.buttons.items() if value]
    suffix = " LIMIT" if clipped else ""
    print(
        f"active={active} pose={pose} gripper={sample.gripper_state:.0f} "
        f"buttons={pressed}{suffix}",
        flush=True,
    )


@contextmanager
def _piper_lock():
    path = ROOT / ".piper-ui.lock"
    handle = path.open("a+")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("另一个 PiPER 控制程序正在运行，请先关闭它") from exc
        yield
    finally:
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            handle.close()


def _preview(
    source: JoyconPoseSource,
    *,
    stop_button: str,
    duration_s: float,
    rate_hz: float,
) -> None:
    print("预览模式：不会发送机械臂或夹爪指令；按停止键或 Ctrl-C 结束。", flush=True)
    deadline = None if duration_s <= 0 else time.monotonic() + duration_s
    period = 1.0 / rate_hz
    while deadline is None or time.monotonic() < deadline:
        sample = source.sample()
        _print_sample(sample, active=False)
        if _button(sample, stop_button):
            print(f"检测到停止键 {stop_button}。", flush=True)
            return
        time.sleep(period)


def _controller_preview(config: dict, *, stop_button: str, duration_s: float, rate_hz: float) -> None:
    """Exercise only the Joy-Con; do not construct a PiPER transport or lock CAN."""
    teleop = config.get("teleop", {})
    initial = np.asarray([0.2, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    limits = _make_limits(config, initial)
    source = None
    try:
        print("仅测试手柄：不打开 CAN；XYZ 是虚拟预览值。请水平静置手柄约 4 秒。", flush=True)
        source = JoyconPoseSource(
            device=str(teleop.get("device", "right")),
            initial_pose_xyz_deg=initial,
            limits=limits,
            initial_gripper_state=1.0,
            direction_reverse=teleop.get("direction_reverse", [1, 1, 1]),
            euler_reverse=teleop.get("euler_reverse", [1, 1, 1]),
            linear_speed_m_s=float(teleop.get('linear_speed_m_s', .1)),
        )
        _preview(source, stop_button=stop_button, duration_s=duration_s, rate_hz=rate_hz)
    except KeyboardInterrupt:
        print("手柄测试已结束。", flush=True)
    finally:
        if source is not None:
            source.close()


def _execute(
    bridge: PiperTeleopBridge,
    source: JoyconPoseSource,
    limits: PoseLimits | None,
    config: dict,
    *,
    deadman_button: str,
    stop_button: str,
    duration_s: float,
    rate_hz: float,
    telemetry=None,
) -> None:
    if config.get('robot', {}).get('control_backend', 'cartesian') != 'cartesian':
        raise ValueError('实时遥操仅支持 cartesian；请更新配置，旧 joint_ik 已退出实时控制')
    teleop = config.get('teleop', {})
    max_step_m = _triple(teleop.get('max_step_m', [.003]*3), 'max_step_m')
    max_step_deg = _triple(teleop.get('max_step_deg', [2.]*3), 'max_step_deg')
    gripper_cfg = teleop.get('gripper', {})
    last_gripper = None
    was_active = False
    streaming = False
    last_target = None
    previous_started = None
    next_print = time.monotonic()
    deadline = None if duration_s <= 0 else time.monotonic() + duration_s
    period = 1.0 / rate_hz
    print(f'真机模式：原生末端控制，{rate_hz:g} Hz；按住 {deadman_button} 发送目标，'
          f'松开暂停；{stop_button} 或 Ctrl-C 退出。', flush=True)

    while deadline is None or time.monotonic() < deadline:
        started = time.monotonic()
        interval_ms = None if previous_started is None else (started-previous_started)*1000
        previous_started = started
        sample = _sample_or_wait(bridge, source, telemetry)
        if sample is None:
            was_active = streaming = False
            last_target = None
            time.sleep(period)
            continue
        if _button(sample, stop_button):
            _record(telemetry, 'operator_stop', button=stop_button)
            print(f'检测到停止键 {stop_button}，暂停并退出。', flush=True)
            return
        active = _button(sample, deadman_button)
        if not active and was_active:
            bridge.pause()
            _record(telemetry, 'deadman_release')
            print(f'{deadman_button} 已松开：已暂停，下次按住时重新对齐。', flush=True)
        state = bridge.health(allow_standby=False)
        actual = bridge.read_pose()
        target = None
        clipped = False
        if not active:
            last_gripper = sample.gripper_state
            was_active = streaming = False
            last_target = None
            feedback_monitor(bridge).reset('teleop_feedback')
        else:
            def validate_feedback():
                check_joint_feedback(np.asarray(state['joints_mdeg'], dtype=float) / 1000)
                if limits is not None and not limits.contains(actual):
                    raise TeleopFeedbackError(f'PiPER 反馈超出软件工作空间：{actual.tolist()}')

            ready, _ = _feedback_check(bridge, 'teleop_feedback', state, validate_feedback)
            if not ready:
                if was_active:
                    bridge.pause()
                was_active = streaming = False
                last_target = None
                _record(telemetry, 'feedback_wait', feedback=state, actual_pose_xyz_deg=actual.tolist())
                time.sleep(period)
                continue
            if not was_active:
                sample = source.rebase_pose(actual)
                last_target = actual.copy()
                last_gripper = sample.gripper_state
                _record(telemetry, 'rebase', actual_pose_xyz_deg=actual.tolist())
            requested, clipped = (limits.clamp(sample.pose_xyz_deg) if limits is not None
                                  else (sample.pose_xyz_deg.copy(), False))
            changed = (np.any(np.abs(requested[:3]-last_target[:3]) > .0005)
                       or orientation_distance_deg(requested[3:], last_target[3:]) > .2)
            if changed:
                target = bound_pose_step(last_target, requested, max_step_m, max_step_deg)
                if limits is not None:
                    target, target_clipped = limits.clamp(target)
                    clipped |= target_clipped
                last_target = target.copy()
                streaming = True
            elif streaming:
                target = last_target.copy()
            if target is not None:
                bridge.send_endpoint(target)
            if (gripper_cfg.get('enabled', False) and last_gripper is not None
                    and sample.gripper_state != last_gripper):
                opening = float(gripper_cfg.get('open_mm', 60.) if sample.gripper_state > .5
                                else gripper_cfg.get('closed_mm', 15.))
                bridge.send_gripper(opening, float(gripper_cfg.get('effort_nm', .3)))
            last_gripper = sample.gripper_state
            was_active = True
        _record(telemetry, 'cycle', active=active, clipped=bool(clipped), buttons=sample.buttons,
                requested_pose_xyz_deg=sample.pose_xyz_deg.tolist(),
                target_pose_xyz_deg=None if target is None else target.tolist(),
                actual_pose_xyz_deg=actual.tolist(), feedback=state,
                input=source.diagnostics() if telemetry is not None else None,
                loop_interval_ms=interval_ms, work_ms=(time.monotonic()-started)*1000)
        if started >= next_print:
            _print_sample(sample, active=active, clipped=clipped)
            next_print = started + .5
        time.sleep(max(0., period-(time.monotonic()-started)))


def _screen_start_path(path: np.ndarray) -> None:
    from plan_bottle_approach import Scene

    calibration = yaml.safe_load((ROOT / "results/eye_in_hand.yaml").read_text())
    if calibration.get("accepted") is not True:
        raise RuntimeError("本机几何模型未验收，不能准备工作姿态")
    for opening in (0.0, 0.070):
        scene = Scene(calibration, [10.0, 10.0, 0.01], opening=opening,
                      check_can=False, gripper_offset_m=[0, 0.0027, 0])
        for q in path:
            result = scene.check(q)
            if result["problems"]:
                raise RuntimeError("准备路径几何检查失败：" + ", ".join(result["problems"]))


def _prepare_start(bridge, source, limits, path, *, deadman_button, stop_button, rate_hz, telemetry=None) -> bool:
    start, goal = path[0], path[-1]
    print(f"准备工作姿态：目标关节角 {goal.tolist()} 度；只按住 {deadman_button} 才移动，"
          f"松开暂停，按 {stop_button} 退出。现场需确认路径周围无障碍。", flush=True)
    deadline = time.monotonic() + 300.0
    was_active = False
    settled = 0
    last_target = start.copy()
    while time.monotonic() < deadline:
        sample = _sample_or_wait(bridge, source, telemetry)
        if sample is None:
            was_active = False
            time.sleep(1.0 / rate_hz)
            continue
        if _button(sample, stop_button):
            return False
        active = _button(sample, deadman_button)
        if not active:
            if was_active:
                bridge.pause()
                was_active = False
            feedback_monitor(bridge).reset('prep_tracking')
        state = bridge.health(allow_standby=False)
        actual = np.asarray(state["joints_mdeg"], dtype=float) / 1000.0

        def validate_preparation_feedback():
            check_start_corridor(actual, start, goal)
            if limits is not None and not limits.contains(bridge.read_pose()):
                raise TeleopFeedbackError("准备期间末端反馈离开工作空间")

        ready, _ = _feedback_check(bridge, 'prep_feedback', state, validate_preparation_feedback)
        if not ready:
            if was_active:
                bridge.pause()
                was_active = False
            settled = 0
            time.sleep(1.0 / rate_hz)
            continue
        if np.max(np.abs(actual-goal)) <= 0.4 and state["motion_status"] == 0:
            settled += 1
        else:
            settled = 0
        if settled >= 5:
            bridge.pause()
            source.rebase_pose(bridge.read_pose())
            print(f"工作姿态已到达。请松开 {deadman_button}，随后再次按住进入末端遥操。", flush=True)
            while time.monotonic() < deadline:
                sample = _sample_or_wait(bridge, source, telemetry)
                if sample is None:
                    time.sleep(1.0 / rate_hz)
                    continue
                bridge.health(allow_standby=False)
                if _button(sample, stop_button):
                    return False
                if not _button(sample, deadman_button):
                    return True
                time.sleep(1.0 / rate_hz)
            break
        if active:
            if not was_active:
                last_target = actual.copy()
            target = next_start_target(last_target, goal)

            def validate_tracking():
                if np.max(np.abs(target-actual)) > 0.5:
                    raise TeleopFeedbackError("准备期间关节反馈未跟上目标（超过 0.5°）")

            ready, _ = _feedback_check(bridge, 'prep_tracking', state, validate_tracking)
            if not ready:
                time.sleep(1.0 / rate_hz)
                continue
            bridge.send_joints(target, max_speed_percent=5)
            _record(telemetry, 'preparation', target_joints_deg=target.tolist(), feedback=state)
            last_target = target
            was_active = True
        time.sleep(1.0 / rate_hz)
    raise RuntimeError("工作姿态准备等待超时，已停止")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--controller-only", action="store_true", help="preview Joy-Con input without opening CAN")
    parser.add_argument("--execute", action="store_true", help="allow real PiPER commands")
    parser.add_argument("--prepare-start", action="store_true", help="hold SR to move to [0,20,-40,0,20,0] degrees after geometry screening")
    parser.add_argument(
        "--confirm-risk",
        action="store_true",
        help="required together with --execute; confirms a human is at the physical e-stop",
    )
    parser.add_argument("--duration", type=float, default=None, help="seconds; 0 means until stopped")
    parser.add_argument(
        "--emergency-stop-on-error",
        action="store_true",
        help="send the PiPER SDK emergency-stop frame if the loop raises (requires manual reset)",
    )
    args = parser.parse_args(argv)
    if args.execute and not args.confirm_risk:
        parser.error("真机运动必须同时指定 --execute --confirm-risk")
    if args.execute and args.controller_only:
        parser.error("--controller-only 不能与 --execute 同时使用")
    if args.prepare_start and not args.execute:
        parser.error("--prepare-start 必须与 --execute --confirm-risk 同时使用")
    config = _load_config(args.config)
    teleop = config.get("teleop", {})
    device = str(teleop.get("device", "right"))
    deadman_button = str(teleop.get("deadman_button", "sr"))
    stop_button = str(teleop.get("stop_button", "x"))
    rate_hz = float(teleop.get("rate_hz", 50.0))
    if not 5 <= rate_hz <= 50:
        raise ValueError("teleop.rate_hz must be between 5 and 50")
    duration_s = args.duration
    if duration_s is None:
        duration_s = 0.0 if args.execute else 10.0
    if not np.isfinite(duration_s) or duration_s < 0:
        parser.error("--duration 必须是非负有限秒数；0 表示持续读取")
    if args.controller_only:
        _controller_preview(config, stop_button=stop_button, duration_s=duration_s, rate_hz=rate_hz)
        return 0

    robot_cfg = config.get("robot", {})
    if robot_cfg.get('control_backend', 'cartesian') != 'cartesian':
        raise ValueError('请将 robot.control_backend 更新为 cartesian，旧 joint_ik 已退出实时控制')
    can_interface = str(robot_cfg.get("can_interface", "can0"))
    speed_percent = int(robot_cfg.get("speed_percent", 5))
    bridge = None
    source = None
    emergency_sent = False
    paused_on_error = False
    resources = ExitStack()
    telemetry = None
    try:
        run_dir = TELEMETRY_ROOT / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run_dir.mkdir(parents=True, exist_ok=True)
        telemetry = resources.enter_context((run_dir / 'teleop.jsonl').open('w', buffering=65536))
        print(f'运行日志：{run_dir / "teleop.jsonl"}', flush=True)
        _record(telemetry, 'start', mode='execute' if args.execute else 'preview', config=config)
        resources.enter_context(_piper_lock())
        bridge = PiperTeleopBridge(can_interface, speed_percent)
        print("正在等待 CAN 首批完整反馈（最多 2 秒，只读取）。", flush=True)
        bridge.wait_for_feedback()
        while True:
            initial_state = bridge.health(
                allow_standby=not args.execute,
                require_enabled=args.execute,
            )
            initial_pose = bridge.read_pose()
            gripper = bridge.read_gripper()
            prepare_needed = args.prepare_start and np.max(np.abs(
                np.asarray(initial_state['joints_mdeg']) / 1000 - START_JOINTS_DEG)) > .4

            def validate_start():
                if args.execute and not prepare_needed:
                    check_cartesian_start(initial_state)
                limits = _make_limits(config, initial_pose)
                if prepare_needed:
                    path, poses = make_start_path(
                        np.asarray(initial_state["joints_mdeg"], dtype=float)/1000, initial_pose, limits,
                    )
                    return limits, path, poses
                return limits, None, None

            ready, prepared = _feedback_check(bridge, 'startup_feedback', initial_state, validate_start)
            if ready:
                limits, start_path, start_poses = prepared
                break
            time.sleep(1.0 / rate_hz)
        if start_path is not None:
            _screen_start_path(start_path)
            print(json.dumps({"prepare_start_joints_deg": start_path[-1].tolist(),
                              "prepare_start_goal_pose_xyz_deg": start_poses[-1].tolist(),
                              "geometry_check_samples": len(start_path)*2}, ensure_ascii=False), flush=True)
        elif args.prepare_start:
            print("已到达准备工作姿态，跳过关节准备。", flush=True)
        midpoint = float(teleop.get("gripper", {}).get("closed_mm", 15.0))
        midpoint += float(teleop.get("gripper", {}).get("open_mm", 60.0))
        midpoint /= 2.0
        initial_gripper_state = 1.0 if gripper["opening_mm"] >= midpoint else 0.0
        source = JoyconPoseSource(
            device=device,
            initial_pose_xyz_deg=initial_pose,
            limits=limits,
            initial_gripper_state=initial_gripper_state,
            direction_reverse=teleop.get("direction_reverse", [1, 1, 1]),
            euler_reverse=teleop.get("euler_reverse", [1, 1, 1]),
            linear_speed_m_s=float(teleop.get('linear_speed_m_s', .1)),
        )
        if deadman_button not in source.button_names:
            raise ValueError(
                f"deadman_button {deadman_button!r} is unavailable on {device} Joy-Con; "
                f"choose one of {source.button_names}"
            )
        if stop_button not in source.button_names:
            raise ValueError(
                f"stop_button {stop_button!r} is unavailable on {device} Joy-Con; "
                f"choose one of {source.button_names}"
            )
        print(
            json.dumps(
                {
                    "mode": "execute" if args.execute else "preview",
                    "can": can_interface,
                    "control_backend": robot_cfg.get('control_backend', 'cartesian'),
                    "initial_pose_xyz_deg": np.round(initial_pose, 5).tolist(),
                    "gripper": gripper,
                    "workspace_enabled": limits is not None,
                    "limits": ({"minimum": limits.minimum, "maximum": limits.maximum}
                               if limits is not None else None),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if args.execute:
            if start_path is not None:
                if not _prepare_start(bridge, source, limits, start_path,
                                      deadman_button=deadman_button, stop_button=stop_button,
                                      rate_hz=rate_hz, telemetry=telemetry):
                    return 0
            _execute(
                bridge,
                source,
                limits,
                config,
                deadman_button=deadman_button,
                stop_button=stop_button,
                duration_s=duration_s,
                rate_hz=rate_hz,
                telemetry=telemetry,
            )
        else:
            _preview(
                source,
                stop_button=stop_button,
                duration_s=duration_s,
                rate_hz=rate_hz,
            )
    except KeyboardInterrupt:
        print("收到 Ctrl-C，正在断开。", flush=True)
    except Exception as exc:
        print(f"Joy-Con PiPER 遥操失败：{exc}", file=sys.stderr, flush=True)
        if args.execute and bridge is not None:
            try:
                bridge.pause()
                paused_on_error = True
            except Exception as stop_error:
                print(f'错误后暂停失败：{stop_error}', file=sys.stderr, flush=True)
        _record(telemetry, 'fault', error=str(exc),
                last_command=getattr(bridge, 'last_command', None),
                feedback_evidence=getattr(exc, 'feedback_evidence', None))
        if bridge is not None and getattr(bridge, 'robot', None) is not None:
            fault = {'at': time.time(), 'error': str(exc), 'last_command': getattr(bridge, 'last_command', None)}
            if getattr(exc, 'feedback_evidence', None) is not None:
                fault['feedback_evidence'] = exc.feedback_evidence
            try:
                fault['feedback'] = read_state(bridge.robot)
                path = run_dir / 'fault.json'
                path.write_text(json.dumps(fault, ensure_ascii=False, indent=2) + '\n')
                print(f'故障记录：{path}', file=sys.stderr, flush=True)
            except Exception as log_error:
                print(f'故障记录保存失败：{log_error}', file=sys.stderr, flush=True)
        if args.execute and args.emergency_stop_on_error and bridge is not None:
            try:
                bridge.emergency_stop()
                emergency_sent = True
                print("已发送 PiPER emergency-stop；恢复前需要人工 reset/re-enable。", file=sys.stderr)
            except Exception as stop_error:
                print(f"发送 emergency-stop 也失败：{stop_error}", file=sys.stderr)
        raise
    finally:
        # Pause motion before HID cleanup, which may wait for reader threads.
        if bridge is not None and args.execute and not emergency_sent and not paused_on_error:
            try:
                bridge.pause()
            except Exception as exc:
                print(f"暂停 PiPER 失败：{exc}", file=sys.stderr)
        if source is not None:
            try:
                source.close()
            except Exception as exc:
                print(f"关闭 Joy-Con 失败：{exc}", file=sys.stderr)
        if bridge is not None:
            try:
                bridge.close()
            except Exception as exc:
                print(f"断开 PiPER CAN 失败：{exc}", file=sys.stderr)
        try:
            _record(telemetry, 'end')
        finally:
            resources.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
