#!/usr/bin/env python3
"""Resume a held bag after a tiny J1 encoder overrun at the transfer limit.

This is deliberately narrower than an ordinary motion command.  It accepts
only the recorded gbag3 failure at the completed transfer waypoint, proves a
short strictly-inward J1 recovery with the saved bag geometry, then replans
and executes the calibrated basket release route.  It never reopens/regrips.
"""
import argparse
import json
import time
from pathlib import Path

import common
import gbag
import gbag_table_return as tabletop
import numpy as np
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG, check_targets
from gbag_motion import check_boundary_feedback


SOURCE_FAILURE = ('关节 1 读数/目标超出名义范围，普通小步运动已锁定；'
                  '不能自动限幅')
MAXIMUM_FEEDBACK_OVERRUN_MDEG = 300
RECOVERY_J1_DEG = -149.3
RECOVERY_SPEED_PERCENT = 10


class NoReleaseCamera(common.NoCamera):
    """Make the optional post-release snapshot report unavailable, not crash."""
    def frame(self):
        raise RuntimeError('边界续跑未启用相机；释放由关节到位与夹爪反馈确认')


def boundary_violations_mdeg(values):
    values = np.asarray(values, float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError('关节反馈必须是六个有限数值')
    return np.asarray([
        max(low - value, 0., value - high)
        for value, (low, high) in zip(values, LIMITS_MDEG)
    ])


def require_inward_recovery(start_deg, target_deg):
    """Admit only a bounded J1-low overrun followed by an inward target."""
    start = np.asarray(start_deg, float)
    target = np.asarray(target_deg, float)
    if start.shape != (6,) or target.shape != (6,) or not np.isfinite([start, target]).all():
        raise ValueError('边界恢复起点和终点必须是六个有限角度')
    start_mdeg = np.rint(start * 1000).astype(int)
    target_mdeg = np.rint(target * 1000).astype(int)
    check_boundary_feedback(start_mdeg, MAXIMUM_FEEDBACK_OVERRUN_MDEG)
    check_targets(target_mdeg.tolist())
    violations = boundary_violations_mdeg(start_mdeg)
    low = LIMITS_MDEG[0][0]
    if (np.any(violations[1:]) or violations[0] > MAXIMUM_FEEDBACK_OVERRUN_MDEG
            or abs(start_mdeg[0] - low) > MAXIMUM_FEEDBACK_OVERRUN_MDEG):
        raise RuntimeError('仅允许 J1 下限 0.3° 内的编码器边界恢复')
    if target_mdeg[0] <= start_mdeg[0]:
        raise RuntimeError('J1 恢复目标没有严格向名义范围内移动')
    if np.max(np.abs(target[1:] - start[1:])) > .3:
        raise RuntimeError('边界恢复只允许 J1 向内，J2–J6 必须保持当前转运姿态')
    return target


def actual_grasp(source, plan):
    target = np.asarray(plan['grasp_deg'], float)
    best = None
    for line in (source / 'events.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row.get('phase') != 'arrived' or 'actual_mdeg' not in row:
            continue
        distance = float(np.max(abs(np.asarray(row['target_mdeg'], float) / 1000 - target)))
        if best is None or distance < best[0]:
            best = (distance, np.asarray(row['actual_mdeg'], float) / 1000)
    if best is None or best[0] > .01:
        raise RuntimeError('来源任务缺少夹持位到位反馈')
    return best[1], gbag.model_pose(best[1], gbag.guard.CAL['robot_model'])


def load_source(source):
    source = source.resolve()
    allowed = (common.ROOT / 'results/user_samples').resolve()
    try:
        source.relative_to(allowed)
    except ValueError as error:
        raise RuntimeError('来源任务不在项目结果目录内') from error
    if (source / 'result.json').exists():
        raise RuntimeError('来源任务已经完成，禁止续接')
    claim = source / 'resume_after_joint_boundary_claim.json'
    if claim.exists():
        raise RuntimeError('该边界误停已续接或曾开始续接，禁止重放')
    failure = json.loads((source / 'ERROR.json').read_text())
    if failure.get('error') != SOURCE_FAILURE:
        raise RuntimeError('来源任务不是可续接的 J1 转运边界量化误停')
    plan = json.loads((source / 'plan.json').read_text())
    geometry = json.loads((source / 'geometry.json').read_text())
    contact = json.loads((source / 'contact.json').read_text())
    transfer = json.loads((source / 'transfer_waypoint.json').read_text())
    if contact.get('status') != 'direct_close_settled':
        raise RuntimeError('来源任务没有已完成的稳定闭爪记录')
    recorded = np.asarray(transfer.get('actual_deg'), float)
    old_target = np.asarray(plan.get('place_deg'), float)
    if (recorded.shape != (6,) or old_target.shape != (6,)
            or not np.isfinite([recorded, old_target]).all()
            or np.max(abs(recorded - old_target)) > .3):
        raise RuntimeError('来源任务没有停在已完成的转运目标附近')

    c = gbag.load_config(source / 'effective_config.json')
    current_defaults = gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    c['transfer_joint_rad'] = list(current_defaults['transfer_joint_rad'])
    c['fixed_j1_command_deg'] = float(current_defaults['fixed_j1_command_deg'])
    target = gbag.configured_waypoints(c)[0]
    if (abs(target[0] - RECOVERY_J1_DEG) > .001
            or np.max(abs(target[1:] - old_target[1:])) > .001):
        raise RuntimeError('当前配置不是已验收的 -149.3° J1 向内修复参数')
    require_inward_recovery(recorded, target)

    grasp_q, grasp = actual_grasp(source, plan)
    geometry = {**geometry, 'grasp_j1_deg': float(grasp_q[0])}
    scene = gbag.BagScene(geometry, c, grasp)
    sweep = scene.swept(release_sliding_contact=True)
    sweep.path(recorded, target, 0., lambda: None, attached=True, contact=True)
    release = tabletop.plan(target, scene, c, lambda: None)
    recovery_plan = {**plan, 'place_deg': target.tolist(), 'release_tilt': release}
    return c, recovery_plan, geometry, contact, grasp, recorded, target, claim


def stable_hold(arm, expected, maximum_opening, c):
    from piper_gripper.bag_resume import stable_boundary
    result = stable_boundary(arm, expected, maximum_opening, c, common.grasp_joint_window_stable)
    require_inward_recovery(result[0], np.r_[RECOVERY_J1_DEG, result[0][1:]])
    return result


def move_inward_from_boundary(arm, sweep, current, target, width):
    target = require_inward_recovery(current, target)
    sweep.path(current, target, 0., arm.cancel_check, attached=True, contact=True)
    previous_speed = arm.speed
    previous_guard = arm.pose_guard
    arm.speed = RECOVERY_SPEED_PERCENT
    arm.pose_guard = lambda q: sweep.check(q, 0., attached=True, contact=True)
    arm.event('joint_boundary_recovery',
              'J1 仅有编码器量化越过下限；按 10% 向内移动到 -149.3°',
              start_deg=np.asarray(current).tolist(), target_deg=target.tolist(),
              maximum_admitted_overrun_deg=MAXIMUM_FEEDBACK_OVERRUN_MDEG / 1000,
              automatic_clamping=False)
    try:
        # The ordinary smooth interpolator cannot start from an out-of-range
        # encoder count because every interpolated command is strictly checked.
        # This private endpoint gateway sends only the already checked inward
        # target; its live feedback, holding, fault and arrival guards remain on.
        arm.endpoint_motion_active = True
        actual = arm._go_endpoint(target, holding=width)
    finally:
        arm.endpoint_motion_active = False
        arm.active_segment = None
        arm.pose_guard = previous_guard
        arm.speed = previous_speed
    check_targets(np.rint(actual * 1000).astype(int).tolist())
    sweep.check(actual, 0., attached=True, contact=True)
    common.write_json(arm.run / 'joint_boundary_recovery.json', {
        'status': 'recovered_to_nominal_range',
        'start_deg': np.asarray(current).tolist(),
        'target_deg': target.tolist(),
        'actual_deg': actual.tolist(),
        'policy': 'recorded J1-low quantisation overrun; checked strictly-inward endpoint',
        'automatic_clamping': False,
    })
    return actual


def run(arm, c, source, plan, geometry, contact, grasp, recorded, target, claim, execute):
    current, width, samples = stable_hold(
        arm, recorded, contact['opening_feedback_mm'], c)
    ready = {
        'status': 'joint_boundary_resume_ready',
        'motion_commanded': False,
        'source_run': str(source),
        'current_joint_deg': current.tolist(),
        'recovery_target_deg': target.tolist(),
        'opening_feedback_mm': width,
        'samples': samples,
    }
    common.write_json(arm.run / 'resume_check.json', ready)
    if not execute:
        return ready
    with claim.open('x') as stream:
        json.dump({'run': str(arm.run.resolve()), 'time': time.time(),
                   'joint_deg': current.tolist(), 'opening_feedback_mm': width}, stream)
    scene = gbag.BagScene(geometry, c, grasp)
    sweep = scene.swept(release_sliding_contact=True)
    move_inward_from_boundary(arm, sweep, current, target, width)
    result = tabletop.finish(arm, geometry, c, plan, width, scene, grasp)
    result.update(source_run=str(source), resumed_after_joint_boundary_quantisation=True)
    common.write_json(arm.run / 'result.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    source = args.source_run.resolve()
    loaded = load_source(source)
    if args.check:
        c, plan, _, contact, _, recorded, target, _ = loaded
        print(json.dumps({
            'status': 'joint_boundary_resume_source_valid',
            'motion_commanded': False,
            'source_run': str(source),
            'recorded_joint_deg': recorded.tolist(),
            'recovery_target_deg': target.tolist(),
            'maximum_opening_feedback_mm': contact['opening_feedback_mm'] + 1.,
            'release_target_deg': plan['release_tilt']['target_deg'],
            'retreat_target_deg': plan['release_tilt']['retreat_deg'],
            'transfer_speed_percent': c['transfer_speed_percent'],
        }, ensure_ascii=False, indent=2), flush=True)
        return 0
    common.require_desktop_closed()
    common.check_calibration()
    stop, run_dir = common.context('gbag3_resume_after_joint_boundary')
    c = loaded[0]
    arm = gbag.BagController(NoReleaseCamera(), stop, run_dir,
                             RECOVERY_SPEED_PERCENT, config=c)
    with arm.connection():
        try:
            result = run(arm, c, source, *loaded[1:], args.execute)
        except Exception as error:
            common.fail(arm, error)
            raise
        print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
