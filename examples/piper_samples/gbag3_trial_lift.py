#!/usr/bin/env python3
"""Operator-observed 20 mm trial only; no transfer, release, or grasp-success claim."""
import argparse
import json
import time
from pathlib import Path

import common
from piper_gripper.channel import telemetry
import gbag
import numpy as np
from gbag_geometry_worker import GeometryWorker


def trial_target(q, c):
    start = gbag.model_pose(q, gbag.guard.CAL['robot_model'])
    target = start.copy()
    target[2, 3] += .020
    joints = np.rint(gbag.solve_ik(target, q, gbag.guard.CAL) * 1000) / 1000
    low, high = np.asarray(gbag.LIMITS_MDEG).T / 1000
    if np.any(joints < low + .5) or np.any(joints > high - .5):
        raise RuntimeError('试提 IK 距离关节限位不足 0.5°')
    for sample in common.segment(q, joints, spacing=.1):
        pose = gbag.model_pose(sample, gbag.guard.CAL['robot_model'])
        delta = pose[:3, 3] - start[:3, 3]
        angle = gbag.Rotation.from_matrix(pose[:3, :3] @ start[:3, :3].T).magnitude()
        if (np.linalg.norm(delta[:2]) > .0015 or not -.0005 <= delta[2] <= .0215
                or angle > np.radians(.5)):
            raise RuntimeError('试提插值偏离 20 mm 垂直走廊，未发送运动')
    require_trial_arrival(start, gbag.model_pose(joints, gbag.guard.CAL['robot_model']))
    return joints, start


def require_trial_arrival(start, finish):
    delta = finish[:3, 3] - start[:3, 3]
    angle = gbag.Rotation.from_matrix(finish[:3, :3] @ start[:3, :3].T).magnitude()
    if (np.linalg.norm(delta[:2]) > .0015 or abs(delta[2] - .020) > .0015
            or angle > np.radians(.5)):
        raise RuntimeError('试提实际位移/朝向未到位；停止，不执行任何转运')
    return delta


def require_source_pose(q, plan):
    q = np.asarray(q, float)
    if q.shape != (6,) or not np.isfinite(q).all() or np.max(abs(q - plan['grasp_deg'])) > .3:
        raise RuntimeError('当前已离开原夹持位，禁止重复/累加试提')


from piper_gripper.bag_resume import require_grip


from piper_gripper.bag_resume import grip_window_stable


class TrialController(gbag.BagController):
    trial_opening = None

    def state(self, open_required=False, holding=None):
        state = super().state(open_required, holding)
        if self.trial_opening is not None:
            require_grip(telemetry(self), self.trial_opening,self)
        return state


def run_trial(arm, worker, c, geometry, source_plan, regrip, execute, claim_path):
    before, q = arm.capture()
    common.save_frame(arm.run, 'before_trial', before)
    require_source_pose(q, source_plan)
    samples = []
    deadline = time.monotonic() + 5.
    while time.monotonic() < deadline:
        arm.state()
        sample = telemetry(arm)
        clear=require_grip(sample,regrip['final_feedback_mm'],arm)
        if not samples or sample['timestamp_s'] > samples[-1]['timestamp_s']:
            samples.append(sample)
        if grip_window_stable(samples, c) and clear:
            break
        arm.wait(.05)
    common.write_json(arm.run / 'pretrial_grip_samples.json', {'samples':samples})
    if not grip_window_stable(samples, c):
        raise RuntimeError('试提前夹持未稳定，未发送运动')
    opening = float(np.median([s['opening_mm'] for s in samples[-10:]]))
    arm.trial_opening = opening
    target, start = trial_target(q, c)
    geometry = {**geometry, 'grasp_j1_deg':float(q[0])}
    scene = worker.scene(geometry, c, start)
    sweep = scene.swept(release_sliding_contact=True)
    # Before pickup proof, check both possibilities: bag stays on support,
    # or follows the pinch. Neither may collide with robot/camera/table.
    sweep.path(q, target, 0., arm.cancel_check, attached=False, contact=True)
    sweep.path(q, target, 0., arm.cancel_check, attached=True, contact=True)
    report = {'status':'trial_path_checked', 'start_joint_deg':q.tolist(),
              'target_joint_deg':target.tolist(), 'requested_lift_m':.020,
              'speed_percent':20, 'gripper_feedback_mm':opening,
              'stationary_and_attached_bag_checked':True,
              'transfer_permitted':False, 'release_permitted':False,
              'grasp_verified':False, 'operator_confirmation_required':True}
    common.write_json(arm.run / 'trial_plan.json', report)
    if not execute:
        return report
    # A source can authorize only one trial, including an interrupted attempt.
    # The marker is written AFTER planning and BEFORE any motion command.
    with claim_path.open('x') as file:
        json.dump({'run':str(arm.run.resolve()), 'target_deg':target.tolist(),
                   'time':time.time()}, file)
    arm.event('operator_trial', '仅垂直试提 20 mm；到位停住，等待人工确认袋身随动')
    gbag.move_checked(arm, sweep, target, 0., opening, True, True)
    after, actual = arm.capture()
    common.save_frame(arm.run, 'after_trial', after)
    displacement = require_trial_arrival(start, gbag.model_pose(actual, gbag.guard.CAL['robot_model']))
    deadline = time.monotonic() + 3.
    while time.monotonic() < deadline:
        arm.state(holding=opening)
        arm.wait(.05)
    result = {**report, 'status':'trial_lift_complete_awaiting_operator',
              'actual_joint_deg':actual.tolist(), 'flange_displacement_m':displacement.tolist(),
              'gripper':telemetry(arm), 'released':False, 'transferred':False,
              'bag_motion_verified':False, 'before_image':'before_trial.png',
              'after_image':'after_trial.png', 'hold_verified_seconds':3.}
    common.write_json(arm.run / 'result.json', result)
    arm.event('awaiting_operator', '20 mm 试提已结束；保持夹持，不自动转运或释放')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--regrip-run', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--operator-observed-trial', action='store_true')
    args = parser.parse_args()
    if args.execute and not args.operator_observed_trial:
        parser.error('必须明确选择人工观察的有限试提；不能作为自动抓稳验证')
    c = gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    source = args.source_run.resolve()
    plan = json.loads((source / 'plan.json').read_text())
    geometry = json.loads((source / 'geometry.json').read_text())
    regrip = json.loads((args.regrip_run / 'regrip_result.json').read_text())
    provenance = json.loads((args.regrip_run / 'source.json').read_text())
    if regrip.get('status') != 'regrip_settled' or Path(provenance['source_run']).resolve() != source:
        raise RuntimeError('续夹记录与原夹持任务不匹配')
    claim = args.regrip_run / 'trial_lift_claim.json'
    if claim.exists():
        raise RuntimeError('该续夹记录已试提或曾开始试提，禁止重放')
    common.require_desktop_closed()
    common.check_calibration()
    stop, run = common.context('gbag3_trial_lift')
    camera = gbag.CameraSource()
    arm = TrialController(camera, stop, run, 20, config=c)
    worker = None
    try:
        worker = GeometryWorker(arm.cancel_check)
        camera.start()
        deadline = time.monotonic() + 15
        while True:
            arm.cancel_check()
            try:
                camera.health()
                break
            except RuntimeError:
                if camera.failed or time.monotonic() > deadline:
                    raise
                time.sleep(.1)
        with arm.connection():
            try:
                result = run_trial(arm, worker, c, geometry, plan, regrip, args.execute, claim)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except Exception as error:
                common.fail(arm, error)
                raise
    finally:
        if worker is not None:
            worker.close()
        camera.quit.set()
        if camera.thread:
            camera.thread.join(timeout=12)


if __name__ == '__main__':
    main()
