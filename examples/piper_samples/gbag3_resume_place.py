#!/usr/bin/env python3
"""Resume placement only after an operator has confirmed the completed trial.

Does not reopen/regrasp or repeat the 20 mm trial. Automatic pickup verification
remains unchanged; operator evidence is recorded separately, never as CV proof.
"""
import argparse
import json
import time
from pathlib import Path

import common
from piper_gripper.channel import telemetry
from piper_gripper.bag_resume import check_carry
import gbag
import gbag_table_return as tabletop
import gbag3_trial_lift as trial_task
import numpy as np
from gbag_geometry_worker import GeometryWorker


def require_trial_state(q, trial, grip, owner=None):
    if (trial.get('status') != 'trial_lift_complete_awaiting_operator'
            or trial.get('released') is not False or trial.get('transferred') is not False):
        raise RuntimeError('来源不是停稳等待确认的试提，禁止续接')
    expected = np.asarray(trial['actual_joint_deg'], float)
    q = np.asarray(q, float)
    if (q.shape != (6,) or expected.shape != (6,) or not np.isfinite([q, expected]).all()
            or np.max(abs(q - expected)) > .3):
        raise RuntimeError('当前已离开试提终点，禁止重放历史路径')
    require_resume_grip_sample(grip,trial['gripper']['opening_mm'],owner=owner)


from piper_gripper.bag_resume import require_resume_grip_sample


def plan_resume(q, geometry, c, grasp, cancel=lambda:None):
    """Fresh complete carry path and release IK; pure geometry, no CAN."""
    target = gbag.configured_waypoints(c)[0]
    scene = gbag.BagScene(geometry, c, np.asarray(grasp))
    sweep = scene.swept(release_sliding_contact=True)
    sweep.path(q, target, 0., cancel, attached=True, contact=True)
    release = tabletop.plan(target, scene, c, cancel)
    return {'status':'resume_path_checked', 'start_deg':np.asarray(q).tolist(),
            'place_deg':target.tolist(), 'release_tilt':release,
            'speed_percent':20, 'repeat_trial_lift':False,
            'complete_attached_opening_sweep_checked':True}


class CarryController(gbag.BagController):
    def state(self, open_required=False, holding=None):
        state = super().state(open_required, holding)
        check_carry(self,holding)
        return state


def run_resume(arm, worker, c, geometry, trial, confirmation, execute, claim_path):
    if execute and not confirmation.strip():
        raise RuntimeError('缺少操作者确认袋身随动且无滑脱，未发送运动')
    frame, q = arm.capture()
    common.save_frame(arm.run, 'before_resume', frame)
    require_trial_state(q,trial,telemetry(arm),owner=arm)
    samples = []
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        arm.state()
        grip = telemetry(arm)
        clear=require_resume_grip_sample(grip,trial['gripper']['opening_mm'],owner=arm)
        if not samples or grip['timestamp_s'] > samples[-1]['timestamp_s']:
            samples.append(grip)
        if trial_task.grip_window_stable(samples,c) and clear:
            break
        arm.wait(.05)
    common.write_json(arm.run / 'pre_resume_grip.json', {'samples':samples})
    if not trial_task.grip_window_stable(samples, c):
        raise RuntimeError('续接前夹持未稳定，未发送运动')
    width = float(np.median([g['opening_mm'] for g in samples[-10:]]))
    grasp = gbag.model_pose(trial['start_joint_deg'], gbag.guard.CAL['robot_model'])
    geometry = {**geometry, 'grasp_j1_deg':float(trial['start_joint_deg'][0])}
    operator = {'method':'operator_observation_after_bounded_trial',
                'statement':confirmation, 'recorded_time':time.time(),
                'automatic_visual_verification_passed':False}
    common.write_json(arm.run / 'operator_confirmation.json', operator)
    worker.cancel = lambda:arm.state(holding=width)
    arm.event('resume_planning', '检查试提终点至提袋位、旋转和桌面放回完整路径')
    plan = worker.call('table_resume_plan', q, geometry, c, grasp, timeout=300.)
    # Motion's pose guard itself calls geometry RPCs. Restore the ordinary
    # cancellation callback before installing it, avoiding recursive state /
    # pose-guard calls. Motion continues to check holding on every state poll.
    worker.cancel = arm.cancel_check
    common.write_json(arm.run / 'resume_plan.json', plan)
    if not execute:
        return plan
    fresh, current = arm.capture()
    common.save_frame(arm.run, 'resume_recheck', fresh)
    require_trial_state(current,trial,telemetry(arm),owner=arm)
    scene = worker.scene(geometry, c, grasp)
    sweep = scene.swept(release_sliding_contact=True)
    # Rechecking each live segment remains mandatory during execution.
    with claim_path.open('x') as file:
        json.dump({'run':str(arm.run.resolve()), 'time':time.time(),
                   'operator_confirmation':operator}, file, ensure_ascii=False)
    arm.speed = 20
    arm.event('resuming_carry', '确认试提已抓稳；按 20% 继续抬升至提袋位')
    gbag.move_checked(arm, sweep, plan['place_deg'], 0., width, True, True)
    actual = np.asarray(arm.state(holding=width)['joints_mdeg']) / 1000
    if np.max(abs(actual - plan['place_deg'])) > .3:
        raise RuntimeError('提袋位未到位，不旋转、不释放')
    common.write_json(arm.run / 'transfer_waypoint.json', {
        'target_deg':plan['place_deg'], 'actual_deg':actual.tolist()})
    result = tabletop.finish(arm, geometry, c, plan, width, scene, grasp)
    result['pickup_verification'] = operator
    result['resumed_after_trial'] = True
    common.write_json(arm.run / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--regrip-run', type=Path, required=True)
    parser.add_argument('--trial-run', type=Path, required=True)
    parser.add_argument('--operator-confirmation', default='')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute and not args.operator_confirmation.strip():
        parser.error('执行需要本次操作者确认，不能自动假定试提成功')
    source, trial_run = args.source_run.resolve(), args.trial_run.resolve()
    provenance = json.loads((args.regrip_run / 'source.json').read_text())
    trial_claim = json.loads((args.regrip_run / 'trial_lift_claim.json').read_text())
    if (Path(provenance['source_run']).resolve() != source
            or Path(trial_claim['run']).resolve() != trial_run):
        raise RuntimeError('抓取、续夹和试提记录不属于同一次任务')
    trial = json.loads((trial_run / 'result.json').read_text())
    geometry = json.loads((source / 'geometry.json').read_text())
    claim = trial_run / 'placement_resume_claim.json'
    if claim.exists():
        raise RuntimeError('该试提已续接或开始续接，禁止重放')
    c = gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    common.require_desktop_closed()
    common.check_calibration()
    stop, run = common.context('gbag3_resume_place')
    common.write_json(run / 'source.json', {'source_run':str(source),
        'regrip_run':str(args.regrip_run.resolve()), 'trial_run':str(trial_run)})
    camera = gbag.CameraSource()
    arm = CarryController(camera, stop, run, 20, config=c)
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
                result = run_resume(arm, worker, c, geometry, trial,
                                    args.operator_confirmation, args.execute, claim)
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
