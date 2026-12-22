#!/usr/bin/env python3
"""Resume only the remaining fixed release leg after a bottle transfer force stop.

No camera, redetection, regrasp, lift or repeated J1 turn. An on-site held-bottle
confirmation, fresh safe feedback and full remaining release/home planning are
required. A lower-force bounded hold must pass before further arm motion.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common
from piper_gripper.channel import telemetry
import bottle_pick as bottle
import bottle_resume_release as release
import bottle_resume_after_transfer_corridor as interrupted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=bottle.CONFIG)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--confirm-held', action='store_true',
        help='现场确认瓶子稳定夹持、停位未变、未碰篮沿，释放及回零区无人无障碍')
    parser.add_argument('--speed', type=int, choices=range(1,bottle.MAX_JOINT_SPEED_PERCENT+1), default=18)
    args = parser.parse_args(argv)
    if args.execute and not args.confirm_held:
        parser.error('执行剩余释放需 --confirm-held')
    source = interrupted.load_source(args.source_run, allow_force_stop=True)
    if not source['force_stop']:
        raise RuntimeError('此续接仅适用于已转向、尚未释放的转运力矩停止')
    config = bottle.load_config(args.config)
    release.transfer_hold_settings(config)
    if not args.execute:
        plan = interrupted.plan_resume(source, source['stopped_deg'], config)
        print(json.dumps({'motion_commanded': False, **plan}, ensure_ascii=False, indent=2))
        return 0
    common.require_desktop_closed(); common.check_calibration()
    stop, run = common.context('bottle_resume_after_transfer_force')
    arm = bottle.Controller(common.NoCamera(), stop, run, args.speed)
    with arm.connection():
        try:
            def verify_snapshot(snapshot,expected=None):
                width=interrupted.verify_live(source,snapshot['joint_deg'],snapshot['gripper'])
                if snapshot['state']['motion_status']!=0:
                    raise RuntimeError('原位续接前机械臂仍在运动')
                if expected is not None and np.max(abs(np.asarray(snapshot['joint_deg'])-expected))>.1:
                    raise RuntimeError('规划期间停位发生变化，未发送续接命令')
                return width
            snapshot,_=common.confirm_feedback_validation(arm,'resume_transfer_force_live',
                lambda:common.motion_gripper_feedback(arm),verify_snapshot)
            state=snapshot['state'];q=np.asarray(snapshot['joint_deg'])
            plan = interrupted.plan_resume(source, q, config, arm.cancel_check)
            # Recheck after offline mesh checks and before the first jaw command.
            snapshot,width=common.confirm_feedback_validation(arm,'resume_transfer_force_after_planning',
                lambda:common.motion_gripper_feedback(arm),
                lambda s:verify_snapshot(s,np.asarray(plan['start_deg'])))
            fresh=snapshot['state'];q=np.asarray(snapshot['joint_deg'])
            common.write_json(run/'resume_validation.json', {
                'source_run': str(source['source']), 'operator_confirmed_held': True,
                'state': fresh, 'gripper': telemetry(arm),
                'recorded_stop_deg': source['stopped_deg'].tolist(),
                'historical_peak_recorded': (source['source']/'transfer_failure.json').is_file()})
            common.write_json(run/'transfer_plan.json', plan)
            release.claim_source(source['source'], run)
            result = release.transfer_and_release(arm, plan, width, source['geometry'],
                                                  source['attached'], config)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            return 0
        except Exception as error:
            common.fail(arm, error)
            print('停止：',error,flush=True)
            return 1


if __name__ == '__main__': raise SystemExit(main())
