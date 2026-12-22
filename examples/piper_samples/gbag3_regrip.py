#!/usr/bin/env python3
"""Bounded in-place regrip; never opens jaws or moves robot joints."""
import argparse
import json
import time
from pathlib import Path

import common
from piper_gripper.channel import telemetry
from piper_gripper import sdk as jaw_sdk
import gbag
import numpy as np


from piper_gripper.bag import tighten


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    c = gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    plan = json.loads((args.source_run / 'plan.json').read_text())
    geometry = json.loads((args.source_run / 'geometry.json').read_text())
    contact = json.loads((args.source_run / 'contact.json').read_text())
    if contact.get('status') != 'direct_close_settled':
        raise RuntimeError('来源不是已经到位闭爪的任务')
    if (args.source_run / 'lift_check.json').exists() or (args.source_run / 'result.json').exists():
        raise RuntimeError('来源任务已经抬升或完成，不能用夹持位续夹入口')
    q = np.asarray(plan['grasp_deg'])
    # Recheck the full jaw sweep offline before connecting to CAN.
    scene = gbag.BagScene(geometry, c, np.asarray(plan['T_base_grasp_flange']))
    scene.swept().check(q, 0., contact=True)
    common.require_desktop_closed()
    stop, run = common.context('gbag3_regrip')
    arm = gbag.BagController(common.NoCamera(), stop, run, 20, config=c)
    with arm.connection():
        try:
            actual = np.asarray(arm.state()['joints_mdeg']) / 1000
            if np.max(abs(actual - q)) > .3:
                raise RuntimeError('当前姿态已离开来源夹持位，未发送续夹命令')
            common.write_json(run / 'source.json', {'source_run':str(args.source_run.resolve()),
                                                   'initial_joint_deg':actual.tolist()})
            if args.execute:
                result = tighten(arm, actual, c)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            else:
                print(json.dumps({'joint_deg':actual.tolist(), 'gripper':telemetry(arm),
                                  'motion_commanded':False}, ensure_ascii=False))
        except Exception as error:
            common.fail(arm, error)
            raise


if __name__ == '__main__':
    main()
