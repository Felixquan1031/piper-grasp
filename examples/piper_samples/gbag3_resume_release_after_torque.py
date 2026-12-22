#!/usr/bin/env python3
"""Resume only a table-release opening stopped by a retired false-positive gate."""
import argparse
import json
import time
from pathlib import Path

import common
from piper_gripper.channel import telemetry
import gbag
import gbag_table_return as tabletop
import numpy as np
from gbag3_resume_after_carry_force import _actual_grasp


TORQUE_FAILURE_PREFIX='张爪力矩超过 '
STATIONARITY_FAILURE='张爪期间机械臂移动'


def load_source(source,c):
    source=source.resolve();allowed=(common.ROOT/'results/user_samples').resolve()
    try:source.relative_to(allowed)
    except ValueError as error:raise RuntimeError('来源任务不在项目结果目录内') from error
    if (source/'result.json').exists():raise RuntimeError('来源任务已完成释放，禁止重放')
    claim=source/'resume_release_claim.json'
    legacy_claim=source/'resume_release_after_torque_claim.json'
    if claim.exists() or legacy_claim.exists():
        raise RuntimeError('该张爪误停已续接或曾开始续接，禁止重放')
    error=json.loads((source/'ERROR.json').read_text())
    failure=str(error.get('error',''))
    if not (failure.startswith(TORQUE_FAILURE_PREFIX)
            or failure==STATIONARITY_FAILURE):
        raise RuntimeError('来源任务不是可续接的张爪误停')
    hold=json.loads((source/'stop_hold.json').read_text())
    if hold.get('arm_hold_sent') is not True:
        raise RuntimeError('来源停止时没有确认关节保持')
    if not (source/'table_return_position.json').exists():
        raise RuntimeError('来源任务尚未到达已验证的桌面释放点')
    placement=json.loads((source/'table_return_position.json').read_text())
    tabletop.require_release_position(placement,c)
    plan=json.loads((source/'plan.json').read_text())
    geometry=json.loads((source/'geometry.json').read_text())
    grasp_q,grasp=_actual_grasp(source,plan)
    geometry={**geometry,'grasp_j1_deg':float(grasp_q[0])}
    target=np.asarray(plan['release_tilt']['target_deg'],float)
    if target.shape!=(6,) or not np.isfinite(target).all():
        raise RuntimeError('来源任务缺少有效桌面释放位')
    rows=[json.loads(line) for line in (source/'gripper_open.jsonl').read_text().splitlines()
          if line.strip()]
    if not rows:raise RuntimeError('来源任务没有张爪反馈记录')
    last=rows[-1]
    if (last.get('enabled') is not True or last.get('status_code',0)&0x3f
            or not c['closed_feedback_mm']-1.<=last['opening_mm']<=c['open_feedback_mm']+1.):
        raise RuntimeError('来源夹爪张开反馈不允许续接')
    return plan,geometry,grasp,target,placement,last,claim


def stable_release_pose(arm,target):
    rows=[];stamps=[];deadline=time.monotonic()+3.
    while time.monotonic()<deadline:
        state=arm.state();stamp=state['timestamps'][0]
        if not stamps or stamp>stamps[-1]:
            rows=(rows+[state['joints_mdeg']])[-10:];stamps=(stamps+[stamp])[-10:]
        if (len(rows)==10 and stamps[-1]-stamps[0]>=.4
                and common.grasp_joint_window_stable(rows)):
            q=np.median(np.asarray(rows,float),axis=0)/1000
            if np.max(abs(q-np.asarray(target,float)))>.8:
                raise RuntimeError('当前已离开本次桌面释放点，不张爪')
            return q
        arm.wait(.05)
    raise RuntimeError('当前关节未停稳，不张爪')


def finish(arm,c,source,plan,geometry,grasp,target,stored,last,claim):
    q=stable_release_pose(arm,target)
    placement=tabletop.placement_evidence(q,geometry,c,grasp)
    tabletop.require_release_position(placement,c)
    from piper_gripper.bag_resume import gbag3_resume_release_after_torque
    grip=gbag3_resume_release_after_torque(arm,c)
    with claim.open('x') as stream:
        json.dump({'run':str(arm.run.resolve()),'time':time.time(),
                   'joint_deg':q.tolist(),'start_gripper':grip},stream,ensure_ascii=False)
    arm.event('finishing_release','仍在已验证桌面释放点；只续接张爪，不移动关节',
              gripper_torque_trip_enabled=False)
    opened=arm.open_empty(c['open_feedback_mm'],effort_mNm=150,
                          initial_effort_limit_nm=None,
                          require_arm_stationary=False)
    result={'status':'gbag_table_return_release_completed','released':True,
            'source_run':str(source),'placement':placement,
            'released_opening_feedback_mm':opened,
            'resumed_after_release_false_stop':True,
            'gripper_torque_trip_enabled':False,
            'gripper_arm_stationarity_trip_enabled':False,
            'state':arm.state(),'gripper':telemetry(arm)}
    common.write_json(arm.run/'result.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true');mode.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv);source=args.source_run.resolve()
    c=gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    loaded=load_source(source,c)
    if args.check:
        _,_,_,target,placement,last,_=loaded
        print(json.dumps({'status':'release_resume_source_valid','motion_commanded':False,
            'source_run':str(source),'target_joint_deg':target.tolist(),
            'stored_placement':placement,'last_logged_opening_mm':last['opening_mm'],
            'gripper_torque_trip_enabled':False,
            'gripper_arm_stationarity_trip_enabled':False},ensure_ascii=False),flush=True)
        return 0
    common.require_desktop_closed();common.check_calibration()
    stop,run=common.context('gbag3_resume_release')
    arm=gbag.BagController(common.NoCamera(),stop,run,20,config=c)
    with arm.connection():
        try:result=finish(arm,c,source,*loaded)
        except Exception as error:common.fail(arm,error);raise
        print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
