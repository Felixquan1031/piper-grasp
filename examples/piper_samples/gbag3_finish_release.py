#!/usr/bin/env python3
"""Finish only the interrupted low-table gripper opening; never move the arm."""
import argparse
import json
import time
from pathlib import Path

import common
from piper_gripper.channel import telemetry
import gbag
import gbag_table_return as tabletop
import numpy as np


def load_interrupted(resume_run):
    error=json.loads((resume_run/'ERROR.json').read_text())
    plan=json.loads((resume_run/'resume_plan.json').read_text())
    source=json.loads((resume_run/'source.json').read_text())
    if error.get('error')!='张爪期间机械臂移动':
        raise RuntimeError('上次续接不是在张爪静止检查中断')
    if not (resume_run/'table_return_position.json').exists() or (resume_run/'result.json').exists():
        raise RuntimeError('续接记录不是已到桌面但未完成释放的状态')
    return plan,source


def stable_current(arm, target):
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


def finish_release(arm, resume_run, plan, source, c, claim):
    trial_run=Path(source['trial_run'])
    source_run=Path(source['source_run'])
    trial=json.loads((trial_run/'result.json').read_text())
    geometry=json.loads((source_run/'geometry.json').read_text())
    geometry={**geometry,'grasp_j1_deg':float(trial['start_joint_deg'][0])}
    grasp=gbag.model_pose(trial['start_joint_deg'],gbag.guard.CAL['robot_model'])
    target=plan['release_tilt']['target_deg']
    q=stable_current(arm,target)
    evidence=tabletop.placement_evidence(q,geometry,c,grasp)
    tabletop.require_release_position(evidence,c)
    from piper_gripper.bag_resume import gbag3_finish_release
    grip=gbag3_finish_release(arm,c)
    with claim.open('x') as file:
        json.dump({'run':str(arm.run.resolve()),'resume_run':str(resume_run),
                   'time':time.time(),'start_joint_deg':q.tolist(),
                   'start_gripper':grip,'placement':evidence},file,ensure_ascii=False)
    arm.event('finishing_release','当前仍在已规划桌面释放点；只续接张爪，不移动关节')
    opened=arm.open_empty(c['open_feedback_mm'],effort_mNm=150,
                          initial_effort_limit_nm=None,
                          require_arm_stationary=False)
    result={'status':'gbag_table_return_release_completed','released':True,
            'resume_run':str(resume_run),'placement':evidence,
            'released_opening_feedback_mm':opened,
            'physical_release_visually_verified':False,
            'state':arm.state(),'gripper':telemetry(arm)}
    common.write_json(arm.run/'result.json',result)
    common.write_json(resume_run/'result.json',result)
    arm.event('complete','原桌面区域张爪释放完成；未移动关节')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-run',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();resume_run=args.resume_run.resolve()
    plan,source=load_interrupted(resume_run)
    claim=resume_run/'release_finish_claim.json'
    if claim.exists():raise RuntimeError('该中断释放已续接，禁止重放')
    if not args.execute:
        print(json.dumps({'status':'release_finish_ready','resume_run':str(resume_run)},ensure_ascii=False))
        return
    common.require_desktop_closed();common.check_calibration()
    stop,run=common.context('gbag3_finish_release')
    c=gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    arm=gbag.BagController(common.NoCamera(),stop,run,20,config=c)
    try:
        with arm.connection():
            try:
                result=finish_release(arm,resume_run,plan,source,c,claim)
                print(json.dumps(result,ensure_ascii=False),flush=True)
            except Exception as error:
                common.fail(arm,error);raise
    finally:
        pass


if __name__=='__main__':main()
