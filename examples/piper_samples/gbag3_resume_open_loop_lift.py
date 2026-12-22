#!/usr/bin/env python3
"""Resume the one stopped supervised lift without visual bag-motion gating.

This entry is deliberately narrow: it accepts a normal gbag3 run that stopped
at the first visual lift check, proves the live robot is still at that recorded
lift pose with a stable enabled gripper, then completes the already checked
35 mm lift, transfer, table return and release.  It never approaches or closes
the gripper again.
"""
import argparse
import json
import time
from pathlib import Path

import common
import gbag
import gbag_table_return as tabletop
import numpy as np
from gbag_geometry_worker import GeometryWorker


LIFT_FAILURE='抬升复核没有唯一同袋随动候选（0 个通过，1 个淘汰），未允许转运'


def load_frame(path):
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key].copy() for key in data.files}


def load_source(source,c):
    source=source.resolve();allowed=(common.ROOT/'results/user_samples').resolve()
    try:source.relative_to(allowed)
    except ValueError as error:raise RuntimeError('来源任务不在项目结果目录内') from error
    if (source/'result.json').exists() or (source/'transfer_waypoint.json').exists():
        raise RuntimeError('来源任务已经进入转运或完成，禁止续接')
    if (source/'resume_open_loop_lift_claim.json').exists():
        raise RuntimeError('该抬升中断已经续接或曾开始续接，禁止重放')
    failure=json.loads((source/'ERROR.json').read_text())
    if (failure.get('error')!=LIFT_FAILURE
            or (failure.get('vision') or {}).get('stage')!='lift_candidate_verification'):
        raise RuntimeError('来源任务不是第一次抬升视觉复核中断')
    hold=json.loads((source/'stop_hold.json').read_text())
    if hold.get('arm_hold_sent') is not True or hold.get('gripper_hold_sent') is not True:
        raise RuntimeError('来源停止时没有确认关节与夹爪保持')
    contact=json.loads((source/'contact.json').read_text())
    if contact.get('status')!='direct_close_settled':
        raise RuntimeError('来源任务没有完成直接闭爪稳定反馈')
    plan=json.loads((source/'plan.json').read_text())
    geometry=json.loads((source/'geometry.json').read_text())
    before=load_frame(source/'before_lift.npz');lifted=load_frame(source/'lifted.npz')
    targets=[np.asarray(row,float) for row in plan.get('lift_deg',[])]
    if not targets or any(row.shape!=(6,) or not np.isfinite(row).all() for row in targets):
        raise RuntimeError('来源计划缺少有效抬升目标')
    recorded=np.asarray(lifted['joint_deg'],float)
    matches=[index for index,target in enumerate(targets)
             if np.max(abs(recorded-target))<=.3]
    if len(matches)!=1:raise RuntimeError('来源记录不在唯一的已规划抬升阶段')
    stage=matches[0]
    if stage>=len(targets)-1:raise RuntimeError('来源已经到达最终抬升位，不应使用本续接入口')
    grasp=gbag.model_pose(before['joint_deg'],gbag.guard.CAL['robot_model'])
    geometry={**geometry,'grasp_j1_deg':float(before['joint_deg'][0])}
    scene=gbag.BagScene(geometry,c,grasp);carry=scene.swept(release_sliding_contact=True)
    previous=recorded
    remaining=targets[stage+1:]
    for target in [*remaining,*plan.get('transfer_waypoints_deg',[]),plan['place_deg'],
                   *plan['release_tilt']['waypoints_deg']]:
        carry.path(previous,target,0.,lambda:None,attached=True,contact=True)
        previous=np.asarray(target,float)
    return plan,geometry,before,lifted,contact,grasp,[row.tolist() for row in remaining]


from piper_gripper.bag_resume import stable_held_gripper


def run(arm,worker,c,source,plan,geometry,before,lifted,contact,grasp,remaining):
    frame,q=arm.capture();common.save_frame(arm.run,'resume_before',frame)
    expected=np.asarray(lifted['joint_deg'],float)
    if np.max(abs(q-expected))>.3:raise RuntimeError('当前已离开记录的第一次抬升终点')
    width,rows=stable_held_gripper(arm,expected,contact['opening_feedback_mm'],c)
    common.write_json(arm.run/'resume_contact.json',{'source_run':str(source),
        'opening_feedback_mm':width,'samples':rows,'motion_commanded':False,
        'visual_pickup_verification_required':False})
    claim=source/'resume_open_loop_lift_claim.json'
    with claim.open('x') as stream:
        json.dump({'run':str(arm.run.resolve()),'time':time.time(),
                   'joint_deg':q.tolist(),'opening_feedback_mm':width},stream)
    scene=worker.scene(geometry,c,grasp);carry=scene.swept(release_sliding_contact=True)
    arm.event('relifting','按用户确认跳过袋身视觉复核，继续垂直抬升到 35 mm')
    old_speed=arm.speed;arm.speed=c['lift_speed_percent']
    try:
        for target in remaining:gbag.move_checked(arm,carry,target,0.,width,True,True)
    finally:arm.speed=old_speed
    final=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
    displacement=(gbag.model_pose(final,gbag.guard.CAL['robot_model'])[:3,3]
                  -gbag.model_pose(before['joint_deg'],gbag.guard.CAL['robot_model'])[:3,3])
    if abs(displacement[2]-c['lift_m'])>.0015 or np.linalg.norm(displacement[:2])>.0015:
        raise RuntimeError('末端总抬升位移未达到 35 mm 目标，未执行转运')
    evidence={'status':'open_loop_lift_completed',
        'model_displacement_m':displacement.tolist(),
        'policy':'direct_close_then_commanded_lift'}
    common.write_json(arm.run/'lift_check.json',evidence)
    arm.event('resuming_carry','末端抬升到位，从保持位置继续已检查的转运路径')
    old_speed=arm.speed;arm.speed=c['transfer_speed_percent']
    try:
        for target in [*plan.get('transfer_waypoints_deg',[]),plan['place_deg']]:
            gbag.move_checked(arm,carry,target,0.,width,True,True)
    finally:arm.speed=old_speed
    actual=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
    if np.max(abs(actual-np.asarray(plan['place_deg'],float)))>.3:
        raise RuntimeError('提袋目标六轴未到位，未进入桌面放回')
    common.write_json(arm.run/'transfer_waypoint.json',{'target_deg':plan['place_deg'],
        'actual_deg':actual.tolist(),'transfer_waypoints_deg':plan.get('transfer_waypoints_deg',[])})
    result=tabletop.finish(arm,geometry,c,plan,width,scene,grasp)
    result.update(source_run=str(source),lift=evidence,resume_mode='open_loop_lift')
    common.write_json(arm.run/'result.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true',help='仅离线重查剩余路径，不连接相机/CAN')
    mode.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv);source=args.source_run.resolve()
    # Match the complete-cycle policy that produced this held grasp.  The
    # source plan was accepted with flexible handle/terminal-shell contact.
    c={**gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json')),
       'experimental_handle_base_contact':True}
    plan,geometry,before,lifted,contact,grasp,remaining=load_source(source,c)
    if args.check:
        print(json.dumps({'status':'open_loop_lift_resume_ready','source_run':str(source),
            'remaining_lift_targets_deg':remaining,'motion_commanded':False},ensure_ascii=False))
        return 0
    common.require_desktop_closed();common.check_calibration()
    stop,run_dir=common.context('gbag3_resume_open_loop_lift')
    camera=gbag.CameraSource();worker=None
    arm=gbag.BagController(camera,stop,run_dir,20,config=c)
    try:
        worker=GeometryWorker(arm.cancel_check);camera.start();deadline=time.monotonic()+15
        while True:
            arm.cancel_check()
            try:camera.health();break
            except RuntimeError:
                if camera.failed or time.monotonic()>deadline:raise
                time.sleep(.1)
        with arm.connection():
            try:
                result=run(arm,worker,c,source,plan,geometry,before,lifted,contact,
                           grasp,remaining)
                print(json.dumps(result,ensure_ascii=False),flush=True)
            except Exception as error:common.fail(arm,error);raise
    finally:
        if worker is not None:worker.close()
        camera.quit.set()
        if camera.thread:camera.thread.join(timeout=12)
    return 0


if __name__=='__main__':raise SystemExit(main())
