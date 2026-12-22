#!/usr/bin/env python3
"""Resume one final-lift stop caused by the retired flange-motion check."""
import argparse
import json
import time
from pathlib import Path

import common
import gbag
import gbag_table_return as tabletop
import numpy as np
from gbag3_resume_after_lift import stable_grip


SOURCE_FAILURE='末端抬升位移未达到目标，未执行转角'


def load_source(source,c):
    source=source.resolve();allowed=(common.ROOT/'results/user_samples').resolve()
    try:source.relative_to(allowed)
    except ValueError as error:raise RuntimeError('来源任务不在项目结果目录内') from error
    if (source/'result.json').exists() or (source/'transfer_waypoint.json').exists():
        raise RuntimeError('来源任务已经进入转运或完成，禁止续接')
    claim=source/'resume_after_contact_lift_claim.json'
    if claim.exists():raise RuntimeError('该抬升误停已经续接或曾开始续接，禁止重放')
    failure=json.loads((source/'ERROR.json').read_text())
    if failure.get('error')!=SOURCE_FAILURE:
        raise RuntimeError('来源任务不是可续接的旧末端抬升判定中断')
    hold=json.loads((source/'stop_hold.json').read_text())
    if hold.get('arm_hold_sent') is not True or hold.get('gripper_hold_sent') is not True:
        raise RuntimeError('来源停止时没有确认关节与夹爪保持')
    contact=json.loads((source/'contact.json').read_text())
    if contact.get('status')!='direct_close_settled':
        raise RuntimeError('来源任务没有完成直接闭爪稳定反馈')
    plan=json.loads((source/'plan.json').read_text())
    geometry=json.loads((source/'geometry.json').read_text())
    targets=[np.asarray(row,float) for row in plan.get('lift_deg',[])]
    if not targets or any(row.shape!=(6,) or not np.isfinite(row).all() for row in targets):
        raise RuntimeError('来源计划缺少最终抬升关节目标')
    expected=targets[-1]
    grasp=np.asarray(plan.get('T_base_grasp_flange'),float)
    if grasp.shape!=(4,4) or not np.isfinite(grasp).all():
        raise RuntimeError('来源计划缺少有效夹持位姿')
    if plan.get('grasp_orientation_source')!='contact_constrained_ik':
        raise RuntimeError('来源任务不是接触约束 IK 产生的旧判定误停')
    evidence=gbag.open_loop_lift_evidence(
        grasp,gbag.model_pose(expected,gbag.guard.CAL['robot_model']),plan,c)
    geometry={**geometry,'grasp_j1_deg':float(plan['grasp_deg'][0])}
    scene=gbag.BagScene(geometry,c,grasp).swept(release_sliding_contact=True)
    previous=expected
    for target in [*plan.get('transfer_waypoints_deg',[]),plan['place_deg'],
                   *plan['release_tilt']['waypoints_deg']]:
        scene.path(previous,target,0.,lambda:None,attached=True,contact=True)
        previous=np.asarray(target,float)
    return plan,geometry,contact,grasp,expected,evidence,claim


def run(arm,c,source,plan,geometry,contact,grasp,expected,evidence,claim,execute):
    frame,q=arm.capture();common.save_frame(arm.run,'resume_before',frame)
    if np.max(abs(q-expected))>.3:raise RuntimeError('当前已离开来源最终抬升位置')
    width,rows=stable_grip(arm,expected,contact['opening_feedback_mm'],c)
    evidence=gbag.open_loop_lift_evidence(
        grasp,gbag.model_pose(q,gbag.guard.CAL['robot_model']),plan,c)
    common.write_json(arm.run/'lift_check.json',evidence)
    common.write_json(arm.run/'resume_contact.json',{
        'source_run':str(source),'opening_feedback_mm':width,'samples':rows,
        'motion_commanded':False,'visual_pickup_verification_required':False})
    if not execute:return {'status':'contact_lift_resume_ready','motion_commanded':False,
                           'lift':evidence}
    with claim.open('x') as stream:
        json.dump({'run':str(arm.run.resolve()),'time':time.time(),
                   'joint_deg':q.tolist(),'opening_feedback_mm':width},stream)
    scene=gbag.BagScene(geometry,c,grasp);carry=scene.swept(release_sliding_contact=True)
    arm.event('resuming_carry','夹持点抬升与闭爪保持已确认，从最终抬升位继续转运')
    arm.speed=c.get('transfer_speed_percent',arm.speed)
    for target in [*plan.get('transfer_waypoints_deg',[]),plan['place_deg']]:
        gbag.move_checked(arm,carry,target,0.,width,True,True)
    actual=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
    if np.max(abs(actual-plan['place_deg']))>.3:
        raise RuntimeError('提袋目标六轴未到位，未进入桌面放回')
    common.write_json(arm.run/'transfer_waypoint.json',{
        'target_deg':plan['place_deg'],'actual_deg':actual.tolist(),
        'transfer_waypoints_deg':plan.get('transfer_waypoints_deg',[])})
    result=tabletop.finish(arm,geometry,c,plan,width,scene,grasp)
    result.update(source_run=str(source),lift=evidence,
                  resumed_after_contact_lift_false_stop=True)
    common.write_json(arm.run/'result.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv);source=args.source_run.resolve()
    c=gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    loaded=load_source(source,c)
    if args.check:
        plan,geometry,contact,grasp,expected,evidence,claim=loaded
        print(json.dumps({'status':'contact_lift_resume_ready','motion_commanded':False,
                          'source_run':str(source),'expected_joint_deg':expected.tolist(),
                          'lift':evidence},ensure_ascii=False),flush=True)
        return 0
    common.require_desktop_closed();common.check_calibration()
    stop,run_dir=common.context('gbag3_resume_after_contact_lift')
    camera=gbag.CameraSource();arm=gbag.BagController(camera,stop,run_dir,20,config=c)
    try:
        camera.start();deadline=time.monotonic()+15
        while True:
            arm.cancel_check()
            try:camera.health();break
            except RuntimeError:
                if camera.failed or time.monotonic()>deadline:raise
                time.sleep(.1)
        with arm.connection():
            try:result=run(arm,c,source,*loaded,args.execute)
            except Exception as error:common.fail(arm,error);raise
            print(json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        camera.quit.set()
        if camera.thread:camera.thread.join(timeout=12)
    return 0


if __name__=='__main__':raise SystemExit(main())
