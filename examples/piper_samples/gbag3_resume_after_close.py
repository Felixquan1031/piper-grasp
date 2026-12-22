#!/usr/bin/env python3
"""Resume gbag3 after a verified close-pose software interruption.

This entry never opens or approaches the bag again.  It accepts only the exact
saved grasp pose, a stable live contact window, and a source plan whose lift,
staged transfer, tabletop return and release paths all re-pass collision checks.
"""
import argparse
import json
import time
from pathlib import Path

import common
import gbag
import numpy as np
from gbag_geometry_worker import GeometryWorker
from multiclass_client import VisionClient


def recover_transient_close(source,c,geometry):
    """Classify a stopped direct close without treating an open jaw as contact."""
    failure=json.loads((source/'gripper_close_failure.json').read_text())
    reason=failure.get('error','')
    accepted_reason=(reason=='直接闭合驱动失能或力矩硬上限触发'
        or (reason.startswith('直接闭合力矩 ') and '触发保护' in reason))
    if not accepted_reason or failure.get('lift_started') is not False:
        raise RuntimeError('来源任务没有完成到位闭爪')
    hold=json.loads((source/'stop_hold.json').read_text())
    if hold.get('gripper_hold_sent') is not True:
        raise RuntimeError('来源任务停止后没有确认夹爪保持')
    rows=[]
    with (source/'gripper_direct_close.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            if not rows or row['timestamp_s']>rows[-1]['timestamp_s']:
                rows.append(row)
    required=c.get('close_force_trip_samples',1)
    instant=c.get('close_instant_force_limit_nm',c['force_limit_nm'])
    over=[];instant_rows=[]
    for row in rows:
        if not row['enabled'] or row.get('status_code',0)&0x3f:
            raise RuntimeError('来源闭爪记录包含驱动失能或故障，禁止续接')
        effort=abs(row['effort_nm'])
        if effort>instant:
            instant_rows.append(row)
        if effort>c['force_limit_nm']:
            over=(over+[row])[-required:]
        else:
            over=[]
        if (len(over)>=required and (required==1
                or over[-1]['timestamp_s']-over[0]['timestamp_s']>=.04)):
            raise RuntimeError('来源闭爪记录存在持续力矩超限，禁止续接')
    if len(rows)<2:
        raise RuntimeError('来源闭爪反馈不足，禁止续接')
    last=failure.get('last_feedback') or {}
    if (last.get('timestamp_s')!=rows[-1]['timestamp_s']
            or failure.get('target_feedback_mm')!=c['grasp_target_feedback_mm']):
        raise RuntimeError('来源闭爪失败记录与采样不一致，禁止续接')
    limit=c['closed_feedback_mm']+max(1.,
        (geometry.get('visible_strap_width_m',0.)+c['opening_margin_m'])
        /c['actual_max_opening_m']*(c['open_feedback_mm']-c['closed_feedback_mm']))
    stroke=rows[0]['opening_mm']-rows[-1]['opening_mm']
    if stroke<3:
        raise RuntimeError('来源闭爪没有进入本次提手夹持范围，禁止续接')
    if instant_rows:
        # A single final spike while the jaws are still wider than the
        # conservative contact range is not accepted as a grasp.  It may only
        # authorize a fresh live stability check followed by staged closing.
        if (len(instant_rows)!=1
                or instant_rows[0]['timestamp_s']!=rows[-1]['timestamp_s']
                or rows[-1]['opening_mm']<=limit):
            raise RuntimeError('来源闭爪记录触发瞬时硬上限，禁止续接')
        return {'status':'direct_close_precontact_interrupted',
            'opening_feedback_mm':rows[-1]['opening_mm'],
            'target_feedback_mm':failure['target_feedback_mm'],
            'source_failure':reason,'samples':rows,
            'predicted_contact_limit_mm':limit,
            'sustained_force_limit_nm':c['force_limit_nm'],
            'instant_force_limit_nm':instant,
            'required_consecutive_samples':required,
            'close_required':True,'grasp_verified':False,
            'requires_lift_verification':True}
    if rows[-1]['opening_mm']>limit:
        raise RuntimeError('来源闭爪没有进入本次提手夹持范围，禁止续接')
    return {'status':'direct_close_transient_recovery',
        'opening_feedback_mm':rows[-1]['opening_mm'],
        'target_feedback_mm':failure['target_feedback_mm'],
        'source_failure':failure['error'],'samples':rows,
        'sustained_force_limit_nm':c['force_limit_nm'],
        'instant_force_limit_nm':instant,
        'required_consecutive_samples':required,
        'grasp_verified':False,'requires_lift_verification':True}


def load_source(source,c):
    plan=json.loads((source/'plan.json').read_text())
    geometry=json.loads((source/'geometry.json').read_text())
    try:contact=json.loads((source/'contact.json').read_text())
    except FileNotFoundError:contact=recover_transient_close(source,c,geometry)
    if contact.get('status') not in ('direct_close_settled','direct_close_transient_recovery',
                                     'direct_close_precontact_interrupted'):
        raise RuntimeError('来源任务没有完成到位闭爪')
    if (source/'lift_check.json').exists() or (source/'result.json').exists():
        raise RuntimeError('来源任务已经抬升或完成，不能重复续接')
    required=('grasp_deg','lift_deg','transfer_waypoints_deg','place_deg',
              'T_base_grasp_flange','release_tilt')
    missing=[key for key in required if key not in plan]
    if missing:raise RuntimeError('来源计划缺少续接字段：'+', '.join(missing))
    q=np.asarray(plan['grasp_deg'],float)
    pose=np.asarray(plan['T_base_grasp_flange'],float)
    if q.shape!=(6,) or pose.shape!=(4,4) or not np.isfinite([*q,*pose.ravel()]).all():
        raise RuntimeError('来源夹持姿态无效')
    # Re-run every saved attached-bag leg before opening camera/CAN.  A saved
    # plan is provenance, not permission to bypass current collision code.
    scene=gbag.BagScene(geometry,c,pose)
    carry=scene.swept(release_sliding_contact=True)
    targets=[*plan['lift_deg'],*plan['transfer_waypoints_deg'],plan['place_deg'],
             *plan['release_tilt']['waypoints_deg']]
    previous=q
    for target in targets:
        carry.path(previous,target,0.,lambda:None,attached=True,contact=True)
        previous=np.asarray(target,float)
    return plan,geometry,contact


from piper_gripper.bag_resume import stable_live_contact


def run_resume(arm,worker,client,c,source,plan,geometry,contact,execute):
    frame,q=arm.capture();common.save_frame(arm.run,'resume_before',frame)
    expected=np.asarray(plan['grasp_deg'],float)
    if np.max(abs(q-expected))>.3:
        raise RuntimeError('当前已离开来源夹持位，未发送运动')
    close_required=contact['status']=='direct_close_precontact_interrupted'
    width,rows=stable_live_contact(arm,expected,c,float(contact['opening_feedback_mm']),
                                   precontact=close_required)
    common.write_json(arm.run/'resume_contact.json',{
        'source_run':str(source),'opening_feedback_mm':width,'samples':rows,
        'source_contact_status':contact['status'],
        'motion_commanded':False})
    if not execute:
        return {'status':'resume_close_ready' if close_required else 'resume_ready',
                'joint_deg':q.tolist(),
                'opening_feedback_mm':width,'motion_commanded':False}
    if close_required:
        # Make this run independently auditable and usable as a source if a
        # later safety stop occurs.  No lift/transfer claim exists until the
        # staged close itself has completed.
        common.write_json(arm.run/'plan.json',plan)
        common.write_json(arm.run/'geometry.json',geometry)
        width=gbag.close_handle_direct(arm,expected,geometry,c)
        common.write_json(arm.run/'resumed_close.json',{
            'source_run':str(source),'opening_feedback_mm':width,
            'source_contact_status':contact['status'],
            'staged_free_close':True,'close_completed':True})
    claim=source/'resume_after_close_claim.json'
    with claim.open('x') as file:
        json.dump({'run':str(arm.run.resolve()),'time':time.time(),
                   'joint_deg':q.tolist(),'opening_feedback_mm':width},file)
    pose=np.asarray(plan['T_base_grasp_flange'],float)
    scene=worker.scene(geometry,c,pose)
    result=gbag.finish_after_close(
        arm,frame,None,geometry,plan,c,client,q,width,scene)
    result['resumed_after_close_error']=True
    result['source_run']=str(source)
    common.write_json(arm.run/'result.json',result)
    return result


def claimed_lift_run(source,claim):
    """Resolve an existing close-resume claim without weakening replay guards."""
    try:
        payload=json.loads(claim.read_text())
        lift_run=Path(payload['run']).resolve()
    except (OSError,ValueError,KeyError,TypeError) as error:
        raise RuntimeError('闭爪续接声明损坏，无法确定后续抬升任务') from error
    allowed=(common.ROOT/'results/user_samples').resolve()
    try:lift_run.relative_to(allowed)
    except ValueError as error:
        raise RuntimeError('闭爪续接声明指向结果目录之外，禁止自动续接') from error
    if not lift_run.is_dir():
        raise RuntimeError(f'闭爪续接记录目录不存在：{lift_run}')
    return lift_run


def route_claimed_resume(source,claim,execute):
    """Continue the claimed lift chain when this earlier entry is reused."""
    lift_run=claimed_lift_run(source,claim)
    print(f'检测到闭爪续接已经开始，自动转入抬升后续接：{lift_run}',flush=True)
    from gbag3_resume_after_lift import main as resume_after_lift
    argv=['--source-run',str(source),'--lift-run',str(lift_run)]
    if execute:argv.append('--execute')
    return resume_after_lift(argv)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args(argv);source=args.source_run.resolve()
    claim=source/'resume_after_close_claim.json'
    if claim.exists():return route_claimed_resume(source,claim,args.execute)
    c=gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    plan,geometry,contact=load_source(source,c)
    common.require_desktop_closed();common.check_calibration()
    stop,run=common.context('gbag3_resume_after_close')
    common.write_json(run/'source.json',{'source_run':str(source)})
    camera=gbag.CameraSource();client=VisionClient();worker=None
    arm=gbag.BagController(camera,stop,run,20,config=c)
    try:
        worker=GeometryWorker(arm.cancel_check);camera.start()
        deadline=time.monotonic()+15
        while True:
            arm.cancel_check()
            try:camera.health();break
            except RuntimeError:
                if camera.failed or time.monotonic()>deadline:raise
                time.sleep(.1)
        with arm.connection():
            try:
                result=run_resume(arm,worker,client,c,source,plan,geometry,contact,args.execute)
                print(json.dumps(result,ensure_ascii=False),flush=True)
            except Exception as error:
                common.fail(arm,error);raise
    finally:
        if worker is not None:worker.close()
        client.close();camera.quit.set()
        if camera.thread:camera.thread.join(timeout=12)


if __name__=='__main__':main()
