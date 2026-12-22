#!/usr/bin/env python3
"""Resume a table-return turn stopped only by the retired carry-torque gate."""
import argparse
import json
import time
from pathlib import Path

import common
from piper_gripper.channel import telemetry
import gbag
import gbag_table_return as tabletop
import numpy as np


FAILURE_PREFIX='带袋运动夹爪力矩 '


def _last_jsonl(path):
    rows=[line for line in path.read_text().splitlines() if line.strip()]
    if not rows:raise RuntimeError('来源任务缺少运动反馈记录')
    return json.loads(rows[-1])


def closest_leg(q,nodes,tolerance_deg=.3):
    """Locate feedback on a certified straight joint-space route leg."""
    q=np.asarray(q,float);nodes=np.asarray(nodes,float);candidates=[]
    if q.shape!=(6,) or nodes.ndim!=2 or nodes.shape[1:]!=(6,) or len(nodes)<2:
        raise ValueError('返程路径或当前六轴反馈无效')
    for index,(start,target) in enumerate(zip(nodes,nodes[1:])):
        delta=target-start;denominator=float(delta@delta)
        fraction=(0. if denominator==0 else float((q-start)@delta/denominator))
        clipped=float(np.clip(fraction,0.,1.));projected=start+clipped*delta
        error=float(np.max(abs(q-projected)))
        if -.01<=fraction<=1.01 and error<=tolerance_deg:
            candidates.append((error,-index,index,clipped,projected))
    if not candidates:
        raise RuntimeError('当前关节不在来源任务已检查的桌面放回路径上')
    _,_,index,fraction,projected=min(candidates,key=lambda row:(row[0],row[1]))
    return index,fraction,projected


def _actual_grasp(source,plan):
    target=np.asarray(plan['grasp_deg'],float);best=None
    for line in (source/'events.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row.get('phase')!='arrived' or 'actual_mdeg' not in row:continue
        distance=float(np.max(abs(np.asarray(row['target_mdeg'],float)/1000-target)))
        if best is None or distance<best[0]:best=(distance,np.asarray(row['actual_mdeg'],float)/1000)
    if best is None or best[0]>.01:raise RuntimeError('来源任务缺少夹持位到位反馈')
    return best[1],gbag.model_pose(best[1],gbag.guard.CAL['robot_model'])


def load_source(source,c):
    source=source.resolve();allowed=(common.ROOT/'results/user_samples').resolve()
    try:source.relative_to(allowed)
    except ValueError as error:raise RuntimeError('来源任务不在项目结果目录内') from error
    if (source/'result.json').exists():raise RuntimeError('来源任务已经完成，禁止续接')
    claim=source/'resume_after_carry_force_claim.json'
    if claim.exists():raise RuntimeError('该携袋力矩误停已续接或曾开始续接，禁止重放')
    failure=json.loads((source/'ERROR.json').read_text())
    if not str(failure.get('error','')).startswith(FAILURE_PREFIX):
        raise RuntimeError('来源任务不是可续接的旧携袋力矩判定中断')
    hold=json.loads((source/'stop_hold.json').read_text())
    if hold.get('arm_hold_sent') is not True or hold.get('gripper_hold_sent') is not True:
        raise RuntimeError('来源停止时没有确认关节与夹爪保持')
    grip_failure=json.loads((source/'gripper_hold_failure.json').read_text())
    feedback=grip_failure['feedback']
    if (feedback.get('enabled') is not True or feedback.get('status_code',0)&0x3f
            or len(grip_failure.get('recent_overforce_samples',[]))!=1):
        raise RuntimeError('来源夹爪不是“单帧力矩尖峰且驱动正常”的误停')
    if not (source/'transfer_waypoint.json').exists():
        raise RuntimeError('来源任务尚未到达返程起点')
    plan=json.loads((source/'plan.json').read_text())
    geometry=json.loads((source/'geometry.json').read_text())
    contact=json.loads((source/'contact.json').read_text())
    grasp_q,grasp=_actual_grasp(source,plan)
    geometry={**geometry,'grasp_j1_deg':float(grasp_q[0])}
    release=plan['release_tilt'];proof=tabletop.reusable_route_proof(release,grasp)
    if proof is None:raise RuntimeError('来源返程没有可复用的完整路径检查证明')
    last=_last_jsonl(source/'joint_stream.jsonl')
    recorded=np.asarray(last['state']['joints_mdeg'],float)/1000
    nodes=np.vstack([proof['start_deg'],proof['waypoints_deg']])
    leg,fraction,_=closest_leg(recorded,nodes)
    return plan,geometry,contact,grasp,proof,nodes,recorded,leg,fraction,claim


def stable_hold(arm,c,maximum_opening):
    from piper_gripper.bag_resume import stable_hold as check
    return check(arm,c,maximum_opening, common.grasp_joint_window_stable)


def move_certified_suffix(arm,sweep,target,width,index,fraction):
    target=np.asarray(target,float)
    sweep.check(target,0.,attached=True,contact=True)
    previous=arm.pose_guard
    arm.pose_guard=lambda q:sweep.check(q,0.,attached=True,contact=True)
    arm.event('resuming_return',f'从已检查返程第 {index+1}/4 段的 {fraction*100:.1f}% 处继续',
              leg=index+1,path_fraction=fraction,carry_torque_trip_enabled=False)
    try:arm.go(target,holding=width)
    finally:arm.pose_guard=previous


def run(arm,c,source,plan,geometry,contact,grasp,proof,nodes,recorded,
        recorded_leg,recorded_fraction,claim,execute):
    q,width,rows=stable_hold(arm,c,contact['opening_feedback_mm'])
    leg,fraction,_=closest_leg(q,nodes)
    if abs(leg-recorded_leg)>1:
        raise RuntimeError('当前关节与来源停止记录不在同一返程路段')
    ready={'status':'carry_force_resume_ready','motion_commanded':False,
           'source_run':str(source),'current_joint_deg':q.tolist(),
           'resume_leg':leg+1,'path_fraction':fraction,
           'opening_feedback_mm':width,'carry_torque_trip_enabled':False,
           'samples':rows}
    common.write_json(arm.run/'resume_check.json',ready)
    if not execute:return ready
    with claim.open('x') as stream:
        json.dump({'run':str(arm.run.resolve()),'time':time.time(),
                   'joint_deg':q.tolist(),'opening_feedback_mm':width},stream)
    scene=gbag.BagScene(geometry,c,grasp);sweep=scene.swept(release_sliding_contact=True)
    waypoints=np.asarray(proof['waypoints_deg'],float)
    move_certified_suffix(arm,sweep,waypoints[leg],width,leg,fraction)
    modes=['certified_suffix']
    for index in range(leg+1,len(waypoints)):
        modes.append(tabletop.move_return_leg(
            arm,sweep,waypoints[index],width,waypoints[index-1],proof,index))
    release=plan['release_tilt']
    q=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
    if np.max(abs(q-np.asarray(release['target_deg'],float)))>.3:
        raise RuntimeError('桌面放回六轴未到位，未松爪')
    evidence=tabletop.placement_evidence(q,geometry,c,grasp)
    tabletop.require_release_position(evidence,c)
    sweep.check(q,0.,attached=True,contact=True)
    common.write_json(arm.run/'table_return_position.json',evidence)
    arm.event('releasing','已到原桌面取袋区域，低位张爪释放')
    opened=arm.open_empty(c['open_feedback_mm'],effort_mNm=150,
                          initial_effort_limit_nm=None,
                          require_arm_stationary=False)
    result={'status':'gbag_table_return_release_completed','released':True,
            'source_run':str(source),'placement':evidence,
            'released_opening_feedback_mm':opened,
            'return_path_execution':modes,'resumed_after_carry_force_false_stop':True,
            'carry_torque_trip_enabled':False,'state':arm.state(),'gripper':telemetry(arm)}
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
        _,_,contact,_,_,_,recorded,leg,fraction,_=loaded
        print(json.dumps({'status':'carry_force_resume_source_valid','motion_commanded':False,
            'source_run':str(source),'recorded_joint_deg':recorded.tolist(),
            'resume_leg':leg+1,'path_fraction':fraction,
            'maximum_opening_feedback_mm':contact['opening_feedback_mm']+1.,
            'carry_torque_trip_enabled':False},ensure_ascii=False),flush=True)
        return 0
    common.require_desktop_closed();common.check_calibration()
    stop,run_dir=common.context('gbag3_resume_after_carry_force')
    arm=gbag.BagController(common.NoCamera(),stop,run_dir,20,config=c)
    with arm.connection():
        try:result=run(arm,c,source,*loaded,args.execute)
        except Exception as error:common.fail(arm,error);raise
        print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
