#!/usr/bin/env python3
"""Rejoin pregrasp after the specific open-finger margin interruption."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

import bottle_pick as bottle
import common
from piper_gripper.channel import telemetry


SIGNATURE='运动中实测姿态碰撞风险：can:link8'
CLAIM='bottle_approach_collision_resume_claim.json'


def load_source(path):
    source=Path(path).resolve()
    try:source.relative_to((common.ROOT/'results/user_samples').resolve())
    except ValueError as error:raise ValueError('来源必须位于本项目 user_samples 目录') from error
    required=('ERROR.json','stop_hold.json','geometry.json','plan.json',
              'observed.npz','gripper_open_result.json','can_transmit.jsonl','events.jsonl')
    if any(not (source/name).is_file() for name in required):
        raise RuntimeError('接近停位记录不完整')
    if any((source/name).exists() for name in (
            CLAIM,'contact.json','grasp_check.json','gripper_close.jsonl',
            'gripper_close_commands.jsonl','lift_progress.json','result.json')):
        raise RuntimeError('来源已经续跑、闭爪或提起，不能按空夹爪接近续跑')
    error=json.loads((source/'ERROR.json').read_text())
    if error.get('error')!=SIGNATURE:
        raise RuntimeError('只接受预抓取途中 can:link8 的空夹爪余量停机')
    hold=json.loads((source/'stop_hold.json').read_text())
    if hold.get('arm_hold_sent') is not True:
        raise RuntimeError('原记录没有成功发送停位保持命令')
    plan=json.loads((source/'plan.json').read_text())
    if not plan.get('placement') or not plan.get('pregrasp_deg'):
        raise RuntimeError('来源没有已标定的完整抓放规划')
    events=[json.loads(line) for line in (source/'events.jsonl').read_text().splitlines()]
    moving=next((row for row in reversed(events) if row.get('phase')=='moving'),{})
    target=np.rint(np.asarray(plan['pregrasp_deg'])*1000).astype(int)
    if moving.get('target_mdeg')!=target.tolist():
        raise RuntimeError('原停机不是预抓取接近段，不复用此退出路线')
    packets=[json.loads(line) for line in (source/'can_transmit.jsonl').read_text().splitlines()]
    anchor=[];stamps=[]
    for can_id in ('0x155','0x156','0x157'):
        packet=next((row for row in reversed(packets) if row.get('can_id')==can_id),None)
        if (packet is None or not str(packet.get('sdk_result','')).startswith('SEND_MESSAGE_SUCCESS')
                or abs(packet['time']-error['time'])>.5):
            raise RuntimeError('无法从原停位保持记录恢复六轴位置')
        data=bytes.fromhex(packet['data'])
        if len(data)!=8:raise RuntimeError('停位保持 CAN 数据无效')
        anchor.extend(int.from_bytes(data[i:i+4],'big',signed=True)/1000 for i in (0,4))
        stamps.append(packet['time'])
    if max(stamps)-min(stamps)>.05:raise RuntimeError('停位保持六轴命令不属于同一组')
    with np.load(source/'observed.npz',allow_pickle=False) as archive:
        reference={key:archive[key].copy() for key in archive.files}
    opening=json.loads((source/'gripper_open_result.json').read_text())['settled_feedback_mm']
    return {'source':source,'anchor_deg':anchor,'opening_mm':opening,
            'geometry':json.loads((source/'geometry.json').read_text()),
            'plan':plan,'reference':reference}


from piper_gripper.resume import verify_empty_stop as verify_live


def exit_scenes(geometry,config):
    bottom=np.asarray(geometry['bottom_center_m']);axis=np.asarray(geometry['axis'])
    height=geometry.get('collision_height_m',geometry['height_m'])
    center=bottom+axis*height/2
    args=(bottle.guard.CAL,[*center[:2],geometry['radius_m']])
    kwargs={'opening':config['actual_max_opening_m'],'can_center_z':center[2],
            'can_axis':axis,'can_height':height+.004,'gripper_offset_m':[0,.0027,0]}
    return (bottle.Scene(*args,**kwargs,can_radius_margin=.004),
            bottle.Scene(*args,**kwargs,can_radius_margin=0.))


def exit_check(q,expanded,measured,geometry,minimum_clearance,*,margin_link='link8'):
    if margin_link not in ('link7','link8'):
        raise ValueError('退让只允许校验单个指尖的膨胀层')
    clearance=bottle.finger_table_clearance(expanded,q,geometry['table'])
    inflated=expanded.check(q,allowed_can_contacts=(margin_link,))
    actual=measured.check(q)
    # Only the selected finger's artificial margin is omitted during this short
    # rejoin. Actual bottle distance, every other expanded collision pair,
    # table/camera/self collision and all controller guards remain checked.
    if (clearance<.040 or inflated['problems'] or actual['problems']
            or actual['closest_arm_can_m']<minimum_clearance-1e-6):
        raise RuntimeError('预抓取续接路线使真实瓶体净空减小或发生其他碰撞')
    return actual['closest_arm_can_m'],clearance


def plan_exit(start,source,config,cancel=lambda:None,*,high_table=False):
    start=np.asarray(start,float)
    if high_table:
        from bottle_high_table import exit_target
        target=exit_target(source,start)
    else:
        target=np.asarray(source['plan']['pregrasp_deg'],float)
    expanded,measured=exit_scenes(source['geometry'],config)
    link='link8'
    if high_table:
        from bottle_high_table import prepare_exit_scenes
        link=prepare_exit_scenes(source,start,expanded,measured)
    initial=measured.check(start)
    if initial['problems'] or initial['closest_arm_can_m']<.002:
        raise RuntimeError('原停位与真实瓶体不足 2 mm 净空，不能按余量误停处理')
    minimum=initial['closest_arm_can_m'];table=float('inf');previous_gap=None
    for q in common.segment(start,target,spacing=.1):
        cancel()
        gap,clearance=exit_check(q,expanded,measured,source['geometry'],minimum,margin_link=link)
        if high_table:
            if previous_gap is not None and gap<previous_gap-1e-6:
                raise RuntimeError('单侧退让途中最小实体净空减小')
            previous_gap=gap
        table=min(table,clearance)
    if expanded.check(target)['problems']:
        raise RuntimeError('预抓取终点没有恢复完整瓶体余量')
    return {'start_deg':start.tolist(),'target_deg':target.tolist(),
            'minimum_measured_bottle_clearance_m':minimum,
            'minimum_finger_table_clearance_m':table,
            'omitted_pair_margin_only':'can:'+link,
            'full_margin_required_at_endpoint':True}


def execute_exit(arm,plan,source,config):
    expanded,measured=exit_scenes(source['geometry'],config)
    link='link8'
    if source.get('high_table_verified'):
        from bottle_high_table import prepare_exit_scenes
        link=prepare_exit_scenes(source,np.asarray(plan['start_deg']),expanded,measured)
        if plan['omitted_pair_margin_only']!='can:'+link:
            raise RuntimeError('实测靠近手指与退让规划不一致')
    old_pose,old_motion=arm.pose_guard,arm.motion_guard
    def live(q):
        # The planned path never reduces the initial measured gap. Encoder
        # tracking is discrete; use the existing 2 mm physical separation
        # threshold in the live guard, rather than demanding identical gaps.
        exit_check(q,expanded,measured,source['geometry'],
                   config['planning_object_margin_m'] if source.get('high_table_verified') else .002,
                   margin_link=link)
    arm.pose_guard=arm.motion_guard=live
    try:
        arm.event('approach_rejoin','空夹爪同步续至预抓取位，恢复完整瓶体余量')
        target=np.asarray(plan['target_deg'])
        bottle.stream_bottle_approach(arm,target,holding=arm.approach_opening)
        arm.go(target,holding=arm.approach_opening)
        actual=np.asarray(arm.state(holding=arm.approach_opening)['joints_mdeg'])/1000
        if expanded.check(actual)['problems']:
            raise RuntimeError('实际预抓取位尚未恢复完整瓶体余量')
    finally:
        arm.pose_guard,arm.motion_guard=old_pose,old_motion
    common.write_json(arm.run/'approach_rejoin_completed.json',{'actual_deg':actual.tolist()})
    return actual


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--planning-timeout',type=float,default=120.)
    parser.add_argument('--config',type=Path,default=bottle.CONFIG)
    args=parser.parse_args()
    if not np.isfinite(args.planning_timeout) or not 1<=args.planning_timeout<=120:
        parser.error('规划时间必须在 1–120 秒')
    source=load_source(args.source_run)
    config=bottle.resume_placement_config(bottle.load_config(args.config),source['plan'])
    if not args.execute:
        plan=plan_exit(source['anchor_deg'],source,config)
        print(json.dumps({'motion_commanded':False,'rejoin_plan':plan},ensure_ascii=False,indent=2))
        return 0
    common.require_desktop_closed();common.check_calibration()
    stop,run=common.context('bottle_resume_after_approach_collision')
    camera=bottle.CameraSource();camera.start()
    arm=bottle.Controller(camera,stop,run,18)
    arm.bottle_motion_profile=config.get('bottle_motion_profile','staged')
    arm.bottle_motion_checks=config.get('bottle_motion_checks','continuous')
    arm.bottle_planning_clearance_m=bottle.BOTTLE_PLANNING_CLEARANCE_M
    arm.bottle_runtime_clearance_tolerance_m=float(
        config.get('bottle_runtime_clearance_tolerance_m',
                   bottle.BOTTLE_RUNTIME_CLEARANCE_TOLERANCE_M))
    arm.bottle_runtime_clearance_m=(
        arm.bottle_planning_clearance_m-arm.bottle_runtime_clearance_tolerance_m)
    try:
        with arm.connection():
            try:
                frame,q=arm.capture();common.save_frame(run,'current',frame)
                grip=telemetry(arm);verify_live(source,q,grip)
                geometry=copy.deepcopy(source['geometry'])
                bottle.upper_object_mask(frame,q,geometry)
                rejoin=plan_exit(q,source,config,arm.cancel_check)
                def progress(report):
                    common.write_json(run/'planning_progress.json',report)
                    print(bottle.planning_progress_text(report,'续接抓取规划'),flush=True)
                plan=bottle.plan_pick(source['reference']['joint_deg'],geometry,config,
                    cancel=arm.cancel_check,timeout_s=args.planning_timeout,
                    reference=source['reference'],progress=progress)
                plan['approach_route']=bottle.plan_approach_waypoints(
                    rejoin['target_deg'],plan['pregrasp_deg'],plan['grasp_deg'],
                    geometry,config,arm.cancel_check)
                common.write_json(run/'rejoin_plan.json',rejoin)
                common.write_json(run/'geometry.json',geometry);common.write_json(run/'plan.json',plan)
                # Planning can take time; validate unchanged live feedback again
                # before the single-use claim and the first motor command.
                fresh_q=np.asarray(bottle.fresh_bottle_state(arm)['joints_mdeg'])/1000
                fresh_grip=telemetry(arm);verify_live(source,fresh_q,fresh_grip)
                # J4/J6 static encoder quantisation may exceed 0.1 degrees.
                # Recheck from fresh measured joints instead of rejecting that
                # known step or sending a route anchored to stale feedback.
                rejoin=plan_exit(fresh_q,source,config,arm.cancel_check)
                common.write_json(run/'rejoin_plan.json',rejoin)
                with (source['source']/CLAIM).open('x') as stream:
                    json.dump({'run':str(run),'time':bottle.time.time()},stream)
                arm.approach_opening=fresh_grip['opening_mm']
                actual=execute_exit(arm,rejoin,source,config)
                for node in plan['approach_route']['waypoints']:
                    frame,actual=bottle.approach_bottle(arm,frame,actual,
                        np.asarray(node['joint_deg']),geometry,
                        config['actual_max_opening_m'],node['name'])
                bottle.execute_grasp(arm,frame,actual,geometry,config,True,True,plan.get('placement'))
            except Exception as error:
                common.fail(arm,error)
                return 1
    finally:
        camera.quit.set()
        if camera.thread:camera.thread.join(3)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
