#!/usr/bin/env python3
"""Resume a held bottle after the old coordinated-release corridor false stop.

This accepts only a run that completed ``clockwise_turn``, then stopped while
starting ``basket_release_direct`` with the bottle still held.  It never
re-detects or re-grasps.  Execution requires an explicit on-site held-object
confirmation and revalidates live joints, opening, effort, collision geometry,
the fixed release pose, release, retreat and home before sending motion.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common
from piper_gripper.channel import telemetry
import bottle_pick as bottle
import bottle_resume_release as release


EXPECTED_ERROR = '关节反馈离开本段已检查路径'


def last_jsonl(path):
    rows=Path(path).read_text().splitlines()
    if not rows:raise RuntimeError('来源轨迹日志为空')
    return json.loads(rows[-1])


def recorded_stop_after_force(source, error):
    """Use the fresh stop-hold CAN bundle, not the last completed turn pose."""
    hold = release.read_json(source/'stop_hold.json')
    if hold.get('arm_hold_sent') is not True:
        raise RuntimeError('来源没有已发送原位停止的证据')
    rows = [json.loads(s) for s in (source/'can_transmit.jsonl').read_text().splitlines()]
    bundle = [row for row in rows if row['can_id'] in ('0x155','0x156','0x157')
              and 0 <= row['time']-hold['time'] < .05]
    if ([row['can_id'] for row in bundle] != ['0x155','0x156','0x157']
            or not 0 <= float(error['time'])-hold['time'] < .5
            or any('SUCCESS' not in str(row.get('sdk_result')) for row in bundle)):
        raise RuntimeError('来源缺少紧邻报错的完整停止关节命令，不估计停位')
    values = []
    for row in bundle:
        data = bytes.fromhex(row['data'])
        if len(data) != 8: raise RuntimeError('来源停止关节命令长度无效')
        values.extend(int.from_bytes(data[i:i+4], 'big', signed=True)/1000 for i in (0,4))
    stopped = np.asarray(values, float)
    last = last_jsonl(source/'joint_stream.jsonl')
    if (not 0 <= error['time']-last['time'] < .5
            or np.max(abs(stopped-np.asarray(last['actual_mdeg'])/1000)) > .5):
        raise RuntimeError('停止命令与最后新鲜轨迹反馈不符')
    failure_path = source/'transfer_failure.json'
    if failure_path.is_file():
        failure = release.read_json(failure_path)
        if (failure.get('phase') != 'basket_release_direct'
                or np.max(abs(stopped-np.asarray(failure['actual_deg']))) > .5):
            raise RuntimeError('过载记录不在原固定释放段')
    return stopped


def load_source(path, *, allow_force_stop=False):
    source=release.checked_run(path)
    required=('ERROR.json','geometry.json','lift_plan.json','contact.json',
              'transfer_plan.json','transfer_progress.json','joint_motion.jsonl','error_frame.npz')
    missing=[name for name in required if not (source/name).is_file()]
    if missing:raise RuntimeError('续接来源缺少：'+', '.join(missing))
    if (source/release.CLAIM).exists():
        raise RuntimeError('该次持瓶记录已被续接，禁止重放')
    if any((source/name).exists() for name in ('release_ready.json','release_completed.json','result.json')):
        raise RuntimeError('来源已有释放或完成记录，不得按未释放状态续接')
    error=release.read_json(source/'ERROR.json')
    force_stop = (allow_force_stop and str(error.get('error','')).startswith(
        '转运夹持力矩超过 0.75 N·m 瞬时硬保护上限'))
    if error.get('error')!=EXPECTED_ERROR and not force_stop:
        raise RuntimeError('来源不是已知的协调释放路径误停')
    progress=release.read_json(source/'transfer_progress.json')
    if progress.get('completed')!='clockwise_turn':
        raise RuntimeError('来源未完成顺时针转向，不得跳到篮内释放')
    contact=release.read_json(source/'contact.json')
    if not bottle.grasp_contact_confirmed(contact):
        raise RuntimeError('来源缺少稳定夹持证据')
    plan=release.read_json(source/'transfer_plan.json')
    nodes=plan.get('waypoints') or []
    if (len(nodes)<2 or nodes[-2].get('name')!='clockwise_turn'
            or nodes[-1].get('name')!='basket_release_direct'):
        raise RuntimeError('来源转运路径不是已验证的固定篮内释放链')
    turn=np.asarray(nodes[-2]['joint_deg'],float)
    target=np.asarray(plan['release_deg'],float)
    if force_stop:
        stopped = recorded_stop_after_force(source, error)
        last = last_jsonl(source/'joint_stream.jsonl')
        last_target = np.asarray(last['final_target_mdeg'],float)/1000
    else:
        motion=last_jsonl(source/'joint_motion.jsonl')
        last_target=np.asarray(motion.get('target_mdeg'),float)/1000
        stopped=np.asarray(motion.get('actual_mdeg'),float)/1000
    if np.max(abs(last_target-target))>.001:
        raise RuntimeError('最后运动命令不是固定篮内释放位')
    common.corridor(stopped,turn,target,tolerance=release.BOTTLE_STREAM_CORRIDOR_TOLERANCE_DEG)
    geometry=release.read_json(source/'geometry.json')
    attached=np.asarray(release.read_json(source/'lift_plan.json')['T_flange_object'],float)
    if attached.shape!=(4,4) or not np.isfinite(attached).all():
        raise RuntimeError('来源持瓶变换无效')
    grip=progress.get('gripper') or {}
    expected=float(grip.get('opening_mm',float('nan')))
    if not np.isfinite(expected) or not 5<expected<84:
        raise RuntimeError('来源夹持开口记录无效')
    return {'source':source,'geometry':geometry,'attached':attached,
            'turn_deg':turn,'release_deg':target,'stopped_deg':stopped,
            'expected_opening_mm':expected,'error':error,'transfer_plan':plan,
            'force_stop':force_stop,'contact':contact}


def verify_live(source,q,grip):
    q=np.asarray(q,float)
    if np.max(abs(q-source['stopped_deg']))>.4:
        raise RuntimeError('当前关节已离开误停位超过 0.4°，不自动续接')
    common.corridor(q,source['turn_deg'],source['release_deg'],tolerance=release.BOTTLE_STREAM_CORRIDOR_TOLERANCE_DEG)
    from piper_gripper.resume import corridor_width
    return corridor_width(source, grip)


def plan_resume(source,q,config,cancel=lambda:None):
    if config.get('bottle_transfer',{}).get('profile')==release.FIXED_WAYPOINT_PROFILE:
        cancel()
        return {**release.fixed_transfer_route(q,config),
                'source_run':str(source['source']),'hold_contact':source['contact']}
    q=np.asarray(q,float);target=source['release_deg']
    common.corridor(q,source['turn_deg'],target,tolerance=release.BOTTLE_STREAM_CORRIDOR_TOLERANCE_DEG)
    minimum=float('inf')
    for pose in common.segment(q,target):
        minimum=min(minimum,release.check_transfer_pose(
            pose,source['geometry'],source['attached'],config,cancel))
    node={'name':'basket_release_direct','axis':None,'axes':[1,2,3,4,5],
          'coordinated':True,'execution_profile':'single_endpoint_then_check',
          'joint_deg':target.tolist(),'minimum_support_clearance_m':minimum}
    pose=bottle.model_pose(target,common.guard.CAL['robot_model'])@source['attached']
    stationary={**source['geometry'],'bottom_center_m':pose[:3,3].tolist(),
                'axis':pose[:3,2].tolist()}
    home=(release.plan_home(target,config,stationary,cancel)
          if config.get('bottle_transfer',{}).get('return_home_after_release',False)
          else None)
    return {'status':'interrupted_release_replanned','start_deg':q.tolist(),
            'release_deg':target.tolist(),'waypoints':[node],
            'minimum_support_clearance_m':minimum,'home_plan':home,
            'automatic_home':home is not None,'automatic_retreat':home is not None,
            'source_run':str(source['source']),
            'hold_contact':source['contact'],
            'policy':'单个终点到原固定释放位，到位后检查；不重抓、不更改释放位'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=bottle.CONFIG)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--confirm-held',action='store_true',
        help='现场确认瓶子仍在两指之间，篮内释放/撤离区无人无障碍')
    parser.add_argument('--speed',type=int,choices=range(1,bottle.MAX_JOINT_SPEED_PERCENT+1),default=18)
    args=parser.parse_args(argv)
    if args.execute and not args.confirm_held:
        parser.error('执行续接需要 --confirm-held')
    source=load_source(args.source_run);config=bottle.load_config(args.config)
    if not args.execute:
        print(json.dumps(plan_resume(source,source['stopped_deg'],config),ensure_ascii=False,indent=2))
        return 0
    common.require_desktop_closed();common.check_calibration()
    stop,run=common.context('bottle_resume_after_transfer_corridor')
    arm=bottle.Controller(common.NoCamera(),stop,run,args.speed)
    with arm.connection():
        try:
            snapshot,width=common.confirm_feedback_validation(arm,'resume_corridor_live',
                lambda:common.motion_gripper_feedback(arm),
                lambda s:verify_live(source,s['joint_deg'],s['gripper']))
            state=snapshot['state'];q=np.asarray(snapshot['joint_deg'])
            plan=plan_resume(source,q,config,arm.cancel_check)
            # Planning can take time; prove the held state did not change before
            # atomically claiming and sending the first synchronized setpoint.
            snapshot,width=common.confirm_feedback_validation(arm,'resume_corridor_after_planning',
                lambda:common.motion_gripper_feedback(arm),
                lambda s:verify_live(source,s['joint_deg'],s['gripper']))
            fresh=snapshot['state'];live=np.asarray(snapshot['joint_deg'])
            common.write_json(run/'resume_validation.json',{
                'source_run':str(source['source']),'operator_confirmed_held':True,
                'state':fresh,'gripper':telemetry(arm),'recorded_stop_deg':source['stopped_deg'].tolist()})
            common.write_json(run/'transfer_plan.json',plan)
            release.claim_source(source['source'],run)
            result=release.transfer_and_release(arm,plan,width,source['geometry'],
                                                source['attached'],config)
            print(json.dumps(result,ensure_ascii=False),flush=True)
            return 0
        except Exception as error:
            common.fail(arm,error)
            print('停止：',error,flush=True)
            return 1


if __name__=='__main__':raise SystemExit(main())
