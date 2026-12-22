#!/usr/bin/env python3
"""Resume one bottle grasp stopped by a transient post-seating force spike.

Default is an offline evidence/path check.  Execution requires the operator to
confirm the bottle is still held.  It sends one lower-effort holding command,
requires a fresh stable torque/opening window, then lifts, transfers, releases
and returns home through the normal bottle-only implementation.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import common
import bottle_pick as bottle
from bottle_resume_release import plan_transfer


CONFIG=Path(__file__).with_name('config.json')
CLAIM='bottle_force_resume_claim.json'


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def checked_source(path):
    source=Path(path).resolve();root=(common.ROOT/'results/user_samples').resolve()
    try:source.relative_to(root)
    except ValueError as error:raise ValueError('来源必须位于本项目 user_samples 目录') from error
    if not source.is_dir():raise ValueError('找不到来源运行目录')
    if (source/CLAIM).exists():raise RuntimeError('该次力矩中止已有续抬升执行记录；禁止重放')
    required=('geometry.json','plan.json','grasp_motion.json','gripper_close.jsonl',
              'gripper_close_failure.json','ERROR.json')
    if any(not (source/name).is_file() for name in required):
        raise RuntimeError('力矩中止记录不完整，不能续抬升')
    if any((source/name).exists() for name in ('contact.json','lift_progress.json','release.json','result.json')):
        raise RuntimeError('来源已经包含接触验收、提起或释放结果，不能重复续抬升')
    failure=json.loads((source/'gripper_close_failure.json').read_text())
    if ('连续闭爪力矩' not in str(failure.get('error',''))
            or failure.get('lift_started') or failure.get('contact_confirmed')):
        raise RuntimeError('来源不是“居中后瞬时力矩停止且尚未提起”')
    peak=abs(float(failure['last_feedback']['effort_nm']))
    if not bottle.CONTINUOUS_CONTACT_FORCE_LIMIT_NM<peak<=bottle.CONTINUOUS_CONTACT_HARD_LIMIT_NM:
        raise RuntimeError('来源力矩不在允许通过新鲜低力保持重新验收的瞬时区间')
    rows=read_rows(source/'gripper_close.jsonl')
    free=[row for row in rows if row['phase']=='continuous_closing'][-10:]
    centered=[row for row in rows if row['phase']=='centering_close'][-10:]
    if not bottle.fresh_grip_window(free) or not bottle.fresh_grip_window(centered):
        raise RuntimeError('来源缺少连续新鲜的首次接触或居中反馈窗口')
    first=float(np.median([row['opening_mm'] for row in free]))
    target=float(failure['target_feedback_mm'])
    diameter=float(failure['diameter_feedback_estimate_mm'])
    config=bottle.load_config(CONFIG)
    if not bottle.two_sided_seating_evidence(
            centered,target,first,diameter,
            float(config.get('continuous_contact_min_nm',.55)),
            float(config.get('continuous_contact_max_nm',.62))):
        raise RuntimeError('来源在瞬时力矩停止前未形成完整的双侧居中证据')
    geometry=json.loads((source/'geometry.json').read_text())
    plan=json.loads((source/'plan.json').read_text())
    motion=json.loads((source/'grasp_motion.json').read_text())
    q=np.asarray(motion['actual_deg'],float)
    if np.max(abs(q-np.asarray(plan['grasp_deg'],float)))>.35:
        raise RuntimeError('来源最终关节反馈不在规划抓取位')
    return {'source':source,'geometry':geometry,'plan':plan,'joint_deg':q,
            'target_feedback_mm':target,'first_contact_opening_feedback_mm':first,
            'diameter_feedback_estimate_mm':diameter,
            'centered_window':centered,'force_stop_peak_nm':peak}


def effective_config(source,path=CONFIG):
    return bottle.resume_placement_config(bottle.load_config(path),source['plan'])


def offline_plan(source,config,cancel=lambda:None):
    lift=bottle.plan_guarded_lift(source['joint_deg'],source['geometry'],config,cancel)
    transfer=plan_transfer(np.asarray(lift['lift_deg']),
                           np.asarray(source['plan']['placement']['release_deg']),
                           source['geometry'],np.asarray(lift['T_flange_object']),config,cancel)
    return {'status':'offline_force_resume_checked','motion_commanded':False,
            'source_run':str(source['source']),'force_stop_peak_nm':source['force_stop_peak_nm'],
            'recorded_centered_median_effort_nm':float(np.median(
                [abs(row['effort_nm']) for row in source['centered_window']])),
            'lower_hold_effort_mNm':config.get('continuous_hold_effort_mNm',500),
            'lift':lift,'transfer':transfer}


from piper_gripper.resume import verify_force_stop as verify_live


def claim(source,run):
    with (source['source']/CLAIM).open('x') as stream:
        json.dump({'run':str(run.resolve()),'time':time.time(),
                   'operator_confirmed_held':True,'object_type':'bottle'},stream)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--confirm-held',action='store_true',
                        help='现场确认瓶子仍在双指之间且后续转运/篮子区域无人无障碍')
    parser.add_argument('--speed',type=int,choices=range(1,bottle.MAX_JOINT_SPEED_PERCENT+1),default=18)
    args=parser.parse_args(argv)
    if args.execute and not args.confirm_held:
        parser.error('执行续抬升必须提供 --confirm-held')
    source=checked_source(args.source_run);config=effective_config(source,args.config)
    source['geometry']=bottle.apply_scene_obstacle_policy(source['geometry'],config)
    report=offline_plan(source,config)
    if not args.execute:
        print(json.dumps(report,ensure_ascii=False,indent=2));return 0
    common.require_desktop_closed();common.check_calibration()
    stop,run=common.context('bottle_resume_after_force')
    arm=bottle.Controller(common.NoCamera(),stop,run,args.speed)
    with arm.connection():
        try:
            snapshot,live=common.confirm_feedback_validation(arm,'resume_force_live',
                lambda:common.motion_gripper_feedback(arm),
                lambda s:verify_live(source,s['joint_deg'],s['gripper']))
            state=snapshot['state'];grip=snapshot['gripper']
            # Recheck the full path from fresh joint feedback before changing
            # the holding command.  The current joint delta is small but never
            # assumed to be exactly the recorded endpoint.
            q=np.asarray(state['joints_mdeg'],float)/1000
            lift=bottle.plan_guarded_lift(q,source['geometry'],config,arm.cancel_check)
            plan_transfer(np.asarray(lift['lift_deg']),
                          np.asarray(source['plan']['placement']['release_deg']),
                          source['geometry'],np.asarray(lift['T_flange_object']),config,
                          arm.cancel_check)
            width,evidence=bottle.stabilize_existing_bottle_hold(
                arm,source['target_feedback_mm'],source['first_contact_opening_feedback_mm'],
                source['diameter_feedback_estimate_mm'],config,
                {'source_run':str(source['source']),
                 'recorded_force_stop_peak_nm':source['force_stop_peak_nm']})
            common.write_json(run/'resume_validation.json',{
                'source_run':str(source['source']),'operator_confirmed_held':True,
                'visual_depth_verified':False,'before_lower_force_hold':live,
                'fresh_hold':evidence})
            claim(source,run)
            # A later motion failure must preserve the verified 500 mNm hold;
            # do not let generic stop handling overwrite it with 100 mNm.
            arm.touched_grip=False
            bottle.execute_grasp(arm,{},q,source['geometry'],config,True,True,
                                  source['plan']['placement'],
                                  preverified_contact=(width,evidence))
            return 0
        except Exception as error:
            common.fail(arm,error);return 1


if __name__=='__main__':raise SystemExit(main())
