#!/usr/bin/env python3
"""Resume a stopped final approach only if its actual pose already fits a grasp."""
import argparse
import json
import time
from pathlib import Path

import bottle_pick as pick
from common import *


def resume_source(source):
    if any((source/name).exists() for name in
           ('gripper_close.jsonl','contact.json','lift_progress.json','result.json')):
        raise RuntimeError('该次已开始闭爪或提起，不能用接近续接入口重试')
    error_path=source/'ERROR.json'
    if error_path.exists():
        error=json.loads(error_path.read_text())
        path_stop=error.get('error','').startswith('路径碰撞检查未通过')
        close_stop=(error.get('error','').startswith('闭爪')
                    and not error.get('gripper_close',{}).get('contact_confirmed',False))
        if not (path_stop or close_stop):
            raise RuntimeError('续接仅适用于最后接近阶段或尚未确认接触的闭爪停止')
        progress=json.loads((source/'grasp_visual_progress.json').read_text())
        index=progress['steps'][-1]['index']
        if not progress['steps'][-1]['vision']['passed']:
            raise RuntimeError('最后接近图像未验证通过')
        with np.load(source/f'grasp_view_{index:03}.npz',allow_pickle=False) as z:
            reference={key:z[key].copy() for key in z.files}
    else:
        required=('grasp_motion.json','plan.json','geometry.json')
        reference_path=source/'initial.npz'
        if not reference_path.exists():reference_path=source/'observed.npz'
        if any(not (source/name).exists() for name in required) or not reference_path.exists():
            raise RuntimeError('续接源不是已完成的夹持位接近记录')
        motion=json.loads((source/'grasp_motion.json').read_text())
        plan=json.loads((source/'plan.json').read_text())
        target=np.asarray(motion.get('target_deg'),float)
        actual=np.asarray(motion.get('actual_deg'),float)
        planned=np.asarray(plan.get('grasp_deg'),float)
        if (not motion.get('direct_pose_execution') or target.shape!=(6,) or actual.shape!=(6,)
                or planned.shape!=(6,) or not np.isfinite([target,actual,planned]).all()
                or np.max(abs(target-planned))>1e-6 or np.max(abs(actual-target))>.3):
            raise RuntimeError('接近记录未证明已到达规划夹持位')
        with np.load(reference_path,allow_pickle=False) as z:
            reference={key:z[key].copy() for key in z.files}
        reference['_expected_grasp_deg']=actual
        reference['_resume_mode']='completed_approach'
    geometry=json.loads((source/'geometry.json').read_text())
    return reference,geometry


def prepare_resume(arm,source,config):
    reference,g=resume_source(source)
    before,q=arm.capture();save_frame(arm.run,'resume_initial',before)
    expected=np.asarray(reference.get('_expected_grasp_deg',reference['joint_deg']))
    if np.max(abs(q-expected))>.2:
        raise RuntimeError('当前位置已离开本次已验证接近姿态，不能续接')
    grip=pick.observation_gripper(arm,arm.run,'resume')
    # An interrupted close can leave the fingers partly closed.  This
    # explicitly authorised close-only continuation already verified fresh,
    # enabled, low-load feedback above, so do not require 84–86 mm again.
    if not 5 < grip['opening_mm'] <= 86:
        raise RuntimeError('续接时夹爪开口不在可控范围 5–86 mm')
    pick.upper_object_mask(reference,reference['joint_deg'],g)
    try:
        evidence=pick.verify_object(reference,before,q,g,median=2,p90=5)
    except pick.guard.VisualFeatureError as error:
        if reference.get('_resume_mode')!='completed_approach':
            raise
        # The successful approach can leave only the lid visible, so the
        # observation image may share no SIFT texture with the close view.
        # Require live depth to occupy the stored upper-cylinder volume after
        # removing the modeled gripper bodies. This is a pose-association
        # check, not a new fit of the bottle or calibration.
        pick.upper_object_mask(before,q,g)
        support=int(np.count_nonzero(before['can_mask']))
        if support<1000:
            raise RuntimeError('当前夹持位的瓶体三维重合像素不足，不能续接闭爪') from error
        evidence={'passed':True,'tracking_method':'live_depth_expected_cylinder',
                  'support_pixels':support,'reference_roi':list(g['reference_roi']),
                  'sift_feature_failure':error.vision_evidence,
                  'policy':'仅用于已到达规划夹持位；实时上部深度须落入保存瓶体圆柱并排除夹爪模型'}
    robot_collision([q],g,opening=config['actual_max_opening_m'],cancel=arm.cancel_check)
    closure=pick.check_closure_geometry(q,g,config,arm.cancel_check)
    start=pick.model_pose(q,guard.CAL['robot_model']);end=start.copy();end[2,3]+=config['lift_m']
    qlift=pick.solve_ik(end,q,guard.CAL)
    attached=np.linalg.inv(start)@pick.object_transform(g)
    robot_collision(segment(q,qlift),g,opening=2*g['radius_m'],attached=attached,cancel=arm.cancel_check)
    report={'source':str(source.resolve()),'actual_grasp_deg':q.tolist(),'lift_deg':qlift.tolist(),
            'vision':evidence,'closure_geometry':closure,'gripper':grip,
            'policy':'当前位置独立通过夹持和提起检查；不重放剩余接近路径',
            'motion_commanded':False}
    write_json(arm.run/'resume_plan.json',report)
    write_json(arm.run/'geometry.json',g)
    arm.event('resume_ready','当前姿态、目标、空夹爪、双指夹持和提起路径复核通过')
    return before,q,g


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    require_desktop_closed();check_calibration()
    config=pick.load_config(pick.CONFIG)
    # Reject an ineligible run before opening any hardware.
    resume_source(args.source)
    stop,run=context('resume_grasp');camera=pick.CameraSource()
    arm=Controller(camera,stop,run,5)
    try:
        camera.start();deadline=time.monotonic()+15
        while True:
            arm.cancel_check()
            try:camera.health();break
            except RuntimeError:
                if getattr(camera,'failed',False) or time.monotonic()>deadline:raise RuntimeError(camera.error)
                arm.wait(.1)
        with arm.connection():
            try:
                before,q,g=prepare_resume(arm,args.source,config)
                if not args.execute:
                    print('续接预览通过；未闭爪或移动。',flush=True);return
                arm.cancel_check()
                pick.execute_grasp(arm,before,q,g,config)
            except Exception as error:
                fail(arm,error)
                if isinstance(error,StopRequested):return
                raise
    finally:
        camera.quit.set()
        if camera.thread:camera.thread.join(3)


if __name__=='__main__':main()
