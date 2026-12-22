#!/usr/bin/env python3
"""Resume a stopped lift, add verified clearance when needed, then carry/release."""
import argparse
import json
import time
from pathlib import Path

import common
import cv2
import gbag
import gbag_table_return as tabletop
import numpy as np
from gbag_geometry_worker import GeometryWorker
from multiclass_client import VisionClient


OPEN_LOOP_LIFT_FAILURE='夹持点抬升位移未达到目标，未执行转角'


def load_frame(path):
    with np.load(path,allow_pickle=False) as z:return {key:z[key].copy() for key in z.files}


def load_network(directory):
    network=json.loads((directory/'network.json').read_text())
    network['masks_path']=str((directory/'masks.npz').resolve())
    return network


def saved_bag_mask(directory,frame,geometry):
    network=load_network(directory)
    bag,mask=gbag.lift_body_mask(network,frame,geometry,np.zeros(3))
    return bag,mask


def verify_incremental_relift(network,fresh,reference,reference_mask,geometry,c,
                              displacement,initial_evidence):
    return gbag.verify_incremental_lift_candidates(network,fresh,reference,reference_mask,
        geometry,c,displacement,initial_evidence)


def saved_lift_evidence(source,resume,c,geometry):
    before=load_frame(resume/'before_lift.npz');lifted=load_frame(resume/'lifted.npz')
    network=json.loads((resume/'before_lift_network/network.json').read_text())
    network['masks_path']=str((resume/'before_lift_network/masks.npz').resolve())
    with np.load(network['masks_path'],allow_pickle=False) as z:
        bags=[o for o in network['objects'] if o['category']=='takeout_bag']
        if len(bags)!=1:raise RuntimeError('抬升前基准袋体不唯一')
        bag=bags[0];reference_mask=z[bag['mask_key']].astype(bool)
        for part in bag.get('parts',[]):
            reference_mask &= ~cv2.dilate(z[part['mask_key']].astype(np.uint8),
                np.ones((5,5),np.uint8)).astype(bool)
    lifted_network=json.loads((resume/'lift_network/network.json').read_text())
    lifted_network['masks_path']=str((resume/'lift_network/masks.npz').resolve())
    start=gbag.model_pose(before['joint_deg'],gbag.guard.CAL['robot_model'])
    finish=gbag.model_pose(lifted['joint_deg'],gbag.guard.CAL['robot_model'])
    displacement=finish[:3,3]-start[:3,3]
    try:
        _,_,evidence=gbag.verify_lift_candidates(lifted_network,lifted,before,
            reference_mask,geometry,c,displacement,bag.get('frame_complete',True))
    except RuntimeError as error:
        evidence=gbag.recover_insufficient_clearance(error,geometry,c,displacement)
    return before,lifted,evidence,reference_mask


def saved_open_loop_lift_evidence(resume,c,plan,geometry):
    """Re-evaluate a completed final lift with the configured vertical tolerance."""
    failure=json.loads((resume/'ERROR.json').read_text())
    if failure.get('error')!=OPEN_LOOP_LIFT_FAILURE:
        raise RuntimeError('抬升续接来源不是夹持点到位容差中断')
    hold=json.loads((resume/'stop_hold.json').read_text())
    if hold.get('arm_hold_sent') is not True or hold.get('gripper_hold_sent') is not True:
        raise RuntimeError('来源停止时没有确认关节与夹爪保持')
    contact=json.loads((resume/'contact.json').read_text())
    if contact.get('status')!='direct_close_settled':
        raise RuntimeError('来源任务没有完成稳定闭爪')
    before=load_frame(resume/'resume_before.npz')
    lifted=load_frame(resume/'error_frame.npz')
    motions=[]
    with (resume/'joint_motion.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            if 'target_mdeg' in row and 'actual_mdeg' in row:motions.append(row)
    if not motions:raise RuntimeError('来源记录缺少最终抬升到位反馈')
    arrival=motions[-1];state=arrival.get('state',{})
    motors=state.get('motors',[])
    if (state.get('error_code')!=0 or len(motors)!=6
            or any(not row.get('enabled') or row.get('fault') for row in motors)):
        raise RuntimeError('来源最终抬升反馈包含驱动故障')
    lifted['joint_deg']=np.asarray(arrival['actual_mdeg'],float)/1000
    targets=[np.asarray(row,float) for row in plan.get('lift_deg',[])]
    commanded=np.asarray(arrival['target_mdeg'],float)/1000
    if (not targets or np.max(abs(commanded-targets[-1]))>.001
            or np.max(abs(np.asarray(lifted['joint_deg'],float)-targets[-1]))>.3):
        raise RuntimeError('来源记录没有到达已规划的最终抬升位')
    start=gbag.model_pose(before['joint_deg'],gbag.guard.CAL['robot_model'])
    finish=gbag.model_pose(lifted['joint_deg'],gbag.guard.CAL['robot_model'])
    evidence=gbag.open_loop_lift_evidence(start,finish,plan,c)
    saved=json.loads((resume/'lift_check_failure.json').read_text())
    if (saved.get('status')!='open_loop_lift_motion_rejected'
            or abs(saved.get('vertical_error_m',float('inf'))
                   -evidence['vertical_error_m'])>1e-6):
        raise RuntimeError('来源抬升失败证据与关节重算不一致')
    evidence.update(resumed_from_tolerance_stop=True,
        source_vertical_tolerance_m=saved.get('vertical_tolerance_m',saved.get('tolerance_m')))
    grasp=start
    geometry={**geometry,'grasp_j1_deg':float(before['joint_deg'][0])}
    scene=gbag.BagScene(geometry,c,grasp).swept(release_sliding_contact=True)
    previous=np.asarray(lifted['joint_deg'],float)
    for target in [*plan['transfer_waypoints_deg'],plan['place_deg'],
                   *plan['release_tilt']['waypoints_deg']]:
        scene.path(previous,target,0.,lambda:None,attached=True,contact=True)
        previous=np.asarray(target,float)
    return before,lifted,evidence,None,grasp,None,geometry


def load_and_check(source,resume,c):
    claim=json.loads((source/'resume_after_close_claim.json').read_text())
    if Path(claim['run']).resolve()!=resume.resolve():
        raise RuntimeError('抬升记录与闭爪续接来源不一致')
    if (resume/'result.json').exists():raise RuntimeError('抬升续接已经完成')
    plan=json.loads((source/'plan.json').read_text())
    geometry=json.loads((source/'geometry.json').read_text())
    try:failure=json.loads((resume/'ERROR.json').read_text())
    except (OSError,ValueError):failure={}
    if failure.get('error')==OPEN_LOOP_LIFT_FAILURE:
        before,lifted,evidence,reference_mask,grasp,relift,geometry=(
            saved_open_loop_lift_evidence(resume,c,plan,geometry))
        return plan,geometry,before,lifted,evidence,reference_mask,grasp,relift
    before,lifted,evidence,reference_mask=saved_lift_evidence(source,resume,c,geometry)
    grasp=gbag.model_pose(before['joint_deg'],gbag.guard.CAL['robot_model'])
    geometry={**geometry,'grasp_j1_deg':float(before['joint_deg'][0])}
    scene=gbag.BagScene(geometry,c,grasp).swept(release_sliding_contact=True)
    previous=np.asarray(lifted['joint_deg'],float)
    relift=None
    if evidence.get('additional_lift_required'):
        saved_lift=float(plan.get('lift_m',0.))
        if c['lift_m']<saved_lift+.005:
            raise RuntimeError('新的总抬升高度未比来源计划增加至少 5 mm')
        target_pose=grasp.copy();target_pose[2,3]+=c['lift_m']
        target=gbag.solve_ik(target_pose,previous,gbag.guard.CAL)
        bounds=np.asarray(gbag.LIMITS_MDEG,float)/1000
        if np.any(target<bounds[:,0]+.5) or np.any(target>bounds[:,1]-.5):
            raise RuntimeError('额外抬升目标距离关节限位不足 0.5°')
        gbag.require_approach_joint_envelope(
            [plan['pregrasp_deg'],plan['grasp_deg'],target],c)
        scene.path(previous,target,0.,lambda:None,attached=True,contact=True)
        relift={'target_deg':target.tolist(),'total_lift_m':c['lift_m'],
            'source_lift_m':saved_lift,'minimum_added_lift_m':.005}
        previous=target
    for target in [*plan['transfer_waypoints_deg'],plan['place_deg'],
                   *plan['release_tilt']['waypoints_deg']]:
        scene.path(previous,target,0.,lambda:None,attached=True,contact=True)
        previous=np.asarray(target,float)
    return plan,geometry,before,lifted,evidence,reference_mask,grasp,relift


def load_after_relift(source,resume,relift_run,c):
    plan,geometry,before,lifted,initial,reference_mask,grasp,relift=load_and_check(
        source,resume,c)
    if relift is None:raise RuntimeError('来源抬升不需要额外抬升，不能使用二次续接')
    claim=json.loads((resume/'carry_resume_claim.json').read_text())
    if Path(claim['run']).resolve()!=relift_run.resolve():
        raise RuntimeError('额外抬升记录与一次性续接声明不一致')
    if (relift_run/'result.json').exists() or (relift_run/'transfer_waypoint.json').exists():
        raise RuntimeError('额外抬升任务已经进入转运或完成，禁止重放')
    failure=json.loads((relift_run/'ERROR.json').read_text())
    if failure.get('error')!='抬升复核没有唯一同袋随动候选（0 个通过，1 个淘汰），未允许转运':
        raise RuntimeError('额外抬升任务不是可续接的视觉复核中断')
    relifted=load_frame(relift_run/'relifted.npz')
    if np.max(abs(np.asarray(relifted['joint_deg'],float)-relift['target_deg']))>.3:
        raise RuntimeError('额外抬升记录没有到达已检查的 35 mm 目标')
    _,lifted_mask=saved_bag_mask(resume/'lift_network',lifted,geometry)
    network=load_network(relift_run/'relift_network')
    start=gbag.model_pose(lifted['joint_deg'],gbag.guard.CAL['robot_model'])
    finish=gbag.model_pose(relifted['joint_deg'],gbag.guard.CAL['robot_model'])
    _,_,evidence=verify_incremental_relift(network,relifted,lifted,lifted_mask,geometry,c,
        finish[:3,3]-start[:3,3],initial)
    evidence['relift_plan']=relift
    scene=gbag.BagScene(geometry,c,grasp).swept(release_sliding_contact=True)
    previous=np.asarray(relifted['joint_deg'],float)
    for target in [*plan['transfer_waypoints_deg'],plan['place_deg'],
                   *plan['release_tilt']['waypoints_deg']]:
        scene.path(previous,target,0.,lambda:None,attached=True,contact=True)
        previous=np.asarray(target,float)
    return plan,geometry,before,relifted,evidence,reference_mask,grasp,None


from piper_gripper.bag_resume import stable_grip


def run(arm,worker,client,c,source,resume,plan,geometry,before,lifted,evidence,
        reference_mask,grasp,relift,claim_path,result_context,execute):
    frame,q=arm.capture();common.save_frame(arm.run,'carry_resume_before',frame)
    expected=np.asarray(lifted['joint_deg'],float)
    if np.max(abs(q-expected))>.3:raise RuntimeError('当前已离开已验证抬升终点')
    try:reference=json.loads((resume/'contact.json').read_text())['opening_feedback_mm']
    except (OSError,KeyError,ValueError):
        reference=json.loads((resume/'resume_contact.json').read_text())['opening_feedback_mm']
    width,rows=stable_grip(arm,expected,reference,c)
    common.write_json(arm.run/('lift_check_initial.json' if relift else 'lift_check.json'),evidence)
    common.write_json(arm.run/'carry_resume_contact.json',{'samples':rows,
        'opening_feedback_mm':width,'motion_commanded':False})
    if not execute:return {'status':'relift_resume_ready' if relift else 'carry_resume_ready',
        'relift':relift,'motion_commanded':False}
    with claim_path.open('x') as file:
        json.dump({'run':str(arm.run.resolve()),'time':time.time()},file)
    scene=worker.scene(geometry,c,grasp);carry=scene.swept(release_sliding_contact=True)
    if relift:
        arm.speed=20;arm.event('relifting',
            f'同袋随动已验证但净空不足；继续抬升至总高度 {relift["total_lift_m"]*1000:.0f} mm')
        gbag.move_checked(arm,carry,relift['target_deg'],0.,width,True,True)
        frame,q=arm.capture();common.save_frame(arm.run,'relifted',frame)
        def monitor():arm.state(holding=width)
        network=client.analyze(arm.run/'relifted.npz',arm.run/'relift_network',monitor)
        _,lifted_mask=saved_bag_mask(resume/'lift_network',lifted,geometry)
        first=gbag.model_pose(lifted['joint_deg'],gbag.guard.CAL['robot_model'])
        try:
            _,_,evidence=verify_incremental_relift(network,frame,lifted,lifted_mask,
                geometry,c,gbag.model_pose(q,gbag.guard.CAL['robot_model'])[:3,3]-first[:3,3],
                evidence)
        except RuntimeError as error:
            if hasattr(error,'vision_evidence'):
                common.write_json(arm.run/'lift_check_failure.json',error.vision_evidence)
            raise
        evidence['relift_plan']=relift
        common.write_json(arm.run/'lift_check.json',evidence)
    message=('夹持点开环抬升到位；从最终抬升位继续安全转运'
             if evidence.get('visual_lift_verification') is False
             else '自动视觉抬升验证通过；从抬升终点继续安全转运')
    arm.speed=20;arm.event('resuming_carry',message)
    for target in [*plan['transfer_waypoints_deg'],plan['place_deg']]:
        gbag.move_checked(arm,carry,target,0.,width,True,True)
    actual=np.asarray(arm.state(holding=width)['joints_mdeg'])/1000
    if np.max(abs(actual-plan['place_deg']))>.3:raise RuntimeError('提袋位未到位，未进入桌面放回')
    common.write_json(arm.run/'transfer_waypoint.json',{'target_deg':plan['place_deg'],
        'actual_deg':actual.tolist(),'transfer_waypoints_deg':plan['transfer_waypoints_deg']})
    result=tabletop.finish(arm,geometry,c,plan,width,scene,grasp)
    result.update(source_run=str(source),lift_resume_run=str(resume),lift=evidence,
                  **result_context)
    common.write_json(arm.run/'result.json',result);return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--lift-run',type=Path,required=True)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args(argv)
    source,resume=args.source_run.resolve(),args.lift_run.resolve()
    c=gbag.load_config(gbag.CONFIG.with_name('gbag3_config.json'))
    first_claim=resume/'carry_resume_claim.json'
    result_context={}
    if first_claim.exists():
        relift_run=Path(json.loads(first_claim.read_text())['run']).resolve()
        claim_path=relift_run/'carry_after_relift_claim.json'
        if claim_path.exists():raise RuntimeError('该额外抬升任务已经续接或曾开始续接，禁止重放')
        plan,geometry,before,lifted,evidence,reference_mask,grasp,relift=load_after_relift(
            source,resume,relift_run,c)
        result_context={'relift_run':str(relift_run)}
    else:
        claim_path=first_claim
        plan,geometry,before,lifted,evidence,reference_mask,grasp,relift=load_and_check(
            source,resume,c)
    common.require_desktop_closed();common.check_calibration()
    stop,run_dir=common.context('gbag3_resume_after_lift')
    camera=gbag.CameraSource();client=VisionClient();worker=None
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
                result=run(arm,worker,client,c,source,resume,plan,geometry,before,lifted,
                    evidence,reference_mask,grasp,relift,claim_path,result_context,args.execute)
                print(json.dumps(result,ensure_ascii=False),flush=True)
            except Exception as error:common.fail(arm,error);raise
    finally:
        if worker is not None:worker.close()
        client.close()
        camera.quit.set()
        if camera.thread:camera.thread.join(timeout=12)
    return result


if __name__=='__main__':main()
