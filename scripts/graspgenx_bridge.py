"""Optional GraspGenX proposals for the existing bottle planner and executor.

No camera/CAN connections or motion commands are made by this module.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_LAB=Path.home()/'piper-graspgenx-lab'


class NoGraspCandidates(RuntimeError):
    """Inference succeeded but this target has no accepted grasp proposals."""


def model_to_flange(grasp, gripper_offset_m=(0.,.0027,0.)):
    """Map the upstream piper_hand root into the installed PiPER flange.

    Upstream world_joint rotates the gripper by +90 deg around Z so its
    closing axis is X; the local flange uses Y. Its 65-mm palm translation
    plus 70.8-mm finger joint equals the local 135.8-mm joint origin, so no
    additional Z/TCP shift is needed. The local 2.7-mm finger offset is
    compensated in flange coordinates, as in the existing collision model.
    """
    rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    offset=np.eye(4)
    offset[:3,:3]=rotation
    offset[:3,3]=-rotation@np.asarray(gripper_offset_m,float)
    return np.asarray(grasp,float)@offset


def candidates_from_predictions(grasps,scores,branches,config,*,symmetric=True):
    """Preserve model poses/scores and expose the two equivalent jaw rolls."""
    result=[]
    symmetry=np.diag([-1.,-1.,1.,1.])
    finger_offset=[0.,float(config['tcp_m'][1]),0.]
    for index in np.argsort(-np.asarray(scores),kind='stable'):
        model_pose=np.asarray(grasps[index],float)
        for flipped in (False,True) if symmetric else (False,):
            pose=model_to_flange(model_pose@symmetry if flipped else model_pose,finger_offset)
            approach=pose[:3,2]
            result.append({
                'T_base_flange':pose,
                'pitch_deg':float(np.degrees(np.arctan2(-approach[2],np.linalg.norm(approach[:2])))),
                'yaw_deg':float(np.degrees(np.arctan2(approach[1],approach[0]))),
                'opening_m':float(config['actual_max_opening_m']),
                'proposal':{'generator':'graspgenx','branch':str(branches[index]),
                            'score':float(scores[index]),'model_index':int(index),
                            'symmetric_roll':flipped},
            })
    return result


def generate_candidates(frame,config,run,*,lab=DEFAULT_LAB,planner='graspmoe',
                        num_grasps=200,topk=50,threshold=.7,cancel=lambda:None,
                        geometry=None,defer_topk=False,persistent=True):
    """Run pretrained inference in the lab venv; keep the existing runtime intact."""
    if num_grasps<1:raise ValueError('GraspGenX 采样数量必须为正整数')
    from multiclass_grasp import masked_cloud
    import guarded_can_approach as guard

    mask=frame.get('bottle_target_mask',frame.get('can_mask'))
    if mask is None:raise ValueError('GraspGenX 输入缺少本次识别的瓶子掩膜')
    points,_,_=masked_cloud(frame,np.asarray(mask,bool),guard.camera(frame['joint_deg']))
    if len(points)==0:raise ValueError('GraspGenX 输入点云为空')
    lab=Path(lab).expanduser().resolve();run=Path(run).resolve()
    folder=run/'graspgenx';folder.mkdir(parents=True,exist_ok=True)
    cloud_path=folder/'object_cloud.npz';output=folder/'predictions.npz'
    inputs={'points_base_m':points.astype(np.float32)}
    if geometry is not None:
        from bottle_planning import grasp_candidates
        # GraspMoE already scores geometric proposals alongside diffusion.
        # Supply the installed bottle policy as another explicitly named,
        # model-scored branch; this is not an unscored execution fallback.
        priors=grasp_candidates(geometry,guard.CAL,
            pitches=config.get('grasp_pitch_candidates_deg',[15,20,25,30]),
            align_to_object_axis=config.get('align_grasp_to_bottle_axis',False))
        offset=model_to_flange(np.eye(4),[0.,float(config['tcp_m'][1]),0.])
        inputs['prior_grasps_base']=np.asarray([
            row['T_base_flange']@np.linalg.inv(offset) for row in priors],np.float32).reshape(-1,4,4)
    np.savez_compressed(cloud_path,**inputs)
    command=[str(lab/'.venv/bin/python'),str(ROOT/'scripts/graspgenx_worker.py'),
             '--lab',str(lab),'--input',str(cloud_path),'--output',str(output),
             '--planner',planner,'--num-grasps',str(num_grasps),
             '--topk',str(topk),'--threshold',str(threshold)]
    if defer_topk:command.append('--defer-topk')
    started=time.monotonic();cancel()
    if persistent:
        from persistent_worker_client import PersistentJsonWorker
        worker=PersistentJsonWorker('graspgenx',
            [str(lab/'.venv/bin/python'),str(ROOT/'scripts/graspgenx_worker.py'),
             '--serve','--lab',str(lab)])
        response=worker.request({'input':str(cloud_path),'output':str(output),
            'planner':planner,'num_grasps':num_grasps,'topk':topk,
            'threshold':threshold,'defer_topk':defer_topk},timeout_s=180.,cancel=cancel)
        if not response.get('ok'):raise RuntimeError('GraspGenX 推理失败：'+response['error'])
        cancel()
    else:
        with (folder/'inference.log').open('w') as log:
            process=subprocess.Popen(command,cwd=lab,stdout=log,stderr=subprocess.STDOUT,
                                     env={**os.environ,'PYTHONUNBUFFERED':'1'})
            try:
                while process.poll() is None:
                    cancel();time.sleep(.1)
                cancel()
                if process.returncode:
                    raise RuntimeError(f'GraspGenX 推理失败，详见 {folder/"inference.log"}')
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=3)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
    with np.load(output,allow_pickle=False) as data:
        grasps=data['grasps_base'];scores=data['scores'];branches=data['branches']
        worker_report=json.loads(str(data['report_json']))
    # Upstream GraspMoE can return ties across both branches at the cutoff.
    if not defer_topk and topk>0 and len(scores)>topk:
        order=np.argsort(-scores,kind='stable')[:topk]
        grasps,scores,branches=grasps[order],scores[order],branches[order]
    descriptor=json.loads((lab/'grippers/gripper_descriptions/assets/x_grippers/piper_hand/config.json').read_text())
    candidates=candidates_from_predictions(grasps,scores,branches,config,
                                          symmetric=bool(descriptor.get('symmetric',False)))
    report={**worker_report,'generator':'graspgenx','lab':str(lab),
            'total_seconds':time.monotonic()-started,'model_grasp_count':len(grasps),
            'candidate_count':len(candidates),'branch_counts':{
                str(branch):int(np.sum(branches==branch)) for branch in np.unique(branches)},
            'score_threshold':threshold,'topk':topk,'native_candidate_fallback':False,
            'topk_stage':'after_gpu_reachability' if defer_topk else 'model_score',
            'predictions':str(output),
            'log':str(worker.log_path.with_suffix('.worker.log')) if persistent else str(folder/'inference.log'),
            'persistent_worker':persistent,'worker':response.get('_worker') if persistent else None}
    (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    if not candidates:raise NoGraspCandidates(f'GraspGenX 未返回抓取候选，详见 {folder/"report.json"}')
    return candidates,report


def main():
    """Replay a saved observation through inference and the current planner."""
    parser=argparse.ArgumentParser(description='离线重放 GraspGenX，不连接相机或 CAN')
    parser.add_argument('--replay-run',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--config',type=Path,default=ROOT/'examples/piper_samples/config.json')
    parser.add_argument('--lab',type=Path,default=DEFAULT_LAB)
    parser.add_argument('--planner',choices=['graspmoe','diffusion'],default='graspmoe')
    parser.add_argument('--num-grasps',type=int,default=200)
    parser.add_argument('--topk',type=int,default=50)
    parser.add_argument('--threshold',type=float,default=.7)
    parser.add_argument('--motion-planner',choices=['native','curobo'],default='curobo')
    parser.add_argument('--planning-timeout',type=float,default=120.)
    parser.add_argument('--persistent-workers',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--gpu-geometry',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--gpu-collision',action=argparse.BooleanOptionalAction,default=True)
    args=parser.parse_args()
    sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts'),str(ROOT/'src')]
    import bottle_pick as pick
    from grasp_ipc import write_json

    source=args.replay_run.resolve()
    target=(args.output or ROOT/'results/graspgenx_replay'/time.strftime('%Y%m%d_%H%M%S')).resolve()
    target.mkdir(parents=True,exist_ok=False)
    with np.load(source/'observed.npz',allow_pickle=False) as data:
        frame={key:data[key].copy() for key in data.files}
    geometry=json.loads((source/'geometry.json').read_text())
    network=json.loads((source/'network/network.json').read_text())
    selected=[row for row in network['objects'] if row['category']=='bottle']
    if len(selected)!=1:raise ValueError('重放需要一瓶的分割结果')
    with np.load(source/'network/masks.npz',allow_pickle=False) as masks:
        frame['bottle_target_mask']=masks[selected[0]['mask_key']].copy()
    import cv2
    frame['can_mask']=cv2.erode(frame['bottle_target_mask'].astype(np.uint8)*255,
                              np.ones((5,5),np.uint8))
    config=pick.load_config(args.config)
    candidates,report=generate_candidates(frame,config,target,lab=args.lab,
        planner=args.planner,num_grasps=args.num_grasps,topk=args.topk,threshold=args.threshold,
        geometry=geometry if args.motion_planner=='curobo' else None,
        defer_topk=args.motion_planner=='curobo',persistent=args.persistent_workers)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    try:
        if args.motion_planner=='curobo':
            from curobo_bridge import plan_pick_gpu
            plan=plan_pick_gpu(frame['joint_deg'],geometry,config,candidates,target,
                              timeout_s=args.planning_timeout,reference=frame,topk=args.topk,
                              persistent=args.persistent_workers,gpu_geometry=args.gpu_geometry,
                              gpu_collision=args.gpu_collision)
        else:
            plan=pick.plan_pick(frame['joint_deg'],geometry,config,reference=frame,
                timeout_s=args.planning_timeout,candidate_provider=lambda *a,**kw:candidates)
    except pick.PlanningFailure as error:
        write_json(target/'planning_failure.json',error.planning_report)
        raise
    plan['grasp_generator']=report;write_json(target/'plan.json',plan)
    print('离线规划完成：',target/'plan.json',flush=True)


if __name__=='__main__':main()
