#!/usr/bin/env python3
"""Warm resident inference/planning using saved RGB-D data; no hardware access."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'examples/piper_samples')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-run',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'examples/piper_samples/config.json')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    import bottle_pick as pick
    from grasp_ipc import write_json
    from graspgenx_bridge import generate_candidates
    from multiclass_client import VisionClient
    from curobo_bridge import CuroboClient,GpuGeometryBackend
    source=args.replay_run.resolve()
    target=args.output or ROOT/'results/worker_warmup'/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
    target.mkdir(parents=True,exist_ok=False)
    with np.load(source/'observed.npz',allow_pickle=False) as data:
        frame={k:data[k].copy() for k in data.files}
    geometry=json.loads((source/'geometry.json').read_text())
    config=pick.load_config(args.config)
    started=time.monotonic()
    vision=VisionClient(persistent=True)
    network=vision.analyze_bottle(source/'observed.npz',target/'network')
    vision_seconds=time.monotonic()-started
    bottles=[row for row in network['objects'] if row['category']=='bottle']
    if len(bottles)!=1:raise ValueError('预热存档中需有一个可识别的瓶子')
    with np.load(network['masks_path'],allow_pickle=False) as masks:
        frame['bottle_target_mask']=masks[bottles[0]['mask_key']].copy()
    candidates,generation=generate_candidates(frame,config,target,geometry=geometry,
                                              defer_topk=True,persistent=True)
    planner=CuroboClient(target,persistent=True)
    planning_started=time.monotonic()
    reachability=planner.filter(frame['joint_deg'],geometry,config,candidates[:40],
                              pick.guard.CAL,lambda:None,time.monotonic()+120.)
    geometry_started=time.monotonic()
    gpu_geometry=GpuGeometryBackend(planner,pick.guard.CAL,config,mesh_collision=True)
    observation=pick.configured_observation(config)
    observation_warmup=None
    if observation is not None:
        observation_warmup=gpu_geometry.observation_path(pick.segment(np.zeros(6),observation),config['actual_max_opening_m'])
    if (source/'plan.json').exists():
        saved_plan=json.loads((source/'plan.json').read_text())
        lift=gpu_geometry.lift_ik(saved_plan['grasp_deg'],geometry)
        gpu_geometry.kinematics([saved_plan['grasp_deg'],lift['lift_deg']],geometry,
                               2*geometry['radius_m'],attached=lift['T_flange_object'])
        gpu_geometry.closure(saved_plan['grasp_deg'],geometry,pick.MAX_DIAMETER_COMPRESSION_FEEDBACK_MM)
    else:gpu_geometry.kinematics([frame['joint_deg']],geometry,config['actual_max_opening_m'])
    geometry_seconds=time.monotonic()-geometry_started
    planner.close();vision.close()
    report={'source':str(source),'motion_commanded':False,'vision_seconds':vision_seconds,
        'vision_device':network.get('device'),'vision_worker_reused':network.get('worker_reused'),
        'generation_seconds':generation['total_seconds'],
        'generator_worker_reused':generation.get('worker_reused'),
        'planning_seconds':time.monotonic()-planning_started,
        'planner_initialization_seconds':reachability['initialization_seconds'],
        'gpu_geometry_warmup_seconds':geometry_seconds,
        'observation_path_gpu_seconds':None if observation_warmup is None else observation_warmup['geometry_seconds'],
        'observation_path_backend':None if observation_warmup is None else observation_warmup['backend'],
        'total_seconds':time.monotonic()-started,
        'vision_worker':network.get('worker'),'generator_worker':generation.get('worker'),
        'planner_worker':reachability.get('worker')}
    write_json(target/'warmup.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    print('服务已保留；后续抓取命令会复用模型。记录：',target/'warmup.json')


if __name__=='__main__':main()
