#!/usr/bin/env python3
"""GraspGenX inference only, executed in its existing separate environment."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


class GraspGenXRuntime:
    """Load the released generator/discriminator once and serve many calls."""

    def __init__(self, lab):
        lab=Path(lab).resolve()
        os.environ['GRASPGENX_CHECKPOINT_DIR']=str(lab/'models')
        os.environ['GRASPGENX_GRIPPER_CFG_DIR']=str(lab/'grippers')
        sys.path.insert(0,str(lab/'source'))
        import torch
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.samplers import run_planner_on_object
        from graspgenx.utils.checkpoint_io import load_model_cfg

        started=time.monotonic()
        cfg=load_model_cfg(str(lab/'models/release/gen'),str(lab/'models/release/dis'))
        self.sampler=GraspGenXSampler(
            cfg,'piper_hand',assets_dir=str(lab/'grippers/gripper_descriptions/assets'))
        self.torch=torch
        self.run_planner_on_object=run_planner_on_object
        self.model_load_seconds=time.monotonic()-started
        self.requests=0

    def infer(self, points, *, planner='graspmoe', num_grasps=200,topk=50,threshold=.7,
              prior_grasps=None,defer_topk=False):
        started=time.monotonic()
        torch=self.torch;sampler=self.sampler
        with torch.inference_mode():
            grasps,scores,tags,_=self.run_planner_on_object(
                points,sampler,planner=planner,num_grasps=num_grasps,
                grasp_threshold=threshold,topk_num_grasps=0 if defer_topk else topk,
                moe_obb_density='dense-topandside')
            prior_count=0;prior_kept=0
            if prior_grasps is not None and len(prior_grasps):
                from graspgenx.samplers.graspmoe import _score_grasps_with_discriminator
                from graspgenx.utils.point_cloud import point_cloud_outlier_removal
                filtered,_=point_cloud_outlier_removal(
                    torch.as_tensor(points,dtype=torch.float32),threshold=.014)
                filtered=filtered.cpu().numpy().astype(np.float32)
                center=filtered.mean(axis=0)
                centered=torch.from_numpy(filtered-center).to(
                    next(sampler.model.parameters()).device)
                prior_scores=_score_grasps_with_discriminator(
                    prior_grasps,centered,center,sampler)
                keep=prior_scores>=threshold if threshold>0 else np.ones(len(prior_scores),bool)
                prior_count=len(prior_scores);prior_kept=int(keep.sum())
                grasps=np.concatenate([np.asarray(grasps),prior_grasps[keep]])
                scores=np.concatenate([np.asarray(scores),prior_scores[keep]])
                tags=np.concatenate([np.asarray(tags),np.full(prior_kept,'bottle_prior')])
        first_request=self.requests==0
        self.requests+=1
        return np.asarray(grasps),np.asarray(scores),np.asarray(tags),{
            'model_load_seconds':self.model_load_seconds if first_request else 0.0,
            'inference_seconds':time.monotonic()-started,
            'planner':planner,'gripper':'piper_hand','point_count':len(points),
            'topk':topk,'score_threshold':threshold,
            'bottle_prior_scored':prior_count,'bottle_prior_above_threshold':prior_kept,
            'obb_density':'dense-topandside' if planner=='graspmoe' else None,
            'pose_frame':'base_from_graspgenx_gripper_root',
            'worker_reused':not first_request,
        }


def infer(points, lab, *, planner='graspmoe', num_grasps=200,topk=50,threshold=.7,
          prior_grasps=None,defer_topk=False,runtime=None):
    """Use the same inference implementation for isolated and resident calls."""
    runtime=GraspGenXRuntime(lab) if runtime is None else runtime
    return runtime.infer(points,planner=planner,num_grasps=num_grasps,topk=topk,
                         threshold=threshold,prior_grasps=prior_grasps,
                         defer_topk=defer_topk)


def serve(lab):
    """JSON-lines service used by the persistent local worker host."""
    with contextlib.redirect_stdout(sys.stderr):
        runtime=GraspGenXRuntime(lab)
    for line in sys.stdin:
        request=json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                with np.load(request['input'],allow_pickle=False) as data:
                    points=data['points_base_m']
                    prior=data['prior_grasps_base'] if 'prior_grasps_base' in data else None
                grasps,scores,tags,report=runtime.infer(
                    points,planner=request.get('planner','graspmoe'),
                    num_grasps=int(request.get('num_grasps',200)),
                    topk=int(request.get('topk',50)),
                    threshold=float(request.get('threshold',.7)),
                    prior_grasps=prior,defer_topk=bool(request.get('defer_topk',False)))
            np.savez_compressed(request['output'],grasps_base=grasps,scores=scores,
                                branches=tags,report_json=np.asarray(json.dumps(report)))
            print(json.dumps({'ok':True,'result':{**report,'grasp_count':len(grasps)}}),flush=True)
        except Exception as error:
            print(json.dumps({'ok':False,'error':str(error)}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab',type=Path,required=True)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--planner',choices=['graspmoe','diffusion'],default='graspmoe')
    parser.add_argument('--num-grasps',type=int,default=200)
    parser.add_argument('--topk',type=int,default=50)
    parser.add_argument('--threshold',type=float,default=.7)
    parser.add_argument('--defer-topk',action='store_true')
    parser.add_argument('--serve',action='store_true',help='keep the loaded model and serve JSON requests')
    args=parser.parse_args()
    if args.serve:
        serve(args.lab);return
    if args.input is None or args.output is None:parser.error('--input and --output are required outside --serve')
    if args.num_grasps<1:parser.error('--num-grasps must be positive')
    with np.load(args.input,allow_pickle=False) as data:
        points=data['points_base_m']
        prior_grasps=data['prior_grasps_base'] if 'prior_grasps_base' in data else None
    grasps,scores,tags,report=infer(points,args.lab,planner=args.planner,num_grasps=args.num_grasps,
                                  topk=args.topk,threshold=args.threshold,
                                  prior_grasps=prior_grasps,defer_topk=args.defer_topk)
    np.savez_compressed(args.output,grasps_base=grasps,scores=scores,branches=tags,
                        report_json=np.asarray(json.dumps(report)))
    print(json.dumps({**report,'grasp_count':len(grasps)}),flush=True)


if __name__=='__main__':main()
