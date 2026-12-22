#!/usr/bin/env python3
"""Preload the calibrated bottle planner without connecting to the robot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]

from bottle_pick import CONFIG,load_config
from curobo_bridge import CuroboClient
from grasp_engine import guard
from persistent_worker_client import PERSISTENT_ROOT,socket_request


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab',type=Path,required=True)
    parser.add_argument('--name',default='curobo_fast')
    parser.add_argument('--existing',action='store_true',
                        help='Wait for the already starting user service; do not launch another host')
    args=parser.parse_args()
    lab=args.lab.expanduser().resolve()
    payload={'action':'warmup','calibration':guard.CAL,'config':load_config(CONFIG)}
    if args.existing:
        socket=PERSISTENT_ROOT/f'{args.name}.sock'
        deadline=time.monotonic()+30
        while not socket.exists() or not socket.with_suffix('.json').exists():
            if time.monotonic()>=deadline:raise TimeoutError('cuRobo 服务未创建 socket')
            time.sleep(.05)
        info=json.loads(socket.with_suffix('.json').read_text())
        expected=[str(lab/'.venv/bin/python'),str(ROOT/'scripts/curobo_worker.py')]
        if info['command']!=expected:raise RuntimeError('cuRobo 服务使用其他环境')
        response=socket_request(socket,payload,timeout_s=90.)
        if not response['ok']:raise RuntimeError(response['error'])
        result=response['result']
    else:
        client=CuroboClient(ROOT/'runtime/grasp',lab,persistent=True)
        result=client.send(payload,lambda:None,time.monotonic()+120.)
    print(json.dumps({'initialization_seconds':result['initialization_seconds'],
                      'model_signature':result['model_signature']},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
