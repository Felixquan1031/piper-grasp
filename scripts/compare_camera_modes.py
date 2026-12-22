"""Stationary camera-only A/B measurement; restores the original preset on exit."""
import json
from pathlib import Path
import time
import sys
import numpy as np
import pyorbbecsdk as ob

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from eye_in_hand_toolkit.hardware import OrbbecCamera
from grasp_camera import validate_frame
import guarded_can_approach as guard
from bottle_perception import cloud_from_frame,fit_table

out=ROOT/'results/commissioning_20260912/mode_comparison';out.mkdir(exist_ok=True)
ctx=ob.Context();device=ctx.query_devices().get_device_by_index(0)
original=device.get_depth_work_mode().name
print('original_mode',original,flush=True);results=[]
try:
    for mode in dict.fromkeys([original,'Close Range High Accuracy']):
        print('testing',mode,flush=True);device.set_depth_work_mode(mode)
        frames=[];counts=[]
        with OrbbecCamera(align_depth=True) as camera:
            metadata={'device':camera.device_info};start=time.monotonic()
            for i in range(36):
                f=camera.read();frame={'color':f.color_bgr,'depth':f.depth_m,'camera_matrix':f.camera_matrix,'distortion':f.distortion,'timestamp_s':np.array(f.timestamp_s),'joint_deg':np.zeros(6)}
                validate_frame(frame,metadata)
                if i<6:continue
                pc,uv=cloud_from_frame(frame,guard.camera(np.zeros(6)));table=fit_table(pc)
                near=(uv[:,1]<350)&(pc@np.array(table['normal'])+table['offset']>.025)&(np.linalg.norm(pc-guard.camera(np.zeros(6))[:3,3],axis=1)<.13)
                counts.append(int(near.sum()));frames=(frames+[frame])[-5:]
            aggregate=frames[-1].copy();aggregate['depth']=np.median([f['depth'] for f in frames],axis=0)
            np.savez_compressed(out/(mode.replace(' ','_')+'.npz'),**aggregate)
            results.append({'mode':mode,'near_points_per_frame':counts,'seconds':time.monotonic()-start,'valid_depth_fraction':float((aggregate['depth']>0).mean()),'device':camera.device_info})
        print(results[-1],flush=True)
finally:
    device.set_depth_work_mode(original)
    (out/'comparison.json').write_text(json.dumps({'original_mode':original,'restored_original':True,'results':results},ensure_ascii=False,indent=2)+'\n')
    print('restored',original,flush=True)
