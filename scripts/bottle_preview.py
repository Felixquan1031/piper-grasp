"""Offline/live-frame bottle analysis. This module never opens CAN or a camera."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from bottle_perception import BottleDetector,measure_scene
from bottle_planning import ROOT,plan_pick_place,load_location
from eye_in_hand_toolkit.joint_model import model_pose
from grasp_ipc import write_json


class BottlePreview:
    def __init__(self):self.detector=None

    def analyze(self,frame,output,click=None,location_name=None,planning=True,cancel=lambda:None):
        start=time.perf_counter()
        if self.detector is None:self.detector=BottleDetector()
        q=np.asarray(frame['joint_deg'],float)
        cal=yaml.safe_load((ROOT/'results/eye_in_hand.yaml').read_text())
        T=model_pose(q,cal['robot_model'])@np.array(cal['T_gripper_camera'])
        t=time.perf_counter();detections=self.detector.detect(frame['color']);detection_s=time.perf_counter()-t
        t=time.perf_counter();result=measure_scene(frame,T,detections,click);geometry_s=time.perf_counter()-t
        location=load_location(location_name) if location_name else None
        result['plans']=[]
        if planning:
            for i,g in enumerate(result['objects'][:3]):
                cancel()
                obstacles=[x for j,x in enumerate(result['objects']) if i!=j]
                result['plans'].append(plan_pick_place(q,g,cal,location,obstacles,cancel))
        result.update(mode='bottle_preview',executable=False,location=location_name,
                      timings_s={'detection':detection_s,'geometry':geometry_s,'total':time.perf_counter()-start})
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        image=frame['color'].copy()
        for i,g in enumerate(result['objects']):
            a,b,c,d=g['bbox'];cv2.rectangle(image,(a,b),(c,d),(50,200,90),2)
            cv2.putText(image,f'{i+1}: D={g["radius_m"]*2000:.1f}mm H={g["height_m"]*1000:.1f}mm',(a,max(18,b-8)),cv2.FONT_HERSHEY_SIMPLEX,.48,(20,90,20),2)
        for rejected in result['rejected']:
            a,b,c,d=rejected['bbox'];cv2.rectangle(image,(a,b),(c,d),(40,70,240),1)
        cv2.imwrite(str(output/'preview.png'),image)
        write_json(output/'preview.json',result)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--frame',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'results/bottle_preview');p.add_argument('--click',nargs=2,type=int)
    p.add_argument('--place');p.add_argument('--perception-only',action='store_true');a=p.parse_args()
    with np.load(a.frame,allow_pickle=False) as z:f={k:z[k].copy() for k in z.files}
    r=BottlePreview().analyze(f,a.output,a.click,a.place,not a.perception_only)
    print(json.dumps(r,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
