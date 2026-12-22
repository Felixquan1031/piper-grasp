"""Bounded non-contact segments of the reviewed can approach, with vision checks."""
from piper_gripper import sdk as jaw_sdk
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from piper_sdk import C_PiperInterface_V2

from guarded_can_approach import ROOT, CAL, frame, vision_check
from plan_bottle_approach import Scene
from eye_in_hand_toolkit.jog_control import read_state, check_state, check_targets

OUT=ROOT/'results/grasp_factory8_20260911'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--segments',type=int,default=4)
    p.add_argument('--near',action='store_true')
    a=p.parse_args()
    if not 1<=a.segments<=4:raise ValueError('Maximum four segments per invocation')
    plan=json.loads((OUT/'plan.json').read_text())
    if plan['status']!='planned':raise ValueError('Plan did not pass nominal checks')
    if plan.get('calibration_sha256') and hashlib.sha256((ROOT/'results/eye_in_hand.yaml').read_bytes()).hexdigest()!=plan['calibration_sha256']:
        raise ValueError('Calibration changed after planning')
    with np.load(OUT/plan.get('reference_npz','baseline.npz')) as f:reference={k:f[k].copy() for k in f.files}
    scene=Scene(CAL,plan['cylinder_including_fit_uncertainty_xyr'],opening=plan['opening_model_m'],can_center_z=plan.get('can_center_z',.075))
    progress_path=OUT/'progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else {'index':-1}
    lock=(ROOT/'.piper-ui.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    robot=C_PiperInterface_V2('can0',judge_flag=False);robot.ConnectPort(piper_init=False)
    def emit(event):
        event={'time':time.time(),**event}
        with (OUT/'motion.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        if event.get('event') != 'joint_command':
            shown={k:v for k,v in event.items() if k!='vision'}
            if 'vision' in event:
                shown['vision_median_mm']=event['vision']['median_error_mm']
                shown['matched_points']=event['vision']['matched_points']
            print(json.dumps(shown),flush=True)
    def state():
        if (OUT/'STOP').exists():raise RuntimeError('STOP file')
        s=read_state(robot);check_state(s);check_targets(s['joints_mdeg'])
        if s['move_mode']!=1:raise RuntimeError('Not MOVE J')
        f=frame()
        if len(f.get('distortion',[]))!=8:raise RuntimeError('Expected full factory camera model')
        jaw_sdk.check_empty_scene(robot)
        return s
    def visual(s):
        f=frame();q=np.array(s['joints_mdeg'])/1000
        r=vision_check(reference,f,q,roi=plan.get('reference_roi',(345,275,410,415)))
        limit=2.5 if a.near else 5.
        if r['median_error_mm']>limit or r['p90_error_mm']>8:
            raise RuntimeError('Static can consistency failed: '+json.dumps(r))
        return f,r
    try:
        time.sleep(1.2)
        for _ in range(a.segments):
            if progress['index']>=len(plan['rows'])-1:
                emit({'status':'approach_complete_no_grip'});break
            s=state();q=np.array(s['joints_mdeg'])/1000
            expected=np.array(plan['source_observation']['joint_deg'] if progress['index']<0 else plan['rows'][progress['index']]['joint_deg'])
            if np.max(abs(q-expected))>.4:raise RuntimeError('Robot moved independently of this plan')
            _,before=visual(s)
            step_limit=.7 if a.near else 2.
            index=progress['index']+1
            for next_index in range(index+1,len(plan['rows'])):
                v=np.array(plan['rows'][next_index]['joint_deg'])
                if np.max(abs(v-q))>step_limit:break
                index=next_index
            target=np.array(plan['rows'][index]['joint_deg'])
            if np.max(abs(target-q))>step_limit+.3:raise RuntimeError('Step bound exceeded')
            path=np.linspace(q,target,max(2,int(np.ceil(np.max(abs(target-q))/.25))+1))
            checks=[scene.check(w) for w in path]
            if any(c['problems'] for c in checks):raise RuntimeError('Collision check failed for measured starting pose')
            clearance=min(min(c['camera_can_clearance_m'],c['closest_arm_can_m']) for c in checks)
            if not a.near and clearance<.05:
                emit({'status':'paused_before_close_approach','index':progress['index'],'next_index':index,'nominal_clearance_m':clearance});break
            emit({'status':'segment_start','from_index':progress['index'],'to_index':index,'target_deg':target.tolist(),'nominal_clearance_m':clearance,'vision':before})
            for w in path[1:]:
                state();command=np.rint(w*1000).astype(int).tolist()
                robot.MotionCtrl_2(1,1,1,0);robot.JointCtrl(*command)
                emit({'event':'joint_command','target_mdeg':command})
                end=time.monotonic()+4;stable=[]
                while time.monotonic()<end:
                    s=state();m=np.array(s['joints_mdeg']);stable.append(m);stable=stable[-6:]
                    if np.max(abs(m-command))>900:raise RuntimeError('Joint tracking deviation')
                    if len(stable)==6 and np.max(abs(m-command))<250 and np.max(np.ptp(stable,axis=0))<80:break
                    time.sleep(.05)
                else:raise RuntimeError('Joint settling timeout')
            time.sleep(.6)
            s=state();f,after=visual(s)
            q=np.array(s['joints_mdeg'])/1000
            np.savez_compressed(OUT/f'approach_{index:03d}.npz',**f,joint_deg=q)
            cv2.imwrite(str(OUT/'latest_approach.png'),f['color'])
            progress={'index':index,'state':s,'vision':after,'time':time.time()}
            progress_path.write_text(json.dumps(progress,indent=2))
            emit({'status':'segment_verified','index':index,'feedback_deg':q.tolist(),'vision':after})
    except Exception as e:
        (OUT/'STOP').write_text(str(e)+'\n')
        s=read_state(robot)
        (OUT/'stopped_state.json').write_text(json.dumps(s,indent=2))
        f=frame();cv2.imwrite(str(OUT/'stopped.png'),f['color'])
        emit({'status':'stopped','reason':str(e),'state':s})
    finally:
        robot.DisconnectPort();lock.close()


if __name__=='__main__':main()
