"""Small low-effort closing stage at an independently checked grasp pose.

Does not move arm joints, write zero points, or lift an object. Contact is
reported as a candidate, never as proof of a successful grasp.
"""
from piper_gripper import diagnostics, sdk as jaw_sdk
import argparse
import fcntl
import json
import time
import cv2
import numpy as np
from piper_sdk import C_PiperInterface_V2
from guarded_can_approach import ROOT,CAL,frame,vision_check
from observe_can_servo import capture,observe,apply_cap_mask
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import read_state,check_state

OUT=ROOT/'results/grasp_paper_20260911'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--close-mm',type=int,default=2);p.add_argument('--step-mm',type=float,choices=(.5,1.),default=1.);a=p.parse_args()
    if not 1<=a.close_mm<=6:raise ValueError('Closing stage must be 1..6 mm')
    lock=(ROOT/'.piper-ui.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r=C_PiperInterface_V2('can0',judge_flag=False);r.ConnectPort(piper_init=False)
    def emit(e):
        e={'time':time.time(),**e}
        with (OUT/'closing_events.jsonl').open('a') as f:f.write(json.dumps(e)+'\n')
        print(json.dumps(e),flush=True)
    def state():
        if (OUT/'GRIP_STOP').exists() or (OUT/'servo/STOP').exists():raise RuntimeError('STOP is active')
        s=read_state(r);check_state(s);frame()
        if max(abs(np.array(s['joints_mdeg'])-initial['joints_mdeg']))>250:raise RuntimeError('Arm moved during gripper-only stage')
        return s
    def grip():
        return jaw_sdk.feedback(r)
    progress={'touched':False}
    try:
        time.sleep(1.2);initial=read_state(r);check_state(initial);state();q=np.array(initial['joints_mdeg'])/1000
        pr=json.loads((OUT/'servo/progress.json').read_text());seed=pr['geometry']
        if max(abs(q-np.array(seed['joint_deg'])))>.25:raise RuntimeError('Pose changed since approach')
        before=capture();before['joint_deg']=q;g0=grip()
        geometry=observe(before,q,seed)
        apply_cap_mask(before,q,geometry)
        h=model_pose(q,CAL['robot_model']);tcp=np.array(geometry['tcp_reference_m']);position=h[:3,3]+h[:3,:3]@tcp
        goal=np.array(geometry['top_center_m'])-.00735*np.array(geometry['axis'])
        alignment=float(np.linalg.norm(position-goal)*1000)
        if alignment>3:raise RuntimeError(f'Not aligned for closing: {alignment:.2f} mm')
        diagnostics.close_step(r, a, emit, state, grip, g0, alignment, capture, vision_check,
                               before, q, geometry, OUT, cv2, progress)
    except Exception as e:
        if progress['touched']:
            try:
                diagnostics.hold_probe(r)
            except Exception:pass
        (OUT/'GRIP_STOP').write_text(str(e)+'\n');emit({'event':'stopped','reason':str(e),'arm_motion_sent':False})
    finally:r.DisconnectPort();lock.close()


if __name__=='__main__':main()
