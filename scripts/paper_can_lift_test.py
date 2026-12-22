"""Five-millimetre lift verification after inspected low-effort contact.

Allows contact only at the two finger links. All other arm, camera, table and
self-collision checks remain active. Default is a read-only preparation.
"""
from piper_gripper import sdk as jaw_sdk
import argparse
import fcntl
import json
import time
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from piper_sdk import C_PiperInterface_V2
from guarded_can_approach import ROOT,CAL,frame,vision_check
from observe_can_servo import capture,observe,apply_cap_mask
from plan_bottle_approach import Scene
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import read_state,check_state,check_targets,LIMITS_MDEG

OUT=ROOT/'results/grasp_paper_20260911'


def background_flow(before,after):
    a=cv2.cvtColor(before,cv2.COLOR_BGR2GRAY);b=cv2.cvtColor(after,cv2.COLOR_BGR2GRAY)
    mask=np.zeros_like(a);mask[240:380,20:280]=255;mask[285:375,660:820]=255
    p=cv2.goodFeaturesToTrack(a,100,.01,7,mask=mask)
    if p is None or len(p)<10:raise RuntimeError('Insufficient stationary background features')
    q,status,error=cv2.calcOpticalFlowPyrLK(a,b,p,None)
    back,reverse,_=cv2.calcOpticalFlowPyrLK(b,a,q,None)
    good=status.ravel().astype(bool)&reverse.ravel().astype(bool)&(np.linalg.norm(back-p,axis=2).ravel()<.7)
    if good.sum()<8:raise RuntimeError('Background motion could not be verified')
    lengths=np.linalg.norm(q[good]-p[good],axis=2).ravel()
    return {'points':int(good.sum()),'median_flow_px':float(np.median(lengths))}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not (OUT/'contact_candidate.json').exists():raise RuntimeError('No inspected contact candidate')
    if (OUT/'lift_test.json').exists():raise RuntimeError('Lift test already attempted; review its result')
    lock=(ROOT/'.piper-ui.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    robot=C_PiperInterface_V2('can0',judge_flag=False);robot.ConnectPort(piper_init=False)
    report={'started':time.time(),'lift_height_m':.005,'joint_commands':[]}
    def state():
        if any((OUT/x).exists() for x in ['GRIP_STOP','LIFT_STOP','servo/STOP']):raise RuntimeError('STOP is active')
        s=read_state(robot);check_state(s);check_targets(s['joints_mdeg']);frame()
        jaw_sdk.check_lift(robot, initial_opening)
        return s
    try:
        time.sleep(1.2);initial_opening=jaw_sdk.feedback(robot)['opening_mm']
        initial=state();q=np.array(initial['joints_mdeg'])/1000;before=capture();before['joint_deg']=q
        seed=json.loads((OUT/'servo/progress.json').read_text())['geometry'];geometry=observe(before,q,seed)
        apply_cap_mask(before,q,geometry)
        g0=model_pose(q,CAL['robot_model']);tcp=np.array(geometry['tcp_reference_m']);pos=g0[:3,3]+g0[:3,:3]@tcp
        goal=pos+[0,0,.005];pitch=np.arcsin(-g0[2,2]);active=np.array([0,1,2,4])
        low=np.array([x for x,y in LIMITS_MDEG])/1000;high=np.array([y for x,y in LIMITS_MDEG])/1000
        def fun(v):
            z=q.copy();z[active]=v;g=model_pose(z,CAL['robot_model']);return np.r_[(g[:3,3]+g[:3,:3]@tcp-goal)*1000,(np.arcsin(-g[2,2])-pitch)*100]
        fit=least_squares(fun,q[active],bounds=(low[active],high[active]),max_nfev=150)
        if np.linalg.norm(fit.fun)>.1:raise RuntimeError('Lift IK did not converge')
        target=q.copy();target[active]=fit.x
        if max(abs(target-q))>2:raise RuntimeError('Lift exceeds bounded joint range')
        path=np.linspace(q,target,max(2,int(np.ceil(max(abs(target-q))/.15))+1))
        local_top=g0[:3,:3].T@(np.array(geometry['top_center_m'])-g0[:3,3]);local_axis=g0[:3,:3].T@geometry['axis']
        checks=[]
        for z in path:
            g=model_pose(z,CAL['robot_model']);angle=np.degrees(Rotation.from_matrix(g[:3,:3]@g0[:3,:3].T).magnitude())
            if angle>.15:raise RuntimeError('Lift would tilt the can')
            top=g[:3,3]+g[:3,:3]@local_top;axis=g[:3,:3]@local_axis;center=top-.072*axis
            scene=Scene(CAL,[*center[:2],geometry['radius_m']+.002],opening=2*geometry['radius_m'],can_center_z=center[2],can_axis=axis,gripper_offset_m=geometry['gripper_offset_m'])
            c=scene.check(z,allowed_can_contacts=('link7','link8'));checks.append(c)
            if c['problems']:raise RuntimeError('Lift collision check: '+json.dumps(c))
        report.update({'status':'prepared','initial':initial,'gripper_opening_mm':initial_opening,'target_deg':target.tolist(),'collision_checks':checks})
        (OUT/'lift_preparation.json').write_text(json.dumps(report,indent=2))
        print(json.dumps({'status':'prepared','target_deg':target.tolist(),'height_mm':5}),flush=True)
        if not a.execute:return
        for z in path[1:]:
            state();cmd=np.rint(z*1000).astype(int).tolist();robot.MotionCtrl_2(1,1,1,0);robot.JointCtrl(*cmd);report['joint_commands'].append({'time':time.time(),'target_mdeg':cmd})
            deadline=time.monotonic()+4;stable=[]
            while time.monotonic()<deadline:
                s=state();m=np.array(s['joints_mdeg']);stable.append(m);stable=stable[-6:]
                if max(abs(m-cmd))>900:raise RuntimeError('Joint tracking deviation')
                if len(stable)==6 and max(abs(m-cmd))<200 and max(np.ptp(stable,axis=0))<70:break
                time.sleep(.05)
            else:raise RuntimeError('Lift settling timeout')
        time.sleep(1.5);final=state();after=capture()
        # Fixed q on both sides deliberately compares camera-relative object
        # position: a held can must remain fixed relative to the wrist camera.
        relative=vision_check(before,after,q,geometry['reference_roi'])
        flow=background_flow(before['color'],after['color'])
        success=relative['median_error_mm']<1.5 and relative['p90_error_mm']<3 and flow['median_flow_px']>3
        report.update({'status':'lift_verified' if success else 'lift_not_verified','final':final,'camera_relative_can':relative,'background_flow':flow})
        np.savez_compressed(OUT/'lift_before.npz',**before);np.savez_compressed(OUT/'lift_after.npz',**after,joint_deg=np.array(final['joints_mdeg'])/1000);cv2.imwrite(str(OUT/'lift_after.png'),after['color'])
        if not success:(OUT/'LIFT_STOP').write_text('Lift evidence did not pass\n')
        (OUT/'lift_test.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['status','camera_relative_can','background_flow']}),flush=True)
    except Exception as e:
        report.update({'status':'stopped','reason':str(e),'last_state':read_state(robot)});(OUT/'LIFT_STOP').write_text(str(e)+'\n');(OUT/'lift_test.json').write_text(json.dumps(report,indent=2));print(json.dumps({'status':'stopped','reason':str(e)}),flush=True)
    finally:robot.DisconnectPort();lock.close()


if __name__=='__main__':main()
