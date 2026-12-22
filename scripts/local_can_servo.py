"""Local RGB-D approach only; never closes the gripper or modifies arm zeros.

Each step uses newly measured object geometry. The fixed world-coordinate
trajectory stays stopped. A local image/depth prediction guard still checks
every executed step against its own immediately preceding observation.
"""
from piper_gripper import sdk as jaw_sdk
import argparse
import fcntl
import json
import time
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from piper_sdk import C_PiperInterface_V2
from guarded_can_approach import ROOT,CAL,frame,vision_check
from observe_can_servo import capture,observe
from plan_bottle_approach import Scene
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import read_state,check_state,check_targets,LIMITS_MDEG

PARENT=ROOT/'results/grasp_factory8_20260911'
OUT=PARENT/'local_servo'


def proposal(q,geometry):
    axis=np.array(geometry['axis']);top=np.array(geometry['top_center_m'])
    center=top-.072*axis
    scene=Scene(CAL,[*center[:2],geometry['radius_m']+.002],opening=.070,can_center_z=center[2],can_axis=axis,gripper_offset_m=geometry.get('gripper_offset_m'))
    tcp=np.array(geometry.get('tcp_reference_m',[0.,0.,.120]));g=model_pose(q,CAL['robot_model']);tip=g[:3,3]+g[:3,:3]@tcp
    goal=top-.00735*axis
    error=goal-tip
    if np.linalg.norm(error)<.002:return None,{'status':'contact_alignment_reached','error_m':error.tolist()}
    # At most 2 mm of Cartesian approach and 0.7 degree of any joint.
    # Tighten lateral alignment before the fingers pass around the cylinder.
    # Keep pitch unchanged while centering so the correction cannot swing a tip
    # toward the object. Far from the object, retain the original threshold.
    lateral_limit=.0005 if np.linalg.norm(error)<.055 else .003
    if abs(error[1])>lateral_limit:
        point=tip+np.array([0.,np.clip(error[1],-.002,.002),0.])
        phase='lateral_alignment'
    else:
        point=tip+error*min(1.,.002/np.linalg.norm(error))
        phase='approach'
    active=np.array([0,1,2,4]);lo=np.array([x for x,y in LIMITS_MDEG])/1000;hi=np.array([y for x,y in LIMITS_MDEG])/1000
    current_pitch=np.arcsin(-g[2,2]);pitch=current_pitch if phase=='lateral_alignment' else current_pitch+np.clip(np.radians(35)-current_pitch,-np.radians(.15),np.radians(.15))
    def fun(v):
        full=q.copy();full[active]=v;h=model_pose(full,CAL['robot_model'])
        return np.r_[(h[:3,3]+h[:3,:3]@tcp-point)*1000,(np.arcsin(-h[2,2])-pitch)*100]
    fit=least_squares(fun,q[active],bounds=(lo[active],hi[active]),max_nfev=150)
    if np.linalg.norm(fit.fun)>.1:raise RuntimeError('Local IK did not converge')
    target=q.copy();target[active]=fit.x;delta=target-q
    target=q+delta*min(1.,.7/max(abs(delta)))
    path=np.linspace(q,target,max(2,int(np.ceil(max(abs(target-q))/.2))+1))
    # Check intermediate configurations more densely than command waypoints.
    sweep=np.linspace(q,target,max(2,int(np.ceil(max(abs(target-q))/.025))+1))
    checks=[scene.check(x) for x in sweep]
    recovery=clearance_recovery_allowed(checks,phase)
    if any(c['problems'] for c in checks) and not recovery:raise RuntimeError('Local path collision: '+json.dumps(checks))
    report={'phase':phase,'goal_m':goal.tolist(),'tcp_m':tip.tolist(),'remaining_mm':float(np.linalg.norm(error)*1000),
            'target_deg':target.tolist(),'camera_clearance_mm':min(c['camera_can_clearance_m'] for c in checks)*1000,
            'arm_clearance_mm':min(c['closest_arm_can_m'] for c in checks)*1000,
            'clearance_recovery':recovery,'final_arm_clearance_mm':checks[-1]['closest_arm_can_m']*1000}
    return path,report


def clearance_recovery_allowed(checks,phase):
    """Only move outward from an already encroached *margin*, never overlap.

    The can model already has 6 mm radial inflation. If fresh RGB-D places a
    finger 1–2 mm from that inflated model, allow only a lateral correction
    that monotonically increases clearance and restores the full 2 mm margin.
    All camera/table/self collisions and actual modeled overlaps still reject.
    """
    first=checks[0]
    if phase!='lateral_alignment' or not 0.001<=first['closest_arm_can_m']<.002:
        return False
    allowed={'can:link7','can:link8'}
    if not first['problems'] or not set(first['problems'])<=allowed:
        return False
    distances=np.array([c['closest_arm_can_m'] for c in checks])
    return bool(all(set(c['problems'])<=allowed for c in checks)
                and np.all(distances>=.001) and np.all(np.diff(distances)>=-1e-6)
                and distances[-1]>=max(.002,distances[0]+.0005)
                and not checks[-1]['problems'])


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true');parser.add_argument('--steps',type=int,default=1)
    parser.add_argument('--run-dir',type=Path,default=OUT)
    parser.add_argument('--initial-geometry',type=Path,default=PARENT/'servo_initial_geometry.json')
    a=parser.parse_args();OUT=a.run_dir.resolve()
    if not 1<=a.steps<=4:raise ValueError('One to four steps per invocation')
    OUT.mkdir(exist_ok=True)
    lock=(ROOT/'.piper-ui.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    r=C_PiperInterface_V2('can0',judge_flag=False);r.ConnectPort(piper_init=False)
    progress_path=OUT/'progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else {'index':-1,'geometry':json.loads(a.initial_geometry.read_text())}
    def emit(event):
        event={'time':time.time(),**event}
        with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        if event.get('event')!='command':print(json.dumps(event),flush=True)
    def state():
        if (OUT/'STOP').exists():raise RuntimeError('Local servo STOP')
        s=read_state(r);check_state(s);check_targets(s['joints_mdeg']);frame()
        if s['move_mode']!=1:raise RuntimeError('Expected MOVEJ')
        jaw_sdk.check_empty_scene(r)
        return s
    try:
        time.sleep(1.2)
        for _ in range(a.steps):
            s=state();q=np.array(s['joints_mdeg'])/1000
            expected=np.array(progress['geometry']['joint_deg'])
            if max(abs(q-expected))>.35:raise RuntimeError('Uncommanded arm movement')
            f=capture();f['joint_deg']=q
            geom=observe(f,q,progress['geometry'])
            if progress['index']>=0:
                with np.load(OUT/f'after_{progress["index"]:03d}.npz') as z:ref={k:z[k] for k in z.files}
                check=vision_check(ref,f,q,progress['geometry']['reference_roi'])
                if check['median_error_mm']>2.5 or check['p90_error_mm']>8:raise RuntimeError('Static drift since previous step: '+json.dumps(check))
            step=progress['index']+1;path,report=proposal(q,geom)
            np.savez_compressed(OUT/f'before_{step:03d}.npz',**f)
            (OUT/f'proposal_{step:03d}.json').write_text(json.dumps({'geometry':geom,'proposal':report,'source_arm':s},indent=2))
            emit({'event':'proposal','index':step,**report})
            if path is None or not a.execute:break
            for waypoint in path[1:]:
                state();command=np.rint(waypoint*1000).astype(int).tolist()
                r.MotionCtrl_2(1,1,1,0);r.JointCtrl(*command);emit({'event':'command','target_mdeg':command})
                deadline=time.monotonic()+4;stable=[]
                while time.monotonic()<deadline:
                    now=state();m=np.array(now['joints_mdeg']);stable.append(m);stable=stable[-6:]
                    if max(abs(m-command))>900:raise RuntimeError('Joint tracking deviation')
                    if len(stable)==6 and max(abs(m-command))<250 and max(np.ptp(stable,axis=0))<80:break
                    time.sleep(.05)
                else:raise RuntimeError('Joint settling timeout')
            time.sleep(1.5);s=state();measured=np.array(s['joints_mdeg'])/1000;after=capture();after['joint_deg']=measured
            check=vision_check(f,after,measured,geom['reference_roi'])
            if check['median_error_mm']>2.5 or check['p90_error_mm']>8:raise RuntimeError('Local motion prediction failed: '+json.dumps(check))
            updated=observe(after,measured,geom)
            if np.linalg.norm(np.array(updated['top_center_m'])-geom['top_center_m'])>.004:raise RuntimeError('Object position inconsistent after short step')
            if np.degrees(np.arccos(np.clip(np.dot(updated['axis'],geom['axis']),-1,1)))>3:raise RuntimeError('Object axis inconsistent after short step')
            np.savez_compressed(OUT/f'after_{step:03d}.npz',**after);cv2.imwrite(str(OUT/'latest.png'),after['color'])
            if updated.get('tracking_anchor_npz'):
                # Promote only a step already verified against both its prior
                # image and its shape anchor. Retain the root correction bound.
                anchor_path=OUT/f'verified_anchor_{step:03d}.json'
                anchor_path.write_text(json.dumps(updated,indent=2))
                updated['tracking_anchor_npz']=str((OUT/f'after_{step:03d}.npz').resolve())
                updated['tracking_anchor_geometry']=str(anchor_path.resolve())
            progress={'index':step,'state':s,'geometry':updated,'local_vision':check,'time':time.time()};progress_path.write_text(json.dumps(progress,indent=2))
            emit({'event':'step_verified','index':step,'feedback_deg':measured.tolist(),'local_error_mm':check['median_error_mm'],'matched_points':check['matched_points']})
    except Exception as e:
        (OUT/'STOP').write_text(str(e)+'\n');s=read_state(r);(OUT/'stopped_state.json').write_text(json.dumps(s,indent=2));cv2.imwrite(str(OUT/'stopped.png'),frame()['color']);emit({'event':'stopped','reason':str(e),'state':s})
    finally:r.DisconnectPort();lock.close()


if __name__=='__main__':main()
