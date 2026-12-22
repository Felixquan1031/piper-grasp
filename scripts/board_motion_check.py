"""Small bounded movements against a fixed board; preserves existing calibration."""
import argparse
import fcntl
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from piper_sdk import C_PiperInterface_V2

from guarded_can_approach import ROOT, frame, CAL, K, D, camera
from plan_bottle_approach import Scene
from eye_in_hand_toolkit.board import BoardSpec, detect_charuco, draw_detection
from eye_in_hand_toolkit.jog_control import read_state, check_state, check_targets

OUT = ROOT/'data/board_motion_check_20260911'


def detection(f):
    d = detect_charuco(f['color'], BoardSpec(**CAL['board']), K, D)
    if d is None or d['corner_count'] < 35 or d['reprojection_rms_px'] > .6:
        raise RuntimeError('Board detection quality insufficient')
    t = d['T_camera_target']
    distance = abs(float(t[:3, 2]@t[:3, 3]))
    if distance < .160:
        raise RuntimeError('Camera too close to board')
    return d


def measure(d, f, q, baseline):
    t = d['T_camera_target']
    tb = camera(q)@t
    reference = np.array(baseline['T_base_target'])
    shift = np.linalg.norm(tb[:3, 3]-reference[:3, 3])*1000
    angle = np.degrees(Rotation.from_matrix(reference[:3, :3].T@tb[:3, :3]).magnitude())
    xyz = d['object_points']@t[:3, :3].T+t[:3, 3]
    errors = []
    for uv, point in zip(d['image_points'], xyz):
        u, v = np.rint(uv).astype(int)
        patch = f['depth'][v-2:v+3, u-2:u+3]
        valid = patch[(patch > .1)&(patch < .8)]
        if len(valid) >= 15:
            errors.append(float(np.median(valid)-point[2])*1000)
    return {'corners': d['corner_count'], 'reprojection_rms_px': d['reprojection_rms_px'],
            'T_camera_target': t.tolist(), 'T_base_target': tb.tolist(),
            'board_shift_mm': float(shift), 'board_rotation_deg': float(angle),
            'camera_plane_distance_m': abs(float(t[:3, 2]@t[:3, 3])),
            'depth_minus_pnp_z_median_mm': float(np.median(errors)),
            'depth_minus_pnp_z_p90_abs_mm': float(np.percentile(np.abs(errors),90))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--offset', nargs=6, type=float, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    if not a.name.replace('_','').isalnum():
        raise ValueError('Invalid sample name')
    baseline = json.loads((OUT/'baseline.json').read_text())
    origin = np.array(baseline['joint_deg'])
    offset = np.array(a.offset)
    if np.any(abs(offset) > np.array([4,12,12,8,10,10])):
        raise ValueError('Requested diagnostic range exceeded')
    target = origin+offset
    check_targets(np.rint(target*1000).astype(int).tolist())
    scene = Scene(CAL, [.8,0,.03])
    board = np.array(baseline['T_base_target'])
    normal = board[:3,2]
    lock = (ROOT/'.piper-ui.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    robot = C_PiperInterface_V2('can0',judge_flag=False)
    robot.ConnectPort(piper_init=False)
    log = {'name':a.name,'time':time.time(),'target_deg':target.tolist(),'commands':[]}
    def state():
        if (OUT/'STOP').exists():
            raise RuntimeError('Operator STOP file')
        s = read_state(robot)
        check_state(s)
        check_targets(s['joints_mdeg'])
        if s['move_mode']!=1:
            raise RuntimeError('Not MOVE J')
        frame()
        return s
    def geometric_check(q):
        result = scene.check(q)
        if result['problems']:
            raise RuntimeError('Nominal self/table clearance failed: '+str(result))
        ts = scene.transforms(q)
        # Treat the entire board plane as an obstacle, including its frame.
        minimum = 99.
        for name, vertices in scene.vertices.items():
            world = vertices@ts[name][:3,:3].T+ts[name][:3,3]
            clearance = -((world-board[:3,3])@normal).max()
            minimum = min(minimum,float(clearance))
        tc = camera(q)
        minimum = min(minimum,float(-(tc[:3,3]-board[:3,3])@normal-scene.camera_radius))
        if minimum < .060:
            raise RuntimeError('Nominal arm/camera to board clearance below 60 mm')
        return minimum
    try:
        time.sleep(1.2)
        s = state();q = np.array(s['joints_mdeg'])/1000
        log['initial']=s
        f=frame();d=detection(f)
        log['before']=measure(d,f,q,baseline)
        if log['before']['board_shift_mm']>15 or log['before']['board_rotation_deg']>3:
            raise RuntimeError('Board/model changed excessively before movement')
        path=np.linspace(q,target,max(2,int(np.ceil(np.max(abs(target-q))/.5))+1))
        log['minimum_nominal_board_clearance_m']=min(geometric_check(w) for w in path)
        if a.execute:
            last_check=q.copy()
            for w in path[1:]:
                state()
                if np.max(abs(w-last_check))>=1:
                    detection(frame());last_check=w.copy()
                command=np.rint(w*1000).astype(int).tolist()
                robot.MotionCtrl_2(1,1,1,0)
                robot.JointCtrl(*command)
                log['commands'].append(command)
                end=time.monotonic()+4;samples=[]
                while time.monotonic()<end:
                    s=state();m=np.array(s['joints_mdeg'])
                    if np.max(abs(m-command))>1200:
                        raise RuntimeError('Unexpected tracking deviation')
                    samples.append(m);samples=samples[-6:]
                    if len(samples)==6 and np.max(abs(m-command))<300 and np.max(np.ptp(samples,axis=0))<100:
                        break
                    time.sleep(.05)
                else:
                    raise RuntimeError('Joint settling timeout')
            time.sleep(.8)
        rows=[]
        for i in range(5):
            s=state();q=np.array(s['joints_mdeg'])/1000
            f=frame();d=detection(f)
            measured=measure(d,f,q,baseline)
            measured.update(joint_deg=q.tolist(),timestamp_s=float(f['timestamp_s']),robot_state=s)
            rows.append(measured)
            np.savez_compressed(OUT/f'{a.name}_{i}.npz',**f,joint_deg=q)
            cv2.imwrite(str(OUT/f'{a.name}_{i}.png'),f['color'])
            time.sleep(.25)
        cv2.imwrite(str(OUT/'latest_detection.png'),draw_detection(f['color'],d))
        log['samples']=rows
        log['status']='recorded' if a.execute else 'prepared_no_commands'
        if max(x['board_shift_mm'] for x in rows)>15 or max(x['board_rotation_deg'] for x in rows)>3:
            (OUT/'STOP').write_text('Large board/model disagreement; inspect before additional movement.\n')
            log['status']='recorded_but_stopped_on_disagreement'
    except Exception as e:
        log['status']='stopped';log['reason']=str(e)
    finally:
        log['last_feedback']=read_state(robot)
        robot.DisconnectPort();lock.close()
        (OUT/f'{a.name}_{int(log["time"])}.json').write_text(json.dumps(log,indent=2))
        summary={k:v for k,v in log.items() if k not in ('initial','samples','last_feedback','commands')}
        summary['commands_sent']=len(log['commands'])
        summary['feedback_deg']=(np.array(log['last_feedback']['joints_mdeg'])/1000).tolist()
        if 'samples' in log:
            summary['measurements']=[{k:x[k] for k in ['board_shift_mm','board_rotation_deg','depth_minus_pnp_z_median_mm','reprojection_rms_px']} for x in log['samples']]
        print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
