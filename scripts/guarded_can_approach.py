"""One short, non-contact arm step with live image and feedback checks.

This does not grasp or change calibration acceptance. A complete grasp path is
not validated. Each invocation is limited to two degrees per joint and requires
at least 50 mm nominal clearance from the observed can.
"""
from piper_gripper import sdk as jaw_sdk
import argparse
import fcntl
import json
from pathlib import Path
import time

import cv2
import numpy as np
import yaml
from piper_sdk import C_PiperInterface_V2
from plan_bottle_approach import ROOT, Scene
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import read_state, check_state, check_targets

OUT = ROOT / 'results/grasp_attempt_20260911/guarded_approach'
LIVE = ROOT / 'results/bottle_observation_20260911/latest_rgbd.npz'
CAL = yaml.safe_load((ROOT / 'results/eye_in_hand.yaml').read_text())
K = np.array(CAL['camera_matrix'])
D = np.array(CAL['distortion'])
VISUAL_DEPTH_PATCH_SPAN_M = .010


def frame():
    with np.load(LIVE) as f:
        result = {k: f[k].copy() for k in f.files}
    if not 0 <= time.time() - float(result['timestamp_s']) < .8:
        raise RuntimeError('Camera frame is stale')
    return result


def camera(q):
    return model_pose(q, CAL['robot_model']) @ np.array(CAL['T_gripper_camera'])


def points_base(uv, depth, q, minimum_depth_m=.08, *, max_patch_span_m=None):
    uv = np.array(uv, np.float32).reshape(-1, 2)
    z = []
    for u, v in uv:
        x, y = int(round(u)), int(round(v))
        patch = depth[max(0, y-2):y+3, max(0, x-2):x+3]
        valid = patch[(patch > minimum_depth_m) & (patch < .8)]
        # At a silhouette edge, a 5x5 patch can contain two surfaces. Its
        # median can jump between them as the camera moves, despite correct
        # image matching. Reject ambiguous depth before testing object motion.
        usable=len(valid)>=15 and (max_patch_span_m is None or np.ptp(valid)<=max_patch_span_m)
        z.append(float(np.median(valid)) if usable else np.nan)
    xy = cv2.undistortPoints(uv[:, None], K, D).reshape(-1, 2)
    pc = np.c_[xy, np.ones(len(xy))] * np.array(z)[:, None]
    t = camera(q)
    return pc @ t[:3, :3].T + t[:3, 3]


class VisualFeatureError(RuntimeError):
    def __init__(self,stage,count,required,method='sift'):
        self.vision_evidence={'stage':stage,'matched_points':count,'required_points':required,
                              'tracking_method':method,'passed':False}
        super().__init__(f'{stage}仅有 {count} 个有效点，需要至少 {required} 个')


def motion_report(a,b,pb):
    errors = np.linalg.norm(b-a, axis=1)*1000
    bias = np.median(b-a, axis=0)*1000
    centered=np.linalg.norm((b-a)*1000-bias,axis=1)
    report = {'matched_points': len(a), 'median_error_mm': float(np.median(errors)),
              'p90_error_mm': float(np.percentile(errors, 90)),
              'median_bias_xyz_mm': bias.tolist(),
              'centered_median_mm':float(np.median(centered)),
              'centered_p90_mm':float(np.percentile(centered,90)),
              'feature_bounds_px': [*pb.min(axis=0).tolist(), *pb.max(axis=0).tolist()]}
    report['passed'] = bool(report['median_error_mm'] <= 5 and report['p90_error_mm'] <= 8)
    return report


def vision_check(reference, now, q, roi=(40, 35, 808, 525), *, feature_contrast=.025):
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=feature_contrast)
    mask = np.zeros(reference['color'].shape[:2], np.uint8)
    x0,y0,x1,y1=roi
    mask[y0:y1, x0:x1] = 255
    if 'can_mask' in reference:
        mask=cv2.bitwise_and(mask,reference['can_mask'])
    ka, da = sift.detectAndCompute(reference['color'], mask)
    kb, db = sift.detectAndCompute(now['color'], None)
    if da is None or db is None:
        raise VisualFeatureError('SIFT 特征提取后',0,12)
    matches = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [a for a, b in matches if a.distance < .65 * b.distance]
    if len(good) < 12:
        raise VisualFeatureError('SIFT 图像匹配后',len(good),12)
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, inliers = cv2.findHomography(pa, pb, cv2.RANSAC, 1.5)
    if inliers is None:
        raise RuntimeError('Can feature geometry inconsistent')
    take = inliers.ravel().astype(bool)
    pa, pb = pa[take], pb[take]
    if len(pa)<12:raise VisualFeatureError('SIFT 几何筛选后',len(pa),12)
    minimum=float(reference.get('minimum_depth_m',.08))
    a = points_base(pa, reference['depth'], reference['joint_deg'],minimum,max_patch_span_m=VISUAL_DEPTH_PATCH_SPAN_M)
    b = points_base(pb, now['depth'], q,minimum,max_patch_span_m=VISUAL_DEPTH_PATCH_SPAN_M)
    valid = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    a, b, pb = a[valid], b[valid], pb[valid]
    depth_filter={'patch_span_limit_mm':VISUAL_DEPTH_PATCH_SPAN_M*1000,
                  'input_points':len(valid),'rejected_points':int((~valid).sum()),
                  'policy':'双帧 5x5 深度窗口均至少 15 个有效像素，窗口深度跨度不超过上限'}
    if len(a) < 12:
        error=VisualFeatureError('SIFT 深度筛选后',len(a),12)
        error.vision_evidence['depth_filter']=depth_filter
        raise error
    return {**motion_report(a,b,pb),'tracking_method':'sift','depth_filter':depth_filter}


def optical_flow_check(reference,now,q,roi):
    """Adjacent approach views only; no model refit or depth-hole filling."""
    delta=np.asarray(q,float)-np.asarray(reference['joint_deg'],float)
    # Two-degree commands can start/end within the existing 0.2-degree
    # arrival tolerance. This is not a general re-identification mechanism.
    if delta.shape!=(6,) or not np.isfinite(delta).all() or np.max(abs(delta))>2.4:
        raise RuntimeError('光流备用复核仅用于相邻 2° 接近小段')
    if 'can_mask' not in reference or any('depth_consensus_m' not in f for f in (reference,now)):
        raise RuntimeError('光流备用复核需要已验证目标掩膜及双方的多帧一致性深度')
    a=cv2.cvtColor(reference['color'],cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(now['color'],cv2.COLOR_BGR2GRAY)
    mask=np.zeros_like(a);x0,y0,x1,y1=roi;mask[y0:y1,x0:x1]=255
    mask=cv2.bitwise_and(mask,reference['can_mask'])
    corners=cv2.goodFeaturesToTrack(a,250,.01,4,mask=mask)
    required=20
    def enough(count,stage):
        if count<required:raise VisualFeatureError('光流'+stage,count,required,'optical_flow')
    enough(0 if corners is None else len(corners),'特征提取后')
    moved,ok,_=cv2.calcOpticalFlowPyrLK(a,b,corners,None)
    if moved is None:raise VisualFeatureError('光流正向跟踪后',0,required,'optical_flow')
    back,reverse,_=cv2.calcOpticalFlowPyrLK(b,a,moved,None)
    if back is None:raise VisualFeatureError('光流反向跟踪后',0,required,'optical_flow')
    keep=ok.ravel().astype(bool)&reverse.ravel().astype(bool)&(np.linalg.norm(back-corners,axis=2).ravel()<.5)
    pa,pb=corners[keep,0],moved[keep,0];enough(len(pa),'正反向筛选后')
    _,inliers=cv2.findHomography(pa,pb,cv2.RANSAC,1.5)
    if inliers is None:raise RuntimeError('光流目标几何不一致')
    take=inliers.ravel().astype(bool);pa,pb=pa[take],pb[take];enough(len(pa),'几何筛选后')
    minimum=float(reference.get('minimum_depth_m',.08))
    A=points_base(pa,reference['depth_consensus_m'],reference['joint_deg'],minimum,max_patch_span_m=VISUAL_DEPTH_PATCH_SPAN_M)
    B=points_base(pb,now['depth_consensus_m'],q,minimum,max_patch_span_m=VISUAL_DEPTH_PATCH_SPAN_M)
    valid=np.isfinite(A).all(1)&np.isfinite(B).all(1)
    A,B,pa,pb=A[valid],B[valid],pa[valid],pb[valid];enough(len(A),'深度筛选后')
    coverage=np.maximum(20.,.25*np.array([x1-x0,y1-y0]))
    if np.any(np.ptp(pa,axis=0)<coverage) or np.any(np.ptp(pb,axis=0)<coverage):
        raise RuntimeError('光流目标特征分布过于集中，无法确认整体位置')
    report=motion_report(A,B,pb)
    report.update(tracking_method='optical_flow',required_points=required,
                  initial_corners=len(corners),forward_backward_points=int(keep.sum()),
                  homography_points=int(take.sum()),depth_source='depth_consensus_m',
                  depth_filter={'patch_span_limit_mm':VISUAL_DEPTH_PATCH_SPAN_M*1000,
                                'input_points':len(valid),'rejected_points':int((~valid).sum())},
                  feature_span_px=np.ptp(pb,axis=0).tolist())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / '.piper-ui.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((ROOT/'results/grasp_attempt_20260911/approach_plan.json').read_text())
    target = np.array(plan['rows'][args.index]['joint_deg'])
    check_targets(np.rint(target*1000).astype(int).tolist())
    scene = Scene(CAL, plan['source_observation']['cylinder_xyr_m'], opening=.070)
    robot = C_PiperInterface_V2('can0', judge_flag=False)
    robot.ConnectPort(piper_init=False)
    log = {'time': time.time(), 'index': args.index, 'target_deg': target.tolist(), 'commands': []}
    def state():
        if (OUT/'STOP').exists():
            raise RuntimeError('Operator STOP requested')
        s = read_state(robot)
        check_state(s)
        check_targets(s['joints_mdeg'])
        if s['move_mode'] != 1:
            raise RuntimeError('Expected MOVE J mode')
        frame()
        return s
    try:
        time.sleep(1.2)
        initial = state()
        q = np.array(initial['joints_mdeg'])/1000
        log['initial'] = initial
        if np.max(abs(target-q)) > 2.05:
            raise RuntimeError('Invocation exceeds two-degree step bound')
        current_frame = frame()
        reference_path = OUT/'reference.npz'
        if not reference_path.exists():
            old = np.array(plan['source_observation']['joint_deg'])
            if np.max(abs(q-old)) > .3:
                raise RuntimeError('Initial scene does not match inspected baseline')
            np.savez_compressed(reference_path, **current_frame, joint_deg=q)
        with np.load(reference_path) as f:
            reference = {k: f[k].copy() for k in f.files}
        log['vision_before'] = vision_check(reference, current_frame, q)
        if not log['vision_before']['passed']:
            raise RuntimeError('Pre-motion visual consistency failed')
        jaw_sdk.check_empty_scene(robot, 80, 87)
        path = np.linspace(q, target, max(2, int(np.ceil(np.max(abs(target-q))/.25))+1))
        checks = [scene.check(x) for x in path]
        if any(c['problems'] or min(c['camera_can_clearance_m'], c['closest_arm_can_m']) < .05 for c in checks):
            raise RuntimeError('Non-contact clearance check failed')
        log['min_nominal_clearance_m'] = min(min(c['camera_can_clearance_m'], c['closest_arm_can_m']) for c in checks)
        if not args.execute:
            log['status'] = 'prepared_no_commands'
            return
        for waypoint in path[1:]:
            state()
            command = np.rint(waypoint*1000).astype(int).tolist()
            robot.MotionCtrl_2(0x01, 0x01, 1, 0x00)
            robot.JointCtrl(*command)
            log['commands'].append({'time': time.time(), 'target_mdeg': command})
            end = time.monotonic()+4
            samples = []
            while time.monotonic() < end:
                s = state()
                measured = np.array(s['joints_mdeg'])
                if np.max(np.abs(measured-np.array(command))) > 1000:
                    raise RuntimeError('Unexpected arm tracking deviation')
                samples.append(measured)
                samples = samples[-6:]
                if len(samples) == 6 and np.max(abs(measured-command)) < 250 and np.max(np.ptp(samples, axis=0)) < 80:
                    break
                time.sleep(.05)
            else:
                raise RuntimeError('Joint settling timeout')
        time.sleep(.7)
        final = state()
        current_frame = frame()
        q = np.array(final['joints_mdeg'])/1000
        log['final'] = final
        np.savez_compressed(OUT/f'step_{args.index:03d}.npz', **current_frame, joint_deg=q)
        cv2.imwrite(str(OUT/f'step_{args.index:03d}.png'), current_frame['color'])
        log['vision_after'] = vision_check(reference, current_frame, q)
        if not log['vision_after']['passed']:
            raise RuntimeError('Post-motion visual consistency failed; no further approach')
        log['status'] = 'noncontact_step_passed'
    except Exception as e:
        log['status'] = 'stopped'
        log['reason'] = str(e)
        # Every outstanding position command is bounded to 0.25 degree. Keep
        # supporting joints enabled; do not issue an unverified recovery move.
    finally:
        log['last_feedback'] = read_state(robot)
        robot.DisconnectPort()
        (OUT/f'step_{args.index:03d}_{int(log["time"])}.json').write_text(json.dumps(log, indent=2))
        print(json.dumps(log, indent=2))
        lock.close()


if __name__ == '__main__':
    main()
