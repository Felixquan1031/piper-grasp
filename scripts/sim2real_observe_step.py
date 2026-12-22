#!/usr/bin/env python3
"""Bounded upward observation using existing collision/feedback motion guards."""
from __future__ import annotations

from piper_gripper.channel import telemetry
import argparse
import io
import json
from pathlib import Path
import signal
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np

from grasp_engine import check_calibration
from observation_tilt import ObservationTilt, plan_view_tilt, execution_waypoints, check_empty_closed_gripper
import guarded_can_approach as guard


class StationCamera:
    def __init__(self, url):
        self.url = url

    def health(self):
        with urlopen(self.url+'/status', timeout=2) as stream:
            info = json.load(stream)
        if info['error'] or info['age_s'] > .8:
            raise RuntimeError('RGB-D feed is stale: '+info['error'])
        if info['metadata']['device']['serial'] != 'YOUR_CAMERA_SERIAL':
            raise RuntimeError('Unexpected camera serial')
        if not info['metadata'].get('aligned_depth_intrinsics_verified'):
            raise RuntimeError('Aligned camera intrinsics have not been verified')

    def frame(self):
        self.health()
        with urlopen(self.url+'/rgbd.npz', timeout=2) as stream:
            raw = stream.read()
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            frame = {k: z[k].copy() for k in z.files}
        if not 0 <= time.time()-float(frame['timestamp_s']) < .8:
            raise RuntimeError('RGB-D frame has expired')
        if frame['color'].shape != (530, 848, 3) or frame['depth'].shape != (530, 848):
            raise RuntimeError('Unexpected RGB-D shape')
        return frame


def verify_motion(before, after):
    """Use each capture's actual intrinsics, including the rectified zero D."""
    a = cv2.cvtColor(before['color'], cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(after['color'], cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(a)
    mask[80:345, 40:808] = 255
    points = cv2.goodFeaturesToTrack(a, 700, .005, 7, mask=mask)
    if points is None:
        raise RuntimeError('No image features for movement verification')
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None)
    take = ok.ravel().astype(bool) & reverse.ravel().astype(bool)
    take &= np.linalg.norm(back-points, axis=2).ravel() < .5
    pa, pb = points[take, 0], moved[take, 0]
    def world(uv, frame):
        depths = []
        source = frame['depth_consensus_m']
        for u, v in uv:
            x, y = int(round(u)), int(round(v))
            patch = source[max(0, y-2):y+3, max(0, x-2):x+3]
            good = patch[np.isfinite(patch) & (patch > .05) & (patch < 1.2)]
            depths.append(np.median(good) if len(good) >= 15 and np.ptp(good) <= .010 else np.nan)
        xy = cv2.undistortPoints(uv[:, None], frame['camera_matrix'], frame['distortion'])[:, 0]
        p = np.c_[xy, np.ones(len(xy))]*np.array(depths)[:, None]
        T = guard.camera(frame['joint_deg'])
        return p@T[:3, :3].T+T[:3, 3]
    A, B = world(pa, before), world(pb, after)
    good = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    A, B, pa, pb = A[good], B[good], pa[good], pb[good]
    if len(A) < 20 or np.any(np.ptp(pa, axis=0) < [160, 100]):
        raise RuntimeError('Movement verification feature/depth coverage is insufficient')
    T = guard.camera(after['joint_deg'])
    pc = (A-T[:3, 3])@T[:3, :3]
    predicted = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), after['camera_matrix'], after['distortion'])[0][:, 0]
    observed = cv2.undistortPoints(pb[:, None], after['camera_matrix'], after['distortion'])[:, 0]
    ray_error = np.linalg.norm(observed-pc[:, :2]/pc[:, 2, None], axis=1)*pc[:, 2]*1000
    metric_error = np.linalg.norm(A-B, axis=1)*1000
    pixel_error = np.linalg.norm(predicted-pb, axis=1)
    flow = np.linalg.norm(pb-pa, axis=1)
    predicted_flow = np.linalg.norm(predicted-pa, axis=1)
    report = {'matched_points': len(A), 'median_error_mm': float(np.median(metric_error)),
              'p90_error_mm': float(np.percentile(metric_error, 90)),
              'median_ray_error_mm': float(np.median(ray_error)),
              'p90_ray_error_mm': float(np.percentile(ray_error, 90)),
              'median_pixel_error': float(np.median(pixel_error)),
              'measured_flow_px': float(np.median(flow)),
              'predicted_flow_px': float(np.median(predicted_flow))}
    passed = (report['median_error_mm'] <= 2.5 and report['p90_error_mm'] <= 8
              and report['median_ray_error_mm'] <= 2.5 and report['p90_ray_error_mm'] <= 8
              and report['measured_flow_px'] >= 1 and report['predicted_flow_px'] >= 1
              and report['median_pixel_error'] <= .5*report['measured_flow_px'])
    report['passed'] = passed
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8766')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    camera = StationCamera(args.url)
    engine = ObservationTilt(camera, stopped, lambda e: print(json.dumps(e, ensure_ascii=False), flush=True))
    engine.run = args.output
    check_calibration()
    results = []
    with engine.connection():
        try:
            for step in range(args.steps):
                before, q = engine.capture()
                grip = telemetry(engine)
                check_empty_closed_gripper(grip)
                np.savez_compressed(args.output/f'before_{step}.npz', **before)
                plan = plan_view_tilt(before, .4)
                (args.output/f'plan_{step}.json').write_text(json.dumps(plan, indent=2))
                if not args.execute:
                    print('DRY_RUN_PASS', flush=True)
                    break
                engine.start_q, engine.end_j5 = q.copy(), q[4]-.4
                engine.cancel_check()
                if time.time()-float(before['timestamp_s']) > 8:
                    raise RuntimeError('Observation planning frame expired')
                engine.move(execution_waypoints(plan['path_deg']), holding=grip['opening_mm'])
                after, actual = engine.capture()
                np.savez_compressed(args.output/f'after_{step}.npz', **after)
                cv2.imwrite(str(args.output/f'after_{step}.png'), after['color'])
                vision = verify_motion(before, after)
                result = {'step': step, 'initial_deg': q.tolist(), 'final_deg': actual.tolist(),
                          'vision': vision, 'gripper_commanded': False}
                (args.output/f'result_{step}.json').write_text(json.dumps(result, indent=2))
                results.append(result)
                if abs(actual[4]-engine.end_j5) > .2 or not vision['passed']:
                    raise RuntimeError('Observation movement verification failed: '+json.dumps(result))
                print('VIEW_VERIFIED '+json.dumps(result), flush=True)
                del engine.start_q, engine.end_j5
        except Exception as exc:
            engine.hold_after_stop()
            (args.output/'STOP.json').write_text(json.dumps({'reason': str(exc), 'time_s': time.time()}, ensure_ascii=False, indent=2))
            raise
    (args.output/'result.json').write_text(json.dumps({'steps': results, 'executed': args.execute}, indent=2))


if __name__ == '__main__':
    main()
