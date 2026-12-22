#!/usr/bin/env python3
"""Independent near-horizontal length check from metric 3-D surface evidence."""
import argparse
import json
from pathlib import Path
import warnings

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--standing', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.standing/'camera_measurements.json').read_text())
    T = np.array(report['T_camera_table'])
    inverse = np.linalg.inv(T)
    with np.load(args.capture/'rgbd.npz') as z:
        color, depths, K = z['color'], z['depth_m'], z['camera_matrix']
    masks = dict(np.load(args.output/'object_masks.npz'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        values = np.where((depths > .1) & (depths < 1.2), depths, np.nan)
        depth = np.nanmedian(values, 0)
        spread = np.nanstd(values, 0)
    v, u = np.mgrid[:530, :848]
    pc = np.stack([(u-K[0, 2])/K[0, 0]*depth, (v-K[1, 2])/K[1, 1]*depth, depth], -1)
    points = pc@inverse[:3, :3].T+inverse[:3, 3]
    stable = np.isfinite(depth) & (np.isfinite(values).mean(0) >= .8) & (spread < .003)
    output = {'capture': str(args.capture.resolve()),
              'method': 'PCA of stable measured surface in table XY; 0.1–99.9 percentile axial span plus bounded silhouette-edge allowance',
              'assumptions': 'Bottle long axis approximately parallel to table; opaque endpoints visible; this is a cross-check, not certified metrology',
              'objects': []}
    image = color.copy()
    for name, raw in masks.items():
        _, labels, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), 8)
        mask = labels == (1+np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        valid = eroded & stable & (points[:, :, 2] > .003) & (points[:, :, 2] < .09)
        p = points[valid]
        if len(p) < 1000:
            raise RuntimeError(f'{name}: insufficient stable surface points')
        xy = p[:, :2]
        _, _, axes = np.linalg.svd(xy-xy.mean(0), full_matrices=False)
        axis = np.r_[axes[0]*np.sign(axes[0, 0]), 0.]
        length_coordinate = p@axis
        lower, upper = np.percentile(length_coordinate, [.1, 99.9])
        robust_length = float(upper-lower)
        # One-pixel mask erosion removes some edge evidence. Report its scale.
        mm_per_pixel = float(np.median(pc[valid, 2])/K[0, 0]*1000)
        allowance = min(.002, mm_per_pixel/1000)
        estimate = robust_length+allowance
        center = p.mean(0)
        ends = center[None]+np.array([lower-center@axis, upper-center@axis])[:, None]*axis
        camera = ends@T[:3, :3].T+T[:3, 3]
        uv = camera[:, :2]/camera[:, 2, None]
        uv = np.rint(uv*np.array([K[0, 0], K[1, 1]])+np.array([K[0, 2], K[1, 2]])).astype(int)
        cv2.arrowedLine(image, tuple(uv[0]), tuple(uv[1]), (20, 220, 40), 2, tipLength=.04)
        cv2.putText(image, f'{name}: about {estimate*1000:.0f} mm', tuple(uv[0]+[0, -12]),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (10, 70, 10), 2)
        entry = {'id': name, 'stable_surface_points': len(p),
                 'axis_table': axis.tolist(), 'surface_span_0p1_to_99p9_m': robust_length,
                 'surface_full_extent_m': float(np.ptp(length_coordinate)),
                 'edge_allowance_m': allowance, 'length_estimate_m': estimate,
                 'length_engineering_budget_mm_not_calibrated': 4. if name == 'B1' else 5.,
                 'above_table_height_p90_p95_p99_m': np.percentile(p[:, 2], [90, 95, 99]).tolist(),
                 'mm_per_pixel_at_surface': mm_per_pixel,
                 'temporal_depth_std_median_mm': float(np.median(spread[valid])*1000)}
        output['objects'].append(entry)
        np.save(args.output/f'{name}_points_table.npy', p)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    (args.output/'horizontal_measurements.json').write_text(json.dumps(output, ensure_ascii=False, indent=2))
    cv2.imwrite(str(args.output/'horizontal_measurements.png'), image)


if __name__ == '__main__':
    main()
