#!/usr/bin/env python3
"""Offline measurement of a saved rectified RGB-D capture; no hardware imports."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import cv2
import numpy as np
from scipy.optimize import least_squares


def plane_fit(points, threshold=.0025):
    rng = np.random.default_rng(721)
    sample = points[rng.choice(len(points), min(4000, len(points)), replace=False)]
    best = np.zeros(len(sample), bool)
    for _ in range(800):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b-a, c-a)
        normal /= max(np.linalg.norm(normal), 1e-10)
        inside = abs(sample @ normal - a @ normal) < threshold
        if inside.sum() > best.sum():
            best = inside
    normal = np.linalg.svd(sample[best]-sample[best].mean(0), full_matrices=False)[2][-1]
    offset = -sample[best].mean(0) @ normal
    for _ in range(5):
        inside = abs(points @ normal + offset) < threshold
        center = points[inside].mean(0)
        normal = np.linalg.svd(points[inside]-center, full_matrices=False)[2][-1]
        offset = -center @ normal
    if normal[1] > 0:
        normal, offset = -normal, -offset
    residual = points[inside] @ normal + offset
    return normal, float(offset), inside, float(np.sqrt(np.mean(residual**2)))


def circle_fit(xy):
    matrix = np.c_[2*xy, np.ones(len(xy))]
    solution = np.linalg.lstsq(matrix, np.sum(xy**2, axis=1), rcond=None)[0]
    radius = np.sqrt(max(1e-8, solution[2]+solution[:2]@solution[:2]))
    x0 = np.r_[solution[:2], radius]
    def residual(x):
        return np.linalg.norm(xy-x[:2], axis=1)-x[2]
    fit = least_squares(residual, x0, loss='soft_l1', f_scale=.0015,
                        max_nfev=1000)
    err = residual(fit.x)
    inside = abs(err) < .003
    return fit.x, inside, err


def write_ply(path, points, colors):
    with path.open('w') as stream:
        stream.write(f'ply\nformat ascii 1.0\nelement vertex {len(points)}\n')
        stream.write('property float x\nproperty float y\nproperty float z\n')
        stream.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(points, colors):
            stream.write('%.6f %.6f %.6f %d %d %d\n' % (*p, *c))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.capture/'rgbd.npz') as z:
        color, depths, K = z['color'], z['depth_m'], z['camera_matrix']
        stamps = z['timestamps_s']
    masks = dict(np.load(out/'object_masks.npz'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        values = np.where((depths > .10) & (depths < 1.5), depths, np.nan)
        depth = np.nanmedian(values, axis=0)
        spread = np.nanstd(values, axis=0)
    coverage = np.isfinite(values).mean(0)
    h, w = depth.shape
    v, u = np.mgrid[:h, :w]
    rays = np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones_like(u)], axis=-1)
    points = rays*depth[..., None]
    valid = np.isfinite(depth) & (coverage >= .8) & (spread < .004)
    table_regions = [(658, 335, 816, 483), (314, 349, 370, 402),
                     (390, 334, 619, 375), (781, 250, 839, 340)]
    table_mask = np.zeros((h, w), np.uint8)
    for a, b, c, d in table_regions:
        table_mask[b:d, a:c] = 1
    selected_table = (table_mask > 0) & valid
    n, offset, inside, rms = plane_fit(points[selected_table])
    ex = np.array([1., 0., 0.])
    ex -= ex @ n*n
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    basis = np.stack([ex, ey, n], axis=1)
    origin = -offset*n
    table_points = (points-origin) @ basis
    height = table_points[..., 2]
    plane_checks = []
    for region in table_regions:
        a, b, c, d = region
        patch = points[b:d, a:c][valid[b:d, a:c]]
        pn, po, pi, pr = plane_fit(patch)
        plane_checks.append({'roi_px': region, 'rms_mm': pr*1000,
                             'angle_to_full_plane_deg': float(np.degrees(np.arccos(np.clip(pn@n, -1, 1)))),
                             'median_full_plane_residual_mm': float(np.median(patch@n+offset)*1000)})
    report = {'capture': str(args.capture.resolve()), 'frames': len(depths),
              'duration_s': float(stamps[-1]-stamps[0]),
              'table': {'normal_camera': n.tolist(), 'offset_camera_m': offset,
                        'rms_mm': rms*1000, 'inlier_fraction': float(inside.mean()),
                        'patch_checks': plane_checks},
              'objects': [], 'camera_matrix': K.tolist()}
    annotated = color.copy()
    paint = [(0, 180, 255), (60, 220, 60), (255, 160, 50), (210, 60, 220)]
    body_bands = {'B1': (.025, .120), 'B2': (.020, .110),
                  'B3': (.035, .115), 'B4': (.115, .180)}
    for index, (name, mask) in enumerate(masks.items()):
        mask = mask.astype(bool)
        eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        lo, hi = body_bands[name]
        good = eroded & valid & (height > lo) & (height < hi)
        body = table_points[good]
        fitted, inliers, errors = circle_fit(body[:, :2])
        cx, cy, radius = fitted
        angles = np.arctan2(body[inliers, 1]-cy, body[inliers, 0]-cx)
        angle_center = np.angle(np.mean(np.exp(1j*angles)))
        angle_spread = np.degrees(np.ptp(np.angle(np.exp(1j*(angles-angle_center)))))
        contour, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(annotated, contour, -1, paint[index], 2)
        ys, xs = np.where(mask)
        cv2.putText(annotated, name, (int(xs.min()), max(22, int(ys.min())-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, paint[index], 2)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        allgood = mask & valid & (height > 0) & (height < .40)
        body_source = np.c_[u[good], v[good], table_points[good]]
        np.save(out/f'{name}_body_points.npy', body_source)
        write_ply(out/f'{name}_visible_surface_camera.ply', points[allgood], color[allgood, ::-1])
        entry = {'id': name, 'bbox_px': [int(x0), int(y0), int(x1), int(y1)],
                 'mask_area_px': int(mask.sum()), 'stable_depth_fraction_in_mask': float(np.mean(valid[mask])),
                 'temporal_std_mm_percentiles': np.nanpercentile(spread[mask]*1000, [50, 90, 95]).tolist(),
                 'visible_height_percentiles_m': np.percentile(height[allgood], [1, 50, 95, 99, 99.5]).tolist(),
                 'circle_body_band_m': [lo, hi], 'circle_points': len(body),
                 'circle_center_table_initial_m': [float(cx), float(cy)],
                 'body_diameter_depth_fit_m': float(radius*2),
                 'circle_rms_inlier_mm': float(np.sqrt(np.mean(errors[inliers]**2))*1000),
                 'circle_inlier_fraction': float(inliers.mean()),
                 'visible_arc_deg': float(angle_spread)}
        # Report each 10 mm cross section independently to expose changing radius.
        sections = []
        for z0 in np.arange(.01, .34, .01):
            band = eroded & valid & (height >= z0) & (height < z0+.01)
            p = table_points[band]
            if len(p) < 30:
                continue
            circle, inl, err = circle_fit(p[:, :2])
            sections.append({'z_m': float(z0+.005), 'diameter_m': float(circle[2]*2),
                             'center_xy_m': circle[:2].tolist(), 'points': len(p),
                             'inlier_fraction': float(inl.mean()),
                             'rms_mm': float(np.sqrt(np.mean(err[inl]**2))*1000) if inl.any() else None})
        entry['depth_cross_sections'] = sections
        report['objects'].append(entry)
    # Choose the first object's measured bottom center as scene origin.
    first = report['objects'][0]['circle_center_table_initial_m']
    origin += basis @ np.r_[first, 0.]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = basis, origin
    report['T_camera_table'] = T.tolist()
    report['T_table_camera'] = np.linalg.inv(T).tolist()
    report['table']['frame_definition'] = 'B1 bottom center origin; X camera-right projected on table, Y away, Z table normal up'
    for obj in report['objects']:
        obj['bottom_center_table_m'] = [float(obj['circle_center_table_initial_m'][0]-first[0]),
                                        float(obj['circle_center_table_initial_m'][1]-first[1]), 0.]
        obj['bottom_center_camera_m'] = (T @ np.r_[obj['bottom_center_table_m'], 1.])[:3].tolist()
    (out/'camera_measurements.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    cv2.imwrite(str(out/'identified_bottles.png'), annotated)
    np.savez_compressed(out/'fused_depth.npz', depth_m=depth, temporal_std_m=spread,
                        valid_fraction=coverage, stable=valid, T_camera_table=T)
    print(json.dumps({k: v for k, v in report.items() if k != 'objects'}, ensure_ascii=False, indent=2))
    for obj in report['objects']:
        print(json.dumps({k: v for k, v in obj.items() if k != 'depth_cross_sections'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
