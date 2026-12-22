#!/usr/bin/env python3
"""Fit axisymmetric proxy shapes to masks and measured visible depth surfaces."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import differential_evolution, minimize


SHAPES = {
    'B1': ([0, .025, .06, .73, .79, .86, .89, .9, 1],
           [.91, .98, 1, 1, .98, .67, .67, .73, .73], 176., 27., 19.),
    'B2': ([0, .015, .035, .93, .97, .985, 1],
           [.90, .95, 1, 1, .92, .94, .94], 149., 27., 25.5),
    'B3': ([0, .025, .07, .43, .53, .58, .65, .73, .79, .88, .90, 1],
           [.88, .96, 1, 1, .86, .80, .95, 1, .93, .50, .49, .49], 207., 30.5, 15.),
    'B4': ([0, .02, .12, .28, .36, .46, .68, .74, .82, .88, .92, 1],
           [.85, .98, .96, .86, .86, 1, 1, .96, .72, .43, .43, .46], 249., 30.5, 14.),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measurement-dir', type=Path, required=True)
    parser.add_argument('--manual', type=Path)
    args = parser.parse_args()
    out = args.measurement_dir
    measured = json.loads((out/'camera_measurements.json').read_text())
    manual = json.loads(args.manual.read_text()) if args.manual and args.manual.exists() else {}
    masks = dict(np.load(out/'object_masks.npz'))
    capture = Path(measured['capture'])
    color = cv2.imread(str(capture/'color.png'))
    K = np.array(measured['camera_matrix'])
    T = np.array(measured['T_camera_table'])
    full_overlay = color.copy()
    angles = np.linspace(0, 2*np.pi, 96, endpoint=False)
    circle = np.c_[np.cos(angles), np.sin(angles)]
    models = []
    first_center = np.array(measured['objects'][0]['circle_center_table_initial_m'])
    for obj in measured['objects']:
        name = obj['id']
        mask = masks[name].astype(np.uint8)
        ys, xs = np.where(mask)
        x0, y0, x1, y1 = max(0, xs.min()-12), max(0, ys.min()-12), min(mask.shape[1], xs.max()+13), min(mask.shape[0], ys.max()+13)
        target = mask[y0:y1, x0:x1]
        shape = target.shape
        contours, _ = cv2.findContours(target, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perimeter = cv2.arcLength(max(contours, key=len), True)
        outside = cv2.distanceTransform(1-target, cv2.DIST_L2, 5)
        inside = cv2.distanceTransform(target, cv2.DIST_L2, 5)
        distance = outside+inside
        zfrac, rfrac, H0, R0, cap0 = SHAPES[name]
        zfrac, rfrac = np.array(zfrac), np.array(rfrac)
        actual_H = manual.get(name, {}).get('height_mm')
        if actual_H is not None:
            H0 = float(actual_H)
        center0 = np.array(obj['bottom_center_table_m'][:2])*1000
        body = np.load(out/f'{name}_body_points.npy')[::8, 2:]*1000
        body[:, :2] -= first_center*1000

        def profile(params):
            dx, dy, H, R, cap, waist, shoulder = params
            radii = R*rfrac.copy()
            if name == 'B1':
                radii[-4:] = cap*np.array([.92, .92, 1., 1.])
            elif name == 'B2':
                radii[-3:] = cap*np.array([.98, 1., 1.])
            elif name == 'B3':
                radii[4:7] *= waist
                radii[-3:] = cap*np.array([1.02, 1., 1.])
            elif name == 'B4':
                radii[3:5] *= waist
                radii[-3:] = cap*np.array([.94, .94, 1.])
            heights = H*zfrac.copy()
            if name in ('B1', 'B3', 'B4'):
                middle = (zfrac > .55) & (zfrac < .91)
                heights[middle] += shoulder
            return heights, radii

        def render(params):
            heights, radii = profile(params)
            center = (center0+params[:2])/1000
            rings = np.zeros((len(heights), len(circle), 3))
            rings[:, :, :2] = center+circle[None]*radii[:, None, None]/1000
            rings[:, :, 2] = heights[:, None]/1000
            pc = rings@T[:3, :3].T+T[:3, 3]
            uv = pc[:, :, :2]/pc[:, :, 2, None]
            uv[:, :, 0] = uv[:, :, 0]*K[0, 0]+K[0, 2]-x0
            uv[:, :, 1] = uv[:, :, 1]*K[1, 1]+K[1, 2]-y0
            image = np.zeros(shape, np.uint8)
            for i in range(len(heights)-1):
                hull = cv2.convexHull(np.rint(uv[i:i+2].reshape(-1, 2)).astype(np.int32))
                cv2.fillConvexPoly(image, hull, 1)
            return image, heights, radii

        def objective(params):
            synthetic, heights, radii = render(params)
            if np.any(np.diff(heights) <= 0):
                return 1e5
            mismatch = synthetic != target
            silhouette = np.sum(distance[mismatch])/perimeter
            # Keep metric scale tied to observed opaque surface depth.
            radius_at_point = np.interp(body[:, 2], heights, radii)
            residual = np.linalg.norm(body[:, :2]-(center0+params[:2]), axis=1)-radius_at_point
            residual = np.sort(abs(residual))[:max(10, round(len(residual)*.85))]
            surface = .15*np.mean(np.minimum(residual, 5)**2)
            center_prior = .03*((params[0]/4)**2+(params[1]/7)**2)
            height_prior = .015*((params[2]-H0)/8)**2
            if actual_H is not None:
                height_prior = 3*((params[2]-H0)/1.0)**2
            shape_prior = .04*((params[5]-1)/.12)**2+.025*(params[6]/5)**2
            return float(silhouette+surface+center_prior+height_prior+shape_prior)

        bounds = [(-5, 5), (-8, 8), (H0-10, H0+10), (R0-4, R0+4),
                  (cap0-4, cap0+4), (.82, 1.18), (-5, 5)]
        if name == 'B2':
            bounds[5], bounds[6] = (.999, 1.001), (-.001, .001)
        if actual_H is not None:
            bounds[2] = (H0-.3, H0+.3)
        x0param = [0, 0, H0, R0, cap0, 1, 0]
        fitted = differential_evolution(objective, bounds, maxiter=85, popsize=8,
                                        seed=42, x0=x0param, polish=False, tol=.003)
        refined = minimize(objective, fitted.x, method='Powell', bounds=bounds,
                           options={'maxiter': 50, 'xtol': .015, 'ftol': .0005})
        best = refined.x if refined.fun < fitted.fun else fitted.x
        synthetic, heights, radii = render(best)
        iou = float(np.sum(synthetic & target)/np.sum(synthetic | target))
        edges, _ = cv2.findContours(synthetic, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in edges:
            cv2.drawContours(full_overlay, [contour+np.array([[[x0, y0]]])], -1, (50, 240, 50), 1)
        for contour in contours:
            cv2.drawContours(full_overlay, [contour+np.array([[[x0, y0]]])], -1, (40, 130, 250), 1)
        bottom = np.r_[(center0+best[:2])/1000, 0.]
        model = {'id': name, 'height_m': float(best[2]/1000),
                 'max_diameter_m': float(2*radii.max()/1000),
                 'cap_diameter_m': float(2*best[4]/1000),
                 'bottom_center_table_m': bottom.tolist(),
                 'lathe_profile_z_radius_m': np.c_[heights/1000, radii/1000].tolist(),
                 'silhouette_iou': iou, 'fit_objective': float(objective(best)),
                 'height_source': 'user_ruler' if actual_H is not None else 'RGBD_metric_scale_and_projected_silhouette',
                 'shape_assumption': 'upright body of revolution, simplified cap/shoulders/base; invisible back unobserved',
                 'fit_parameters': best.tolist(), 'manual': manual.get(name, {})}
        models.append(model)
        print(name, 'height_mm', round(model['height_m']*1000, 2), 'D_mm', round(model['max_diameter_m']*1000, 2),
              'cap_D_mm', round(model['cap_diameter_m']*1000, 2), 'IoU', round(iou, 4), flush=True)
    result = {'models': models, 'T_camera_table': measured['T_camera_table'],
              'camera_matrix': measured['camera_matrix'], 'capture': measured['capture']}
    (out/'fitted_profiles.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    cv2.imwrite(str(out/'model_projection_overlay.png'), full_overlay)


if __name__ == '__main__':
    main()
