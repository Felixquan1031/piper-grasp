#!/usr/bin/env python3
"""Register user reference photographs to measured RGB-D body features."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    image = cv2.imread(str(root/'capture_initial/color.png'))
    fused = np.load(root/'initial_fused.npz')
    masks = dict(np.load(root/'initial_masks.npz'))
    mask = np.logical_or.reduce(list(masks.values()))
    mask &= fused['stable'] & (fused['points_table'][:, :, 2] > .02) & (fused['points_table'][:, :, 2] < .27)
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=.01, edgeThreshold=12)
    ka, da = sift.detectAndCompute(image, mask.astype(np.uint8)*255)
    matcher = cv2.BFMatcher()
    reports = []
    for index in (1, 2, 3):
        photo = cv2.imread(str(root/f'reference_{index}.jpg'))
        kb, db = sift.detectAndCompute(photo, None)
        forward = {a.queryIdx:a.trainIdx for a,b in matcher.knnMatch(da, db, k=2) if a.distance < .70*b.distance}
        backward = {a.queryIdx:a.trainIdx for a,b in matcher.knnMatch(db, da, k=2) if a.distance < .70*b.distance}
        pairs = [(a,b) for a,b in forward.items() if backward.get(b) == a]
        A, B, uv = [], [], []
        for a,b in pairs:
            x,y = np.rint(ka[a].pt).astype(int)
            patch = fused['depth_m'][y-2:y+3, x-2:x+3]
            if patch.shape != (5,5) or not np.isfinite(patch).all() or np.ptp(patch) > .009:
                continue
            A.append(fused['points_camera'][y,x]); B.append(kb[b].pt); uv.append(ka[a].pt)
        A, B, uv = np.array(A, float), np.array(B, float), np.array(uv, float)
        report = {'reference': index, 'valid_mutual_matches': len(A)}
        if len(A) < 12:
            report.update(status='insufficient_metric_matches')
            reports.append(report); print(report, flush=True); continue
        h,w = photo.shape[:2]
        best = None
        for factor in (.4, .6, .85, 1.1, 1.5, 2.):
            f = max(h,w)*factor
            K = np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
            ok, rv, tv, inliers = cv2.solvePnPRansac(A, B, K, None, iterationsCount=2000,
                                                   reprojectionError=4., confidence=.999,
                                                   flags=cv2.SOLVEPNP_EPNP)
            if ok and inliers is not None and (best is None or len(inliers) > len(best[3])):
                best = (K, rv, tv, inliers.ravel())
        if best is None or len(best[3]) < 10:
            report.update(status='pnp_failed'); reports.append(report); print(report, flush=True); continue
        K, rv, tv, use = best
        def residual(x, take):
            K = np.array([[np.exp(x[0]),0,w/2],[0,np.exp(x[0]),h/2],[0,0,1.]])
            projection = cv2.projectPoints(A[take], x[1:4], x[4:7], K, None)[0][:,0]
            return (projection-B[take]).ravel()
        x0 = np.r_[np.log(K[0,0]), rv.ravel(), tv.ravel()]
        fit = least_squares(residual, x0, args=(use,), loss='soft_l1', f_scale=2.,
                            bounds=(np.r_[np.log(max(h,w)*.2), [-np.inf]*6],
                                    np.r_[np.log(max(h,w)*4), [np.inf]*6]), max_nfev=3000)
        errors = np.linalg.norm(residual(fit.x, np.arange(len(A))).reshape(-1,2), axis=1)
        use = np.flatnonzero(errors < 4.)
        if len(use) >= 12:
            fit = least_squares(residual, fit.x, args=(use,), loss='soft_l1', f_scale=1.5, max_nfev=1000)
        focal = np.exp(fit.x[0]); K = np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1.]])
        errors = np.linalg.norm(residual(fit.x, use).reshape(-1,2), axis=1)
        T = np.eye(4); T[:3,:3] = cv2.Rodrigues(fit.x[1:4])[0]; T[:3,3] = fit.x[4:7]
        spread = np.linalg.svd(A[use]-A[use].mean(0), compute_uv=False)/np.sqrt(len(use))
        report.update(status='metric_pose_candidate', inliers=len(use),
                      median_reprojection_px=float(np.median(errors)), p90_reprojection_px=float(np.percentile(errors,90)),
                      K_assumed_centered_zero_distortion=K.tolist(), T_reference_initial_camera=T.tolist(),
                      matched_spatial_spread_m=spread.tolist(),
                      assumptions='shared rigid bag-body placement; one unknown focal; centered principal point; zero phone distortion; handles excluded')
        np.savez_compressed(root/f'reference_{index}_metric_matches.npz', points_camera=A, photo_uv=B,
                            initial_uv=uv, inlier_indices=use)
        vis = photo.copy()
        predicted = cv2.projectPoints(A[use], fit.x[1:4], fit.x[4:7], K, None)[0][:,0]
        for pixel, target in zip(predicted, B[use]):
            cv2.circle(vis, tuple(np.rint(target).astype(int)), 3, (40,230,40), 1)
            cv2.line(vis, tuple(np.rint(target).astype(int)), tuple(np.rint(pixel).astype(int)), (40,70,230), 1)
        cv2.imwrite(str(root/f'reference_{index}_registration.png'), vis)
        reports.append(report); print(json.dumps(report), flush=True)
    (root/'photo_registrations.json').write_text(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
