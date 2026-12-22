"""Bounded, offline RGB-D association and joint bottle geometry estimation.

No hardware, motion, registration or inferred depth is used here. Every view
uses its own measured joints, intrinsics and consensus depth. Failure is an
explicit request for better evidence, never permission to reuse old geometry.
"""
import hashlib
import json

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from eye_in_hand_toolkit.joint_model import model_pose
from bottle_perception import (cloud_from_frame, fit_table, fit_bottle,
                               _supported_body_bands, _silhouette_height_envelope)


class TargetAssociationFailure(RuntimeError):
    def __init__(self, message, report=None):
        self.report = {**(report or {}), 'passed': False, 'reason': message}
        super().__init__('多视角目标关联未通过：' + message)


class FusionFailure(RuntimeError):
    def __init__(self, message, report=None):
        self.report = {**(report or {}), 'passed': False, 'reason': message}
        super().__init__('多视角瓶体几何未通过：' + message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    default=lambda x: np.asarray(x).tolist()).encode()).hexdigest()


def _voxel_unique(points, size=.0015):
    """Retain actual measurements, not synthesized/interpolated surfaces."""
    points = np.asarray(points, float)
    _, index = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(index)]


def make_evidence(frame, mask, calibration):
    """Snapshot target observations even when no cylinder can yet be fitted."""
    keys = ('color', 'depth_consensus_m', 'camera_matrix', 'distortion', 'joint_deg', 'timestamp_s')
    if any(key not in frame for key in keys):
        raise TargetAssociationFailure('缺少实测关节、相机内参、时间戳或稳定深度')
    f = {key: np.asarray(value).copy() for key, value in frame.items()
         if isinstance(value, (np.ndarray, float, int, list, tuple))}
    depth = np.asarray(f['depth_consensus_m'], float)
    mask = np.asarray(mask, bool).copy()
    q = np.asarray(f['joint_deg'], float)
    k = np.asarray(f['camera_matrix'], float)
    distortion = np.asarray(f['distortion'], float)
    stamp = float(f['timestamp_s'])
    if (depth.ndim != 2 or mask.shape != depth.shape or f['color'].shape[:2] != depth.shape
            or q.shape != (6,) or not np.isfinite(q).all() or not np.isfinite(stamp)
            or k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.isfinite(distortion).all() or distortion.size not in (4, 5, 8, 12, 14)):
        raise TargetAssociationFailure('视图数据尺寸或实测相机/关节参数无效')
    ys, xs = np.where(mask)
    if len(xs) < 100 or min(xs.min(), ys.min()) < 3 or xs.max() >= depth.shape[1]-3 or ys.max() >= depth.shape[0]-3:
        raise TargetAssociationFailure('瓶体掩膜不完整，不能跨视角关联')
    try:
        transform = model_pose(q, calibration['robot_model']) @ np.asarray(calibration['T_gripper_camera'], float)
    except (KeyError, ValueError) as error:
        raise TargetAssociationFailure('手眼标定或关节模型无效') from error
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(transform[:3, :3]) < .99):
        raise TargetAssociationFailure('相机位姿不是有效刚体变换')
    f['depth'] = depth.copy()  # Never fallback to raw depth or fill holes.
    points, uv = cloud_from_frame(f, transform, stride=2)
    px = uv.astype(int)
    try:
        table = fit_table(points[~mask[px[:, 1], px[:, 0]]])
    except RuntimeError as error:
        raise TargetAssociationFailure('稳定深度不足以验证桌面：' + str(error)) from error
    height = points @ np.asarray(table['normal']) + table['offset']
    # The semantic mask identifies the target; the historical XY scene-search
    # crop must not discard an already selected bottle in a new camera pose.
    selected = mask[px[:, 1], px[:, 0]] & (height > .012) & (height < .36)
    points = _voxel_unique(points[selected])
    if len(points) < 80:
        raise TargetAssociationFailure('瓶身稳定深度不足80个独立体素，不能关联目标')
    digest = _digest({key: calibration[key] for key in ('robot_model', 'T_gripper_camera', 'camera_matrix', 'distortion')
                      if key in calibration})
    image_digest = hashlib.sha256(np.ascontiguousarray(f['color']).tobytes()
                                  + np.ascontiguousarray(depth).tobytes()).hexdigest()
    return {'frame': f, 'mask': mask, 'points_base': points, 'T_base_camera': transform,
            'table': table, 'calibration_digest': digest, 'timestamp_s': stamp,
            'q_deg': q.tolist(), 'frame_digest': image_digest,
            'bbox': [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            'point_count': len(points), 'depth_source': 'depth_consensus_m', 'voxel_size_m': .0015}


def _project(points, evidence):
    transform = evidence['T_base_camera']
    camera = (np.asarray(points) - transform[:3, 3]) @ transform[:3, :3]
    f = evidence['frame']
    uv = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), f['camera_matrix'],
                           f['distortion'])[0].reshape(-1, 2)
    return uv, camera[:, 2]


def _projection_agreement(source, target):
    uv, z = _project(source['points_base'], target)
    valid = np.isfinite(uv).all(1) & (z > .05)
    xy = np.rint(np.nan_to_num(uv, nan=-1, posinf=-1, neginf=-1)).astype(int)
    h, w = target['mask'].shape
    inside = valid & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    selected = np.flatnonzero(inside)
    expanded = cv2.dilate(target['mask'].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hits = expanded[xy[selected, 1], xy[selected, 0]]
    coverage = float(hits.sum() / max(1, len(z)))
    selected = selected[hits]
    observed = target['frame']['depth_consensus_m'][xy[selected, 1], xy[selected, 0]]
    good = np.isfinite(observed) & (observed > .05) & (observed < 1.2)
    residual = observed[good] - z[selected][good]
    # A new visible side may occlude old surface points. Do not align it via ICP.
    visible = residual >= -.006
    close = abs(residual[visible]) <= .008
    return {'mask_projection_fraction': coverage, 'valid_overlap_points': int(visible.sum()),
            'depth_agreement_fraction': float(close.mean()) if len(close) else 0.,
            'occluded_points': int((~visible).sum())}


def _feature_world_points(evidence, uv):
    f = evidence['frame']; depth = f['depth_consensus_m']; h, w = depth.shape
    values = []
    for u, v in np.asarray(uv):
        x, y = int(round(u)), int(round(v))
        if not (2 <= x < w-2 and 2 <= y < h-2) or not evidence['mask'][y-2:y+3, x-2:x+3].all():
            values.append(np.nan); continue
        patch = depth[y-2:y+3, x-2:x+3]
        good = patch[np.isfinite(patch) & (patch > .05) & (patch < 1.2)]
        values.append(float(np.median(good)) if len(good) >= 15 and np.ptp(good) <= .010 else np.nan)
    rays = cv2.undistortPoints(np.asarray(uv, np.float32)[:, None], f['camera_matrix'],
                              f['distortion']).reshape(-1, 2)
    camera = np.c_[rays, np.ones(len(rays))] * np.asarray(values)[:, None]
    transform = evidence['T_base_camera']
    return camera @ transform[:3, :3].T + transform[:3, 3]


def _feature_agreement(reference, new):
    sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=.01)
    features = []
    for evidence in (reference, new):
        color = evidence['frame']['color']
        grey = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY) if color.ndim == 3 else color
        features.append(sift.detectAndCompute(grey, evidence['mask'].astype(np.uint8)*255))
    (ka, da), (kb, db) = features
    if da is None or db is None or min(len(ka), len(kb)) < 8:
        raise TargetAssociationFailure('瓶身纹理不足，不能确认换视角期间目标未移动')
    matcher = cv2.BFMatcher()
    def matches(a, b):
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(a, b, k=2)
                if len(pair) == 2 and pair[0].distance < .70*pair[1].distance}
    forward, backward = matches(da, db), matches(db, da)
    pairs = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    if len(pairs) < 8:
        raise TargetAssociationFailure('瓶身互匹配特征不足8点，不能排除目标移动')
    pa = _feature_world_points(reference, [ka[a].pt for a, _ in pairs])
    pb = _feature_world_points(new, [kb[b].pt for _, b in pairs])
    good = np.isfinite(pa).all(1) & np.isfinite(pb).all(1)
    pa, pb = pa[good], pb[good]
    if len(pa) < 8:
        raise TargetAssociationFailure('匹配瓶身特征缺少稳定实测深度，不能确认目标未移动')
    errors = np.linalg.norm(pa-pb, axis=1)
    spread = np.linalg.svd(pa-pa.mean(0), compute_uv=False) / np.sqrt(len(pa))
    report = {'method': 'mutual_sift_measured_world_points_no_registration', 'matched_points': len(pa),
              'median_error_mm': float(np.median(errors)*1000),
              'p90_error_mm': float(np.percentile(errors, 90)*1000),
              'second_spatial_spread_mm': float(spread[1]*1000)}
    if spread[1] < .003 or np.median(errors) > .0025 or np.percentile(errors, 90) > .008:
        raise TargetAssociationFailure('瓶身世界坐标特征不一致或覆盖不足，可能目标移动', report)
    return report


def associate_views(reference, new):
    """Confirm one stationary target without aligning away object movement."""
    report = {'reference_timestamp_s': reference['timestamp_s'], 'new_timestamp_s': new['timestamp_s']}
    def reject(reason):
        raise TargetAssociationFailure(reason, report)
    if reference['calibration_digest'] != new['calibration_digest']:
        reject('手眼标定或关节模型已变化')
    if new['timestamp_s'] <= reference['timestamp_s'] or new['frame_digest'] == reference['frame_digest']:
        reject('时间戳不递增或重复帧，不能作为新视角')
    baseline = float(np.linalg.norm(reference['T_base_camera'][:3, 3]-new['T_base_camera'][:3, 3]))
    report['camera_baseline_m'] = baseline
    max_baseline = float(reference.get('association_max_baseline_m', .15))
    if not np.isfinite(max_baseline) or max_baseline < .15:
        reject('新视角关联的光心位移范围无效')
    report['maximum_camera_baseline_m'] = max_baseline
    if not .005 <= baseline <= max_baseline:
        reject(f'相机光心位移不在5–{max_baseline*1000:.0f}mm内，不是有效的新视角')
    a, b = reference['table'], new['table']
    angle = float(np.degrees(np.arccos(np.clip(np.dot(a['normal'], b['normal']), -1, 1))))
    center = np.mean(np.r_[reference['points_base'], new['points_base']], axis=0)
    plane_error = float(abs(center @ (np.asarray(a['normal'])-b['normal']) + a['offset']-b['offset']))
    report.update(table_normal_difference_deg=angle, table_height_difference_m=plane_error)
    if angle > 2 or plane_error > .003:
        reject('两视图桌面不一致，不能融合不同坐标系或场景')
    reports = [_projection_agreement(reference, new), _projection_agreement(new, reference)]
    report['reprojection'] = reports
    if any(p['mask_projection_fraction'] < .90 or p['valid_overlap_points'] < 40
           or p['depth_agreement_fraction'] < .75 for p in reports):
        reject('瓶体掩膜重投影或可见表面深度不一致')
    overlaps = []
    for source, target in ((reference, new), (new, reference)):
        distance = cKDTree(target['points_base']).query(source['points_base'])[0]
        overlaps.append(float(np.mean(distance < .008)))
    report['surface_overlap_fractions'] = overlaps
    if min(overlaps) < .60:
        reject('实测瓶身三维重叠不足，可能目标移动或掺入背景')
    try:
        report['features'] = _feature_agreement(reference, new)
    except TargetAssociationFailure as error:
        report['features'] = error.report
        reject(str(error))
    report['passed'] = True
    return report


def select_associated_bottle(reference,frame,bottles,masks,calibration,cancel=lambda:None):
    """Select exactly the original physical bottle before fitting its geometry."""
    matches=[];reports=[]
    for bottle in bottles:
        cancel()
        row={'id':bottle.get('id'),'mask_key':bottle['mask_key']}
        try:
            if bottle.get('mask_score',0)<.7:
                raise TargetAssociationFailure('补拍目标分割质量不足')
            evidence=make_evidence(frame,masks[bottle['mask_key']],calibration)
            cancel()
            association=associate_views(reference,evidence)
        except TargetAssociationFailure as error:
            row.update(passed=False,reason=str(error),diagnostics=error.report)
        else:
            row.update(passed=True,association=association)
            matches.append((bottle,association))
        reports.append(row)
    cancel()
    if len(matches)!=1:
        raise TargetAssociationFailure('补拍画面未唯一关联到原瓶子',
            {'matched_targets':len(matches),'candidates':reports})
    bottle,association=matches[0]
    return bottle,{'selected_id':bottle.get('id'),'selected_mask_key':bottle['mask_key'],
                   'association':association,'candidates':reports}


def _balanced_unique_points(evidences):
    """Assign shared voxels once, then equal-size view subsets for joint fitting."""
    owners = {}
    for i, evidence in enumerate(evidences):
        for p in _voxel_unique(evidence['points_base']):
            owners.setdefault(tuple(np.floor(p/.0015).astype(np.int64)), []).append((i, p))
    buckets = [[] for _ in evidences]
    rng = np.random.default_rng(126)
    keys = list(owners); rng.shuffle(keys)
    for key in keys:
        i, point = min(owners[key], key=lambda item: len(buckets[item[0]]))
        buckets[i].append(point)
    count = min(2000, *(len(bucket) for bucket in buckets))
    if count < 80:
        raise FusionFailure('去除重复体素后每视角独立支持不足80点')
    balanced = [np.asarray(bucket)[rng.choice(len(bucket), count, replace=False)] for bucket in buckets]
    return np.concatenate(balanced), {'unique_voxels': len(owners), 'points_per_view': count,
                                      'fit_points': count*len(evidences), 'voxel_size_m': .0015}


def _joint_silhouette_refine(evidences, geometry, cancel):
    """One common cylinder, simultaneously constrained by every real view."""
    bottom = np.asarray(geometry['bottom_center_m']); axis = np.asarray(geometry['axis'])
    height = float(geometry['height_m'])
    e1 = np.cross(axis, [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    angles = np.linspace(0, 2*np.pi, 180, endpoint=False)
    circle = np.cos(angles)[:, None]*e1 + np.sin(angles)[:, None]*e2
    constraints = []
    for evidence in evidences:
        cancel(); mask = evidence['mask']; h = mask.shape[0]
        rows, left, right = [], [], []
        for y in range(h):
            xs = np.where(mask[y])[0]
            if len(xs) > 12:
                rows.append(y); left.append(xs.min()); right.append(xs.max())
        if len(rows) < 35:
            raise FusionFailure('某视角完整瓶身RGB轮廓不足35行')
        widths = np.asarray(right)-left+1
        usable = np.zeros(h, bool)
        for y, l, r, width in zip(rows, left, right, widths):
            usable[y] = width >= .8*np.percentile(widths, 75) and mask[y, l:r+1].mean() > .9
        levels = np.linspace(.3, .70, 10)*height
        def endpoints(levels, center, radius):
            points = center + levels[:, None, None]*axis + radius*circle[None, :, :]
            uv, z = _project(points.reshape(-1, 3), evidence)
            uv = uv.reshape(len(levels), 180, 2)
            ends = np.concatenate([uv[np.arange(len(levels)), uv[:, :, 0].argmin(1)],
                                   uv[np.arange(len(levels)), uv[:, :, 0].argmax(1)]])
            return ends, float(np.median(z))
        ends, _ = endpoints(levels, bottom, geometry['radius_m'])
        floors, ceils = np.floor(ends[:, 1]).astype(int), np.ceil(ends[:, 1]).astype(int)
        supported = (floors >= 0) & (ceils < h)
        supported &= usable[np.clip(floors, 0, h-1)] & usable[np.clip(ceils, 0, h-1)]
        levels = levels[supported[:len(levels)] & supported[len(levels):]]
        if len(levels) < 4 or np.ptp(levels) < .020:
            raise FusionFailure('某视角完整可见直筒段不足，不能外推被遮挡轮廓')
        points = evidence['points_base']; along = (points-bottom)@axis
        body = points[(along > .25*height) & (along < .72*height)]
        if len(body) < 40:
            raise FusionFailure('某视角瓶身深度不足，不能只凭RGB轮廓参与融合')
        constraints.append((evidence, np.asarray(rows), np.asarray(left), np.asarray(right), usable, levels, body))
    def residual(v, details=False):
        cancel(); center = bottom + np.r_[v[:2], 0.]; result, reports = [], []
        for evidence, rows, left, right, usable, levels, body in constraints:
            points = center + levels[:, None, None]*axis + v[2]*circle[None, :, :]
            uv, z = _project(points.reshape(-1, 3), evidence); uv = uv.reshape(len(levels), 180, 2)
            count = len(levels)
            ends = np.concatenate([uv[np.arange(count), uv[:, :, 0].argmin(1)], uv[np.arange(count), uv[:, :, 0].argmax(1)]])
            target = np.r_[np.interp(ends[:count, 1], rows, left), np.interp(ends[count:, 1], rows, right)]
            errors = (ends[:, 0]-target)*np.median(z)/evidence['frame']['camera_matrix'][0, 0]
            delta = body-center; depth = np.linalg.norm(delta-np.outer(delta@axis, axis), axis=1)-v[2]
            result.extend([depth/np.sqrt(len(depth)), errors*2/np.sqrt(len(errors))])
            if details:
                floors, ceils = np.floor(ends[:, 1]).astype(int), np.ceil(ends[:, 1]).astype(int)
                h = len(usable)
                support = (floors >= 0) & (ceils < h)
                support &= usable[np.clip(floors, 0, h-1)] & usable[np.clip(ceils, 0, h-1)]
                reports.append({'timestamp_s': evidence['timestamp_s'], 'silhouette_rms_mm': float(np.sqrt(np.mean(errors**2))*1000),
                                'depth_agreement_fraction': float(np.mean(abs(depth) < .003)),
                                'refined_depth_rms_mm': float(np.sqrt(np.mean(np.minimum(abs(depth), .01)**2))*1000),
                                'visible_cross_sections': count, 'edges_supported': bool(support.all())})
        return reports if details else np.concatenate(result)
    fit = least_squares(residual, [0, 0, geometry['radius_m']], bounds=([-.02, -.02, .012], [.02, .02, .05]),
                        loss='soft_l1', f_scale=.0004, max_nfev=100)
    reports = residual(fit.x, True)
    if not fit.success or any(row['silhouette_rms_mm'] > 1.5 or row['depth_agreement_fraction'] < .75
                              or not row['edges_supported'] for row in reports):
        raise FusionFailure('共同瓶径不能同时解释所有视图的RGB轮廓与实测深度', {'views': reports})
    result = dict(geometry); shift = np.r_[fit.x[:2], 0.]
    for key in ('bottom_center_m', 'top_center_m', 'grip_center_m'):
        result[key] = (np.asarray(result[key])+shift).tolist()
    result.update(radius_m=float(fit.x[2]), required_opening_m=float(2*fit.x[2]+.020),
                  fits_gripper=bool(2*fit.x[2]+.020 <= .070),
                  silhouette_rms_mm=max(row['silhouette_rms_mm'] for row in reports),
                  refined_depth_rms_mm=max(row['refined_depth_rms_mm'] for row in reports),
                  depth_only_radius_m=geometry['radius_m'])
    return result, reports


def fuse_views(evidences, cancel=lambda: None, *, require_body_coverage=True,require_fit_quality=True):
    """Return (geometry, serializable diagnostics); accept only 2–3 safe views."""
    if not isinstance(require_body_coverage,(bool,np.bool_)):
        raise ValueError('瓶身可见覆盖检查开关必须为布尔值')
    if not 2 <= len(evidences) <= 3:
        raise FusionFailure('联合测量仅接受2–3个有限新视角')
    report = {'view_count': len(evidences), 'associations': []}
    for i, evidence in enumerate(evidences):
        for reference in evidences[:i]:
            cancel(); report['associations'].append(associate_views(reference, evidence))
    cancel(); points, sampling = _balanced_unique_points(evidences); report['sampling'] = sampling
    try:
        fit_options=({'require_body_coverage':False} if not require_body_coverage else {})
        if not require_fit_quality:fit_options['require_fit_quality']=False
        geometry = fit_bottle(points, evidences[0]['table'], **fit_options)
    except RuntimeError as error:
        raise FusionFailure(str(error), report) from error
    # A cancellation raised inside the optimizer must never become a retryable
    # geometry failure. The geometric helper already raises FusionFailure.
    geometry, report['view_geometry'] = _joint_silhouette_refine(evidences, geometry, cancel)
    try:
        envelopes = [_silhouette_height_envelope(e['frame'], e['T_base_camera'], e['mask'], geometry) for e in evidences]
        lower = max(e['height_lower_bound_m'] for e in envelopes)
        upper = min(e['height_upper_bound_m'] for e in envelopes)
        if lower > upper+.003 or geometry['height_m'] > upper+.003:
            raise FusionFailure('各视图瓶高包络与实测深度冲突', {'height_envelopes': envelopes})
        geometry['height_m'] = max(geometry['height_m'], lower)
        geometry['collision_height_m'] = max(e['height_upper_bound_m'] for e in envelopes)
        geometry['height_estimation'] = {'method': 'multiview_rgb_height_envelopes', 'views': envelopes,
                                         'height_lower_bound_m': lower, 'height_upper_bound_m': geometry['collision_height_m']}
        geometry['top_center_m'] = (np.asarray(geometry['bottom_center_m']) + geometry['height_m']*np.asarray(geometry['axis'])).tolist()
        bands, evidence = _supported_body_bands(points, geometry)
        if not bands:
            raise FusionFailure('融合后仍无真实深度支持的20mm夹持带')
        geometry.update(grip_centers_m=bands, grip_band_evidence=evidence,
                        table=evidences[-1]['table'], bbox=evidences[-1]['bbox'],
                        timestamp_s=evidences[-1]['timestamp_s'], selection='multiview_same_stationary_bottle',
                        measurement_source='joint_rgbd_multiview_no_registration',
                        multiview_count=len(evidences), silhouette_diagnostics=report['view_geometry'])
    except FusionFailure:
        raise
    except RuntimeError as error:
        raise FusionFailure(str(error), report) from error
    cancel(); report['passed'] = True
    return geometry, report
