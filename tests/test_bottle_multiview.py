"""Offline renderer: real ray/surface depths, distinct poses, fixed texture."""
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
import bottle_multiview as mv


def render(dx=0., stamp=1., object_dx=0., radius=.030):
    h, w = 480, 640
    k = np.array([[650., 0, w/2], [0, 650., h/2], [0, 0, 1.]])
    origin = np.array([.38+dx, -.40, .22])
    forward = np.array([.38, 0., .085])-origin; forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    transform = np.eye(4); transform[:3, :3] = np.c_[right, down, forward]; transform[:3, 3] = origin
    y, x = np.mgrid[:h, :w]
    rays = np.stack([(x-k[0, 2])/k[0, 0], (y-k[1, 2])/k[1, 1], np.ones((h, w))], axis=-1) @ transform[:3, :3].T
    table = -origin[2]/rays[..., 2]
    center = np.array([.38+object_dx, 0.]); delta = origin[:2]-center
    a = (rays[..., :2]**2).sum(-1); b = 2*(rays[..., :2]*delta).sum(-1)
    c = delta@delta-radius**2
    disc = b*b-4*a*c
    depth = (-b-np.sqrt(np.maximum(disc, 0)))/(2*a)
    z = origin[2]+depth*rays[..., 2]
    side = (disc >= 0) & (depth > .05) & (z > 0) & (z < .170)
    cap = (.170-origin[2])/rays[..., 2]
    cap_xy = origin[:2]+cap[..., None]*rays[..., :2]
    top = (cap > .05) & (np.linalg.norm(cap_xy-center, axis=-1) < radius)
    top &= ~side | (cap < depth)
    mask = side | top
    depth = np.where(top, cap, np.where(side, depth, table))
    depth[(depth <= .05) | (depth >= 1.2)] = 0
    point = origin+depth[..., None]*rays
    theta = np.arctan2(point[..., 1], point[..., 0]-center[0])
    texture = np.random.default_rng(5).integers(0, 255, (512, 512), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), .8)
    texture = cv2.resize(texture, (1024, 1024))
    u = np.mod((theta+np.pi)/(2*np.pi)*1024, 1024).astype(np.float32)
    v = np.clip(point[..., 2]/.170*1023, 0, 1023).astype(np.float32)
    color = np.full((h, w, 3), 180, np.uint8)
    paint = cv2.remap(texture, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    paint = np.clip((paint.astype(float)-128)*3+128, 0, 255).astype(np.uint8)
    color[side] = np.repeat(paint[..., None], 3, axis=-1)[side]; color[top] = 100
    return {'color': color, 'depth': depth.copy(), 'depth_consensus_m': depth,
            'camera_matrix': k, 'distortion': np.zeros(5),
            'joint_deg': np.array([dx, 0, 0, 0, 0, 0]), 'timestamp_s': stamp}, mask, transform


def sparse_measured_view(monkeypatch, arc_deg=120.):
    """Measured surface support concentrated around a visible contact band."""
    import bottle_perception as perception
    radius=.018
    frame,mask,transform=render(radius=radius)
    angle,height=np.meshgrid(np.radians(np.linspace(-arc_deg/2,arc_deg/2,6)),
                             np.linspace(.067,.109,15))
    points=np.c_[.38+radius*np.sin(angle.ravel()),
                 -radius*np.cos(angle.ravel()),height.ravel()]
    points=np.r_[points,[[.38,-radius,z] for z in np.arange(.018,.067,.008)],
                 [[.38,-radius,z] for z in np.r_[np.arange(.117,.17,.008),.17]]]
    camera_points=(points-transform[:3,3])@transform[:3,:3]
    uv=cv2.projectPoints(camera_points,np.zeros(3),np.zeros(3),
                         frame['camera_matrix'],frame['distortion'])[0].reshape(-1,2).round().astype(int)
    monkeypatch.setattr(perception,'cloud_from_frame',lambda *args:(points,uv))
    monkeypatch.setattr(perception,'fit_table',lambda *args:{'normal':[0,0,1],'offset':0.})
    return frame,mask,transform


def test_small_projection_with_sound_geometry_can_produce_a_measured_grip(monkeypatch):
    import bottle_perception as perception
    frame,mask,transform=sparse_measured_view(monkeypatch)
    # Without a selected object, the 105-point cloud must still fail closed.
    with pytest.raises(perception.BottleGeometryError) as caught:
        perception.measure_scene(frame,transform)
    assert caught.value.reason_code=='target_depth_insufficient'
    result=perception.measure_scene(frame,transform,object_mask=mask,
                                    verified_height_bounds_m=[.160,.180])
    assert result['point_count']==105 and result['rejected']==[]
    geometry,=result['objects']
    assert geometry['body_points']<100  # No second fixed 100-point gate.
    assert geometry['radius_m']==pytest.approx(.018,abs=.001)
    assert geometry['height_m']==pytest.approx(.170,abs=.003)
    assert geometry['grip_centers_m'] and geometry['grip_band_evidence']
    assert geometry['silhouette_diagnostics']['depth_agreement_fraction']>=.75
    assert result['mask_filter']['acceptance_mode']=='adaptive_sparse_depth'
    # A raw frame alone cannot claim temporal support for sparse depth.
    del frame['depth_consensus_m']
    with pytest.raises(perception.BottleGeometryError) as caught:
        perception.measure_scene(frame,transform,object_mask=mask)
    assert caught.value.diagnostics['minimum_points']==150


def test_sparse_depth_cannot_replace_missing_bottle_wall_curvature(monkeypatch):
    import bottle_perception as perception
    frame,mask,transform=sparse_measured_view(monkeypatch,arc_deg=30.)
    result=perception.measure_scene(frame,transform,object_mask=mask,
                                    verified_height_bounds_m=[.160,.180])
    assert result['point_count']==105 and not result['objects']
    assert any('arc_coverage' in row['diagnostics'].get('violated_checks',[])
               for row in result['rejected'])


@pytest.fixture
def pair(monkeypatch):
    values = [render(0, 1), render(.025, 2)]
    poses = {float(frame['joint_deg'][0]): transform for frame, _, transform in values}
    monkeypatch.setattr(mv, 'model_pose', lambda q, _: poses[float(q[0])])
    calibration = {'robot_model': {'kind': 'test'}, 'T_gripper_camera': np.eye(4).tolist()}
    return [mv.make_evidence(frame, mask, calibration) for frame, mask, _ in values]


def test_evidence_only_uses_actual_consensus_depth(pair):
    evidence = pair[0]
    assert evidence['depth_source'] == 'depth_consensus_m'
    assert evidence['point_count'] > 150
    assert np.array_equal(evidence['frame']['depth'], evidence['frame']['depth_consensus_m'])
    assert not np.shares_memory(evidence['mask'], pair[1]['mask'])
    assert evidence['table']['rms_mm'] < .01


def test_stationary_textured_cylinder_association_uses_world_coordinates(pair):
    report = mv.associate_views(*pair)
    assert report['passed']
    assert report['features']['matched_points'] >= 8
    assert report['features']['median_error_mm'] < 2.5
    assert report['camera_baseline_m'] == pytest.approx(.025)
    json.dumps(report)


@pytest.mark.parametrize('require_coverage',[True,False])
@pytest.mark.parametrize('require_quality',[True,False])
def test_joint_fusion_retains_common_geometry_and_measured_bands(pair,require_coverage,require_quality):
    geometry, report = mv.fuse_views(pair,require_body_coverage=require_coverage,
                                    require_fit_quality=require_quality)
    assert geometry['radius_m'] == pytest.approx(.030, abs=.0015)
    assert geometry['height_m'] == pytest.approx(.170, abs=.01)
    assert geometry['grip_centers_m']
    assert len(report['view_geometry']) == 2
    assert all(row['depth_agreement_fraction'] >= .75 for row in report['view_geometry'])
    assert report['sampling']['fit_points'] <= report['sampling']['unique_voxels']
    assert geometry['body_coverage_check']['enabled'] is require_coverage
    assert geometry['fit_quality_check']['enabled'] is require_quality
    json.dumps(geometry); json.dumps(report)


def test_new_view_selects_original_bottle_even_with_another_detection(pair):
    before,after=pair
    bottles=[{'id':'other','mask_key':'other','mask_score':.99},
             {'id':'renamed_original','mask_key':'original','mask_score':.98}]
    masks={'other':np.roll(after['mask'],150,axis=1),'original':after['mask']}
    selected,report=mv.select_associated_bottle(before,after['frame'],bottles,masks,
        {'robot_model':{'kind':'test'},'T_gripper_camera':np.eye(4).tolist()})
    assert selected['id']=='renamed_original'
    assert report['association']['passed']
    assert [row['passed'] for row in report['candidates']]==[False,True]


def test_new_view_cannot_choose_between_two_matching_instances(pair):
    before,after=pair
    bottles=[{'id':str(i),'mask_key':str(i),'mask_score':.99} for i in range(2)]
    masks={str(i):after['mask'] for i in range(2)}
    with pytest.raises(mv.TargetAssociationFailure,match='未唯一关联') as caught:
        mv.select_associated_bottle(before,after['frame'],bottles,masks,
            {'robot_model':{'kind':'test'},'T_gripper_camera':np.eye(4).tolist()})
    assert caught.value.report['matched_targets']==2


def test_known_target_evidence_is_not_clipped_by_legacy_scene_crop(monkeypatch,pair):
    reference=pair[0];transform=reference['T_base_camera'].copy();transform[0,3]+=.4
    monkeypatch.setattr(mv,'model_pose',lambda *a:transform)
    evidence=mv.make_evidence(reference['frame'],reference['mask'],
        {'robot_model':{'kind':'test'},'T_gripper_camera':np.eye(4).tolist()})
    assert len(evidence['points_base'])>=80
    assert np.min(evidence['points_base'][:,0])>.65


def test_associated_selection_propagates_stop_before_processing(pair):
    def stop():raise RuntimeError('operator stop')
    with pytest.raises(RuntimeError,match='operator stop'):
        mv.select_associated_bottle(pair[0],pair[1]['frame'],[{'mask_key':'a'}],{}, {},cancel=stop)


@pytest.mark.parametrize('change,message', [
    ('timestamp', '时间戳'), ('digest', '重复帧'), ('pose', '光心'),
    ('calibration', '标定'), ('table', '桌面'), ('points', '深度|重叠'),
])
def test_invalid_association_never_registration_aligns_away_movement(pair, change, message):
    before, after = copy.deepcopy(pair)
    if change == 'timestamp': after['timestamp_s'] = before['timestamp_s']
    if change == 'digest': after['frame_digest'] = before['frame_digest']
    if change == 'pose': after['T_base_camera'] = before['T_base_camera'].copy()
    if change == 'calibration': after['calibration_digest'] = 'changed'
    if change == 'table': after['table']['offset'] += .015
    if change == 'points': after['points_base'][:, 1] += .025
    with pytest.raises(mv.TargetAssociationFailure, match=message):
        mv.associate_views(before, after)


def test_taught_baseline_extension_preserves_geometric_identity_checks(pair):
    before, after = copy.deepcopy(pair)
    after['T_base_camera'][:3, 3] = before['T_base_camera'][:3, 3] + [.160, 0, 0]
    with pytest.raises(mv.TargetAssociationFailure, match='光心'):
        mv.associate_views(before, after)
    before['association_max_baseline_m'] = .170
    # Permitting a taught baseline must not permit a changed pose with stale
    # depth/image evidence: reprojection still has to agree in world space.
    with pytest.raises(mv.TargetAssociationFailure, match='重投影|深度') as caught:
        mv.associate_views(before, after)
    assert caught.value.report['maximum_camera_baseline_m'] == .170
    assert caught.value.report['reprojection']


def test_shifted_same_size_bottle_refused(monkeypatch, pair):
    frame, mask, transform = render(.025, 3, object_dx=.012)
    monkeypatch.setattr(mv, 'model_pose', lambda *_: transform)
    after = mv.make_evidence(frame, mask, {'robot_model': {'kind': 'test'}, 'T_gripper_camera': np.eye(4).tolist()})
    with pytest.raises(mv.TargetAssociationFailure):
        mv.associate_views(pair[0], after)


def test_no_texture_refused_even_when_cylinder_and_depth_match(pair):
    pair[0]['frame']['color'][:] = 100; pair[1]['frame']['color'][:] = 100
    with pytest.raises(mv.TargetAssociationFailure, match='纹理'):
        mv.associate_views(*pair)


def test_missing_consensus_depth_is_not_replaced_with_raw(monkeypatch):
    frame, mask, transform = render()
    monkeypatch.setattr(mv, 'model_pose', lambda *_: transform)
    frame['depth_consensus_m'][:] = 0
    with pytest.raises(mv.TargetAssociationFailure, match='稳定深度'):
        mv.make_evidence(frame, mask, {'robot_model': {}, 'T_gripper_camera': np.eye(4).tolist()})


def test_frame_without_measured_joint_pose_refused():
    frame, mask, _ = render(); del frame['joint_deg']
    with pytest.raises(mv.TargetAssociationFailure, match='实测关节'):
        mv.make_evidence(frame, mask, {})


def test_balancing_deduplicates_views_instead_of_inflating_confidence(pair):
    points, report = mv._balanced_unique_points(pair)
    assert len(points) == report['points_per_view']*2
    assert len(np.unique(np.floor(points/.0015).astype(int), axis=0)) == len(points)


def test_cancel_propagates_without_fallback(pair):
    class Cancelled(RuntimeError): pass
    def cancel(): raise Cancelled('operator stop')
    with pytest.raises(Cancelled): mv.fuse_views(pair, cancel)


def test_cancel_inside_joint_optimizer_is_not_retryable_geometry(pair):
    class Cancelled(RuntimeError): pass
    calls = 0
    def cancel():
        nonlocal calls
        calls += 1
        if calls >= 5: raise Cancelled('operator stop in joint fit')
    with pytest.raises(Cancelled): mv.fuse_views(pair, cancel)


def test_three_new_views_use_one_common_geometry(monkeypatch, pair):
    frame, mask, transform = render(-.025, 3)
    monkeypatch.setattr(mv, 'model_pose', lambda *_: transform)
    third = mv.make_evidence(frame, mask, {'robot_model': {'kind': 'test'}, 'T_gripper_camera': np.eye(4).tolist()})
    geometry, report = mv.fuse_views([*pair, third])
    assert geometry['radius_m'] == pytest.approx(.030, abs=.0015)
    assert geometry['multiview_count'] == 3
    assert len(report['associations']) == 3
    assert len(report['view_geometry']) == 3


def test_changed_bottle_radius_cannot_fuse_by_same_silhouette_label(monkeypatch, pair):
    frame, mask, transform = render(.025, 3, radius=.038)
    monkeypatch.setattr(mv, 'model_pose', lambda *_: transform)
    changed = mv.make_evidence(frame, mask, {'robot_model': {'kind': 'test'}, 'T_gripper_camera': np.eye(4).tolist()})
    with pytest.raises(mv.TargetAssociationFailure):
        mv.fuse_views([pair[0], changed])


def test_conflicting_silhouette_not_overwritten_by_last_view(pair):
    geometry = mv.fit_bottle(np.concatenate([e['points_base'] for e in pair]), pair[0]['table'])
    pair[0]['mask'] = cv2.dilate(pair[0]['mask'].astype(np.uint8), np.ones((1, 15), np.uint8)) > 0
    with pytest.raises(mv.FusionFailure, match='共同瓶径'):
        mv._joint_silhouette_refine(pair, geometry, lambda: None)


def test_bounded_number_of_views(pair):
    for views in (pair[:1], pair*2):
        with pytest.raises(mv.FusionFailure, match='2–3'):
            mv.fuse_views(views)
