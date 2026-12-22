"""Fixed-view table selection and fail-closed observation policy; offline only."""
import json
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'examples/piper_samples')]
import bottle_perception as perception
import bottle_pick as pick


ROI = [100, 100, 200, 200]
POLICY = 'tilted_plane_envelope'


def table_points(*, count=900, tilt_deg=6., offset=0., y_width=.30):
    rng = np.random.default_rng(20260922)
    xy = rng.uniform([.55, .10], [.85, .10 + y_width], (count, 2))
    angle = np.radians(tilt_deg)
    return np.c_[xy, -(np.sin(angle) * xy[:, 0] + offset) / np.cos(angle)]


def sampled_scene(monkeypatch, inside, outside):
    points = np.r_[inside, outside]
    uv = np.r_[np.tile([150, 150], (len(inside), 1)),
               np.tile([350, 300], (len(outside), 1))]
    monkeypatch.setattr(perception, 'cloud_from_frame', lambda *args: (points, uv))
    return {'depth': np.zeros((530, 848)), 'timestamp_s': 123.}


def test_roi_uses_only_selected_table_pixels_but_keeps_object_points_outside_roi(monkeypatch):
    table = table_points()
    rng = np.random.default_rng(43)
    competing = rng.uniform([.75, .10, .11], [.85, .40, .11], (1500, 3))
    x, y = np.meshgrid(np.linspace(.40, .42, 15), np.linspace(.10, .12, 12))
    target = np.c_[x.ravel(), y.ravel(), np.full(x.size, .10)]
    frame = sampled_scene(monkeypatch, table, np.r_[competing, target])
    measured = []

    def fit_object(points, fitted_table, minimum_points=150):
        assert minimum_points == 150  # No semantic mask: retain the old floor.
        measured.append(points.copy())
        return {'height_m': .17, 'body_rms_mm': 0.}

    monkeypatch.setattr(perception, 'fit_bottle', fit_object)
    monkeypatch.setattr(perception, 'refine_silhouette', lambda f, t, p, g, *args: (g, None))
    with pytest.raises(RuntimeError, match='倾角、高度或残差'):
        perception.measure_scene(frame, np.eye(4), table_candidate_policy=POLICY)

    result = perception.measure_scene(frame, np.eye(4), table_candidate_policy=POLICY,
                                      table_roi_px=ROI)

    assert len(result['objects']) == 1 and result['rejected'] == []
    assert len(measured) == 1
    np.testing.assert_allclose(measured[0], target)
    fitted = result['table']
    assert fitted['sampling_roi_px'] == ROI
    assert fitted['sampling_points'] == fitted['candidate_points'] == len(table)
    assert fitted['points'] >= 100 and fitted['inlier_fraction'] >= .30
    assert fitted['rms_mm'] <= 2. and abs(fitted['offset']) <= .06
    assert fitted['normal'][2] >= np.cos(np.radians(12))
    assert fitted['support_spans_m'][0] >= .04 and fitted['support_spans_m'][1] >= .10


@pytest.mark.parametrize('settings,message', [
    ({'count': 99}, '缺少足够桌面深度'),
    ({'tilt_deg': 14.}, '平面拟合不可靠'),
    ({'tilt_deg': 0., 'offset': .075}, '倾角、高度或残差'),
    ({'y_width': .015}, '有效覆盖不足'),
])
def test_roi_cannot_bypass_table_acceptance_or_borrow_off_roi_support(monkeypatch, settings, message):
    frame = sampled_scene(monkeypatch, table_points(**settings), table_points())
    with pytest.raises(RuntimeError, match=message):
        perception.measure_scene(frame, np.eye(4), table_candidate_policy=POLICY,
                                 table_roi_px=ROI)


@pytest.mark.parametrize('roi', [
    [-1, 0, 20, 20], [0, 0, 0, 20], [20, 0, 10, 20],
    [0, 0, 849, 20], [0, 0, 20, 531], [0, 0, 20.5, 20],
    [0, 0, float('nan'), 20], [0, 0, 20],
])
def test_invalid_table_roi_is_rejected_before_plane_fit(monkeypatch, roi):
    frame = sampled_scene(monkeypatch, table_points(), np.empty((0, 3)))
    monkeypatch.setattr(perception, 'fit_table', lambda *args, **kwargs: pytest.fail('invalid ROI reached plane fitting'))
    with pytest.raises(ValueError, match='整数矩形'):
        perception.measure_scene(frame, np.eye(4), table_roi_px=roi)


def test_fixed_pixel_roi_rejects_pose_mismatch_before_inference_or_frame_publication(monkeypatch, tmp_path):
    expected = np.array([30., 60., -75., 0., 30., 0.])
    actual = expected.copy(); actual[0] += .401
    frame = {'joint_deg': actual}
    client = SimpleNamespace(analyze=lambda *args: pytest.fail('pose mismatch reached inference'))
    monkeypatch.setattr(pick, 'save_frame', lambda *args: pytest.fail('pose mismatch published a frame'))
    config = {'bottle_table_roi_px': ROI, 'observe_joint_deg': expected.tolist()}
    with pytest.raises(RuntimeError, match='标定观察位'):
        pick.recognize(frame, tmp_path, client, config, None, threading.Event())


@pytest.mark.parametrize('configured', [False, True])
def test_recognition_forwards_opt_in_table_settings_and_preserves_default_call(monkeypatch, tmp_path, configured):
    q = np.array([30., 60., -75., 0., 30., 0.])
    frame = {'joint_deg': q, 'color': np.zeros((530, 848, 3), np.uint8)}
    mask = np.zeros((530, 848), bool); mask[210:300, 310:360] = True
    selected = {'category': 'bottle', 'bbox': [310, 210, 360, 300],
                'mask_key': 'target', 'mask_score': .99, 'score': .9}
    client = SimpleNamespace(analyze=lambda *args: {'objects': [selected], 'masks_path': 'fake'})
    monkeypatch.setattr(pick.np, 'load', lambda *args, **kwargs: nullcontext({'target': mask}))
    monkeypatch.setattr(pick, 'save_frame', lambda *args: None)
    monkeypatch.setattr(pick, 'publish', lambda *args, **kwargs: None)
    monkeypatch.setattr(pick, 'write_json', lambda *args: None)
    monkeypatch.setattr(pick, 'draw_detection', lambda image, *args: image)
    monkeypatch.setattr(pick.cv2, 'imwrite', lambda *args: True)
    monkeypatch.setattr(pick.guard, 'camera', lambda *args: np.eye(4))
    captured = {}

    def measure(*args, object_mask, **kwargs):
        captured.update(kwargs)
        np.testing.assert_array_equal(object_mask, mask)
        return {'objects': [{'accepted': True}], 'rejected': []}

    monkeypatch.setattr(pick, 'measure_scene', measure)
    monkeypatch.setattr(pick, 'finish_bottle_recognition', lambda f, g, *args: g)
    config = ({'observe_joint_deg': q.tolist(), 'bottle_table_roi_px': ROI,
               'bottle_table_candidate_policy': POLICY} if configured else {})
    result=pick.recognize(frame, tmp_path, client, config, None, threading.Event())
    assert result['accepted'] is True
    assert result['target_selection']['status']=='geometry_ready'
    assert captured == ({'table_roi_px': ROI, 'table_candidate_policy': POLICY} if configured else {})


@pytest.mark.parametrize('failure_kind', ['semantic', 'geometry'])
@pytest.mark.parametrize('execute', [False, True])
def test_fixed_observation_mode_never_moves_or_recaptures_after_detection_failure(monkeypatch, tmp_path, failure_kind, execute):
    frame = {'joint_deg': np.zeros(6)}
    error = (pick.NoBottleDetected('missing bottle') if failure_kind == 'semantic' else
             pick.BottleGeometryFailure({'objects': [], 'rejected': [
                 {'reason': 'insufficient depth', 'retryable': True}]},
                 frame, np.ones((4, 4)), {'bbox': [0, 0, 3, 3]}))
    calls = []

    def recognize(*args, **kwargs):
        calls.append(True)
        raise error

    def forbidden(*args, **kwargs):
        pytest.fail('fixed observation mode attempted a retry or movement')

    monkeypatch.setattr(pick, 'recognize', recognize)
    monkeypatch.setattr(pick, 'recover_bottle_geometry', forbidden)
    monkeypatch.setattr(pick, 'plan_detection_view_raise', forbidden)
    arm = SimpleNamespace(capture=forbidden, go=forbidden, event=forbidden)
    config = {'allow_observation_reposition': False,
              'bottle_active_perception': {'enabled': True, 'max_extra_views': 2}}
    with pytest.raises(type(error)) as raised:
        pick.recognize_with_view_retry(arm, frame, frame['joint_deg'], tmp_path, None,
                                      config, None, threading.Event(), execute=execute)
    assert raised.value is error and calls == [True]
    assert not (tmp_path / 'view_retry.json').exists()


@pytest.mark.parametrize('value', [0, 1, 'false', 'true', None, [], {}])
def test_observation_reposition_config_requires_a_real_boolean(tmp_path, value):
    config = json.loads(pick.CONFIG.read_text())
    config['allow_observation_reposition'] = value
    path = tmp_path / 'config.json'; path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='开关必须为布尔值'):
        pick.load_config(path)


@pytest.mark.parametrize('roi,observation', [
    ([0, 0, 849, 530], True), ([0, 0, 848, 531], True),
    ([0, 0, 848.5, 530], True), (ROI, False),
])
def test_fixed_roi_config_requires_valid_image_bounds_and_observation(tmp_path, roi, observation):
    config = json.loads(pick.CONFIG.read_text())
    config['bottle_table_roi_px'] = roi
    if not observation:
        config.pop('observe_joint_deg', None)
    path = tmp_path / 'config.json'; path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='标定观察位'):
        pick.load_config(path)
