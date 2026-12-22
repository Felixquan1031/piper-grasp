"""RGB-D instance association; saved/constructed arrays only, no devices."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'examples/piper_samples'), str(ROOT/'scripts')]
import bag_pick as bag
from bag_depth_segmentation import refine_bag_depth


def scene():
    depth = np.full((100, 100), .9, np.float32)
    body = np.zeros(depth.shape, bool)
    body[45:90, 15:85] = True
    depth[body] = .46
    handle = np.zeros(depth.shape, bool)
    handle[10:16, 30:70] = True
    handle[16:45, 30:36] = True
    handle[16:45, 64:70] = True
    depth[handle] = .38
    # A box-only SAM result includes the rear surface through the U's hole.
    mixed = np.zeros(depth.shape, bool)
    mixed[10:45, 30:70] = True
    obj = {'id': '1', 'category': 'takeout_bag', 'frame_complete': True,
           'mask_score': .99, 'bbox': [15, 10, 85, 90], 'mask_key': 'bag',
           'parts': [{'kind': 'handle_material', 'bbox': [30, 10, 70, 45],
                      'mask_key': 'handle', 'score': .99, 'mask_score': .99}]}
    return depth, obj, {'bag': body | mixed, 'handle': mixed,
                        'unrelated': np.ones(depth.shape, bool)}, body, handle


def test_depth_separates_rear_bag_inside_handle_and_excludes_it_from_body():
    depth, obj, masks, body, handle = scene()
    original = {key: value.copy() for key, value in masks.items()}
    refined, report = refine_bag_depth(depth, obj, masks)
    np.testing.assert_array_equal(refined['handle'], handle)
    np.testing.assert_array_equal(refined['bag'], body | handle)
    np.testing.assert_array_equal(refined['unrelated'], masks['unrelated'])
    for key in masks:
        np.testing.assert_array_equal(masks[key], original[key])
        assert not np.any(refined[key] & ~masks[key])
    assert report['status'] == 'refined' and report['filled_pixels'] == 0
    assert .46 < report['rear_depth_cutoff_m'] < .9
    assert report['masks']['handle']['removed_rear_pixels'] > 0


def test_nearer_disconnected_handle_legs_survive_body_layer_association():
    depth, obj, masks, _, handle = scene()
    depth[10:16, 30:70] = 0.
    # Even separated by a large depth gap from the body, both real legs stay.
    depth[handle & (depth > 0)] = .25
    refined, _ = refine_bag_depth(depth, obj, masks)
    assert refined['handle'][20:45, 30:36].all()
    assert refined['handle'][20:45, 64:70].all()
    assert not refined['handle'][24:36, 44:56].any()


def test_missing_depth_uses_labels_without_filling_depth_or_handle_hole():
    depth, obj, masks, _, _ = scene()
    depth[24:28, 32:34] = 0.  # missing real strap depth
    depth[24:28, 48:52] = np.nan  # missing rear-surface depth
    original = depth.copy()
    refined, report = refine_bag_depth(depth, obj, masks)
    assert refined['handle'][24:28, 32:34].all()
    assert not refined['handle'][24:28, 48:52].any()
    np.testing.assert_array_equal(depth, original)
    assert report['masks']['handle']['unknown_depth_pixels_retained'] == 8
    assert report['masks']['handle']['removed_unknown_rear_pixels'] == 16


def test_continuous_sloped_foreground_is_preserved_at_different_camera_distance():
    depth, obj, masks, _, _ = scene()
    yy, _ = np.indices(depth.shape)
    depth[masks['bag']] = (.55+yy*.003)[masks['bag']]
    refined, report = refine_bag_depth(depth, obj, masks)
    assert report['status'] == 'unchanged'
    np.testing.assert_array_equal(refined['handle'], masks['handle'])
    np.testing.assert_array_equal(refined['bag'], masks['bag'])


@pytest.mark.parametrize('missing_reference', [False, True])
def test_no_depth_separation_or_reference_keeps_existing_masks(missing_reference):
    depth, obj, masks, _, _ = scene()
    depth[:] = 0. if missing_reference else .55
    refined, report = refine_bag_depth(depth, obj, masks)
    assert report['status'] == 'unchanged'
    np.testing.assert_array_equal(refined['handle'], masks['handle'])
    np.testing.assert_array_equal(refined['bag'], masks['bag'])


def test_lower_body_graphics_are_not_used_as_handle_regions():
    depth, obj, masks, _, _ = scene()
    obj['parts'][0]['bbox'] = [30, 70, 70, 85]
    refined, report = refine_bag_depth(depth, obj, masks)
    assert report['status'] == 'unchanged'
    assert report['reason'] == 'no handle parts'
    np.testing.assert_array_equal(refined['bag'], masks['bag'])


def test_explicit_click_on_rear_surface_does_not_become_a_handle(monkeypatch):
    depth, obj, masks, _, _ = scene()
    frame = {'depth': depth, 'joint_deg': np.zeros(6)}
    monkeypatch.setattr(bag.guard, 'camera', lambda q: np.eye(4))
    monkeypatch.setattr(bag, 'masked_cloud', lambda *args: (np.zeros((100, 3)), None, .99))
    def candidates(*args):pytest.fail('a removed rear-surface click must not generate a grasp')
    monkeypatch.setattr(bag, 'measured_handle_candidates', candidates)
    with pytest.raises(RuntimeError, match='指定点不在提手上'):
        bag.measure_handle(frame, {'objects': [obj]}, masks, [50, 25], bag.load_config(bag.CONFIG))


def test_geometry_uses_cleaned_mask_and_preserves_raw_artifacts_on_later_failure(monkeypatch, tmp_path):
    depth, obj, masks, _, handle = scene()
    raw = tmp_path/'masks.npz'
    np.savez_compressed(raw, **masks)
    frame = {'color': np.zeros((*depth.shape, 3), np.uint8), 'depth': depth,
             'joint_deg': np.zeros(6), 'timestamp_s': np.array(1.)}
    network = {'objects': [obj], 'masks_path': str(raw)}
    seen = []
    monkeypatch.setattr(bag.guard, 'camera', lambda q: np.eye(4))
    monkeypatch.setattr(bag, 'masked_cloud', lambda *args: (np.zeros((100, 3)), None, .99))
    def candidates(frame, mask, *args):
        seen.append(mask.copy())
        return [], ['synthetic later geometry failure']
    monkeypatch.setattr(bag, 'measured_handle_candidates', candidates)
    monkeypatch.setattr(bag, 'publish', lambda *args, **kw: None)
    drawn = []
    def draw(image, objects, path):
        drawn.append(Path(path))
        return image
    monkeypatch.setattr(bag, 'draw_detection', draw)
    class Client:
        def analyze(self, *args):return network
    with pytest.raises(RuntimeError, match='synthetic later geometry failure'):
        bag.recognize(frame,tmp_path,Client(),
                      {**bag.load_config(bag.CONFIG),'bag_perception':'whole-bag'},None,lambda:None)
    np.testing.assert_array_equal(seen[0], handle)
    with np.load(raw) as saved:
        np.testing.assert_array_equal(saved['handle'], masks['handle'])
    output = tmp_path/'network'
    with np.load(output/'depth_refined_masks.npz') as saved:
        np.testing.assert_array_equal(saved['handle'], handle)
        # Removed rear pixels cannot be reclassified into residual handle cloud.
        assert not saved['bag'][20:40, 40:60].any()
    assert drawn == [output/'depth_refined_masks.npz']
    report = json.loads((output/'depth_segmentation.json').read_text())
    assert report['status'] == 'refined'
    assert report['elapsed_s'] >= 0.
    assert not (tmp_path/'geometry.json').exists()
