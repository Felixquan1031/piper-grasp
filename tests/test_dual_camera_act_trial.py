"""Synthetic files only; no camera, CAN, training service or robot connection."""
import json
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from eye_in_hand_toolkit import dual_camera_act_data as data
from eye_in_hand_toolkit.dual_camera_act_trial import cached_backbone, load_prepared


def make_episode(root, name, action='grasp_bag'):
    directory = root / 'results/dual_camera_episodes' / name
    run = root / 'results/user_samples' / name
    directory.mkdir(parents=True)
    run.mkdir(parents=True)
    image = np.full((20, 32, 3), (20, 100, 200), np.uint8)
    cv2.imwrite(str(directory / 'camera.jpg'), image)
    target = [20., 40., -50., 2., 20., 0.]
    metadata = {'action': action, 'status': 'completed', 'sample_count': 71,
                'trajectory_coverage': 'before_submit_through_home', 'capture_gaps': [],
                'commands_sent_by_recorder': False, 'job_id': name, 'run_dir': str(run),
                'training_ready': False}
    (directory / 'episode.json').write_text(json.dumps(metadata))
    (directory / 'binding.json').write_text(json.dumps({'job_id': name, 'resumed_existing_job': False}))
    result = {'status': 'bag_pick_transfer_release_verified', 'home': {'status': 'zero_reached'}}
    if action == 'grasp_bottle':
        result = {'status': 'bottle_pick_transfer_release_verified', 'transfer_release': {
            'status': 'bottle_fixed_basket_release_completed', 'homing': {'status': 'zero_reached'},
            'placement_return': {'status': 'path1_reached'}}}
    (run / 'result.json').write_text(json.dumps(result))
    (run / 'placement_return_result.json').write_text(json.dumps({'status': 'path1_reached'}))
    (run / 'transfer_plan.json').write_text(json.dumps({'waypoints': [
        {'joint_deg': [10., 20., -40., 0., 10., 0.]}, {'joint_deg': target}]}))
    events = [{'time': 101., 'phase': 'moving', 'target_mdeg': np.rint(np.array(target) * 1000).astype(int).tolist()},
              {'time': 102., 'phase': 'releasing'}, {'time': 103., 'phase': 'returning'},
              {'time': 105., 'phase': 'moving', 'target_mdeg': [0] * 6}]
    (run / 'events.jsonl').write_text('\n'.join(json.dumps(row) for row in events))
    rows = []
    for index in range(71):
        stamp = 100. + index / 10
        rows.append({'frame_index': index, 'timestamp_s': stamp,
                     'head_timestamp_s': stamp, 'wrist_timestamp_s': stamp,
                     'joint_timestamps_s': [stamp] * 3,
                     'joint_rad': np.radians([10. + index * .1, 20., -40., 0., 10., 0.]).tolist(),
                     'gripper': {'timestamp_s': stamp, 'opening_mm': -.6 if stamp < 102. else 84.5},
                     'images': {'head': 'camera.jpg', 'wrist': 'camera.jpg'}})
    (directory / 'samples.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    return directory


def test_preparation_preserves_sources_and_keeps_whole_episode_holdout(tmp_path):
    paths = [make_episode(tmp_path, 'train_bag'), make_episode(tmp_path, 'heldout_bag'),
             make_episode(tmp_path, 'train_bottle', 'grasp_bottle')]
    hashes = [data.file_hash(path / 'episode.json') for path in paths]
    output = tmp_path / 'prepared'
    manifest = data.prepare_trial(paths, output, 'heldout_bag')
    assert [entry['split'] for entry in manifest['episodes']] == ['train', 'validation', 'train']
    assert [data.file_hash(path / 'episode.json') for path in paths] == hashes
    assert manifest['robot_execution_enabled'] is False
    assert 'time' not in ' '.join(manifest['state_names'])
    _, episodes = load_prepared(output)
    for entry, arrays in episodes:
        assert arrays['state'].shape == (40, 9)
        assert arrays['action'].shape == (40, 7)
        assert arrays['time_s'][-1] + .1 <= entry['window']['end_s'] + 1e-6
        assert np.all(arrays['state_timestamps_s'] <= arrays['time_s'][:, None])
        assert np.all(arrays['image_timestamps_s'] <= arrays['time_s'][:, None])
        assert set(arrays['phase']) == {'placing', 'releasing', 'returning'}
        assert arrays['state'][0, 6] == pytest.approx(-.6)
        expected = [0., 1.] if entry['action'] == 'grasp_bottle' else [1., 0.]
        assert arrays['state'][0, 7:] == pytest.approx(expected)
        assert arrays['action'][0, 0] - arrays['state'][0, 0] == pytest.approx(np.radians(.1))
    with pytest.raises(ValueError, match='覆盖'):
        data.prepare_trial(paths, output, 'heldout_bag')


@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
@pytest.mark.parametrize('accuracy_checked', [False, True, None])
def test_loader_requires_explicit_policy_for_motion_only_path1_return(tmp_path, action, accuracy_checked):
    directory = make_episode(tmp_path, 'source', action)
    metadata = json.loads((directory / 'episode.json').read_text())
    run = Path(metadata['run_dir'])
    returned = {'status': 'path1_motion_completed', 'position_accuracy_checked': accuracy_checked}
    (run / 'placement_return_result.json').write_text(json.dumps(returned))
    if action == 'grasp_bottle':
        result = json.loads((run / 'result.json').read_text())
        result['transfer_release']['placement_return'] = returned
        (run / 'result.json').write_text(json.dumps(result))
    if accuracy_checked is False:
        assert data.load_placement_episode(directory).metadata['action'] == action
    else:
        with pytest.raises(ValueError):
            data.load_placement_episode(directory)


@pytest.mark.parametrize('fault', ['failed', 'resumed', 'wrong_job', 'missing_reverse', 'j5', 'escape', 'skew'])
def test_ineligible_demonstrations_are_rejected(tmp_path, fault):
    directory = make_episode(tmp_path, 'source')
    metadata = json.loads((directory / 'episode.json').read_text())
    if fault == 'failed':
        metadata['status'] = 'incomplete'
    elif fault in ('resumed', 'wrong_job'):
        binding = {'job_id': 'other' if fault == 'wrong_job' else 'source', 'resumed_existing_job': fault == 'resumed'}
        (directory / 'binding.json').write_text(json.dumps(binding))
    elif fault == 'missing_reverse':
        (Path(metadata['run_dir']) / 'placement_return_result.json').write_text('{"status":"failed"}')
    else:
        rows = [json.loads(line) for line in (directory / 'samples.jsonl').read_text().splitlines()]
        if fault == 'j5':
            rows[3]['joint_rad'][4] = np.radians(50.001)
        elif fault == 'escape':
            rows[3]['images']['head'] = '../outside.jpg'
        else:
            rows[3]['head_timestamp_s'] += .121
        (directory / 'samples.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    (directory / 'episode.json').write_text(json.dumps(metadata))
    with pytest.raises((ValueError, FileNotFoundError)):
        data.load_placement_episode(directory)


def test_duplicate_source_and_unseen_object_holdout_cannot_be_used(tmp_path):
    bag = make_episode(tmp_path, 'bag')
    bottle = make_episode(tmp_path, 'bottle', 'grasp_bottle')
    with pytest.raises(ValueError, match='同一轮'):
        data.prepare_trial([bag, bag], tmp_path / 'duplicates', 'bag')
    with pytest.raises(ValueError, match='没有任何训练'):
        data.prepare_trial([bag, bottle], tmp_path / 'unseen', 'bottle')


def test_current_inputs_do_not_peek_at_nearest_future_sensor_frames(tmp_path):
    directory = make_episode(tmp_path, 'causal')
    path = directory / 'samples.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row['head_timestamp_s'] += .03
        row['joint_timestamps_s'] = [stamp + .02 for stamp in row['joint_timestamps_s']]
        row['gripper']['timestamp_s'] += .015
    path.write_text('\n'.join(json.dumps(row) for row in rows))
    arrays = data.resample_placement(data.load_placement_episode(directory))
    assert arrays['source_indices'][0] == 9
    assert arrays['state'][0, 0] == pytest.approx(np.radians(10.9))
    assert np.all(arrays['image_timestamps_s'] <= arrays['time_s'][:, None])
    assert np.all(arrays['state_timestamps_s'] <= arrays['time_s'][:, None])


def test_normalization_fits_only_train_episodes():
    train = {'state': np.zeros((10, 9), np.float32), 'action': np.ones((10, 7), np.float32)}
    heldout = {'state': np.full((10, 9), 1e6, np.float32), 'action': np.full((10, 7), 1e6, np.float32)}
    stats = data.normalization([({'split': 'train'}, train), ({'split': 'validation'}, heldout)])
    assert np.all(stats['state_mean'] == 0)
    assert np.all(stats['action_mean'] == 1)
    assert np.all(stats['state_std'] > 0)


def test_future_action_chunk_pads_within_its_own_episode():
    actions = np.arange(28).reshape(4, 7)
    chunk, padding = data.action_chunk(actions, 2, 4)
    assert np.array_equal(chunk, actions[[2, 3, 3, 3]])
    assert padding.tolist() == [False, False, True, True]


def test_letterbox_preserves_aspect_ratio_and_padding():
    image = np.full((10, 20, 3), 255, np.uint8)
    canvas = data.letterbox(image, (20, 20))
    assert np.all(canvas[5:15] == 255)
    assert np.all(canvas[:5] == 0) and np.all(canvas[15:] == 0)


def test_metrics_use_raw_predictions_without_silently_clipping_j5():
    labels = np.zeros((2, 3, 7), np.float32)
    predictions = labels.copy()
    predictions[..., 4] = np.radians(51.)
    metrics = data.prediction_metrics(predictions, labels, np.zeros((2, 3), bool), np.zeros((2, 9)))
    assert metrics['raw_j5_over_50_fraction'] == 1.
    assert metrics['raw_j5_max_deg'] == pytest.approx(51.)
    assert metrics['raw_predictions_clipped'] is False
    assert metrics['robot_executed'] is False


def test_gripper_out_of_format_predictions_are_reported_not_clipped():
    labels = np.zeros((2, 3, 7), np.float32)
    predictions = labels.copy()
    predictions[..., 6] = -10.
    metrics = data.prediction_metrics(predictions, labels, np.zeros((2, 3), bool), np.zeros((2, 9)))
    assert metrics['raw_gripper_outside_source_format_range_fraction'] == 1.
    assert metrics['raw_gripper_min_mm'] == -10.
    assert metrics['raw_predictions_clipped'] is False


def test_cache_adapter_restores_real_backbone_even_on_failure():
    original = lambda values: {'feature_map': values + 1}
    backbone = SimpleNamespace(forward=original)
    policy = SimpleNamespace(model=SimpleNamespace(backbone=backbone))
    with pytest.raises(RuntimeError):
        with cached_backbone(policy):
            assert backbone.forward(10) == {'feature_map': 10}
            raise RuntimeError('training failed')
    assert backbone.forward is original


def trial_cli():
    path = Path(__file__).resolve().parents[1] / 'scripts/dual_camera_act_trial.py'
    spec = importlib.util.spec_from_file_location('dual_trial_cli_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_never_changes_existing_trial_when_rejecting_overwrite(tmp_path, monkeypatch):
    from eye_in_hand_toolkit import dual_camera_act_trial as trial
    output = tmp_path / 'existing'
    output.mkdir()
    path = output / 'trial.json'
    path.write_text('{"status":"training","original":true}')
    original = path.read_bytes()

    def reject(*args, **kwargs):
        raise ValueError('拒绝覆盖')

    monkeypatch.setattr(trial, 'train_trial', reject)
    with pytest.raises(SystemExit):
        trial_cli().main(['train', '--dataset', str(tmp_path), '--output', str(output)])
    assert path.read_bytes() == original


def test_new_failed_trial_gets_failure_status_not_completed(tmp_path, monkeypatch):
    from eye_in_hand_toolkit import dual_camera_act_trial as trial
    output = tmp_path / 'failed'

    def reject(dataset, target, **kwargs):
        target.mkdir()
        (target / 'trial.json').write_text('{"status":"training"}')
        raise RuntimeError('synthetic failure')

    monkeypatch.setattr(trial, 'train_trial', reject)
    with pytest.raises(SystemExit):
        trial_cli().main(['train', '--dataset', str(tmp_path), '--output', str(output)])
    assert json.loads((output / 'trial.json').read_text())['status'] == 'failed_offline_trial'


def test_real_act_cache_and_saved_model_match_raw_dual_images(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('lerobot')
    from lerobot.policies.act.modeling_act import ACTPolicy
    from eye_in_hand_toolkit.dual_camera_act_trial import build_policy, normalized_images

    torch.set_num_threads(2)
    torch.manual_seed(7)
    policy = build_policy('cpu', (64, 64), 3).eval()
    images = np.random.default_rng(7).integers(0, 256, (1, 2, 64, 64, 3), dtype=np.uint8)
    batch = {'observation.state': torch.zeros((1, 9)), **{
        'observation.images.' + camera: normalized_images(images[:, index], 'cpu')
        for index, camera in enumerate(data.CAMERAS)}}
    with torch.no_grad():
        raw = policy.predict_action_chunk(batch)
        cached = {'observation.state': batch['observation.state'], **{
            key: policy.model.backbone(value)['feature_map'] for key, value in batch.items()
            if key.startswith('observation.images.')}}
        with cached_backbone(policy):
            replay = policy.predict_action_chunk(cached)
        assert torch.allclose(raw, replay, atol=1e-6)
    policy.train()
    cached['action'] = torch.zeros((1, 3, 7))
    cached['action_is_pad'] = torch.zeros((1, 3), dtype=torch.bool)
    with cached_backbone(policy):
        loss, _ = policy(cached)
        loss.backward()
    assert all(parameter.grad is None for parameter in policy.model.backbone.parameters())
    assert policy.model.encoder_img_feat_input_proj.weight.grad.abs().max() > 0
    policy.eval()
    policy.save_pretrained(tmp_path / 'model')
    restored = ACTPolicy.from_pretrained(tmp_path / 'model').eval()
    with torch.no_grad():
        assert torch.allclose(policy.predict_action_chunk(batch), restored.predict_action_chunk(batch), atol=1e-6)
