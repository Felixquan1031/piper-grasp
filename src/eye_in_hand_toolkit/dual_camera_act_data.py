"""Offline, task-conditioned placement demonstrations; no hardware interfaces."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .act_dataset import write_metadata
from .grasp_tasks import completed_grasp_home, grasp_task, placement_return_completed
from .planning_limits import require_planned_j5

FPS = 10
IMAGE_SIZE = (192, 128)
CAMERAS = ('head', 'wrist')
STATE_NAMES = [f'J{axis}_rad' for axis in range(1, 7)] + [
    'gripper_feedback_mm', 'task_bag', 'task_bottle']
ACTION_NAMES = STATE_NAMES[:7]
TRIAL_EPISODES = (
    '20261026_201533_bag_7cbed3d2',
    '20261026_201646_bag_195aff33',
    '20261026_204239_bottle_5e5bba2c',
)


@dataclass
class PlacementEpisode:
    directory: Path
    metadata: dict
    rows: list
    window: dict


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_image(directory, relative):
    relative = Path(relative)
    path = (directory / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError('图像缺失或引用越出本轮采集目录')
    return path


def letterbox(image, size=IMAGE_SIZE):
    if image is None or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('双相机 RGB 图像损坏')
    width, height = size
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), np.uint8)
    left, top = (width - resized.shape[1]) // 2, (height - resized.shape[0]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def placement_window(run):
    plan = json.loads((run / 'transfer_plan.json').read_text())
    target = np.rint(np.asarray(plan['waypoints'][1]['joint_deg'], float) * 1000)
    events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines() if line]
    starts = [event['time'] for event in events if event.get('phase') == 'moving'
              and np.array_equal(event.get('target_mdeg'), target)]
    releases = [event['time'] for event in events if event.get('phase') == 'releasing']
    returns = [event['time'] for event in events if event.get('phase') == 'returning']
    homes = [event['time'] for event in events if event.get('phase') == 'moving'
             and event.get('target_mdeg') == [0] * 6 and returns and event['time'] > returns[0]]
    if not all((starts, releases, returns, homes)):
        raise ValueError('无法用本单事件确定路径1、释放、退出和回零边界')
    start, release, returning, end = starts[0], releases[0], returns[0], homes[0]
    if not start < release < returning < end or end - start > 120:
        raise ValueError('本单放置阶段时间顺序或时长异常')
    return {'start_s': start, 'release_s': release, 'return_s': returning, 'end_s': end,
            'scope': 'path1_to_release_then_reverse_to_path1_excluding_home'}


def load_placement_episode(directory):
    directory = Path(directory).resolve()
    metadata = json.loads((directory / 'episode.json').read_text())
    action = metadata.get('action', 'grasp_bag' if '_bag_' in directory.name else 'grasp_bottle')
    grasp_task(action)
    if (metadata.get('status') != 'completed' or metadata.get('capture_gaps')
            or metadata.get('trajectory_coverage') != 'before_submit_through_home'
            or metadata.get('commands_sent_by_recorder') is not False):
        raise ValueError('只允许程序完整、无采集间断、全程覆盖的被动记录')
    binding = json.loads((directory / 'binding.json').read_text())
    if binding.get('job_id') != metadata.get('job_id') or binding.get('resumed_existing_job'):
        raise ValueError('本轮任务绑定缺失、不匹配或是中途接续')
    run = Path(metadata['run_dir']).resolve()
    project = directory.parents[2]
    if run.parent != project / 'results/user_samples':
        raise ValueError('任务结果目录不属于本项目')
    result = json.loads((run / 'result.json').read_text())
    returned = json.loads((run / 'placement_return_result.json').read_text())
    if completed_grasp_home(result, action) is None or not placement_return_completed(returned):
        raise ValueError('缺少本单抓放、原路返回和回零的完整结果')
    rows = [json.loads(line) for line in (directory / 'samples.jsonl').read_text().splitlines() if line]
    if len(rows) != metadata['sample_count'] or len(rows) < FPS:
        raise ValueError('有效采样数量不足或与元数据不符')
    times = np.array([row['timestamp_s'] for row in rows])
    joints = np.array([row['joint_rad'] for row in rows])
    require_planned_j5(np.degrees(joints), '训练源六轴反馈', upper_only=True)
    if (not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or np.max(np.diff(times)) > .35):
        raise ValueError('源时间戳无效、倒退或有过长间断')
    for index, row in enumerate(rows):
        stamps = np.array([*row['joint_timestamps_s'], row['gripper']['timestamp_s'],
                           row['head_timestamp_s'], row['wrist_timestamp_s']])
        if (row['frame_index'] != index or len(row['joint_timestamps_s']) != 3
                or not np.isfinite(stamps).all() or np.ptp(stamps) > .12 + 1e-6):
            raise ValueError('源帧序号或软件同步时间戳无效')
        if not np.isfinite(row['gripper']['opening_mm']) or not -5 <= row['gripper']['opening_mm'] <= 100:
            raise ValueError('夹爪反馈超出本项目 SDK 毫米范围')
        for camera in CAMERAS:
            local_image(directory, row['images'][camera])
    metadata = {**metadata, 'action': action}
    return PlacementEpisode(directory, metadata, rows, placement_window(run))


def resample_placement(episode, size=IMAGE_SIZE):
    rows, window = episode.rows, episode.window
    camera_times = np.array([row['timestamp_s'] for row in rows])
    pair_times = np.array([[row['head_timestamp_s'], row['wrist_timestamp_s']] for row in rows])
    pair_available = pair_times.max(axis=1)
    joint_times = np.array([row['joint_timestamps_s'] for row in rows])
    grip_times = np.array([row['gripper']['timestamp_s'] for row in rows])
    joints = np.array([row['joint_rad'] for row in rows])
    grip = np.array([row['gripper']['opening_mm'] for row in rows])
    if (np.any(np.diff(joint_times, axis=0) < 0) or np.any(np.diff(grip_times) < 0)
            or np.any(np.diff(pair_available) < 0)):
        raise ValueError('关节或夹爪反馈时间戳倒退')
    start = max(window['start_s'], pair_available[0], float(joint_times[0].max()), grip_times[0])
    end = min(window['end_s'], camera_times[-1], float(joint_times[-1].min()), grip_times[-1])
    count = int(np.floor((end - start) * FPS + 1e-6))
    if count < FPS:
        raise ValueError('放置与退出区间不足一秒')
    times = start + np.arange(count) / FPS
    next_times = times + 1 / FPS
    joint_indices = [np.searchsorted(joint_times[:, group], times, side='right') - 1 for group in range(3)]
    grip_indices = np.searchsorted(grip_times, times, side='right') - 1
    state = np.column_stack([joints[joint_indices[axis // 2], axis] for axis in range(6)] + [grip[grip_indices]])
    state_times = np.column_stack([joint_times[joint_indices[group], group] for group in range(3)]
                                  + [grip_times[grip_indices]])
    action = np.column_stack([np.interp(next_times, joint_times[:, axis // 2], joints[:, axis])
                              for axis in range(6)] + [np.interp(next_times, grip_times, grip)])
    condition = [1., 0.] if episode.metadata['action'] == 'grasp_bag' else [0., 1.]
    state = np.column_stack((state, np.tile(condition, (count, 1))))
    images, source_indices = [], []
    for stamp in times:
        index = int(np.searchsorted(pair_available, stamp, side='right') - 1)
        if index < 0 or stamp - pair_available[index] > .35:
            raise ValueError('重采样时没有已到达且足够新鲜的真实相机帧')
        pair = []
        for camera in CAMERAS:
            image = cv2.imread(str(local_image(episode.directory, rows[index]['images'][camera])))
            pair.append(cv2.cvtColor(letterbox(image, size), cv2.COLOR_BGR2RGB))
        images.append(pair)
        source_indices.append(index)
    phase = np.where(times < window['release_s'], 'placing',
                     np.where(times < window['return_s'], 'releasing', 'returning'))
    if np.any(state_times > times[:, None]) or np.max(times[:, None] - state_times) > .35:
        raise ValueError('当前输入不能使用未来或过期反馈')
    return {'images': np.asarray(images), 'state': state.astype(np.float32),
            'action': action.astype(np.float32), 'time_s': times,
            'phase': phase, 'source_indices': np.asarray(source_indices),
            'state_timestamps_s': state_times, 'image_timestamps_s': pair_times[source_indices]}


def prepare_trial(directories, output, validation_name=TRIAL_EPISODES[1]):
    directories = [Path(path).resolve() for path in directories]
    if len(directories) < 2 or len(set(directories)) != len(directories):
        raise ValueError('至少需要两轮不同的采集，不能复制同一轮凑数量')
    episodes = [load_placement_episode(path) for path in directories]
    validation = [episode for episode in episodes if episode.directory.name == validation_name]
    if len(validation) != 1:
        raise ValueError('须明确指定一轮独立留出验证记录')
    train_actions = {episode.metadata['action'] for episode in episodes if episode not in validation}
    if validation[0].metadata['action'] not in train_actions:
        raise ValueError('留出验证的物品类型没有任何训练记录')
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('输出目录已存在，拒绝覆盖试验或源记录')
    output.mkdir(parents=True)
    manifest = {'schema_version': 1, 'status': 'preparing', 'fps': FPS,
                'image_size_wh': list(IMAGE_SIZE), 'cameras': list(CAMERAS),
                'state_names': STATE_NAMES, 'action_names': ACTION_NAMES,
                'action_source': 'next_measured_joint_and_gripper_pose_at_100ms_not_SDK_commands',
                'sampling': 'causal_previous_observations_future_interpolated_feedback_labels',
                'image_preprocessing': 'aspect_preserving_letterbox_RGB',
                'task_condition': 'two_one_hot_object_features_no_time_or_episode_id_in_model_inputs',
                'robot_execution_enabled': False, 'physical_success_human_verified': False,
                'training_ready_for_robot_deployment': False, 'episodes': []}
    write_metadata(output / 'dataset.json', manifest)
    for index, episode in enumerate(episodes):
        arrays = resample_placement(episode)
        filename = f'episode_{index:02d}.npz'
        np.savez_compressed(output / filename, **arrays)
        run = Path(episode.metadata['run_dir'])
        manifest['episodes'].append({
            'episode_index': index, 'name': episode.directory.name, 'source': str(episode.directory),
            'run_dir': str(run), 'action': episode.metadata['action'], 'arrays': filename,
            'split': 'validation' if episode in validation else 'train',
            'frames': len(arrays['state']), 'window': episode.window,
            'source_hashes': {name: file_hash(episode.directory / name)
                              for name in ('episode.json', 'binding.json', 'samples.jsonl')},
            'return_proof_sha256': file_hash(run / 'placement_return_result.json'),
        })
    manifest['status'] = 'prepared_for_offline_smoke_test_only'
    write_metadata(output / 'dataset.json', manifest)
    return manifest


def normalization(episodes):
    training = [arrays for entry, arrays in episodes if entry['split'] == 'train']
    if not training:
        raise ValueError('没有训练轮次')
    result = {}
    for key in ('state', 'action'):
        values = np.concatenate([arrays[key] for arrays in training])
        floor = np.array([.01] * 6 + [1.] + ([.1, .1] if key == 'state' else []))
        result[key + '_mean'] = values.mean(axis=0).astype(np.float32)
        result[key + '_std'] = np.maximum(values.std(axis=0), floor).astype(np.float32)
    return result


def action_chunk(actions, index, chunk_size):
    indices = index + np.arange(chunk_size)
    padding = indices >= len(actions)
    return actions[np.minimum(indices, len(actions) - 1)], padding


def prediction_metrics(prediction, labels, padding, current_state):
    if prediction.shape != labels.shape or not np.isfinite(prediction).all():
        raise ValueError('模型预测形状错误或出现非有限数值')
    scale = np.array([180 / np.pi] * 6 + [1.])
    error = abs((prediction - labels) * scale)
    baseline = abs((current_state[:, None, :7] - labels) * scale)
    valid = ~padding
    first = error[:, 0]
    report = {'frames': len(labels), 'joint_next_mae_deg': float(first[:, :6].mean()),
              'joint_next_per_axis_mae_deg': first[:, :6].mean(axis=0).tolist(),
              'joint_next_p95_deg': float(np.percentile(first[:, :6], 95)),
              'gripper_next_mae_mm': float(first[:, 6].mean()),
              'joint_chunk_mae_deg': float(error[valid][:, :6].mean()),
              'gripper_chunk_mae_mm': float(error[valid][:, 6].mean()),
              'hold_baseline_joint_next_mae_deg': float(baseline[:, 0, :6].mean()),
              'hold_baseline_joint_chunk_mae_deg': float(baseline[valid][:, :6].mean()),
              'raw_j5_over_50_fraction': float(np.mean(np.degrees(prediction[:, :, 4][valid]) > 50.)),
              'raw_j5_max_deg': float(np.degrees(prediction[:, :, 4][valid]).max()),
              'raw_gripper_min_mm': float(prediction[:, :, 6][valid].min()),
              'raw_gripper_max_mm': float(prediction[:, :, 6][valid].max()),
              'raw_gripper_outside_source_format_range_fraction': float(np.mean(
                  (prediction[:, :, 6][valid] < -5) | (prediction[:, :, 6][valid] > 100))),
              'raw_predictions_clipped': False, 'robot_executed': False}
    report['joint_chunk_improvement_vs_hold_percent'] = float(
        100 * (1 - report['joint_chunk_mae_deg'] / max(report['hold_baseline_joint_chunk_mae_deg'], 1e-9)))
    return report
