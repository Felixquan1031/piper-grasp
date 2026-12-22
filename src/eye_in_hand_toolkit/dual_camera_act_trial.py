"""Small LeRobot ACT experiment with frozen image features and no robot APIs."""
from __future__ import annotations

from contextlib import contextmanager
from importlib.metadata import version
import json
from pathlib import Path
import random
import time

import numpy as np

from .act_dataset import write_metadata
from .dual_camera_act_data import CAMERAS, action_chunk, normalization, prediction_metrics


@contextmanager
def cached_backbone(policy):
    original = policy.model.backbone.forward
    policy.model.backbone.forward = lambda features: {'feature_map': features}
    try:
        yield
    finally:
        policy.model.backbone.forward = original


def load_prepared(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'dataset.json').read_text())
    if (manifest.get('status') != 'prepared_for_offline_smoke_test_only'
            or manifest.get('robot_execution_enabled') is not False):
        raise ValueError('数据集不是已完成的只读双相机试验格式')
    episodes = []
    for entry in manifest['episodes']:
        path = (directory / entry['arrays']).resolve()
        if not path.is_relative_to(directory):
            raise ValueError('数据集数组引用越界')
        with np.load(path, allow_pickle=False) as source:
            arrays = {key: source[key] for key in source.files}
        if (arrays['state'].shape != (entry['frames'], 9)
                or arrays['action'].shape != (entry['frames'], 7)
                or arrays['images'].shape != (entry['frames'], 2,
                    manifest['image_size_wh'][1], manifest['image_size_wh'][0], 3)):
            raise ValueError('数据集数组形状与输入约定不符')
        episodes.append((entry, arrays))
    train_sources = {entry['source'] for entry, _ in episodes if entry['split'] == 'train'}
    validation_sources = {entry['source'] for entry, _ in episodes if entry['split'] == 'validation'}
    if not train_sources or not validation_sources or train_sources & validation_sources:
        raise ValueError('训练/验证必须按原始整轮隔离，不能随机拆帧')
    return manifest, episodes


def build_policy(device, image_size, chunk_size):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    width, height = image_size
    config = ACTConfig(
        device=device, chunk_size=chunk_size, n_action_steps=1,
        input_features={
            **{f'observation.images.{camera}': PolicyFeature(type=FeatureType.VISUAL,
                shape=(3, height, width)) for camera in CAMERAS},
            'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(9,))},
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        dim_model=128, n_heads=4, dim_feedforward=512,
        n_encoder_layers=2, n_decoder_layers=1, n_vae_encoder_layers=2,
        latent_dim=16, kl_weight=.1, dropout=.1, optimizer_lr=2e-4,
        pretrained_backbone_weights='ResNet18_Weights.IMAGENET1K_V1',
        temporal_ensemble_coeff=None, push_to_hub=False,
    )
    policy = ACTPolicy(config).to(device)
    policy.model.backbone.requires_grad_(False)
    return policy


def normalized_images(images, device):
    import torch

    values = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).to(device).float() / 255
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    return (values - mean) / std


def encode_images(policy, episodes, device, output):
    import torch

    policy.eval()
    features = []
    with torch.no_grad():
        for entry, arrays in episodes:
            camera_features = []
            for camera_index, camera in enumerate(CAMERAS):
                batches = []
                for start in range(0, len(arrays['images']), 8):
                    values = normalized_images(arrays['images'][start:start + 8, camera_index], device)
                    batches.append(policy.model.backbone(values)['feature_map'].detach().cpu())
                camera_features.append(torch.cat(batches))
                print(f"ENCODED {entry['name']} {camera} {len(arrays['images'])}", flush=True)
            features.append(camera_features)
    torch.save({'features': features, 'camera_order': list(CAMERAS),
                'backbone_frozen': True, 'preprocessing': 'ImageNet_mean_std_RGB'}, output / 'features.pt')
    return features


def batch_for_indices(episodes, features, indices, stats, chunk_size, device, *, targets=False):
    import torch

    state = np.stack([episodes[episode_index][1]['state'][frame] for episode_index, frame in indices])
    batch = {'observation.state': torch.from_numpy(
        (state - stats['state_mean']) / stats['state_std']).to(device)}
    for camera_index, camera in enumerate(CAMERAS):
        batch[f'observation.images.{camera}'] = torch.stack([
            features[episode_index][camera_index][frame] for episode_index, frame in indices]).to(device)
    if targets:
        chunks = [action_chunk(episodes[episode_index][1]['action'], frame, chunk_size)
                  for episode_index, frame in indices]
        actions = np.stack([values for values, _ in chunks])
        batch['action'] = torch.from_numpy((actions - stats['action_mean']) / stats['action_std']).to(device)
        batch['action_is_pad'] = torch.from_numpy(np.stack([mask for _, mask in chunks])).to(device)
    return batch


def infer_episode(policy, episodes, features, episode_index, stats, chunk_size, device):
    import torch

    arrays = episodes[episode_index][1]
    predictions = []
    with torch.no_grad():
        for start in range(0, len(arrays['state']), 32):
            indices = [(episode_index, frame) for frame in range(start, min(start + 32, len(arrays['state'])))]
            batch = batch_for_indices(episodes, features, indices, stats, chunk_size, device)
            if 'action' in batch:
                raise ValueError('离线推理不得向 VAE 提供未来真实动作')
            values = policy.predict_action_chunk(batch).cpu().numpy()
            predictions.append(values * stats['action_std'] + stats['action_mean'])
    predicted = np.concatenate(predictions)
    chunks = [action_chunk(arrays['action'], frame, chunk_size) for frame in range(len(predicted))]
    labels = np.stack([values for values, _ in chunks])
    padding = np.stack([mask for _, mask in chunks])
    return predicted, labels, padding


def evaluate_policy(policy, episodes, features, stats, chunk_size, device, *, output=None):
    reports = []
    for episode_index, (entry, arrays) in enumerate(episodes):
        predicted, labels, padding = infer_episode(
            policy, episodes, features, episode_index, stats, chunk_size, device)
        report = {**prediction_metrics(predicted, labels, padding, arrays['state']),
                  'name': entry['name'], 'split': entry['split'], 'action': entry['action']}
        if output is not None:
            filename = f'predictions_{episode_index:02d}.npz'
            np.savez_compressed(output / filename, predicted=predicted, labels=labels,
                                padding=padding, time_s=arrays['time_s'])
            report['predictions'] = filename
        reports.append(report)
    return reports


def split_score(reports, split):
    selected = [report for report in reports if report['split'] == split]
    return float(np.average([report['joint_chunk_mae_deg'] for report in selected],
                            weights=[report['frames'] for report in selected]))


def train_trial(dataset, output, *, steps=1500, batch_size=16, chunk_size=10,
                device='cuda', seed=42, gpu_memory_mib=1024):
    import torch

    if version('lerobot') != '0.4.4':
        raise RuntimeError('此试验固定使用 LeRobot 0.4.4，请用独立 .venv-act')
    if steps < 1 or batch_size < 1 or not 2 <= chunk_size <= 30:
        raise ValueError('试验训练步数、批量或动作块长度无效')
    manifest, episodes = load_prepared(dataset)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('训练输出目录已存在，拒绝覆盖')
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('独立训练环境没有可用 CUDA')
        free, total = torch.cuda.mem_get_info()
        if free < (gpu_memory_mib + 512) * 1024 ** 2:
            raise RuntimeError('可用显存不足预设预算和 CUDA 上下文余量，不中断其他任务；可改用 --device cpu')
        torch.cuda.set_per_process_memory_fraction(min(.8, gpu_memory_mib * 1024 ** 2 / total))
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    output.mkdir(parents=True)
    stats = normalization(episodes)
    write_metadata(output / 'normalization.json', {key: values.tolist() for key, values in stats.items()})
    settings = {'dataset': str(Path(dataset).resolve()), 'steps': steps, 'batch_size': batch_size,
                'chunk_size': chunk_size, 'device': device, 'seed': seed,
                'gpu_allocator_budget_mib': gpu_memory_mib, 'frozen_backbone': True,
                'backbone': 'ImageNet_ResNet18', 'dim_model': 128, 'encoder_layers': 2,
                'decoder_layers': 1, 'kl_weight': .1, 'learning_rate': .0002,
                'tf32_enabled': False,
                'feature_cache': 'exact_frozen_backbone_feature_maps_not_a_substitute_policy',
                'robot_execution_enabled': False, 'status': 'encoding',
                'versions': {package: version(package) for package in ('lerobot', 'torch', 'torchvision', 'numpy')}}
    write_metadata(output / 'trial.json', settings)
    started = time.monotonic()
    policy = build_policy(device, manifest['image_size_wh'], chunk_size)
    features = encode_images(policy, episodes, device, output)
    trainable = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    settings['trainable_parameters'] = sum(parameter.numel() for parameter in trainable)
    settings['total_parameters'] = sum(parameter.numel() for parameter in policy.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=.0002, weight_decay=.0001)
    rng = np.random.default_rng(seed)
    train_indices = [index for index, (entry, _) in enumerate(episodes) if entry['split'] == 'train']
    settings['status'] = 'training'
    write_metadata(output / 'trial.json', settings)
    history = []
    with cached_backbone(policy), (output / 'training.jsonl').open('x') as log:
        initial = evaluate_policy(policy, episodes, features, stats, chunk_size, device)
        write_metadata(output / 'initial_metrics.json', {'episodes': initial})
        history.append({'step': 0, 'train_chunk_mae_deg': split_score(initial, 'train'),
                        'validation_chunk_mae_deg': split_score(initial, 'validation'),
                        'elapsed_s': time.monotonic() - started})
        log.write(json.dumps(history[-1]) + '\n')
        for step in range(1, steps + 1):
            indices = [(int(episode_index), int(rng.integers(len(episodes[episode_index][1]['state']))))
                       for episode_index in rng.choice(train_indices, batch_size)]
            batch = batch_for_indices(episodes, features, indices, stats, chunk_size, device, targets=True)
            policy.train()
            policy.model.backbone.eval()
            optimizer.zero_grad(set_to_none=True)
            loss, losses = policy(batch)
            if not torch.isfinite(loss):
                raise RuntimeError('训练损失出现非有限数值，停止离线试验')
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
            optimizer.step()
            if step % 200 == 0 or step == steps:
                reports = evaluate_policy(policy, episodes, features, stats, chunk_size, device)
                row = {'step': step, 'loss': float(loss.detach()), **losses,
                       'gradient_norm': float(gradient_norm),
                       'train_chunk_mae_deg': split_score(reports, 'train'),
                       'validation_chunk_mae_deg': split_score(reports, 'validation'),
                       'elapsed_s': time.monotonic() - started}
                history.append(row)
                log.write(json.dumps(row) + '\n')
                log.flush()
                print('ACT_PROGRESS ' + json.dumps(row), flush=True)
        final = evaluate_policy(policy, episodes, features, stats, chunk_size, device, output=output)
        cached_prediction = policy.predict_action_chunk(batch_for_indices(
            episodes, features, [(0, 0)], stats, chunk_size, device)).detach().cpu()
    with torch.no_grad():
        check = batch_for_indices(episodes, features, [(0, 0)], stats, chunk_size, device)
        for camera_index, camera in enumerate(CAMERAS):
            check[f'observation.images.{camera}'] = normalized_images(
                episodes[0][1]['images'][0:1, camera_index], device)
        direct_prediction = policy.predict_action_chunk(check).detach().cpu()
        equivalence = float((cached_prediction - direct_prediction).abs().max())
    write_metadata(output / 'cache_validation.json', {'max_normalized_action_difference': equivalence,
                   'tolerance': .0001, 'passed': equivalence <= .0001})
    if equivalence > 1e-4:
        raise RuntimeError(f'冻结特征缓存与真实双图像前向差异 {equivalence:g} 超过容差，不能确认 ACT 链路')
    policy.save_pretrained(output / 'pretrained_model')
    settings.update(status='rendering_report', elapsed_s=time.monotonic() - started,
                    feature_cache_inference_max_abs_difference=equivalence,
                    peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 1024 ** 2 if device == 'cuda' else 0.)
    write_metadata(output / 'trial.json', settings)
    summary = {'settings': settings, 'dataset': manifest, 'episodes': final,
               'interpretation': 'teacher_forced_offline_predictions_on_recorded_observations_not_closed_loop_rollouts',
               'split': 'one_whole_bag_episode_held_out_bottle_has_no_independent_validation',
               'validation_used_for_gradient_updates': False, 'checkpoint_selection': 'fixed_final_step_not_validation_best',
               'image_ablation_performed': False, 'physical_release_human_verified': False,
               'robot_execution_enabled': False, 'deployment_ready': False}
    write_metadata(output / 'summary.json', summary)
    from .dual_camera_act_report import render_report
    render_report(dataset, output, summary, history)
    settings.update(status='completed_offline_only', total_with_report_elapsed_s=time.monotonic() - started)
    write_metadata(output / 'trial.json', settings)
    write_metadata(output / 'summary.json', summary)
    print('ACT_TRIAL_COMPLETE ' + str(output / 'index.html'), flush=True)
    return summary
