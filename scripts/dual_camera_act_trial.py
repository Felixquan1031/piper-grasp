#!/usr/bin/env python3
"""Prepare, train and visualize a hardware-free three-episode dual-camera ACT trial."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from eye_in_hand_toolkit.dual_camera_act_data import TRIAL_EPISODES, prepare_trial


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare', help='只读原始采集，按整轮拆分并输出本地数组')
    prepare.add_argument('--episodes', nargs='+', type=Path,
                         default=[ROOT / 'results/dual_camera_episodes' / name for name in TRIAL_EPISODES])
    prepare.add_argument('--validation-episode', default=TRIAL_EPISODES[1])
    prepare.add_argument('--output', type=Path, required=True)
    train = commands.add_parser('train', help='独立 .venv-act 中训练并生成离线对比视频，不访问硬件')
    train.add_argument('--dataset', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--steps', type=int, default=1500)
    train.add_argument('--batch-size', type=int, default=16)
    train.add_argument('--chunk-size', type=int, default=10)
    train.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    train.add_argument('--gpu-memory-mib', type=int, default=1024)
    train.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(argv)
    new_training_output = args.command == 'train' and not args.output.exists()
    try:
        if args.command == 'prepare':
            result = prepare_trial(args.episodes, args.output, args.validation_episode)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            from eye_in_hand_toolkit.dual_camera_act_trial import train_trial
            result = train_trial(args.dataset, args.output, steps=args.steps,
                                 batch_size=args.batch_size, chunk_size=args.chunk_size,
                                 device=args.device, seed=args.seed, gpu_memory_mib=args.gpu_memory_mib)
            print(json.dumps({'episodes': result['episodes'], 'deployment_ready': False}, ensure_ascii=False))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        trial_path = args.output / 'trial.json'
        if new_training_output and trial_path.exists():
            from eye_in_hand_toolkit.act_dataset import write_metadata
            trial = json.loads(trial_path.read_text())
            if trial.get('status') != 'completed_offline_only':
                write_metadata(trial_path, {**trial, 'status': 'failed_offline_trial', 'error': str(error)})
        parser.exit(1, f'双相机 ACT 离线试验停止：{error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
