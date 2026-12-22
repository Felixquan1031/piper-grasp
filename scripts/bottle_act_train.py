#!/usr/bin/env python3
"""Train an approach-only ACT on local data; this script cannot connect a robot."""
import argparse
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eye_in_hand_toolkit.act_dataset import observation_contract, write_metadata
from eye_in_hand_toolkit.bottle_act_data import LEROBOT_VERSION, require_lerobot


def training_plan(dataset_root, output_dir, *, steps=100000, batch_size=8,
                  seed=42, validation_fraction=.2, device="cuda"):
    dataset_root, output_dir = Path(dataset_root).resolve(), Path(output_dir).resolve()
    if output_dir.exists() or output_dir.with_name(output_dir.name + "_split.json").exists():
        raise ValueError("训练输出目录或分组记录已存在，请换一个新输出目录")
    contract = json.loads((dataset_root / "bottle_act_contract.json").read_text())
    fps = contract.get("fps")
    calibration = contract.get("calibration_fingerprint", "")
    if (type(fps) is not int or not 10 <= fps <= 30
            or not isinstance(calibration, str) or not re.fullmatch("[0-9a-f]{64}", calibration)
            or contract != observation_contract(calibration, fps)):
        raise ValueError("数据集不是本项目的接近段 ACT 格式")
    info = json.loads((dataset_root / "meta/info.json").read_text())
    sources = json.loads((dataset_root / "bottle_act_sources.json").read_text())
    count = info["total_episodes"]
    if type(count) is not int or count < 2:
        raise ValueError("至少需要两轮成功记录，才能按整轮预留验证数据；建议先采集 30–50 轮试验")
    if (sources.get("lerobot_version") != LEROBOT_VERSION
            or len(sources["episodes"]) != count or info["fps"] != contract["fps"]):
        raise ValueError("数据集元数据与采集来源记录不一致")
    features = info["features"]
    for key, shape, dtype in (("observation.images.wrist", [320, 512, 3], "image"),
                              ("observation.state", [7], "float32"), ("action", [6], "float32")):
        if features[key]["shape"] != shape or features[key]["dtype"] != dtype:
            raise ValueError(f"数据集特征格式不匹配：{key}")
    if not 0 < validation_fraction < 1 or steps < 1 or batch_size < 1:
        raise ValueError("训练步数、批量或验证比例无效")
    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    heldout_count = min(count - 1, max(1, round(count * validation_fraction)))
    validation = sorted(indices[:heldout_count])
    train = sorted(indices[heldout_count:])
    command = [sys.executable, "-m", "lerobot.scripts.lerobot_train",
               f"--dataset.repo_id={sources['repo_id']}", f"--dataset.root={dataset_root}",
               "--dataset.episodes=" + json.dumps(train, separators=(",", ":")),
               "--policy.type=act", f"--policy.device={device}",
               "--policy.chunk_size=50", "--policy.n_action_steps=1",
               "--policy.temporal_ensemble_coeff=0.01", "--policy.push_to_hub=false",
               "--wandb.enable=false", f"--output_dir={output_dir}",
               "--job_name=bottle_act_approach", f"--steps={steps}",
               f"--batch_size={batch_size}", f"--seed={seed}",
               "--num_workers=4", "--save_freq=10000", "--log_freq=100", "--eval_freq=0"]
    return {"dataset_root": str(dataset_root), "output_dir": str(output_dir),
            "train_episodes": train, "validation_episodes": validation,
            "seed": seed, "command": command, "contract": contract,
            "validation_note": "整轮预留，不参与训练步；本入口不执行机器人评估"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=.2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--print-command", action="store_true", help="仅显示训练参数，不训练或写文件")
    args = parser.parse_args(argv)
    try:
        plan = training_plan(args.dataset, args.output_dir, steps=args.steps,
                             batch_size=args.batch_size, seed=args.seed,
                             validation_fraction=args.validation_fraction, device=args.device)
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        if args.print_command:
            return 0
        require_lerobot()
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("当前 ACT 环境没有可用 CUDA，请检查 PyTorch/CUDA 安装")
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        # LeRobot requires that output_dir not exist before training starts.
        split_path = args.output_dir.with_name(args.output_dir.name + "_split.json")
        write_metadata(split_path, plan)
        completed = subprocess.run(plan["command"], cwd=ROOT, check=False)
        if completed.returncode:
            return completed.returncode
        model = args.output_dir / "checkpoints/last/pretrained_model"
        required = ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json")
        if not all((model / name).is_file() for name in required):
            raise RuntimeError("训练进程退出成功，但没有找到完整模型检查点")
        write_metadata(model / "bottle_act_contract.json", plan["contract"])
        shutil.copyfile(split_path, args.output_dir / "bottle_act_split.json")
        print(f"ACT 接近模型已保存：{model.resolve()}；尚未启用机械臂模型控制。", flush=True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"ACT 训练停止：{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
