#!/usr/bin/env python3
"""Inspect successful approach recordings or export a local LeRobot dataset."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eye_in_hand_toolkit.bottle_act_data import export_dataset, report, scan_episodes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/user_samples")
    parser.add_argument("--report-only", action="store_true", help="只检查本地采集，不需要 LeRobot")
    parser.add_argument("--output", type=Path, help="新建的 LeRobot 数据集目录；不覆盖已有目录")
    parser.add_argument("--repo-id", default="local/bottle-approach", help="本地数据集名称；不上传")
    args = parser.parse_args(argv)
    if not args.report_only and args.output is None:
        parser.error("整理数据需要 --output；只统计可用 --report-only")
    if args.report_only and args.output is not None:
        parser.error("--report-only 不写数据，不能同时指定 --output")
    try:
        accepted, rejected = scan_episodes(args.runs)
        print(json.dumps(report(accepted, rejected), ensure_ascii=False, indent=2))
        if not args.report_only:
            print(json.dumps(export_dataset(accepted, args.output, args.repo_id),
                             ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"ACT 数据整理停止：{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
