"""Replay saved high-table views locally. No camera, arm or planner connection."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / path) for path in ("examples/piper_samples", "scripts", "src")
]
import bottle_active_surface as active
import bottle_high_table_start as ht
from multiclass_client import VisionClient


def replay(source, output):
    def read(name):
        return json.loads((source / name).read_text())

    ref = ht.read_frame(source / "observed.npz")
    near = ht.read_frame(source / "secondary/observed.npz")
    objects = read("network/network.json")["objects"]
    if len(objects) != 1 or objects[0]["category"] != "bottle":
        raise ValueError("回放需要已识别单瓶的完整远景")
    mask = ht.read_frame(source / "network/masks.npz")[objects[0]["mask_key"]].astype(
        bool
    )
    ref.update(
        bottle_target_mask=mask,
        can_mask=cv2.erode(mask.astype("uint8") * 255, np.ones((5, 5), np.uint8)),
    )
    g = read("measured.json")["geometry"]
    config = ht.configuration(ht.bp.load_config(ht.bp.CONFIG), 9, return_speed=9)
    if (source / "prepared_opening.json").is_file():
        config["prepared_opening"] = read("prepared_opening.json")
    if ht.bp.bottle_capture_settings(config)["stability_gate_enabled"]:
        raise ValueError("此回放入口仅处理两张已存档的独立 RGB-D 观测")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "secondary/observed.npz", output / "observed.npz")
    client = VisionClient(persistent=False)
    try:
        active.segment_near(client, output, [near], lambda: None)
    finally:
        client.close()
    refined, _ = ht.relocate(output, g, ref, [near], near["joint_deg"], config)
    return active.prepare_cloud(output, ref, near, g, refined, ht.bp.guard.camera)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="已有高桌任务记录目录")
    parser.add_argument("output", type=Path, help="独立的新输出目录")
    args = parser.parse_args()
    print(json.dumps(replay(args.source.resolve(), args.output.resolve()), indent=2))
