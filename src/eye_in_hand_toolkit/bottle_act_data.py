"""Validate raw approach episodes and export a local LeRobot ACT dataset."""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import re

import cv2
import numpy as np

from .act_dataset import IMAGE_SIZE, observation_contract, write_metadata


LEROBOT_VERSION = "0.4.4"
TASK = "Approach the upright bottle with the gripper open"


def require_lerobot():
    try:
        installed = version("lerobot")
    except PackageNotFoundError as error:
        raise RuntimeError("请先用独立 .venv-act 安装 requirements-act.txt；采集无需安装 ACT") from error
    if installed != LEROBOT_VERSION:
        raise RuntimeError(f"本接口使用 LeRobot {LEROBOT_VERSION}，当前为 {installed}")


@dataclass
class RawEpisode:
    path: Path
    metadata: dict
    rows: list

    @property
    def contract(self):
        return observation_contract(self.metadata["calibration_fingerprint"], self.metadata["fps"])


def episode_paths(root):
    root = Path(root).resolve()
    if not root.exists():
        raise ValueError(f"采集目录不存在：{root}")
    if root.is_file():
        return [root]
    if (root / "episode.json").is_file():
        return [root / "episode.json"]
    return sorted(root.glob("**/act_approach/episode.json"))


def image_path(episode, row):
    relative = Path(row["image"])
    path = (episode.path.parent / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(episode.path.parent.resolve()):
        raise ValueError("ACT 图像引用越出采集目录")
    if not path.is_file():
        raise ValueError(f"ACT 图像缺失：{relative}")
    return path


def load_episode(path):
    path = Path(path).resolve()
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("status") != "verified" or meta.get("grasp_verified") is not True:
        raise ValueError(meta.get("rejection_reason") or f"本轮状态为 {meta.get('status')}，未验证抓取")
    proof = meta.get("verification_evidence", {})
    if (proof.get("contact_confirmed") is not True
            or proof.get("result_status") != "bottle_pick_transfer_release_verified"):
        raise ValueError("ACT 记录缺少夹持确认和完整抓放流程通过的证据")
    fps = meta.get("fps")
    if isinstance(fps, bool) or not isinstance(fps, int) or not 10 <= fps <= 30:
        raise ValueError("ACT 采集频率无效")
    cal = meta.get("calibration_fingerprint", "")
    if not isinstance(cal, str) or not re.fullmatch("[0-9a-f]{64}", cal):
        raise ValueError("ACT 缺少标定指纹")
    contract = observation_contract(cal, fps)
    if any(meta.get(key) != value for key, value in contract.items()):
        raise ValueError("ACT 图像、状态或动作的单位/格式不匹配")
    if meta.get("recording_error"):
        raise ValueError(meta["recording_error"])
    rows = [json.loads(line) for line in (path.parent / "samples.jsonl").read_text().splitlines() if line]
    if len(rows) < fps or len(rows) != meta.get("sample_count"):
        raise ValueError("ACT 有效帧不足一秒，或帧数与元数据不一致")
    episode = RawEpisode(path, meta, rows)
    values = np.array([[r["time_s"], r["joint_time_s"], r["gripper_time_s"],
                        *r["joint_rad"], r["gripper_feedback_mm"]] for r in rows], float)
    if values.shape != (len(rows), 10) or not np.isfinite(values).all():
        raise ValueError("ACT 轨迹必须包含六个有限弧度关节和夹爪反馈")
    # Recorded timestamps are used to align RGB and encoders during resampling.
    first_stamp = float(rows[0]["camera_timestamp_s"])
    stamps = np.asarray([[r["camera_timestamp_s"], r["joint_timestamp_s"],
                          r["gripper_timestamp_s"]] for r in rows], float)
    if not np.isfinite(stamps).all() or not np.allclose(stamps - first_stamp, values[:, :3], atol=1e-6, rtol=0):
        raise ValueError("ACT 传感器时间戳与相对时间不一致")
    differences = np.diff(values[:, :3], axis=0)
    if np.any(differences[:, 0] <= 0) or np.any(differences[:, 1:] < 0):
        raise ValueError("ACT 帧重复或传感器时间戳倒退")
    if np.max(differences) > 3 / fps + .01:
        raise ValueError("ACT 传感器丢帧间隔过大，不能插值补齐")
    for column, observed in ((1, values[:, 3:9]), (2, values[:, 9:10])):
        repeated = np.diff(values[:, column]) == 0
        if np.any(abs(np.diff(observed, axis=0)[repeated]) > 1e-9):
            raise ValueError("ACT 同一反馈时间戳对应不同位置")
    if np.max(abs(values[:, 3:9])) > 2 * np.pi or np.any((values[:, 9] < 0) | (values[:, 9] > 100)):
        raise ValueError("ACT 轨迹的弧度或夹爪毫米单位无效")
    for index, row in enumerate(rows):
        if row["frame_index"] != index:
            raise ValueError("ACT 帧序号不连续")
        sensor_stamps = np.array([*stamps[index], *row["state_timestamps_s"]], float)
        age = float(row["read_time_s"]) - sensor_stamps
        if not np.isfinite(age).all() or np.any(age < 0) or np.any(age > .15):
            raise ValueError("ACT 记录存在过期或不同步的传感器反馈")
        image = cv2.imread(str(image_path(episode, row)))
        if image is None or image.shape != (IMAGE_SIZE[1], IMAGE_SIZE[0], 3):
            raise ValueError("ACT 图像损坏或尺寸不匹配")
    if resampling_times(episode).size < 2:
        raise ValueError("ACT 没有足够的连续时间可构造下一时刻动作")
    return episode


def scan_episodes(root):
    accepted, rejected = [], []
    for path in episode_paths(root):
        try:
            accepted.append(load_episode(path))
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            rejected.append({"episode": str(path), "reason": str(error)})
    return accepted, rejected


def report(accepted, rejected):
    return {"accepted_episodes": len(accepted), "rejected_episodes": len(rejected),
            "raw_samples": sum(len(e.rows) for e in accepted),
            "resampled_frames": sum(len(resampling_times(e)) for e in accepted),
            "accepted": [str(e.path) for e in accepted], "rejected": rejected}


def resampling_times(episode):
    rows, fps = episode.rows, episode.metadata["fps"]
    start = max(rows[0][key] for key in ("time_s", "joint_time_s", "gripper_time_s"))
    end = min(rows[-1][key] for key in ("time_s", "joint_time_s", "gripper_time_s")) - 1 / fps
    count = max(0, int(np.floor((end - start) * fps + 1e-7)) + 1)
    return start + np.arange(count) / fps


def resampled_frames(episode):
    rows = episode.rows
    times = np.array([r["time_s"] for r in rows])
    joint_times = np.array([r["joint_time_s"] for r in rows])
    grip_times = np.array([r["gripper_time_s"] for r in rows])
    joints = np.array([r["joint_rad"] for r in rows])
    grip = np.array([r["gripper_feedback_mm"] for r in rows])
    for t in resampling_times(episode):
        right = min(int(np.searchsorted(times, t)), len(times) - 1)
        left = max(0, right - 1)
        image_index = min((left, right), key=lambda i: abs(times[i] - t))
        q = [np.interp(t, joint_times, joints[:, j]) for j in range(6)]
        next_q = [np.interp(t + 1 / episode.metadata["fps"], joint_times, joints[:, j]) for j in range(6)]
        yield {"source_time_s": float(t), "image_path": image_path(episode, rows[image_index]),
               "state": np.asarray([*q, np.interp(t, grip_times, grip)], dtype=np.float32),
               "action": np.asarray(next_q, dtype=np.float32)}


def export_dataset(episodes, root, repo_id="local/bottle-approach", *, dataset_class=None):
    root = Path(root).resolve()
    if root.exists():
        raise ValueError(f"输出目录已存在，不覆盖数据：{root}")
    if not episodes:
        raise ValueError("没有可训练的成功接近记录，请先运行 --record-act-approach")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id):
        raise ValueError("repo-id 必须是 namespace/name；只是本地数据集名称，不上传")
    contract = episodes[0].contract
    if any(e.contract != contract for e in episodes):
        raise ValueError("采集记录的标定、帧率或单位不一致，请分别整理为不同数据集")
    if dataset_class is None:
        require_lerobot()
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        dataset_class = LeRobotDataset
    features = {
        "observation.images.wrist": {"dtype": "image", "shape": (IMAGE_SIZE[1], IMAGE_SIZE[0], 3),
                                     "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (7,), "names": contract["state_names"]},
        "action": {"dtype": "float32", "shape": (6,), "names": contract["action_names"]},
    }
    root.parent.mkdir(parents=True, exist_ok=True)
    dataset = dataset_class.create(repo_id=repo_id, fps=contract["fps"], features=features,
                                   root=root, robot_type="piper_eye_in_hand", use_videos=False)
    sources = []
    try:
        for index, episode in enumerate(episodes):
            count = 0
            for frame in resampled_frames(episode):
                image = cv2.imread(str(frame["image_path"]))
                if image is None:
                    raise ValueError(f"整理期间图像已丢失：{frame['image_path']}")
                dataset.add_frame({"observation.images.wrist": cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                                   "observation.state": frame["state"], "action": frame["action"],
                                   "task": TASK})
                count += 1
            dataset.save_episode()
            sources.append({"episode_index": index, "source": str(episode.path), "frames": count,
                            "task_config_fingerprint": episode.metadata["task_config_fingerprint"],
                            "resampling_start_s": float(resampling_times(episode)[0])})
    finally:
        # LeRobot v3 buffers parquet metadata. This must run even for an error;
        # the contract below is only written after a complete successful export.
        dataset.finalize()
        dataset.stop_image_writer()
    write_metadata(root / "bottle_act_contract.json", contract)
    write_metadata(root / "bottle_act_sources.json", {"lerobot_version": LEROBOT_VERSION,
                                                     "repo_id": repo_id, "episodes": sources})
    return {"root": str(root), "repo_id": repo_id, "episodes": len(sources),
            "frames": sum(s["frames"] for s in sources)}
