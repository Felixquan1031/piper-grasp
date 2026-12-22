"""Offline recording, synchronization and ACT dataset contract checks."""
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eye_in_hand_toolkit.act_dataset import ApproachRecorder, fingerprint, write_metadata
from eye_in_hand_toolkit.bottle_act_data import (
    export_dataset, load_episode, report, resampled_frames, scan_episodes,
)

SPEC = importlib.util.spec_from_file_location("bottle_act_train_tests", ROOT / "scripts/bottle_act_train.py")
train = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train)


PROOF = {"contact_confirmed": True, "result_status": "bottle_pick_transfer_release_verified"}


def snapshot_at(t):
    q = np.full(6, (t - 100) * .1)
    return {"color_bgr": np.full((530, 848, 3), [0, 0, 255], np.uint8),
            "camera_timestamp_s": t, "joint_timestamp_s": t + .005,
            "state_timestamps_s": [t + .005] * 3, "joints_deg": np.rad2deg(q),
            "read_time_s": t + .01,
            "gripper": {"opening_mm": 84., "effort_nm": .02, "enabled": True,
                        "status_code": 64, "timestamp_s": t + .005}}


def make_episode(tmp_path, name="run", success=True, count=30, calibration=None):
    clock = SimpleNamespace(t=100.)
    recorder = ApproachRecorder(tmp_path / name / "act_approach", lambda: snapshot_at(clock.t),
                                calibration=calibration or {"serial": "camera-one"},
                                task_config={"lift_m": .04}, opening_mm=84.)
    for i in range(count):
        clock.t = 100 + i / 20
        recorder.sample_once()
    recorder.finish(success, "workflow failed", PROOF if success else {})
    return recorder


class FakeDataset:
    """The public create/add_frame/save_episode/finalize API, including mutation."""
    @classmethod
    def create(cls, **kwargs):
        result = cls()
        result.options = kwargs
        result.root = kwargs["root"]
        result.root.mkdir()
        result.frames, result.episodes, result.current = [], [], []
        result.finalized = result.writer_stopped = False
        cls.latest = result
        return result

    def add_frame(self, frame):
        assert frame.pop("task")
        self.frames.append(frame)
        self.current.append(frame)

    def save_episode(self):
        self.episodes.append(self.current)
        self.current = []

    def finalize(self):
        self.finalized = True
        (self.root / "meta").mkdir(exist_ok=True)
        write_metadata(self.root / "meta/info.json", {
            "features": self.options["features"], "total_episodes": len(self.episodes),
            "total_frames": len(self.frames), "fps": self.options["fps"]})

    def stop_image_writer(self):
        self.writer_stopped = True


def test_read_only_raw_recording_and_next_observed_pose_actions(tmp_path):
    recorder = make_episode(tmp_path)
    assert recorder.finalized and recorder.stopped and recorder.stream.closed
    assert recorder.metadata["grasp_verified"]
    assert recorder.metadata["duplicate_frames_skipped"] == 1
    episode = load_episode(recorder.directory / "episode.json")
    frames = list(resampled_frames(episode))
    assert 27 <= len(frames) <= 29
    assert frames[0]["state"].shape == (7,)
    assert frames[0]["action"].shape == (6,)
    assert frames[0]["state"].dtype == frames[0]["action"].dtype == np.float32
    assert frames[0]["state"][:6] == pytest.approx(np.zeros(6), abs=1e-6)
    assert frames[0]["action"] == pytest.approx(np.full(6, .005), abs=1e-6)
    assert frames[0]["state"][-1] == 84.
    assert frames[0]["action"][0] < episode.rows[-1]["joint_rad"][0]
    # Finalized outcomes cannot be overwritten by a later generic cleanup.
    recorder.finish(False, "cleanup")
    assert recorder.metadata["status"] == "verified"


@pytest.mark.parametrize("success,count", [(False, 30), (True, 3)])
def test_failed_or_short_episodes_stay_out_of_training(tmp_path, success, count):
    recorder = make_episode(tmp_path, success=success, count=count)
    assert recorder.metadata["status"] == "rejected"
    accepted, rejected = scan_episodes(tmp_path)
    assert not accepted and len(rejected) == 1
    assert (recorder.directory / "images/000000.jpg").exists()


@pytest.mark.parametrize("mutate,match", [
    (lambda s: s.update(joint_timestamp_s=99.), "150 ms"),
    (lambda s: s["gripper"].update(enabled=False), "失能"),
    (lambda s: s["gripper"].update(opening_mm=86.01), "2 mm"),
    (lambda s: s.update(joints_deg=[float("nan")] * 6), "有限"),
    (lambda s: s.update(color_bgr=np.zeros((30, 20, 3), np.uint8)), "848"),
])
def test_recording_rejects_stale_disabled_moving_gripper_and_invalid_samples(tmp_path, mutate, match):
    sample = snapshot_at(100.)
    mutate(sample)
    recorder = ApproachRecorder(tmp_path / "act_approach", lambda: sample,
                                calibration={}, task_config={}, opening_mm=84.)
    with pytest.raises(ValueError, match=match):
        recorder.start()
    assert recorder.stream.closed and recorder.finalized
    assert recorder.metadata["status"] == "rejected"


def test_duplicate_camera_frames_are_skipped_and_long_gaps_rejected(tmp_path):
    clock = SimpleNamespace(t=100.)
    recorder = ApproachRecorder(tmp_path / "act_approach", lambda: snapshot_at(clock.t),
                                calibration={}, task_config={}, opening_mm=84.)
    assert recorder.sample_once()
    assert not recorder.sample_once()
    clock.t += .2
    with pytest.raises(ValueError, match="丢帧"):
        recorder.sample_once()
    recorder.finish(False, "gap")
    assert recorder.metadata["status"] == "rejected"


def test_background_reader_is_joined_after_failure(tmp_path):
    count = 0
    def snapshot():
        nonlocal count
        count += 1
        if count >= 3:
            raise RuntimeError("fixture camera failed")
        now = time.time()
        s = snapshot_at(now - .01)
        s["joints_deg"] = np.zeros(6)
        return s
    recorder = ApproachRecorder(tmp_path / "act_approach", snapshot,
                                calibration={}, task_config={}, opening_mm=84.)
    recorder.start()
    assert recorder.quit.wait(2)
    recorder.finish(True, evidence=PROOF)
    assert not recorder.thread.is_alive() and recorder.stream.closed
    assert recorder.metadata["status"] == "rejected"
    assert "fixture camera failed" in recorder.metadata["rejection_reason"]


@pytest.mark.parametrize("mutation,match", [
    (lambda m, r: m.update(action_units="degrees"), "单位"),
    (lambda m, r: m["verification_evidence"].update(contact_confirmed=False), "证据"),
    (lambda m, r: r[1].update(image="../../outside.jpg"), "越出"),
    (lambda m, r: r[1].update(time_s=0.), "相对时间"),
    (lambda m, r: r[1].update(joint_rad=[float("nan")] * 6), "有限"),
])
def test_export_revalidates_raw_data_and_image_boundaries(tmp_path, mutation, match):
    recorder = make_episode(tmp_path)
    meta = recorder.metadata
    rows = [json.loads(line) for line in (recorder.directory / "samples.jsonl").read_text().splitlines()]
    mutation(meta, rows)
    write_metadata(recorder.directory / "episode.json", meta)
    (recorder.directory / "samples.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    accepted, rejected = scan_episodes(tmp_path)
    assert not accepted and match in rejected[0]["reason"]


def test_lerobot_export_rgb_feature_units_and_metadata_are_complete(tmp_path):
    make_episode(tmp_path, "one")
    make_episode(tmp_path, "failed", success=False)
    make_episode(tmp_path, "two")
    accepted, rejected = scan_episodes(tmp_path)
    result = export_dataset(accepted, tmp_path / "dataset", dataset_class=FakeDataset)
    dataset = FakeDataset.latest
    assert result["episodes"] == 2 and len(dataset.episodes) == 2 and len(rejected) == 1
    assert dataset.finalized and dataset.writer_stopped
    assert dataset.options["use_videos"] is False
    assert dataset.frames[0]["observation.images.wrist"].shape == (320, 512, 3)
    # Native camera is BGR; dataset must be RGB (red in channel zero).
    assert dataset.frames[0]["observation.images.wrist"][0, 0, 0] > 240
    assert dataset.frames[0]["observation.images.wrist"][0, 0, 2] < 10
    assert (tmp_path / "dataset/bottle_act_contract.json").is_file()
    assert report(accepted, rejected)["raw_samples"] == 60
    with pytest.raises(ValueError, match="不覆盖"):
        export_dataset(accepted, tmp_path / "dataset", dataset_class=FakeDataset)


def test_calibration_changes_cannot_be_mixed(tmp_path):
    one = make_episode(tmp_path, "one")
    two = make_episode(tmp_path, "two", calibration={"serial": "other"})
    with pytest.raises(ValueError, match="标定"):
        export_dataset([load_episode(r.directory / "episode.json") for r in (one, two)],
                       tmp_path / "dataset", dataset_class=FakeDataset)
    assert not (tmp_path / "dataset").exists()


def test_export_failure_does_not_publish_a_trainable_contract(tmp_path):
    recorder = make_episode(tmp_path)
    class FailingDataset(FakeDataset):
        def add_frame(self, frame):
            raise RuntimeError("fixture write failed")
    with pytest.raises(RuntimeError, match="write failed"):
        export_dataset([load_episode(recorder.directory / "episode.json")], tmp_path / "dataset",
                       dataset_class=FailingDataset)
    assert FailingDataset.latest.finalized and FailingDataset.latest.writer_stopped
    assert not (tmp_path / "dataset/bottle_act_contract.json").exists()


def test_training_uses_complete_disjoint_episodes_and_no_upload(tmp_path):
    for i in range(5):
        make_episode(tmp_path, f"run{i}")
    accepted, _ = scan_episodes(tmp_path)
    root = tmp_path / "dataset with spaces"
    export_dataset(accepted, root, dataset_class=FakeDataset)
    output = tmp_path / "train with spaces"
    plan = train.training_plan(root, output)
    assert len(plan["train_episodes"]) == 4 and len(plan["validation_episodes"]) == 1
    assert not set(plan["train_episodes"]) & set(plan["validation_episodes"])
    assert set(plan["train_episodes"] + plan["validation_episodes"]) == set(range(5))
    assert plan["train_episodes"] == train.training_plan(root, output)["train_episodes"]
    assert f"--dataset.root={root}" in plan["command"]
    assert "--policy.push_to_hub=false" in plan["command"]
    assert "--wandb.enable=false" in plan["command"]
    assert "--policy.n_action_steps=1" in plan["command"]
    assert train.main(["--dataset", str(root), "--output-dir", str(output), "--print-command"]) == 0
    assert not output.exists() and not output.with_name(output.name + "_split.json").exists()


def test_training_rejects_one_episode_and_existing_output(tmp_path):
    r = make_episode(tmp_path)
    export_dataset([load_episode(r.directory / "episode.json")], tmp_path / "dataset", dataset_class=FakeDataset)
    with pytest.raises(ValueError, match="两轮"):
        train.training_plan(tmp_path / "dataset", tmp_path / "train")
    (tmp_path / "train").mkdir()
    with pytest.raises(ValueError, match="已存在"):
        train.training_plan(tmp_path / "dataset", tmp_path / "train")


def test_fingerprint_is_stable_for_runtime_numpy_values():
    assert fingerprint({"x": np.array([1, 2]), "y": np.float64(.1)}) == fingerprint({"y": .1, "x": [1, 2]})


@pytest.mark.parametrize("complete", [True, False])
def test_train_launcher_preserves_split_and_requires_weights_and_processors(tmp_path, monkeypatch, complete):
    for name in ("one", "two"):
        make_episode(tmp_path, name)
    accepted, _ = scan_episodes(tmp_path)
    dataset = tmp_path / "dataset"
    output = tmp_path / "train"
    export_dataset(accepted, dataset, dataset_class=FakeDataset)
    monkeypatch.setattr(train, "require_lerobot", lambda: None)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    def run(command, *, cwd, check):
        assert not output.exists() and cwd == ROOT and check is False
        assert isinstance(command, list) and "--policy.type=act" in command
        model = output / "checkpoints/last/pretrained_model"
        model.mkdir(parents=True)
        for name in ("config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
            if complete or name == "config.json":
                (model / name).write_text("fixture")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(train.subprocess, "run", run)
    args = ["--dataset", str(dataset), "--output-dir", str(output), "--steps", "1"]
    if complete:
        assert train.main(args) == 0
        assert (output / "bottle_act_split.json").is_file()
        assert (output / "checkpoints/last/pretrained_model/bottle_act_contract.json").is_file()
    else:
        with pytest.raises(SystemExit) as error:
            train.main(args)
        assert error.value.code == 1
        assert not (output / "checkpoints/last/pretrained_model/bottle_act_contract.json").exists()
    assert output.with_name(output.name + "_split.json").is_file()
