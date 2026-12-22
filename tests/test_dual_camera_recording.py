"""Synthetic cameras and receive-only CAN; never connects to hardware."""
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from eye_in_hand_toolkit import dual_camera_recording as recording

ROOT = Path(__file__).resolve().parents[1]


def feed(reader, stamp, values=None):
    values = [0, 0, 0, 0, 0, 0] if values is None else values
    reader.ingest(0x2A8, struct.pack('>ihBB', 12500, -86, 64, 0), stamp)
    for index, identifier in enumerate((0x2A5, 0x2A6, 0x2A7)):
        reader.ingest(identifier, struct.pack('>ii', *values[index * 2:index * 2 + 2]), stamp)


def test_passive_decoder_preserves_signed_joint_gripper_and_observed_commands():
    reader = recording.PassiveCanReader()
    reader.ingest(0x155, struct.pack('>ii', -12345, 67890), 100.)
    reader.ingest(0x159, struct.pack('>iHBB', 0, 250, 1, 0), 100.)
    feed(reader, 100., [1000, -2000, 3000, -4000, 5000, -6000])
    state = reader.nearest(100.)
    assert state['joint_rad'] == pytest.approx([math.radians(value) for value in (1, -2, 3, -4, 5, -6)])
    assert state['gripper']['opening_mm'] == 12.5
    assert state['gripper']['effort_nm'] == -.086
    assert state['gripper']['status_code'] == 64
    assert state['commands_observed']['0x155']['target_mdeg'] == [-12345, 67890]
    assert state['commands_observed']['0x159']['effort_mNm'] == 250
    reader.ingest(0x2A5, b'bad', 100.)
    reader.ingest(0x2A5, bytes(8), float('nan'))
    assert len(reader.history) == 1


def test_can_worker_only_receives_and_closes_its_own_socket(monkeypatch, tmp_path):
    import can

    messages = [SimpleNamespace(arbitration_id=identifier, data=bytearray(8), timestamp=time.time(),
                                is_error_frame=False, is_remote_frame=False, is_rx=True)
                for identifier in (0x2A8, 0x2A5, 0x2A6, 0x2A7)]
    options = {}
    closed = []

    class ReceiveOnlyBus:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def recv(self, timeout):
            if messages:
                return messages.pop(0)
            time.sleep(.001)

        def send(self, *args, **kwargs):
            pytest.fail('Recorder must never send a CAN command')

    def make_bus(**kwargs):
        options.update(kwargs)
        return ReceiveOnlyBus()

    monkeypatch.setattr(can, 'Bus', make_bus)
    reader = recording.PassiveCanReader(log_path=tmp_path / 'can.jsonl')
    reader.start()
    deadline = time.monotonic() + 1
    while not reader.history and time.monotonic() < deadline:
        time.sleep(.001)
    reader.close()
    assert len(reader.history) == 1
    assert closed == [True]
    assert options['receive_own_messages'] is False
    assert {entry['can_id'] for entry in options['can_filters']} == set(recording.CAN_IDS)
    assert len((tmp_path / 'can.jsonl').read_text().splitlines()) == 4


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    clock = SimpleNamespace(wall=100., mono=100.)
    monkeypatch.setattr(recording.time, 'time', lambda: clock.wall)
    monkeypatch.setattr(recording.time, 'monotonic', lambda: clock.mono)
    wrist_path = tmp_path / 'wrist.npz'
    reader = recording.PassiveCanReader()
    jpeg = cv2.imencode('.jpg', np.full((20, 32, 3), 110, np.uint8))[1].tobytes()
    head = {'jpeg': jpeg, 'timestamp_s': 100., 'frame_number': 1, 'device_timestamp_ms': '777'}

    def update(stamp):
        clock.wall = stamp
        clock.mono = stamp
        head['timestamp_s'] = stamp
        head['frame_number'] += 1
        np.savez(wrist_path, timestamp_s=stamp, color=np.full((12, 24, 3), 70, np.uint8))
        feed(reader, stamp)

    update(100.)
    recorder = recording.DualCameraRecorder(tmp_path / 'episode', reader, wrist_path,
                                            fps=2, head_reader=lambda *_: head)
    recorder.metadata['trajectory_coverage'] = 'before_submit_through_home'
    yield SimpleNamespace(recorder=recorder, reader=reader, update=update, clock=clock, head=head)
    if not recorder.stream.closed:
        recorder.finish(False, 'test cleanup')


def test_paired_images_and_state_preserve_native_dimensions_and_timestamps(synthetic):
    recorder = synthetic.recorder
    assert recorder.sample_once()
    assert not recorder.sample_once()
    synthetic.update(100.1)
    assert recorder.sample_once()
    metadata = recorder.finish(True, 'home', {'home_status': 'zero_reached'})
    assert metadata['status'] == 'completed'
    assert metadata['training_ready'] is False
    assert metadata['commands_sent_by_recorder'] is False
    assert metadata['first_sample_timestamp_s'] == 100.
    assert metadata['last_sample_timestamp_s'] == 100.1
    rows = [json.loads(line) for line in (recorder.directory / 'samples.jsonl').read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]['image_size_wh'] == {'head': [32, 20], 'wrist': [24, 12]}
    assert rows[0]['timestamp_s'] == rows[0]['head_timestamp_s'] == rows[0]['joint_timestamp_s'] == 100.
    assert rows[0]['head_device_timestamp_ms'] == '777'
    assert rows[0]['sensor_skew_s'] == 0
    for row in rows:
        for name, path in row['images'].items():
            image = cv2.imread(str(recorder.directory / path))
            assert [image.shape[1], image.shape[0]] == row['image_size_wh'][name]


@pytest.mark.parametrize('fault', ['skew', 'stale_wrist', 'stale_can', 'invalid_head'])
def test_unusable_pairs_are_not_silently_saved(synthetic, fault):
    if fault == 'skew':
        synthetic.head['timestamp_s'] = 99.8
    elif fault == 'stale_wrist':
        synthetic.clock.wall = 101.
    elif fault == 'stale_can':
        synthetic.reader.history[-1]['joint_timestamps_s'][0] = 99.
    else:
        synthetic.head['jpeg'] = b'not-a-jpeg'
    with pytest.raises(ValueError):
        synthetic.recorder.sample_once()
    assert synthetic.recorder.count == 0
    assert not list((synthetic.recorder.directory / 'images/head').glob('*.jpg'))


def test_frozen_camera_marks_even_a_successful_task_incomplete(synthetic):
    recorder = synthetic.recorder
    recorder.sample_once()
    synthetic.update(100.1)
    recorder.sample_once()
    synthetic.clock.mono = 100.8
    assert not recorder.sample_once()
    metadata = recorder.finish(True, 'robot succeeded')
    assert metadata['status'] == 'incomplete'
    assert metadata['capture_gaps']
    assert metadata['task_reported_success']


def test_resumed_job_is_never_labelled_as_a_complete_demonstration(synthetic):
    recorder = synthetic.recorder
    recorder.sample_once()
    synthetic.update(100.1)
    recorder.sample_once()
    recorder.metadata['trajectory_coverage'] = 'partial_resume'
    assert recorder.finish(True, 'home')['status'] == 'incomplete'


def result_job(root, action='grasp_bag'):
    run = root / 'results/user_samples/test_run'
    run.mkdir(parents=True)
    result = {'status': 'bag_pick_transfer_release_verified', 'home': {'status': 'zero_reached'}}
    if action == 'grasp_bottle':
        result = {'status': 'bottle_pick_transfer_release_verified', 'transfer_release': {
            'status': 'bottle_fixed_basket_release_completed', 'homing': {'status': 'zero_reached'},
            'placement_return': {'status': 'path1_reached'}}}
    (run / 'result.json').write_text(json.dumps(result))
    return {'job_id': 'job1', 'request_id': 'request1', 'action': action,
            'state': 'succeeded', 'run_dir': str(run)}


@pytest.mark.parametrize('fault', ['running', 'not_home', 'nonzero', 'stale', 'future', 'nan', 'foreign'])
@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
def test_home_requires_this_terminal_job_result_and_fresh_six_axis_zero(tmp_path, fault, action):
    job = result_job(tmp_path, action)
    reader = recording.PassiveCanReader()
    feed(reader, time.time())
    if fault == 'running':
        job['state'] = 'running'
    elif fault == 'not_home':
        (Path(job['run_dir']) / 'result.json').write_text(json.dumps({'home': {'status': 'moving'}}))
    elif fault == 'nonzero':
        reader.history[-1]['joint_rad'][2] = math.radians(1)
    elif fault == 'stale':
        reader.history[-1]['joint_timestamps_s'][0] -= 1
    elif fault == 'future':
        reader.history[-1]['joint_timestamps_s'][0] += 1
    elif fault == 'nan':
        reader.history[-1]['joint_rad'][0] = float('nan')
    else:
        job['run_dir'] = str(tmp_path / 'outside')
        with pytest.raises(ValueError, match='不属于'):
            recording.home_evidence(job, tmp_path, reader)
        return
    assert recording.home_evidence(job, tmp_path, reader) is None


@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
def test_verified_home_retains_result_and_measured_joint_evidence(tmp_path, action):
    job = result_job(tmp_path, action)
    reader = recording.PassiveCanReader()
    feed(reader, time.time(), [0, 0, 62, 0, 0, 0])
    evidence = recording.home_evidence(job, tmp_path, reader)
    assert evidence['home_status'] == 'zero_reached'
    assert evidence['job_id'] == 'job1'
    assert evidence['measured_joint_rad'][2] == pytest.approx(math.radians(.062))
    assert evidence['physical_release_visually_verified'] is False


@pytest.mark.parametrize('accuracy_checked', [False, True, None])
def test_bottle_home_accepts_explicit_motion_completion_without_path1_accuracy(tmp_path, accuracy_checked):
    job = result_job(tmp_path, 'grasp_bottle')
    path = Path(job['run_dir']) / 'result.json'
    result = json.loads(path.read_text())
    result['transfer_release']['placement_return'] = {
        'status': 'path1_motion_completed', 'position_accuracy_checked': accuracy_checked}
    path.write_text(json.dumps(result))
    reader = recording.PassiveCanReader()
    feed(reader, time.time())
    evidence = recording.home_evidence(job, tmp_path, reader)
    assert (evidence is not None) is (accuracy_checked is False)
    reader.history[-1]['joint_rad'][0] = math.radians(.8)
    assert recording.home_evidence(job, tmp_path, reader) is None


def test_binding_cannot_follow_another_request(tmp_path):
    episode = tmp_path / 'episode'
    episode.mkdir()
    assert recording.read_bound_job(episode, tmp_path) is None
    (episode / 'binding.json').write_text(json.dumps({'job_id': 'job1', 'request_id': 'wanted'}))
    (tmp_path / 'jobs.json').write_text(json.dumps({'jobs': [{'job_id': 'job1', 'request_id': 'other'}]}))
    with pytest.raises(ValueError, match='不一致'):
        recording.read_bound_job(episode, tmp_path)


@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
def test_sidecar_waits_past_initial_zero_until_bound_job_returns_home(monkeypatch, tmp_path, action):
    spec = importlib.util.spec_from_file_location('recording_sidecar', ROOT / 'scripts/record_dual_camera_episode.py')
    sidecar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sidecar)
    job = result_job(tmp_path, action)
    episode = tmp_path / 'episode'
    episode.mkdir()
    (episode / 'binding.json').write_text(json.dumps({'trajectory_coverage': 'before_submit_through_home'}))
    wrist = tmp_path / 'runtime/grasp/latest_rgbd.npz'
    wrist.parent.mkdir(parents=True)
    stamp = time.time()
    np.savez(wrist, timestamp_s=stamp, color=np.zeros((12, 24, 3), np.uint8))
    jpeg = cv2.imencode('.jpg', np.zeros((20, 32, 3), np.uint8))[1].tobytes()
    reader = recording.PassiveCanReader()
    feed(reader, stamp)
    calls = []

    def current_job(*args):
        calls.append(True)
        feed(reader, time.time())
        return {**job, 'state': 'running'} if len(calls) == 1 else job

    original = sidecar.DualCameraRecorder
    monkeypatch.setattr(sidecar, 'ROOT', tmp_path)
    monkeypatch.setattr(sidecar.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(sidecar, 'threading', SimpleNamespace(Event=lambda: SimpleNamespace(
        is_set=lambda: False, wait=lambda *_: None, set=lambda: None)))
    monkeypatch.setattr(sidecar, 'urlopen', lambda *args, **kwargs: io.BytesIO(
        b'{"ok":true,"color_recording_api_version":1,"metadata":{}}'))
    monkeypatch.setattr(sidecar, 'PassiveCanReader', lambda **kwargs: reader)
    monkeypatch.setattr(reader, 'start', lambda: None)
    monkeypatch.setattr(sidecar, 'read_bound_job', current_job)
    monkeypatch.setattr(sidecar, 'DualCameraRecorder', lambda *args, **kwargs: original(
        *args, **kwargs, head_reader=lambda *_: {'jpeg': jpeg, 'timestamp_s': stamp, 'frame_number': 1}))
    assert sidecar.main(['--output', str(episode), '--fps', '1', '--action', action]) == 0
    metadata = json.loads((episode / 'episode.json').read_text())
    assert len(calls) == 2
    assert metadata['status'] == 'completed'
    assert metadata['evidence']['home_status'] == 'zero_reached'
    assert metadata['commands_sent_by_recorder'] is False
    assert metadata['action'] == action
    assert metadata['object_kind'] == action.removeprefix('grasp_')
    assert metadata['task'] == action.removeprefix('grasp_') + '_grasp_transfer_release_and_home'
    assert metadata['training_ready'] is False


def test_binding_cannot_follow_another_object_kind(tmp_path):
    episode = tmp_path / 'episode'
    episode.mkdir()
    (episode / 'binding.json').write_text(json.dumps({
        'job_id': 'job1', 'request_id': 'request', 'action': 'grasp_bottle'}))
    (tmp_path / 'jobs.json').write_text(json.dumps({'jobs': [
        {'job_id': 'job1', 'request_id': 'request', 'action': 'grasp_bag'}]}))
    with pytest.raises(ValueError, match='物品类型'):
        recording.read_bound_job(episode, tmp_path)


@pytest.mark.parametrize('fault', ['missing_return', 'failed_return', 'early_inner_result', 'bag_result'])
def test_bottle_home_needs_final_grasp_and_reverse_return_proof(tmp_path, fault):
    job = result_job(tmp_path, 'grasp_bottle')
    path = Path(job['run_dir']) / 'result.json'
    result = json.loads(path.read_text())
    if fault == 'missing_return':
        del result['transfer_release']['placement_return']
    elif fault == 'failed_return':
        result['transfer_release']['placement_return']['status'] = 'failed'
    elif fault == 'early_inner_result':
        result = result['transfer_release']
    else:
        result = {'status': 'bag_pick_transfer_release_verified', 'home': {'status': 'zero_reached'}}
    path.write_text(json.dumps(result))
    reader = recording.PassiveCanReader()
    feed(reader, time.time())
    assert recording.home_evidence(job, tmp_path, reader) is None
