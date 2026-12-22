"""Dual RGB demonstrations with passive SocketCAN observations, never CAN writes."""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import struct
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np

from .act_dataset import write_metadata
from .grasp_tasks import completed_grasp_home, grasp_task

CAN_IDS = (0x151, 0x155, 0x156, 0x157, 0x159, 0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8)
TERMINAL = {'succeeded', 'failed', 'cancelled_needs_operator_recovery',
            'interrupted_needs_operator_recovery'}
MAX_AGE_S = .35
MAX_SKEW_S = .12


class PassiveCanReader:
    def __init__(self, channel='can0', log_path=None):
        self.channel = channel
        self.log_path = log_path
        self.lock = threading.Lock()
        self.history = deque(maxlen=2000)
        self.joints = {}
        self.gripper = None
        self.commands = {}
        self.quit = threading.Event()
        self.thread = None
        self.error = None

    def ingest(self, can_id, data, stamp):
        if len(data) != 8 or not math.isfinite(stamp):
            return
        with self.lock:
            if 0x2A5 <= can_id <= 0x2A7:
                self.joints[can_id] = (*struct.unpack('>ii', data), stamp)
            elif can_id == 0x2A8:
                self.gripper = {
                    'opening_mm': int.from_bytes(data[:4], 'big', signed=True) / 1000,
                    'effort_nm': int.from_bytes(data[4:6], 'big', signed=True) / 1000,
                    'status_code': data[6], 'timestamp_s': stamp,
                }
            elif 0x155 <= can_id <= 0x157:
                self.commands[hex(can_id)] = {'target_mdeg': list(struct.unpack('>ii', data)),
                                             'timestamp_s': stamp}
            elif can_id == 0x159:
                self.commands['0x159'] = {
                    'target_feedback_mm': int.from_bytes(data[:4], 'big', signed=True) / 1000,
                    'effort_mNm': int.from_bytes(data[4:6], 'big'),
                    'status_code': data[6], 'set_zero': data[7], 'timestamp_s': stamp,
                }
            if len(self.joints) != 3 or self.gripper is None:
                return
            parts = [self.joints[identifier] for identifier in (0x2A5, 0x2A6, 0x2A7)]
            stamps = [part[2] for part in parts]
            if max(stamps) - min(stamps) > .05:
                return
            if self.history and max(stamps) - self.history[-1]['timestamp_s'] < .005:
                return
            values = [value for part in parts for value in part[:2]]
            self.history.append({
                'timestamp_s': max(stamps), 'joint_timestamps_s': stamps,
                'joint_rad': [math.radians(value / 1000) for value in values],
                'gripper': dict(self.gripper),
                'commands_observed': {key: dict(value) for key, value in self.commands.items()},
            })

    def nearest(self, stamp):
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if not self.history:
                raise RuntimeError('尚未收到完整关节和夹爪 CAN 反馈')
            return min(self.history, key=lambda state: abs(state['timestamp_s'] - stamp))

    def start(self):
        import can

        bus = can.Bus(interface='socketcan', channel=self.channel, receive_own_messages=False,
                      can_filters=[{'can_id': identifier, 'can_mask': 0x7FF, 'extended': False}
                                   for identifier in CAN_IDS])

        def receive():
            try:
                with bus, self.log_path.open('x', encoding='utf-8') as stream:
                    while not self.quit.is_set():
                        message = bus.recv(timeout=.1)
                        if message is None or message.is_error_frame or message.is_remote_frame:
                            continue
                        self.ingest(message.arbitration_id, bytes(message.data), message.timestamp)
                        stream.write(json.dumps({
                            'timestamp_s': message.timestamp, 'received_at_s': time.time(),
                            'can_id': hex(message.arbitration_id), 'data': message.data.hex(),
                            'is_rx': message.is_rx,
                        }) + '\n')
            except Exception as error:
                with self.lock:
                    self.error = str(error)

        self.thread = threading.Thread(target=receive, name='passive-can-recorder', daemon=True)
        self.thread.start()

    def close(self):
        self.quit.set()
        if self.thread is not None:
            self.thread.join(timeout=3)


def read_head_color(url, stamp):
    with urlopen(url.rstrip('/') + f'/color.jpg?timestamp_s={stamp:.9f}', timeout=1) as response:
        return {
            'jpeg': response.read(),
            'timestamp_s': float(response.headers['X-Capture-Timestamp']),
            'frame_number': int(response.headers['X-Frame-Number']),
            'device_timestamp_ms': response.headers.get('X-Device-Timestamp-Ms'),
        }


class DualCameraRecorder:
    def __init__(self, directory, feedback, wrist_path, *, head_url='http://127.0.0.1:8766',
                 fps=10, head_reader=read_head_color, action='grasp_bag'):
        task = grasp_task(action)
        if isinstance(fps, bool) or not isinstance(fps, int) or not 1 <= fps <= 30:
            raise ValueError('采集频率必须是 1–30 Hz 的整数')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        for name in ('head', 'wrist'):
            (self.directory / 'images' / name).mkdir(parents=True, exist_ok=True)
        self.stream = (self.directory / 'samples.jsonl').open('x', encoding='utf-8')
        self.feedback = feedback
        self.wrist_path = Path(wrist_path)
        self.head_url = head_url
        self.head_reader = head_reader
        self.count = 0
        self.last_pair = None
        self.last_good_at = time.monotonic()
        self.max_skew = 0.
        self.gaps = []
        self.first_sample_at = None
        self.metadata = {
            'schema_version': 1, 'format': 'dual_rgb_passive_can_v1', 'status': 'recording',
            'task': task['object_kind'] + '_grasp_transfer_release_and_home',
            'action': action, 'object_kind': task['object_kind'], 'started_at_s': time.time(),
            'target_fps': fps, 'max_sensor_age_s': MAX_AGE_S, 'max_pair_skew_s': MAX_SKEW_S,
            'synchronization': 'host_timestamp_nearest_pair_not_hardware_exposure_sync',
            'head_timestamp_source': 'host_frame_arrival_unix_s',
            'wrist_timestamp_source': 'existing_resident_rgbd_host_timestamp_s',
            'state_units': {'joint_rad': 'radians', 'gripper_feedback': 'SDK_mm_not_physical_gap'},
            'action_source': 'raw_observed_CAN_setpoints_saved_separately_not_dense_action_labels',
            'training_ready': False, 'human_review_required': True,
            'physical_release_visually_verified': False, 'commands_sent_by_recorder': False,
            'trajectory_coverage': 'unbound',
            'head_url': head_url, 'wrist_snapshot': str(self.wrist_path),
        }
        self.save_metadata()

    def save_metadata(self):
        write_metadata(self.directory / 'episode.json', {**self.metadata, 'sample_count': self.count,
                       'max_observed_skew_s': self.max_skew, 'capture_gaps': self.gaps,
                       'first_sample_timestamp_s': self.first_sample_at,
                       'last_sample_timestamp_s': self.last_pair[0] if self.last_pair else None})

    def sample_once(self):
        with np.load(self.wrist_path, allow_pickle=False) as frame:
            wrist_stamp = float(frame['timestamp_s'])
            wrist = frame['color'].copy()
        if wrist.dtype != np.uint8 or wrist.ndim != 3 or wrist.shape[2] != 3 or not wrist.size:
            raise ValueError('腕部相机 RGB 格式不正确')
        if not 0 <= time.time() - wrist_stamp <= MAX_AGE_S:
            raise ValueError('腕部图像过期')
        head = self.head_reader(self.head_url, wrist_stamp)
        head_stamp = head['timestamp_s']
        pair = (wrist_stamp, head_stamp)
        if self.last_pair is not None:
            if wrist_stamp < self.last_pair[0] or head_stamp < self.last_pair[1]:
                raise ValueError('相机时间戳倒退')
            if wrist_stamp == self.last_pair[0] or head_stamp == self.last_pair[1]:
                self.note_gap('相机未产生新帧')
                return False
        state = self.feedback.nearest(wrist_stamp)
        stamps = [wrist_stamp, head_stamp, *state['joint_timestamps_s'],
                  state['gripper']['timestamp_s']]
        now = time.time()
        if (not np.isfinite(stamps).all() or min(stamps) <= 0 or
                min(stamps) < now - MAX_AGE_S or max(stamps) > now + .02):
            raise ValueError('相机或 CAN 反馈时间戳过期/无效')
        skew = max(stamps) - min(stamps)
        if skew > MAX_SKEW_S:
            raise ValueError(f'双相机与 CAN 配对偏差过大：{skew:.3f} s')
        head_image = cv2.imdecode(np.frombuffer(head['jpeg'], np.uint8), cv2.IMREAD_COLOR)
        if head_image is None or not head_image.size:
            raise ValueError('头部独立 RGB 图像解码失败')
        success, encoded = cv2.imencode('.jpg', wrist, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            raise OSError('腕部 RGB 编码失败')
        filenames = {name: f'images/{name}/{self.count:06d}.jpg' for name in ('head', 'wrist')}
        (self.directory / filenames['head']).write_bytes(head['jpeg'])
        (self.directory / filenames['wrist']).write_bytes(encoded.tobytes())
        row = {
            'frame_index': self.count, 'timestamp_s': wrist_stamp, 'written_at_s': now,
            'head_timestamp_s': head_stamp, 'wrist_timestamp_s': wrist_stamp,
            'head_frame_number': head['frame_number'],
            'head_device_timestamp_ms': head.get('device_timestamp_ms'),
            'sensor_skew_s': skew, 'images': filenames,
            'image_size_wh': {'head': [head_image.shape[1], head_image.shape[0]],
                              'wrist': [wrist.shape[1], wrist.shape[0]]},
            **state,
        }
        row['timestamp_s'] = wrist_stamp
        row['joint_timestamp_s'] = state['timestamp_s']
        self.stream.write(json.dumps(row, allow_nan=False) + '\n')
        self.stream.flush()
        if self.first_sample_at is None:
            self.first_sample_at = wrist_stamp
        self.count += 1
        self.last_pair = pair
        self.last_good_at = time.monotonic()
        self.max_skew = max(self.max_skew, skew)
        return True

    def note_gap(self, error):
        if self.count and time.monotonic() - self.last_good_at > .5:
            if not self.gaps or self.gaps[-1]['error'] != str(error):
                self.gaps.append({'time_s': time.time(), 'error': str(error)})
                self.gaps = self.gaps[-100:]

    def finish(self, success, reason='', evidence=None):
        self.note_gap('结束前持续未收到有效同步帧')
        self.stream.close()
        valid = (self.count >= self.metadata['target_fps'] and not self.gaps and
                 self.metadata.get('trajectory_coverage') == 'before_submit_through_home')
        if success and not valid:
            reason += '；采集质量/全程覆盖未通过，不能作为完整成功示范'
        self.metadata.update(status='completed' if success and valid else 'incomplete',
                             task_reported_success=bool(success), reason=reason,
                             finished_at_s=time.time(), evidence=evidence or {})
        self.save_metadata()
        return json.loads((self.directory / 'episode.json').read_text())


def read_bound_job(directory, store):
    binding_path = Path(directory) / 'binding.json'
    if not binding_path.exists():
        return None
    binding = json.loads(binding_path.read_text())
    jobs = json.loads((Path(store) / 'jobs.json').read_text()).get('jobs', [])
    job = next((item for item in jobs if item.get('job_id') == binding['job_id']), None)
    if job is not None and job.get('request_id') != binding['request_id']:
        raise ValueError('采集绑定的任务编号与请求编号不一致')
    if job is None:
        raise ValueError('采集绑定的任务已不在任务记录中')
    if job.get('action','grasp_bag') != binding.get('action','grasp_bag'):
        raise ValueError('采集绑定的物品类型与机械臂任务不一致')
    return job


def home_evidence(job, project, feedback):
    if job.get('state') != 'succeeded' or not job.get('run_dir'):
        return None
    directory = Path(job['run_dir']).resolve()
    if directory.parent != (Path(project) / 'results/user_samples').resolve():
        raise ValueError('采集任务目录不属于本项目')
    result = json.loads((directory / 'result.json').read_text())
    if completed_grasp_home(result, job.get('action','grasp_bag')) is None:
        return None
    now = time.time()
    state = feedback.nearest(now)
    stamps = state['joint_timestamps_s']
    joints = state['joint_rad']
    if (len(stamps) != 3 or len(joints) != 6 or
            not all(math.isfinite(value) for value in [*stamps, *joints]) or
            now - min(stamps) > MAX_AGE_S or max(stamps) > now + .02):
        return None
    if max(abs(value) for value in joints) > math.radians(.3):
        return None
    return {'job_id': job['job_id'], 'run_dir': str(directory),
            'result_status': result['status'], 'home_status': 'zero_reached',
            'measured_joint_rad': state['joint_rad'], 'home_verified_at_s': time.time(),
            'physical_release_visually_verified': result.get('physical_release_visually_verified', False)}
