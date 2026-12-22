"""Passive PiPER feedback read for the calibration page. Never transmits on CAN.

Runs on the arm host with the project virtualenv, launched by runner.py:
    python arm_feedback.py --project '/home/user/Eye in hand' --duration 3 --min-samples 30
Prints one JSON object. Same frames/kinematics as capture_piper_placement_point_20261020.REMOTE.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import socket
import struct
import time

import numpy as np
import yaml

JOINT_IDS = tuple(range(0x2a2, 0x2a8))
STATUS_ID = 0x2a1
CTRL_MODES = {0x00: 'standby', 0x01: 'can', 0x02: 'teach', 0x03: 'ethernet', 0x04: 'wifi', 0x07: 'offline_trajectory'}
# Same encoder-quantization window already used by the installed grasp runtime.
STILL_SPAN_DEG = np.array([.100, .100, .100, .400, .100, .400])


def kinematics(root):
    cal_path = root / 'results/eye_in_hand.yaml'; cal_bytes = cal_path.read_bytes(); cal = yaml.safe_load(cal_bytes)
    model_path = root / 'src/eye_in_hand_toolkit/joint_model.py'; model_bytes = model_path.read_bytes()
    tree = ast.parse(model_bytes)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('forward_kinematics', 'model_pose')]
    assert len(functions) == 2, 'joint_model.py layout changed'
    namespace = {'np': np, 'MODEL_KIND': 'piper_dh_zero_offsets_v1'}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(model_path), 'exec'), namespace)
    config_path = root / 'examples/piper_samples/config.json'; config_bytes = config_path.read_bytes()
    tcp = np.asarray(json.loads(config_bytes)['tcp_m'], float); assert tcp.shape == (3,)
    return {'model_pose': namespace['model_pose'], 'cal': cal, 'tcp': tcp,
            'calibration_sha256': hashlib.sha256(cal_bytes).hexdigest(),
            'model_source_sha256': hashlib.sha256(model_bytes).hexdigest(),
            'bottle_config_sha256': hashlib.sha256(config_bytes).hexdigest(), 'calibration_path': str(cal_path)}


def counters():
    stats = Path('/sys/class/net/can0/statistics')
    return {n: int((stats / n).read_text()) for n in ('tx_packets', 'rx_packets', 'tx_errors', 'rx_errors', 'tx_dropped', 'rx_dropped')}


def read(duration, min_samples):
    before = counters(); samples = []; cache = {}; status = None; start = time.monotonic(); next_sample = start
    with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind(('can0',)); bus.settimeout(.05)
        while time.monotonic() - start < duration:
            try: frame = bus.recv(72)
            except socket.timeout: continue
            can_id, length, data = struct.unpack('=IB3x8s', frame[:16]); can_id &= 0x1fffffff; now = time.monotonic()
            if can_id == STATUS_ID and length == 8: status = data
            if can_id in JOINT_IDS and length == 8: cache[can_id] = (now, struct.unpack('>ii', data))
            if now >= next_sample and all(k in cache and now - cache[k][0] < .05 for k in JOINT_IDS):
                pose = [v for k in JOINT_IDS[:3] for v in cache[k][1]]
                joints = [v / 1000. for k in JOINT_IDS[3:] for v in cache[k][1]]
                samples.append({'elapsed_s': now - start, 'joint_deg': joints, 'controller_pose_raw': pose,
                                'feedback_age_s': max(now - cache[k][0] for k in JOINT_IDS)})
                next_sample = now + .05
    after = counters()
    if len(samples) < min_samples: raise SystemExit(json.dumps({'error': '机械臂关节反馈不足（CAN 无新鲜数据）', 'sample_count': len(samples)}, ensure_ascii=False))
    return samples, status, {k: after[k] - before[k] for k in before}, time.monotonic() - start


def main():
    p = argparse.ArgumentParser(); p.add_argument('--project', type=Path, required=True)
    p.add_argument('--duration', type=float, default=3.); p.add_argument('--min-samples', type=int, default=30)
    p.add_argument('--strict', action='store_true', help='capture mode: require still arm and zero CAN tx')
    a = p.parse_args()
    assert .2 <= a.duration <= 5 and 1 <= a.min_samples <= 100
    k = kinematics(a.project.resolve())
    samples, status, delta, elapsed = read(a.duration, a.min_samples)
    joints = np.array([s['joint_deg'] for s in samples]); q = np.median(joints, axis=0); spans = np.ptp(joints, axis=0)
    still = bool(np.all(spans <= STILL_SPAN_DEG + 1e-9))
    quiet = delta['tx_packets'] == 0 and all(delta[n] == 0 for n in ('tx_errors', 'rx_errors', 'tx_dropped', 'rx_dropped'))
    if a.strict:
        if not still: raise SystemExit(json.dumps({'error': '采集期间机械臂在动，请松手静止后重试', 'joint_span_deg': spans.tolist()}, ensure_ascii=False))
        if not quiet: raise SystemExit(json.dumps({'error': '采集期间有其它程序在 CAN 上发送，请停止点动/其它控制后重试', 'counter_delta': delta}, ensure_ascii=False))
    flange = k['model_pose'](q, k['cal']['robot_model'])
    controller = np.median([s['controller_pose_raw'] for s in samples], axis=0)
    mode = status[0] if status else None
    print(json.dumps({'hostname': socket.gethostname(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'sample_count': len(samples), 'duration_s': elapsed, 'samples': samples if a.strict else [],
        'joint_deg': q.tolist(), 'joint_span_deg': spans.tolist(), 'still': still,
        'ctrl_mode': CTRL_MODES.get(mode, None if mode is None else 'unknown_%d' % mode),
        'teach_mode': mode == 0x02, 'arm_status_code': status[1] if status else None,
        'controller_end_pose': {'position_m': (controller[:3] / 1e6).tolist(), 'rpy_deg': (controller[3:] / 1000).tolist(),
                                'source': 'passive CAN feedback 0x2A2..0x2A4; controller flange convention'},
        'T_arm_base_flange': flange.tolist(), 'bottle_tcp_offset_in_flange_m': k['tcp'].tolist(),
        'bottle_tcp_in_arm_base_m': (flange[:3, 3] + flange[:3, :3] @ k['tcp']).tolist(),
        'model': k['cal']['robot_model'], 'calibration_sha256': k['calibration_sha256'],
        'model_source_sha256': k['model_source_sha256'], 'bottle_config_sha256': k['bottle_config_sha256'],
        'calibration_path': k['calibration_path'], 'counter_delta': delta, 'motion_commands_sent': False}, ensure_ascii=False))


if __name__ == '__main__': main()
