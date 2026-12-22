#!/usr/bin/env python3
"""Read-only demonstration sidecar; no robot SDK imports or motion commands."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from eye_in_hand_toolkit.act_dataset import write_metadata
from eye_in_hand_toolkit.grasp_tasks import GRASP_TASKS
from eye_in_hand_toolkit.dual_camera_recording import (
    DualCameraRecorder, PassiveCanReader, TERMINAL, home_evidence, read_bound_job,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--head-url', default='http://127.0.0.1:8766')
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--max-seconds', type=float, default=1800)
    parser.add_argument('--parent-pid', type=int)
    parser.add_argument('--action', choices=tuple(GRASP_TASKS), default='grasp_bag')
    args = parser.parse_args(argv)
    if not 1 <= args.fps <= 30 or not 0 < args.max_seconds <= 7200:
        parser.error('fps 必须在 1–30，max-seconds 必须在 (0, 7200]')
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    recorder = None
    feedback = None
    success, reason, evidence = False, '采集进程被中断', {}
    try:
        with urlopen(args.head_url + '/status', timeout=2) as response:
            status = json.load(response)
        if not status.get('ok') or status.get('color_recording_api_version') != 1:
            raise RuntimeError('头部相机未就绪或缺少独立 RGB 采集接口，请先开启/更新相机服务')
        args.output.mkdir(parents=True, exist_ok=True)
        feedback = PassiveCanReader(log_path=args.output / 'can_frames.jsonl')
        recorder = DualCameraRecorder(args.output, feedback, ROOT / 'runtime/grasp/latest_rgbd.npz',
                                      head_url=args.head_url, fps=args.fps, action=args.action)
        recorder.metadata['head_camera'] = status['metadata']
        metadata_path = ROOT / 'runtime/grasp/camera.json'
        if metadata_path.exists():
            recorder.metadata['wrist_camera'] = json.loads(metadata_path.read_text())
        feedback.start()
        started = time.monotonic()
        last_phase = None
        last_saved = started
        next_sample_at = started
        terminal_seen_at = None
        with (args.output / 'phase_events.jsonl').open('x') as phases:
            while not stop.is_set():
                try:
                    recorder.sample_once()
                except Exception as error:
                    recorder.note_gap(error)
                    if recorder.count == 0 and time.monotonic() - started > 8:
                        raise RuntimeError(f'同步采集预检失败：{error}') from error
                if recorder.count and not (args.output / 'ready.json').exists():
                    write_metadata(args.output / 'ready.json', {'ready': True, 'sample_count': recorder.count})
                    print('DUAL_CAMERA_RECORDING_READY', flush=True)
                if args.parent_pid is not None and os.getppid() != args.parent_pid:
                    reason = '调用方已退出；只结束采集，不改变机械臂状态'
                    break
                control = args.output / 'stop.json'
                if control.exists():
                    request = json.loads(control.read_text())
                    reason = request.get('reason') or '调用方结束采集'
                    break
                job = read_bound_job(args.output, ROOT / 'results/scheduler_runner_as2w')
                if job is not None:
                    if job.get('action','grasp_bag') != args.action:
                        raise ValueError('采集任务类型不匹配，不会把瓶子和袋子数据混用')
                    binding = json.loads((args.output / 'binding.json').read_text())
                    recorder.metadata['trajectory_coverage'] = binding['trajectory_coverage']
                    recorder.metadata['binding'] = binding
                    recorder.metadata['job_id'] = job['job_id']
                    recorder.metadata['run_dir'] = job.get('run_dir')
                    phase = (job.get('state'), job.get('phase'))
                    if phase != last_phase:
                        phases.write(json.dumps({'timestamp_s': time.time(), 'state': phase[0],
                                                 'phase': phase[1]}) + '\n')
                        phases.flush()
                        last_phase = phase
                    if job.get('state') in TERMINAL:
                        evidence = home_evidence(job, ROOT, feedback) or {}
                        success = bool(evidence)
                        if terminal_seen_at is None:
                            terminal_seen_at = time.monotonic()
                        if success or job.get('state') != 'succeeded' or time.monotonic() - terminal_seen_at > 2:
                            reason = '本单完成且实测六轴已回零' if success else '任务终止但未确认正常回零'
                            break
                now = time.monotonic()
                if now - last_saved > 1:
                    recorder.save_metadata()
                    last_saved = now
                if now - started > args.max_seconds:
                    reason = '采集达到时长上限；未向机械臂发送任何停止或运动指令'
                    break
                next_sample_at = max(next_sample_at + 1 / args.fps, now)
                stop.wait(max(0, next_sample_at - time.monotonic()))
    except Exception as error:
        reason = str(error)
        print(f'RECORDING_ERROR: {error}', flush=True)
    finally:
        if feedback is not None:
            feedback.close()
        if recorder is not None:
            metadata = recorder.finish(success, reason, evidence)
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            metadata = {'status': 'incomplete', 'reason': reason, 'sample_count': 0,
                        'commands_sent_by_recorder': False, 'training_ready': False,
                        'action': args.action}
            write_metadata(args.output / 'episode.json', metadata)
        print(json.dumps(metadata, ensure_ascii=False), flush=True)
    return 0 if metadata.get('status') == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
