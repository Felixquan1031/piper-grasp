#!/usr/bin/env python3
"""Single supervised Go2 bottle run, launched on the GPU workstation.
Start at zero with a confirmed empty gripper. The observation stage moves only
the six joints. Gripper preparation begins at view 1. Split runs use --stage observe
and then --stage grasp from the current view. Both require a stable platform,
clear workspace and cable sweep, one bottle and a local emergency-stop operator.
No motor API, native fallback, automatic retry or recovery is provided here.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading

# Fresh runs only. Speeds are integer percentages on the PiPER controller.
OBSERVE_SPEED_PERCENT = 7
PICK_SPEED_PERCENT = 15
LOOK_LIFT_SPEED_PERCENT = 13


def command(sock, stage):
    args = ['.venv/bin/python', '-Bu', 'examples/piper_samples/bottle_pick.py',
            '--high-table', '--grasp-generator', 'graspgenx', '--motion-planner', 'curobo',
            '--high-table-gpu-socket', str(sock), '--planning-timeout', '120', '--no-view']
    if stage == 'observe':
        args += ['--stage', 'observe', '--auto-observe', '--arm-only-view',
                 '--speed', str(OBSERVE_SPEED_PERCENT)]
    elif stage == 'grasp':
        speed = str(PICK_SPEED_PERCENT)
        args += ['--stage', 'grasp', '--speed', speed, '--high-table-return-speed', speed,
                 '--high-table-look-lift-speed', str(LOOK_LIFT_SPEED_PERCENT),
                 '--prepare-empty-gripper']
    else:
        raise ValueError(stage)
    return args + ['--execute']


def completed(run, phase):
    if run is None or (run/'STOP').exists() or (run/'ERROR.json').exists():
        return False
    task = json.loads((run/'task.json').read_text())
    if task['status'] != 'completed' or task['attempt'] != run.name or task['stage'] != phase:
        return False
    if phase == 'view_ready':
        return (run/'view_arrival.json').is_file() and (run/'view1.npz').is_file()
    result = json.loads((run/'result.json').read_text())
    return (result['status'] == 'bottle_held_at_transition' and
            result['automatic_home'] is False and result['automatic_release'] is False)


def run_step(sock, log, stage):
    phase = 'view_ready' if stage == 'observe' else 'held_at_view_1'
    run = None
    with log.open('x') as stream:
        with subprocess.Popen(command(sock, stage), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors='replace') as child:
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                print(line, end='', flush=True)
                if line.startswith('GBAG3_EVENT '):
                    ev = json.loads(line.split(' ', 1)[1])
                    if ev.get('event') == 'run_directory':
                        run = Path(ev['path'])
            rc = child.wait()
    if rc or not completed(run, phase):
        raise SystemExit(f'项目退出，结束本轮，不重试。日志 {log}')
    return run


def robot(sock, stage):
    os.chdir(Path.home()/'Eye in hand')
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1')
    logs = Path.home()/'eye-deploy/reports'
    logs.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='bottle-once-', dir=logs))
    print('单次运行日志', out, flush=True)
    if stage != 'grasp':
        run_step(sock, out/'observe.log', 'observe')
        if stage == 'observe':
            print('已到 1 号位，本次只观察。', flush=True)
            return
    grasp = run_step(sock, out/'grasp.log', 'grasp')
    status = json.loads((grasp/'result.json').read_text()).get('gripper_state')
    message = ('已回到 1 号位，物品是否仍在夹爪中待确认' if status in ('uncertain','fault')
               else '项目已确认回到 1 号位持瓶')
    print(message, grasp, flush=True)


def workstation(stage):
    root = Path(__file__).resolve().parents[1]
    channel = subprocess.Popen(['scripts/go2_gpu_session.sh'], cwd=root, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        for line in channel.stdout:
            print(line, end='', flush=True)
            match = re.fullmatch(r'Jetson GPU 通道 (/tmp/go2-plan\.[a-zA-Z0-9]{8}/plan\.sock)', line.strip())
            if match:
                break
        else:
            raise SystemExit('未建立 GPU 通道，未启动项目')
        def relay():
            for line in channel.stdout:
                print(line, end='', flush=True)
        threading.Thread(target=relay, daemon=True).start()
        ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'go2arm',
               'python3', '-Bu', '-', '--execute', '--worker', match[1], '--stage', stage]
        return subprocess.run(ssh, input=Path(__file__).read_bytes()).returncode
    finally:
        if channel.poll() is None:
            channel.terminate()
        channel.wait()


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('observe', 'grasp', 'all'), default='all',
                        help='observe 只到 1 号位，grasp 从本次 1 号位抓取，默认 all 连续执行两段')
    parser.add_argument('--execute', action='store_true', help='确认空爪和运动范围净空并实机执行，只有抓取阶段才控制夹爪')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.execute:
        print('仅显示流程，未连接设备。现场就绪后使用 --execute')
        if args.stage != 'grasp':
            print(f'{OBSERVE_SPEED_PERCENT}% 从零位到 1 号位，仅移动六轴，不读写夹爪')
        if args.stage != 'observe':
            print(f'从 1 号位按需张爪，{LOOK_LIFT_SPEED_PERCENT}% 前往补拍位，'
                  f'{PICK_SPEED_PERCENT}% 接近瓶子，夹持后以 {LOOK_LIFT_SPEED_PERCENT}% 抬升 40 mm，'
                  f'{PICK_SPEED_PERCENT}% 持瓶返回 1 号位')
    elif args.worker:
        robot(args.worker, args.stage)
    else:
        print('已选择实机执行，请确保夹爪为空且周围净空。仅抓取阶段会控制夹爪。', flush=True)
        sys.exit(workstation(args.stage))
