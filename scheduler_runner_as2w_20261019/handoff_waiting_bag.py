#!/usr/bin/env python3
"""Run/resume a deferred bag grasp, then plan and hand off AS2W placement.

Normal mode starts the bag-grasp job when the arm runner is idle. It then waits
for the placement confirmation boundary after grasp and lift. If a
matching deferred bag job is already active, it resumes monitoring it instead
of starting a duplicate. Dual RGB/CAN collection starts before submission and
ends after this job returns home. --pose-only and --record-check never move it.
"""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import ssl
import subprocess
import sys
import time
import uuid

import aiohttp

from dual_camera_capture import DualCameraCapture


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from eye_in_hand_toolkit.planning_limits import require_planned_j5
from eye_in_hand_toolkit.grasp_tasks import completed_grasp_home, grasp_task, waiting_for_placement

HERE = Path(__file__).resolve().parent
STORE = ROOT / 'results' / 'scheduler_runner_as2w'
RUNNER_SCRIPT = HERE / 'reposition_runner.py'
DOG = 'unitree@192.0.2.30'
POSE_MAX_AGE_S = .8
FIT_MAX_AGE_S = 2.0


REMOTE_POSE_READER = r'''import asyncio, inspect, json, math, ssl, sys, time
from pathlib import Path

root = Path('/home/unitree/as2w_ws_telemetry')
sys.path.insert(0, str(root / 'vendor'))
import websockets

config = json.loads((root / 'agent_config.json').read_text())
# This client runs on AS2W itself over its loopback interface, inside the
# caller's authenticated SSH session. The AS2W wall clock is currently 1970,
# so its own TLS certificate fails local date validation.
ctx = ssl._create_unverified_context()
expected_cert = ssl.PEM_cert_to_DER_cert(Path(config['certificate']).read_text())
signature = inspect.signature(websockets.connect)
header_key = 'additional_headers' if 'additional_headers' in signature.parameters else 'extra_headers'
kwargs = {header_key: {'Authorization': 'Bearer ' + config['token']}, 'ssl': ctx,
          'open_timeout': 6, 'ping_interval': 5, 'ping_timeout': 5, 'max_size': 32768}

def finite(value):
    return type(value) in (int, float) and math.isfinite(value)

async def main():
    url = 'wss://127.0.0.1:%d/telemetry' % int(config['port'])
    async with websockets.connect(url, **kwargs) as ws:
        tls = ws.transport.get_extra_info('ssl_object')
        peer_cert = tls.getpeercert(binary_form=True) if tls else None
        if peer_cert != expected_cert:
            raise RuntimeError('AS2W 本机遥测 TLS 证书与配置不匹配')
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
            except asyncio.TimeoutError:
                continue
            try:
                state = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if state.get('type') != 'state' or state.get('device_id') != 'as2w':
                continue
            loc = state.get('localization') or {}
            pos = loc.get('position_m') or {}
            quat = loc.get('orientation_xyzw') or {}
            age, fit_age = loc.get('pose_age_s'), loc.get('fit_age_s')
            if (state.get('localization_valid') is not True or
                    loc.get('frame_id') != 'as2w_map' or loc.get('child_frame_id') != 'as2w_base_link' or
                    not finite(age) or age < 0 or age > .8 or
                    not finite(fit_age) or fit_age < 0 or fit_age > 2.0 or
                    not all(finite(pos.get(k)) for k in ('x', 'y', 'z')) or
                    not all(finite(quat.get(k)) for k in ('x', 'y', 'z', 'w')) or
                    not all(isinstance(state.get(k), str) and state[k]
                            for k in ('boot_id', 'agent_instance_id'))):
                continue
            qx, qy, qz, qw = (float(quat[k]) for k in ('x', 'y', 'z', 'w'))
            norm = math.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
            if norm < 1e-8:
                continue
            qx, qy, qz, qw = qx/norm, qy/norm, qz/norm, qw/norm
            yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
            report = {
                'pose': {'device_id': 'as2w', 'frame_id': 'as2w_map',
                         'boot_id': state['boot_id'], 'agent_instance_id': state['agent_instance_id'],
                         'x': float(pos['x']), 'y': float(pos['y']), 'yaw_rad': yaw},
                'pose_age_s': float(age), 'fit_age_s': float(fit_age),
                'calibration_confirmed': loc.get('calibration_confirmed') is True,
                'tracking_mode': loc.get('tracking_mode')}
            print('AS2W_POSE_JSON=' + json.dumps(report, allow_nan=False, separators=(',', ':')), flush=True)
            return 0
    print('AS2W_POSE_ERROR=no fresh valid as2w_map pose within 8 seconds', flush=True)
    return 2

try:
    raise SystemExit(asyncio.run(main()))
except Exception as exc:
    print('AS2W_POSE_ERROR=%s: %s' % (type(exc).__name__, str(exc)), flush=True)
    raise SystemExit(2)
'''


def read_live_pose():
    if not sys.stdin.isatty():
        raise RuntimeError('请在交互式终端运行，以便 SSH 在需要时提示狗端登录密码')
    remote = "python3 -c 'exec(bytes.fromhex(\"%s\").decode())'" % REMOTE_POSE_READER.encode().hex()
    command = [
        'ssh', '-o', 'ConnectTimeout=8', '-o', 'ServerAliveInterval=4',
        '-o', 'ServerAliveCountMax=2', '-o', 'PreferredAuthentications=publickey,password',
        DOG, remote,
    ]
    try:
        result = subprocess.run(command, stdin=None, stdout=subprocess.PIPE, stderr=None,
                                text=True, timeout=25, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('读取狗端实时位姿超时') from exc
    marker = 'AS2W_POSE_JSON='
    line = next((line for line in result.stdout.splitlines() if line.startswith(marker)), None)
    error = next((line for line in result.stdout.splitlines() if line.startswith('AS2W_POSE_ERROR=')), None)
    if error:
        raise RuntimeError(error.split('=', 1)[1])
    if result.returncode != 0 or line is None:
        raise RuntimeError('未能从狗端实时遥测读取位姿；请检查 SSH、8890 遥测服务和认证')
    report = json.loads(line[len(marker):])
    pose = report.get('pose')
    required = {'device_id', 'frame_id', 'boot_id', 'agent_instance_id', 'x', 'y', 'yaw_rad'}
    if (not isinstance(pose, dict) or set(pose) != required or
            pose['device_id'] != 'as2w' or pose['frame_id'] != 'as2w_map' or
            not all(type(pose[k]) in (int, float) and math.isfinite(pose[k])
                    for k in ('x', 'y', 'yaw_rad')) or
            not all(isinstance(pose[k], str) and pose[k]
                    for k in ('boot_id', 'agent_instance_id')) or
            report.get('pose_age_s', math.inf) > POSE_MAX_AGE_S or
            report.get('fit_age_s', math.inf) > FIT_MAX_AGE_S):
        raise RuntimeError('狗端位姿格式或新鲜度不符合放置规划要求')
    return report


def journal_job(job_id):
    path = STORE / 'jobs.json'
    if not path.is_file():
        raise RuntimeError('机械臂任务记录不存在：' + str(path))
    jobs = json.loads(path.read_text(encoding='utf-8')).get('jobs', [])
    return next((job for job in jobs if job.get('job_id') == job_id), None)


def resumable_bag_job(job, action='grasp_bag'):
    return bool(job and job.get('action') == action and
                job.get('state') in ('queued', 'running') and
                job.get('cancel_requested') is not True and
                job.get('recipient_released') is not True and
                isinstance(job.get('deferred_placement'), dict))


def runner_credentials():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            argv = [x.decode(errors='replace') for x in (proc / 'cmdline').read_bytes().split(b'\0') if x]
            if not any(Path(arg).resolve() == RUNNER_SCRIPT for arg in argv if arg.endswith('.py')):
                continue
            env_items = (proc / 'environ').read_bytes().split(b'\0')
            env = {item.split(b'=', 1)[0].decode(): item.split(b'=', 1)[1].decode(errors='strict')
                   for item in env_items if b'=' in item}
            token = env.get('PIPER_RUNNER_TOKEN')
            if not token:
                continue
            cert = None
            for i, arg in enumerate(argv[:-1]):
                if arg == '--cert':
                    cert = Path(argv[i+1])
                    break
            if cert is None or not cert.is_file():
                raise RuntimeError('机械臂服务 TLS 证书无法读取')
            return token, cert
        except (PermissionError, OSError, UnicodeDecodeError):
            continue
    raise RuntimeError('找不到正在运行且可认证的机械臂 AS2W 放置服务')


def check_pose_matches_job(pose, deferred):
    if deferred.get('recipient_device_id') != 'as2w':
        raise RuntimeError('等待任务的接收设备不是 AS2W')
    if deferred.get('boot_id') != pose['boot_id']:
        raise RuntimeError('狗端 boot_id 与等待任务不一致；该任务不是当前狗会话')
    if deferred.get('agent_instance_id') != pose['agent_instance_id']:
        raise RuntimeError('狗端 agent_instance_id 与等待任务不一致；该任务不是当前遥测会话')


def tls_context(cert):
    context = ssl.create_default_context(cafile=str(cert))
    context.check_hostname = False
    return context


async def receive_type(ws, wanted, timeout=8, alternatives=()):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError('等待机械臂服务响应超时：' + wanted)
        message = await asyncio.wait_for(ws.receive_json(), timeout=remaining)
        if message.get('type') == 'error':
            detail = message.get('error') or {}
            raise RuntimeError('%s: %s' % (detail.get('code', 'RUNNER_ERROR'), detail.get('message', '未知错误')))
        if message.get('type') == wanted or message.get('type') in alternatives:
            return message


async def open_runner_ws(session, url, token, context):
    ws = await session.ws_connect(url, headers={'Authorization': 'Bearer ' + token},
                                  ssl=context, heartbeat=10, timeout=8, max_msg_size=65536)
    await ws.send_json({'version': 1, 'type': 'hello', 'request_id': str(uuid.uuid4())})
    ack = await receive_type(ws, 'hello_ack')
    return ws, ack


async def start_or_resume_grasp(report, token, cert, recording=None, action='grasp_bag'):
    """Submit a grasp, or reattach only to a matching active deferred task."""
    label = grasp_task(action)['label']
    context = tls_context(cert)
    timeout = aiohttp.ClientTimeout(total=None, connect=10, sock_connect=10)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        ws, hello = await open_runner_ws(
            session, 'wss://127.0.0.1:8765/ws/pregrasp', token, context)
        try:
            if hello.get('supports_deferred_placement') is not True:
                raise RuntimeError('机械臂服务不支持抓取后放置交接')
            if hello.get('supports_dog_reposition') is not True:
                raise RuntimeError('机械臂服务未开放 AS2W 放置规划')
            health = hello.get('health') or {}
            active_id = health.get('active_job_id')
            pose = report['pose']

            if active_id:
                job = journal_job(active_id)
                if not resumable_bag_job(job, action):
                    raise RuntimeError('机械臂服务正忙于其他任务或没有可恢复的' + label + '任务；active_job_id=' + str(active_id))
                check_pose_matches_job(pose, job['deferred_placement'])
                request_id = job['request_id']
                print('发现已运行的' + label + '任务，继续等待，不会重复启动。job_id=' + active_id, flush=True)
            else:
                if health.get('ready') is not True:
                    raise RuntimeError('机械臂服务未通过空闲/硬件预检：' + json.dumps(health, ensure_ascii=False))
                profile_id = hello.get('calibrated_placement_profile_id')
                if not isinstance(profile_id, str) or not profile_id:
                    raise RuntimeError('机械臂服务没有提供有效的放置标定版本')
                request_id = str(uuid.uuid4())
                deferred = {
                    'ticket_id': str(uuid.uuid4()),
                    'recipient_device_id': 'as2w',
                    'profile_id': profile_id,
                    'boot_id': pose['boot_id'],
                    'agent_instance_id': pose['agent_instance_id'],
                }
                if recording is not None:
                    recording.ensure_running()
                await ws.send_json({
                    'version': 1, 'type': 'run', 'request_id': request_id,
                    'action': action,
                    'params': {
                        'headless': True, 'speed_percent': 18,
                        'planning_timeout_s': 120,
                        'deferred_placement': deferred,
                    },
                })
                accepted = await receive_type(ws, 'accepted', timeout=20)
                if accepted.get('request_id') != request_id or not accepted.get('job_id'):
                    raise RuntimeError('机械臂服务没有确认本次' + label + '任务')
                job = {
                    'job_id': accepted['job_id'], 'request_id': request_id,
                    'action': action, 'deferred_placement': deferred,
                }
                print('已启动' + label + '任务；抓取参数：速度 18%，规划超时 120 秒。job_id=' +
                      accepted['job_id'], flush=True)

            if recording is not None:
                recording.bind(job, resumed=bool(active_id))
            last_progress = None
            while True:
                await ws.send_json({'version': 1, 'type': 'status', 'request_id': request_id})
                status = await receive_type(ws, 'status', timeout=20)
                if status.get('job_id') != job['job_id'] or status.get('action') != action:
                    raise RuntimeError('机械臂状态回执与本次' + label + '任务不一致')
                if action == 'grasp_bottle' and status.get('state') == 'holding_at_transition':
                    return status
                if waiting_for_placement(status):
                    print('机械臂已到放置确认边界，开始核对接收狗位姿。', flush=True)
                    return status
                if status.get('state') in ('failed', 'succeeded', 'cancelled_needs_operator_recovery',
                                           'interrupted_needs_operator_recovery'):
                    detail = status.get('error') or {}
                    raise RuntimeError('%s任务未到达等待交接点：state=%s, phase=%s, %s' %
                                       (label, status.get('state'), status.get('phase'),
                                        detail.get('message') or json.dumps(detail, ensure_ascii=False)))
                progress = (status.get('state'), status.get('phase'))
                if progress != last_progress:
                    print('%s任务状态：%s / %s' % (label, progress[0], progress[1]), flush=True)
                    last_progress = progress
                await asyncio.sleep(1.5)
        finally:
            await ws.close()


async def run_handoff(job, report, token, cert):
    action = job.get('action','grasp_bag')
    task = grasp_task(action)
    pose = report['pose']
    deferred = job['deferred_placement']
    check_pose_matches_job(pose, deferred)
    context = tls_context(cert)
    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        pre_ws, pre_hello = await open_runner_ws(
            session, 'wss://127.0.0.1:8765/ws/pregrasp', token, context)
        try:
            if pre_hello.get('supports_deferred_placement') is not True:
                raise RuntimeError('机械臂服务不支持抓取后放置交接')
            await pre_ws.send_json({'version': 1, 'type': 'status', 'request_id': job['request_id']})
            status = await receive_type(pre_ws, 'status')
            if (status.get('job_id') != job['job_id'] or status.get('action') != action or
                    not waiting_for_placement(status)):
                raise RuntimeError('机械臂任务已离开放置确认边界；没有提交放置目标')
            live_deferred = status.get('deferred_placement') or {}
            if any(live_deferred.get(k) != deferred.get(k) for k in
                   ('ticket_id', 'recipient_device_id', 'profile_id', 'boot_id', 'agent_instance_id')):
                raise RuntimeError('本地任务记录与机械臂服务中的接收订单不一致')

            plan_ws, plan_hello = await open_runner_ws(
                session, 'wss://127.0.0.1:8765/ws/placement-replan', token, context)
            try:
                if plan_hello.get('supports_dog_reposition') is not True:
                    raise RuntimeError('机械臂服务未开放狗位姿放置规划')
                await plan_ws.send_json({
                    'version': 1, 'type': 'plan_placement', 'request_id': job['request_id'],
                    'ticket_id': deferred['ticket_id'], 'action': action,
                    'profile_id': deferred['profile_id'], 'pose': pose, 'attempt': 0,
                    'right_step_proof': None,
                })
                reply = await receive_type(plan_ws, 'placement_plan_ready', timeout=125,
                                           alternatives=('dog_shift_request',))
            finally:
                await plan_ws.close()
            if reply.get('type') == 'dog_shift_request':
                raise RuntimeError('当前位置无法规划释放点，规划器要求狗侧移；本命令不会移动狗，未交接')

            plan = reply.get('plan') or {}
            placement = plan.get('payload')
            if (not isinstance(placement, dict) or placement.get('object_kind') != task['object_kind'] or
                    placement.get('profile_id') != deferred['profile_id']):
                raise RuntimeError('规划返回的放置目标不属于当前' + task['label'] + '订单')
            target = placement.get('release_joint_deg')
            if (not isinstance(target, list) or len(target) != 6 or
                    not all(type(q) in (int, float) and math.isfinite(q) for q in target)):
                raise RuntimeError('规划结果缺少有效的六轴释放关节')
            require_planned_j5([target],'本单放置释放目标')
            if 'basket_entry_exit' in placement:
                require_planned_j5(placement['basket_entry_exit']['joint_path_deg'],'本单篮筐进出轨迹')
            planned_pose = placement.get('robot_pose') or {}
            if any(planned_pose.get(k) != pose.get(k) for k in
                   ('device_id', 'frame_id', 'boot_id', 'agent_instance_id', 'x', 'y', 'yaw_rad')):
                raise RuntimeError('规划目标与刚读取的狗位姿不一致；未提交')

            print('狗地图位姿：x=%.3f m, y=%.3f m, yaw=%.3f°；pose_age=%.3f s, fit_age=%.3f s' %
                  (pose['x'], pose['y'], math.degrees(pose['yaw_rad']),
                   report['pose_age_s'], report['fit_age_s']), flush=True)
            print('狗定位标定已确认：' + ('是' if report['calibration_confirmed'] else '否') +
                  '；模式=' + str(report.get('tracking_mode')), flush=True)
            print('规划释放关节（°）：' + json.dumps([round(float(q), 3) for q in target]), flush=True)
            print('规划完成，正在把放置目标交给等待中的' + task['label'] +
                  '任务，接下来执行转运、释放、原路返回路径1并回零。',
                  flush=True)
            await pre_ws.send_json({
                'version': 1, 'type': 'recipient_ready', 'request_id': job['request_id'],
                'ticket_id': deferred['ticket_id'], 'placement': placement,
            })
            ack = await receive_type(pre_ws, 'recipient_ready_ack', timeout=15)
            if ack.get('job_id') != job['job_id'] or ack.get('request_id') != job['request_id']:
                raise RuntimeError('机械臂交接回执与当前抓取任务不一致')
            print('已交接给等待任务。job_id=' + job['job_id'], flush=True)
        finally:
            await pre_ws.close()


async def wait_for_home(job, timeout=1800):
    deadline = asyncio.get_running_loop().time() + timeout
    last_progress = None
    while asyncio.get_running_loop().time() < deadline:
        current = journal_job(job['job_id'])
        if current is None or current.get('request_id') != job['request_id']:
            raise RuntimeError('等待回零时本单任务记录缺失或请求编号不一致')
        progress = (current.get('state'), current.get('phase'))
        if progress != last_progress:
            print('继续采集，等待放置及回零：%s / %s' % progress, flush=True)
            last_progress = progress
        if current.get('state') == 'succeeded':
            directory = Path(current.get('run_dir') or '').resolve()
            if directory.parent != (ROOT / 'results/user_samples').resolve():
                raise RuntimeError('回零结果目录不属于本项目的本次运行')
            result = json.loads((directory / 'result.json').read_text())
            if completed_grasp_home(result, job.get('action','grasp_bag')) is None:
                raise RuntimeError('任务已结束，但结果没有确认正常回零；采集标记为不完整')
            print('本次放置完成，回零结果已确认；正在收尾双相机采集。', flush=True)
            return
        if current.get('state') in ('failed', 'cancelled_needs_operator_recovery',
                                    'interrupted_needs_operator_recovery'):
            raise RuntimeError('任务异常结束，采集将保存为不完整：' + str(current.get('state')))
        await asyncio.sleep(1)
    raise RuntimeError('等待回零超时；仅结束采集，不停止或移动机械臂，请检查原任务状态')


def main(argv=None, *, action='grasp_bag'):
    task = grasp_task(action)
    parser = argparse.ArgumentParser(description=task['label'] + '、AS2W 放置、原路返回与回零，全程双相机采集')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--pose-only', action='store_true',
                        help='只读取并显示狗的有效新鲜位姿，不访问机械臂服务或继续抓取')
    modes.add_argument('--record-check', action='store_true',
                       help='只录制两秒双相机和被动 CAN 反馈，测试采集，不读取狗位姿或启动机械臂')
    args = parser.parse_args(argv)

    if args.record_check:
        recording = DualCameraCapture(action=action)
        try:
            recording.start()
            time.sleep(2)
        finally:
            metadata = recording.finish('只读采集自检结束；没有提交机械臂任务或验证抓取成功')
        print('只读采集自检：%d 对图像，目录：%s' %
              (metadata.get('sample_count', 0), recording.directory), flush=True)
        return 0 if metadata.get('sample_count', 0) >= 10 and not metadata.get('capture_gaps') else 2
    report = read_live_pose()
    if args.pose_only:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    token, cert = runner_credentials()
    recording = DualCameraCapture(action=action)
    normal = False
    try:
        recording.start()
        job = asyncio.run(start_or_resume_grasp(report, token, cert, recording=recording, action=action))
        if action == 'grasp_bottle' and job.get('state') == 'holding_at_transition':
            print('抓瓶已在过渡位停稳，保持夹持。采集在此结束。', flush=True)
            return 0
        fresh_report = read_live_pose()
        check_pose_matches_job(fresh_report['pose'], job['deferred_placement'])
        asyncio.run(run_handoff(job, fresh_report, token, cert))
        asyncio.run(wait_for_home(job))
        normal = True
    finally:
        metadata = recording.finish('调用方退出；采集保存为不完整，不改变机械臂状态', normal=normal)
        if metadata:
            print('双相机采集：%s，%d 对图像；%s' %
                  (metadata.get('status'), metadata.get('sample_count', 0), recording.directory), flush=True)
    if metadata.get('status') != 'completed':
        print('本单执行完毕，但采集不是完整成功示范：' + metadata.get('reason', '未知原因'), file=sys.stderr)
        return 2
    return 0


def cli(argv=None, *, action='grasp_bag'):
    try:
        return main(argv, action=action)
    except (RuntimeError, ValueError, OSError, json.JSONDecodeError, TimeoutError) as exc:
        print('未完成交接或采集：' + str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('已结束本次采集；不会自动停止、取消或回零机械臂，请检查原任务状态。', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(cli())
