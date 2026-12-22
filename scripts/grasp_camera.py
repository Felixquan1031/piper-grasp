"""Read an existing RGB-D feed, or own the camera when no live feed exists."""
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np

from grasp_ipc import ROOT, RUNTIME, write_json
from grasp_engine import PROFILE
from eye_in_hand_toolkit.hardware import OrbbecCamera
import guarded_can_approach as guard

LEGACY = ROOT / 'results/bottle_observation_20260911'
PROJECT_CAMERA_PREVIEW = str(ROOT / 'scripts/camera_live_view.sh')


def _process_command(process):
    try:
        raw=(process/'cmdline').read_bytes().replace(b'\0',b' ').strip()
        command=raw.decode(errors='replace')
    except OSError:
        command=''
    if command:return command
    try:return (process/'comm').read_text(errors='replace').strip()
    except OSError:return 'unknown'


def _process_parent(process):
    try:
        for line in (process/'status').read_text(errors='replace').splitlines():
            if line.startswith('PPid:'):return int(line.split()[1])
    except (OSError,ValueError,IndexError):
        pass
    return 0


def _process_table(proc_root=Path('/proc')):
    table={}
    for process in proc_root.glob('[0-9]*'):
        try:pid=int(process.name)
        except ValueError:continue
        table[pid]={'pid':pid,'ppid':_process_parent(process),
                    'command':_process_command(process)}
    return table


def usb_device_holders(proc_root=Path('/proc')):
    """Return processes with open USB device nodes, without shelling out."""
    holders=[]
    for process in proc_root.glob('[0-9]*'):
        try:pid=int(process.name)
        except ValueError:continue
        if proc_root==Path('/proc') and pid==os.getpid():continue
        devices=set()
        try:
            for fd in (process/'fd').iterdir():
                try:target=os.readlink(fd)
                except OSError:continue
                if target.startswith('/dev/bus/usb/'):devices.add(target)
        except OSError:
            continue
        if not devices:continue
        command=_process_command(process)
        holders.append({'pid':pid,'command':command,'devices':sorted(devices)})
    return sorted(holders,key=lambda item:item['pid'])


def project_preview_takeover_plan(holders=None,proc_root=Path('/proc')):
    """Identify only USB owners descended from this project's preview script."""
    holders=usb_device_holders(proc_root) if holders is None else holders
    table=_process_table(proc_root)
    matches=[];roots=set();devices=set()
    for holder in holders:
        pid=holder['pid'];chain=[];seen=set();root=None
        while pid and pid not in seen and pid in table:
            seen.add(pid);row=table[pid];chain.append(row)
            if PROJECT_CAMERA_PREVIEW in row['command']:
                root=pid;break
            pid=row['ppid']
        if root is None:continue
        matches.append(holder);roots.add(root);devices.update(holder['devices'])
    if not matches:return None
    descendants=[]
    for row in table.values():
        pid=row['pid'];seen=set()
        while pid and pid not in seen and pid in table:
            if pid in roots:
                descendants.append(row);break
            seen.add(pid);pid=table[pid]['ppid']
    return {'preview_pids':sorted(roots),
            'usb_owner_pids':sorted(item['pid'] for item in matches),
            'usb_devices':sorted(devices),
            'rqt_pids':sorted(row['pid'] for row in descendants
                              if 'rqt_image_view' in row['command']),
            'policy':'only this project camera_live_view.sh and its USB-owning descendants'}


def release_project_camera_preview(proc_root=Path('/proc'),send_signal=os.kill,
                                   timeout_s=5.0):
    """Stop our optional ROS preview so the task can own the RGB-D camera.

    Other ROS graphs, viewers, and arbitrary processes are never terminated.
    If the USB owner is not descended from camera_live_view.sh, the caller will
    retain the normal actionable busy error instead.
    """
    plan=project_preview_takeover_plan(proc_root=proc_root)
    if plan is None:return None
    if proc_root==Path('/proc'):
        write_json(RUNTIME / 'camera_takeover.request',{
            'time':time.time(),'requester_pid':os.getpid(),
            'reason':'RGB-D task requires direct Orbbec ownership'})
    signalled=[]
    # End the foreground viewer first so the shell can run its EXIT/TERM trap,
    # which gracefully terminates the ros2 launch child and camera container.
    for pid in [*plan['rqt_pids'],*plan['preview_pids']]:
        try:
            send_signal(pid,signal.SIGTERM);signalled.append(pid)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            raise RuntimeError(f'无权释放本项目 ROS 相机预览 PID {pid}') from error
    target_devices=set(plan['usb_devices'])
    deadline=time.monotonic()+timeout_s
    remaining=[]
    while True:
        remaining=[item for item in usb_device_holders(proc_root)
                   if target_devices.intersection(item['devices'])]
        if not remaining:break
        if time.monotonic()>=deadline:break
        time.sleep(.05)
    # The shell trap is the normal path.  If its ROS child did not exit, stop
    # only the exact USB-owning descendants already proven by the plan.
    if remaining:
        allowed=set(plan['usb_owner_pids'])
        for item in remaining:
            if item['pid'] not in allowed:continue
            try:
                send_signal(item['pid'],signal.SIGTERM);signalled.append(item['pid'])
            except ProcessLookupError:
                pass
        fallback_deadline=time.monotonic()+1.5
        while time.monotonic()<fallback_deadline:
            remaining=[item for item in usb_device_holders(proc_root)
                       if target_devices.intersection(item['devices'])]
            if not remaining:break
            time.sleep(.05)
    if remaining:
        owners='；'.join(f"PID {item['pid']} ({item['command']})" for item in remaining)
        raise RuntimeError('已尝试关闭本项目 ROS 预览，但相机仍被占用：'+owners)
    return {**plan,'signalled_pids':sorted(set(signalled)),
            'released_at':time.time(),'status':'released_for_direct_rgbd'}


def camera_start_error(error,holders=None):
    """Add actionable ownership details to the Orbbec UVC busy error."""
    message=str(error)
    if 'uvc_open' not in message and 'busy' not in message.lower():return message
    holders=usb_device_holders() if holders is None else holders
    likely=[item for item in holders if any(word in item['command'].lower()
            for word in ('orbbec','camera_container','component_container','viewer'))]
    if not likely:return message+'；相机可能正被 ROS/OrbbecViewer 独占'
    owners='；'.join(f"PID {item['pid']} ({item['command']})" for item in likely[:4])
    return message+'；相机 USB 设备正被占用：'+owners+'；请关闭对应 ROS 相机/预览程序后重试'


class ReplayCamera:
    """Explicit offline source; never publish historical frames as live data."""
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:self.data={k:z[k].copy() for k in z.files}
        self.source='离线回放（不连接硬件）';self.thread=None;self.quit=threading.Event()
    def start(self):pass
    def frame(self):return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in self.data.items()}


def validate_frame(f, metadata, now=None):
    now = time.time() if now is None else now
    if not 0 <= now - float(f['timestamp_s']) < .8:
        raise RuntimeError('相机帧已过期，请检查连接')
    if f['color'].shape != (530, 848, 3) or f['depth'].shape != (530, 848):
        raise RuntimeError('相机分辨率与标定不一致，要求 848 × 530')
    if not np.isfinite(f['camera_matrix']).all() or not np.allclose(f['camera_matrix'], guard.K, atol=1e-4, rtol=0):
        raise RuntimeError('相机内参与已验收配置不一致')
    if np.shape(f['distortion']) != (8,) or not np.isfinite(f['distortion']).all() or not np.allclose(f['distortion'], guard.D, atol=1e-6, rtol=0):
        raise RuntimeError('需要本相机完整的 8 参数畸变模型')
    if metadata.get('device', {}).get('serial') != PROFILE['camera_serial']:
        raise RuntimeError('相机序列号与已标定的 Gemini 305g 不一致')


class CameraSource:
    def __init__(self, offline=False, *, persistent=None, snapshot_path=None):
        self.offline = offline
        self.latest = None
        self.metadata = {}
        self.error = '相机正在启动'
        self.quit = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.source = '未连接'
        self.failed = False
        self.persistent = persistent
        self.service_info = None
        self.snapshot_path = Path(snapshot_path) if snapshot_path else RUNTIME/'latest_rgbd.npz'

    def start(self):
        if self.offline:
            self.error = '离线界面检查：未连接硬件'
            return
        if self.persistent is None:
            from persistent_worker_client import PERSISTENT_ROOT
            self.persistent=(PERSISTENT_ROOT/'camera.sock').exists()
        self.thread = threading.Thread(target=self.resident_loop if self.persistent else self.loop, daemon=True)
        self.thread.start()

    def close(self):
        # A task owns its reader only; the resident worker owns the USB device.
        self.quit.set()
        if self.thread is not None:self.thread.join(timeout=2.)

    def resident_loop(self):
        try:
            from persistent_worker_client import PersistentJsonWorker
            worker=PersistentJsonWorker('camera',[sys.executable,str(ROOT/'scripts/camera_worker.py')])
            def cancel():
                if self.quit.is_set():raise RuntimeError('相机客户端已关闭')
            response=worker.request({'action':'ready'},timeout_s=20.,cancel=cancel)
            if not response.get('ok'):raise RuntimeError(response['error'])
            info=response['result'];self.service_info={**info,'worker':response.get('_worker')}
            self.source='常驻 RGB-D 服务：'+info['source']
            while not self.quit.is_set():
                with np.load(info['frame_path'],allow_pickle=False) as data:
                    frame={key:data[key].copy() for key in data.files}
                if float(frame['timestamp_s'])<info['started_at']:
                    self.quit.wait(.02);continue
                validate_frame(frame,info['metadata'])
                with self.lock:
                    self.latest=frame;self.metadata=info['metadata'];self.error=''
                self.quit.wait(.02)
        except Exception as error:
            if not self.quit.is_set():
                with self.lock:self.error=str(error);self.failed=True

    def frame(self):
        with self.lock:
            if self.latest is None:
                raise RuntimeError(self.error)
            f = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in self.latest.items()}
            meta = dict(self.metadata)
        validate_frame(f, meta)
        return f

    def health(self):
        # publish validated shape/calibration. State polling needs freshness,
        # not a new multi-megabyte copy of color and depth on every CAN sample.
        with self.lock:
            if self.latest is None:raise RuntimeError(self.error)
            stamp=float(self.latest['timestamp_s'])
        if not 0 <= time.time()-stamp < .8:
            raise RuntimeError('相机帧已过期，请检查连接')
        return stamp

    def publish(self, f, meta):
        validate_frame(f, meta)
        with self.lock:
            self.latest = f
            self.metadata = meta
            self.error = ''
        # Assistants and diagnostics use this copy, regardless of camera owner.
        temporary=self.snapshot_path.with_suffix('.tmp.npz')
        np.savez(temporary, **f)
        temporary.replace(self.snapshot_path)

    def loop(self):
        try:
            # Background camera service must never terminate another viewer.
            takeover=None if os.environ.get('PIPER_SHARED_RGBD') else release_project_camera_preview()
            if takeover is not None:
                self.source='已自动关闭本项目 ROS 预览，直接连接 Gemini 305g'
                write_json(RUNTIME / 'camera_takeover.json',takeover)
            use_existing = False
            try:
                with np.load(LEGACY / 'latest_rgbd.npz') as z:
                    f = {k: z[k].copy() for k in z.files}
                use_existing = 0 <= time.time() - float(f['timestamp_s']) < .8
            except (OSError, KeyError, ValueError):
                pass
            if use_existing:
                self.source = '共享现有 RGB-D 预览'
                while not self.quit.is_set():
                    try:
                        with np.load(LEGACY / 'latest_rgbd.npz') as z:
                            f = {k: z[k].copy() for k in z.files}
                        if self.latest is None or float(f['timestamp_s'])>float(self.latest['timestamp_s']):
                            self.publish(f, json.loads((LEGACY / 'live.json').read_text()))
                    except Exception as e:
                        self.error = str(e)
                    self.quit.wait(.05)
            else:
                if takeover is None:self.source = '本程序直接连接 Gemini 305g'
                with OrbbecCamera(align_depth=True) as camera:
                    meta = {'device': camera.device_info, 'distortion_policy': camera.distortion_policy}
                    write_json(RUNTIME / 'camera.json', meta)
                    while not self.quit.is_set():
                        f = camera.read()
                        self.publish({'color': f.color_bgr, 'depth': f.depth_m,
                                      'timestamp_s': np.array(f.timestamp_s),
                                      'camera_matrix': f.camera_matrix, 'distortion': f.distortion}, meta)
        except Exception as e:
            with self.lock:
                self.error = camera_start_error(e)
                self.failed = True
