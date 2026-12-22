"""Bounded, feedback-controlled workflow for the locally validated paper can.

Imports are inert. Only Engine.grasp sends commands, following a fresh inspect.
The controller owns one CAN connection and one cooperative process lock per job.
"""
from piper_gripper.channel import telemetry
from piper_gripper import sdk, can
from piper_gripper.motion import monitor_motion, hold_empty
import contextlib
import fcntl
import hashlib
import json
import time
import uuid
from grasp_timing import policy
from feedback_confirmation import (CONFIRMATION_TIMEOUT_S, check_feedback,
                                    confirm_feedback, feedback_monitor)
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import guarded_can_approach as guard
from grasp_ipc import ROOT, write_json
from local_can_servo import proposal
from observe_can_servo import observe, apply_cap_mask
from paper_can_lift_test import background_flow
from plan_bottle_approach import Scene
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import read_state, check_state, check_targets, LIMITS_MDEG

PROFILE = json.loads((ROOT / 'assets/grasp/profile.json').read_text())


def check_profile(q, geometry=None):
    q = np.asarray(q, float)
    bounds = np.array(PROFILE['joint_bounds_deg'])
    if q.shape != (6,) or not np.isfinite(q).all() or np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1]):
        raise RuntimeError('当前姿态超出本次验证的抓取范围，请先调整到观察姿态')
    if geometry is not None:
        top = np.asarray(geometry['top_center_m'], float)
        bounds = np.array(PROFILE['target_bounds_m'])
        if top.shape != (3,) or not np.isfinite(top).all() or np.any(top < bounds[:, 0]) or np.any(top > bounds[:, 1]):
            raise RuntimeError('目标超出已验证桌面区域，需重新检查场景与标定')
        axis = np.asarray(geometry['axis'], float)
        if not np.isfinite(axis).all() or axis[2] < np.cos(np.radians(12)):
            raise RuntimeError('仅支持近似直立的罐体')


def check_opening(gripper):
    can.check_opening(gripper,PROFILE['opening_feedback_range_mm'])


from piper_gripper.can import stable_contact


def lift_passes(relative, background, displacement_mm):
    return (relative['matched_points'] >= 12 and relative['median_error_mm'] < 1.5
            and relative['p90_error_mm'] < 3 and background['points'] >= 8
            and background['median_flow_px'] > 3 and 3 <= displacement_mm[2] <= 6.5
            and np.linalg.norm(displacement_mm[:2]) < 1.5)


def joint_window_stable(samples, target=None, *, arrival_tolerance_mdeg=200):
    """Keep raw limits, but don't confuse measured J6 feedback noise with drift.

    Passive 60-sample check: J6 span 307 mdeg. At J2=36.8 degrees,
    another 107-sample stationary window measured J4 span 116 mdeg with
    only 14 mdeg of mean drift. Raw wrist spans remain bounded separately
    from mean drift, target error, driver faults and image motion.
    """
    a = np.asarray(samples, float)
    if len(a) < 6 or a.shape[1:] != (6,) or not np.isfinite(a).all():
        return False
    half = len(a) // 2
    if np.any(np.ptp(a, axis=0) > [100, 100, 100, 150, 100, 400]):
        return False
    if np.max(abs(np.mean(a[:half], axis=0) - np.mean(a[half:], axis=0))) > 100:
        return False
    return target is None or np.max(abs(np.median(a, axis=0) - target)) < arrival_tolerance_mdeg


def stationary_image_check(before, after):
    a = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(a); mask[40:400, 50:800] = 255
    points = cv2.goodFeaturesToTrack(a, 120, .01, 7, mask=mask)
    if points is None or len(points) < 12:
        raise RuntimeError('采图期间缺少足够图像特征，无法核实静止')
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None)
    valid = ok.ravel().astype(bool) & reverse.ravel().astype(bool) & (np.linalg.norm(back-points, axis=2).ravel() < .5)
    if valid.sum() < 12:
        raise RuntimeError('采图静止检查的可靠匹配不足')
    flow = np.linalg.norm(moved[valid]-points[valid], axis=2).ravel()
    result = {'points': int(valid.sum()), 'median_px': float(np.median(flow)), 'p90_px': float(np.percentile(flow, 90))}
    if result['median_px'] > 1. or result['p90_px'] > 2.5:
        raise RuntimeError('采图期间图像发生移动：' + str(result))
    return result


class Engine:
    holding_opening_tolerance_mm = .8

    def require_opening(self,initial=None):
        return can.require_opening(self,PROFILE['opening_feedback_range_mm'],initial)

    def __init__(self, camera, stopped, emit, robot_factory=None):
        self.camera_source = camera
        self.stopped = stopped
        self.emit = emit
        self.robot_factory = robot_factory
        self.robot = None
        self.observation = None
        self.run = None
        self.touched_arm = False
        self.touched_grip = False
        self.expected_q = None
        self.timing = policy('adaptive')

    def event(self, phase, message, **extra):
        event = {'time': time.time(), 'phase': phase, 'message': message, **extra}
        if self.run:
            with (self.run / 'events.jsonl').open('a') as f:
                f.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        self.emit(event)

    def cancel_check(self):
        if self.stopped.is_set():
            raise RuntimeError('已停止：不再发送后续动作，保持夹爪和关节使能')

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.cancel_check()
            time.sleep(min(.05, max(0, end - time.monotonic())))

    def wait_for_connection_feedback(self):
        self.wait(1.2)

    @contextlib.contextmanager
    def connection(self):
        self.cancel_check()
        lock = (ROOT / '.piper-ui.lock').open('a')
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('另一个上位机正在使用机械臂，请关闭上位机控制窗口后重试')
            if self.robot_factory is None:
                from piper_sdk import C_PiperInterface_V2
                self.robot = C_PiperInterface_V2('can0', judge_flag=False)
            else:
                self.robot = self.robot_factory()
            self.robot.ConnectPort(piper_init=False)
            self.wait_for_connection_feedback()
            yield
        finally:
            if self.robot is not None:
                self.robot.DisconnectPort()
                self.robot = None
            lock.close()

    def grip(self):
        return sdk.feedback(self.robot)

    def check_pose(self, q):
        try:check_profile(q)
        except RuntimeError as error:
            check_feedback(self,'state_pose_bounds',True,str(error),getattr(self,'last_feedback_state',None))
        else:
            check_feedback(self,'state_pose_bounds',False,'',getattr(self,'last_feedback_state',None))

    def check_feedback_targets(self, joints_mdeg):
        """Validate encoder feedback; task controllers may model edge noise."""
        try:check_targets(joints_mdeg)
        except ValueError as error:
            from feedback_confirmation import feedback_trip
            if feedback_trip(self,'joint_feedback_boundary',True,getattr(self,'last_feedback_state',None),message=str(error)):
                raise
        else:
            check_feedback(self,'joint_feedback_boundary',False,'',getattr(self,'last_feedback_state',None))

    def confirm_state_feedback(self, *, holding=None, open_required=False, initial=None):
        """Resolve pending state thresholds at a phase boundary, without commands."""
        keys=('holding_opening','required_opening','step_target_deviation',
              'joint_feedback_boundary','state_pose_bounds','path_corridor',
              'bag_holding_opening','bag_motion_opening')
        keys+=tuple(key for key in feedback_monitor(self).conditions if key.startswith(('approach_','geometry_')))
        if getattr(self,'active_segment',None) is None:feedback_monitor(self).reset('path_corridor')
        started=time.monotonic()
        def read():
            if open_required:return self.state(open_required=True,holding=holding)
            return self.state(holding=holding)
        state=read() if initial is None else initial
        self.last_feedback_state=state
        self.check_feedback_targets(state['joints_mdeg'])
        while any(feedback_monitor(self).pending(key) for key in keys):
            self.cancel_check()
            if time.monotonic()-started>=CONFIRMATION_TIMEOUT_S:
                from feedback_confirmation import FeedbackTripError
                raise FeedbackTripError('阶段切换前异常反馈未持续更新',feedback_monitor(self).last_report)
            self.wait(.02)
            state=read()
            self.last_feedback_state=state
            self.check_feedback_targets(state['joints_mdeg'])
        return state

    def state(self, open_required=False, holding=None):
        self.cancel_check()
        s = read_state(self.robot)
        check_state(s)
        self.last_feedback_state = s
        # Endpoint-only execution deliberately defers nominal pose acceptance
        # until the controller reports arrival. During travel we still check
        # fresh feedback, drive health, stop requests, gripper state and time.
        if not getattr(self, 'endpoint_motion_active', False):
            self.check_feedback_targets(s['joints_mdeg'])
        if s['move_mode'] != 1:
            raise RuntimeError('需要 CAN / MOVEJ 模式；请先在上位机中准备好机械臂')
        if hasattr(self.camera_source,'health'):self.camera_source.health()
        else:self.camera_source.frame()
        q = np.array(s['joints_mdeg']) / 1000
        self.check_pose(q)
        if self.expected_q is not None:
            check_feedback(self, 'step_target_deviation', max(abs(q-self.expected_q))>.9,
                           '反馈与当前小步目标不一致，停止运动', s)
        else:
            feedback_monitor(self).reset('step_target_deviation')
        # The dedicated Go2 observation process owns only the six joints.
        # It exits before the grasp controller connects to the gripper.
        if getattr(self, 'arm_only_observation', False):
            if open_required or holding is not None:
                raise RuntimeError('仅六轴观察段不能执行带夹爪要求的运动')
            return s
        monitor_motion(self, s, open_required, holding, PROFILE["opening_feedback_range_mm"])
        return s

    def capture(self):
        for attempt in range(3):
            try:
                return self._capture_once()
            except RuntimeError as error:
                # Wait in place for settling; never weaken the acceptance
                # limits or send another waypoint while waiting for a frame.
                if not (str(error) == '采图时机械臂未保持静止' or str(error).startswith('采图期间图像发生移动')) or attempt == 2:
                    raise
                self.event('settling', '尚未完全停稳，原地等待下一组反馈与静止画面', reason=str(error))
                self.wait(.5)

    def _capture_once(self):
        if self.timing.adaptive:
            return self._capture_adaptive()
        return self._capture_verified()

    def _capture_adaptive(self):
        start=time.monotonic();wall_start=time.time();last_check=0.;samples=[];frames=[];sample_times=[]
        # Bounded wait in place. A faster window is accepted only if BOTH the
        # joint feedback and all five distinct images demonstrate stability.
        # Some small waypoint moves need several seconds for the feedback
        # window to become stationary; keep waiting in place rather than
        # aborting a valid approach.
        while time.monotonic()-start < 12.:
            s=self.state();now=time.monotonic();samples.append(s['joints_mdeg']);sample_times.append(now)
            f=self.camera_source.frame()
            if not frames or float(f['timestamp_s'])>float(frames[-1]['timestamp_s']):frames.append(f)
            # Keep enough evidence for a full fallback window, not unbounded history.
            keep=next((i for i,t in enumerate(sample_times) if t>=now-3.2),0)
            samples=samples[keep:];sample_times=sample_times[keep:]
            frames=[x for x in frames if float(x['timestamp_s'])>=time.time()-3.2]
            if now-start>=self.timing.minimum_window_s and now-last_check>=.15:
                last_check=now
                duration=self.timing.minimum_window_s if now-start<3. else 3.
                indices=[i for i,t in enumerate(sample_times) if t>=now-duration]
                window=[samples[i] for i in indices]
                # Spread five distinct frames across the evidence window.
                # Taking only the last five at 30/60 Hz would span <0.35 s
                # forever, incorrectly timing out even on a stationary scene.
                recent=[x for x in frames if float(x['timestamp_s'])>=max(wall_start,time.time()-duration)]
                if len(recent)>=self.timing.frame_count:
                    recent=[recent[i] for i in np.linspace(0,len(recent)-1,self.timing.frame_count,dtype=int)]
                if len(recent)==5 and float(recent[-1]['timestamp_s'])-float(recent[0]['timestamp_s'])>=.35 and joint_window_stable(window):
                    try:
                        motions=[stationary_image_check(recent[0]['color'],x['color']) for x in recent[1:]]
                    except RuntimeError:
                        self.wait(self.timing.poll_s);continue
                    result={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in recent[-1].items()}
                    result['depth']=np.median([x['depth'] for x in recent],axis=0)
                    from grasp_depth import depth_support
                    result.update(depth_support(recent))
                    result['joint_deg']=np.median(window,axis=0)/1000
                    result['joint_span_mdeg']=np.ptp(window,axis=0)
                    result['capture_image_motion_px']=np.max([[x['median_px'],x['p90_px']] for x in motions],axis=0)
                    result['minimum_depth_m']=PROFILE['minimum_depth_m']
                    result['capture_elapsed_s']=np.array(time.monotonic()-start)
                    result['capture_policy']=np.array(self.timing.name)
                    self.event('capture_ready','图像与关节静止检查通过',elapsed_s=float(result['capture_elapsed_s']),frames=5,window_s=duration)
                    return result,result['joint_deg']
            self.wait(self.timing.poll_s)
        if self.run:write_json(self.run/'capture_unstable.json',{'samples_mdeg':samples})
        raise RuntimeError('采图时机械臂未保持静止')

    def _capture_verified(self):
        before = self.state()
        samples = [before['joints_mdeg']]
        frames = []
        for _ in range(5):
            self.cancel_check()
            f = self.camera_source.frame()
            deadline = time.monotonic() + .8
            while frames and float(f['timestamp_s']) <= float(frames[-1]['timestamp_s']):
                if time.monotonic() >= deadline:
                    raise RuntimeError('相机帧未持续更新')
                self.wait(.05)
                samples.append(self.state()['joints_mdeg'])
                f = self.camera_source.frame()
            frames.append(f)
            samples.append(self.state()['joints_mdeg'])
            # Use the same ~3 s observation window as the passive J6 noise
            # measurement; a 1 s window can sample only one side of its jitter.
            for _ in range(20):
                self.wait(.03)
                samples.append(self.state()['joints_mdeg'])
        s = self.state()
        samples.append(s['joints_mdeg'])
        if not joint_window_stable(samples):
            if self.run:
                write_json(self.run / 'capture_unstable.json', {'samples_mdeg': samples})
            raise RuntimeError('采图时机械臂未保持静止')
        motion = stationary_image_check(frames[0]['color'], frames[-1]['color'])
        f = frames[-1]
        f['depth'] = np.median([x['depth'] for x in frames], axis=0)
        f['joint_deg'] = np.median(samples, axis=0) / 1000
        f['joint_span_mdeg'] = np.ptp(samples, axis=0)
        f['capture_image_motion_px'] = np.array([motion['median_px'], motion['p90_px']])
        f['minimum_depth_m'] = PROFILE['minimum_depth_m']
        return f, f['joint_deg']

    def snapshot(self, name, f, geometry):
        np.savez_compressed(self.run / (name + '.npz'), **f)
        write_json(self.run / (name + '.json'), geometry)

    def anchor(self, name, f, geometry):
        self.snapshot(name, f, geometry)
        return {**geometry, 'tracking_anchor_npz': str(self.run / (name + '.npz')),
                'tracking_anchor_geometry': str(self.run / (name + '.json')),
                'tracking_root_top_center_m': geometry.get('tracking_root_top_center_m', geometry['top_center_m'])}

    def seed(self, f, q, cap):
        if cap is not None:
            if len(cap) != 2 or not (5 <= cap[0] < 843 and 5 <= cap[1] < 525):
                raise RuntimeError('请在彩色画面内点击罐盖中心')
            top = guard.points_base([cap], f['depth'], q, .05)[0] + [0, 0, .0015]
            if not np.isfinite(top).all():
                raise RuntimeError('所选罐盖中心没有可靠深度，请调整贴纸或视角')
            axis = [0, 0, 1]
        else:
            with np.load(ROOT / 'assets/grasp/reference.npz') as z:
                reference = {k: z[k].copy() for k in z.files}
            old = json.loads((ROOT / 'assets/grasp/reference_geometry.json').read_text())
            check = guard.vision_check(reference, f, q, old['reference_roi'])
            if check['centered_median_mm'] > 2 or check['centered_p90_mm'] > 4:
                raise RuntimeError('自动匹配不能可靠定位该罐子，请点击当前罐盖中心后重新识别')
            top = np.array(old['top_center_m']) + np.array(check['median_bias_xyz_mm']) / 1000
            axis = old['axis']
        return {'top_center_m': top.tolist(), 'axis': axis, 'radius_m': PROFILE['radius_m'],
                'minimum_depth_m': .05, 'tcp_reference_m': PROFILE['tcp_reference_m'],
                'gripper_offset_m': PROFILE['gripper_offset_m']}

    def inspect(self, cap=None, reference_dir=None):
        self.observation = None
        self.expected_q = None
        self.run = ROOT / 'results/desktop_grasp' / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
        self.run.mkdir(parents=True)
        with self.connection():
            self.event('recognizing', '读取机械臂反馈，采集当前 RGB-D，识别罐体')
            self.state()
            f, q = self.capture()
            if reference_dir:
                source = Path(reference_dir).resolve()
                if not source.is_relative_to(ROOT / 'results/desktop_grasp'):
                    raise RuntimeError('近距离复查仅接受本程序保存的形状记录')
                seed = json.loads((source / 'initial.json').read_text())
                if not 0 <= time.time() - seed['timestamp_s'] < 600:
                    raise RuntimeError('形状跟踪记录已过期，需要重新测量')
                seed['tracking_anchor_npz'] = str(source / 'initial.npz')
                seed['tracking_anchor_geometry'] = str(source / 'initial.json')
                with np.load(source / 'initial.npz') as z:
                    reference = {k:z[k].copy() for k in z.files}
                check = guard.vision_check(reference, f, q, seed['reference_roi'])
                if check['median_error_mm'] > 2 or check['p90_error_mm'] > 5:
                    raise RuntimeError('近距离复查与上次实测物体位置不一致')
                geometry = observe(f, q, seed)
                self.event('recognizing', '复查近期实测形状与当前罐盖；保持原轴线，避免裁切罐身改变轴线估计')
            else:
                geometry = observe(f, q, self.seed(f, q, cap))
            geometry['lock_axis'] = True
            check_profile(q, geometry)
            self.snapshot('recognized', f, geometry)
            # Second independent frame rules out an object moving on the table.
            self.wait(.4)
            second, q2 = self.capture()
            newer = observe(second, q2, geometry)
            check = guard.vision_check(f, second, q2, geometry['reference_roi'])
            if check['median_error_mm'] > 2 or check['p90_error_mm'] > 5:
                raise RuntimeError('识别期间目标移动或深度不稳定')
            if np.linalg.norm(np.array(newer['top_center_m']) - geometry['top_center_m']) > .002:
                raise RuntimeError('两次识别的位置差超过 2 mm')
            geometry = newer
            self.snapshot('observed', second, geometry)
            cv2.imwrite(str(self.run / 'recognized.png'), second['color'])
            gripper = telemetry(self)
            problem = None
            try:
                gripper=self.require_opening(gripper)
                _, preview = proposal(q2, geometry)
            except RuntimeError as e:
                self.cancel_check()
                problem = str(e)
                preview = None
            ident = uuid.uuid4().hex
            self.observation = {'id': ident, 'time': time.time(), 'geometry': geometry,
                                'frame': second, 'q': q2, 'run': str(self.run), 'used': False}
            result = {'observation_id': ident, 'geometry': geometry, 'gripper': gripper,
                      'can_start': problem is None, 'reason': problem, 'next_step': preview,
                      'run': str(self.run)}
            write_json(self.run / 'inspection.json', result)
            self.event('ready' if problem is None else 'needs_setup',
                       '识别完成，可开始抓取并提起 5 mm' if problem is None else problem,
                       inspection=result)
            return result

    def status(self):
        with self.connection():
            return {'state': read_state(self.robot), 'gripper': telemetry(self)}

    def move(self, path, open_required=False, holding=None):
        for q in path[1:]:
            self.state(open_required, holding)
            self.check_pose(q)
            target = np.rint(q * 1000).astype(int).tolist()
            check_targets(target)
            current = np.array(read_state(self.robot)['joints_mdeg']) / 1000
            if max(abs(q - current)) > .45:
                raise RuntimeError('单条指令超过小步范围')
            self.cancel_check()
            self.expected_q = q
            self.robot.MotionCtrl_2(1, 1, 1, 0)
            self.robot.JointCtrl(*target)
            self.touched_arm = True
            self.event('moving', '执行低速小步', target_mdeg=target)
            end = time.monotonic() + 4
            stable = []
            while time.monotonic() < end:
                s = self.state(open_required, holding)
                m = np.array(s['joints_mdeg'])
                stable = (stable + [m])[-10:]
                if len(stable) == 10 and joint_window_stable(stable, target):
                    break
                self.wait(.05)
            else:
                raise RuntimeError('关节等待稳定超时')
        self.expected_q = np.array(read_state(self.robot)['joints_mdeg']) / 1000

    def body_is_cropped(self, geometry, q):
        t = guard.camera(q)
        top = np.array(geometry['top_center_m'])
        axis = np.array(geometry['axis'])
        # Project the visible cylinder surface, not its occluded central axis.
        # At a steep wrist angle the front surface leaves the image much sooner.
        toward = t[:3, 3] - top
        toward -= np.dot(toward, axis) * axis
        norm = np.linalg.norm(toward)
        if norm < .001:
            return True
        p = top - .085 * axis + geometry['radius_m'] * toward / norm
        pc = t[:3, :3].T @ (p - t[:3, 3])
        if pc[2] <= .05:
            return True
        uv, _ = cv2.projectPoints(pc.reshape(1, 3), np.zeros(3), np.zeros(3), guard.K, guard.D)
        x, y = uv.ravel()
        return not (15 < x < 833 and 15 < y < 500)

    def update_geometry(self, f, q, geometry, previous):
        if geometry.get('tracking_anchor_npz'):
            return observe(f, q, geometry)
        if self.body_is_cropped(geometry, q):
            # The shape was measured before moving. Verify that the currently
            # visible lid is rigidly consistent before switching to tracking.
            seed = self.anchor('tracking_start', previous, geometry)
            updated = observe(f, q, seed)
            apply_cap_mask(f, q, updated)
            self.event('tracking', '罐身接近画面边缘，使用已测形状与罐盖深度跟踪')
            return updated
        return observe(f, q, geometry)

    def approach(self, f, geometry):
        total = 0.
        for index in range(PROFILE['max_approach_steps']):
            q = np.array(self.state(open_required=True)['joints_mdeg']) / 1000
            path, report = proposal(q, geometry)
            self.event('approaching', '重新规划当前接近小步', step=index, proposal=report)
            if path is None:
                return f, q, geometry
            total += float(max(abs(path[-1] - path[0])))
            if total > PROFILE['max_total_joint_travel_deg']:
                raise RuntimeError('本轮累计接近运动达到上限')
            self.move(path, open_required=True)
            self.wait(self.timing.post_move_wait_s)
            after, q2 = self.capture()
            check = guard.vision_check(f, after, q2, geometry['reference_roi'])
            if check['median_error_mm'] > 2.5 or check['p90_error_mm'] > 8:
                raise RuntimeError('实际视觉变化与当前小步预测不一致')
            newer = self.update_geometry(after, q2, geometry, f)
            check_profile(q2, newer)
            if np.linalg.norm(np.array(newer['top_center_m']) - geometry['top_center_m']) > .004:
                raise RuntimeError('小步后目标位置变化超过 4 mm')
            if np.dot(newer['axis'], geometry['axis']) < np.cos(np.radians(3)):
                raise RuntimeError('小步后罐体倾斜发生变化')
            if newer.get('tracking_anchor_npz'):
                newer = self.anchor(f'step_{index:03d}', after, newer)
            else:
                self.snapshot(f'step_{index:03d}', after, newer)
            self.event('step_verified', '该小步视觉检查通过', step=index, vision=check)
            f, geometry = after, newer
        raise RuntimeError('接近次数已达上限，停止等待检查')

    def close(self, f, q, geometry):
        apply_cap_mask(f, q, geometry)
        h = model_pose(q, guard.CAL['robot_model'])
        pos = h[:3, 3] + h[:3, :3] @ np.array(geometry['tcp_reference_m'])
        goal = np.array(geometry['top_center_m']) - .00735 * np.array(geometry['axis'])
        if np.linalg.norm(pos - goal) > .003:
            raise RuntimeError('夹持对齐误差超过 3 mm')
        from piper_gripper.can import close
        return close(self, f, q, geometry, guard.vision_check)

    def lift(self, geometry, opening):
        before, q = self.capture()
        apply_cap_mask(before, q, geometry)
        g0 = model_pose(q, guard.CAL['robot_model'])
        tcp = np.array(geometry['tcp_reference_m'])
        pos = g0[:3, 3] + g0[:3, :3] @ tcp
        active = np.array([0, 1, 2, 4])
        goal = pos + [0, 0, .005]
        pitch = np.arcsin(-g0[2, 2])
        bounds = np.array(LIMITS_MDEG) / 1000
        def fun(v):
            z = q.copy(); z[active] = v
            g = model_pose(z, guard.CAL['robot_model'])
            return np.r_[(g[:3, 3] + g[:3, :3] @ tcp - goal) * 1000,
                         (np.arcsin(-g[2, 2]) - pitch) * 100]
        fit = least_squares(fun, q[active], bounds=(bounds[active, 0], bounds[active, 1]), max_nfev=150)
        if np.linalg.norm(fit.fun) > .1:
            raise RuntimeError('提起规划未收敛')
        target = q.copy(); target[active] = fit.x
        if max(abs(target - q)) > 2:
            raise RuntimeError('提起所需关节变化超过 2°')
        path = np.linspace(q, target, max(2, int(np.ceil(max(abs(target - q)) / .15)) + 1))
        local_top = g0[:3, :3].T @ (np.array(geometry['top_center_m']) - g0[:3, 3])
        local_axis = g0[:3, :3].T @ geometry['axis']
        for z in path:
            check_profile(z)
            g = model_pose(z, guard.CAL['robot_model'])
            if np.degrees(Rotation.from_matrix(g[:3, :3] @ g0[:3, :3].T).magnitude()) > .15:
                raise RuntimeError('提起时罐体倾角变化过大')
            axis = g[:3, :3] @ local_axis
            center = g[:3, 3] + g[:3, :3] @ local_top - .072 * axis
            scene = Scene(guard.CAL, [*center[:2], geometry['radius_m'] + .002],
                          opening=2 * geometry['radius_m'], can_center_z=center[2], can_axis=axis,
                          gripper_offset_m=geometry['gripper_offset_m'])
            check = scene.check(z, allowed_can_contacts=('link7', 'link8'))
            if check['problems']:
                raise RuntimeError('提起碰撞检查失败：' + str(check['problems']))
        write_json(self.run / 'lift_plan.json', {'start_deg': q.tolist(), 'target_deg': target.tolist()})
        self.move(path, holding=opening)
        self.wait(self.timing.post_move_wait_s)
        after, final_q = self.capture()
        self.state(holding=opening)
        relative = guard.vision_check(before, after, q, geometry['reference_roi'])
        flow = background_flow(before['color'], after['color'])
        g = model_pose(final_q, guard.CAL['robot_model'])
        displacement = (g[:3, 3] + g[:3, :3] @ tcp - pos) * 1000
        if not lift_passes(relative, flow, displacement):
            raise RuntimeError('提起证据不足：物体随动、背景运动或实际位移未通过')
        self.event('holding', '提起检查通过，继续保持 5 秒检查滑移', displacement_mm=displacement.tolist())
        end = time.monotonic() + 5
        while time.monotonic() < end:
            self.state(holding=opening)
            self.wait(.1)
        held, held_q = self.capture()
        self.state(holding=opening)
        hold = guard.vision_check(before, held, q, geometry['reference_roi'])
        if hold['median_error_mm'] > 1.5 or hold['p90_error_mm'] > 3:
            raise RuntimeError('保持检查未通过，可能发生滑移')
        result = {'status': 'grasp_verified', 'commanded_lift_mm': 5,
                  'model_tcp_displacement_mm': displacement.tolist(), 'camera_relative_can': relative,
                  'background_flow': flow, 'hold_seconds': 5, 'hold_check': hold,
                  'final_state': self.state(holding=opening), 'gripper': telemetry(self),
                  'run': str(self.run), 'scope': '当前罐体和验证区域，包含实时视觉修正'}
        self.snapshot('lift_before', before, geometry)
        np.savez_compressed(self.run / 'lift_after.npz', **after)
        cv2.imwrite(str(self.run / 'held.png'), held['color'])
        write_json(self.run / 'result.json', result)
        self.event('complete', '抓取与提起验证完成，当前保持夹持；未自动松爪', result=result)
        return result

    def hold_after_stop(self):
        """Only a fresh healthy feedback position can become a holding target."""
        evidence = {'time': time.time(), 'arm_hold_sent': False, 'gripper_hold_sent': False}
        try:
            s = read_state(self.robot)
            check_state(s); check_targets(s['joints_mdeg'])
            if self.touched_arm:
                self.robot.MotionCtrl_2(1, 1, 1, 0)
                self.robot.JointCtrl(*s['joints_mdeg'])
                evidence['arm_hold_sent'] = True
            if self.touched_grip:
                hold_empty(self, evidence)
        except Exception as e:
            evidence['hold_not_confirmed'] = str(e)
        write_json(self.run / 'stop_hold.json', evidence)

    def grasp(self, observation_id):
        ob = self.observation
        if not ob or ob['id'] != observation_id or ob['used']:
            raise RuntimeError('需要本窗口中尚未执行的识别结果，不能重放旧任务')
        if not 0 <= time.time() - ob['time'] < PROFILE['recognition_valid_seconds']:
            raise RuntimeError('识别结果已过期，请重新识别')
        ob['used'] = True
        self.run = Path(ob['run'])
        self.expected_q = None
        self.touched_arm = self.touched_grip = False
        with self.connection():
            try:
                q = np.array(self.state(open_required=True)['joints_mdeg']) / 1000
                if max(abs(q - ob['q'])) > .25:
                    raise RuntimeError('识别后机械臂姿态已改变，请重新识别')
                f, q = self.capture()
                check = guard.vision_check(ob['frame'], f, q, ob['geometry']['reference_roi'])
                if check['median_error_mm'] > 2 or check['p90_error_mm'] > 5:
                    raise RuntimeError('识别后物体发生移动，请重新识别')
                geometry = observe(f, q, ob['geometry'])
                check_profile(q, geometry)
                f, q, geometry = self.approach(f, geometry)
                opening = self.close(f, q, geometry)
                return self.lift(geometry, opening)
            except Exception as e:
                self.hold_after_stop()
                write_json(self.run / 'STOP.json', {'time': time.time(), 'reason': str(e)})
                self.event('stopped', str(e), run=str(self.run))
                raise


def check_calibration():
    digest = hashlib.sha256((ROOT / 'results/eye_in_hand.yaml').read_bytes()).hexdigest()
    if digest != PROFILE['calibration_sha256']:
        raise RuntimeError('手眼标定文件已改变，请重新验收抓取配置后再使用本程序')
