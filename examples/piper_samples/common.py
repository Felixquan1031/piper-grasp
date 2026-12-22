"""Shared local PiPER test runtime. Importing this module never connects hardware."""
import json
from contextlib import contextmanager
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import cv2
import numpy as np
from grasp_engine import Engine, check_calibration, joint_window_stable, check_opening
from grasp_ipc import write_json
from feedback_confirmation import (CONFIRMATION_TIMEOUT_S, FeedbackConfirmation, check_feedback, confirm_feedback,
                                   confirm_feedback_validation, feedback_monitor, feedback_trip)
from observation_tilt import ObservationTilt
from eye_in_hand_toolkit.jog_control import check_targets
from gbag_motion import check_boundary_feedback
from plan_bottle_approach import Scene
import guarded_can_approach as guard


OBSERVATION_POSE_TOLERANCE_DEG = .8


class NoCamera:
    def health(self): pass


from piper_gripper.limits import opening_settled, StopRequested


def check_live_boundary_feedback(arm,state,tolerance_mdeg=300):
    """Confirm measured boundary excursions; strict command validation is separate."""
    values=np.asarray(state['joints_mdeg'],float)
    if values.shape!=(6,) or not np.isfinite(values).all():
        raise ValueError('关节反馈必须是六个有限数值')
    try:check_boundary_feedback(values,tolerance_mdeg)
    except ValueError as error:
        if feedback_trip(arm,'joint_feedback_boundary',True,state,message=str(error)):raise
        return False
    return check_feedback(arm,'joint_feedback_boundary',False,'',state)


def confirm_joint_feedback(arm,target,tolerance_deg,message,*,holding=None,initial=None):
    target=np.asarray(target,float)
    def bad(state):
        actual=np.asarray(state['joints_mdeg'],float)/1000
        if actual.shape!=(6,) or not np.isfinite(actual).all():
            raise ValueError('关节反馈必须是六个有限数值')
        return bool(np.max(abs(actual-target))>tolerance_deg+1e-9)
    read=(lambda:arm.state()) if holding is None else (lambda:arm.state(holding=holding))
    return confirm_feedback(arm,'joint_precondition',read,bad,message,initial=initial)


from piper_gripper.resume import motion_gripper_feedback


def grasp_joint_window_stable(samples,target=None,arrival_tolerance_mdeg=300):
    """Endpoint stability with the measured J4/J6 encoder quantization.

    J4 alternates between adjacent 0 and 341 mdeg reports at rest, and J6 has
    a measured 307 mdeg stationary span.  The arm pose guard checks
    the settled endpoint; this function only prevents those wrist quantization
    steps from blocking an otherwise settled endpoint.
    """
    a=np.asarray(samples,float)
    if len(a)<6 or a.shape[1:]!=(6,) or not np.isfinite(a).all():return False
    half=len(a)//2
    if np.any(np.ptp(a,axis=0)>[100,100,100,400,100,400]):return False
    if np.any(abs(np.mean(a[:half],axis=0)-np.mean(a[half:],axis=0))>[100,100,100,250,100,250]):
        return False
    return target is None or np.max(abs(np.median(a,axis=0)-target))<arrival_tolerance_mdeg





def live_geometry_guard(arm,key,check):
    """Wrap a pure live-pose geometry check; offline planning stays immediate."""
    feedback_monitor(arm).reset(key)
    def validate(actual):
        sample=getattr(arm,'last_feedback_state',None)
        try:check(actual)
        except StopRequested:raise
        except (ValueError,RuntimeError) as error:
            if feedback_trip(arm,key,True,sample,message=str(error)):
                error.feedback_evidence=feedback_monitor(arm).last_report
                raise
            return False
        feedback_trip(arm,key,False,sample)
        return not feedback_monitor(arm).pending(key)
    return validate


def finish_geometry_confirmation(arm,key,check,holding=None):
    started=time.monotonic()
    while feedback_monitor(arm).pending(key):
        arm.cancel_check();arm.wait(.02)
        if time.monotonic()-started>=CONFIRMATION_TIMEOUT_S:
            raise RuntimeError('到位后几何复核未取得持续更新的关节反馈，未继续下一动作')
        state=arm.state(holding=holding);arm.last_feedback_state=state
        check(np.asarray(state['joints_mdeg'],float)/1000)


@contextmanager
def position_only_arrival(arm):
    """Use fresh in-range joint feedback for this motion's endpoint."""
    previous = getattr(arm, 'endpoint_settle_check', True)
    arm.endpoint_settle_check = False
    try:
        yield
    finally:
        arm.endpoint_settle_check = previous


@contextmanager
def path1_motion_policy(arm, *, motion_started=False):
    """Skip path1 accuracy only; await observed motion and fresh settled feedback."""
    previous = (getattr(arm, 'endpoint_position_check', True),
                getattr(arm, 'endpoint_motion_started', False))
    arm.endpoint_position_check = False
    arm.endpoint_motion_started = motion_started
    try:
        yield
    finally:
        arm.endpoint_position_check, arm.endpoint_motion_started = previous


def context(name):
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    run = ROOT / 'results/user_samples' / (time.strftime('%Y%m%d_%H%M%S') + '_' + name)
    run.mkdir(parents=True, exist_ok=False)
    print('GBAG3_EVENT '+json.dumps({'event':'run_directory','path':str(run.resolve())},
                                    ensure_ascii=False,separators=(',',':')),flush=True)
    print('日志目录:', run, flush=True)
    return stop, run


def require_desktop_closed():
    path = ROOT / 'runtime/grasp/status.json'
    try: s = json.loads(path.read_text())
    except (OSError, ValueError): return
    # A stale status file must not block the standalone runner after the
    # desktop process has exited (for example after a crash or forced close).
    heartbeat_fresh = 0 <= time.time() - s.get('heartbeat', 0) < 3
    pid = int(s.get('pid') or 0)
    process_alive = False
    if pid > 0:
        try:
            import os
            os.kill(pid, 0)
            process_alive = True
        except (OSError, ValueError):
            process_alive = False
    if heartbeat_fresh and process_alive:
        raise RuntimeError('请先关闭「PiPER 视觉抓取」窗口，再运行独立样例，避免争用相机和 CAN。')


def segment(a, b, spacing=.5):
    a, b = np.asarray(a, float), np.asarray(b, float)
    for q in (a, b):
        if q.shape != (6,) or not np.isfinite(q).all(): raise ValueError('关节目标必须是六个有限数值')
        check_targets(np.rint(q * 1000).astype(int).tolist())
    return np.linspace(a, b, max(2, int(np.ceil(max(abs(b-a)) / spacing)) + 1))


def corridor(q, a, b, tolerance=.8):
    delta = b-a
    t = np.clip((q-a) @ delta / max(delta @ delta, 1e-12), 0, 1)
    if max(abs(q-(a+t*delta))) > tolerance:
        raise RuntimeError('关节反馈离开本段已检查路径')


def require_clear_path(result):
    if not result['problems']:
        return
    message='路径碰撞检查未通过：'+', '.join(result['problems'])
    gap=result.get('camera_can_clearance_m')
    if 'camera:can' in result['problems'] and gap is not None:
        detail='包络相交或接触' if gap<=0 else f'包络间距 {gap*1000:.3f} mm，要求至少 3 mm'
        message+='（相机与目标'+detail+'）'
    raise RuntimeError(message)


def robot_collision(path, geometry=None, opening=.070, attached=None, cancel=lambda:None,
                    *, allowed_can_contacts=(),stop_on_first=False,kinematics=None):
    """Check every pose; only the two grasping fingers may contact the object."""
    allowed_can_contacts=tuple(allowed_can_contacts)
    if any(name not in ('link7','link8') for name in allowed_can_contacts):
        raise ValueError('允许接触瓶体的部件仅限两侧夹指 link7/link8')
    contacts=('link7','link8') if attached is not None else allowed_can_contacts
    scene = None
    for index,q in enumerate(path):
        cancel()
        sample=None if kinematics is None else kinematics[index]
        if sample is not None and 'mesh_collision' in sample:
            if attached is not None:
                obj=np.asarray(sample['object'],float)
                if obj[:3,3]@np.asarray(geometry['table']['normal'])+geometry['table']['offset']<-.002:
                    raise RuntimeError('提起路径使瓶底穿过桌面')
            from gpu_collision_results import collision_result
            result=collision_result(sample,contacts,stop_on_first=stop_on_first,
                camera_target_check_enabled=(geometry or {}).get('camera_target_collision_check_enabled',True))
            require_clear_path(result)
            continue
        if scene is not None and attached is None:
            pass  # Static object geometry; Scene.check updates robot transforms.
        elif geometry is None:
            scene = Scene(guard.CAL, [10., 10., .01], opening=opening, gripper_offset_m=[0,.0027,0])
        else:
            g = geometry
            bottom, axis = np.array(g['bottom_center_m']), np.array(g['axis'])
            if attached is not None:
                from eye_in_hand_toolkit.joint_model import model_pose
                obj=(model_pose(q, guard.CAL['robot_model']) @ attached
                     if sample is None else np.asarray(sample['object'],float))
                bottom, axis = obj[:3,3], obj[:3,2]
                if bottom @ np.array(g['table']['normal']) + g['table']['offset'] < -.002:
                    raise RuntimeError('提起路径使瓶底穿过桌面')
            height = g.get('collision_height_m', g['height_m'])
            center = bottom + axis*height/2
            if scene is not None and attached is not None and hasattr(scene,'move_attached'):
                scene.move_attached(center,axis)
            else:
                scene = Scene(guard.CAL, [*center[:2], g['radius_m']], opening=opening,
                              can_center_z=center[2], can_axis=axis, can_height=height+.004,
                              gripper_offset_m=[0,.0027,0],
                              can_radius_margin=g.get('planning_object_margin_m',.004),
                              obstacles=(g.get('scene_obstacles',[]) if g.get('scene_obstacles_enabled',True) else ()),
                              attached_geometry=g if attached is not None else None,
                              neighbor_opening_sweep_m=g.get('neighbor_opening_sweep_m'),
                              camera_target_check_enabled=g.get('camera_target_collision_check_enabled',True))
        options={'stop_on_first':True} if stop_on_first else {}
        if sample is not None:options['kinematics']=sample
        check=getattr(scene,'check_path_pose',scene.check)
        result = check(q, allowed_can_contacts=contacts,**options)
        require_clear_path(result)


from piper_gripper.opening import OpeningCommands


class Controller(OpeningCommands, ObservationTilt):
    """Audited CAN writer; nominal limits, live feedback, bounded trajectory."""
    max_speed_percent = 10
    arrival_tolerance_mdeg = 300

    def __init__(self, camera, stop, run, speed=5, motion='smooth'):
        if (isinstance(speed, bool) or not isinstance(speed, (int, np.integer))
                or not 1 <= speed <= self.max_speed_percent):
            raise ValueError(f'本流程速度参数限于整数 1–{self.max_speed_percent}%')
        if motion not in ('smooth', 'step'): raise ValueError('运动模式必须是 smooth 或 step')
        super().__init__(camera, stop, lambda e: print(e['message'], flush=True))
        self.run, self.speed, self.active_segment = run, speed, None
        self.motion = motion
        self.pose_guard = None
        # Opt-in, task-specific guard for the measured trajectory. MOVEJ
        # feedback need not follow the synchronous joint interpolation used
        # by the offline planner.
        self.motion_guard = None
        self.endpoint_motion_active = False
        self.joint_feedback_observer = None
        self.endpoint_position_check = True
        self.endpoint_motion_started = False

    def event(self,phase,message,**extra):
        super().event(phase,message,**extra)
        from visualization import publish
        publish(self.run,message,phase=phase)

    def cancel_check(self):
        try:super().cancel_check()
        except RuntimeError as error:
            if self.stopped.is_set():raise StopRequested('收到终端或程序停止请求，已停止后续动作') from error
            raise
        path=self.run/'STOP'
        if path.exists():
            try:request=json.loads(path.read_text())
            except (OSError,ValueError):request={}
            labels={'escape_key':'Esc 键','stop_button':'停止动作按钮','q_key':'Q 键',
                    'close_button':'关闭窗口按钮','window_close':'窗口关闭操作'}
            source=labels.get(request.get('source'),'STOP 文件（旧记录未标明来源）')
            raise StopRequested(f'收到{source}的停止请求，已停止后续动作')

    def check_pose(self, q):
        q = np.asarray(q, float)
        if not self.endpoint_motion_active:
            if self.check_feedback_targets(np.rint(q*1000).astype(int).tolist()) is False:return
            if self.active_segment is not None:
                try:corridor(q,*self.active_segment)
                except RuntimeError as error:
                    check_feedback(self,'path_corridor',True,str(error),getattr(self,'last_feedback_state',None))
                else:check_feedback(self,'path_corridor',False,'',getattr(self,'last_feedback_state',None))
            else:feedback_monitor(self).reset('path_corridor')
            if self.pose_guard is not None:self.pose_guard(q)

    def check_feedback_targets(self, joints_mdeg):
        """Accept only encoder quantisation at a nominal hard boundary.

        Command targets remain subject to the strict ``check_targets`` call in
        ``_go_endpoint``.  Actual feedback may settle a few encoder counts on
        the other side of an exact zero/limit target, so use the same bounded
        0.3-degree envelope as the endpoint arrival check.  This is feedback
        tolerance, never automatic target clipping.
        """
        state=getattr(self,'last_feedback_state',{'joints_mdeg':joints_mdeg})
        return check_live_boundary_feedback(self,{**state,'joints_mdeg':joints_mdeg},self.arrival_tolerance_mdeg)

    def arrival_stable(self, samples, target=None):
        return grasp_joint_window_stable(samples, target, self.arrival_tolerance_mdeg)

    def go(self, target, holding=None, *, retry_stopped_short=True,target_sent_at_s=None):
        """Send one endpoint; permit an opt-in live pose guard during travel.

        Polls still enforce cancellation, fresh feedback, nominal joint limits,
        driver health, gripper holding and a bounded motion timeout. The usual
        endpoint pose guard still runs after arrival. Set retry_stopped_short
        to False for phases that permit exactly one endpoint transmission.
        """
        self.cancel_check()
        try:
            self.endpoint_motion_active = True
            actual = self._go_endpoint(target, holding=holding,
                                       retry_stopped_short=retry_stopped_short,
                                       target_sent_at_s=target_sent_at_s)
        finally:
            self.endpoint_motion_active = False
            self.active_segment = None
        self.check_pose(actual)
        self.confirm_state_feedback(holding=holding,
            initial=getattr(self,'last_feedback_state',{'joints_mdeg':np.rint(actual*1000).astype(int).tolist()}))

    def _go_endpoint(self, target, holding=None, *, retry_stopped_short=True,target_sent_at_s=None):
        position_check = getattr(self, 'endpoint_position_check', True)
        settling_required = getattr(self, 'endpoint_settle_check', True)
        if not position_check or not settling_required:
            retry_stopped_short = False
        q = np.array(self.confirm_state_feedback(holding=holding)['joints_mdeg'])/1000
        target=np.asarray(target,float)
        if target.shape!=(6,) or not np.isfinite(target).all():
            raise ValueError('关节目标必须是六个有限数值')
        check_targets(np.rint(target*1000).astype(int).tolist())
        seed=getattr(self,'_stream_arrival_feedback',None)
        self._stream_arrival_feedback=None
        execution_motion = 'smooth'
        # q is measured feedback and can lie a few encoder counts beyond an
        # exact nominal-boundary target. It is not a new command endpoint.
        endpoints = [target]
        for end in endpoints:
            previous = self.confirm_state_feedback(holding=holding)
            start = np.array(previous['joints_mdeg'])/1000
            command = np.rint(end*1000).astype(int).tolist()
            check_targets(command); self.cancel_check()
            command_time_s = time.time() if target_sent_at_s is None else target_sent_at_s
            if target_sent_at_s is None:
                self.robot.MotionCtrl_2(1,1,self.speed,0)
                self.robot.JointCtrl(*command); self.touched_arm = True
            else:
                retry_stopped_short = False
            self.event('moving', '运动至 ' + str(np.round(end,3).tolist()),
                       target_mdeg=command, motion=execution_motion, speed_percent=self.speed,
                       endpoint_retry_enabled=retry_stopped_short)
            distance = float(max(abs(end-start)))
            motion_observed = (getattr(self, 'endpoint_motion_started', False)
                               or distance < self.arrival_tolerance_mdeg / 1000)
            # Longer continuous moves need time to travel at the same speed.
            # This is a timeout allowance, not a velocity command. A separate
            # no-progress watchdog keeps a stalled long move from waiting it out.
            timeout = min(300., 8. + distance*5/self.speed) if execution_motion == 'smooth' else 8.
            started = time.monotonic(); deadline = started+timeout
            progress_at = started; best_error = float(max(abs(np.array(command)-start*1000)))
            last_send = started; sends = int(target_sent_at_s is None); samples = []; stamps = []
            history=[]
            if (target_sent_at_s is not None and seed is not None
                    and seed.get('target_mdeg')==command and seed.get('states')
                    and 0<=time.time()-seed['states'][-1]['timestamps'][0]<.3):
                history=list(seed['states'])[-32:]
            reused_feedback_samples=len(history)
            recovery = getattr(self,'recover_held_arrival',None)
            failure_reason = 'total_timeout'; arrived = False
            while time.monotonic() < deadline:
                try:
                    s = self.state(holding=holding)
                except (ValueError,RuntimeError) as error:
                    # This is the read-only arrival loop, never the trajectory
                    # stream. No resends or mixing samples across a dropout.
                    if not (recovery and position_check and settling_required and not retry_stopped_short):
                        raise
                    s = recovery(error,previous,command,holding)
                    recovery = None
                    history.clear()
                    reused_feedback_samples = 0
                    if time.monotonic() >= deadline:
                        raise
                previous=s
                self.last_feedback_state=s
                observer = getattr(self,'joint_feedback_observer',None)
                if observer is not None:
                    observer(np.asarray(s['joints_mdeg'],float)/1000)
                if self.motion_guard is not None:
                    self.motion_guard(np.asarray(s['joints_mdeg'],float)/1000)
                error = float(max(abs(np.array(command)-s['joints_mdeg'])))
                if np.any(abs(np.asarray(s['joints_mdeg']) - start * 1000) > [100, 100, 100, 400, 100, 400]):
                    motion_observed = True
                stamp = s['timestamps'][0]
                if not history or stamp > history[-1]['timestamps'][0]:
                    history=(history+[s])[-32:]
                    if best_error-error >= 100:
                        best_error = error; progress_at = time.monotonic()
                window=history[-10:]
                if len(history)>=10:
                    eligible=[item for item in history[:-9]
                              if history[-1]['timestamps'][0]-item['timestamps'][0]>=.4]
                    if eligible:window=[eligible[-1],*history[-9:]]
                samples=[item['joints_mdeg'] for item in window]
                stamps=[item['timestamps'][0] for item in window]
                window_ready = len(samples)==10 and stamps[-1]-stamps[0]>=.4
                row = {'time':time.time(), 'target_mdeg':command,
                       'actual_mdeg':s['joints_mdeg'],
                       'error_mdeg':(np.array(command)-s['joints_mdeg']).tolist(),
                       'elapsed_s':time.monotonic()-started, 'transmissions':sends,
                       'state':s, 'motion':execution_motion, 'timeout_s':timeout,
                       'arrival_tolerance_mdeg':self.arrival_tolerance_mdeg,
                       'position_accuracy_checked':position_check,
                       'settling_required':settling_required,
                       'precollected_feedback_samples':reused_feedback_samples,
                       'motion_observed':motion_observed,
                       'speed_percent':self.speed,
                       'endpoint_retry_enabled':retry_stopped_short}
                with (self.run/'joint_motion.jsonl').open('a') as log:
                    log.write(json.dumps(row)+'\n')
                if settling_required:
                    arrival_ready = (window_ready and (position_check or motion_observed)
                                     and self.arrival_stable(samples, command if position_check else None))
                else:
                    arrival_ready = (position_check and stamp > command_time_s
                                     and error < self.arrival_tolerance_mdeg)
                if arrival_ready:
                    message = ('关节已到位' if not settling_required else
                               '关节已到位并停稳' if position_check else
                               '路径1动作已结束并停稳，不校验目标角度误差')
                    self.event('arrived', message, **row)
                    arrived = True
                    break
                if time.monotonic()-progress_at >= 8:
                    failure_reason = 'no_progress'
                    break
                # Retry only the identical checked endpoint after fresh feedback
                # proves the arm has stopped short. Never add an offset, relax
                # the configured tolerance, or refresh a moving trajectory.
                if (retry_stopped_short and window_ready and self.arrival_stable(samples)
                        and time.monotonic()-last_send>=.75 and sends<4):
                    self.cancel_check()
                    self.robot.MotionCtrl_2(1,1,self.speed,0)
                    self.robot.JointCtrl(*command)
                    sends += 1; last_send = time.monotonic()
                    samples = []; stamps = []
                    self.event('joint_retry','关节停稳但未到位，重发同一目标',
                               target_mdeg=command, transmissions=sends)
                self.wait(.05)
            if not arrived:
                self.motion_failure = {**row, 'recent_samples_mdeg':samples,
                                       'recent_timestamps_s':stamps, 'reason':failure_reason}
                write_json(self.run/'joint_motion_failure.json',self.motion_failure)
                if not position_check:
                    raise RuntimeError('路径1运动未完成或未停稳；未校验目标角度误差，不继续后续动作')
                axis = int(np.argmax(abs(np.array(row['error_mdeg']))))
                requirement = f'各轴误差小于 {self.arrival_tolerance_mdeg/1000:.3f}°'
                if settling_required:
                    requirement += '且停稳'
                raise RuntimeError(f'关节到位超时：J{axis+1} 目标 {command[axis]/1000:.3f}°，'
                                   f'实际 {s["joints_mdeg"][axis]/1000:.3f}°，'
                                   f'误差 {row["error_mdeg"][axis]/1000:.3f}°；'
                                   f'已发送 {sends} 次，要求{requirement}')
        self.active_segment = None
        return np.asarray(s['joints_mdeg']) / 1000

    def before_gripper_open_command(self):
        """Task controllers may discard loaded-hold bookkeeping at release."""


def save_frame(run, name, frame):
    np.savez_compressed(run/(name+'.npz'), **frame)
    cv2.imwrite(str(run/(name+'.png')), frame['color'])


def fail(controller, error):
    if controller.robot is not None: controller.hold_after_stop()
    report = {'error':str(error), 'time':time.time()}
    if isinstance(error,StopRequested):
        report['status']='stopped_by_request'
        try:report['stop_request']=json.loads((controller.run/'STOP').read_text())
        except (OSError,ValueError):pass
    if hasattr(controller,'motion_failure'):report['joint_motion']=controller.motion_failure
    if hasattr(controller,'gripper_failure'):report['gripper_close']=controller.gripper_failure
    if hasattr(error,'vision_evidence'):report['vision']=error.vision_evidence
    if hasattr(error,'association_evidence'):report['association']=error.association_evidence
    if hasattr(error,'release_evidence'):report['release_gripper']=error.release_evidence
    if hasattr(error,'feedback_evidence'):report['feedback_confirmation']=error.feedback_evidence
    elif hasattr(controller,'feedback_failure'):report['feedback_confirmation']=controller.feedback_failure
    if hasattr(error,'planning_report'):
        report['planning']=error.planning_report
        write_json(controller.run/'planning_failure.json',error.planning_report)
    # Capture the current validated frame after holding; no motion or settling
    # loop is needed for a diagnostic image. Preserve the original exception.
    if hasattr(controller.camera_source,'frame'):
        try:
            frame=controller.camera_source.frame()
            save_frame(controller.run,'error_frame',frame)
            report['image']='error_frame.png'
            report['image_timestamp_s']=float(frame['timestamp_s'])
        except Exception as image_error:report['image_error']=str(image_error)
    else:
        report['image_available']=False
        report['image_reason']='本流程使用 NoCamera，不采集或生成现场图片'
    write_json(controller.run/'ERROR.json', report)
    from visualization import publish
    cancelled=isinstance(error,StopRequested)
    publish(controller.run,'停止：'+str(error),error=not cancelled,phase='cancelled' if cancelled else 'stopped')
    if cancelled:
        suffix=''
    elif report.get('image_available') is False:
        suffix='\n请提供 ERROR.json；本次为无相机流程，同目录不会生成图片。'
    else:
        suffix='\n请提供 ERROR.json 和同目录图片。'
    print('停止：',error,suffix,flush=True)
