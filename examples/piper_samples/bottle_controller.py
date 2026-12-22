"""Bottle-only readiness gates between startup, planning and motion."""
import json
import time

import numpy as np

import common
from piper_gripper import sdk
from piper_gripper.motion import preserve_loaded_hold


CAN_STALE='反馈未更新或已过期，请检查 CAN'
GRIPPER_STALE='夹爪反馈过期，请检查 CAN'
def stale_feedback(error):
    return isinstance(error,(ValueError,RuntimeError)) and str(error) in (CAN_STALE,GRIPPER_STALE)


MAX_JOINT_SPEED_PERCENT=18
BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR=1.0
BOTTLE_APPROACH_REFERENCE_SPEED_FACTOR=.60
from piper_gripper.limits import BOTTLE_HOLDING_OPENING_TOLERANCE_MM
PATH_TOLERANCE_DEG=1.0
PATH_RESUME_DEG=.8
PATH_RECOVERY_LIMIT_DEG=2.0
PATH_RECOVERY_TIMEOUT_S=3.0


class StationaryOpening:
    """Resolve small departures while the arm is stationary and the jaws are empty."""
    review_mdeg=np.array([150,150,150,150,150,300])
    stop_mdeg=np.array([300,300,300,300,300,400])

    def __init__(self, anchor, verify):
        self.anchor_mdeg=np.rint(np.asarray(anchor,float)*1000)
        self.verify=verify

    def read(self, arm, read_state):
        # Keep the controller's driver, stop and freshness checks on *every*
        # read. Test the real mesh pose before considering a noisy encoder.
        def sample():
            state=read_state()
            q=np.asarray(state['joints_mdeg'],float)
            if q.shape!=(6,) or not np.isfinite(q).all():
                raise RuntimeError('张爪时关节反馈无效')
            self.verify(q/1000)
            delta=np.abs(q-self.anchor_mdeg)
            # Larger jumps are never debounced. The wrist bound comes from
            # joint_window_stable, which still checks the full arrival window.
            if np.any(delta>=self.stop_mdeg):
                i=int(np.argmax(delta/self.stop_mdeg))
                raise RuntimeError(f'张爪时 J{i+1} 突变 {delta[i]/1000:.3f}°')
            i=int(np.argmax(delta/self.review_mdeg))
            return dict(state=state,timestamps=state['timestamps'],axis=i+1,
                        error_mdeg=float(delta[i]),anchor_mdeg=self.anchor_mdeg.tolist())

        def bad(row):
            return row['error_mdeg'] >= self.review_mdeg[row['axis']-1]

        def detail(row):
            return f"张爪时 J{row['axis']} 偏差 {row['error_mdeg']/1000:.3f}°"

        return common.confirm_feedback(arm,'stationary_opening',sample,bad,detail)['state']


class ApproachOpening:
    """Advance the original opening operation alongside joint feedback reads.

    Both commands run on the existing control thread. Closing this operation
    cannot leave a background CAN writer running after a motion failure.
    """
    def __init__(self,arm,target,on_open=None):
        self.arm=arm
        self.on_open=on_open
        self.result=None
        self.error=None
        self.advancing=False
        self.next_poll=0.
        self.started_at=time.time()
        self.completed_at=None
        self.operation=arm.open_empty_steps(target,effort_mNm=200,
            initial_effort_limit_nm=None,require_arm_stationary=False,settle=False)

    def poll(self):
        if self.error is not None:raise self.error
        if self.operation is None or self.advancing or time.monotonic()<self.next_poll:return
        self.advancing=True
        try:
            try:delay=next(self.operation)
            except StopIteration as done:
                self.operation=None
                self.result=float(done.value)
                self.arm.approach_opening=self.result
                self.completed_at=time.time()
                if self.on_open is not None:self.on_open()
            else:self.next_poll=time.monotonic()+delay
        except BaseException as error:
            self.error=error
            self.close()
            raise
        finally:self.advancing=False

    def finish(self):
        started=time.monotonic()
        if self.result is None:
            self.arm.event('opening_wait','已到预抓取位，等待一次张爪到位反馈后再接近瓶身')
        while self.result is None:
            self.arm.state()
            if self.result is None:self.arm.wait(max(0.,min(.05,self.next_poll-time.monotonic())))
        common.write_json(self.arm.run/'parallel_opening.json',{
            'status':'opened_before_final_approach','started_at':self.started_at,
            'completed_at':self.completed_at,'joined_at':time.time(),
            'wait_before_grasp_s':time.monotonic()-started,
            'opening_feedback_mm':self.result,'stability_required':False,
            'control_policy':'cooperative_single_can_writer'})
        return self.result

    def close(self):
        if self.operation is not None:
            self.operation.close()
            self.operation=None


class PathRecoveryGuard:
    """Allow bounded feedback correction while retaining the issued target.

    Geometry and load checks always run first. Endpoint moves keep their
    existing target; streamed moves freeze their virtual clock while recovering.
    This guard never substitutes a new path or sends a gripper command.
    """
    def __init__(self, arm, start, target, *, phase='joint_stream', safety_check=None):
        self.arm=arm
        self.start=np.asarray(start,float).copy()
        self.target=np.asarray(target,float).copy()
        if (self.start.shape!=(6,) or self.target.shape!=(6,)
                or not np.isfinite([self.start,self.target]).all()):
            raise ValueError('水瓶路径必须包含六轴有限角度')
        self.phase=phase
        self.run=getattr(arm,'run',None)
        self.safety_check=safety_check
        self.recovering=False
        self.started=None

    def __call__(self, actual):
        actual=np.asarray(actual,float)
        if actual.shape!=(6,) or not np.isfinite(actual).all():
            raise ValueError('水瓶路径反馈必须为六轴有限角度')
        if self.safety_check is not None:
            self.safety_check(actual)
        delta=self.target-self.start
        progress=np.clip((actual-self.start)@delta/max(delta@delta,1e-12),0.,1.)
        projected=self.start+progress*delta
        errors=abs(actual-projected)
        deviation=float(np.max(errors))
        now=time.monotonic()
        report={'time':time.time(),'phase':self.phase,'start_deg':self.start.tolist(),
                'target_deg':self.target.tolist(),'actual_deg':actual.tolist(),
                'projected_deg':projected.tolist(),'deviation_deg':errors.tolist(),
                'maximum_deviation_deg':deviation,'joint':int(np.argmax(errors))+1,
                'tolerance_deg':PATH_TOLERANCE_DEG,'resume_deg':PATH_RESUME_DEG,
                'recovery_limit_deg':PATH_RECOVERY_LIMIT_DEG,
                'recovery_timeout_s':PATH_RECOVERY_TIMEOUT_S,
                'elapsed_recovery_s':0. if self.started is None else now-self.started}
        if common.feedback_trip(self,'path_recovery_limit',deviation>PATH_RECOVERY_LIMIT_DEG+1e-9,
                getattr(self.arm,'last_feedback_state',None)):
            report['feedback_confirmation']=common.feedback_monitor(self).last_report
            self.record('hard_stop',report,failure=True)
            raise RuntimeError(f'水瓶路径偏移 {deviation:.3f}° 超过 2° 恢复上限')
        if self.recovering and now-self.started>=PATH_RECOVERY_TIMEOUT_S:
            self.record('timeout',report,failure=True)
            raise RuntimeError(f'水瓶路径偏移未在 3 秒内恢复，当前偏移 {deviation:.3f}°')
        if self.recovering and deviation<=PATH_RESUME_DEG+1e-9:
            self.record('resumed',report)
            self.arm.event('path_recovered','路径偏移已回到 0.8° 内，恢复推进')
            self.recovering=False;self.started=None
        elif self.recovering:
            self.record('waiting',report)
        elif deviation>PATH_TOLERANCE_DEG+1e-9:
            self.recovering=True;self.started=now
            self.record('waiting',report)
            self.arm.event('path_recovery','路径偏移超过 1°，保持当前目标，等待最多 3 秒恢复')
        return not self.recovering

    def record(self,status,report,*,failure=False):
        report={**report,'status':status}
        with (self.arm.run/'path_recovery.jsonl').open('a') as stream:
            stream.write(json.dumps(report,ensure_ascii=False)+'\n')
        if failure:
            common.write_json(self.arm.run/'path_recovery_failure.json',report)


def fresh_bottle_state(arm,holding=None):
    refresh=getattr(arm,'require_fresh_feedback_after_pause',None)
    return refresh(holding=holding) if refresh is not None else arm.state(holding=holding)


def endpoint_checks_only(arm):
    return getattr(arm,'bottle_motion_checks','continuous')=='endpoint_only'


def zero_view_speed_limit(arm_only):
    """Keep the original cap on routes that prepare or monitor the gripper."""
    return 7 if arm_only else 5


def go_bottle_observation(arm,target,holding=None,*,checked_zero_start=False):
    """Move to an observation angle on a quintic curve, then confirm arrival."""
    previous=getattr(arm,'endpoint_settle_check',True)
    arm.endpoint_settle_check=False
    try:
        sent_at_s=stream_bottle_fixed_time(arm,target,holding=holding,speed_factor=1.,
                                           live_motion_guard=True,motion_purpose='observation',
                                           **({'checked_zero_start':True} if checked_zero_start else {}))
        return arm.go(target,holding=holding,target_sent_at_s=sent_at_s)
    finally:
        arm.endpoint_settle_check=previous


def bottle_approach_duration(distance,speed_percent,speed_factor=BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR):
    """Scale the established time curve uniformly, including short segments.

    The SDK's percentage is sent separately to MotionCtrl_2. Preserve the
    existing numeric timing convention without treating degrees/s as percent.
    A factor of 0.60 reproduces the previous two-second minimum and timing.
    """
    if (isinstance(speed_factor,bool) or not np.isfinite(speed_factor)
            or not .25<=speed_factor<=1.):
        raise ValueError('水瓶连续轨迹速度系数必须在 0.25–1.0')
    reference=max(2.,1.875*distance/(BOTTLE_APPROACH_REFERENCE_SPEED_FACTOR*speed_percent))
    return reference*BOTTLE_APPROACH_REFERENCE_SPEED_FACTOR/speed_factor


def observation_duration(distance,speed_percent):
    # The last two observation moves reached 35°/s at 18% and 21°/s at 9%.
    # Keep the quintic command below those measured peaks while tapering to rest.
    return max(1.5,1.875*distance/(1.5*speed_percent))


def timeopt_execution_clock(path,times,*,speed_limit_deg_s,minimum_duration_s):
    path=np.asarray(path,float);times=np.asarray(times,float)
    if len(times)!=len(path) or times[0]!=0 or np.any(np.diff(times)<=0):
        raise ValueError('TimeOpt 时间戳与轨迹采样不匹配')
    raw_duration=float(times[-1])
    raw_peak_speed=float(np.max(abs(np.diff(path,axis=0))/np.diff(times)[:,None]))
    duration=max(raw_duration,minimum_duration_s,raw_duration*raw_peak_speed/speed_limit_deg_s)
    time_scale=duration/raw_duration
    return duration,time_scale,raw_peak_speed/time_scale


def stream_bottle_fixed_time(arm,target,holding=None,*,speed_factor=BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR,command_period_s=.04,
                            trajectory=None,duration_s=None,trajectory_times_s=None,
                            live_motion_guard=False,motion_purpose='approach',checked_zero_start=False):
    """Advance the six-axis joint line without feedback-dependent clock changes.

    State reads retain stop/CAN/drive/gripper health checks. Geometry and path
    acceptance are deferred to the caller's endpoint check. Unlike the legacy
    feedback-paced stream, encoder lag cannot hold or slow this clock.
    An explicit duration lets a caller budget a multi-segment approach without
    changing the SDK speed cap. Omitting it preserves bottle timing.
    """
    from gbag_motion import profile_target
    if (isinstance(command_period_s,bool) or not np.isfinite(command_period_s)
            or not .01<=command_period_s<=.10):
        raise ValueError('水瓶连续轨迹指令周期必须在 10–100 ms')
    # Validate before any state access or command transmission.
    bottle_approach_duration(0.,arm.speed,speed_factor)
    if duration_s is not None and (isinstance(duration_s,bool)
            or not np.isfinite(duration_s) or duration_s<=0):
        raise ValueError('连续轨迹指定时长必须为正有限秒数')
    target=np.asarray(target,float)
    if target.shape!=(6,) or not np.isfinite(target).all():
        raise ValueError('关节目标必须是六个有限数值')
    target_mdeg=np.rint(target*1000).astype(int)
    common.check_targets(target_mdeg.tolist())
    target=target_mdeg/1000
    previous_active=arm.endpoint_motion_active
    try:
        # Engine.state/check_pose must not run geometry or PathRecoveryGuard
        # from inside the health read. The endpoint caller owns acceptance.
        arm.endpoint_motion_active=True
        initial,_=common.confirm_feedback_validation(arm,'bottle_stream_start_boundary',
            lambda:arm.state(holding=holding),lambda s:common.check_boundary_feedback(s['joints_mdeg']))
        common.check_live_boundary_feedback(arm,initial)
        if live_motion_guard and arm.motion_guard is not None:
            arm.motion_guard(np.asarray(initial['joints_mdeg'],float)/1000)
        start=np.asarray(initial['joints_mdeg'],float)/1000
        if checked_zero_start:
            # Fixed, separately checked nominal path. Never copy a boundary
            # feedback sample into the first command, or clip a command.
            limit=zero_view_speed_limit(getattr(arm,'arm_only_observation',False))
            if (motion_purpose!='observation' or not live_motion_guard or trajectory is not None
                    or trajectory_times_s is not None or arm.speed>limit or np.max(abs(start))>.05):
                raise ValueError('实际反馈不在已验证的观察路径零位起点')
            common.check_boundary_feedback(initial['joints_mdeg'],tolerance_mdeg=1)
            start=np.zeros(6)
        distance=float(np.max(abs(target-start)))
        if trajectory is not None:
            path=np.asarray(trajectory,float).copy();path[0]=start;path[-1]=target
            path_progress=np.r_[0.,np.cumsum(np.max(abs(np.diff(path,axis=0)),axis=1))]
            distance=float(path_progress[-1])
        if distance<.15:return
        if trajectory_times_s is not None:
            path_times=np.asarray(trajectory_times_s,float)
            raw_duration=float(path_times[-1])
            duration,time_scale,peak_path_speed=timeopt_execution_clock(
                path,path_times,speed_limit_deg_s=speed_factor*arm.speed,
                minimum_duration_s=bottle_approach_duration(0.,arm.speed,speed_factor))
        else:
            duration=((observation_duration(distance,arm.speed) if motion_purpose=='observation'
                       else bottle_approach_duration(distance,arm.speed,speed_factor))
                      if duration_s is None else float(duration_s))
            time_scale=BOTTLE_APPROACH_REFERENCE_SPEED_FACTOR/speed_factor
            if duration_s is not None:
                time_scale=duration/bottle_approach_duration(distance,arm.speed,
                                                           BOTTLE_APPROACH_REFERENCE_SPEED_FACTOR)
            peak_path_speed=1.875*distance/duration
        arm.active_segment=(start.copy(),target.copy())
        arm.cancel_check();arm.robot.MotionCtrl_2(1,1,arm.speed,0)
        arm.event('streaming',('按五次曲线平滑移动至观察位；到位后检查姿态'
                               if motion_purpose=='observation' else '按固定时间曲线连续接近；到段末检查姿态'),
                  target_mdeg=target_mdeg.tolist(),speed_percent=arm.speed,
                  minimum_duration_s=duration,command_period_s=command_period_s,
                  trajectory_speed_factor=speed_factor,clock_policy='monotonic_wall_time',
                  trajectory_time_scale=time_scale,planned_peak_path_speed_deg_s=peak_path_speed,
                  timing_policy=('curobo_timeopt_scaled' if trajectory_times_s is not None else
                                 'observation_quintic' if motion_purpose=='observation' else 'fixed_quintic'),
                  timeopt_raw_duration_s=raw_duration if trajectory_times_s is not None else None,
                  intermediate_arrival_checks=False,intermediate_tracking_guard=False,
                  intermediate_geometry_checks=live_motion_guard,
                  validation_policy='continuous_motion_guard' if live_motion_guard else 'endpoint_only',
                  motion_purpose=motion_purpose)
        started=time.monotonic();state=initial
        # Buffered diagnostics avoid a flush on every setpoint. Schedule against
        # absolute deadlines so reading/logging time is not added to each tick.
        with (arm.run/'joint_stream.jsonl').open('a') as log:
            while True:
                arm.cancel_check()
                now=time.monotonic()
                # Compare absolute deadlines: subtracting a nonzero start can
                # round just below duration even after the final deadline.
                elapsed=duration if now>=started+duration else max(0.,now-started)
                if trajectory is None:point=profile_target(start,target,elapsed,duration)
                elif trajectory_times_s is not None:
                    along=elapsed/time_scale
                    point=np.array([np.interp(along,path_times,path[:,axis]) for axis in range(6)])
                    index=min(len(path)-2,max(0,int(np.searchsorted(path_times,along,side='right'))-1))
                    arm.active_segment=(path[index],path[index+1])
                else:
                    along=float(profile_target(np.array([0.]),np.array([distance]),elapsed,duration)[0])
                    point=np.array([np.interp(along,path_progress,path[:,axis]) for axis in range(6)])
                    index=min(len(path)-2,max(0,int(np.searchsorted(path_progress,along,side='right'))-1))
                    arm.active_segment=(path[index],path[index+1])
                command=np.rint(point*1000).astype(int)
                common.check_targets(command.tolist())
                arm.robot.JointCtrl(*command.tolist());arm.touched_arm=True
                sent_at_s=time.time()
                log.write(json.dumps({'time':time.time(),'final_target_mdeg':target_mdeg.tolist(),
                    'command_mdeg':command.tolist(),'actual_mdeg':state['joints_mdeg'],
                    'state':state,'path_time_s':elapsed,'duration_s':duration,
                    'elapsed_s':now-started,'clock_policy':'monotonic_wall_time',
                    'command_period_s':command_period_s,'trajectory_speed_factor':speed_factor,
                    'trajectory_time_scale':time_scale,'planned_peak_path_speed_deg_s':peak_path_speed,
                    'intermediate_arrival_checks':False,'intermediate_tracking_guard':False,
                    'intermediate_geometry_checks':live_motion_guard,'motion_purpose':motion_purpose,
                    'tracking_hold':False,
                    'path_recovery_active':False,'command_error_budget_deg':None})+'\n')
                if elapsed>=duration:break
                # If a tick was late, skip missed deadlines rather than sending
                # a burst of catch-up commands or resetting the time curve.
                now=time.monotonic()
                tick=int(np.floor((now-started)/command_period_s+1e-9))+1
                deadline=started+min(duration,tick*command_period_s)
                remaining=deadline-now
                if remaining>0:arm.wait(remaining)
                state=arm.state(holding=holding)
                common.check_live_boundary_feedback(arm,state)
                if live_motion_guard and arm.motion_guard is not None:
                    arm.motion_guard(np.asarray(state['joints_mdeg'],float)/1000)
        return sent_at_s
    finally:
        arm.endpoint_motion_active=previous_active
        arm.active_segment=None


class BottleController(common.Controller):
    max_speed_percent = MAX_JOINT_SPEED_PERCENT
    holding_opening_tolerance_mm = BOTTLE_HOLDING_OPENING_TOLERANCE_MM

    def __init__(self, camera, stop, run, speed=18, motion='smooth'):
        super().__init__(camera, stop, run, speed, motion)
        self._stream_path_guard=None
        self._stream_path_key=None
        self.bottle_approach_speed_factor=BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR
        self.bottle_hold_command=None
        self.approach_opening_task=None
        self.bottle_capture_stability_checks=False

    def start_approach_opening(self,target,on_open=None):
        self.approach_opening=None
        self.approach_opening_task=ApproachOpening(self,target,on_open)
        # Verify the existing range/feedback preconditions and issue the first
        # opening command before leaving. Do not wait for jaw travel/settling.
        self.approach_opening_task.poll()

    def finish_approach_opening(self):
        task=self.approach_opening_task
        if task is None:return self.approach_opening
        try:return task.finish()
        finally:
            task.close()
            self.approach_opening_task=None

    def cancel_approach_opening(self):
        task=getattr(self,'approach_opening_task',None)
        if task is not None:
            task.close()
            self.approach_opening_task=None

    def state(self,open_required=False,holding=None):
        task=getattr(self,'approach_opening_task',None)
        # A changing width is intentional during opening. Once accepted, keep
        # the original fixed-opening check even within the same trajectory.
        if task is not None and task.result is not None and holding is None:
            holding=task.result
        guard=getattr(self,'additional_scene_check',None)
        if isinstance(guard,StationaryOpening):
            read=super().state
            state=guard.read(self,lambda:read(open_required=open_required,holding=holding))
        else:
            state=super().state(open_required=open_required,holding=holding)
            if guard is not None:guard(np.asarray(state['joints_mdeg'],float)/1000)
        if task is not None:task.poll()
        return state

    def before_gripper_open_command(self):
        # Preserve the load on failed prechecks; discard only when opening starts.
        self.bottle_hold_command=None

    def hold_after_stop(self):
        hold=getattr(self,'bottle_hold_command',None)
        if hold is None:return super().hold_after_stop()
        # The shared empty-gripper stop changes the jaw command to 100 mNm.
        # Keep the last bounded loaded hold instead of weakening a held bottle.
        touched=self.touched_grip;self.touched_grip=False
        try:super().hold_after_stop()
        finally:self.touched_grip=touched
        path=self.run/'stop_hold.json'
        evidence=json.loads(path.read_text())
        evidence['gripper_hold_mode']='preserve_bounded_bottle_hold'
        try:
            if self.touched_arm and not evidence.get('arm_hold_sent'):
                raise RuntimeError('关节保持未确认，保留原夹爪命令')
            preserve_loaded_hold(self, hold)
            evidence.update(gripper_hold_sent=True,gripper_hold_command=hold)
        except Exception as error:
            evidence['gripper_hold_not_confirmed']=str(error)
        common.write_json(path,evidence)

    def check_pose(self,q):
        if self.endpoint_motion_active:
            return
        q=np.asarray(q,float)
        if self.check_feedback_targets(np.rint(q*1000).astype(int).tolist()) is False:return
        # Transfer/home install a combined geometry/load/path guard. Do not
        # precede it with the shared runtime's stricter 0.8-degree corridor.
        if self.pose_guard is not None:
            self.pose_guard(q)
        if self.active_segment is not None and not isinstance(self.pose_guard,PathRecoveryGuard):
            start,target=self.active_segment
            key=(tuple(start),tuple(target))
            if self._stream_path_guard is None or key!=self._stream_path_key:
                self._stream_path_guard=PathRecoveryGuard(self,start,target)
                self._stream_path_key=key
            self._stream_path_guard(q)
        else:
            self._stream_path_guard=None;self._stream_path_key=None

    def grip(self):
        return sdk.feedback(self.robot, stale=GRIPPER_STALE)

    def wait_for_connection_feedback(self):
        # The old fixed 1.2-second sleep raced camera/SDK startup. Wait for a
        # normal state read, including camera/gripper readiness, instead.
        return self.require_fresh_feedback_after_pause(timeout_s=10.,startup=True)

    def require_fresh_feedback_after_pause(self,holding=None,timeout_s=1.2,*,startup=False):
        maximum=15. if startup else 2.
        if not np.isfinite(timeout_s) or not .3<=timeout_s<=maximum:
            raise ValueError('反馈就绪等待时限无效')
        started=time.monotonic();attempts=0;last_error=None
        while True:
            self.cancel_check();attempts+=1
            try:
                state=self.state(holding=holding)
                report={'status':'fresh','stage':'startup' if startup else 'after_pause',
                        'attempts':attempts,'elapsed_s':time.monotonic()-started,
                        'timestamps':state['timestamps'],'maximum_feedback_age_s':.3,
                        'motion_commanded':False}
                self._save_feedback_report(report)
                return state
            except (ValueError,RuntimeError) as error:
                message=str(error)
                retry=stale_feedback(error)
                if startup and not getattr(self.camera_source,'failed',False):
                    retry=retry or message in ('相机正在启动','相机帧已过期，请检查连接',
                                              '关节尚未全部使能')
                if not retry:
                    self._save_feedback_report({'status':'rejected','attempts':attempts,
                        'stage':'startup' if startup else 'after_pause',
                        'error':message,'elapsed_s':time.monotonic()-started,
                        'motion_commanded':False})
                    raise
                last_error=error
            if attempts==1:
                self.event('feedback_wait','等待相机和 CAN 新鲜反馈就绪'
                           if startup else '计算完成，等待 CAN 新鲜反馈后再继续')
            if time.monotonic()-started>=timeout_s:
                report={'status':'timeout','stage':'startup' if startup else 'after_pause',
                        'attempts':attempts,'elapsed_s':time.monotonic()-started,
                        'error':str(last_error),'maximum_feedback_age_s':.3,
                        'motion_commanded':False}
                # Preserve which timestamp group was missing/old, instead of
                # leaving only the generic CAN error and a startup image error.
                try:
                    state=common.read_state(self.robot)
                    report['last_state']=state
                    report['feedback_ages_s']=[time.time()-stamp for stamp in state['timestamps']]
                except Exception as diagnostic_error:
                    report['diagnostic_error']=str(diagnostic_error)
                self._save_feedback_report(report)
                raise RuntimeError(f'在 {timeout_s:g} 秒内未等到就绪反馈，未发送运动：{last_error}') from last_error
            self.wait(.02)

    def _save_feedback_report(self,report):
        common.write_json(self.run/'can_feedback_refresh.json',report)
        with (self.run/'can_feedback_refresh.jsonl').open('a') as stream:
            stream.write(json.dumps({'time':time.time(),**report},ensure_ascii=False)+'\n')

    def capture(self):
        self.require_fresh_feedback_after_pause()
        if self.bottle_capture_stability_checks:
            return super().capture()
        return self._capture_depth_only()

    def _capture_depth_only(self):
        """Keep five-frame depth support without testing image or joint motion."""
        from grasp_depth import depth_support
        from grasp_engine import PROFILE
        started=time.monotonic();wall_started=time.time()
        frames=[];joints=[]
        while len(frames)<5:
            self.cancel_check()
            if time.monotonic()-started>=3.:
                raise RuntimeError('RGB-D 采图未取得五张持续更新的新帧')
            frame=self.camera_source.frame()
            stamp=float(frame['timestamp_s'])
            if stamp>=wall_started and (not frames or stamp>float(frames[-1]['timestamp_s'])):
                state=self.state()
                frames.append(frame)
                joints.append(state['joints_mdeg'])
            if len(frames)<5:self.wait(self.timing.poll_s)
        result={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in frames[-1].items()}
        result['depth']=np.median([x['depth'] for x in frames],axis=0)
        result.update(depth_support(frames))
        # Associate the returned color/depth sample with the latest measured
        # pose; averaging angles would assume the removed stationary gate.
        result['joint_deg']=np.asarray(joints[-1],float)/1000
        result['joint_span_mdeg']=np.ptp(joints,axis=0)
        result['minimum_depth_m']=PROFILE['minimum_depth_m']
        result['capture_elapsed_s']=np.array(time.monotonic()-started)
        result['capture_policy']=np.array('depth_only')
        result['capture_stability_checked']=np.array(False)
        result['capture_frame_count']=np.array(len(frames))
        self.event('capture_ready','RGB-D 采图完成',elapsed_s=float(result['capture_elapsed_s']),
                   frames=len(frames),stability_checked=False)
        return result,result['joint_deg']

    def go(self,target,holding=None,*,retry_stopped_short=True,target_sent_at_s=None):
        self.require_fresh_feedback_after_pause(holding=holding)
        sent_options=({'target_sent_at_s':target_sent_at_s} if target_sent_at_s is not None else {})
        if not endpoint_checks_only(self):
            return super().go(target,holding=holding,retry_stopped_short=retry_stopped_short,**sent_options)
        guard=self.motion_guard
        previous_pose=self.pose_guard
        def endpoint_guard(actual):
            if previous_pose is not None:previous_pose(actual)
            if guard is not None and guard is not previous_pose:guard(actual)
        self.motion_guard=None
        self.pose_guard=endpoint_guard
        try:
            return super().go(target,holding=holding,retry_stopped_short=retry_stopped_short,**sent_options)
        finally:
            self.motion_guard=guard
            self.pose_guard=previous_pose


class SynchronizedBottleController(BottleController):
    """Bottle controller for operations that require a shared joint clock.

    The normal ``endpoint`` controller now uses the same bounded stream for
    the bottle approach.  This subclass remains the explicit synchronized
    profile used by replay and full-cycle callers.
    """
    synchronized_motion=True

    def recover_held_arrival(self,error,previous,command,holding):
        """One read-only refresh at the final, already stationary high-table hold."""
        if (not stale_feedback(error) or holding is None
                or getattr(self,'high_table_scene',None) is None or not self.bottle_hold_command):
            raise error
        from bottle_high_table_geometry import VIEW
        target=np.asarray(command)
        def at_target(s):
            return (s.get('motion_status')==0 and
                    np.max(abs(target-s['joints_mdeg']))<self.arrival_tolerance_mdeg)
        stamps=np.asarray(previous['timestamps'],float)
        ages=time.time()-stamps
        if (not np.array_equal(target,np.rint(VIEW*1000)) or not at_target(previous)
                or stamps.shape!=(3,) or not np.all((ages>=0)&(ages<.6))):
            raise error
        self.cancel_check()
        self.wait(.02)
        state=self.require_fresh_feedback_after_pause(holding=holding,timeout_s=.3)
        if not at_target(state) or not np.all(np.asarray(state['timestamps'])>stamps):
            raise error
        self.event('held_arrival_refresh','持瓶终点短时反馈过期，重新收集完整停稳窗口',
                   reason=str(error),motion_commanded=False)
        return state

    def go(self,target,holding=None,*,retry_stopped_short=True,target_sent_at_s=None):
        from bottle_pick import stream_bottle_approach
        if target_sent_at_s is not None:
            return super().go(target,holding=holding,retry_stopped_short=False,
                              target_sent_at_s=target_sent_at_s)
        if endpoint_checks_only(self):
            try:
                stream_bottle_approach(self,target,holding=holding)
                return super().go(target,holding=holding,retry_stopped_short=False)
            finally:
                self.active_segment=None
        previous_pose=self.pose_guard
        previous_motion=self.motion_guard

        def checked_pose(actual):
            # Some endpoint callers install only motion_guard. Preserve it
            # while the stream polls state/check_pose, as well as at arrival.
            if previous_pose is not None:previous_pose(actual)
            if previous_motion is not None and previous_motion is not previous_pose:
                previous_motion(actual)

        self.pose_guard=checked_pose
        try:
            stream_bottle_approach(self,target,holding=holding)
            # The streamed target is already reached. Keep the established
            # fresh-feedback/stationary endpoint acceptance before closing or
            # releasing, rather than issuing another independently paced leg.
            return super().go(target,holding=holding,retry_stopped_short=False)
        finally:
            self.pose_guard=previous_pose
            self.active_segment=None
