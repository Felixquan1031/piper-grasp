"""Feedback-paced interpolation for PiPER's independently rate-limited axes."""
import json
import time
import numpy as np
from feedback_confirmation import check_feedback, confirm_feedback, confirm_feedback_validation


TRACKING_PAUSE_DEG = 1.5
MAX_TRACKING_PAUSE_DEG = 2.
TRACKING_RESUME_DEG = .75
TRACKING_STALL_S = 3.
TRACKING_PAUSE_CONFIRM_S = .08
# The quintic profile's peak velocity is this fraction of the controller's
# configured speed.  Bottle approach overrides it with a slower value because
# the observed J2/J3 feedback latency otherwise causes short pause/resume
# cycles, while the generic gbag profile keeps its established setting.
TRAJECTORY_SPEED_FACTOR = .75
DEFAULT_COMMAND_PERIOD_S = .02


def check_boundary_feedback(values,tolerance_mdeg=300):
    """Accept encoder quantisation at a hard limit, never an out-of-range goal."""
    from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
    values=np.asarray(values,int)
    if values.shape!=(6,):raise ValueError('需要六轴完整反馈')
    bad=[str(i+1) for i,(q,(low,high)) in enumerate(zip(values,LIMITS_MDEG))
         if q<low-tolerance_mdeg or q>high+tolerance_mdeg]
    if bad:
        raise ValueError('关节 '+', '.join(bad)+f' 反馈超出名义范围超过 {tolerance_mdeg} mdeg，已停止运动')


def profile_target(start,target,elapsed,duration):
    u=float(np.clip(elapsed/duration,0.,1.))
    s=u*u*u*(10.+u*(-15.+6.*u))
    return start+(target-start)*s


def stream_to_landmark(arm,target,holding=None,*,tracking_pause_deg=TRACKING_PAUSE_DEG,
                       tracking_resume_deg=TRACKING_RESUME_DEG,
                       wrist_tracking_allowance_deg=0.,command_error_budget_deg=None,
                       trajectory_speed_factor=TRAJECTORY_SPEED_FACTOR,
                       command_period_s=DEFAULT_COMMAND_PERIOD_S,duration_s=None,
                       joint_path_deg=None,state_check=None):
    from common import check_targets
    limits=np.asarray([tracking_pause_deg,tracking_resume_deg],float)
    if (not np.isfinite(limits).all() or not .05<=tracking_resume_deg<tracking_pause_deg
            or tracking_pause_deg>MAX_TRACKING_PAUSE_DEG):
        raise ValueError('连续轨迹跟随阈值必须满足 0.05° <= 恢复阈值 < 暂停阈值 <= 2°')
    if (not np.isfinite(wrist_tracking_allowance_deg)
            or not 0<=wrist_tracking_allowance_deg<=.15):
        raise ValueError('J4/J6 跟随量化余量必须在 0–0.15°')
    if (not np.isfinite(trajectory_speed_factor)
            or not .25<=trajectory_speed_factor<=TRAJECTORY_SPEED_FACTOR):
        raise ValueError('连续轨迹速度系数必须在 0.25–0.75')
    if (isinstance(command_period_s,bool) or not np.isfinite(command_period_s)
            or not .01<=command_period_s<=.10):
        raise ValueError('连续轨迹指令周期必须在 10–100 ms')
    if duration_s is not None and (isinstance(duration_s,bool) or not np.isfinite(duration_s)
                                  or not 2.<=duration_s<=300.):
        raise ValueError('指定连续轨迹时长必须在 2–300 秒')
    pause_limits=np.full(6,tracking_pause_deg);resume_limits=np.full(6,tracking_resume_deg)
    pause_limits[[3,5]]+=wrist_tracking_allowance_deg
    resume_limits[[3,5]]+=wrist_tracking_allowance_deg
    if command_error_budget_deg is not None:
        if (not np.isfinite(command_error_budget_deg)
                or not max(pause_limits)<command_error_budget_deg<=.5):
            raise ValueError('连续目标误差预算必须大于各轴暂停阈值且不超过 0.5°')
    if wrist_tracking_allowance_deg and command_error_budget_deg is None:
        raise ValueError('腕部量化余量必须同时配置连续目标误差预算')
    target=np.rint(np.asarray(target,float)*1000)/1000
    check_targets(np.rint(target*1000).astype(int).tolist())
    initial,_=confirm_feedback_validation(arm,'stream_start_boundary',lambda:arm.state(holding=holding),
        lambda s:check_boundary_feedback(s['joints_mdeg']))
    if state_check is not None:state_check(initial)
    start=np.asarray(initial['joints_mdeg'],float)/1000
    distance=float(max(abs(target-start)))
    path=None;path_lengths=None
    if joint_path_deg is not None:
        path=np.asarray(joint_path_deg,float)
        if path.ndim!=2 or path.shape[1:]!=(6,) or not 2<=len(path)<=30000 or not np.isfinite(path).all():
            raise ValueError('原路返回轨迹必须包含至少两个有限六轴点')
        path=np.rint(path*1000)/1000
        for point in path:check_targets(np.rint(point*1000).astype(int).tolist())
        initial=confirm_feedback(arm,'recorded_return_start',lambda:arm.state(holding=holding),
            lambda s:np.max(abs(np.asarray(s['joints_mdeg'],float)/1000-path[0]))>.3+1e-9,
            '释放后关节已离开记录轨迹起点，未执行原路返回',initial=initial)
        start=np.asarray(initial['joints_mdeg'],float)/1000
        if np.max(abs(target-path[-1]))>1e-9:
            raise ValueError('原路返回轨迹终点不是本次返回目标')
        steps=np.max(abs(np.diff(path,axis=0)),axis=1)
        path=path[np.r_[True,steps>0]]
        path_lengths=np.r_[0.,np.cumsum(np.max(abs(np.diff(path,axis=0)),axis=1))]
        distance=float(path_lengths[-1])
    if distance<.15:return
    # Quintic's peak derivative is 1.875. Stay below the observed MOVEJ speed
    # and leave configurable headroom for feedback latency on the approach.
    minimum_duration=1.875*distance/(trajectory_speed_factor*arm.speed)
    duration=max(2.,minimum_duration) if duration_s is None else float(duration_s)
    if path is not None and duration>300.:
        raise ValueError('记录轨迹返回时长超过 300 秒，未发送运动指令')
    if duration+1e-9<minimum_duration:
        raise ValueError('指定轨迹时长超出当前控制器速度配额')
    def trajectory_target(elapsed):
        if path is None:return profile_target(start,target,elapsed,duration)
        progress=float(profile_target(0.,distance,elapsed,duration))
        return np.array([np.interp(progress,path_lengths,path[:,axis]) for axis in range(6)])
    before=time.monotonic();last_tick=before;trajectory_time=0.
    last_command=np.rint(start*1000).astype(int)
    tracking_pause_since=None
    tracking_over_limit_since=None
    arm.active_segment=(start.copy(),target.copy())
    arm.cancel_check();arm.robot.MotionCtrl_2(1,1,arm.speed,0)
    arm.event('streaming','六轴同步连续运动至 '+str(target.tolist()),
              target_mdeg=np.rint(target*1000).astype(int).tolist(),speed_percent=arm.speed,
              minimum_duration_s=duration,intermediate_arrival_checks=False,
              requested_duration_s=duration_s,
              intermediate_tracking_guard=True,tracking_pause_deg=tracking_pause_deg,
              tracking_resume_deg=tracking_resume_deg,
              wrist_tracking_allowance_deg=wrist_tracking_allowance_deg,
              command_error_budget_deg=command_error_budget_deg,
              trajectory_speed_factor=trajectory_speed_factor,
              command_period_s=command_period_s,
              path_profile='recorded_joint_polyline' if path is not None else 'joint_line',
              recorded_path_points=0 if path is None else len(path))
    with (arm.run/'joint_stream.jsonl').open('a') as log:
        while trajectory_time<duration:
            state=arm.state(holding=holding)
            if state_check is not None:state_check(state)
            try:check_boundary_feedback(state['joints_mdeg'])
            except ValueError as error:
                check_feedback(arm,'joint_feedback_boundary',True,str(error),state)
            else:check_feedback(arm,'joint_feedback_boundary',False,'',state)
            now=time.monotonic()
            actual=np.asarray(state['joints_mdeg'],float)/1000
            tracking_error=abs(last_command/1000-actual)
            pause_limit=(resume_limits if tracking_pause_since is not None else pause_limits)
            over_limit=bool(np.any(tracking_error>pause_limit+1e-9))
            if tracking_pause_since is None:
                if over_limit:
                    if tracking_over_limit_since is None:
                        tracking_over_limit_since=now
                    tracking_paused=bool(
                        now-tracking_over_limit_since>=TRACKING_PAUSE_CONFIRM_S)
                else:
                    tracking_over_limit_since=None
                    tracking_paused=False
            else:
                tracking_paused=over_limit
            # A single over-limit sample is a normal feedback lag on this
            # controller, especially for J5.  Do not freeze the trajectory
            # for that one sample: the command-error budget below limits the
            # next setpoint and slows the shared clock without a visible
            # stop-start twitch.  Only a confirmed pause or a path-recovery
            # guard is allowed to hold the clock.
            path_recovery_active=any(bool(getattr(guard,'recovering',False)) for guard in (
                getattr(arm,'pose_guard',None),getattr(arm,'motion_guard',None),
                getattr(arm,'_stream_path_guard',None)))
            # Generic callers without an error budget retain the conservative
            # immediate hold.  Bottle approach supplies a bounded 0.48°
            # command budget, so its isolated encoder lag is absorbed by the
            # common clock instead of becoming a visible twitch.
            tracking_hold=(tracking_paused or path_recovery_active or
                           (over_limit and command_error_budget_deg is None))
            blocked_axis=int(np.argmax(tracking_error/pause_limit))
            if tracking_paused:
                if tracking_pause_since is None:
                    tracking_pause_since=now
                    arm.event('tracking_wait','关节跟随暂时落后，保持当前插补目标等待同步',
                              maximum_error_deg=float(np.max(tracking_error)),
                              joint=blocked_axis+1,
                              pause_confirm_s=TRACKING_PAUSE_CONFIRM_S)
                # A task-specific path recovery owns its bounded timeout;
                # do not cut that window short with an older tracking timer.
                if path_recovery_active:
                    tracking_pause_since=now
                if now-tracking_pause_since>=TRACKING_STALL_S:
                    report={'time':time.time(),'final_target_deg':target.tolist(),
                            'held_command_deg':(last_command/1000).tolist(),
                            'actual_deg':actual.tolist(),'tracking_error_deg':tracking_error.tolist(),
                            'maximum_allowed_deg':float(pause_limits[blocked_axis]),
                            'pause_limits_deg':pause_limits.tolist(),
                            'resume_limits_deg':resume_limits.tolist(),
                            'blocked_joint':blocked_axis+1,
                            'wrist_tracking_allowance_deg':wrist_tracking_allowance_deg,
                            'stall_seconds':now-tracking_pause_since}
                    from common import write_json
                    write_json(arm.run/'joint_stream_tracking_failure.json',report)
                    raise RuntimeError(f"连续轨迹关节 {blocked_axis+1} 跟随停滞，"
                                       f"误差 {tracking_error[blocked_axis]:.3f}°；已停止推进目标")
            else:
                tracking_pause_since=None
                # Keep a still-over-limit sample long enough to complete the
                # confirmation window.  Only a fresh in-limit sample clears
                # the pending confirmation timer.
                if not over_limit:
                    tracking_over_limit_since=None
            # A delayed geometry check must not create a large position jump.
            # Slow the virtual clock instead of advancing on stale feedback.
            if not tracking_hold:
                proposed=min(duration,trajectory_time+
                             min(command_period_s,max(0.,now-last_tick)))
                if command_error_budget_deg is not None:
                    def within_budget(t):
                        candidate=np.rint(trajectory_target(t)*1000)/1000
                        return bool(np.max(abs(candidate-actual))<=command_error_budget_deg+1e-9)
                    if not within_budget(proposed):
                        # Slow only the common virtual clock; do not clamp
                        # individual axes off the collision-checked path.
                        low,high=trajectory_time,proposed
                        for _ in range(18):
                            middle=(low+high)/2
                            if within_budget(middle):low=middle
                            else:high=middle
                        proposed=low
                trajectory_time=proposed
            last_tick=now
            command=(last_command if tracking_hold else
                     np.rint(trajectory_target(trajectory_time)*1000).astype(int))
            check_targets(command.tolist());arm.cancel_check()
            arm.robot.JointCtrl(*command.tolist());arm.touched_arm=True
            last_command=command
            log.write(json.dumps({'time':time.time(),'final_target_mdeg':np.rint(target*1000).astype(int).tolist(),
                'command_mdeg':command.tolist(),'actual_mdeg':state['joints_mdeg'],
                'state':state,'path_time_s':trajectory_time,'duration_s':duration,
                'elapsed_s':now-before,'intermediate_arrival_checks':False,
                'intermediate_tracking_guard':True,'tracking_paused':tracking_paused,
                'tracking_hold':tracking_hold,
                'path_recovery_active':path_recovery_active,
                'tracking_pause_deg':tracking_pause_deg,
                'tracking_resume_deg':tracking_resume_deg,
                'tracking_pause_confirm_s':TRACKING_PAUSE_CONFIRM_S,
                'wrist_tracking_allowance_deg':wrist_tracking_allowance_deg,
                'command_error_budget_deg':command_error_budget_deg,
                'trajectory_speed_factor':trajectory_speed_factor,
                'path_profile':'recorded_joint_polyline' if path is not None else 'joint_line',
                'tracking_error_deg':tracking_error.tolist()})+'\n');log.flush()
            if now-before>3*duration+20:raise RuntimeError('连续轨迹执行超时')
            arm.wait(command_period_s)
