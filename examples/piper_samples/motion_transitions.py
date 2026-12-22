"""Continuous six-joint routes between task stops. Importing never opens CAN."""
import json
import math
import time
from functools import partial

import numpy as np


COMMAND_PERIOD_S = .04
MAX_ACCELERATION_DEG_S2 = 90.
MAX_JERK_DEG_S3 = 360.


class JointRoute:
    """C2 quintics through exact waypoints, with no per-joint overshoot.

    Adjacent segments share velocity and zero acceleration at their junction.
    A joint that reverses direction has zero junction velocity; other joints
    can pass through. Bounds apply to commanded derivatives, not measured
    hardware acceleration. Geometry callers certify the actual curved route.
    """

    def __init__(self, points, velocity_limits, *, blend=True, durations=None,
                 waypoint_speed_factor=1.):
        self.points = np.asarray(points, float)
        limits = np.asarray(velocity_limits, float)
        if (self.points.ndim != 2 or self.points.shape[1:] != (6,)
                or len(self.points) < 2 or not np.isfinite(self.points).all()):
            raise ValueError('连续路线必须包含至少两个有限六轴点')
        if limits.ndim == 0:
            limits = np.full((len(self.points)-1, 6), float(limits))
        elif limits.shape == (len(self.points)-1,):
            limits = np.repeat(limits[:, None], 6, axis=1)
        if limits.shape != (len(self.points)-1, 6) or not np.isfinite(limits).all() or np.any(limits <= 0):
            raise ValueError('连续路线速度上限必须为正有限数')
        self.velocity_limits = limits
        self.blend = bool(blend)
        if not np.isfinite(waypoint_speed_factor) or not 0. < waypoint_speed_factor <= 1.:
            raise ValueError('途经点速度系数必须为0–1内的正有限数')
        self.waypoint_speed_factor = waypoint_speed_factor
        delta = np.diff(self.points, axis=0)
        if durations is None:
            self.durations = np.maximum(.25, 1.875*np.max(abs(delta)/limits, axis=1))
        else:
            self.durations = np.asarray(durations, float).copy()
            if (self.durations.shape != (len(delta),) or not np.isfinite(self.durations).all()
                    or np.any(self.durations <= 0)):
                raise ValueError('连续路线各段时长必须为正有限秒数')
        # Segment retiming keeps the local speed choices. A final uniform
        # scaling is homogeneous in time and guarantees all derivative bounds.
        for _ in range(4):
            self._coefficients()
            factors = self._time_factors()
            if max(factors) <= 1.+1e-9:
                break
            self.durations *= np.maximum(1., factors)*1.000001
        self._coefficients()
        factor = max(self._time_factors())
        if factor > 1.:
            self.durations *= factor*1.000001
            self._coefficients()
        self.times = np.r_[0., np.cumsum(self.durations)]
        self.duration = float(self.times[-1])

    def _coefficients(self):
        slope = np.diff(self.points, axis=0)/self.durations[:, None]
        velocity = np.zeros_like(self.points)
        if self.blend and len(self.points) > 2:
            same = slope[:-1]*slope[1:] > 0
            velocity[1:-1] = self.waypoint_speed_factor*np.where(same, np.sign(slope[:-1])*
                np.minimum(abs(slope[:-1]), abs(slope[1:])), 0.)
        dt = self.durations[:, None]
        a, b = self.points[:-1], self.points[1:]
        v0, v1 = velocity[:-1]*dt, velocity[1:]*dt
        # Monotone Bernstein controls remain between each pair of endpoints.
        self.controls = np.stack([a, a+v0/5, a+2*v0/5,
                                  b-2*v1/5, b-v1/5, b], axis=1)
        c = self.controls
        self.power = np.stack([c[:, 0], 5*(c[:, 1]-c[:, 0]),
            10*(c[:, 2]-2*c[:, 1]+c[:, 0]),
            10*(c[:, 3]-3*c[:, 2]+3*c[:, 1]-c[:, 0]),
            5*(c[:, 4]-4*c[:, 3]+6*c[:, 2]-4*c[:, 1]+c[:, 0]),
            c[:, 5]-5*c[:, 4]+10*c[:, 3]-10*c[:, 2]+5*c[:, 1]-c[:, 0]], axis=1)

    def derivative_peaks(self, order):
        result = np.zeros((len(self.durations), 6))
        for index, coefficients in enumerate(self.power):
            derivative = np.polynomial.polynomial.polyder(coefficients, order, axis=0)
            extremum = np.polynomial.polynomial.polyder(derivative, axis=0)
            for axis in range(6):
                roots = np.polynomial.polynomial.polyroots(extremum[:, axis])
                candidates = [0., 1., *[float(r.real) for r in roots
                    if abs(r.imag) < 1e-8 and 0 < r.real < 1]]
                result[index, axis] = max(abs(np.polynomial.polynomial.polyval(
                    candidates, derivative[:, axis])))/self.durations[index]**order
        return result

    def _time_factors(self):
        velocity = np.max(self.derivative_peaks(1)/self.velocity_limits, axis=1)
        acceleration = np.sqrt(np.max(self.derivative_peaks(2), axis=1)/MAX_ACCELERATION_DEG_S2)
        jerk = np.cbrt(np.max(self.derivative_peaks(3), axis=1)/MAX_JERK_DEG_S3)
        return np.maximum.reduce([velocity, acceleration, jerk])

    def at(self, elapsed, derivative=0):
        index = min(len(self.durations)-1, max(0, int(np.searchsorted(self.times, elapsed, side='right'))-1))
        u = float(np.clip((elapsed-self.times[index])/self.durations[index], 0., 1.))
        coefficients = np.polynomial.polynomial.polyder(self.power[index], derivative, axis=0)
        return np.polynomial.polynomial.polyval(u, coefficients)/self.durations[index]**derivative

    def samples(self, spacing=.5):
        """Yield (segment index, pose), with <= spacing maximum joint travel."""
        if not np.isfinite(spacing) or spacing<=0:
            raise ValueError('连续路线碰撞采样间隔必须为正有限数')
        for index, coefficients in enumerate(self.power):
            u=0.;point=self.points[index].copy()
            yield index,point
            while u<1.:
                end=self.points[index+1]
                if np.max(abs(end-point))<=spacing:
                    yield index,end.copy()
                    break
                low,high=u,1.
                # Every axis is monotone on this segment. Thus a bounded
                # endpoint increment bounds the whole intervening curve; no
                # dense repeated samples at its slow ends are necessary.
                for _ in range(24):
                    middle=(low+high)/2
                    value=np.polynomial.polynomial.polyval(middle,coefficients)
                    if np.max(abs(value-point))<=spacing:low=middle
                    else:high=middle
                u=low;point=np.polynomial.polynomial.polyval(u,coefficients)
                yield index,point

    def report(self):
        return {'profile': 'c2_six_joint_route', 'waypoints_deg': self.points.tolist(),
                'waypoint_times_s': self.times.tolist(), 'duration_s': self.duration,
                'blended': self.blend, 'maximum_velocity_deg_s': self.derivative_peaks(1).tolist(),
                'waypoint_speed_factor': self.waypoint_speed_factor if self.blend else 0.,
                'maximum_acceleration_deg_s2': self.derivative_peaks(2).tolist(),
                'maximum_jerk_deg_s3': self.derivative_peaks(3).tolist(),
                'intermediate_settling_required': False,
                'command_period_s': COMMAND_PERIOD_S}


def prepare_route(start, targets, velocities, *, cancel=lambda: None, check_pose=None,
                  check_route=None, durations=None, waypoint_speed_factor=1.):
    """Certify the curve before sending anything; retain straight legs if needed."""
    import common
    from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
    start=np.asarray(start,float)
    common.check_boundary_feedback(np.rint(start*1000).astype(int).tolist())
    # This is only the existing 0.3-degree encoder-boundary tolerance; requested
    # endpoints remain strict. Do not send an out-of-range encoder noise value.
    bounds=np.asarray(LIMITS_MDEG,float)/1000
    nominal_start=np.clip(start,bounds[:,0],bounds[:,1])
    points = np.vstack([nominal_start, targets])
    for point in points:
        common.check_targets(np.rint(point*1000).astype(int).tolist())
    route = JointRoute(points, velocities, durations=durations,
                       waypoint_speed_factor=waypoint_speed_factor)
    def verify(value):
        cancel()
        if check_route is not None:
            check_route(value)
            cancel()
        if check_pose is not None:check_pose(start,0)
        for index, pose in value.samples():
            cancel()
            if check_pose is not None:
                check_pose(pose, index)
    try:
        verify(route)
    except common.StopRequested:
        raise
    except RuntimeError as error:
        if check_pose is None and check_route is None:
            raise
        if check_route is not None and not hasattr(error, 'collision_joint_deg'):
            raise
        # Never cut an uncertified corner. These C2 legs retain the original
        # joint lines and share one clock, without any dwell at a junction.
        route = JointRoute(points, velocities, blend=False, durations=durations)
        verify(route)
        route.fallback_reason = str(error)
    route.replan_from = partial(prepare_route, targets=points[1:].copy(),
        velocities=route.velocity_limits.copy(), cancel=cancel, check_pose=check_pose,
        check_route=check_route, durations=None if durations is None else np.array(durations, float),
        waypoint_speed_factor=waypoint_speed_factor)
    return route


def execute_route(arm, targets, *, holding=None, velocities=None, speeds=None,
                  check_pose=None, state_check=None, on_waypoint=None, label='route',
                  finalize=None,before_motion=None,before_segment=None,prepared_route=None,
                  feedback_progress_budget_deg=None, slow_without_holding=False):
    """Stream on one clock; routes without intermediate gates can slow without holding."""
    import common
    targets = np.asarray(targets, float)
    if feedback_progress_budget_deg is not None:
        if (isinstance(feedback_progress_budget_deg,bool)
                or not np.isfinite(feedback_progress_budget_deg)
                or not 0 < feedback_progress_budget_deg <= 2.):
            raise ValueError('六轴共同进度的反馈预算必须为0–2度内的正有限数')
    speeds = [arm.speed]*len(targets) if speeds is None else list(speeds)
    velocities = [float(value)*.75 for value in speeds] if velocities is None else velocities
    arm.cancel_check()
    initial = arm.confirm_state_feedback(holding=holding)
    start = np.asarray(initial['joints_mdeg'], float)/1000
    if prepared_route is None:
        route = prepare_route(start, targets, velocities, cancel=arm.cancel_check, check_pose=check_pose)
    else:
        route = prepared_route
        if (np.asarray(route.points[1:]).shape != targets.shape
                or not np.allclose(route.points[1:], targets, rtol=0, atol=1e-9)):
            raise RuntimeError('连续路线与执行目标不匹配，未发送运动')
    replan_from = getattr(route, 'replan_from', None)
    # J4/J6 can report adjacent encoder values up to 0.4 degrees apart at rest.
    start_tolerance = np.array([.3, .3, .3, .4, .3, .4]) if replan_from is not None else .3
    start_replans = 0
    if np.any(abs(np.asarray(route.points[0])-start) > start_tolerance + 1e-9):
        if replan_from is None:
            raise RuntimeError('已记录路线与当前起点不匹配，未发送运动')
        route = replan_from(start)
        start_replans += 1
    if before_motion is not None:
        updated_holding=before_motion()
        if updated_holding is not None:holding=updated_holding
    refresh=getattr(arm,'require_fresh_feedback_after_pause',None)
    if refresh is not None:refresh(holding=holding)
    for attempt in range(4):
        report = route.report()
        if feedback_progress_budget_deg is not None:
            report.update(clock_policy='shared_six_axis_feedback_progress',
                          feedback_progress_budget_deg=feedback_progress_budget_deg,
                          feedback_can_hold=not slow_without_holding,
                          clock_rate_slew_per_s=1.)
        if hasattr(route, 'fallback_reason'):
            report['straight_leg_fallback_reason'] = route.fallback_reason
        if start_replans:
            report['start_replans'] = start_replans
        common.write_json(arm.run/(label+'_trajectory.json'), report)
        initial = arm.confirm_state_feedback(holding=holding)
        start = np.asarray(initial['joints_mdeg'], float)/1000
        if np.all(abs(np.asarray(route.points[0])-start) <= start_tolerance + 1e-9):
            break
        if replan_from is None:
            raise RuntimeError('已记录路线与当前起点不匹配，未发送运动')
        if attempt == 3:
            raise RuntimeError('机械臂起点持续移动，无法完成路线复核')
        route = replan_from(start)
        start_replans += 1
    old_active, old_segment = arm.endpoint_motion_active, arm.active_segment
    old_speed = arm.speed
    sent_at = None
    completed=False
    maximum_feedback_error=0.
    tracking_hold_ticks=0
    started=None
    try:
        arm.endpoint_motion_active = True
        arm.speed = speeds[0]
        arm.robot.MotionCtrl_2(1, 1, arm.speed, 0)
        arm.event('streaming', '连续衔接路线，中间点不停稳等待', route=label,
                  waypoints=len(targets), duration_s=route.duration,
                  command_period_s=COMMAND_PERIOD_S)
        started = time.monotonic()
        previous_tick=started
        path_elapsed=0.
        clock_rate=1.
        progress_at=started
        last_progress_pose=start.copy()
        last_command = np.rint(start*1000).astype(int)
        arrival_history=[]
        waypoint = 1
        active_phase = 0
        with (arm.run/'joint_transition.jsonl').open('a') as log:
            while True:
                arm.cancel_check()
                state = arm.state(holding=holding)
                arm.last_feedback_state = state
                if not arrival_history or state['timestamps'][0]>arrival_history[-1]['timestamps'][0]:
                    arrival_history=(arrival_history+[state])[-32:]
                common.check_live_boundary_feedback(arm, state)
                if state_check is not None:
                    state_check(state)
                observer = getattr(arm, 'joint_feedback_observer', None)
                actual = np.asarray(state['joints_mdeg'], float)/1000
                now=time.monotonic()
                if np.any(abs(actual-last_progress_pose)>[.1,.1,.1,.4,.1,.4]):
                    last_progress_pose=actual.copy();progress_at=now
                elif now-progress_at>=8.:
                    raise RuntimeError('连续路线实测关节8秒没有运动进展，停止后续指令')
                if observer is not None:
                    observer(actual)
                wall_elapsed=max(0.,time.monotonic()-started)
                error=float(np.max(abs(last_command/1000-actual)))
                maximum_feedback_error=max(maximum_feedback_error,error)
                previous_elapsed=path_elapsed
                if feedback_progress_budget_deg is None:
                    elapsed=min(route.duration,wall_elapsed)
                else:
                    # One progress value drives all six joints. Slow the
                    # shared clock towards the lagging joint; never clamp
                    # individual coordinates away from the certified curve.
                    dt=min(.08,max(0.,now-previous_tick))
                    budget=feedback_progress_budget_deg
                    minimum_rate=.35 if slow_without_holding else .05
                    desired_rate=float(np.clip((budget-error)/(.5*budget),minimum_rate,1.))
                    clock_rate+=float(np.clip(desired_rate-clock_rate,-dt,dt))
                    proposed=min(route.duration,path_elapsed+dt*clock_rate)
                    def within(t):
                        candidate=np.rint(route.at(t)*1000)/1000
                        return np.max(abs(candidate-actual))<=budget+1e-9
                    if not slow_without_holding and not within(proposed):
                        low,high=path_elapsed,proposed
                        for _ in range(18):
                            middle=(low+high)/2
                            if within(middle):low=middle
                            else:high=middle
                        proposed=low
                    elapsed=proposed
                    if wall_elapsed>3*route.duration+20.:
                        raise RuntimeError('六轴共同进度执行超时，停止后续动作')
                previous_tick=now
                if route.duration-elapsed < 1e-9:
                    elapsed=route.duration
                path_elapsed=elapsed
                tracking_hold=(feedback_progress_budget_deg is not None
                               and previous_elapsed>0 and elapsed<=previous_elapsed
                               and elapsed<route.duration)
                tracking_hold_ticks+=int(tracking_hold)
                phase=min(len(speeds)-1,max(0,int(np.searchsorted(route.times,elapsed,side='right'))-1))
                if phase>active_phase and before_segment is not None:
                    updated_holding=before_segment(phase)
                    if updated_holding is not None:holding=updated_holding
                active_phase=phase
                if arm.speed!=speeds[phase]:
                    # The shared curve has already slowed to this stage's
                    # budget. Update a genuinely different SDK cap only.
                    arm.speed=speeds[phase]
                    arm.robot.MotionCtrl_2(1,1,arm.speed,0)
                command = np.rint(route.at(elapsed)*1000).astype(int)
                if elapsed >= route.duration:
                    command = np.rint(targets[-1]*1000).astype(int)
                common.check_targets(command.tolist())
                if not np.array_equal(command, last_command):
                    arm.cancel_check()
                    arm.robot.JointCtrl(*command.tolist())
                    arm.touched_arm = True
                    sent_at = time.time()
                    last_command = command.copy()
                log.write(json.dumps({'time': time.time(), 'route': label,
                    'path_time_s': elapsed, 'duration_s': route.duration,
                    'command_mdeg': command.tolist(), 'actual_mdeg': state['joints_mdeg'],
                    'intermediate_settling_required': False,'tracking_hold':tracking_hold,
                    'wall_elapsed_s':wall_elapsed,'clock_rate':clock_rate,
                    'feedback_progress_budget_deg':feedback_progress_budget_deg,
                    'maximum_joint_feedback_error_deg':error})+'\n')
                while waypoint < len(route.times) and elapsed+1e-9 >= route.times[waypoint]:
                    if on_waypoint is not None:
                        on_waypoint(waypoint-1, actual)
                    waypoint += 1
                if elapsed >= route.duration:
                    break
                now = time.monotonic()
                tick = math.floor((now-started)/COMMAND_PERIOD_S+1e-9)+1
                deadline = started+(min(route.duration,tick*COMMAND_PERIOD_S)
                    if feedback_progress_budget_deg is None else tick*COMMAND_PERIOD_S)
                if deadline > now:
                    arm.wait(deadline-now)
        # The final six-axis goal is already on CAN: wait for it, never resend
        # it or restart a speed profile at the stream/arrival boundary.
        receipt=sent_at if sent_at is not None else initial['timestamps'][0]
        arm._stream_arrival_feedback={
            'target_mdeg':np.rint(targets[-1]*1000).astype(int).tolist(),'states':arrival_history}
        if finalize is None:
            common.Controller.go(arm, targets[-1], holding=holding,
                                 retry_stopped_short=False,target_sent_at_s=receipt)
        else:finalize(targets[-1],receipt)
        actual = np.asarray(arm.last_feedback_state['joints_mdeg'], float)/1000
        if state_check is not None:
            ready=state_check(arm.last_feedback_state)
            began=time.monotonic()
            while ready is False:
                arm.cancel_check()
                if time.monotonic()-began>=common.CONFIRMATION_TIMEOUT_S:
                    raise RuntimeError('连续路线终点反馈未完成确认，不进入下一动作')
                arm.wait(.02)
                ready=state_check(arm.state(holding=holding))
        completed=True
        return actual
    finally:
        if feedback_progress_budget_deg is not None and started is not None:
            report.update(execution_status='completed' if completed else 'interrupted',
                          execution_elapsed_s=time.monotonic()-started,
                          maximum_joint_feedback_error_deg=maximum_feedback_error,
                          tracking_hold_ticks=tracking_hold_ticks)
            common.write_json(arm.run/(label+'_trajectory.json'),report)
        arm.speed = old_speed
        arm.endpoint_motion_active = old_active
        arm.active_segment = old_segment
        arm._stream_arrival_feedback=None
