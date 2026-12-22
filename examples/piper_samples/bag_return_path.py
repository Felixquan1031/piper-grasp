"""Shared bag/bottle placement capture and measured joint-polyline return."""
import time

import numpy as np

from common import StopRequested, check_targets, confirm_feedback, confirm_joint_feedback, path1_motion_policy, write_json
from eye_in_hand_toolkit.planning_limits import require_planned_j5


class PlacementTrace:
    def __init__(self, path1, release, *, check_path1_position=True, j5_upper_only=False):
        if type(check_path1_position) is not bool:
            raise ValueError('路径1位置检查策略必须是布尔值')
        self.path1 = np.rint(np.asarray(path1, float) * 1000) / 1000
        self.release = np.rint(np.asarray(release, float) * 1000) / 1000
        self.started = time.monotonic()
        self.samples = []
        self.check_path1_position = check_path1_position
        self.j5_upper_only = j5_upper_only

    def record(self, joint_deg):
        values = np.asarray(joint_deg, float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError('放置轨迹缺少有效的六轴反馈')
        self.samples.append({'elapsed_s': time.monotonic() - self.started,
                             'joint_deg': (np.rint(values * 1000) / 1000).tolist()})

    def report(self):
        return {'source': 'measured_placement_joint_feedback', 'sample_count': len(self.samples),
                'path1_deg': self.path1.tolist(), 'release_target_deg': self.release.tolist(),
                'samples': self.samples, 'geometry_checked': False,
                'path1_position_accuracy_checked':self.check_path1_position}

    def reverse_plan(self):
        points = np.asarray([sample['joint_deg'] for sample in self.samples], float)
        if not 3 <= len(points) <= 30000:
            raise RuntimeError('放置反馈轨迹不足，不能确认原路返回；保持停位，不释放')
        if ((self.check_path1_position and np.max(abs(points[0] - self.path1)) > .3 + 1e-9) or
                np.max(abs(points[-1] - self.release)) > .3 + 1e-9):
            raise RuntimeError('放置反馈轨迹端点与本单路径1/释放点不一致')
        times = np.asarray([sample['elapsed_s'] for sample in self.samples])
        if not np.isfinite(times).all() or np.any(np.diff(times) < 0) or np.any(np.diff(times) > .35):
            raise RuntimeError('放置反馈轨迹存在超过 350 ms 的采样间断，未允许释放')
        for point in points:
            check_targets(np.rint(point * 1000).astype(int).tolist())
        require_planned_j5(points,'放置原路返回轨迹',upper_only=self.j5_upper_only)
        reverse = points[::-1].tolist()
        if self.check_path1_position and not np.array_equal(points[0], self.path1):
            reverse.append(self.path1.tolist())
        target = self.path1 if self.check_path1_position else points[0]
        return {'profile': 'reverse_recorded_placement_feedback',
                'source_file': 'placement_outbound_path.json',
                'start_deg': reverse[0], 'target_deg': target.tolist(),
                'nominal_path1_deg':self.path1.tolist(),
                'j5_upper_only': self.j5_upper_only,
                'path1_position_accuracy_checked':self.check_path1_position,
                'joint_path_deg': reverse, 'outbound_sample_count': len(points),
                'max_feedback_gap_s': .35, 'geometry_checked': False,
                'object_attached_after_release': False,
                'timing_policy': 'retimed_at_home_speed_with_live_tracking_guard',
                'nominal_path1_tail_max_deg': .3 if self.check_path1_position else 0.}


def execute_reverse_return(arm, plan, config):
    from bottle_resume_release import _empty_gripper_check, configured_home_speed
    from gbag_motion import stream_to_landmark

    target = np.asarray(plan['target_deg'], float)
    position_check = plan.get('path1_position_accuracy_checked', True)
    if type(position_check) is not bool:
        raise ValueError('原路返回位置检查策略无效')
    upper_only=plan.get('j5_upper_only',False)
    require_planned_j5(plan['joint_path_deg'],'放置原路返回轨迹',upper_only=upper_only)
    require_planned_j5([target],'放置返回目标',upper_only=upper_only)
    previous = (arm.speed, arm.active_segment, arm.endpoint_motion_active, arm.motion_guard,
                getattr(arm,'joint_feedback_observer',None))
    started = time.monotonic()
    report = {'status': 'failed', 'profile': plan['profile'],
              'source_file': plan['source_file'], 'target_deg': target.tolist(),
              'position_accuracy_checked':position_check,
              'geometry_checked': False, 'intermediate_arrival_checks': False}
    try:
        arm.cancel_check()
        arm.require_fresh_feedback_after_pause()
        _empty_gripper_check(arm, config)
        arm.speed = configured_home_speed(config)
        report['speed_percent'] = arm.speed
        arm.event('returning', '释放完成，沿本次放置反馈轨迹反向返回路径1')
        arm.endpoint_motion_active = True
        stream_to_landmark(arm, target, joint_path_deg=plan['joint_path_deg'],
                           tracking_pause_deg=config.get('tracking_pause_deg', 2.),
                           tracking_resume_deg=config.get('tracking_resume_deg', 1.),
                           state_check=lambda state: _empty_gripper_check(arm, config, confirm=False))
        arm.endpoint_motion_active = False
        _empty_gripper_check(arm, config)
        arm.motion_guard = lambda joint_deg: _empty_gripper_check(arm, config, confirm=False)
        arm.joint_feedback_observer = arm.motion_guard
        if position_check:
            arm.go(target, retry_stopped_short=False)
        else:
            with path1_motion_policy(arm, motion_started=True):
                arm.go(target, retry_stopped_short=False)
        state=arm.state()
        if position_check:
            state=confirm_joint_feedback(arm,target,.3,
                '原路返回后路径1六轴未到位，不继续回零',initial=state)
        actual = np.asarray(state['joints_mdeg'], float) / 1000
        _empty_gripper_check(arm, config)
        report.update(status='path1_reached' if position_check else 'path1_motion_completed',
                      actual_deg=actual.tolist())
        return report
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        (arm.speed, arm.active_segment, arm.endpoint_motion_active, arm.motion_guard,
         arm.joint_feedback_observer) = previous
        report['elapsed_s'] = time.monotonic() - started
        write_json(arm.run / 'placement_return_result.json', report)


class RecordedReturnRoute:
    """Reverse the measured path, with optional overlap at the start of homing."""
    def __init__(self, path, velocities, *, blend_path1=False):
        from motion_transitions import MAX_ACCELERATION_DEG_S2, MAX_JERK_DEG_S3
        path = np.asarray(path, float)
        step = np.max(abs(np.diff(path, axis=0)), axis=1)
        self.path = path[np.r_[True, step > 0]]
        self.progress = np.r_[0., np.cumsum(step[step > 0])]
        self.points = np.asarray([path[0], path[-1], np.zeros(6)])
        distances = np.asarray([self.progress[-1], np.max(abs(path[-1]))])
        self.leg_durations = np.maximum.reduce([
            np.full(2, .25), 1.875 * distances / velocities,
            np.sqrt(5.774 * distances / MAX_ACCELERATION_DEG_S2),
            np.cbrt(60. * distances / MAX_JERK_DEG_S3),
        ])
        reverse, home = self.leg_durations
        self.overlap_s = 0.
        self.blend_checked = False
        self.blend_fallback_reason = None
        if blend_path1 and np.all(distances > 0.):
            # Up to one degree of the recorded polyline may overlap the home leg.
            self.overlap_s = min(.85, .25 * reverse, .32 * home,
                                 reverse * np.cbrt(.1 / distances[0]))
            u = self.overlap_s / self.leg_durations
            rates = 30. * distances / self.leg_durations * (u * (1. - u))**2
            scale = max(1., rates.sum() / max(velocities),
                        np.sqrt(np.sum(5.774 * distances / self.leg_durations**2) / MAX_ACCELERATION_DEG_S2),
                        np.cbrt(np.sum(60. * distances / self.leg_durations**3) / MAX_JERK_DEG_S3))
            self.leg_durations *= scale
            self.overlap_s *= scale
            self.overlap_rate = float(rates.sum() / scale)
        self.home_start = self.leg_durations[0] - self.overlap_s
        self.times = np.asarray([0., self.leg_durations[0], self.home_start + self.leg_durations[1]])
        self.duration=float(self.times[-1])

    def _fractions_at(self, elapsed):
        u = np.clip((elapsed - np.array([0., self.home_start])) / self.leg_durations, 0., 1.)
        return u**3 * (10. - 15. * u + 6. * u*u)

    def at(self, elapsed):
        reverse, home = self._fractions_at(elapsed)
        progress = self.progress[-1] * reverse
        recorded = np.asarray([np.interp(progress, self.progress, axis) for axis in self.path.T])
        return recorded - home * self.points[1]

    def report(self):
        from motion_transitions import COMMAND_PERIOD_S
        return {'profile':'recorded_return_then_home','waypoints_deg':self.points.tolist(),
                'waypoint_times_s':self.times.tolist(),'duration_s':self.duration,
                'recorded_path_points':len(self.path),'recorded_path_preserved':not self.overlap_s,
                'path1_overlap_s':self.overlap_s,'path1_blend_checked':self.blend_checked,
                'path1_blend_fallback_reason':self.blend_fallback_reason,
                'segment_time_profile':'quintic','intermediate_settling_required':False,
                'command_period_s':COMMAND_PERIOD_S}


def prepare_bag_return(plan, config, cancel, *, backend=None):
    from bag_release_entry import transfer_scene_config
    from bounded_table import BoundedTable
    from go_zero import make_home_scene

    def check_samples(samples):
        scene_config = transfer_scene_config(config)
        if backend is not None:
            return backend.observation_path(samples, scene_config, cancel=cancel)['samples']
        scene = make_home_scene(scene_config['actual_max_opening_m'], table_geometry=BoundedTable(scene_config))
        rows = []
        for point in samples:
            cancel()
            rows.append(scene.check(point))
        return rows

    return prepare_return_blend(plan, config, cancel, check_samples)


def prepare_return_blend(plan, config, cancel, check_samples):
    """Check the changed section near path1 and keep the recorded route on rejection."""
    from bottle_resume_release import configured_home_speed

    path = plan['joint_path_deg']
    velocities = [.75 * configured_home_speed(config), 72.]
    route = RecordedReturnRoute(path, velocities, blend_path1=True)
    if not route.overlap_s:
        return route
    intervals = max(1, int(np.ceil(route.overlap_s * route.overlap_rate / .5)))
    times = np.linspace(route.home_start, route.leg_durations[0], intervals + 1)
    samples = np.asarray([route.at(t) for t in times])
    try:
        require_planned_j5(samples, '回零路径1过渡', upper_only=plan.get('j5_upper_only', False))
        for point in samples:
            cancel()
            check_targets(np.rint(point * 1000).astype(int).tolist())
        rows = check_samples(samples)
        if len(rows) != len(samples):
            raise RuntimeError('回零过渡的几何检查未返回全部采样')
        for row in rows:
            if row['problems']:
                raise RuntimeError('回零过渡未通过几何检查：' + ', '.join(row['problems']))
    except StopRequested:
        raise
    except (ValueError, RuntimeError) as error:
        route = RecordedReturnRoute(path, velocities)
        route.blend_fallback_reason = str(error)
        return route
    route.times[1] = times[np.argmin(np.max(abs(samples - route.points[1]), axis=1))]
    route.blend_checked = True
    progress = route.progress[-1] * route._fractions_at(route.home_start)[0]
    plan['clearance_joint_path_deg'] = np.vstack([route.path[route.progress < progress], samples]).tolist()
    return route


def execute_reverse_return_home(arm,plan,config,*,label='bag_return_home',tracking_limit_deg=None,
                                prepared_route=None):
    """Follow the recorded return then zero on one clock, without a path1 gate."""
    from bottle_resume_release import (_empty_gripper_check,close_empty_at_home,
                                       configured_home_speed,FIXED_WAYPOINT_PROFILE)
    from motion_transitions import execute_route
    path=np.asarray(plan['joint_path_deg'],float)
    require_planned_j5(path,'放置原路返回轨迹',upper_only=plan.get('j5_upper_only',False))
    for point in path:
        check_targets(np.rint(point*1000).astype(int).tolist())
    target=np.asarray(plan['target_deg'],float)
    if np.max(abs(target-path[-1]))>1e-9:
        raise ValueError('原路返回轨迹终点不是本次返回目标')
    old_speed=arm.speed
    speed=configured_home_speed(config)
    started=time.monotonic()
    report={'status':'failed','profile':plan['profile'],'source_file':plan['source_file'],
            'target_deg':target.tolist(),'position_accuracy_checked':False,
            'geometry_checked':False,'intermediate_arrival_checks':False,
            'continuous_home_transition':True,'speed_percent':speed}
    passed=[]
    try:
        arm.cancel_check()
        state=arm.require_fresh_feedback_after_pause()
        confirm_feedback(arm,'recorded_return_start',lambda:arm.state(),
            lambda state:np.max(abs(np.asarray(state['joints_mdeg'],float)/1000-path[0]))>.3+1e-9,
            '释放后关节已离开记录轨迹起点，未执行原路返回',initial=state)
        _empty_gripper_check(arm,config)
        arm.speed=speed
        route=prepared_route if prepared_route is not None else RecordedReturnRoute(path,[.75*speed,72.])
        def passage(index,q):
            if index==0:
                passed.append(np.asarray(q).copy())
                report.update(status='path1_motion_completed',actual_deg=passed[0].tolist(),
                              elapsed_s=time.monotonic()-started)
                write_json(arm.run/'placement_return_result.json',report)
        arm.event('returning','沿本次实测放置折线返回路径1，随后连续回零')
        actual=execute_route(arm,[target,np.zeros(6)],prepared_route=route,
            state_check=lambda state:_empty_gripper_check(arm,config,confirm=False)['status']=='clear',
            on_waypoint=passage,label=label,
            feedback_progress_budget_deg=1.5 if tracking_limit_deg is None else tracking_limit_deg,
            slow_without_holding=tracking_limit_deg is None)
        closed=None
        if config['bottle_transfer'].get('close_gripper_after_home',False):
            closed=close_empty_at_home(arm,config,home_verified=True)
        home={'status':'zero_reached','profile':FIXED_WAYPOINT_PROFILE,
              'actual_deg':actual.tolist(),'return_joint_deg':target.tolist(),
              'return_actual_deg':passed[0].tolist(),'path1_position_accuracy_checked':False,
              'gripper_kept_open':closed is None,'gripper_closed':closed is not None,
              'gripper_home':closed,'retreat_raise_m':0.,'speed_percent':speed,
              'path_planned':False,'geometry_checked':False,'continuous_home_transition':True}
        write_json(arm.run/'home_result.json',home)
        return report,home
    except Exception as error:
        report.update(status='failed',error=str(error),elapsed_s=time.monotonic()-started)
        raise
    finally:
        arm.speed=old_speed
        write_json(arm.run/'placement_return_result.json',report)
