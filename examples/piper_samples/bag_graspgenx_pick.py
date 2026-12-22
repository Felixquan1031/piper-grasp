#!/usr/bin/env python3
"""GPU bag pickup with measured handle candidates or optional GraspGenX poses."""
from __future__ import annotations

from piper_gripper import sdk as jaw_sdk
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

from common import OBSERVATION_POSE_TOLERANCE_DEG, position_only_arrival
import bag_pick as bag
from bag_graspgenx_bridge import (BagCuroboClient, BagGpuBackend, GpuBagScene,
                                 generate_bag_candidates, generate_bag_geometry_candidates,
                                 plan_bag_gpu, DEFAULT_LAB, GRASPGENX_LAB)

np = bag.np
ROOT = bag.ROOT


from piper_gripper.bag import BagApproachOpening as _BagApproachOpening


class BagApproachOpening(_BagApproachOpening):
    def __init__(self, arm, config):
        super().__init__(arm, config, bag.open_before_approach)


class OptimizedBagController(bag.BagController):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.approach_opening_task = None

    def go_observation(self, target):
        """Use a dedicated two-second profile only for the checked zero/view route."""
        from gbag_motion import stream_to_landmark, TRAJECTORY_SPEED_FACTOR
        duration = self.config.get('bag_observe_duration_s', 2.)
        if isinstance(duration, bool) or not np.isfinite(duration) or not 2. <= duration <= 30.:
            raise ValueError('观察位轨迹时长必须在 2–30 秒')
        target = np.asarray(target, float)
        if target.shape != (6,) or not np.allclose(target, bag.configured_observation(self.config),
                                                  rtol=0., atol=1e-6):
            raise ValueError('观察位专用轨迹只允许配置的固定观察位')
        state = self.require_fresh_feedback_after_pause()
        start = np.asarray(state['joints_mdeg'], float)/1000
        if np.max(abs(start)) > OBSERVATION_POSE_TOLERANCE_DEG:
            raise RuntimeError('观察位专用轨迹需要从六轴零位附近启动')
        distance = float(np.max(abs(target-start)))
        # Match the existing quintic timing convention. The SDK percentage
        # remains a separate controller limit, not a calibrated angular speed.
        speed = max(self.speed, int(np.ceil(1.875*distance/(TRAJECTORY_SPEED_FACTOR*duration))))
        if speed > 100:
            raise ValueError('观察位轨迹所需控制器速度超过 100%')
        previous = self.speed, self.active_segment, self.endpoint_motion_active
        started = time.monotonic()
        report = {'status': 'failed', 'requested_duration_s': float(duration),
                  'controller_speed_percent': speed, 'resume_speed_percent': self.speed,
                  'planned_peak_joint_speed_deg_s': 1.875*distance/duration,
                  'tracking_pause_deg': self.config.get('tracking_pause_deg', 2.),
                  'tracking_resume_deg': self.config.get('tracking_resume_deg', 1.)}
        try:
            self.speed = speed
            self.endpoint_motion_active = True
            if self.smooth_motion_transitions:
                from motion_transitions import execute_route, prepare_route
                route=prepare_route(start,[target],report['planned_peak_joint_speed_deg_s'],
                                    cancel=self.cancel_check,durations=[duration])
                stream_started=time.monotonic()
                with position_only_arrival(self):
                    result=execute_route(self,[target],speeds=[speed],prepared_route=route,
                                         label='bag_observation',feedback_progress_budget_deg=1.5,
                                         slow_without_holding=True)
                report.update(clock_policy='shared_six_axis_feedback_progress',
                              trajectory_duration_s=route.duration,
                              stream_elapsed_s=time.monotonic()-stream_started,final_target_reissued=False)
            else:
                stream_to_landmark(self, target, duration_s=duration,
                                   tracking_pause_deg=report['tracking_pause_deg'],
                                   tracking_resume_deg=report['tracking_resume_deg'])
                report['stream_elapsed_s'] = time.monotonic()-started
                self.endpoint_motion_active = False
                result = bag.Controller.go(self, target, retry_stopped_short=False)
            self.cancel_check()
            self.robot.MotionCtrl_2(1, 1, previous[0], 0)
            report['status'] = 'arrived'
            return result
        finally:
            self.speed, self.active_segment, self.endpoint_motion_active = previous
            report['elapsed_s'] = time.monotonic()-started
            bag.write_json(self.run/'observation_motion.json', report)

    def start_approach_opening(self, config):
        self.cancel_approach_opening()
        self.approach_opening_task = BagApproachOpening(self, config)
        self.approach_opening_task.poll()

    def cancel_approach_opening(self):
        task = self.approach_opening_task
        self.approach_opening_task = None
        if task is not None:
            task.close()

    def state(self, open_required=False, holding=None):
        state = super().state(open_required=open_required, holding=holding)
        task = getattr(self, 'approach_opening_task', None)
        if task is not None:
            task.poll()
        return state


def initial_observation_state(arm, run, c, *, execute=False, auto_observe=False):
    skip = (c.get('observe_from_joint_feedback', True) and execute and auto_observe
            and bag.configured_observation(c) is not None)
    if skip:
        state = arm.require_fresh_feedback_after_pause()
        q = np.asarray(state['joints_mdeg'], float)/1000
        bag.write_json(Path(run)/'initial_state.json', {
            'source': 'fresh_joint_feedback', 'state': state, 'joint_deg': q.tolist(),
            'initial_rgbd_capture_skipped': True, 'time': time.time()})
        arm.event('initial_joint_feedback', '使用新鲜关节反馈前往观察位，到位后采集稳定图像')
        return None, q
    frame, q = arm.capture()
    bag.save_frame(run, 'initial', frame)
    return frame, q


from piper_gripper.bag import close_handle_fast


def approach_timing(plan, c):
    """Share a wall-time target across the two existing joint paths.

    Reserve time for the final confirmation (two in the legacy mode) and path
    validation. Scale both quintic clocks equally; never lengthen a short
    approach or alter its waypoints. A zero target restores legacy timing.
    """
    from bottle_controller import bottle_approach_duration
    if plan.get('timeopt_enabled'):
        segments = {}
        for name in ('pregrasp', 'grasp'):
            path = np.asarray(plan[name+'_trajectory_deg'], float)
            times = np.asarray(plan[name+'_trajectory_time_s'], float)
            segments[name] = {'path_distance_deg': float(np.sum(np.max(abs(np.diff(path,axis=0)),axis=1))),
                              'timeopt_duration_s': float(times[-1]),
                              'duration_s': float(times[-1])}
        return {'status': 'planned', 'timing_policy': 'curobo_fast_timeopt',
                'controller_speed_percent': c['approach_speed_percent'],
                'segments': segments,
                'timeopt_trajectory_s': sum(row['duration_s'] for row in segments.values())}
    requested = c.get('bag_approach_duration_s', 7.)
    if (isinstance(requested, bool) or not np.isfinite(requested)
            or not (requested == 0. or 2. <= requested <= 60.)):
        raise ValueError('袋子接近目标时长必须为0或2–60秒')
    factor = c['bag_approach_speed_factor']
    bottle_approach_duration(0., c['approach_speed_percent'], factor)
    segments = {}
    for name in ('pregrasp', 'grasp'):
        path = np.asarray(plan[name+'_trajectory_deg'], float)
        if path.ndim != 2 or path.shape[1] != 6 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError('袋子接近轨迹必须包含至少两个六轴有限姿态')
        distance = float(np.sum(np.max(abs(np.diff(path, axis=0)), axis=1)))
        previous = (bottle_approach_duration(distance, c['approach_speed_percent'], factor)
                    if distance >= .15 else 0.)
        segments[name] = {'path_distance_deg': distance, 'previous_duration_s': previous}
    previous_total = sum(item['previous_duration_s'] for item in segments.values())
    allowance = .5 if c.get('smooth_motion_transitions',False) else 1.
    budget = (requested-allowance)/factor if requested else previous_total
    scale = min(1., budget/previous_total) if previous_total else 1.
    for item in segments.values():
        item['duration_s'] = item['previous_duration_s']*scale
    return {'status': 'planned', 'target_elapsed_s': requested if requested else None,
            'timing_policy': 'shared_approach_budget' if requested else 'legacy',
            'endpoint_confirmation_allowance_s': allowance,
            'controller_speed_percent': c['approach_speed_percent'],
            'trajectory_speed_factor': factor, 'trajectory_time_scale_from_previous': scale,
            'previous_trajectory_s': previous_total,
            'planned_trajectory_s': previous_total*scale, 'segments': segments}


def execute_gpu(arm, frame, mask, g, plan, c, client, stage, geometry_worker):
    try:
        return _execute_gpu(arm, frame, mask, g, plan, c, client, stage, geometry_worker)
    finally:
        cancel = getattr(arm, 'cancel_approach_opening', None)
        if cancel is not None:
            cancel()


def _execute_gpu(arm, frame, mask, g, plan, c, client, stage, geometry_worker):
    from bottle_controller import stream_bottle_fixed_time
    from curobo_bridge import dense_joint_path
    if c.get('recheck_target_before_grasp', False):
        _, q, _ = bag.capture_target_recheck(arm, frame, mask, g, c)
    else:
        state = arm.require_fresh_feedback_after_pause()
        q = np.asarray(state['joints_mdeg'])/1000
        delta = float(np.max(abs(q-np.asarray(g['source_joint_deg']))))
        bag.write_json(arm.run/'target_recheck.json', {'status': 'skipped',
            'reason': 'disabled_by_task_config', 'maximum_joint_delta_deg': delta,
            'new_image_captured': False, 'motion_commanded': False})
    scene = geometry_worker.scene(g, c, np.asarray(plan['T_base_grasp_flange']))
    timing = approach_timing(plan, c)
    approach_started = time.monotonic()
    bag.write_json(arm.run/'approach_motion.json', timing)
    previous_speed = arm.speed
    arm.speed = c['approach_speed_percent']
    try:
        continuous=c.get('smooth_motion_transitions',False)
        if continuous:
            from bag_smooth_motion import build_approach_route
            route,landmarks=build_approach_route(q,plan,c,scene,timing,arm.cancel_check)
        if c.get('bag_parallel_open', True):
            arm.start_approach_opening(c)
        else:
            bag.open_before_approach(arm, c)
        if continuous:
            from motion_transitions import execute_route
            old_pose,old_motion=arm.pose_guard,arm.motion_guard
            arm.pose_guard=arm.motion_guard=None
            def passed(index,actual):
                if index==landmarks['pregrasp']:
                    timing['segments']['pregrasp'].update(
                        elapsed_s=time.monotonic()-approach_started,continuous_passage=True)
                    arm.event('bag_approach_landmark','连续经过预抓取位',landmark='pregrasp',
                              actual_deg=np.asarray(actual).tolist(),continuous_passage=True)
            try:
                with position_only_arrival(arm):
                    actual=execute_route(arm,route.points[1:],prepared_route=route,
                        on_waypoint=passed,label='bag_approach',
                        feedback_progress_budget_deg=c.get('bag_approach_feedback_budget_deg',1.5))
            finally:
                arm.pose_guard,arm.motion_guard=old_pose,old_motion
            scene.check(actual,c['actual_max_opening_m'],contact=True)
            timing['segments']['grasp']['elapsed_s']=(time.monotonic()-approach_started
                -timing['segments']['pregrasp']['elapsed_s'])
            arm.event('bag_approach_landmark','提手夹持位到位',landmark='grasp',
                      actual_deg=actual.tolist(),continuous_passage=False)
        for name, contact in ([] if continuous else (('pregrasp', False), ('grasp', True))):
            segment_started = time.monotonic()
            arm.require_fresh_feedback_after_pause()
            target = np.asarray(plan[name+'_deg'])
            path = np.asarray(plan[name+'_trajectory_deg']).copy()
            actual = np.asarray(arm.state()['joints_mdeg'])/1000
            path[0], path[-1] = actual, target
            bag.require_planned_j5(path, '抓袋接近路径')
            if np.max(path[:, 4]) > c['approach_j5_max_deg']+1e-9:
                raise RuntimeError('接近路径 J5 超过已验证范围')
            if isinstance(scene, GpuBagScene):
                scene.validate(dense_joint_path(path), c['actual_max_opening_m'], contact=contact)
            else:
                for a, b in zip(path[:-1], path[1:]):
                    scene.path(a, b, c['actual_max_opening_m'], arm.cancel_check, contact=contact)
            arm.require_fresh_feedback_after_pause()
            old_pose, old_motion = arm.pose_guard, arm.motion_guard
            arm.pose_guard = arm.motion_guard = None
            try:
                duration = timing['segments'][name]['duration_s']
                stream_bottle_fixed_time(arm, target, speed_factor=c['bag_approach_speed_factor'],
                                         command_period_s=.04, trajectory=path,
                                         duration_s=(duration if duration and
                                             timing['timing_policy']=='shared_approach_budget' else None))
                with position_only_arrival(arm) if contact else nullcontext():
                    arm.go(target, retry_stopped_short=False)
            finally:
                arm.pose_guard, arm.motion_guard = old_pose, old_motion
            actual = np.asarray(arm.state()['joints_mdeg'])/1000
            scene.check(actual, c['actual_max_opening_m'], contact=contact)
            arm.event('bag_approach_landmark', '提手接近阶段到位', landmark=name,
                      actual_deg=actual.tolist(), trajectory_speed_factor=c['bag_approach_speed_factor'],
                      planned_trajectory_s=duration)
            timing['segments'][name]['elapsed_s'] = time.monotonic()-segment_started
        timing['status'] = 'arrived'
    except BaseException as error:
        timing.update(status='failed', error=str(error))
        raise
    finally:
        arm.speed = previous_speed
        timing['elapsed_s'] = time.monotonic()-approach_started
        bag.write_json(arm.run/'approach_motion.json', timing)
    if stage == 'approach':
        bag.publish(arm.run, '已到提手夹持位，夹爪保持张开', phase='approached')
        return
    # No opening coroutine may reissue an open command during closure/lift.
    arm.cancel_approach_opening()
    bag.check_placement_before_close(arm, c)
    q = np.asarray(arm.state()['joints_mdeg'])/1000
    opening_path = np.linspace(0., c['actual_max_opening_m'], 15)
    if isinstance(scene, GpuBagScene):
        scene.validate(np.repeat(q[None], 15, 0), 0., contact=True, opening_path=opening_path)
    else:
        for opening in opening_path:
            arm.cancel_check()
            scene.check(q, opening, contact=True)
    arm.require_open = False
    if c['bag_close_motion'] == 'fast':
        width = close_handle_fast(arm, q, g, c)
    else:
        width = (bag.close_handle_direct(arm, q, g, c) if c.get('close_mode') == 'direct'
                 else bag.close_handle(arm, q, g, c))
    return bag.finish_after_close(arm, frame, mask, g, plan, c, client, q, width, scene)


class OptimizedGeometryWorker:
    def __init__(self, options, cancel):
        self.options, self.cancel = options, cancel
        self.client = self.backend = self.run = self.legacy = None

    def bind(self, run):
        self.run = Path(run)
        if self.client is None:
            self.client = BagCuroboClient(self.run, self.options.curobo_lab,
                                         persistent=self.options.persistent_workers)
            self.backend = BagGpuBackend(self.client, bag.guard.CAL, cancel=self.cancel)
        else:
            if self.client.process is None:
                self.client.run = self.run

    def plan(self, q, g, c, timeout_s, progress=None):
        if self.backend is None:
            raise RuntimeError('袋子 GPU 服务尚未绑定当前识别记录')
        if self.options.candidate_source == 'geometry':
            print('正在从已识别提手生成几何候选，保留 GPU IK 和路径规划…', flush=True)
            candidates, report = generate_bag_geometry_candidates(g, c, q, self.run, self.backend)
        else:
            print('正在为本轮提手实体生成并评分 GraspGenX 候选…', flush=True)
            candidates, report = generate_bag_candidates(g, c, q, self.run, self.backend,
                lab=self.options.graspgenx_lab, planner=self.options.graspgenx_planner,
                num_grasps=self.options.graspgenx_num_grasps, threshold=self.options.graspgenx_threshold,
                persistent=self.options.persistent_workers)
        bag.write_json(self.run/'candidate_generation.json', report)
        plan = plan_bag_gpu(q, g, c, candidates, self.run, self.backend,
            timeout_s=timeout_s, topk=self.options.graspgenx_topk, progress=progress,
            gpu_collision=self.options.gpu_collision)
        plan['candidate_generation_report'] = report
        if self.options.candidate_source == 'graspgenx':
            plan['graspgenx_report'] = report
        return plan

    def scene(self, g, c, pose):
        if self.options.gpu_collision:
            return GpuBagScene(self.backend, g, c, pose)
        return bag.BagScene(g, c, pose)

    def call(self, *args, **kw):
        if self.legacy is None:
            from bag_geometry_worker import GeometryWorker
            self.legacy = GeometryWorker(self.cancel)
        return self.legacy.call(*args, **kw)

    def close(self):
        if self.client is not None:
            self.client.close()
        if self.legacy is not None:
            self.legacy.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument('--candidate-source', choices=['geometry', 'graspgenx'], default='geometry',
                   help='默认使用已识别提手的几何候选；graspgenx恢复模型生成及评分')
    p.add_argument('--graspgenx-lab', type=Path, default=GRASPGENX_LAB)
    p.add_argument('--curobo-lab', type=Path, default=DEFAULT_LAB)
    p.add_argument('--graspgenx-planner', choices=['graspmoe', 'diffusion'], default='graspmoe')
    p.add_argument('--graspgenx-num-grasps', type=int, default=200)
    p.add_argument('--graspgenx-topk', type=int, default=50,
                   help='同一接触高度每批送入规划器的候选数上限')
    # The released discriminator has no calibrated paper-handle threshold.
    # Retain scores for ordering; the original geometric checks admit/reject.
    p.add_argument('--graspgenx-threshold', type=float, default=0.)
    p.add_argument('--persistent-workers', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--gpu-collision', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--gpu-observation', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--persistent-camera', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--observe-from-joint-feedback', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--observe-duration', type=float, default=2.,
                   help='零位到固定观察位的轨迹时长，默认2秒；停稳和采图另计')
    p.add_argument('--parallel-open', action=argparse.BooleanOptionalAction, default=True,
                   help='途中轮询和续发150 mNm张爪；保持袋子不等待张爪到位的设置')
    p.add_argument('--approach-speed-factor', type=float, default=1.)
    p.add_argument('--approach-duration', type=float, default=7.,
                   help='观察位到夹取位的目标总时长，默认7秒；含约1秒原到位确认，0恢复旧计时')
    p.add_argument('--gripper-close-mode', choices=['legacy', 'fast'], default='legacy')
    p.add_argument('--replay-run', type=Path, help='仅重放存档提手点云和标定，不连接相机/CAN')
    p.add_argument('--output', type=Path, help='离线重放输出目录')
    p.add_argument('--config', type=Path, default=bag.CONFIG)
    p.add_argument('--bag-perception',choices=['handles','whole-bag'],
                   help='handles直接检测提手；whole-bag回退到整袋识别')
    return p


def configure(c, options):
    return {**c, 'bag_perception':options.bag_perception or c.get('bag_perception','whole-bag'),
            'approach_j5_max_deg': c.get('approach_j5_max_deg', 50.),
            'bag_approach_speed_factor': options.approach_speed_factor,
            'bag_approach_duration_s': options.approach_duration,
            'bag_close_motion': options.gripper_close_mode,
            'gpu_bag_observation': options.gpu_observation,
            'observe_from_joint_feedback': options.observe_from_joint_feedback,
            'bag_observe_duration_s': options.observe_duration,
            'persistent_camera': options.persistent_camera,
            'bag_parallel_open': options.parallel_open,
            'bag_candidate_source': options.candidate_source,
            'bag_planning_backend': ('handle_geometry_curobo' if options.candidate_source == 'geometry'
                                     else 'graspgenx_curobo'),
            'gpu_bag_collision': options.gpu_collision}


def main(argv=None):
    p = parser()
    options, remaining = p.parse_known_args(argv)
    if '-h' in remaining or '--help' in remaining:
        print(p.format_help())
    if not np.isfinite(options.approach_speed_factor) or not .25 <= options.approach_speed_factor <= 1.:
        p.error('--approach-speed-factor 必须在 0.25–1.0')
    if not np.isfinite(options.approach_duration) or not (options.approach_duration == 0.
            or 2. <= options.approach_duration <= 60.):
        p.error('--approach-duration 必须为0或2–60秒')
    if not np.isfinite(options.observe_duration) or not 2. <= options.observe_duration <= 30.:
        p.error('--observe-duration 必须在 2–30 秒')
    if options.graspgenx_num_grasps < 1 or options.graspgenx_topk < 0:
        p.error('候选采样数量必须大于零，topk 必须非负')
    if not np.isfinite(options.graspgenx_threshold) or not 0. <= options.graspgenx_threshold <= 1.:
        p.error('评分阈值必须在 0–1')
    worker = None
    def factory(cancel):
        nonlocal worker
        if worker is None:
            worker = OptimizedGeometryWorker(options, cancel)
        else:
            worker.cancel = cancel
            if worker.backend is not None:
                worker.backend.cancel = cancel
        return worker
    def backend():
        nonlocal worker
        if worker is None:
            worker = factory(lambda: None)
        if worker.backend is None:
            worker.bind(ROOT/'runtime/grasp/bag_preflight')
        return worker.backend
    def preflight(c):
        options_kw = {'geometry_backend': backend()} if options.gpu_observation else {}
        return bag.require_waypoints_clear(c, **options_kw)
    def observation_plan(q, c, cancel):
        options_kw = {'geometry_backend': backend()} if options.gpu_observation else {}
        return bag.plan_observation_reposition(q, c, cancel, **options_kw)
    def observation_check(q, c):
        if options.gpu_observation:
            return backend().observation_path([q], c)['samples'][0]['problems']
        from go_zero import make_home_scene
        return make_home_scene(c['actual_max_opening_m'], table_geometry=bag.BoundedTable(c)).check(q)['problems']
    def recognize(frame, run, client, c, pixel, cancel, **kw):
        nonlocal worker
        result = bag.recognize(frame, run, client, c, pixel, cancel, **kw)
        if worker is None:
            worker = factory(cancel)
        worker.bind(run)
        return result
    def replay_plan(q, g, c, cancel, timeout, progress=None):
        return worker.plan(q, g, c, timeout, progress)
    if options.replay_run:
        replay = argparse.ArgumentParser()
        replay.add_argument('--planning-timeout', type=float, default=120.)
        if '--execute' in remaining:
            p.error('--replay-run 禁止 --execute')
        replay_args = replay.parse_args(remaining)
        if not np.isfinite(replay_args.planning_timeout) or not 1 <= replay_args.planning_timeout <= 120:
            p.error('离线规划预算必须在 1–120 秒')
        source = options.replay_run.resolve()
        run = (options.output or ROOT/'results/bag_graspgenx_replay'/time.strftime('%Y%m%d_%H%M%S')).resolve()
        run.mkdir(parents=True, exist_ok=False)
        config = configure(bag.load_config(options.config), options)
        bag.check_calibration()
        geometry = json.loads((source/'geometry.json').read_text())
        with np.load(source/'observed.npz', allow_pickle=False) as data:
            q = data['joint_deg'].copy()
        worker = factory(lambda: None)
        worker.bind(run)
        bag.write_json(run/'effective_config.json', config)
        try:
            plan = bag.BagCandidatePlanning(worker.plan, replay_args.planning_timeout).plan(q, geometry, config)
            bag.write_json(run/'geometry.json', geometry)
            bag.write_json(run/'plan.json', plan)
            print('袋子离线 GPU 规划完成，未连接硬件：', run, flush=True)
            return 0
        except Exception as error:
            bag.write_json(run/'ERROR.json', {'error': str(error), 'motion_commanded': False})
            if hasattr(error, 'planning_report'):
                bag.write_json(run/'planning_failure.json', error.planning_report)
            raise
        finally:
            worker.close()
    old_args = sys.argv
    sys.argv = [str(Path(__file__)), '--config', str(options.config), *remaining]
    try:
        return bag.main({'task_name': 'bag_graspgenx', 'configure': lambda c: configure(c, options),
            'recognize': recognize, 'geometry_factory': factory,
            'replay_planner': replay_plan, 'execute': execute_gpu,
            'require_waypoints_clear': preflight, 'plan_observation': observation_plan,
            'move_observation': lambda arm, target: arm.go_observation(target),
            'observation_check': observation_check, 'initial_state': initial_observation_state,
            'startup_ready': lambda run, service, arm, c: service.bind(run),
            'controller_factory': OptimizedBagController,
            'camera_factory': lambda: bag.CameraSource(persistent=options.persistent_camera),
            'vision_factory': lambda: bag.VisionClient(persistent=options.persistent_workers)})
    finally:
        sys.argv = old_args
        if worker is not None:
            worker.close()


if __name__ == '__main__':
    raise SystemExit(main())
