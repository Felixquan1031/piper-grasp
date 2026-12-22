"""Measured or learned handle proposals with the same cuRobo/GPU validation."""
from __future__ import annotations

import json
from itertools import groupby
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from curobo_bridge import CuroboClient, dense_joint_path
from graspgenx_bridge import DEFAULT_LAB as GRASPGENX_LAB, candidates_from_predictions, model_to_flange

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAB = Path.home()/'piper-curobo-fast-ab'


class BagCuroboClient(CuroboClient):
    """Separate planner cache; leave the bottle's resident service untouched."""
    def send(self, request, cancel, deadline):
        command = [str(self.lab/'.venv/bin/python'), str(ROOT/'scripts/bag_curobo_worker.py')]
        if self.persistent:
            from persistent_worker_client import PersistentJsonWorker
            if self.worker is None:
                self.worker = PersistentJsonWorker('bag_'+self.service_name, command)
            reply = self.worker.request(request, timeout_s=max(0., deadline-time.monotonic()), cancel=cancel)
            if not reply.get('ok'):
                raise RuntimeError('袋子 cuRobo：'+reply['error'])
            reply['result']['worker'] = reply.get('_worker')
            return reply['result']
        if self.process is None:
            folder = self.run/'curobo'
            folder.mkdir(parents=True, exist_ok=True)
            self.log = (folder/'worker.log').open('a')
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=self.log, text=True, bufsize=1, cwd=ROOT,
                env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        return super().send(request, cancel, deadline)


class BagGpuBackend:
    def __init__(self, client, calibration, *, cancel=lambda: None, timeout_s=120.):
        self.client, self.calibration, self.cancel = client, calibration, cancel
        self.timeout_s = timeout_s
        self.planning_deadline = None
        self.calls = []

    def request(self, action, g, c, **values):
        deadline = time.monotonic()+self.timeout_s
        if self.planning_deadline is not None:
            deadline = min(deadline, self.planning_deadline)
        self.cancel()
        result = self.client.send({'action': action, 'geometry': g, 'config': c,
                                  'calibration': self.calibration, **values}, self.cancel, deadline)
        self.calls.append({'action': action, 'pose_count': result.get('pose_count', 0),
                           'gpu_seconds': result.get('geometry_seconds', result.get('ik_seconds', 0.)),
                           'worker': result.get('worker')})
        return result

    def report(self):
        return {'backend': 'warp_bag_mesh_float64', 'calls': self.calls.copy(),
                'pose_count': sum(row['pose_count'] for row in self.calls),
                'gpu_seconds': sum(row['gpu_seconds'] for row in self.calls)}

    def observation_path(self, path, config, cancel=lambda: None):
        points=np.asarray(path,float).reshape(-1,6)
        samples=[];seconds=0.
        for start in range(0,len(points),128):
            cancel()
            result=self.request('bag_observation_path',{},config,
                joint_path_deg=points[start:start+128].tolist(),opening_m=config['actual_max_opening_m'])
            samples.extend(result['samples']);seconds+=result['geometry_seconds']
        cancel()
        return {'samples':samples,'pose_count':len(samples),'geometry_seconds':seconds,
                'backend':'warp_bag_home_sweep_float64'}


class GpuBagScene:
    def __init__(self, backend, g, c, grasp=None, *, swept=False):
        self.backend, self.g, self.c, self.grasp = backend, g, c, grasp
        self.is_swept = swept
        self.soft_contact_evidence = {'samples': 0, 'examples': []}

    def validate(self, points, opening, *, attached=False, contact=False, opening_path=None,
                 check_calibrated_table_side=None):
        points = np.asarray(points, float).reshape(-1, 6)
        for offset in range(0, len(points), 64):
            chunk = points[offset:offset+64]
            options = {}
            if opening_path is not None:
                options['opening_path_m'] = np.asarray(opening_path)[offset:offset+64].tolist()
            result = self.backend.request('bag_geometry', self.g, self.c,
                joint_path_deg=chunk.tolist(), opening_m=float(opening), attached=bool(attached),
                contact=bool(contact), swept=self.is_swept,
                grasp=None if self.grasp is None else np.asarray(self.grasp).tolist(), **options)
            if len(result['samples']) != len(chunk):
                raise RuntimeError('袋子 GPU 几何未返回完整路径采样')
            for index, sample in enumerate(result['samples']):
                problems = sample['problems']
                if problems:
                    try:
                        if check_calibrated_table_side is None:
                            raise RuntimeError(problems[0])
                        other = next((problem for problem in problems
                                      if not problem.startswith('机器人碰撞：table:')
                                      and problem not in ('机器人碰撞：camera:table',
                                                          '带袋路径使袋身进入实际桌面范围')), None)
                        if other is not None:
                            raise RuntimeError(other)
                        check_calibrated_table_side(chunk[index])
                    except RuntimeError as error:
                        error.collision_joint_deg = chunk[index].tolist()
                        error.path_fraction = (offset+index)/max(1, len(points)-1)
                        raise
                for field, key in (('camera_handle_clearance_warning', 'camera_handle_warning_samples'),
                                   ('camera_handle_overlap_warning', 'camera_handle_overlap_warning_samples')):
                    if sample.get(field):
                        self.soft_contact_evidence[key] = self.soft_contact_evidence.get(key, 0) + 1
        return True

    def check(self, q, opening, **kw):
        return self.validate([q], opening, **kw)

    def path(self, start, target, opening, cancel=lambda: None, **kw):
        from gbag_motion import check_boundary_feedback
        from eye_in_hand_toolkit.jog_control import check_targets
        cancel()
        check_boundary_feedback(np.rint(np.asarray(start)*1000).astype(int).tolist())
        check_targets(np.rint(np.asarray(target)*1000).astype(int).tolist())
        return self.validate(dense_joint_path([start, target]), opening, **kw)

    def swept(self, release_sliding_contact=False):
        other = GpuBagScene(self.backend, self.g, self.c, self.grasp, swept=True)
        other.soft_contact_evidence = self.soft_contact_evidence
        return other


def handle_geometry_poses(g, c, q, backend):
    """Preserve the measured-contact and original orientation-template order."""
    import bag_pick as bag
    alternatives = g.get('grasp_candidates') or [g]
    solved = backend.request('bag_contact_ik', g, c, joint_deg=np.asarray(q).tolist(), candidates=alternatives)
    poses = [np.asarray(row['T_base_flange']) for row in solved['candidates'] if row['success']]
    for variant in bag.ordered_grasp_variants(alternatives, c):
        item, kind, tilt, yaw, flip, source, rotation, pad_x, insert, _, _, _ = variant
        if kind == 'contact_ik':
            continue
        try:
            if kind == 'base_frame':
                pose, _, yaw = bag.base_frame_approach_pose(item, rotation, flip)
            else:
                pose = bag.handle_approach_pose(item, tilt, flip, yaw)
            bag.require_diagonal_handle_opening(item, yaw, c)
            pose = bag.position_grasp_flange(pose, c['tcp_m'], pad_x, insert)
            bag.require_detected_contact_on_pad(item, pose)
            poses.append(pose)
        except RuntimeError:
            continue
    if not poses:
        raise bag.BagPlanningFailure('本轮提手没有可用的几何接触候选', {
            'status': 'no_feasible_handle_grasp', 'stage': 'candidate_generation', 'motion_commanded': False})
    return poses


def handle_priors(g, c, q, backend):
    from bag_pick import select_planning_candidates
    alternatives = select_planning_candidates(g.get('grasp_candidates') or [g],
                                             c.get('planning_max_grasp_candidates', 6))
    poses = handle_geometry_poses({**g,'grasp_candidates':alternatives}, c, q, backend)
    inverse = np.linalg.inv(model_to_flange(np.eye(4), [0., c['tcp_m'][1], 0.]))
    return np.asarray([pose@inverse for pose in poses], np.float32)


def associate_handle_candidates(candidates, g, c):
    """Require measured material on the real distal pad before GPU IK."""
    import bag_pick as bag
    alternatives = g.get('grasp_candidates') or [g]
    accepted, rejected = [], []
    # Reject impossible pad matches in one array operation per pose, then run
    # the original exact acceptance functions on every remaining pair.
    pad_filter = all('contact_surface_m' in item and 'T_base_contact' in item for item in alternatives)
    if pad_filter:
        contacts = np.asarray([item['contact_surface_m'] for item in alternatives], float)
        axes = np.asarray([item['T_base_contact'] for item in alternatives], float)[:, :3, 1]
        lo, hi = bag.pad_contact_core_bounds()
    for row in candidates:
        pose = np.asarray(row['T_base_flange'])
        matches = []
        indices = range(len(alternatives))
        if pad_filter:
            local = (contacts-pose[:3, 3])@pose[:3, :3]
            inside = ((local >= lo+.002-1e-12) & (local <= hi-.002+1e-12)).all(1)
            aligned = np.abs(axes@pose[:3, 1]) >= .5-1e-12
            indices = np.flatnonzero(inside & aligned)
        for index in indices:
            item = alternatives[index]
            try:
                local = bag.require_detected_contact_on_pad(item, pose)
                measured = np.asarray(item['T_base_contact'])
                yaw = float(np.degrees(np.arccos(np.clip(abs(pose[:3, 1]@measured[:3, 1]), -1., 1.))))
                if yaw > 60.:
                    continue
                projected = bag.require_diagonal_handle_opening(item, yaw, c)
                expected = np.asarray(c['tcp_m'])-[0., 0., c['handle_insert_m']]
                matches.append((float(np.linalg.norm(local-expected)), item, yaw, projected))
            except RuntimeError:
                continue
        if not matches:
            rejected.append({'proposal': row['proposal'], 'reason': '检测提手未落在夹持垫内或开口方向不符'})
            continue
        _, item, yaw, projected = min(matches, key=lambda value: value[0])
        accepted.append({**row, 'handle_candidate': item, 'yaw_offset_deg': yaw,
                         'projected_width_m': projected})
    return accepted, rejected


def generate_bag_geometry_candidates(g, c, q, run, backend):
    """Use the existing handle poses directly, without GraspGenX or OBBs.

    These poses already contain the configured orientation fallbacks. Keep
    their geometric order, do not assign a learned score or duplicate them
    through the model-frame symmetry adapter, and retain exact pad matching.
    """
    started = time.monotonic()
    folder = Path(run)/'handle_geometry'
    folder.mkdir(parents=True, exist_ok=True)
    poses = handle_geometry_poses(g, c, q, backend)
    candidates = []
    for index, pose in enumerate(poses):
        pose = np.asarray(pose, float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise RuntimeError('提手几何候选包含无效末端位姿')
        approach = pose[:3, 2]
        candidates.append({'T_base_flange': pose,
            'pitch_deg': float(np.degrees(np.arctan2(-approach[2], np.linalg.norm(approach[:2])))),
            'yaw_deg': float(np.degrees(np.arctan2(approach[1], approach[0]))),
            'opening_m': float(c['actual_max_opening_m']),
            'proposal': {'generator': 'handle_geometry', 'branch': 'measured_handle',
                         'geometric_index': index}})
    rows, rejected = associate_handle_candidates(candidates, g, c)
    report = {'generator': 'handle_geometry', 'target': 'bag_handle_material',
              'measured_pose_count': len(poses), 'candidate_count': len(rows),
              'learned_model_used': False, 'dense_obb_sampling': False,
              'ordering': 'contact_ik_then_existing_orientation_templates',
              'pad_rejections': rejected, 'total_seconds': time.monotonic()-started,
              'gpu_ik_and_planning_preserved': True, 'topk_stage': 'after_gpu_reachability'}
    np.savez_compressed(folder/'candidates.npz',
        T_base_flange=np.asarray([row['T_base_flange'] for row in rows]).reshape(-1, 4, 4),
        geometric_index=np.asarray([row['proposal']['geometric_index'] for row in rows], int))
    (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    if not rows:
        from bag_pick import BagPlanningFailure
        raise BagPlanningFailure('提手几何候选未通过夹持垫或开口检查，详见 handle_geometry/report.json', {
            'status': 'no_feasible_handle_grasp', 'stage': 'candidate_generation', 'motion_commanded': False})
    return rows, report


def generate_bag_candidates(g, c, q, run, backend, *, lab=GRASPGENX_LAB,
                            planner='graspmoe', num_grasps=200, threshold=.7, persistent=True):
    from bag_pick import BagPlanningFailure
    from persistent_worker_client import PersistentJsonWorker
    started = time.monotonic()
    folder = Path(run)/'graspgenx'
    folder.mkdir(parents=True, exist_ok=True)
    points = np.asarray(g['handle_points_m'], np.float32).reshape(-1, 3)
    if len(points) < 16 or not np.isfinite(points).all():
        raise BagPlanningFailure('GraspGenX 缺少足够的提手实体点云', {
            'status': 'no_feasible_handle_grasp', 'stage': 'candidate_generation', 'motion_commanded': False})
    priors = handle_priors(g, c, q, backend)
    source, output = folder/'object_cloud.npz', folder/'predictions.npz'
    np.savez_compressed(source, points_base_m=points, prior_grasps_base=priors)
    lab = Path(lab).expanduser().resolve()
    request = {'input': str(source.resolve()), 'output': str(output.resolve()),
               'planner': planner, 'num_grasps': num_grasps, 'topk': 0,
               'threshold': threshold, 'defer_topk': True}
    worker = PersistentJsonWorker('graspgenx', [str(lab/'.venv/bin/python'),
        str(ROOT/'scripts/graspgenx_worker.py'), '--serve', '--lab', str(lab)])
    if persistent:
        reply = worker.request(request, timeout_s=180., cancel=backend.cancel)
        if not reply.get('ok'):
            raise RuntimeError('袋子 GraspGenX 推理失败：'+reply['error'])
    else:
        command = [str(lab/'.venv/bin/python'), str(ROOT/'scripts/graspgenx_worker.py'),
                   '--lab', str(lab), '--input', str(source), '--output', str(output),
                   '--planner', planner, '--num-grasps', str(num_grasps), '--threshold', str(threshold),
                   '--topk', '0', '--defer-topk']
        with (folder/'inference.log').open('w') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=lab)
            try:
                while process.poll() is None:
                    backend.cancel()
                    if time.monotonic()-started > 180.:
                        raise TimeoutError('袋子 GraspGenX 推理超时')
                    time.sleep(.05)
                if process.returncode:
                    raise RuntimeError('袋子 GraspGenX 推理失败，详见 inference.log')
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3.)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        reply = {}
    with np.load(output, allow_pickle=False) as data:
        branches = data['branches'].astype(str)
        # The shared scorer's historical label names bottle priors. The
        # supplied poses here are exclusively measured bag-handle priors.
        branches = np.where(branches == 'bottle_prior', 'bag_handle_prior', branches)
        rows = candidates_from_predictions(data['grasps_base'], data['scores'], branches, c, symmetric=True)
        report = json.loads(str(data['report_json']))
    rows, rejected = associate_handle_candidates(rows, g, c)
    report.update(generator='graspgenx', target='bag_handle_material',
                  point_count=len(points), measured_prior_count=len(priors),
                  candidate_count=len(rows), pad_rejections=rejected,
                  total_seconds=time.monotonic()-started, native_candidate_fallback=False,
                  topk_stage='after_gpu_reachability', worker=reply.get('_worker'))
    report['bag_handle_prior_scored'] = report.pop('bottle_prior_scored', len(priors))
    report['bag_handle_prior_above_threshold'] = report.pop('bottle_prior_above_threshold', 0)
    (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    if not rows:
        raise BagPlanningFailure('GraspGenX 没有返回同时符合提手实体和夹持垫约束的候选，详见 graspgenx/report.json', {
            'status': 'no_feasible_handle_grasp', 'stage': 'candidate_generation', 'motion_commanded': False})
    return rows, report


def plan_bag_gpu(q, g, c, candidates, run, backend, *, timeout_s=120., topk=50,
                  progress=None, gpu_collision=True):
    import bag_pick as bag
    bag.require_planned_j5([q],'抓袋 GPU 规划起点')
    from grasp_ipc import write_json
    options=({'geometry_backend':backend} if c.get('gpu_bag_observation',False)
             and hasattr(backend,'observation_path') else {})
    bag.require_waypoints_clear(c,**options)
    started = time.monotonic()
    deadline = started+timeout_s if timeout_s is not None else started+3600.
    backend.planning_deadline = deadline
    client = backend.client
    config = {**c, 'pregrasp_distance_m': .06, 'grasp_standoff_m': 0.}
    rejections = []
    repair_reports = []
    repair_seconds = 0.
    def check():
        backend.cancel()
        if time.monotonic() > deadline:
            raise bag.BagPlanningFailure('袋子 GPU 规划超时', {
                'status': 'planning_timeout', 'candidate_rejection_details': rejections,
                'planning_budget_s': timeout_s, 'motion_commanded': False})
    def update(message):
        check()
        if progress:
            progress({'message': message, 'force': True, 'stage': 'bag_gpu_planning'})
        else:
            print(message, flush=True)
    try:
        update(f'GPU 并行检查 {len(candidates)} 个提手候选的可达性')
        generator = candidates[0]['proposal'].get('generator', 'graspgenx') if candidates else 'handle_geometry'
        def height(row):
            return row['handle_candidate']['contact_surface_m'][2]
        height_midpoint, upper, lower = bag.group_candidates_by_handle_height(
            g, range(len(candidates)), lambda index: candidates[index]['handle_candidate']['contact_surface_m'])
        order_policy = 'height_descending'
        reachability = {'candidate_count': len(candidates), 'candidates': [],
                        'gpu_filter_seconds': 0., 'initialization_seconds': 0.,
                        'policy': order_policy}
        selection = {'input_candidates': len(candidates), 'gpu_reachable_candidates': 0,
                     'endpoint_feasible_candidates': 0, 'topk': topk, 'evaluated_candidates': 0,
                     'unevaluated_lower_score_candidates': len(candidates), 'planning_candidates': 0,
                     'policy': order_policy, 'upper_half_candidates': len(upper)}
        opening_path = np.linspace(0., c['actual_max_opening_m'], 15)
        try:
            initial_scene = GpuBagScene(backend, g, c) if gpu_collision else bag.BagScene(g, c)
            if gpu_collision:
                initial_scene.validate(np.repeat(np.asarray(q)[None], 15, 0), 0., opening_path=opening_path)
            else:
                for opening in opening_path:
                    check(); initial_scene.check(q, opening)
        except (bag.StopRequested, bag.BagPlanningFailure):
            raise
        except RuntimeError as error:
            raise bag.BagPlanningFailure('规划起点张爪扫掠碰撞：'+str(error), {
                'status': 'start_opening_collision', 'elapsed_s': time.monotonic()-started,
                'candidate_selection': selection, 'failure_stage': 'start_opening',
                'candidate_rejection_details': [{'stage': 'start_opening', 'error': str(error)}],
                'motion_commanded': False}) from error

        def eligible_batch(indices):
            rows = []
            subset = [candidates[index] for index in indices]
            filtered = client.filter(q, g, config, subset, bag.guard.CAL, check, deadline)
            reachability['gpu_filter_seconds'] += filtered['gpu_filter_seconds']
            reachability['initialization_seconds'] += filtered['initialization_seconds']
            eligible = []
            for item in filtered['candidates']:
                index = indices[item['index']]
                candidate = candidates[index]
                result = {**item, 'index': index, 'contact_height_m': height(candidate)}
                reachability['candidates'].append(result)
                if not result['grasp_reachable'] or not result['pregrasp_reachable']:
                    continue
                try:
                    bag.require_approach_joint_envelope([result['pregrasp_deg'], result['grasp_deg'], result['grasp_deg']], c)
                    for target in (result['pregrasp_deg'], result['grasp_deg']):
                        bounds = np.asarray(bag.LIMITS_MDEG)/1000
                        if np.any(np.asarray(target) < bounds[:, 0]+.5) or np.any(np.asarray(target) > bounds[:, 1]-.5):
                            raise RuntimeError('自动抓取目标距离关节限位不足 0.5°')
                    eligible.append(result)
                except RuntimeError as error:
                    rejections.append({'stage': 'endpoint', 'proposal': candidate['proposal'], 'error': str(error)})
            problems = {result['index']: [] for result in eligible}
            if gpu_collision:
                # Unattached collision geometry is independent of the
                # candidate contact anchor, so batch both endpoint phases.
                for contact, key in ((False, 'pregrasp_deg'), (True, 'grasp_deg')):
                    for start in range(0, len(eligible), 64):
                        group = eligible[start:start+64]
                        checked = backend.request('bag_geometry', g, c,
                            joint_path_deg=[result[key] for result in group],
                            opening_m=c['actual_max_opening_m'], attached=False,
                            contact=contact, swept=False, grasp=None)
                        for result, sample in zip(group, checked['samples']):
                            problems[result['index']].extend(sample['problems'])
            for result in eligible:
                candidate = candidates[result['index']]
                try:
                    if problems[result['index']]:
                        raise RuntimeError(problems[result['index']][0])
                    if not gpu_collision:
                        trial = {**g, **candidate['handle_candidate'], 'grasp_j1_deg': result['grasp_deg'][0]}
                        scene = bag.BagScene(trial, c, candidate['T_base_flange'])
                        scene.check(result['pregrasp_deg'], c['actual_max_opening_m'])
                        scene.check(result['grasp_deg'], c['actual_max_opening_m'], contact=True)
                    rows.append(candidate)
                except RuntimeError as error:
                    rejections.append({'stage': 'endpoint', 'proposal': candidate['proposal'], 'error': str(error)})
            reachability['evaluated_candidates'] = len(reachability['candidates'])
            selection.update(
                gpu_reachable_candidates=sum(item['grasp_reachable'] and item['pregrasp_reachable']
                    for item in reachability['candidates']),
                endpoint_feasible_candidates=selection['endpoint_feasible_candidates']+len(rows),
                evaluated_candidates=len(reachability['candidates']),
                unevaluated_lower_score_candidates=len(candidates)-len(reachability['candidates']))
            return rows

        def eligible_batches():
            # Batch reachability, then give the trajectory planner only targets at one height.
            for indices in (upper, lower):
                for offset in range(0, len(indices), 400):
                    rows = eligible_batch(indices[offset:offset+400])
                    selection['planning_candidates'] += len(rows)
                    write_json(Path(run)/'curobo/reachability.json', reachability)
                    write_json(Path(run)/'curobo/candidate_selection.json', selection)
                    for _, group in groupby(sorted(rows, key=height, reverse=True), key=height):
                        yield list(group)

        batches = iter(eligible_batches())
        rows = []
        attempts = 0
        while True:
            if not rows:
                try:
                    rows = next(batches)
                except StopIteration:
                    break
                if not rows:
                    continue
            batch = rows[:min(topk or 40, 40)]
            update(f'GPU 提手路径规划：接触高度 {height(batch[0])*1000:.1f} mm，本批 {len(batch)} 个姿态')
            result = client.plan(q, g, config, batch, bag.guard.CAL, check, deadline)
            attempts += 1
            if not result['success']:
                # A failed aggregate goal set does not prove every member
                # unreachable. Retry each member before dropping the batch.
                if len(batch) > 1:
                    for item in batch:
                        single = client.plan(q, g, config, [item], bag.guard.CAL, check, deadline)
                        if single['success']:
                            batch, result = [item], single
                            break
                if not result['success']:
                    rejections.append({'stage': 'trajectory', 'error': result.get('status'),
                                       'contact_height_m': height(batch[0])})
                    rows = rows[len(batch):]
                    continue
            selected = batch[int(result.get('goal_index', 0))]
            rows = [row for row in rows if row is not selected]
            validation_stage = 'joint_path'
            try:
                prepath = np.asarray(result['pregrasp_trajectory_deg'])
                insertpath = np.asarray(result['grasp_trajectory_deg'])
                liftpath = np.asarray(result['lift_trajectory_deg'])
                qpre, qgrasp = prepath[-1], insertpath[-1]
                pose = np.asarray(selected['T_base_flange'])
                trial = {**g, **selected['handle_candidate'], 'grasp_j1_deg': float(qgrasp[0])}
                scene = (GpuBagScene(backend, trial, c, pose) if gpu_collision else bag.BagScene(trial, c, pose))
                qlift = liftpath[-1]
                lift = {'source': 'curobo_fast_grasp_lift', 'lift_deg': qlift.tolist(),
                        'sample_dt_s': result['lift_sample_dt_s'],
                        'timeopt_duration_s': result['lift_timeopt_duration_s']}
                bag.require_approach_joint_envelope([qpre, qgrasp, qlift], c)
                for path in (prepath, insertpath, liftpath):
                    if path.ndim != 2 or path.shape[1:] != (6,) or not np.isfinite(path).all():
                        raise RuntimeError('GPU 轨迹包含无效的六轴目标')
                    for target in path[1:]:
                        bag.check_targets(np.rint(target*1000).astype(int).tolist())
                    if (np.min(path[:, 4]) < bag.MIN_PLANNED_J5_DEG-1e-9
                            or np.max(path[:, 4]) > c['approach_j5_max_deg']+1e-9):
                        raise RuntimeError('路径中间 J5 超过已验证接近范围')
                validation_stage = 'closure_sweep'
                bag.require_detected_contact_on_pad(selected['handle_candidate'], pose)
                opening_path = np.linspace(0., c['actual_max_opening_m'], 15)
                if gpu_collision:
                    scene.validate(np.repeat(qgrasp[None], 15, 0), 0., contact=True, opening_path=opening_path)
                else:
                    for opening in opening_path:
                        check()
                        scene.check(qgrasp, opening, contact=True)
                def validate_path(path, contact=False):
                    if gpu_collision:
                        scene.validate(dense_joint_path(path), c['actual_max_opening_m'], contact=contact)
                    else:
                        for a, b in zip(path[:-1], path[1:]):
                            scene.path(a, b, c['actual_max_opening_m'], check, contact=contact)
                repair = None
                validation_stage = 'pregrasp'
                try:
                    validate_path(prepath)
                except RuntimeError as error:
                    if not hasattr(error, 'collision_joint_deg'):
                        raise
                    from bag_path_repair import repair_pregrasp_path
                    repair_budget = min(2., 4.-repair_seconds, deadline-time.monotonic())
                    if repair_budget <= 0:
                        raise error
                    update('接近路径与提手冲突，使用原几何检查搜索绕行')
                    bounds = np.asarray(bag.LIMITS_MDEG, float)/1000
                    bounds[:, 0] += .5; bounds[:, 1] -= .5
                    bounds[4, 0] = max(bounds[4, 0], bag.MIN_PLANNED_J5_DEG)
                    bounds[4, 1] = min(bounds[4, 1], c['approach_j5_max_deg'])
                    repaired, repair = repair_pregrasp_path(q, qpre, scene, c['actual_max_opening_m'],
                        bounds, cancel=check, timeout_s=repair_budget)
                    repair_seconds += repair['elapsed_s']
                    repair_reports.append({**repair, 'proposal': selected['proposal'], 'original_error': str(error)})
                    write_json(Path(run)/'curobo/path_repairs.json', repair_reports)
                    if repaired is None:
                        raise error
                    prepath = repaired
                    validate_path(prepath)
                validation_stage = 'insertion'
                validate_path(insertpath, contact=True)
                validation_stage = 'lift'
                carry = scene.swept(release_sliding_contact=True)
                for a, b in zip(liftpath[:-1], liftpath[1:]):
                    carry.path(a, b, 0., check, attached=True, contact=True)
                g.update(selected['handle_candidate'])
                g['grasp_j1_deg'] = float(qgrasp[0])
                contact_height = float(selected['handle_candidate']['contact_surface_m'][2])
                path1, path2 = bag.configured_waypoints(c)
                plan = {'status': 'planned', 'pregrasp_deg': qpre.tolist(), 'grasp_deg': qgrasp.tolist(),
                    'lift_deg': [qlift.tolist()], 'T_base_grasp_flange': pose.tolist(),
                    'pregrasp_trajectory_deg': prepath.tolist(), 'grasp_trajectory_deg': insertpath.tolist(),
                    'lift_trajectory_deg': liftpath.tolist(),
                    'pregrasp_trajectory_time_s': (np.arange(len(prepath))*result['pregrasp_sample_dt_s']).tolist(),
                    'grasp_trajectory_time_s': (np.arange(len(insertpath))*result['grasp_sample_dt_s']).tolist(),
                    'lift_trajectory_time_s': (np.arange(len(liftpath))*result['lift_sample_dt_s']).tolist(),
                    'timeopt_enabled': result['timeopt_enabled'], 'grasp_selection_policy': 'paper_ik',
                    'pregrasp_path_repair': repair,
                    'pregrasp_path_repairs': repair_reports,
                    'pregrasp_path_source': 'exact_bag_geometry_detour' if repair else 'curobo',
                    'place_deg': path1.tolist(), 'transfer_waypoints_deg': [],
                    'planning_seconds': time.monotonic()-started, 'planning_budget_s': timeout_s,
                    'planning_scope': ['approach', 'closure', 'lift'], 'post_lift_path_planned': False,
                    'post_lift_geometry_checked': False, 'motion_planner': 'curobo', 'motion': 'smooth',
                    'grasp_generator': selected['proposal'], 'candidate_selection': selection,
                    'handle_height_midpoint_m': height_midpoint,
                    'grasp_contact_half': (None if height_midpoint is None else
                                           'upper' if contact_height >= height_midpoint else 'lower'),
                    'grasp_contact_height_m': contact_height,
                    'gpu_geometry': backend.report(), 'lift_route': lift,
                    'approach_j5_max_deg': c['approach_j5_max_deg'], 'lift_m': c['lift_m'],
                    'release_tilt': {'target_deg': path2.tolist(), 'geometry_checked': False},
                    'candidate_rejection_details': rejections, 'gpu_planning_attempts': attempts,
                    'requires_live_target_recheck': c.get('recheck_target_before_grasp', False),
                    'requires_visual_lift_before_transfer': c.get('visual_lift_verification', True),
                    'executable': False, 'source': generator+'_bag_handle_curobo'}
                write_json(Path(run)/'curobo/gpu_geometry_report.json', backend.report())
                return plan
            except (bag.StopRequested, bag.BagPlanningFailure):
                raise
            except RuntimeError as error:
                rejections.append({'stage': 'full_path', 'proposal': selected['proposal'], 'error': str(error),
                    'validation_stage': validation_stage,
                    'contact_height_m': height(selected),
                    'collision_joint_deg': getattr(error, 'collision_joint_deg', None)})
        raise bag.BagPlanningFailure('提手候选没有通过接近、闭爪及提升检查，详见 planning_failure.json', {
            'status': 'no_feasible_handle_grasp', 'elapsed_s': time.monotonic()-started,
            'candidate_selection': selection, 'candidate_rejection_details': rejections,
            'pregrasp_path_repairs': repair_reports, 'motion_commanded': False})
    finally:
        backend.planning_deadline = None
