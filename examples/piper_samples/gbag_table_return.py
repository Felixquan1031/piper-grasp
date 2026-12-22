"""Return a bag to a recorded tabletop region, without reusing an old grasp Z.

Pure planning helpers do not connect to hardware. The caller keeps its normal
lift proof, CAN/force checks and full gripper-envelope collision checks.
"""
from piper_gripper.channel import telemetry
import numpy as np


LIVE_ROUTE_START_TOLERANCE_DEG = .3
LIVE_GRASP_TRANSLATION_TOLERANCE_M = .003
LIVE_GRASP_ROTATION_TOLERANCE_DEG = .5


def validate(c):
    spec = c['table_return']
    release_policy = spec.get('release_joint_policy', 'fixed_joint')
    if release_policy not in ('fixed_joint', 'calibrated_seed_live_geometry'):
        raise ValueError('释放位策略必须是 fixed_joint 或 calibrated_seed_live_geometry')
    xy = np.asarray(spec['body_center_xy_m'], float)
    seed = np.asarray(spec['orientation_seed_deg'], float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError('桌面放回区域必须是两个有限基座坐标')
    if (release_policy == 'calibrated_seed_live_geometry'
            and (not .15 <= xy[0] <= .65 or abs(xy[1]) > .4)):
        raise ValueError('桌面放回区域超出当前标定工作区')
    from eye_in_hand_toolkit.jog_control import check_targets
    if seed.shape != (6,) or not np.isfinite(seed).all():
        raise ValueError('桌面放回姿态种子必须是六个有限角度')
    check_targets(np.rint(seed * 1000).astype(int).tolist())
    for key, label in (('release_joint_deg', '释放位'),
                       ('approach_joint_deg', '上方位'),
                       ('retreat_joint_deg', '撤离位')):
        value = spec.get(key)
        if value is None:
            continue
        joints = np.asarray(value, float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError(f'{label}必须是六个有限关节角')
        check_targets(np.rint(joints * 1000).astype(int).tolist())
    if (release_policy == 'calibrated_seed_live_geometry'
            and spec.get('release_joint_deg') is None):
        raise ValueError('实时袋身修正策略必须配置释放位关节种子')
    if c.get('release_after_transfer') is not True:
        raise ValueError('桌面放回流程必须开启释放')
    raise_m = spec.get('departure_raise_m', .020)
    blends = spec.get('departure_posture_blends', [.12, .15, .25, .5, 1.])
    prefer_staged = spec.get('prefer_staged_posture_departure', False)
    if type(prefer_staged) is not bool:
        raise ValueError('桌面放回优先复用已验证伸展路线必须为布尔值')
    if (isinstance(raise_m, bool) or not np.isfinite(raise_m)
            or not .005 <= raise_m <= .050):
        raise ValueError('桌面放回转向前抬高量必须在 5–50 mm 内')
    try:
        blends = np.asarray(blends, float)
    except (TypeError, ValueError):
        raise ValueError('桌面放回避让姿态比例必须是有限数') from None
    if (blends.ndim != 1 or not 1 <= len(blends) <= 8 or not np.isfinite(blends).all()
            or np.any(blends <= 0) or np.any(blends > 1)):
        raise ValueError('桌面放回避让姿态比例必须是 1–8 个 (0,1] 内的有限数')
    return spec


def body_at(q, g, c, grasp):
    import gbag as base
    pose = base.model_pose(q, base.guard.CAL['robot_model'])
    tcp = np.asarray(c['tcp_m'])
    delta = pose[:3, 3] + pose[:3, :3] @ tcp - grasp[:3, 3] - grasp[:3, :3] @ tcp
    angle = np.radians(float(q[0]) - g['grasp_j1_deg'])
    co, si = np.cos(angle), np.sin(angle)
    rot = np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]])
    body = base.box_corners(g['body_lower_m'], g['body_upper_m'])
    center = np.asarray(g.get('body_center_m', body.mean(0)))
    transformed, _ = base.hanging_body(body, center, np.asarray(g['contact_surface_m']),
                                       rot, delta, angle, c['hang_settle_deg'])
    moved_center, _ = base.hanging_body(center[None, :], center,
        np.asarray(g['contact_surface_m']), rot, delta, angle, c['hang_settle_deg'])
    return transformed, moved_center[0]


def placement_evidence(q, g, c, grasp):
    body, center = body_at(q, g, c, grasp)
    table = g['table']
    clearance = float(np.min(body @ np.asarray(table['normal']) + table['offset']))
    return {'body_center_xy_m': center[:2].tolist(),
            'target_xy_m': c['table_return']['body_center_xy_m'],
            'xy_error_m': float(np.linalg.norm(center[:2] - c['table_return']['body_center_xy_m'])),
            'model_bottom_clearance_m': clearance,
            'worst_case_sag_clearance_m': clearance - c['maximum_sag_m'],
            'table_support_physically_verified': False}


def require_release_position(evidence, c):
    values = [evidence[key] for key in ('xy_error_m', 'model_bottom_clearance_m',
                                      'worst_case_sag_clearance_m')]
    if not np.isfinite(values).all() or values[0] > .005 or not .001 <= values[2] <= .008:
        raise RuntimeError('桌面放回位置或离桌高度未到位，未松爪')


def checked_return_route(qstart, above, release, scene, c, spec, low, high, cancel):
    """Find a raised/staged posture before the large J1 table-facing turn.

    Turning J1 while J2--J6 remain at the rear carry target can sweep link3
    through the hanging bag.  First blend the arm toward its above-table
    posture while it is still facing rearward, then raise that posture in
    Cartesian Z.  Every candidate and every resulting leg still receives the
    complete attached-bag sweep check.
    """
    import gbag as base
    qstart = np.asarray(qstart, float)
    above = np.asarray(above, float)
    release = np.asarray(release, float)
    preturn = above.copy()
    preturn[0] = qstart[0]
    tcp = np.asarray(c['tcp_m'], float)
    start_pose = base.model_pose(qstart, base.guard.CAL['robot_model'])
    start_tcp_z = float((start_pose[:3, 3] + start_pose[:3, :3] @ tcp)[2])
    raise_m = float(spec.get('departure_raise_m', .020))
    blends = [float(value) for value in spec.get(
        'departure_posture_blends', [.12, .15, .25, .5, 1.])]
    raised_candidates = []
    for blend in blends:
        cancel()
        posture = qstart + blend * (preturn - qstart)
        target = base.model_pose(posture, base.guard.CAL['robot_model']).copy()
        target[2, 3] += raise_m
        try:
            departure = base.solve_ik(target, posture, base.guard.CAL)
        except RuntimeError:
            continue
        near_limit = (departure < low + .5) | (departure > high - .5)
        # This departure keeps the configured transfer J1 unchanged; only a
        # newly moved J1 target needs the ordinary 0.5 degree IK margin.
        if abs(departure[0] - qstart[0]) <= .3:
            near_limit[0] = False
        if np.any(near_limit):
            continue
        pose = base.model_pose(departure, base.guard.CAL['robot_model'])
        actual_raise = float((pose[:3, 3] + pose[:3, :3] @ tcp)[2] - start_tcp_z)
        # The interpolation itself can lower the TCP.  Keep the raised-route
        # candidates honest: the selected waypoint must remain above qstart.
        if actual_raise < .003:
            continue
        raised_candidates.append((departure, 'raised_staged_posture', blend, actual_raise))
    # A posture-only fallback is safer than reverting to the old immediate J1
    # turn.  It is retained for unusually tall bags where additional lift is
    # unreachable, and is still checked against the full bag/table model.
    staged_candidates=[(qstart + blend * (preturn - qstart),
                        'staged_posture_fallback', blend, None) for blend in blends]
    # The latest complete table-return run selected the 0.12 staged-posture
    # route after rejecting raised alternatives.  In the unchanged workspace
    # it is useful evidence for ordering, not a bypass: this candidate still
    # receives the same four full attached-bag path checks below, and raised
    # candidates remain available if the current bag geometry blocks it.
    candidates=(staged_candidates+raised_candidates
                if spec.get('prefer_staged_posture_departure',False)
                else raised_candidates+staged_candidates)

    sweep = scene.swept(release_sliding_contact=True)
    last_error = None
    for attempted_count, (departure, policy, blend, actual_raise) in enumerate(candidates, 1):
        cancel()
        turn = np.asarray(departure, float).copy()
        turn[0] = above[0]
        waypoints = [departure, turn, above, release]
        previous = qstart
        try:
            for target in waypoints:
                cancel()
                sweep.path(previous, target, 0., cancel, attached=True, contact=True)
                previous = target
        except base.StopRequested:
            raise
        except RuntimeError as error:
            last_error = error
            continue
        return waypoints, {
            'policy': policy,
            'posture_blend_fraction': blend,
            'requested_cartesian_raise_m': raise_m if actual_raise is not None else 0.,
            'actual_tcp_raise_m': actual_raise,
            'checked_candidate_count': attempted_count,
            'candidate_order':('previously_completed_staged_first'
                               if spec.get('prefer_staged_posture_departure',False)
                               else 'raised_first'),
        }
    if last_error is not None:
        raise last_error
    raise RuntimeError('桌面放回没有可达的抬高/伸展避让姿态')


def route_proof(qstart, waypoints, scene, c):
    """Record the exact attached-bag route already swept during planning."""
    return {
        'status': 'full_attached_bag_sweep_checked',
        'start_deg': np.asarray(qstart, float).tolist(),
        'waypoints_deg': [np.asarray(q, float).tolist() for q in waypoints],
        'planned_grasp_flange': np.asarray(scene.grasp, float).tolist(),
        'opening_m': 0.,
        'attached': True,
        'contact': True,
        'rigid_path_step_deg': .5,
        'soft_path_step_deg': float(c.get('soft_collision_path_step_deg', .5)),
        'live_start_tolerance_deg': LIVE_ROUTE_START_TOLERANCE_DEG,
        'live_grasp_translation_tolerance_m': LIVE_GRASP_TRANSLATION_TOLERANCE_M,
        'live_grasp_rotation_tolerance_deg': LIVE_GRASP_ROTATION_TOLERANCE_DEG,
    }


def _rotation_delta_deg(a, b):
    relative = np.asarray(a, float)[:3, :3].T @ np.asarray(b, float)[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.) / 2., -1., 1.)
    return float(np.degrees(np.arccos(cosine)))


def reusable_route_proof(release, actual_grasp):
    """Return a validated proof, or None so execution falls back to a full sweep."""
    proof = release.get('execution_path_proof')
    if not isinstance(proof, dict) or proof.get('status') != 'full_attached_bag_sweep_checked':
        return None
    try:
        start = np.asarray(proof['start_deg'], float)
        certified = np.asarray(proof['waypoints_deg'], float)
        requested = np.asarray(release['waypoints_deg'], float)
        planned_grasp = np.asarray(proof['planned_grasp_flange'], float)
        actual_grasp = np.asarray(actual_grasp, float)
        start_tolerance = float(proof['live_start_tolerance_deg'])
        translation_tolerance = float(proof['live_grasp_translation_tolerance_m'])
        rotation_tolerance = float(proof['live_grasp_rotation_tolerance_deg'])
    except (KeyError, TypeError, ValueError):
        return None
    if (start.shape != (6,) or certified.ndim != 2 or certified.shape[1:] != (6,)
            or certified.shape != requested.shape or planned_grasp.shape != (4, 4)
            or actual_grasp.shape != (4, 4)
            or not np.isfinite(start).all() or not np.isfinite(certified).all()
            or not np.isfinite(requested).all() or not np.isfinite(planned_grasp).all()
            or not np.isfinite(actual_grasp).all()
            or not np.isfinite([start_tolerance, translation_tolerance,
                                rotation_tolerance]).all()
            or not np.allclose(certified, requested, atol=1e-9, rtol=0.)
            or proof.get('opening_m') != 0. or proof.get('attached') is not True
            or proof.get('contact') is not True
            or not 0. < start_tolerance <= LIVE_ROUTE_START_TOLERANCE_DEG
            or not 0. < translation_tolerance <= LIVE_GRASP_TRANSLATION_TOLERANCE_M
            or not 0. < rotation_tolerance <= LIVE_GRASP_ROTATION_TOLERANCE_DEG):
        return None
    translation_delta = float(np.linalg.norm(actual_grasp[:3, 3] - planned_grasp[:3, 3]))
    rotation_delta = _rotation_delta_deg(planned_grasp, actual_grasp)
    if translation_delta > translation_tolerance or rotation_delta > rotation_tolerance:
        return None
    return {**proof, 'start_deg': start, 'waypoints_deg': certified,
            'grasp_translation_delta_m': translation_delta,
            'grasp_rotation_delta_deg': rotation_delta}


def move_return_leg(arm, sweep, target, width, expected_start, proof, index):
    """Reuse a planned sweep when live feedback is still on its certified corridor."""
    import gbag as base
    target = np.asarray(target, float)
    current = np.asarray(arm.state(holding=width)['joints_mdeg'], float) / 1000
    deviation = float(np.max(np.abs(current - np.asarray(expected_start, float))))
    tolerance = float(proof['live_start_tolerance_deg']) if proof is not None else -1.
    if proof is None or deviation > tolerance:
        if proof is not None:
            arm.event('return_path_recheck',
                      '实际返程起点偏离已规划轨迹，恢复完整碰撞检查',
                      leg=index + 1, start_deviation_deg=deviation,
                      tolerance_deg=tolerance)
        base.move_checked(arm, sweep, target, 0., width, True, True)
        return 'full_sweep'
    # The expensive continuous corridor is identical to the route swept in
    # planning.  Re-evaluate the endpoint with the live grasp pose, then retain
    # the ordinary endpoint pose guard and all controller/CAN/holding checks.
    sweep.check(target, 0., attached=True, contact=True)
    previous = arm.pose_guard
    arm.pose_guard = lambda q: sweep.check(q, 0., attached=True, contact=True)
    arm.event('return_path_reused',
              f'复用规划阶段已通过的携袋路径（{index + 1}/4）',
              leg=index + 1, start_deviation_deg=deviation,
              tolerance_deg=tolerance,
              full_sweep_repeated=False)
    try:
        arm.go(target, holding=width)
    finally:
        arm.pose_guard = previous
    return 'prevalidated_route'


def plan(qstart, scene, c, cancel):
    import gbag as base
    spec = validate(c)
    seed = np.asarray(spec['orientation_seed_deg'], float)
    normal = np.asarray(scene.g['table']['normal'])
    offset = float(scene.g['table']['offset'])
    tcp = np.asarray(c['tcp_m'])
    grasp_tcp = scene.grasp[:3, 3] + scene.grasp[:3, :3] @ tcp
    anchor = np.asarray(scene.g['contact_surface_m'])
    # After a large yaw change the suspended bag centre is below the pinch.
    # Solve using the current bag envelope, not the historical bag's height.
    desired_tcp = np.r_[np.asarray(spec['body_center_xy_m']) + grasp_tcp[:2] - anchor[:2], 0.]
    orientation = base.model_pose(seed, base.guard.CAL['robot_model'])[:3, :3]
    low, high = np.asarray(base.LIMITS_MDEG).T / 1000

    def target_for_clearance(clearance, start):
        q = np.asarray(start, float)
        for _ in range(5):
            cancel()
            body, _ = body_at(q, scene.g, c, scene.grasp)
            pose = base.model_pose(q, base.guard.CAL['robot_model'])
            current_tcp = pose[:3, 3] + pose[:3, :3] @ tcp
            shifted = body + desired_tcp - current_tcp
            desired_tcp[2] += (clearance - np.min(shifted @ normal + offset)) / normal[2]
            target = np.eye(4)
            target[:3, :3] = orientation
            target[:3, 3] = desired_tcp - orientation @ tcp
            q = base.solve_ik(target, q, base.guard.CAL)
            if np.any(q < low + .5) or np.any(q > high - .5):
                raise RuntimeError('桌面放回 IK 距离关节限位不足 0.5°')
            if abs(q[0] - scene.g['grasp_j1_deg']) < c['hang_settle_deg']:
                raise RuntimeError('本桌面放回模型要求袋身完成大角度悬垂转向')
            evidence = placement_evidence(q, scene.g, c, scene.grasp)
            if evidence['xy_error_m'] < .002 and abs(evidence['model_bottom_clearance_m'] - clearance) < .001:
                return q
        raise RuntimeError('桌面放回三维目标未收敛')

    calibrated_release = spec.get('release_joint_deg')
    release_policy = spec.get('release_joint_policy', 'fixed_joint')
    if calibrated_release is None:
        release = target_for_clearance(c['maximum_sag_m'] + .004, seed)
        release_source = 'dynamic_from_live_bag_geometry'
        placement_verification = 'live_bag_surface_geometry'
    elif release_policy == 'calibrated_seed_live_geometry':
        # A bag release pose cannot be an absolute joint target: the pinch
        # point and hanging body dimensions change between pickups.  Preserve
        # the calibrated pose as the nearby IK branch/initial guess, then make
        # only the translation required by this run's measured bag envelope.
        release = target_for_clearance(
            c['maximum_sag_m'] + .004,
            np.asarray(calibrated_release, float))
        release_source = 'calibrated_seed_adjusted_to_live_bag_geometry'
        placement_verification = 'live_bag_surface_geometry'
    else:
        release = np.asarray(calibrated_release, float)
        release_source = 'calibrated_joint_deg'
        # A calibrated destination already encodes its complete 3-D position,
        # including any height difference between locations.  Its proof is
        # the checked route plus live six-axis arrival, not an inferred table
        # support plane that may not exist at the destination.
        placement_verification = 'calibrated_joint_endpoint'
    fixed_approach = spec.get('approach_joint_deg')
    if fixed_approach is None:
        above = target_for_clearance(c['maximum_sag_m'] + .080, release)
        approach_source = 'dynamic_from_release_and_live_bag_geometry'
    else:
        above = np.asarray(fixed_approach, float)
        approach_source = 'calibrated_joint_deg'
    waypoints, departure = checked_return_route(
        qstart, above, release, scene, c, spec, low, high, cancel)
    fixed_retreat = spec.get('retreat_joint_deg')
    retreat = above.copy() if fixed_retreat is None else np.asarray(fixed_retreat, float)
    retreat_source = ('reuse_approach' if fixed_retreat is None
                      else 'calibrated_joint_deg')
    # The retreat is checked during planning even though it is executed only
    # after opening.  Reusing the attached-bag model is conservative and also
    # proves the exact reverse release corridor when no retreat was calibrated.
    scene.swept(release_sliding_contact=True).path(
        release, retreat, c['actual_max_opening_m'], cancel,
        attached=True, contact=True)
    evidence = placement_evidence(release, scene.g, c, scene.grasp)
    if placement_verification == 'live_bag_surface_geometry':
        require_release_position(evidence, c)
    evidence = {**evidence, 'verification': placement_verification}
    proof = route_proof(qstart, waypoints, scene, c)
    return {'source': 'gbag2_original_table_pickup', 'reference_run': spec['reference_run'],
            'target_deg': release.tolist(), 'waypoints_deg': [q.tolist() for q in waypoints],
            'landmarks': ['raise_clearance', 'turn_above_table', 'above_table', 'lower_to_table'],
            'release_source': release_source,
            'placement_verification': placement_verification,
            'approach_deg': above.tolist(), 'approach_source': approach_source,
            'retreat_deg': retreat.tolist(), 'retreat_source': retreat_source,
            'departure_clearance': departure,
            'placement': evidence, 'opening_sweep_checked': True,
            'execution_path_proof': proof,
            'release_order': ['target', 'raise_clearance', 'turn_above_table',
                              'above_table', 'lower_to_table', 'open']}


def finish(arm, g, c, plan, width, scene, grasp, *,prefix_waypoints=None):
    import gbag as base
    release = plan['release_tilt']
    sweep = scene.swept(release_sliding_contact=True)
    proof = reusable_route_proof(release, grasp)
    speed = arm.speed
    try:
        calibrated_endpoint = (release.get('placement_verification')
                               == 'calibrated_joint_endpoint')
        expected_start = (proof['start_deg'] if proof is not None else None)
        route_modes = []
        waypoints=list(release['waypoints_deg'])
        if getattr(arm,'smooth_motion_transitions',False):
            prefix=list(prefix_waypoints or [])
            targets=prefix+waypoints
            speeds=([c['transfer_speed_percent']]*len(prefix)+[
                c['release_speed_percent'] if name=='lower_to_table'
                else c['transfer_speed_percent'] for name in release['landmarks']])
            def passed(index,actual):
                if prefix and index==len(prefix)-1:
                    base.write_json(arm.run/'transfer_waypoint.json',{
                        'source':'user_image_1','target_deg':prefix[-1],
                        'actual_deg':np.asarray(actual).tolist(),
                        'position_accuracy_checked':False,'continuous_passage':True,
                        'transfer_waypoints_deg':prefix[:-1]})
            base.move_checked_route(arm,sweep,targets,0.,width,True,True,
                                    speeds=speeds,label='bag_placement',on_waypoint=passed)
            route_modes=['continuous_certified_curve']*len(targets)
        for index, (label, target) in enumerate(zip(
                release['landmarks'], [] if getattr(arm,'smooth_motion_transitions',False) else waypoints)):
            arm.speed = (c['release_speed_percent'] if label == 'lower_to_table'
                         else c['transfer_speed_percent'])
            message = ('携袋抬高并调整连杆避让姿态'
                       if label == 'raise_clearance'
                       else (('下降至标定释放位' if calibrated_endpoint
                              else '下降至实时修正的桌面释放位')
                             if label == 'lower_to_table'
                             else '转运至目标放置区域'))
            arm.event(label, f'按 {arm.speed}% 速度{message}')
            if proof is None:
                base.move_checked(arm, sweep, target, 0., width, True, True)
                route_modes.append('full_sweep')
            else:
                route_modes.append(move_return_leg(
                    arm, sweep, target, width, expected_start, proof, index))
                expected_start = proof['waypoints_deg'][index]
        q = np.asarray(arm.state(holding=width)['joints_mdeg']) / 1000
        if np.max(abs(q - release['target_deg'])) > .3:
            raise RuntimeError('标定释放位六轴未到位，未松爪')
        evidence = placement_evidence(q, g, c, grasp)
        placement_verification = release.get(
            'placement_verification', 'live_bag_surface_geometry')
        if placement_verification not in (
                'live_bag_surface_geometry', 'calibrated_joint_endpoint'):
            raise RuntimeError('释放位验证策略无效，未松爪')
        if placement_verification == 'live_bag_surface_geometry':
            require_release_position(evidence, c)
        evidence = {**evidence, 'verification': placement_verification}
        sweep.check(q, 0., attached=True, contact=True)
        base.write_json(arm.run / 'table_return_position.json', evidence)
        arm.event('releasing',
                  ('已到实时修正的桌面释放位，张爪释放'
                   if placement_verification == 'live_bag_surface_geometry'
                   else '已到标定释放位，张爪释放'))
        opened = arm.open_empty(c['open_feedback_mm'], effort_mNm=150,
                                initial_effort_limit_nm=None,
                                require_arm_stationary=False)
        retreat_value = release.get('retreat_deg')
        retreat = None if retreat_value is None else np.asarray(retreat_value, float)
        if retreat is not None:
            arm.speed = c.get('retreat_speed_percent', c['release_speed_percent'])
            arm.event('retreating',
                      (f'按 {arm.speed}% 速度张爪后前往已标定撤离位'
                       if release.get('retreat_source') == 'calibrated_joint_deg'
                       else f'按 {arm.speed}% 速度张爪后沿临时计算的上方位撤离'),
                      retreat_source=release.get('retreat_source'))
            # The identical corridor was checked while planning.  Keep the
            # placed bag in the conservative attached model for this short
            # upward escape; no holding-force condition is used after opening.
            base.move_checked(arm, sweep, retreat, c['actual_max_opening_m'],
                              attached=True, contact=True)
        result = {'status': 'gbag_table_return_release_completed', 'released': True,
                  'placement': evidence, 'reference_run': release['reference_run'],
                  'return_path_execution': route_modes,
                  'physical_release_visually_verified': False,
                  'released_opening_feedback_mm': opened,
                  'release_joint_deg': release['target_deg'],
                  'approach_joint_deg': release.get('approach_deg'),
                  'retreat_joint_deg': None if retreat is None else retreat.tolist(),
                  'pose_sources': {'release': release.get('release_source'),
                                   'approach': release.get('approach_source'),
                                   'retreat': release.get('retreat_source')},
                  'motion_speeds_percent': {
                      stage: c.get(stage + '_speed_percent') for stage in
                      ('observe', 'approach', 'lift', 'transfer', 'release', 'retreat')},
                  'sequence': (['grasp', 'lift', 'target'] + release['landmarks']
                               + ['open'] + (['retreat'] if retreat is not None else [])),
                  'state': arm.state(), 'gripper': telemetry(arm)}
        base.write_json(arm.run / 'result.json', result)
        try:
            frame, _ = arm.capture()
            base.save_frame(arm.run, 'after_release', frame)
            result['release_image'] = 'after_release.png'
        except RuntimeError as error:
            result['release_image_error'] = str(error)
        base.write_json(arm.run / 'result.json', result)
        base.publish(arm.run, '原桌面区域放回、张爪指令完成；不自动回零', phase='complete')
        return result
    finally:
        arm.speed = speed
