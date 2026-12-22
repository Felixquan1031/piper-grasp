#!/usr/bin/env python3
"""gbag2: gbag with the new image-two pose and automatic up0 after release."""
import sys
from pathlib import Path

import numpy as np

import common
from piper_gripper.channel import telemetry
import gbag as base
import gbag_motion
import gbag_geometry_worker
import gbag2_geometry_worker
from bounded_table import BoundedTable
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG

CONFIG = Path(__file__).with_name('gbag2_config.json')
IMAGE_2_J1_MDEG = -157087
FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG = 1.5
TOP_EDGE_EXCLUSION_PX = 20
ARM_SPEED_PERCENT = 25
_ARM_SPEED_KEYS = ('observe_speed_percent', 'approach_speed_percent',
                   'lift_speed_percent', 'transfer_speed_percent',
                   'release_speed_percent')
_STANDARD_CHECK_TARGETS = common.check_targets
_STANDARD_BOUNDARY_FEEDBACK = gbag_motion.check_boundary_feedback
_STANDARD_LOAD_CONFIG = base.load_config
_STANDARD_MEASURE_HANDLE = base.measure_handle
_STANDARD_SOFT_HANDLE_CONTACT = base.soft_handle_finger_contact
_released = False


def check_targets(target):
    """Keep the original limits except for the explicitly supplied image-two J1."""
    if len(target) != 6:
        raise ValueError('需要六轴完整目标')
    limits = [(IMAGE_2_J1_MDEG, LIMITS_MDEG[0][1]), *LIMITS_MDEG[1:]]
    bad = [str(i + 1) for i, (q, (low, high)) in enumerate(zip(target, limits))
           if not low <= q <= high]
    if bad:
        raise ValueError('关节 ' + ', '.join(bad) + ' 读数/目标超出 gbag2 所需范围')


def check_boundary_feedback(values, tolerance_mdeg=300):
    values = np.asarray(values, int)
    if values.shape != (6,):
        raise ValueError('需要六轴完整反馈')
    limits = [(IMAGE_2_J1_MDEG, LIMITS_MDEG[0][1]), *LIMITS_MDEG[1:]]
    bad = []
    for i, (q, (low, high)) in enumerate(zip(values, limits)):
        lower_tolerance = (round(FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG * 1000)
                           if i == 0 else tolerance_mdeg)
        if q < low - lower_tolerance or q > high + tolerance_mdeg:
            bad.append(str(i + 1))
    if bad:
        raise ValueError('关节 ' + ', '.join(bad)
                         + f' 反馈超出 gbag2 所需范围超过 {tolerance_mdeg} mdeg')


def material_mask(part, masks, bagmask):
    """Use interior handle material when only its top arc leaves the frame."""
    mask = np.asarray(masks[part['mask_key']], bool).copy()
    if mask.shape != bagmask.shape or part['kind'] != 'handle_material':
        raise RuntimeError('无效的提手分割')
    if part['mask_score'] < .7 or part['score'] < .20:
        raise RuntimeError('提手分割置信度不足')
    ys, xs = np.where(mask)
    if (len(xs) < 12 or min(xs) < 5 or max(xs) >= mask.shape[1] - 5
            or max(ys) >= mask.shape[0] - 5):
        raise RuntimeError('提手左右或下方被画面裁切或实体像素不足')
    if min(ys) < 5:
        # The current bag is close enough that only the handle's top arc is
        # outside the picture. Never choose that cut boundary as a contact;
        # retain the two long, fully visible strap sections below it.
        mask[:TOP_EDGE_EXCLUSION_PX] = False
        ys, xs = np.where(mask)
        if len(xs) < 12:
            raise RuntimeError('忽略画面上沿后提手实体像素不足')
    x0, y0, x1, y1 = part['bbox']
    yy, xx = np.indices(mask.shape)
    inside = ((xx >= x0 - 2) & (xx <= x1 + 2)
              & (yy >= y0 - 2) & (yy <= y1 + 2))
    if (mask & inside).sum() / mask.sum() < .95:
        raise RuntimeError('提手分割越出检测框，可能混入袋身')
    if mask.sum() > .45 * bagmask.sum():
        raise RuntimeError('提手分割包含过多袋身，不能抓取')
    return mask


def load_config(path):
    """Retain gbag's configuration and fix every arm phase at 25 percent."""
    previous = base.configured_waypoints
    base.configured_waypoints = configured_waypoints
    try:
        config = _STANDARD_LOAD_CONFIG(path)
    finally:
        base.configured_waypoints = previous
    return {**config, 'handle_insert_m': .010,
            **{key: ARM_SPEED_PERCENT for key in _ARM_SPEED_KEYS}}


class BagController(base.BagController):
    max_speed_percent = ARM_SPEED_PERCENT

    def __setattr__(self, name, value):
        # Phase code changes ``arm.speed`` between observation, approach,
        # lift and transfer. gbag2 deliberately runs every such phase at 25%.
        if name == 'speed':
            value = ARM_SPEED_PERCENT
        super().__setattr__(name, value)


def measure_handle(frame, network, masks, pixel, config):
    """Rank straight interior strap sections ahead of the clipped top arc."""
    geometry, bagmask = _STANDARD_MEASURE_HANDLE(
        frame, network, masks, pixel, config)
    candidates = list(geometry.get('grasp_candidates') or [geometry])
    if pixel is not None or len(candidates) < 2:
        return geometry, bagmask
    part = next((part for obj in network['objects']
                 for part in obj.get('parts', [])
                 if part.get('mask_key') == geometry.get('mask_key')), None)
    if part is None:
        return geometry, bagmask
    x0, y0, x1, y1 = map(float, part['bbox'])
    height = max(1., y1 - y0)
    center_x = (x0 + x1) / 2

    def score(candidate):
        x, y = candidate['pixel']
        relative_y = (y - y0) / height
        width = float(candidate['visible_strap_width_m'])
        rms = float(candidate.get('surface_rms_mm', 2.))
        # Around 41% of the handle box is normally a straight upper leg:
        # below the clipped/curved crown, but well above the bag seam.
        vertical = abs(relative_y - .41)
        width_quality = .20 * abs(width - .020) / .020
        surface_quality = .015 * rms
        recent_reachability = .01 if x < center_x else 0.
        return vertical + width_quality + surface_quality + recent_reachability

    ranked = sorted(candidates, key=score)
    for index, candidate in enumerate(ranked):
        candidate['path_rank'] = index
        candidate['path_rank_score'] = float(score(candidate))
        candidate['path_rank_policy'] = 'straight upper-mid strap; top arc deprioritized'
    geometry.update(ranked[0])
    geometry['grasp_candidates'] = ranked
    geometry['candidate_ranking'] = {
        'policy': 'straight upper-mid strap first; retain every candidate as fallback',
        'target_relative_handle_height': .41,
        'candidate_count': len(ranked),
        'top_arc_rejected': False}
    return geometry, bagmask


def soft_handle_contact(name, contact):
    """Model the pinched paper strap as flexible around the gripper palm."""
    # Both empty-grasp replays expose the same modelling artefact: a useful
    # straight-leg contact is rejected near image two because the *original*
    # U-shaped handle point cloud is transported as a rigid bracket and clips
    # gripper_base.  The paper strap actually folds/slides at the pinch.  Keep
    # every arm link, camera and the bag body solid, but allow strap material
    # to touch the two fingers and their common palm while contact is active.
    return (_STANDARD_SOFT_HANDLE_CONTACT(name, contact)
            or bool(contact and name == 'gripper_base'))


def configured_waypoints(config):
    """Keep image one unchanged and use image two without pose substitution."""
    targets = []
    for key in ('transfer_joint_rad', 'release_joint_rad'):
        values = np.asarray(config[key], float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError(f'{key} 必须是六个有限弧度值')
        command = np.rint(np.degrees(values) * 1000).astype(int)
        if key == 'transfer_joint_rad':
            # Preserve gbag's existing inward J1 command for image one.
            j1_command = float(config['fixed_j1_command_deg'])
            j1_tolerance = float(config['fixed_j1_allowed_error_deg'])
            if (not np.isfinite([j1_command, j1_tolerance]).all()
                    or abs(j1_command - np.degrees(values[0])) > j1_tolerance):
                raise ValueError('图一 J1 命令偏离原图参考值超过允许误差')
            command[0] = round(j1_command * 1000)
        check_targets(command.tolist())
        targets.append(command.astype(float) / 1000)
    if int(round(targets[1][0] * 1000)) != IMAGE_2_J1_MDEG:
        raise ValueError('gbag2 图二 J1 与本次指定位置不一致')
    return targets


def waypoint_report(config):
    from go_zero import make_home_scene
    scene = make_home_scene(config['actual_max_opening_m'],
                            table_geometry=BoundedTable(config))
    scene.opening = 0.
    rows = []
    for name, key, q in zip(('图一：转运目标', '图二：释放目标'),
                            ('transfer_joint_rad', 'release_joint_rad'),
                            configured_waypoints(config)):
        pose = model_pose(q, base.guard.CAL['robot_model'])
        rows.append({'name': name, 'joint_deg': q.tolist(),
                     'source_joint_rad': config[key],
                     'tcp_m': (pose[:3, 3] + pose[:3, :3]
                               @ np.array(config['tcp_m'])).tolist(),
                     'problems': scene.check(q)['problems']})
    return {'status': 'blocked' if any(row['problems'] for row in rows)
            else 'endpoints_clear',
            'waypoints': rows, 'motion_commanded': False,
            'table_workspace': config['table_workspace'],
            'scope': '释放侧桌沿边界、机器人及全开闭包络；执行前仍需本轮视觉目标与完整路径检查',
            'order': ['grasp', 'lift', 'image_1', 'image_2', 'open', 'up0']}


def plan_transfer_path(scene, start, target, cancel, search_budget_s=55.):
    """Find a fully checked one-bend carry path before giving up the grasp."""
    start, target = np.asarray(start, float), np.asarray(target, float)
    search_started = base.time.monotonic()

    def local_cancel():
        cancel()
        if base.time.monotonic() - search_started > search_budget_s:
            raise RuntimeError('本候选避让搜索预算已用完，转试下一候选')

    try:
        scene.path(start, target, 0., local_cancel, attached=True, contact=True)
        return [], {'method': 'direct', 'detour_candidates_tested': 0}
    except RuntimeError as error:
        direct_error = str(error)

    # This seed is a clearance posture found from the two empty-grasp runs.
    # It is never trusted directly: both legs receive the same complete 0.5°
    # collision check as the former direct path on every new frame.
    seeds = [np.array([-89.680, 88.003, -114.674, 46.067, 9.942, -40.208])]
    alpha = .63
    interpolated = start * (1 - alpha) + target * alpha
    seeds.append(interpolated + np.array([-20., 18., -15., 14., 30., -8.]))
    midpoint = (start + target) / 2
    for j2 in (85., 105., 65.):
        for j3 in (-115., -95., -75.):
            waypoint = midpoint.copy()
            waypoint[1:3] = [j2, j3]
            seeds.append(waypoint)
    rng = np.random.default_rng(7)
    low, high = np.asarray(LIMITS_MDEG, float).T / 1000
    for _ in range(60):
        amount = rng.uniform(.2, .8)
        waypoint = start * (1 - amount) + target * amount
        waypoint[1:] += rng.normal(0., [20., 20., 25., 20., 25.])
        seeds.append(np.clip(waypoint, low + .6, high - .6))

    last_error = direct_error
    tested = 0
    for waypoint in seeds:
        local_cancel()
        try:
            check_targets(np.rint(waypoint * 1000).astype(int).tolist())
            scene.check(waypoint, 0., attached=True, contact=True)
            tested += 1
            # BagScene.path already performs a 5-degree early-rejection pass
            # before its mandatory 0.5-degree verification.  Do not repeat
            # that same coarse sampling here.
            scene.path(start, waypoint, 0., local_cancel,
                       attached=True, contact=True)
            scene.path(waypoint, target, 0., local_cancel,
                       attached=True, contact=True)
            return [waypoint.tolist()], {
                'method': 'one_bend_clearance_search',
                'detour_candidates_tested': tested,
                'direct_error': direct_error}
        except RuntimeError as error:
            last_error = str(error)
            tested += 1
    raise RuntimeError('直达及单避让点转运路径均未通过：' + last_error)


def plan_pick(q, geometry, config, cancel=lambda: None, timeout_s=30.):
    """Best-first grasp-path search with insertion-depth fallback."""
    if not np.isfinite(timeout_s) or not 1 <= timeout_s <= 120:
        raise ValueError('规划预算限于 1–120 秒')
    base.require_waypoints_clear(config)
    qplace, _ = configured_waypoints(config)
    started = base.time.monotonic()
    errors, rejections = [], []
    labels = {
        'pregrasp_ik': '预抓取IK', 'grasp_ik': '夹持位IK',
        'lift_ik': '抬升IK', 'image_1_endpoint': '图一终点',
        'start_opening': '起点张爪', 'grasp_opening': '夹持位开闭扫掠',
        'approach_path': '接近路径', 'insert_path': '进入提手路径',
        'lift_path': '抬升路径', 'transfer_path': '图一转运路径',
        'image_2_path': '图二释放路径'}

    def check():
        cancel()
        if base.time.monotonic() - started > timeout_s:
            raise TimeoutError('外卖袋规划超时，未发送运动')

    q = np.asarray(q, float)
    tcp = np.asarray(config['tcp_m'], float)
    bounds = np.asarray(LIMITS_MDEG, float) / 1000
    candidates = geometry.get('grasp_candidates') or [geometry]
    preferred = [(0, -15), (20, 0), (0, 0), (20, -15), (20, 15),
                 (-20, 0), (-20, -15), (-20, 15),
                 (-35, 0), (35, 0), (-35, -15), (-35, 15),
                 (35, -15), (35, 15), (0, 15)]
    all_pairs = [(tilt, yaw) for tilt in (0, 20, -20, -35, 35)
                 for yaw in (0, -15, 15)]
    pairs = preferred + [pair for pair in all_pairs if pair not in preferred]
    orientations = [(tilt, yaw, False) for tilt, yaw in pairs]
    orientations += [(tilt, yaw, True) for tilt, yaw in pairs]
    insertion_depths = tuple(dict.fromkeys((.010, .008, .006)))
    fast_specs = [(0, -15, False, .010), (20, 0, False, .010),
                  (0, 0, False, .010), (0, -15, False, .008),
                  (0, -15, False, .006)]
    variants, seen_variants = [], set()

    def add_variant(index, candidate, tilt, yaw, flip, insert_m):
        key = (index, tilt, yaw, flip, insert_m)
        if key not in seen_variants:
            seen_variants.add(key)
            variants.append((candidate, tilt, yaw, flip, insert_m))

    # Give several well-ranked straight sections a short fair trial before
    # allowing one geometrically awkward point to consume the whole budget.
    for index, candidate in enumerate(candidates[:8]):
        for tilt, yaw, flip, insert_m in fast_specs:
            add_variant(index, candidate, tilt, yaw, flip, insert_m)
    for index, candidate in enumerate(candidates):
        for tilt, yaw, flip in orientations:
            for insert_m in insertion_depths:
                add_variant(index, candidate, tilt, yaw, flip, insert_m)

    # The starting arm, bag and fully opening fingers do not depend on which
    # strap point/orientation is considered. Check this once instead of once
    # for every rejected variant.
    static_scene = base.BagScene(geometry, config)
    for opening in np.linspace(0, config['actual_max_opening_m'], 15):
        check()
        static_scene.check(q, opening)

    for batch in (variants,):
        for candidate, tilt, yaw, flip, chosen_insert in batch:
            for insert_m in (chosen_insert,):
                check()
                stage = 'pregrasp_ik'
                try:
                    grasp = base.handle_approach_pose(candidate, tilt, flip, yaw)
                    grasp[:3, 3] += grasp[:3, 2] * insert_m - grasp[:3, :3] @ tcp
                    pre = grasp.copy()
                    pre[:3, 3] -= .06 * pre[:3, 2]
                    qpre = base.solve_ik(pre, q, base.guard.CAL)
                    check()
                    stage = 'grasp_ik'
                    qgrasp = base.solve_ik(grasp, qpre, base.guard.CAL)
                    check()
                    lift = grasp.copy()
                    lift[2, 3] += config['lift_m']
                    stage = 'lift_ik'
                    qlift = base.solve_ik(lift, qgrasp, base.guard.CAL)
                    check()
                    for target in (qpre, qgrasp, qlift):
                        if (np.any(target < bounds[:, 0] + .5)
                                or np.any(target > bounds[:, 1] - .5)):
                            raise RuntimeError('自动抓取目标距离关节限位不足 0.5°')
                    gtrial = {**geometry, **candidate,
                              'grasp_j1_deg': float(qgrasp[0])}
                    scene = base.BagScene(gtrial, config, grasp)
                    carry = scene.swept(release_sliding_contact=True)
                    stage = 'image_1_endpoint'
                    carry.check(qplace, 0., attached=True, contact=True)
                    for opening in np.linspace(0, config['actual_max_opening_m'], 15):
                        check()
                        stage = 'grasp_opening'
                        scene.check(qgrasp, opening, contact=True)
                    stage = 'approach_path'
                    scene.path(q, qpre, config['actual_max_opening_m'], check)
                    stage = 'insert_path'
                    scene.path(qpre, qgrasp, config['actual_max_opening_m'],
                               check, contact=True)
                    stage = 'lift_path'
                    carry.path(qgrasp, qlift, 0., check,
                               attached=True, contact=True)
                    stage = 'transfer_path'
                    transfer_waypoints, transfer_search = plan_transfer_path(
                        carry, qlift, qplace, check)
                    stage = 'image_2_path'
                    release = base.plan_fixed_release(qplace, scene, config, check)
                    geometry.update(candidate)
                    geometry['grasp_j1_deg'] = gtrial['grasp_j1_deg']
                    return {
                        'status': 'planned', 'pregrasp_deg': qpre.tolist(),
                        'grasp_deg': qgrasp.tolist(), 'lift_deg': [qlift.tolist()],
                        'place_deg': qplace.tolist(),
                        'T_base_grasp_flange': grasp.tolist(),
                        'planning_seconds': base.time.monotonic() - started,
                        'j1_delta_deg': float(qplace[0] - qgrasp[0]),
                        'lift_m': config['lift_m'],
                        'handle_insert_m': insert_m,
                        'transfer_waypoints_deg': transfer_waypoints,
                        'transfer_path_search': transfer_search,
                        'transfer_source': 'user_image_1', 'motion': 'smooth',
                        'grasp_approach_tilt_deg': tilt,
                        'grasp_yaw_offset_deg': yaw, 'grasp_flip': flip,
                        'candidate_path_rank': candidate.get('path_rank'),
                        'search_policy': 'straight strap best-first; 10/8/6 mm insertion; full fallback',
                        'bag_transfer_model': {
                            'type': 'gravity_suspended_flexible_handle',
                            'horizontal_settle_deg': config['hang_settle_deg'],
                            'swing_margin_m': config['swing_margin_m']},
                        'arrival_landmarks': ['pregrasp', 'grasp', 'lift',
                                              'target', 'image_2'],
                        'release_after_transfer': True,
                        'source': 'gbag2 optimized handle path search',
                        'rejected_candidates': errors,
                        'candidate_rejection_details': rejections,
                        'executable': False, 'requires_live_target_recheck': True,
                        'requires_visual_lift_before_transfer': False,
                        'release_tilt': release}
                except RuntimeError as error:
                    message = (f"像素 {candidate['pixel']} / 插入 {insert_m*1000:g} mm / "
                               f"倾角 {tilt} / 偏转 {yaw} / 翻转 {flip}："
                               f"{labels[stage]}：{error}")
                    errors.append(message)
                    rejections.append({
                        'pixel': candidate['pixel'], 'handle_insert_m': insert_m,
                        'approach_tilt_deg': tilt, 'yaw_offset_deg': yaw,
                        'flip': flip, 'stage': stage, 'error': str(error),
                        'collision_joint_deg': getattr(error, 'collision_joint_deg', None),
                        'path_fraction': getattr(error, 'path_fraction', None)})
    summary = base.planning_failure_summary(rejections, labels)
    count = len(variants)
    raise base.BagPlanningFailure(
        f'提手抓取完整路径未通过：已检查 {count} 个候选；{summary}；详见 planning_failure.json',
        {'status': 'no_feasible_path', 'candidate_count': count,
         'candidate_rejections': errors,
         'candidate_rejection_details': rejections,
         'elapsed_s': base.time.monotonic() - started,
         'motion_commanded': False})


def _context(name):
    return common.context('gbag2' if name == 'gbag' else name)


def finish_after_close(arm, frame, mask, g, plan, c, client, q, width, scene):
    global _released
    start = model_pose(q, base.guard.CAL['robot_model'])
    scene.grasp = start
    scene.g = {**g, 'grasp_j1_deg': float(q[0])}
    lift_reference = None
    if c.get('visual_lift_verification', True) and client is not None:
        lift_reference = base.capture_lift_reference(arm, client, g, c, width)
        start = model_pose(lift_reference[2], base.guard.CAL['robot_model'])
        scene.grasp = start
    arm.event('lifting', f"闭合完成，按 {c['lift_speed_percent']}% 连续抬升")
    carry = scene.swept(release_sliding_contact=True)
    previous_speed = arm.speed
    arm.speed = c['lift_speed_percent']
    try:
        base.move_checked(arm, carry, plan['lift_deg'][-1], 0., width, True, True)
    finally:
        arm.speed = previous_speed
    if c.get('visual_lift_verification', True):
        if lift_reference is None:
            evidence = base.verify_lift(arm, client, g, c, start, frame, mask, width)
        else:
            before, before_mask, _, complete = lift_reference
            evidence = base.verify_lift(
                arm, client, g, c, start, before, before_mask, width, complete)
    else:
        lifted = np.array(arm.state(holding=width)['joints_mdeg']) / 1000
        displacement = (model_pose(lifted, base.guard.CAL['robot_model'])[:3, 3]
                        - start[:3, 3])
        if (abs(displacement[2] - c['lift_m']) > .0015
                or np.linalg.norm(displacement[:2]) > .0015):
            raise RuntimeError('末端抬升位移未达到目标，未执行转角')
        evidence = {'status': 'visual_verification_skipped_by_user',
                    'model_displacement_m': displacement.tolist(),
                    'actual_bag_pickup_verified': False}
        base.write_json(arm.run / 'lift_check.json', evidence)
    arm.state(holding=width)
    detours = plan.get('transfer_waypoints_deg', [])
    arm.event('transferring',
              ('抬升完成，经避让点连续运动至图一固定目标'
               if detours else '抬升完成，连续运动至图一固定目标'))
    previous_speed = arm.speed
    previous_tolerance = arm.arrival_tolerance_mdeg
    arm.speed = c.get('transfer_speed_percent', arm.speed)
    arm.arrival_tolerance_mdeg = round(FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG * 1000)
    try:
        for target in [*detours, plan['place_deg']]:
            base.move_checked(arm, carry, target, 0., width, True, True)
    finally:
        arm.speed = previous_speed
        arm.arrival_tolerance_mdeg = previous_tolerance
    actual = np.array(arm.state(holding=width)['joints_mdeg']) / 1000
    if max(abs(actual - np.array(plan['place_deg']))) > FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG:
        raise RuntimeError('图一六轴目标误差超过 1.5°，未进入图二')
    base.write_json(arm.run / 'transfer_waypoint.json', {
        'source': 'user_image_1', 'target_deg': plan['place_deg'],
        'actual_deg': actual.tolist(),
        'transfer_waypoints_deg': detours,
        'arrival_tolerance_deg': FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG})
    tilt = plan['release_tilt']
    sweep = scene.swept(release_sliding_contact=True)
    arm.event('tilting_release', '图一已到位，连续运动至图二固定目标')
    previous_speed = arm.speed
    previous_tolerance = arm.arrival_tolerance_mdeg
    arm.speed = c.get('release_speed_percent', 1)
    arm.arrival_tolerance_mdeg = round(FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG * 1000)
    try:
        base.move_checked(arm, sweep, tilt['target_deg'], 0., width, True, True)
    finally:
        arm.speed = previous_speed
        arm.arrival_tolerance_mdeg = previous_tolerance
    tilted = np.array(arm.state(holding=width)['joints_mdeg']) / 1000
    tilted_pose = model_pose(tilted, base.guard.CAL['robot_model'])
    actual_pitch = float(np.degrees(np.arcsin(np.clip(-tilted_pose[2, 2], -1, 1))))
    if max(abs(tilted - np.array(tilt['target_deg']))) > FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG:
        raise RuntimeError('图二六轴目标误差超过 1.5°，未松爪')
    sweep.check(tilted, 0., attached=True, contact=True)
    base.write_json(arm.run / 'release_tilt.json', {
        'planned': tilt, 'actual_deg': tilted.tolist(),
        'actual_pitch_deg': actual_pitch,
        'arrival_tolerance_deg': FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG})
    arm.event('releasing', '图二已到位，张爪释放外卖袋')
    released = arm.open_empty(c['open_feedback_mm'], effort_mNm=150,
                              initial_effort_limit_nm=None,
                              require_arm_stationary=False)
    result = {'status': 'gbag_transfer_release_completed', 'lift': evidence,
              'j1_delta_deg': float(actual[0] - q[0]),
              'released_opening_feedback_mm': released,
              'physical_release_visually_verified': False,
              'release_pitch_deg': actual_pitch,
              'arrival_tolerance_deg': FIXED_WAYPOINT_ARRIVAL_TOLERANCE_DEG,
              'sequence': ['image_1', 'image_2', 'open', 'up0'],
              'state': arm.state(), 'gripper': telemetry(arm)}
    base.write_json(arm.run / 'result.json', result)
    try:
        after, _ = arm.capture()
        base.save_frame(arm.run, 'after_release', after)
        result['release_image'] = 'after_release.png'
    except RuntimeError as error:
        result['release_image_error'] = str(error)
    base.write_json(arm.run / 'result.json', result)
    base.publish(arm.run, '闭合、抬升、转角与张爪指令流程完成；下一步执行 up0',
                 phase='released')
    _released = True


def _install_gbag2_policy():
    base.CONFIG = CONFIG
    base.load_config = load_config
    base.BagController = BagController
    base.configured_waypoints = configured_waypoints
    base.waypoint_report = waypoint_report
    base.measure_handle = measure_handle
    base.plan_pick = plan_pick
    base.soft_handle_finger_contact = soft_handle_contact
    base.check_targets = check_targets
    base.material_mask = material_mask
    base.context = _context
    base.finish_after_close = finish_after_close
    common.check_targets = check_targets
    gbag_motion.check_boundary_feedback = check_boundary_feedback
    gbag_geometry_worker.GeometryWorker = gbag2_geometry_worker.GeometryWorker


def _run_up0():
    # up0's commanded waypoint and zero target remain under the standard
    # limits. Only its initial feedback check must accept the just-reached
    # image-two J1 while the arm begins returning toward the normal range.
    import go_zero
    common.check_targets = _STANDARD_CHECK_TARGETS
    gbag_motion.check_boundary_feedback = _STANDARD_BOUNDARY_FEEDBACK
    go_zero.check_boundary_feedback = check_boundary_feedback
    go_zero.HOMING_PERCENT = ARM_SPEED_PERCENT
    go_zero.HomingController.max_speed_percent = ARM_SPEED_PERCENT
    previous_argv = sys.argv
    try:
        sys.argv = ['up0', '--execute', '--speed', str(ARM_SPEED_PERCENT)]
        print(f'释放完成，自动以 {ARM_SPEED_PERCENT}% 执行 up0 回零…', flush=True)
        return go_zero.main()
    finally:
        sys.argv = previous_argv


def main():
    global _released
    _released = False
    _install_gbag2_policy()
    # gbag2 has one fixed arm speed. Remove legacy per-phase overrides so an
    # older launch command cannot accidentally restore 3%/17% motion.
    previous_argv = sys.argv
    normalized = [previous_argv[0]]
    skip_value = False
    for argument in previous_argv[1:]:
        if skip_value:
            skip_value = False
            continue
        if argument in ('--speed', '--turn-speed'):
            skip_value = True
            continue
        if argument.startswith('--speed=') or argument.startswith('--turn-speed='):
            continue
        normalized.append(argument)
    try:
        sys.argv = normalized
        result = base.main()
        if _released:
            _run_up0()
        return result
    finally:
        sys.argv = previous_argv


# Worker compatibility: gbag2_geometry_worker imports this module as ``gbag``.
BagPlanningFailure = base.BagPlanningFailure
BagScene = base.BagScene
plan_probe = base.plan_probe


if __name__ == '__main__':
    raise SystemExit(main())
