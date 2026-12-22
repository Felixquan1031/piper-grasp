#!/usr/bin/env python3
"""Bottle-only transfer/return helpers and continuation CLI; never regrasp.

Default: describe fixed commands without hardware (model check for old profiles).
--execute --confirm-held follows the configured transfer, ending at the
observation hold or completing the release cycle. --home-only admits zero,
observation, image 1 or image 2.
"""
import argparse
from contextlib import nullcontext
import copy
import itertools
import json
import time
from pathlib import Path

import numpy as np
import yaml

import common
from piper_gripper.channel import telemetry
from piper_gripper import Close, channel
from piper_gripper.resume import held_width
import bottle_pick as bottle
from bottle_controller import BOTTLE_HOLDING_OPENING_TOLERANCE_MM
from eye_in_hand_toolkit.planning_limits import require_planned_j5
from gripper_release_guard import ReleaseOpeningMonitor, ReleaseFeedbackError


LOCATIONS = common.ROOT / 'tools/pick_and_place/locations.yaml'
CLAIM = 'bottle_release_claim.json'
# Legacy effective configs keep the 2026-09-22 one-degree allowance.  A bottle
# task may explicitly request at most three degrees; joint limits, clockwise
# direction, endpoint arrival and full collision checks keep their own bounds.
J1_TRANSFER_NOMINAL_SPAN_DEG = 180.
J1_TRANSFER_SPAN_ALLOWANCE_DEG = 1.
BOTTLE_STREAM_CORRIDOR_TOLERANCE_DEG = bottle.PATH_TOLERANCE_DEG
# The reduced 400 mNm hold can settle near 0.28 N·m after a verified lift.
# This gate is specific to transfer; contact seating/lift keep their own bounds.
BOTTLE_TRANSFER_HOLD_MIN_EFFORT_NM = .25
BOTTLE_TRANSFER_HOLD_MAX_EFFORT_NM = .62
FIXED_WAYPOINT_PROFILE = 'fixed_waypoints'
FIXED_TRANSFER_MAX_SPEED_PERCENT = 28


def read_json(path):
    return json.loads(Path(path).read_text())


def checked_run(path):
    path = Path(path).resolve()
    path.relative_to((common.ROOT / 'results/user_samples').resolve())
    if not path.is_dir():
        raise ValueError('找不到来源运行目录')
    return path


def joint_vector(value):
    value = np.asarray(value, float)
    if value.shape != (6,) or not np.isfinite(value).all():
        raise ValueError('关节角必须是六个有限值')
    common.check_targets(np.rint(value * 1000).astype(int).tolist())
    return value


def fixed_waypoint_settings(config):
    """Validate the user's endpoints without solving or sampling a path."""
    settings = config.get('bottle_transfer', {})
    if settings.get('profile') != FIXED_WAYPOINT_PROFILE:
        raise ValueError('固定水瓶标点流程需要 fixed_waypoints 配置')
    if not np.isclose(config.get('lift_m', float('nan')), .040, rtol=0, atol=1e-9):
        raise ValueError('固定水瓶标点流程必须提起 40 mm')
    placement = config.get('placement') or {}
    if placement.get('approach_joint_deg') is None or placement.get('release_joint_deg') is None:
        raise ValueError('固定水瓶流程必须配置图一转运标点和图二释放标点')
    intermediate = joint_vector(placement['approach_joint_deg'])
    release = joint_vector(placement['release_joint_deg'])
    via_observation = settings.get('via_observation_before_path1', False)
    if type(via_observation) is not bool:
        raise ValueError('via_observation_before_path1 必须是布尔值')
    stop_at_transition = settings.get('stop_at_observation_transition', False)
    if type(stop_at_transition) is not bool or (stop_at_transition and not via_observation):
        raise ValueError('stop_at_observation_transition 必须为布尔值，且停靠时须启用观察位过渡')
    if via_observation:
        joint_vector(config.get('observe_joint_deg'))
    reverse=settings.get('return_via_placement_trace',False)
    if type(reverse) is not bool:
        raise ValueError('return_via_placement_trace 必须是布尔值')
    if reverse and not stop_at_transition:
        require_planned_j5([intermediate,release],'水瓶放置目标',
                           upper_only=not config.get('as2w_calibrated_placement'))
    retreat = placement.get('retreat_joint_deg')
    if retreat is not None and not np.allclose(joint_vector(retreat), intermediate, rtol=0, atol=1e-9):
        raise ValueError('固定水瓶流程释放后必须返回图一标点')
    if settings.get('return_home_after_release') is not True:
        raise ValueError('固定水瓶流程必须在释放后返回图一标点并回零')
    _validated_speed_percent(settings.get('speed_percent', 18), '水瓶固定标点转运',
                             maximum=FIXED_TRANSFER_MAX_SPEED_PERCENT)
    configured_home_speed(config)
    return intermediate, release


def fixed_placement(config):
    intermediate, release = fixed_waypoint_settings(config)
    if config['bottle_transfer'].get('stop_at_observation_transition', False):
        return {'profile': FIXED_WAYPOINT_PROFILE, 'transition_deg': config['observe_joint_deg'],
                'automatic_release': False, 'release_deg': None,
                'transfer_route': None, 'post_lift_path_planned': False}
    return {'profile': FIXED_WAYPOINT_PROFILE,
            'approach_deg': intermediate.tolist(), 'release_deg': release.tolist(),
            'retreat_deg': intermediate.tolist(),
            'approach_source': 'user_fixed_joint_deg',
            'release_source': 'user_fixed_joint_deg',
            'retreat_source': 'return_to_image_1',
            'transfer_route': None, 'post_lift_path_planned': False}


def fixed_home_route(start, config, stationary_object=None):
    """Describe the two fixed commands; this performs no home planning."""
    intermediate, _ = fixed_waypoint_settings(config)
    speed = configured_home_speed(config)
    nodes = [
        {'name': 'return_image_1', 'coordinated': True, 'joint_deg': intermediate.tolist()},
        {'name': 'direct_home', 'coordinated': True, 'joint_deg': [0.] * 6},
    ]
    for node in nodes:
        node.update(execution_profile='single_endpoint_then_check', speed_percent=speed)
    return {'profile': FIXED_WAYPOINT_PROFILE, 'start_deg': joint_vector(start).tolist(),
            'waypoints': nodes, 'target_deg': [0.] * 6, 'speed_percent': speed,
            'retreat_joint_deg': intermediate.tolist(), 'retreat_raise_m': 0.,
            'object_attached_after_release': False,
            'path_planned': False, 'samples_checked': 0, 'geometry_checked': False,
            'scope': 'user_fixed_endpoints_joint_and_gripper_feedback'}


def fixed_transfer_route(start, config):
    intermediate, release = fixed_waypoint_settings(config)
    speed = config['bottle_transfer'].get('speed_percent', 18)
    nodes = []
    if config['bottle_transfer'].get('via_observation_before_path1', False):
        stop = config['bottle_transfer'].get('stop_at_observation_transition', False)
        nodes.append({
            'name': 'observation_transition', 'coordinated': True,
            'joint_deg': joint_vector(config['observe_joint_deg']).tolist(),
            'source': 'observe_joint_deg', 'speed_percent': speed,
            'execution_profile': 'stop_and_hold' if stop else 'transit_waypoint',
            'position_accuracy_checked': stop, 'visual_check_required': False})
        if stop:
            return {'profile': FIXED_WAYPOINT_PROFILE, 'start_deg': joint_vector(start).tolist(),
                    'waypoints': nodes, 'target_deg': nodes[0]['joint_deg'],
                    'automatic_release': False, 'automatic_retreat': False, 'automatic_home': False,
                    'post_lift_path_planned': False, 'samples_checked': 0, 'geometry_checked': False,
                    'scope': 'hold_bottle_at_observation_transition'}
    nodes.extend([
        {'name': 'image_1', 'coordinated': True, 'joint_deg': intermediate.tolist(),
         'execution_profile': 'single_endpoint_then_check'},
        {'name': 'image_2_release', 'coordinated': True, 'joint_deg': release.tolist(),
         'execution_profile': 'single_endpoint_then_check'}])
    for node in nodes:
        node['speed_percent'] = speed
    return {'profile': FIXED_WAYPOINT_PROFILE, 'start_deg': joint_vector(start).tolist(),
            'release_deg': release.tolist(),
            'waypoints': nodes,
            'home_plan': fixed_home_route(release, config),
            'automatic_home': True, 'automatic_retreat': True,
            'post_lift_path_planned': False, 'samples_checked': 0,
            'geometry_checked': False,
            'scope': 'user_fixed_endpoints_joint_and_gripper_feedback'}


def load_source(path):
    source = checked_run(path)
    if (source / CLAIM).exists():
        raise RuntimeError('该次抬升已有转运执行记录；禁止重放，请检查续接日志')
    if (source/'ERROR.json').is_file():
        return load_transfer_hold_interruption(source)
    result = read_json(source / 'result.json')
    if result.get('status') != 'bottle_pick_verified' or result.get('automatic_release') is not False:
        raise RuntimeError('来源必须是已完成夹持及抬升、尚未释放的水瓶任务')
    if (source / 'ERROR.json').exists() or (source / 'release.json').exists():
        raise RuntimeError('来源含停止或释放记录，不能按成功抬升续接')
    resume = read_json(source / 'resume_validation.json')
    geometry_source = checked_run(resume['source_run'])
    geometry = read_json(geometry_source / 'geometry.json')
    contact = read_json(source / 'contact.json')
    lift = read_json(source / 'lift_plan.json')
    if not bottle.grasp_contact_confirmed(contact):
        raise RuntimeError('来源缺少稳定夹持证据')
    displacement = np.asarray(result['model_lift_mm'], float)
    if (displacement.shape != (3,) or not np.isfinite(displacement).all()
            or displacement[2] < 38 or np.linalg.norm(displacement[:2]) > 1.5):
        raise RuntimeError('来源抬升位移未通过')
    q = joint_vector(np.asarray(result['state']['joints_mdeg']) / 1000)
    if np.max(abs(q - joint_vector(lift['lift_deg']))) > .3:
        raise RuntimeError('来源反馈不在最终抬升位')
    attached = np.asarray(lift['T_flange_object'], float)
    if (attached.shape != (4, 4) or not np.isfinite(attached).all()
            or not np.allclose(attached[3], [0, 0, 0, 1])
            or not np.allclose(attached[:3, :3].T @ attached[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(attached[:3, :3]), 1)):
        raise ValueError('来源夹持变换无效')
    return {'source': source, 'result': result, 'geometry': geometry,
            'attached': attached, 'joint_deg': q, 'contact': contact}


from piper_gripper.transfer import holding_joint_tolerance


def holding_joint_window_stable(samples):
    """Recognize discrete near-zero wrist reports without changing any target."""
    values=np.asarray(samples,float)
    if values.ndim!=2 or values.shape[1:]!=(6,) or not np.isfinite(values).all():return False
    normalized=values.copy()
    for axis in (3,5):
        column=values[:,axis];nonzero=column[abs(column)>50]
        if (len(nonzero) and np.max(abs(column))<=500 and np.min(abs(nonzero))>=300
                and np.ptp(nonzero)<=150 and np.all(np.sign(nonzero)==np.sign(nonzero[0]))):
            normalized[abs(column)>50,axis]=np.sign(nonzero[0])*350
    return common.grasp_joint_window_stable(normalized)


def load_transfer_hold_interruption(source):
    """Admit only the recorded pre-transfer hold stop after a verified lift."""
    if not source.name.endswith('_bottle'):
        raise RuntimeError('仅接受水瓶主流程的转运前保持停机记录')
    required=('ERROR.json','contact.json','geometry.json','lift_plan.json','lift_progress.json',
              'transfer_plan.json','transfer_hold_command.json','transfer_hold.jsonl',
              'stop_hold.json','can_transmit.jsonl')
    if any(not (source/name).is_file() for name in required):
        raise RuntimeError('转运前保持停机记录不完整，不能续接')
    error=read_json(source/'ERROR.json')
    if error.get('error')!='转运保持准备期间关节离开原停位，未推进释放路径':
        raise RuntimeError('只接受已提起、尚未转运的保持准备关节误停记录')
    if any((source/name).exists() for name in ('transfer_progress.json','release_ready.json',
            'release_completed.json','result.json','home_result.json')):
        raise RuntimeError('来源已执行固定标点或释放动作，不能重复续接')
    contact=read_json(source/'contact.json');lift=read_json(source/'lift_plan.json')
    transfer=read_json(source/'transfer_plan.json')
    hold=read_json(source/'transfer_hold_command.json')
    if (contact.get('status')!='torque_threshold_grasped' or not bottle.grasp_contact_confirmed(contact)
            or transfer.get('profile')!=FIXED_WAYPOINT_PROFILE
            or not isinstance(contact.get('hold_effort_mNm'),int)
            or not 300<=hold.get('effort_mNm',0)<contact['hold_effort_mNm']<=650):
        raise RuntimeError('来源不是阈值抓取后被旧较低保持命令中断的固定标点任务')
    steps=read_json(source/'lift_progress.json').get('steps',[])
    displacement=np.asarray(steps[-1].get('model_displacement_mm',[]) if steps else [],float)
    if (displacement.shape!=(3,) or not np.isfinite(displacement).all()
            or abs(displacement[2]-40)>1.5 or np.linalg.norm(displacement[:2])>1.5):
        raise RuntimeError('来源未完成 40 mm 提起，不跳到转运')
    stopped=read_json(source/'stop_hold.json')
    if stopped.get('arm_hold_sent') is not True:
        raise RuntimeError('来源未确认关节停位保持，不自动续接')
    packets=[json.loads(line) for line in (source/'can_transmit.jsonl').read_text().splitlines() if line.strip()]
    joints=[];stamps=[]
    for can_id in ('0x155','0x156','0x157'):
        packet=next((row for row in reversed(packets) if row.get('can_id')==can_id),None)
        if (packet is None or not str(packet.get('sdk_result','')).startswith('SEND_MESSAGE_SUCCESS')
                or abs(packet['time']-error['time'])>.5):
            raise RuntimeError('来源缺少新鲜成功的六轴停位命令')
        data=bytes.fromhex(packet['data'])
        if len(data)!=8:raise RuntimeError('来源停位命令长度错误')
        joints.extend(int.from_bytes(data[i:i+4],'big',signed=True)/1000 for i in (0,4))
        stamps.append(packet['time'])
    if max(stamps)-min(stamps)>.05:raise RuntimeError('六轴停位命令不属于同一组')
    q=joint_vector(joints);lift_target=joint_vector(lift['lift_deg'])
    if np.any(abs(q-lift_target)>holding_joint_tolerance(lift_target,q)+1e-9):
        raise RuntimeError('来源停位已离开最终提起姿态，不自动续接')
    rows=[json.loads(line) for line in (source/'transfer_hold.jsonl').read_text().splitlines() if line.strip()]
    if not rows:raise RuntimeError('来源缺少转运保持反馈')
    attached=np.asarray(lift['T_flange_object'],float)
    if (attached.shape!=(4,4) or not np.isfinite(attached).all()
            or not np.allclose(attached[3],[0,0,0,1])
            or not np.allclose(attached[:3,:3].T@attached[:3,:3],np.eye(3),atol=1e-6)
            or not np.isclose(np.linalg.det(attached[:3,:3]),1)):
        raise RuntimeError('来源瓶体夹持变换无效')
    return {'source':source,'geometry':read_json(source/'geometry.json'),'attached':attached,
            'joint_deg':q,'lift_target_deg':lift_target,'contact':contact,'restore_torque_hold':True,
            'result':{'status':'interrupted_before_fixed_transfer','gripper':rows[-1]}}


def calibrated_release(locations=LOCATIONS):
    document = yaml.safe_load(Path(locations).read_text())
    if document.get('units', {}).get('joint_angles') != 'degree':
        raise ValueError('位置配置的关节角单位必须为 degree')
    return joint_vector(document['locations']['basket']['placements']['bottle']['release']['joint_deg'])


def verify_held(source, q, grip):
    q = joint_vector(q)
    anchor = source['joint_deg']
    tolerance=(holding_joint_tolerance(anchor,q) if source.get('restore_torque_hold')
               else np.full(6,.4))
    if np.any(abs(q-anchor)>tolerance+1e-9):
        raise RuntimeError('当前关节已离开来源抬升位；未发送转运命令')
    if source.get('restore_torque_hold'):
        target=source['lift_target_deg']
        if np.any(abs(q-target)>holding_joint_tolerance(target,q)+1e-9):
            raise RuntimeError('当前关节已离开来源提起终点；未发送转运命令')
    return held_width(source, grip)


def j1_span_allowance(config):
    raw = config.get('bottle_transfer', {}).get(
        'j1_span_allowance_deg', J1_TRANSFER_SPAN_ALLOWANCE_DEG)
    if (isinstance(raw, bool) or not isinstance(raw, (int, float))
            or not np.isfinite(raw) or not 0 <= float(raw) <= 3):
        raise ValueError('水瓶顺时针 J1 行程余量必须为 0–3° 的有限数值')
    return float(raw)


def transfer_nodes(start, release, config):
    """Build a low route with a protected direct finish after the J1 turn."""
    if config.get('bottle_transfer', {}).get('profile') == FIXED_WAYPOINT_PROFILE:
        return fixed_transfer_route(start, config)['waypoints']
    start, release = joint_vector(start), joint_vector(release)
    if release[0] >= start[0]:
        raise RuntimeError('水瓶转运仅允许当前桌面侧向篮子侧的顺时针 J1 路径')
    span = float(start[0] - release[0])
    allowance = j1_span_allowance(config)
    maximum = J1_TRANSFER_NOMINAL_SPAN_DEG + allowance
    if span > maximum:
        raise RuntimeError(f'水瓶顺时针 J1 行程 {span:.6f}° 超过允许上限 {maximum:g}°'
                           f'（{J1_TRANSFER_NOMINAL_SPAN_DEG:g}° + 临时余量 '
                           f'{allowance:g}°）；'
                           f'起点 {start[0]:.6f}°，释放位 {release[0]:.6f}°')
    parameters = config['bottle_transfer']
    if parameters.get('profile') == 'low_v2':
        return low_transfer_nodes(start, release, parameters)
    j2, j3 = float(parameters['fold_j2_deg']), float(parameters['fold_j3_deg'])
    if not 30 <= j2 <= 60 or not -130 <= j3 <= -105:
        raise ValueError('水瓶内收参数超出已检查的搜索范围')
    updates = [('raise_and_retract', 1, j2), ('fold_elbow', 2, j3),
               ('align_j4', 3, release[3]), ('align_j5', 4, release[4]),
               ('align_j6', 5, release[5]), ('clockwise_turn', 0, release[0]),
               ('basket_extend', 1, release[1]), ('basket_release_pose', 2, release[2])]
    previous = start.copy()
    nodes = []
    for name, axis, value in updates:
        target = previous.copy()
        target[axis] = value
        joint_vector(target)
        nodes.append({'name': name, 'axis': axis, 'joint_deg': target.tolist()})
        previous = target
    return nodes


def node_builder(start):
    current = joint_vector(start).copy()
    nodes = []
    def append(name, axis, value):
        current[axis] = float(value)
        joint_vector(current)
        nodes.append({'name': name, 'axis': axis, 'joint_deg': current.tolist()})
    return current, nodes, append


def paired_nodes(current, append, target, step, order, name):
    if not 5 <= step <= 20:
        raise ValueError('水瓶肩肘交替步长必须在 5–20°')
    initial = current.copy()
    count = max(1, int(np.ceil(max(abs(target[1:3] - initial[1:3])) / step)))
    for index, row in enumerate(np.linspace(initial, target, count + 1)[1:], 1):
        for axis in order:
            append(f'{name}_{index}_j{axis+1}', axis, row[axis])


def low_transfer_nodes(start, release, p):
    q, nodes, append = node_builder(start)
    prepare = float(p['prepare_j2_deg'])
    minimum_prepare = minimum_preparation_angle(p)
    fold2, fold3, fold5 = (float(p[key]) for key in
                          ('fold_j2_deg', 'fold_j3_deg', 'fold_j5_deg'))
    if not (minimum_prepare <= prepare <= 85 and 35 <= fold2 <= 60
            and -75 <= fold3 <= -40 and 20 <= fold5 <= 55):
        raise ValueError('低位水瓶中转参数超出范围')
    # Reorient the wrist BEFORE deeply folding the elbow. The old reversed
    # order raised the bottle nearly one metre in the base frame.
    append('modest_clearance', 1, prepare)
    append('prepare_wrist', 4, p['prepare_j5_deg'])
    append('align_j4', 3, 0)
    append('align_j6', 5, 0)
    append('low_fold_shoulder', 1, fold2)
    append('low_fold_elbow', 2, fold3)
    append('low_fold_wrist', 4, fold5)
    append('clockwise_turn', 0, release[0])
    # Once J1 has completed the clockwise turn, the basket side is clear in
    # this fixed installation.  The previous implementation restarted MOVEJ
    # eleven times here (wrist axes plus alternating J2/J3 steps).  The full
    # segment is collision-checked below; execution sends one endpoint and
    # checks the actual pose after arrival, without streamed intermediate goals.
    joint_vector(release)
    nodes.append({'name': 'basket_release_direct', 'axis': None,
                  'axes': [1, 2, 3, 4, 5], 'coordinated': True,
                  'execution_profile': 'single_endpoint_then_check',
                  'joint_deg': release.tolist()})
    return nodes


def bottle_top_z(q, geometry, attached):
    pose = bottle.model_pose(q, common.guard.CAL['robot_model']) @ attached
    top = pose[:3, 3] + pose[:3, 2] * geometry.get('collision_height_m', geometry['height_m'])
    return float(max(pose[2, 3], top[2]) + geometry['radius_m'] * np.linalg.norm(pose[:2, 2]))


def check_transfer_pose(q, geometry, attached, config, cancel=lambda: None):
    clearance = check_pose(q, geometry, attached, cancel)
    ceiling = config.get('bottle_transfer', {}).get('maximum_bottle_top_z_m')
    if ceiling is not None:
        if not .30 <= float(ceiling) <= .60:
            raise ValueError('水瓶转运高度上限必须在基座坐标 Z=0.30–0.60 m')
        if bottle_top_z(q, geometry, attached) > ceiling:
            raise RuntimeError('水瓶转运超过低位高度上限，未改用高位绕行')
    return clearance


def check_pose(q, geometry, attached, cancel=lambda: None):
    joint_vector(q)
    clearance = bottle.attached_bottle_table_clearance(q, attached, geometry)
    if not np.isfinite(clearance) or clearance < .010:
        raise RuntimeError('转运带瓶包络距支撑平面不足 10 mm')
    common.robot_collision([q], geometry, opening=2 * geometry['radius_m'],
                           attached=attached, cancel=cancel)
    return clearance


class TransferPlanningFailure(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message)
        self.transfer_report = report


def minimum_preparation_angle(parameters):
    value=parameters.get('minimum_prepare_j2_deg',70.)
    if (isinstance(value,bool) or not isinstance(value,(int,float))
            or not np.isfinite(value) or not 55<=value<=70):
        raise ValueError('低位准备 J2 搜索下界必须为 55–70°；净空和高度保护保持不变')
    return float(value)


def preparation_candidates(config):
    p = config['bottle_transfer']
    nominal = float(p['prepare_j2_deg'])
    minimum = minimum_preparation_angle(p)
    # A fixed preparation J2 was fitted to one grasp. Fresh IK may change the
    # other joints, making the same wrist turn dip the bottle into the table.
    # Search only this bounded, low-height family, never the old high route.
    values = p.get('prepare_j2_candidates_deg')
    if values is None:
        values = [nominal - 2 * i for i in range(8) if nominal - 2 * i >= minimum]
    values = np.asarray(values, float)
    if (values.ndim != 1 or not 1 <= len(values) <= 8 or not np.isfinite(values).all()
            or np.any(values < minimum) or np.any(values > 85)
            or abs(values[0] - nominal) > 1e-8 or np.any(np.diff(values) >= 0)):
        raise ValueError(f'低位准备 J2 候选必须从标称角度向下递减，且位于 {minimum:g}–85°，最多 8 个')
    margin = float(p.get('preparation_support_clearance_m', .020))
    if not .015 <= margin <= .030:
        raise ValueError('腕部变姿的规划净空必须为 15–30 mm；运行保护仍为 10 mm')
    return values, margin


def check_route_envelope(start, nodes, geometry, attached, config, preparation_margin, cancel):
    """Cheap FK screening before the full mesh, release and home checks."""
    previous = np.asarray(start, float)
    preparing = True
    ceiling = float(config['bottle_transfer'].get('maximum_bottle_top_z_m', .5))
    if not .30 <= ceiling <= .60:
        raise ValueError('低位转运高度上限必须在基座 Z=0.30–0.60 m')
    for node in nodes:
        if node['name'] == 'clockwise_turn': preparing = False
        path = common.segment(previous, node['joint_deg'])
        heights, clearances = [], []
        for q in path:
            cancel()
            heights.append(bottle_top_z(q, geometry, attached))
            clearances.append(bottle.attached_bottle_table_clearance(q, attached, geometry))
        required = preparation_margin if preparing else .010
        index = int(np.argmin(clearances))
        report = {'waypoint': node['name'], 'minimum_support_clearance_mm': float(min(clearances) * 1000),
                  'required_support_clearance_mm': required * 1000,
                  'maximum_bottle_top_z_m': float(max(heights)),
                  'worst_clearance_joint_deg': path[index].tolist()}
        if not np.isfinite([*heights, *clearances]).all() or min(clearances) < required:
            raise TransferPlanningFailure(
                f"{node['name']}：带瓶包络最低净空 {min(clearances)*1000:.2f} mm，"
                f"要求 {required*1000:g} mm", report)
        if max(heights) > ceiling:
            raise TransferPlanningFailure(
                f"{node['name']}：瓶顶 Z={max(heights):.3f} m 超过低位上限 {ceiling:.3f} m", report)
        previous = np.asarray(node['joint_deg'])


def plan_transfer(start, release, geometry, attached, config, cancel=lambda: None):
    if config.get('bottle_transfer', {}).get('profile') == FIXED_WAYPOINT_PROFILE:
        cancel()
        return fixed_transfer_route(start, config)
    transfer_hold_settings(config)
    if config.get('bottle_transfer', {}).get('profile') != 'low_v2':
        return _plan_transfer_variant(start, release, geometry, attached, config, cancel)
    candidates, margin = preparation_candidates(config)
    trials = []
    for prepare in candidates:
        cancel()
        trial = copy.deepcopy(config)
        trial['bottle_transfer']['prepare_j2_deg'] = float(prepare)
        try:
            nodes = transfer_nodes(start, release, trial)
            check_route_envelope(start, nodes, geometry, attached, trial, margin, cancel)
            result = _plan_transfer_variant(start, release, geometry, attached, trial, cancel, nodes)
        except RuntimeError as error:
            # Planning timeout / user cancellation must not be mistaken for a
            # bad geometric candidate, including a caller running as __main__.
            if isinstance(error, common.StopRequested) or hasattr(error, 'planning_report'):
                raise
            trials.append({'prepare_j2_deg': float(prepare), 'status': 'rejected',
                           'reason': str(error), 'diagnostic': getattr(error, 'transfer_report', None)})
            continue
        result['preparation_search'] = {
            'nominal_j2_deg': float(config['bottle_transfer']['prepare_j2_deg']),
            'selected_j2_deg': float(prepare), 'planning_clearance_m': margin,
            'rejected': trials, 'high_route_fallback': False}
        return result
    raise TransferPlanningFailure('低位转运准备姿态均未通过：' + '；'.join(
        f"J2={row['prepare_j2_deg']:g}° {row['reason']}" for row in trials),
        {'status': 'no_safe_low_transfer', 'attempts': trials, 'high_route_fallback': False})


def _plan_transfer_variant(start, release, geometry, attached, config, cancel=lambda: None, nodes=None):
    nodes = transfer_nodes(start, release, config) if nodes is None else nodes
    previous = np.asarray(start, float)
    minimum = float('inf')
    count = 0
    highest = -float('inf')
    for node in nodes:
        target = np.asarray(node['joint_deg'])
        leg_minimum = float('inf')
        for q in common.segment(previous, target, spacing=.5):
            cancel()
            clearance = check_transfer_pose(q, geometry, attached, config, cancel)
            highest = max(highest, bottle_top_z(q, geometry, attached))
            minimum = min(minimum, clearance)
            leg_minimum = min(leg_minimum, clearance)
            count += 1
        node['minimum_support_clearance_m'] = leg_minimum
        previous = target
    # Opening is also checked with the still-held bottle at the release pose.
    for opening in np.linspace(2 * geometry['radius_m'], config['actual_max_opening_m'], 8):
        common.robot_collision([release], geometry, opening=float(opening),
                               attached=attached, cancel=cancel)
    home = None
    if config.get('bottle_transfer', {}).get('return_home_after_release', False):
        pose = bottle.model_pose(release, common.guard.CAL['robot_model']) @ attached
        stationary = {**geometry, 'bottom_center_m': pose[:3, 3].tolist(), 'axis': pose[:3, 2].tolist()}
        home = plan_home(release, config, stationary, cancel)
    return {'start_deg': np.asarray(start).tolist(), 'release_deg': release.tolist(),
            'waypoints': nodes, 'samples_checked': count,
            'minimum_support_clearance_m': minimum,
            'maximum_bottle_top_z_m': highest,
            'j1_delta_deg': float(release[0] - start[0]),
            'j1_span_policy': {'nominal_limit_deg': J1_TRANSFER_NOMINAL_SPAN_DEG,
                               'temporary_allowance_deg': j1_span_allowance(config),
                               'excess_over_nominal_deg': max(
                                   0., float(start[0] - release[0]) - J1_TRANSFER_NOMINAL_SPAN_DEG)},
            'direction': 'clockwise', 'single_axis_legs': True,
            'scope': 'robot/self/camera/attached_bottle/table_model',
            'unmodelled_obstacles': ['takeout_bag', 'basket_walls', 'cables'],
            'automatic_home': home is not None, 'automatic_retreat': home is not None,
            'home_plan': home}


def _validated_speed_percent(value, label, *, maximum=bottle.MAX_JOINT_SPEED_PERCENT):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or not 1 <= value <= maximum):
        raise ValueError(f'{label}速度须为 1–{maximum}% 的整数')
    return int(value)


def configured_home_speed(config):
    """Return the empty-tool return speed without changing bottle transfer speed.

    Older effective configs have only ``speed_percent``; preserve their
    behavior. Only the verified empty-tool return accepts up to 36 percent;
    grasp and other loaded motions retain their original 18-percent cap;
    the fixed-waypoint transfer accepts up to 28 percent.
    """
    settings = config.get('bottle_transfer', {})
    raw = settings.get('home_speed_percent', settings.get('speed_percent', 18))
    return _validated_speed_percent(raw, '水瓶释放后回零', maximum=36)


def plan_home(start, config, stationary_object=None, cancel=lambda: None):
    """Raise the empty tool once, then perform one checked endpoint home.

    A released object is fixed in space, never incorrectly attached to the wrist.
    Basket walls, possible bottle tumbling and other obstacles remain unmodelled.
    """
    if config.get('bottle_transfer', {}).get('profile') == FIXED_WAYPOINT_PROFILE:
        cancel()
        return fixed_home_route(start, config, stationary_object)
    q, nodes, append = node_builder(start)
    p = config['bottle_transfer']
    raised = bottle.model_pose(q, common.guard.CAL['robot_model']).copy()
    rise = float(p.get('retreat_raise_m', .08))
    if not .05 <= rise <= .10:
        raise ValueError('水瓶释放后撤离高度须为 50–100 mm')
    raised[2, 3] += rise
    retreat = bottle.solve_ik(raised, q, common.guard.CAL)
    if abs(retreat[0] - q[0]) > .1:
        raise RuntimeError('释放后撤离不能先旋转底座')
    joint_vector(retreat)
    zero = np.zeros(6)
    home_speed = configured_home_speed(config)
    nodes = [
        {'name': 'retreat_raise', 'axis': None, 'axes': list(range(6)),
         'coordinated': True,
         'speed_percent': home_speed,
         'execution_profile': 'single_endpoint_then_check',
         'joint_deg': retreat.tolist()},
        {'name': 'direct_home', 'axis': None, 'axes': list(range(6)),
         'coordinated': True,
         'speed_percent': home_speed,
         'execution_profile': 'single_endpoint_then_check',
         'joint_deg': zero.tolist()},
    ]
    previous = np.asarray(start, float)
    for node in nodes:
        common.robot_collision(common.segment(previous, node['joint_deg']), stationary_object,
            opening=config['actual_max_opening_m'], cancel=cancel)
        previous = np.asarray(node['joint_deg'])
    return {'start_deg': np.asarray(start).tolist(), 'waypoints': nodes,
            'retreat_joint_deg': retreat.tolist(), 'retreat_raise_m': rise,
            'stationary_object': stationary_object, 'target_deg': [0.] * 6,
            'object_attached_after_release': False,
            'profile': 'raise_then_direct_home', 'speed_percent': home_speed}


def close_empty_at_home(arm, config, *, home_verified=False):
    return channel(arm).publish(Close(config, empty_at_home=True, home_verified=home_verified))


def execute_home(arm, plan, config):
    if plan.get('profile') == FIXED_WAYPOINT_PROFILE:
        return execute_fixed_home(arm, plan, config)
    old_motion, old_pose = arm.motion_guard, arm.pose_guard
    old_speed = getattr(arm, 'speed', None)
    home_speed = _validated_speed_percent(
        plan.get('speed_percent', configured_home_speed(config)), '水瓶释放后回零', maximum=36)
    if old_speed is not None:
        arm.speed = home_speed
    def empty_check():
        _empty_gripper_check(arm, config)
    try:
        empty_check()
        for index, node in enumerate(plan['waypoints']):
            state=arm.state()
            actual = np.asarray(state['joints_mdeg'], float) / 1000
            planned = np.asarray(node['joint_deg'], float)
            if node.get('coordinated'):
                target = planned.copy()
            else:
                inactive = np.arange(6) != node['axis']
                state=common.confirm_feedback(arm,'home_static_axes',arm.state,
                    lambda s:np.max(abs(np.asarray(s['joints_mdeg'],float)[inactive]/1000-planned[inactive]))
                        >BOTTLE_STREAM_CORRIDOR_TOLERANCE_DEG,
                    '回零静止轴偏离预检查路径',initial=state)
                actual=np.asarray(state['joints_mdeg'],float)/1000
                target = actual.copy(); target[node['axis']] = planned[node['axis']]
            common.robot_collision(common.segment(actual, target), plan['stationary_object'],
                opening=config['actual_max_opening_m'], cancel=arm.cancel_check)
            geometry_check=common.live_geometry_guard(arm,'geometry_bottle_home',
                lambda q:common.robot_collision([q],plan['stationary_object'],
                    opening=config['actual_max_opening_m'],cancel=arm.cancel_check))
            def endpoint_check(q):
                state=getattr(arm,'last_feedback_state',{})
                common.check_live_boundary_feedback(arm,{**state,
                    'joints_mdeg':np.rint(np.asarray(q)*1000).astype(int).tolist()},300)
                empty_check()
                geometry_check(q)
            arm.motion_guard = None
            arm.pose_guard = endpoint_check
            arm.event('bottle_home', f"水瓶释放后撤离/回零：{node['name']}，只下发终点，到位后检查",
                      execution_profile='single_endpoint_then_check')
            arrival = common.position_only_arrival(arm) if index == len(plan['waypoints']) - 1 else nullcontext()
            with arrival:
                arm.go(target, retry_stopped_short=False)
            common.finish_geometry_confirmation(arm,'geometry_bottle_home',geometry_check)
        state=common.confirm_joint_feedback(arm,np.zeros(6),.3,'水瓶放置完成，但六轴尚未到零')
        actual=np.asarray(state['joints_mdeg'],float)/1000
        arm.motion_guard, arm.pose_guard = old_motion, old_pose
        gripper = None
        if config.get('bottle_transfer', {}).get('close_gripper_after_home', False):
            gripper = close_empty_at_home(arm, config, home_verified=True)
        result = {'status': 'zero_reached', 'actual_deg': actual.tolist(),
                  'gripper_kept_open': gripper is None,
                  'gripper_closed': gripper is not None, 'gripper_home': gripper,
                  'retreat_raise_m': plan['retreat_raise_m'],
                  'speed_percent': home_speed}
        common.write_json(arm.run / 'home_result.json', result)
        return result
    finally:
        arm.motion_guard, arm.pose_guard = old_motion, old_pose
        if old_speed is not None:
            arm.speed = old_speed


def claim_source(source, run):
    # Atomic creation inside the CAN lock; keep claim on interruption as well.
    with (source / CLAIM).open('x') as stream:
        json.dump({'run': str(run.resolve()), 'time': time.time(),
                   'object_type': 'bottle', 'operator_confirmed_held': True}, stream)


from piper_gripper.transfer import (transfer_hold_settings, preserve_torque_grasp_hold,
    prepare_transfer_hold, TransferGripMonitor)


def _fixed_endpoint(arm, target, phase, *, holding=None, endpoint_check=lambda q: None, settle=False):
    """Reach a calibrated target with the selected controller, then check."""
    target = joint_vector(target)
    position_check = settle or phase not in ('observation_transition', 'image_1', 'return_image_1')
    motion_profile=getattr(arm,'bottle_motion_profile','staged')
    synchronized=bool(getattr(arm,'synchronized_motion',False)) or motion_profile=='synchronized'
    endpoint=motion_profile=='endpoint'
    profile=('feedback_synchronized' if synchronized else
             'controller_movej_endpoint' if endpoint else
             'single_endpoint_then_check')
    arm.event('bottle_waypoint', f'水瓶固定标点：{phase}，'+
              ('到达过渡位后停稳并保持夹持' if settle else
               '途经当前1号观察位，不拍照、不校验观察位角度' if phase=='observation_transition' else
               '仅等运动完成并检查夹爪，不校验路径1角度' if not position_check else
               '六轴同步到达后检查' if synchronized else
               '控制器插补到达后检查' if endpoint else '只下发终点，到位后检查'),
              execution_profile=profile)
    arrival = common.position_only_arrival if position_check else common.path1_motion_policy
    with nullcontext() if settle else arrival(arm):
        arm.go(target, holding=holding, retry_stopped_short=False)
    state = arm.state(holding=holding)
    actual = np.asarray(state['joints_mdeg'], float) / 1000
    if position_check:
        state=common.confirm_joint_feedback(arm,target,.3,
            f'水瓶固定标点 {phase} 未到位，停止后续动作',holding=holding,initial=state)
        actual=np.asarray(state['joints_mdeg'],float)/1000
    common.check_boundary_feedback(np.rint(actual * 1000).astype(int).tolist(), 300)
    endpoint_check(actual)
    common.write_json(arm.run / 'transfer_progress.json', {
        'completed': phase, 'target_deg': target.tolist(), 'state': state,
        'position_accuracy_checked':position_check,
        'gripper': telemetry(arm), 'execution_profile': profile})
    return actual


from piper_gripper.release import _empty_gripper_check


def execute_fixed_home(arm, route, config):
    """Return to image 1 and zero, with no IK, path sampling or fallback."""
    intermediate, _ = fixed_waypoint_settings(config)
    old_motion, old_pose, old_speed = arm.motion_guard, arm.pose_guard, arm.speed
    arm.motion_guard = arm.pose_guard = None
    arm.speed = configured_home_speed(config)
    def arrived(q):
        _empty_gripper_check(arm, config)
    try:
        _empty_gripper_check(arm, config)
        continuous=getattr(arm,'smooth_motion_transitions',False)
        if continuous:
            from motion_transitions import execute_route
            targets=([np.zeros(6)] if route.get('already_at_intermediate',False)
                     else [intermediate,np.zeros(6)])
            passages=[]
            with common.position_only_arrival(arm):
                actual=execute_route(arm,targets,velocities=72.,
                    state_check=lambda state:_empty_gripper_check(arm,config,confirm=False)['status']=='clear',
                    on_waypoint=lambda index,q:passages.append(np.asarray(q).copy()),
                    label='bottle_home',feedback_progress_budget_deg=1.5,slow_without_holding=True)
            current=passages[0] if len(targets)>1 else np.asarray(route.get('start_deg',actual),float)
        elif route.get('already_at_intermediate', False):
            current = np.asarray(arm.state()['joints_mdeg'], float) / 1000
            arrived(current)
        else:
            current = _fixed_endpoint(arm, intermediate, 'return_image_1', endpoint_check=arrived)
        _empty_gripper_check(arm, config)
        if not continuous:
            actual = _fixed_endpoint(arm, np.zeros(6), 'direct_home', endpoint_check=arrived)
        gripper = None
        if config['bottle_transfer'].get('close_gripper_after_home', False):
            gripper = close_empty_at_home(arm, config, home_verified=True)
        result = {'status': 'zero_reached', 'profile': FIXED_WAYPOINT_PROFILE,
                  'actual_deg': actual.tolist(), 'return_joint_deg': intermediate.tolist(),
                  'path1_position_accuracy_checked':False, 'return_actual_deg':current.tolist(),
                  'gripper_kept_open': gripper is None, 'gripper_closed': gripper is not None,
                  'gripper_home': gripper, 'retreat_raise_m': 0.,
                  'speed_percent': arm.speed, 'path_planned': False, 'geometry_checked': False}
        common.write_json(arm.run / 'home_result.json', result)
        return result
    finally:
        arm.motion_guard, arm.pose_guard, arm.speed = old_motion, old_pose, old_speed


def prepare_bottle_return(arm, plan, config):
    from bag_return_path import prepare_return_blend
    from go_zero import make_home_scene

    opening = config['actual_max_opening_m']
    backend = getattr(arm, 'gpu_geometry_backend', None)

    def check_samples(samples):
        if backend is not None:
            return backend.observation_path(samples, opening, cancel=arm.cancel_check)['samples']
        scene = make_home_scene(opening)
        rows = []
        for point in samples:
            arm.cancel_check()
            rows.append(scene.check(point))
        return rows

    return prepare_return_blend(plan, config, arm.cancel_check, check_samples)


def fixed_transfer_and_release(arm, width, config, contact=None):
    """End at the configured hold, or transfer, release and return home."""
    intermediate,release_target=fixed_waypoint_settings(config)
    continuous=getattr(arm,'smooth_motion_transitions',False)
    stop_at_transition=config['bottle_transfer'].get('stop_at_observation_transition',False)
    reverse=not stop_at_transition and config['bottle_transfer'].get('return_via_placement_trace',False)
    previous_observer=getattr(arm,'joint_feedback_observer',None)
    if reverse:
        from bag_return_path import PlacementTrace, execute_reverse_return, execute_reverse_return_home
        trace=PlacementTrace(intermediate,release_target,check_path1_position=False,
                             j5_upper_only=not config.get('as2w_calibrated_placement'))

        def start_trace(q):
            trace.record(q)

            def observe(joints):
                if previous_observer is not None:
                    previous_observer(joints)
                trace.record(joints)

            arm.joint_feedback_observer=observe

    speed = _validated_speed_percent(config['bottle_transfer'].get('speed_percent', 18),
                                     '水瓶固定标点转运',
                                     maximum=FIXED_TRANSFER_MAX_SPEED_PERCENT)
    old_motion, old_pose, old_speed = arm.motion_guard, arm.pose_guard, arm.speed
    arm.motion_guard = arm.pose_guard = None
    arm.speed = speed
    try:
        if stop_at_transition and getattr(arm,'high_table_scene',None) is not None:
            state=bottle.fresh_bottle_state(arm,holding=width)
        else:
            state=arm.state(holding=width)
        current = np.asarray(state['joints_mdeg'], float) / 1000
        route = fixed_transfer_route(current, config)
        if reverse:route['return_policy']='reverse_recorded_placement_feedback'
        if continuous:
            route.update(execution_profile='continuous_route',intermediate_settling_required=False)
        common.write_json(arm.run / 'transfer_plan.json', route)
        contact_path = arm.run / 'contact.json'
        if contact is None and contact_path.is_file(): contact = read_json(contact_path)
        if contact is not None:
            width = prepare_transfer_hold(arm, width, contact, config)
        monitor = TransferGripMonitor(arm, width)
        if continuous:
            from motion_transitions import execute_route,prepare_route
            targets=[node['joint_deg'] for node in route['waypoints']]
            release_leg=len(targets)-1

            def check_placement_pose(q,index):
                # Any blend toward the basket must stay near the taught release leg.
                if index==release_leg:
                    common.corridor(q,intermediate,release_target)

            def begin_segment(index):
                if index==release_leg:
                    start_trace(np.asarray(arm.last_feedback_state['joints_mdeg'],float)/1000)

            def passed(index,q):
                common.write_json(arm.run/'transfer_progress.json',{
                    'completed':route['waypoints'][index]['name'],
                    'actual_deg':np.asarray(q).tolist(),'continuous_passage':True,
                    'position_accuracy_checked':False})

            prepared_route=None
            if reverse:
                current=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
                prepared_route=prepare_route(current,targets,2.*speed,
                    cancel=arm.cancel_check,check_pose=check_placement_pose,waypoint_speed_factor=.1)
            with nullcontext() if stop_at_transition else common.position_only_arrival(arm):
                actual=execute_route(arm,targets,holding=width,velocities=2.*speed,
                    speeds=[node['speed_percent'] for node in route['waypoints']],
                    prepared_route=prepared_route,
                    before_segment=begin_segment if reverse else None,
                    state_check=lambda state:monitor.check(np.asarray(state['joints_mdeg'])/1000,'continuous_transfer',state=state),
                    on_waypoint=None if stop_at_transition else passed,label='bottle_transfer',
                    feedback_progress_budget_deg=1.5,slow_without_holding=True)
            common.write_json(arm.run/'transfer_progress.json',{
                'completed':route['waypoints'][-1]['name'],'actual_deg':actual.tolist(),
                'continuous_passage':False,'position_accuracy_checked':True})
        for node in ([] if continuous else route['waypoints']):
            if reverse and node['name']=='image_2_release':
                start_trace(np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000)
            transit = node['name']=='observation_transition' and not stop_at_transition
            check = (lambda q: None) if transit else (
                lambda q, phase=node['name']: monitor.check(q, phase))
            actual = _fixed_endpoint(arm, node['joint_deg'], node['name'], holding=width,
                                     endpoint_check=check, settle=stop_at_transition)
        if stop_at_transition:
            deadline = time.monotonic() + common.CONFIRMATION_TIMEOUT_S
            while True:
                state = common.confirm_joint_feedback(arm, route['target_deg'], .3,
                    '抓瓶过渡位未到位', holding=width)
                actual = np.asarray(state['joints_mdeg'], float) / 1000
                if monitor.check(actual, 'observation_transition', state=state) and state.get('motion_status', 0) == 0:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('过渡位停稳或夹持反馈未确认')
                arm.wait(.02)
            result = {'status': 'bottle_held_at_transition', 'target_deg': route['target_deg'],
                      'actual_deg': actual.tolist(),
                      'automatic_release': False, 'automatic_home': False,
                      'state': state, 'gripper': monitor.last_grip,
                      'gripper_state': channel(arm).status.state.value}
            arm.event('holding_at_transition', '已在过渡位停稳，保持夹持', actual_deg=result['actual_deg'])
            common.write_json(arm.run / 'result.json', result)
            return result
        if reverse:
            arm.joint_feedback_observer=previous_observer
            trace.record(actual)
            common.write_json(arm.run/'placement_outbound_path.json',trace.report())
            return_plan=trace.reverse_plan()
            if continuous:
                return_route=prepare_bottle_return(arm,return_plan,config)
            common.write_json(arm.run/'placement_return_plan.json',return_plan)
        common.write_json(arm.run / 'release_ready.json', {
            'actual_deg': actual.tolist(), 'target_deg': route['release_deg']})
        arm.event('releasing', '已到图二标点，释放瓶子')
        released = bottle.open_bottle_gripper(arm, config, release=True)
        common.write_json(arm.run / 'release_completed.json', {
            'released_opening_feedback_mm': released, 'actual_release_deg': actual.tolist()})
        home = fixed_home_route(actual, config)
        if reverse:
            home['return_policy']='reverse_recorded_placement_feedback'
            home['waypoints'][0].update(execution_profile=return_plan['profile'],
                                        joint_deg=return_plan['target_deg'],
                                        source_file='placement_return_plan.json')
            if continuous:
                home.update(execution_profile='continuous_recorded_return_then_home',
                            intermediate_settling_required=False)
                home['waypoints'][1]['execution_profile']='continuous_home_leg'
        common.write_json(arm.run / 'home_plan.json', home)
        if reverse and continuous:
            with common.position_only_arrival(arm):
                returned,home_result=execute_reverse_return_home(arm,return_plan,config,
                    label='bottle_return_home',tracking_limit_deg=config.get('tracking_pause_deg',2.),
                    prepared_route=return_route)
        elif reverse:
            returned=execute_reverse_return(arm,return_plan,config)
            home_result=execute_fixed_home(arm,{**home,'already_at_intermediate':True},config)
        else:
            home_result = execute_fixed_home(arm, home, config)
        result = {'status': 'bottle_fixed_basket_release_completed',
                  'profile': FIXED_WAYPOINT_PROFILE,
                  'released_opening_feedback_mm': released, 'actual_release_deg': actual.tolist(),
                  'physical_release_visually_verified': False,
                  'automatic_retreat': True, 'automatic_home': True, 'homing': home_result,
                  'post_lift_path_planned': False, 'geometry_checked': False,
                  'state': arm.state(), 'gripper': telemetry(arm)}
        if reverse:result['placement_return']=returned
        common.write_json(arm.run / 'result.json', result)
        return result
    finally:
        if reverse:
            arm.joint_feedback_observer=previous_observer
        arm.motion_guard, arm.pose_guard, arm.speed = old_motion, old_pose, old_speed


def transfer_and_release(arm, plan, width, geometry, attached, config):
    """Bounded seated hold, then open at the verified release pose."""
    if config.get('bottle_transfer', {}).get('profile') == FIXED_WAYPOINT_PROFILE:
        return fixed_transfer_and_release(arm, width, config, plan.get('hold_contact'))
    old_motion, old_pose = arm.motion_guard, arm.pose_guard
    contact = plan.get('hold_contact')
    contact_path = arm.run / 'contact.json'
    if contact is None and contact_path.is_file(): contact = read_json(contact_path)
    if contact is not None:
        width = prepare_transfer_hold(arm, width, contact, config)
    grip_monitor = TransferGripMonitor(arm, width)
    try:
        for index, node in enumerate(plan['waypoints']):
            actual = np.asarray(arm.state(holding=width)['joints_mdeg'], float) / 1000
            planned = np.asarray(node['joint_deg'], float)
            if node.get('coordinated'):
                target = planned.copy()
                motion_label = '运动至固定释放位'
            else:
                target = actual.copy()
                target[node['axis']] = planned[node['axis']]
                inactive = np.arange(6) != node['axis']
                if np.max(abs(target[inactive] - planned[inactive])) > BOTTLE_STREAM_CORRIDOR_TOLERANCE_DEG:
                    raise RuntimeError('静止轴已离开预检查路径，停止转运')
                motion_label = f"仅移动 J{node['axis'] + 1}"
            # These samples only precheck geometry; they are never commanded.
            for q in common.segment(actual, target):
                check_transfer_pose(q, geometry, attached, config, arm.cancel_check)

            def endpoint_check(q, phase=node['name']):
                check_transfer_pose(q, geometry, attached, config, arm.cancel_check)
                grip_monitor.check(q, phase)

            arm.motion_guard = None
            arm.pose_guard = endpoint_check
            arm.event('bottle_transfer', f"水瓶转运：{node['name']}，{motion_label}，只下发终点，到位后检查",
                      execution_profile='single_endpoint_then_check')
            arrival = common.position_only_arrival(arm) if index == len(plan['waypoints']) - 1 else nullcontext()
            with arrival:
                arm.go(target, holding=width, retry_stopped_short=False)
            common.write_json(arm.run / 'transfer_progress.json', {
                'completed': node['name'], 'state': arm.state(holding=width), 'gripper': telemetry(arm)})
        actual = np.asarray(arm.state(holding=width)['joints_mdeg'], float) / 1000
        if np.max(abs(actual - np.asarray(plan['release_deg']))) > .3:
            raise RuntimeError('未到标定释放位；保持夹持，不松爪')
        common.write_json(arm.run / 'release_ready.json', {'actual_deg': actual.tolist(),
                          'target_deg': plan['release_deg']})
        # Opening changes the bottle relationship: no attached-object guard
        # may be reused on the empty-gripper retreat.
        arm.motion_guard, arm.pose_guard = old_motion, old_pose
        arm.event('releasing', '已到固定篮内释放位，松爪')
        released = bottle.open_bottle_gripper(arm, config, release=True)
        common.write_json(arm.run / 'release_completed.json', {
            'released_opening_feedback_mm': released, 'actual_release_deg': actual.tolist()})
        home_result = None
        if plan.get('home_plan') is not None:
            # Replan from the verified release feedback before empty motion.
            home = plan_home(actual, config, plan['home_plan']['stationary_object'], arm.cancel_check)
            common.write_json(arm.run / 'home_plan.json', home)
            home_result = execute_home(arm, home, config)
        result = {'status': 'bottle_fixed_basket_release_completed',
                  'released_opening_feedback_mm': released, 'actual_release_deg': actual.tolist(),
                  'physical_release_visually_verified': False,
                  'automatic_retreat': home_result is not None, 'automatic_home': home_result is not None,
                  'homing': home_result,
                  'state': arm.state(), 'gripper': telemetry(arm)}
        common.write_json(arm.run / 'result.json', result)
        return result
    finally:
        arm.motion_guard, arm.pose_guard = old_motion, old_pose


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--home-only', action='store_true', help='空爪从图二经图一回零；图一直接回零；零位或标定观察位原地通过')
    parser.add_argument('--failed-close-run',type=Path,
        help='只从这次尚未夹稳/未提起的停位张爪，沿原接近路线逆向退出并回零')
    parser.add_argument('--confirm-bottle-on-table',action='store_true',
        help='现场确认瓶子仍在原桌面位置、未被夹起，退出及回零区域无人无障碍')
    parser.add_argument('--require-zero-start',action='store_true',
        help='只检查六轴零位；不在零位则停止，不自动运动')
    parser.add_argument('--config', type=Path, default=bottle.CONFIG)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--confirm-held', action='store_true',
        help='现场确认瓶子仍稳定夹持、顺时针转运区域及篮内释放区无人无障碍')
    parser.add_argument('--speed', type=int, choices=range(1, bottle.MAX_JOINT_SPEED_PERCENT+1), default=18)
    args = parser.parse_args(argv)
    if (args.failed_close_run or args.confirm_bottle_on_table or args.require_zero_start) and not args.home_only:
        parser.error('复位/零位检查选项仅可与 --home-only 使用')
    if args.failed_close_run and not args.confirm_bottle_on_table:
        parser.error('失败夹取位复位需 --confirm-bottle-on-table，确认瓶子仍在原桌面位置')
    if args.require_zero_start and args.failed_close_run:
        parser.error('纯零位检查不可同时请求失败夹取位复位')
    if args.home_only:
        if args.source_run or args.confirm_held:
            parser.error('--home-only 不可与带瓶续接选项混用')
        return home_only(args)
    if args.source_run is None:
        parser.error('带瓶续接需要 --source-run')
    if args.execute and not args.confirm_held:
        parser.error('执行需要 --confirm-held；本续接不重新视觉识别物体或障碍物')
    source = load_source(args.source_run)
    config = bottle.load_config(args.config)
    source['geometry']=bottle.apply_scene_obstacle_policy(source['geometry'],config)
    if source.get('restore_torque_hold') and config.get('bottle_transfer',{}).get('profile')!=FIXED_WAYPOINT_PROFILE:
        raise RuntimeError('转运前保持误停续接仅支持当前固定标点流程')
    release = calibrated_release()
    plan = plan_transfer(source['joint_deg'], release, source['geometry'], source['attached'], config)
    plan['hold_contact'] = source['contact']
    plan['restore_torque_hold_before_transfer']=bool(source.get('restore_torque_hold'))
    if not args.execute:
        print(json.dumps({'status': ('fixed_endpoints_no_path_planning'
                          if plan.get('profile') == FIXED_WAYPOINT_PROFILE else 'offline_model_checked'),
                          'motion_commanded': False,
                          **plan}, ensure_ascii=False, indent=2))
        return 0
    common.require_desktop_closed()
    common.check_calibration()
    stop, run = common.context('bottle_resume_release')
    arm = bottle.Controller(common.NoCamera(), stop, run, args.speed)
    arm.smooth_motion_transitions=config.get('smooth_motion_transitions',False)
    with arm.connection():
        try:
            joints, samples, stamps = [], [], []
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                snapshot,_=common.confirm_feedback_validation(arm,'resume_held',
                    lambda:common.motion_gripper_feedback(arm),
                    lambda s:verify_held(source,s['joint_deg'],s['gripper']))
                state,grip=snapshot['state'],snapshot['gripper']
                stamp = np.asarray(state['timestamps'],float)
                if not stamps or np.all(stamp > stamps[-1]):
                    joints = (joints + [state['joints_mdeg']])[-10:]
                    samples = (samples + [grip])[-10:]
                    stamps = (stamps + [stamp])[-10:]
                stable=(holding_joint_window_stable(joints) if source.get('restore_torque_hold')
                        else arm.arrival_stable(joints))
                if (len(joints)==10 and np.min(stamps[-1]-stamps[0])>=.4
                        and state.get('motion_status',0)==0 and stable):
                    break
                arm.wait(.05)
            else:
                raise RuntimeError('续接前关节未停稳')
            q = np.asarray(state['joints_mdeg'], float) / 1000
            width = float(np.median([row['opening_mm'] for row in samples]))
            plan = plan_transfer(q, release, source['geometry'], source['attached'], config, arm.cancel_check)
            plan['hold_contact'] = source['contact']
            # Offline checking may take seconds; validate again just before claiming.
            snapshot,_=common.confirm_feedback_validation(arm,'resume_held_after_planning',
                lambda:common.motion_gripper_feedback(arm),
                lambda s:verify_held(source,s['joint_deg'],s['gripper']))
            fresh=snapshot['state'];live_q=np.asarray(snapshot['joint_deg'])
            tolerance=(holding_joint_tolerance(q,live_q) if source.get('restore_torque_hold')
                       else np.full(6,.4))
            if np.any(abs(live_q-q)>tolerance+1e-9):
                raise RuntimeError('规划期间关节位置改变')
            common.write_json(run / 'transfer_plan.json', plan)
            common.write_json(run / 'resume_validation.json', {
                'source_run': str(source['source']), 'operator_confirmed_held': True,
                'visual_depth_verified': False, 'state': fresh, 'gripper': telemetry(arm)})
            claim_source(source['source'], run)
            if source.get('restore_torque_hold'):
                width=prepare_transfer_hold(arm,width,source['contact'],config,restore_torque_hold=True)
                restored=read_json(run/'transfer_hold.json')
                contact={**source['contact'],'target_feedback_mm':restored['target_feedback_mm'],
                         'median_opening_feedback_mm':width,'opening_feedback_mm':width,
                         'hold_effort_mNm':restored['effort_mNm'],
                         'restored_after_transfer_hold_stop':True,
                         'source_grasp_contact':source['contact']}
                common.write_json(run/'contact.json',contact)
                plan['hold_contact']=contact
                common.write_json(run/'transfer_plan.json',plan)
            result = transfer_and_release(arm, plan, width, source['geometry'], source['attached'], config)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        except Exception as error:
            # Until opening begins touched_grip remains False: common.fail
            # holds the arm without overwriting the existing holding command.
            common.fail(arm, error)
            return 1
    return 0


def load_failed_close_reset(source):
    g,plan,motion,failure,_=bottle.load_resume_evidence(source)
    source=Path(source).resolve()
    if any((source/name).exists() for name in ('contact.json','lift_plan.json','lift_progress.json','result.json')):
        raise RuntimeError('原记录已夹持/提起或完成，不能按空爪退出')
    commands=source/'gripper_close_commands.jsonl'
    if not commands.is_file():raise RuntimeError('缺少闭爪命令记录，不能确认尚未夹稳')
    rows=[json.loads(line) for line in commands.read_text().splitlines() if line.strip()]
    if not rows or any(row.get('phase')!='continuous_closing' or row.get('effort_mNm',1000)>200 for row in rows):
        raise RuntimeError('原记录已进入居中/保持夹持，不能按空爪退出')
    if not plan.get('approach_route',{}).get('waypoints'):
        raise RuntimeError('原记录缺少已检查的接近路线，不能逆向退出')
    return {'geometry':g,'plan':plan,'motion':motion,'failure':failure,'source':source}


from piper_gripper.resume import verify_failed_close_reset_state


def plan_failed_close_reset(q,grip,source,config,cancel=lambda:None):
    verify_failed_close_reset_state(q,grip,source)
    g=bottle.apply_scene_obstacle_policy(copy.deepcopy(source['geometry']),config)
    g['planning_object_margin_m']=max(
        .004,float(g.get('planning_object_margin_m',.004)))
    bottom=np.asarray(g['bottom_center_m']);axis=np.asarray(g['axis'])
    height=g.get('collision_height_m',g['height_m']);center=bottom+axis*height/2
    scene=bottle.Scene(common.guard.CAL,[*center[:2],g['radius_m']],
        opening=config['actual_max_opening_m'],can_center_z=center[2],can_axis=axis,
        can_height=height+.004,gripper_offset_m=[0,.0027,0],can_radius_margin=g['planning_object_margin_m'])
    physical_opening=config['actual_max_opening_m']*(grip['opening_mm']-config['closed_feedback_mm'])/(
        config['open_feedback_mm']-config['closed_feedback_mm'])
    if not .005<=physical_opening<=config['actual_max_opening_m']:
        raise RuntimeError('失败夹取开口无法映射至已记录的实际范围')
    for opening in np.linspace(physical_opening,config['actual_max_opening_m'],
                              int(np.ceil((config['actual_max_opening_m']-physical_opening)/.001))+1):
        cancel();scene.opening=float(opening)
        problems=scene.check(q,allowed_can_contacts=('link7','link8'))['problems']
        if problems:raise RuntimeError('原位张爪扫掠未通过：'+', '.join(problems))
    scene.opening=config['actual_max_opening_m'];previous=np.asarray(q,float)
    plan=source['plan'];nodes=[];minimum=float('inf')
    targets=list(reversed(plan['approach_route']['waypoints'][:-1]))+[
        {'name':'observation','joint_deg':plan['initial_deg']}]
    for row in targets:
        target=joint_vector(row['joint_deg']);changed=np.flatnonzero(abs(target-previous)>1e-9)
        samples=list(common.segment(previous,target))
        for bits in itertools.product((0,1),repeat=len(changed)):
            corner=previous.copy();corner[changed]=np.where(bits,target[changed],previous[changed]);samples.append(corner)
        for pose in samples:
            cancel();clearance=bottle.finger_table_clearance(scene,pose,g['table'])
            minimum=min(minimum,clearance);problems=scene.check(pose)['problems']
            if clearance<.040 or problems:
                raise RuntimeError('失败夹取逆向退出未通过：'+(', '.join(problems) or '指尖离桌不足 40 mm'))
        nodes.append({'name':'reverse_'+row['name'],'axis':None,'coordinated':True,
                      'joint_deg':target.tolist()});previous=target
    zero=np.zeros(6)
    common.robot_collision(common.segment(previous,zero),g,
                           opening=config['actual_max_opening_m'],cancel=cancel)
    nodes.append({'name':'reset_to_zero','axis':None,'coordinated':True,'joint_deg':zero.tolist()})
    return {'start_deg':np.asarray(q).tolist(),'waypoints':nodes,'stationary_object':g,
            'target_deg':zero.tolist(),'retreat_raise_m':0.,
            'minimum_reverse_finger_table_clearance_m':minimum,
            'profile':'open_then_reverse_checked_approach_then_zero',
            'source_run':str(source['source']),'motion_commanded':False}


def verify_stationary_zero(arm):
    samples=[];stamps=[];deadline=time.monotonic()+2.
    while time.monotonic()<deadline:
        arm.cancel_check();state=arm.state();q=np.asarray(state['joints_mdeg'],float)
        if np.max(abs(q))>300 or state.get('motion_status',0)!=0:
            raise RuntimeError('六轴尚未处于静止零位，停止新一轮抓取')
        current=np.asarray(state['timestamps'],float)
        if not stamps or np.all(current>stamps[-1]):
            samples=(samples+[q.tolist()])[-10:];stamps=(stamps+[current])[-10:]
        if (len(samples)==10 and np.min(stamps[-1]-stamps[0])>=.4
                and common.joint_window_stable(samples,[0]*6,arrival_tolerance_mdeg=300)):
            return q/1000
        arm.wait(.05)
    raise RuntimeError('零位关节反馈未更新或未停稳，停止新一轮抓取')


def home_only(args):
    config = bottle.load_config(args.config)
    release = joint_vector(config.get('placement', {}).get('release_joint_deg', calibrated_release()))
    fixed = config.get('bottle_transfer', {}).get('profile') == FIXED_WAYPOINT_PROFILE
    intermediate = fixed_waypoint_settings(config)[0] if fixed else None
    if not args.execute:
        print(json.dumps({'motion_commanded': False, 'home_plan': plan_home(release, config)},
                         ensure_ascii=False))
        return 0
    common.require_desktop_closed(); common.check_calibration()
    stop, run = common.context('bottle_home')
    arm = bottle.Controller(common.NoCamera(), stop, run, args.speed)
    arm.smooth_motion_transitions=config.get('smooth_motion_transitions',False)
    with arm.connection():
        try:
            q = np.asarray(arm.state()['joints_mdeg'], float) / 1000
            if np.max(abs(q)) < .3:
                if getattr(args,'require_zero_start',False):q=verify_stationary_zero(arm)
                common.write_json(run/'result.json',{'status':'already_at_zero',
                    'motion_commanded':False,'joint_deg':q.tolist()})
                print('六轴已在零位，不发送运动命令。', flush=True)
                return 0
            if getattr(args,'require_zero_start',False):
                raise RuntimeError('六轴不在零位，停止新一轮抓取；未发送运动命令')
            if getattr(args,'failed_close_run',None):
                if not getattr(args,'confirm_bottle_on_table',False):
                    raise RuntimeError('需现场确认瓶子仍在原桌面位置，才能退出')
                source=load_failed_close_reset(args.failed_close_run)
                if (source['source']/'bottle_reset_claim.json').exists():
                    raise RuntimeError('这次失败停位已用于复位，不重放旧退出路线')
                snapshot,_=common.confirm_feedback_validation(arm,'failed_close_reset',
                    lambda:common.motion_gripper_feedback(arm),
                    lambda s:verify_failed_close_reset_state(s['joint_deg'],s['gripper'],source))
                q=np.asarray(snapshot['joint_deg'])
                reset=plan_failed_close_reset(q,snapshot['gripper'],source,config,arm.cancel_check)
                common.write_json(run/'reset_plan.json',reset)
                common.confirm_feedback_validation(arm,'failed_close_reset_after_planning',
                    lambda:common.motion_gripper_feedback(arm),
                    lambda s:verify_failed_close_reset_state(s['joint_deg'],s['gripper'],source))
                with (source['source']/'bottle_reset_claim.json').open('x') as stream:
                    json.dump({'run':str(run),'time':time.time()},stream)
                arm.event('bottle_reset','先原位张爪，再沿已检查接近路线逆向退出，最后回零')
                bottle.open_bottle_gripper(arm, config)
                print(json.dumps(execute_home(arm,reset,config),ensure_ascii=False),flush=True)
                return 0
            if bottle.at_configured_observation(q,config):
                # Planning failure leaves the arm at this view. Do not force
                # an unnecessary home/re-observe loop; the next pick process
                # captures fresh stationary RGB-D and replans before actuation.
                common.write_json(run/'result.json', {
                    'status':'already_at_configured_observation','motion_commanded':False,
                    'joint_deg':q.tolist(),'next_step':'fresh_observation_and_replanning'})
                print('已在标定水瓶观察位；保持原位，进入新一轮识别和规划。',flush=True)
                return 0
            if (np.max(abs(q - release)) > .4
                    and (intermediate is None or np.max(abs(q - intermediate)) > .4)):
                raise RuntimeError('水瓶循环起点须为零位、标定观察位或配置的转运/释放标点；未自动移动')
            # Snapshot match is not a stationary-motion proof.
            samples, stamps = [], []
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                state = arm.state()
                common.check_feedback(arm,'empty_home_anchor',
                    np.max(abs(np.asarray(state['joints_mdeg'])/1000-q))>.4,
                    '空爪回零前机械臂位置改变',state)
                if not stamps or state['timestamps'][0] > stamps[-1]:
                    samples = (samples + [state['joints_mdeg']])[-10:]
                    stamps = (stamps + [state['timestamps'][0]])[-10:]
                if len(samples) == 10 and stamps[-1] - stamps[0] >= .4 and arm.arrival_stable(samples):
                    break
                arm.wait(.05)
            else:
                raise RuntimeError('空爪回零前关节未停稳')
            q = np.asarray(state['joints_mdeg'], float) / 1000
            plan = plan_home(q, config, cancel=arm.cancel_check)
            if fixed and np.max(abs(q - intermediate)) <= .3:
                plan['already_at_intermediate'] = True
            common.write_json(run / 'home_plan.json', plan)
            print(json.dumps(execute_home(arm, plan, config), ensure_ascii=False), flush=True)
        except Exception as error:
            common.fail(arm, error)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
