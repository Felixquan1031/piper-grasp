#!/usr/bin/env python3
"""bag_pick: 从瓶子抓取流程移植的袋子提手抓取任务。

默认只识别和规划；--execute 执行配置中的提手抓取与转运策略。
本任务不使用瓶径、圆柱碰撞模型或瓶子的高力矩居中闭爪判据。
"""
import argparse
import json
import sys
import time
from pathlib import Path
from functools import lru_cache
import common
from piper_gripper.channel import telemetry
from piper_gripper.bag import validate_motion

if __name__=='__main__':
    # The CPU geometry client imports bag_pick to reconstruct planning failures.
    sys.modules['bag_pick']=sys.modules[__name__]

from common import (ROOT, Controller, StopRequested, context, require_desktop_closed,
                    check_calibration, save_frame, fail, segment, guard, Scene,
                    np, cv2, write_json, check_targets, path1_motion_policy)
from bottle_planning import solve_ik
from multiclass_client import VisionClient
from multiclass_grasp import masked_cloud, surface_candidate
from bottle_perception import cloud_from_frame
from bag_depth_segmentation import refine_bag_depth
from multiclass_trial import check_target_unchanged
from grasp_camera import CameraSource
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
from eye_in_hand_toolkit.planning_limits import MIN_PLANNED_J5_DEG, MAX_PLANNED_J5_DEG, require_planned_j5
from visualization import Viewer, publish, draw_detection
from observation_tilt import check_view_region
from joint_response_probe import plan_probe
import fcl
import trimesh
from bounded_table import BoundedTable
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import connected_components
from scipy.optimize import least_squares

CONFIG = Path(__file__).with_name('bag_config.json')
CAMERA_HANDLE_WARNINGS = {
    'camera_handle_warning_samples': ('CAMERA_HANDLE_CLEARANCE', '相机与提手预测净空低于 8 mm'),
    'camera_handle_overlap_warning_samples': ('CAMERA_HANDLE_OVERLAP', '相机与提手模型重叠'),
}
HANDLE_CONTOUR_RADIUS_PX = 25
DEFAULT_SECOND_VIEW_OFFSETS = [
    [10., -5., 0., 0., 0., 0.],
    [10., 0., 0., 0., -5., 0.],
    [10., -5., 0., 0., -5., 0.],
    [5., -5., 0., 0., 0., 0.],
]


class BagPlanningFailure(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message);self.planning_report=report


class BagRecognitionFailure(RuntimeError):
    """The current RGB-D observation did not yield a usable bag and handle."""


def candidate_search_exhausted(error):
    return error.planning_report.get('status') in ('no_feasible_path','no_feasible_handle_grasp')


def expanded_candidate_config(c):
    return {
        **c, 'planning_max_grasp_candidates': 24,
        'planning_local_orientation_fallbacks': 30,
        'planning_extended_orientation_fallbacks': 16,
        'base_frame_approach_rotations': c.get('second_round_base_approach_rotations',
                                               c.get('base_frame_approach_rotations', [])),
        'base_frame_grasp_adjustments_m': c.get('second_round_base_grasp_adjustments_m',
                                               c.get('base_frame_grasp_adjustments_m', [])),
    }


class BagCandidatePlanning:
    """Share two candidate searches across the observations for one pick."""

    def __init__(self, plan_once, timeout_s):
        self.plan_once = plan_once
        self.timeout_s = timeout_s
        self.rounds = []

    def plan(self, q, g, c, *, retry_here=True):
        if len(self.rounds) >= 2:
            raise RuntimeError('抓袋候选已用完两轮')
        remaining = self.timeout_s
        while True:
            number = len(self.rounds)+1
            config = c if number == 1 else expanded_candidate_config(c)
            attempt = {'round': number, 'strategy': 'nominal' if number == 1 else 'expanded',
                       'observation_joint_deg': np.asarray(q).tolist()}
            print(f'抓袋候选规划第 {number}/2 轮', flush=True)
            started = time.monotonic()
            try:
                plan = self.plan_once(q, g, config, remaining)
            except BagPlanningFailure as error:
                elapsed = time.monotonic()-started
                self.rounds.append({**attempt, 'elapsed_s': elapsed,
                    'status': error.planning_report.get('status'), 'error': str(error),
                    'failure': error.planning_report})
                error.planning_report = {**error.planning_report, 'candidate_rounds': self.rounds.copy()}
                if not (retry_here and number == 1 and candidate_search_exhausted(error)):
                    raise
                if remaining is not None:
                    remaining -= elapsed
                    if remaining < 1.:
                        raise BagPlanningFailure('规划预算不足，未启动第二轮候选', {
                            'status': 'planning_timeout', 'candidate_rounds': self.rounds.copy(),
                            'motion_commanded': False}) from error
            else:
                self.rounds.append({**attempt, 'status': 'planned',
                    'elapsed_s': time.monotonic()-started,
                    'candidate_selection': plan.get('candidate_selection')})
                plan.update(candidate_rounds=self.rounds.copy(), winning_candidate_round=number)
                return plan


def configured_table(c):
    """Return the fixed table plane measured for this unchanged robot setup."""
    table=dict(c['table_plane'])
    BoundedTable(c,table)
    table.update(depth_source='fixed_setup_calibration',live_fit=False)
    return table


def load_config(path):
    c = json.loads(Path(path).read_text())
    if c.get('bag_perception','whole-bag') not in ('handles','whole-bag'):
        raise ValueError('bag_perception 必须为 handles 或 whole-bag')
    pause=c.get('tracking_pause_deg',2.)
    resume=c.get('tracking_resume_deg',1.)
    if (any(isinstance(v,bool) or not isinstance(v,(int,float))
            or not np.isfinite(v) for v in (pause,resume))
            or not .05<=resume<pause<=2.):
        raise ValueError('袋子连续轨迹阈值必须满足 0.05° <= 恢复阈值 < 暂停阈值 <= 2°')
    if c.get('close_mode','guarded') not in ('direct','guarded'):
        raise ValueError('close_mode 必须为 direct 或 guarded')
    if type(c.get('visual_lift_verification',True)) is not bool:
        raise ValueError('visual_lift_verification 必须为布尔值')
    if type(c.get('release_after_transfer',True)) is not bool:
        raise ValueError('release_after_transfer 必须为布尔值')
    if type(c.get('experimental_handle_base_contact',False)) is not bool:
        raise ValueError('experimental_handle_base_contact 必须为布尔值')
    if type(c.get('check_handle_link_collision',True)) is not bool:
        raise ValueError('check_handle_link_collision 必须为布尔值')
    if type(c.get('check_bag_body_robot_collision',True)) is not bool:
        raise ValueError('check_bag_body_robot_collision 必须为布尔值')
    if type(c.get('warn_on_camera_handle_clearance',False)) is not bool:
        raise ValueError('warn_on_camera_handle_clearance 必须为布尔值')
    if type(c.get('check_gripper_base_swing_margin',True)) is not bool:
        raise ValueError('check_gripper_base_swing_margin 必须为布尔值')
    if type(c.get('adaptive_second_view',False)) is not bool:
        raise ValueError('adaptive_second_view 必须为布尔值')
    if type(c.get('recheck_target_before_grasp',False)) is not bool:
        raise ValueError('recheck_target_before_grasp 必须为布尔值')
    if 'table_return' in c or c.get('release_after_transfer',True) is not True:
        raise ValueError('袋子流程必须按路径1、路径2释放并返回回零')
    if c.get('pickup_support_surface') not in (None, 'table'):
        raise ValueError('pickup_support_surface 只支持 table')
    observation=configured_observation(c)
    second=configured_observation(c,second=True)
    if second is not None and np.array_equal(observation,second):
        raise ValueError('抓袋一号和二号观察位需要不同姿态')
    configured_waypoints(c)
    from bottle_resume_release import fixed_waypoint_settings
    fixed_waypoint_settings({**c,'bottle_transfer':c['bag_transfer']})
    configured_table(c)
    from bag_release_entry import transfer_scene_config
    BoundedTable(transfer_scene_config(c),c['table_plane'])
    if 'table_return' in c:
        from gbag_table_return import validate
        validate(c)
    bounds = {'actual_max_opening_m': (.020, .070), 'open_feedback_mm': (84, 86),
              'open_motion_min_feedback_mm': (82, 84),
              'closed_feedback_mm': (-1, 0), 'opening_margin_m': (.010, .025),
              'lift_m': (.005, .040),
              'handle_insert_m': (.002, .010), 'body_margin_m': (.010, .030),
              'swing_margin_m': (.020, .060), 'maximum_sag_m': (.010, .030),
              'hang_settle_deg': (15, 60),
              'minimum_contact_feedback_mm': (.8, 3), 'close_timeout_s': (10, 60),
              'observe_j5_deg': (-40, -20), 'hold_seconds': (3, 10)}
    for key, (lo, hi) in bounds.items():
        v = c[key]
        if isinstance(v, bool) or not np.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f'{key} 必须在 {lo}–{hi} 内')
    lift_depth_min=c.get('lift_depth_valid_fraction',.65)
    if not np.isfinite(lift_depth_min) or not .50 <= lift_depth_min <= .75:
        raise ValueError('近景袋体深度有效比例必须在 0.50–0.75 内')
    lift_stage=c.get('lift_verification_stage_m')
    if (lift_stage is not None and (not np.isfinite(lift_stage)
            or not .010<=lift_stage<=c['lift_m']-.005)):
        raise ValueError('分段抬升视觉复核高度必须为 10 mm 至总抬升高度以下至少 5 mm')
    approach_j5_max=c.get('approach_j5_max_deg',MAX_PLANNED_J5_DEG)
    if (isinstance(approach_j5_max,bool) or not np.isfinite(approach_j5_max)
            or not 40 <= approach_j5_max <= MAX_PLANNED_J5_DEG):
        raise ValueError('抓袋规划 J5 上限必须在 40–50° 内，不能放宽到 50° 以上')
    c['approach_j5_max_deg']=approach_j5_max
    maximum_candidates=c.get('planning_max_grasp_candidates',24)
    if (isinstance(maximum_candidates,bool) or not isinstance(maximum_candidates,int)
            or not 1<=maximum_candidates<=24):
        raise ValueError('规划提手候选上限必须为 1–24 的整数')
    contact_seeds=c.get('contact_ik_seed_joint_deg',[])
    if (not isinstance(contact_seeds,list) or len(contact_seeds)>12
            or any(np.asarray(row).shape!=(6,) for row in contact_seeds)):
        raise ValueError('接触约束 IK 备用初值必须为不超过 12 组六轴角度')
    joint_bounds=np.asarray(LIMITS_MDEG,float)/1000
    for row in contact_seeds:
        try:values=np.asarray(row,float)
        except (TypeError,ValueError):
            raise ValueError('接触约束 IK 备用初值必须是有限六轴角度') from None
        if (not np.isfinite(values).all() or np.any(values<=joint_bounds[:,0]+.7)
                or np.any(values>=joint_bounds[:,1]-.7)):
            raise ValueError('接触约束 IK 备用初值必须保留 0.7° 关节限位余量')
    maximum_detours=c.get('transfer_max_detour_candidates_per_grasp',62)
    if (isinstance(maximum_detours,bool) or not isinstance(maximum_detours,int)
            or not 1<=maximum_detours<=62):
        raise ValueError('每个夹持姿态的转运避让候选上限必须为 1–62 的整数')
    for key,maximum,label in (
            ('planning_local_orientation_fallbacks',30,'局部姿态备用数量'),
            ('planning_extended_orientation_fallbacks',16,'扩展姿态备用数量')):
        value=c.get(key,maximum)
        if (isinstance(value,bool) or not isinstance(value,int)
                or not 0<=value<=maximum):
            raise ValueError(f'{label}必须为 0–{maximum} 的整数')
    soft_step=c.get('soft_collision_path_step_deg',.5)
    if (isinstance(soft_step,bool) or not np.isfinite(soft_step)
            or not .5<=soft_step<=2. or not np.isclose(soft_step*2,round(soft_step*2))):
        raise ValueError('柔性袋材路径检查步长必须为 0.5–2.0° 的 0.5°倍数')
    offsets=c.get('second_view_joint_offsets_deg',DEFAULT_SECOND_VIEW_OFFSETS)
    if (not isinstance(offsets,list) or not 1<=len(offsets)<=12
            or any(np.asarray(row).shape!=(6,) for row in offsets)):
        raise ValueError('第二观察位候选必须为 1–12 组六轴偏移')
    for row in offsets:
        try:values=np.asarray(row,float)
        except (TypeError,ValueError):
            raise ValueError('第二观察位偏移必须是有限六轴角度') from None
        if (not np.isfinite(values).all() or np.max(abs(values))>15
                or np.any(abs(values[[2,3,5]])>1e-9)):
            raise ValueError('第二观察位仅允许 J1/J2/J5 在 ±15° 内调整')
    edge_margin=c.get('second_view_edge_margin_px',50)
    if (isinstance(edge_margin,bool) or not isinstance(edge_margin,(int,float))
            or not 20<=edge_margin<=100):
        raise ValueError('第二观察位画面边缘余量必须在 20–100 像素内')
    match=c.get('multiview_candidate_match_m',.025)
    if not np.isfinite(match) or not .010<=match<=.040:
        raise ValueError('多视角提手匹配距离必须在 10–40 mm 内')
    recheck_attempts=c.get('target_recheck_capture_attempts',3)
    if (isinstance(recheck_attempts,bool) or not isinstance(recheck_attempts,int)
            or not 1<=recheck_attempts<=5):
        raise ValueError('抓取前目标复核采图次数必须为 1–5 的整数')
    configured_approach_orientations(c)
    configured_base_approach_rotations(c)
    configured_base_grasp_adjustments(c)
    expanded = expanded_candidate_config(c)
    configured_base_approach_rotations(expanded)
    configured_base_grasp_adjustments(expanded)
    configured_transfer_staging(c)
    if not np.allclose(c['tcp_m'], [0, .0027, .120]):
        raise ValueError('当前夹爪 TCP 安装参数不匹配')
    for key in ('close_effort_mNm', 'hold_effort_mNm'):
        if type(c[key]) is not int or not 50 <= c[key] <= 200:
            raise ValueError('袋提手夹持命令力矩限于 50–200 mNm')
    transfer_hold_settings(c)
    boost=c.get('close_start_effort_mNm',c['close_effort_mNm'])
    if type(boost) is not int or not c['close_effort_mNm']<=boost<=200:
        raise ValueError('闭爪启动力矩必须为正常闭爪力矩至200mNm的整数')
    grip_target=c.get('grasp_target_feedback_mm',c['closed_feedback_mm'])
    if not np.isfinite(grip_target) or not c['closed_feedback_mm']<=grip_target<=c['closed_feedback_mm']+2.:
        raise ValueError('提手闭合目标必须在空爪零点以上2mm反馈范围内')
    if not .08 <= c['contact_min_nm'] < c['contact_max_nm'] < c['force_limit_nm'] <= .265:
        raise ValueError('提手接触窗口或力矩硬保护无效')
    carry_limit=c.get('carry_force_limit_nm',c['force_limit_nm'])
    if not c['force_limit_nm'] <= carry_limit <= .35:
        raise ValueError('预观察闭爪预载上限必须在闭爪硬保护值至 0.35 N·m 之间')
    close_hard=c.get('close_instant_force_limit_nm',c['force_limit_nm'])
    close_trip_samples=c.get('close_force_trip_samples',1)
    if (not c['force_limit_nm'] <= close_hard <= .35
            or type(close_trip_samples) is not int
            or not 1 <= close_trip_samples <= 5):
        raise ValueError('直接闭爪瞬时力矩上限/持续超限样本数无效')
    close_stage=c.get('close_free_stage_step_mm')
    if close_stage is not None:
        close_stage_effort=c.get('close_free_stage_effort_mNm')
        close_stage_margin=c.get('close_free_stage_margin_mm')
        if (isinstance(close_stage,bool) or not np.isfinite(close_stage)
                or not 10<=close_stage<=30):
            raise ValueError('直接闭爪空行程分段必须为 10–30 mm')
        if (type(close_stage_effort) is not int
                or not 50<=close_stage_effort<=c['close_effort_mNm']):
            raise ValueError('直接闭爪空行程力矩必须为 50 mNm 至最终闭爪力矩的整数')
        if (isinstance(close_stage_margin,bool) or not np.isfinite(close_stage_margin)
                or not 3<=close_stage_margin<=15):
            raise ValueError('直接闭爪空行程停止余量必须为 3–15 mm')
    for key in ('observe_speed_percent','approach_speed_percent','lift_speed_percent',
                'transfer_speed_percent','release_speed_percent','retreat_speed_percent'):
        value=c.get(key,c.get('release_speed_percent') if key=='retreat_speed_percent' else None)
        if type(value) is not int or not 1<=value<=18:
            raise ValueError('观察、接近、抬升、转运、释放及撤离速度必须为1–18%的整数')
    return c


def redundant_bag_instances(bags, masks):
    """Identify handle-only detections without merging distinct nearby bags.

    SAM can return the straps and their enclosed background as another whole
    bag. Box overlap alone is insufficient: require measured mask containment,
    the same segmented handle, and an independent lower body in the parent.
    """
    redundant={}
    bag_masks=[np.asarray(masks[obj['mask_key']],bool) for obj in bags]
    areas=[int(mask.sum()) for mask in bag_masks]
    for i,small in enumerate(bags):
        sm=bag_masks[i];area=areas[i]
        if not area:continue
        for j,parent in enumerate(bags):
            if i==j or area>.60*areas[j]:continue
            pm=bag_masks[j]
            if sm.shape!=pm.shape:continue
            parts=[part for part in parent.get('parts',[])
                   if part['kind']=='handle_material']
            detail=None
            # Preserve the original single-strap duplicate rule.
            if area<=.35*areas[j]:
                for part in parts:
                    hm=np.asarray(masks[part['mask_key']],bool)
                    overlap=float((sm&hm).sum()/area)
                    if overlap>=.95:
                        detail={'reason':'handle_material_labelled_as_bag',
                                'handle_overlap_fraction':overlap}
                        break
            if detail is None:
                containment=float((sm&pm).sum()/area)
                parts=[part for part in parts if handle_part_in_upper_bag(part,parent)
                       and part.get('mask_score',1.)>=.7]
                if containment<.95 or not parts or parent['mask_score']<.7:continue
                # A duplicate of the upper handle region has no own lower
                # body. A cropped real bag remains eligible when these
                # instance-association conditions cannot all be established.
                margin=max(8.,.03*(parent['bbox'][3]-parent['bbox'][1]))
                lower_rows=np.arange(pm.shape[0])>max(p['bbox'][3] for p in parts)+margin
                if pm[lower_rows].sum()<.25*areas[j]:continue
                lower_fraction=float(sm[lower_rows].sum()/area)
                if lower_fraction>.05:continue
                shared_iou=0.
                for child_part in small.get('parts',[]):
                    if (child_part['kind']!='handle_material'
                            or child_part.get('mask_score',1.)<.7):continue
                    hm=np.asarray(masks[child_part['mask_key']],bool)
                    for part in parts:
                        other=np.asarray(masks[part['mask_key']],bool)
                        union=int((hm|other).sum())
                        if union:shared_iou=max(shared_iou,float((hm&other).sum()/union))
                if shared_iou<.8:continue
                detail={'reason':'upper_handle_region_labelled_as_bag',
                        'mask_containment_fraction':containment,
                        'shared_handle_iou':shared_iou,
                        'lower_body_fraction':lower_fraction}
            redundant[i]={'id':small.get('id',str(i+1)),
                          'parent_id':parent.get('id',str(j+1)),**detail}
            break
    return redundant


def select_bag(objects, pixel, shape, masks=None, *, frame=None, selection_report=None):
    report={} if selection_report is None else selection_report
    report.update(policy='pixel' if pixel is not None else 'nearest',
                  reference_frame='camera_optical',
                  distance_metric='median_euclidean_surface_range_m',
                  candidates=[],selected_id=None,selected_mask_key=None,
                  status='selecting')
    if pixel is not None:
        x, y = pixel
        if not (0 <= x < shape[1] and 0 <= y < shape[0]):
            raise ValueError('--pixel 超出本次图像范围')
    # A visible strap and independent body depth are enough to measure a
    # grasp. Whole-object visibility is metadata, not an object selector.
    bags = [o for o in objects if o['category'] == 'takeout_bag']
    report['detected_bag_count']=len(bags)
    if masks is not None:
        redundant=redundant_bag_instances(bags,masks)
        bags=[bag for i,bag in enumerate(bags) if i not in redundant]
        report['redundant_handle_detections']=[row['id'] for row in redundant.values()]
        report['redundant_detection_details']=list(redundant.values())
    if pixel is not None:
        bags = [o for o in bags if o['bbox'][0] <= x <= o['bbox'][2]
                and o['bbox'][1] <= y <= o['bbox'][3]]
    if not bags or (pixel is not None and len(bags)!=1):
        if len(bags)>1:
            reason='检测到多只外卖袋，可用 --pixel 指定目标提手'
        elif any(o['category']=='ambiguous' for o in objects):
            reason='检测类别不明确，当前没有明确关联的目标袋身与提手'
        else:
            reason='未识别到目标袋身与提手'
        report.update(status='rejected',error=reason)
        raise RuntimeError(f'未找到唯一外卖袋（{len(bags)} 个）；{reason}')
    calibrated=(frame is not None and masks is not None and
                all(key in frame for key in ('depth','camera_matrix','distortion')))
    if len(bags)>1 and not calibrated:
        reason='检测到多只外卖袋，但缺少本帧 RGB-D 或相机标定，无法按观察相机距离排序'
        report.update(status='rejected',error=reason)
        raise RuntimeError(reason+'；可用 --pixel 指定目标提手')
    if calibrated:
        # Identity transform keeps ranges in this observation camera's frame.
        points,uv=cloud_from_frame(frame,np.eye(4),stride=1)
        pixels=uv.astype(int)
        ranges=np.linalg.norm(points,axis=1)
    ranked=[]
    for index,obj in enumerate(bags):
        row={'id':obj.get('id',str(index+1)),'mask_key':obj.get('mask_key'),
             'bbox':obj.get('bbox'),'score':obj.get('score'),
             'mask_score':obj.get('mask_score'),'distance_m':None,
             'valid_depth_pixels':0}
        if calibrated:
            mask=np.asarray(masks[obj['mask_key']],bool)
            if mask.shape!=frame['depth'].shape:
                raise ValueError('袋子掩膜与深度尺寸不一致')
            # Apply the existing body-anchored background subtraction separately
            # to each instance; never fill a handle hole with guessed depth.
            refined,depth_report=refine_bag_depth(frame['depth'],obj,masks)
            mask=np.asarray(refined[obj['mask_key']],bool)
            inside=mask[pixels[:,1],pixels[:,0]]
            row['valid_depth_pixels']=int(inside.sum())
            row['depth_segmentation_status']=depth_report['status']
            if inside.any():
                row['distance_m']=float(np.median(ranges[inside]))
                row['median_surface_point_camera_m']=np.median(points[inside],axis=0).tolist()
                ranked.append((row['distance_m'],index,obj))
            else:
                row['unranked_reason']='no_valid_measured_depth'
        report['candidates'].append(row)
    ranked.sort(key=lambda item:(item[0],item[1]))
    for rank,(_,index,_) in enumerate(ranked,1):
        report['candidates'][index]['distance_rank']=rank
    if len(bags)==1:
        index,selected=0,bags[0]
    elif ranked:
        _,index,selected=ranked[0]
    else:
        reason='检出的外卖袋均缺少有效实测深度，无法按观察相机距离选择'
        report.update(status='rejected',error=reason)
        raise RuntimeError(reason)
    row=report['candidates'][index]
    report.update(status='selected',selected_id=row['id'],
                  selected_mask_key=row['mask_key'],selected_bbox=row['bbox'],
                  selected_distance_m=row['distance_m'])
    if selected['mask_score'] < .7:
        report.update(status='rejected',error='袋体分割质量不足')
        raise RuntimeError('袋体分割质量不足')
    return selected


def select_lift_bag(objects,masks=None,frame=None,g=None,expected_shift=None):
    """Select the already-associated bag after grasping, even if it is cropped.

    The eye-in-hand camera is deliberately close to the handle at the grasp
    pose.  Requiring the complete silhouette here turns a successfully lifted
    bag into zero candidates.  Uniqueness and SAM quality remain mandatory;
    actual lift is proved independently from two close-pose RGB-D frames.
    """
    bags=[o for o in objects if o['category']=='takeout_bag']
    if len(bags)>1 and masks is not None and frame is not None and g is not None:
        shift=np.zeros(3) if expected_shift is None else np.asarray(expected_shift,float)
        handles=np.asarray(g.get('handle_points_m',[]),float)
        lo=np.asarray(g['body_lower_m'],float);hi=np.asarray(g['body_upper_m'],float)
        if handles.ndim==2 and handles.shape[1:]==(3,) and len(handles):
            lo=np.minimum(lo,handles.min(axis=0));hi=np.maximum(hi,handles.max(axis=0))
        lo,hi=lo+shift-.03,hi+shift+.03
        T=guard.camera(frame['joint_deg']);associated=[]
        for bag in bags:
            if bag.get('mask_score',0)<.7:continue
            points,_,valid=masked_cloud(frame,np.asarray(masks[bag['mask_key']],bool),T)
            inside=(np.all((points>=lo)&(points<=hi),axis=1) if len(points)
                    else np.zeros(0,dtype=bool))
            overlap=float(np.mean(inside)) if len(inside) else 0.
            evidence={'valid_depth_points':int(len(points)),'depth_valid_fraction':float(valid),
                      'envelope_points':int(inside.sum()),'envelope_fraction':overlap}
            if len(points)>=100 and inside.sum()>=100 and overlap>=.80:
                associated.append(({**bag,'lift_association':evidence},evidence))
        if len(associated)==1:
            bags=[associated[0][0]]
        else:
            bags=[]
    if len(bags)!=1:
        raise RuntimeError(f'抬升复核未唯一识别到袋体（{len(bags)} 个），未允许转运')
    if bags[0]['mask_score']<.7:
        raise RuntimeError('抬升复核袋体分割质量不足，未允许转运')
    return bags[0]


def material_mask(part, masks, bagmask):
    """Validate visible handle material; a strap may continue out of frame."""
    mask = np.asarray(masks[part['mask_key']], bool).copy()
    if mask.shape != bagmask.shape or part['kind'] != 'handle_material':
        raise RuntimeError('无效的提手分割')
    if part['mask_score'] < .7 or part['score'] < .20:
        raise RuntimeError('提手分割置信度不足')
    ys, xs = np.where(mask)
    if len(xs) < 12:
        raise RuntimeError('提手实体像素不足')
    x0, y0, x1, y1 = part['bbox']
    yy, xx = np.indices(mask.shape)
    inside = (xx >= x0-2) & (xx <= x1+2) & (yy >= y0-2) & (yy <= y1+2)
    if (mask & inside).sum()/mask.sum() < .95:
        raise RuntimeError('提手分割越出检测框，可能混入袋身')
    if mask.sum() > .45 * bagmask.sum():
        raise RuntimeError('提手分割包含过多袋身，不能抓取')
    return mask


def handle_part_in_upper_bag(part,bag):
    bag_top,bag_bottom=bag['bbox'][1],bag['bbox'][3]
    return bool(part['bbox'][1] <= bag_top+.55*(bag_bottom-bag_top))


def handle_sampling_region(mask):
    """Use the existing contour radius away from a truncated image boundary.

    A cropped crown need not exclude its visible legs. Exclude only centres
    whose 25-pixel contour neighbourhood would cross that truncated side.
    Complete masks keep their original sampling region.
    """
    region=np.ones(mask.shape,bool);radius=HANDLE_CONTOUR_RADIUS_PX
    if mask[0].sum()>=2:region[:radius]=False
    if mask[-1].sum()>=2:region[-radius:]=False
    if mask[:,0].sum()>=2:region[:,:radius]=False
    if mask[:,-1].sum()>=2:region[:,-radius:]=False
    return region


def handle_pixels(frame, mask, pixel=None):
    region=handle_sampling_region(mask)
    if pixel is not None:return [pixel] if region[pixel[1],pixel[0]] else []
    rank=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    rank*=np.linspace(1.3,.7,rank.shape[0])[:,None]
    rank[~np.isfinite(frame['depth']) | (frame['depth']<=.05) | (frame['depth']>=1.2)]=0
    rank[~region]=0
    result=[]
    for _ in range(45):
        y,x=np.unravel_index(np.argmax(rank),rank.shape)
        if rank[y,x]<1.4:break
        result.append([int(x),int(y)])
        cv2.circle(rank,(int(x),int(y)),10,0,-1)
    return result


def measured_handle_candidates(frame,mask,T,score,pixel=None):
    candidates=[];errors=[];seen=set()
    region=handle_sampling_region(mask)
    for point in handle_pixels(frame,mask,pixel):
        x,y=point
        # The 10px suppression used for coverage can otherwise discard a
        # valid neighbouring patch when only its centre has mixed depth.
        offsets=[(0,0)] if pixel is not None else [(0,0),(-4,-4),(0,-4),(4,-4),(-4,0),(4,0),(-4,4),(0,4),(4,4)]
        for dx,dy in offsets:
            xy=(x+dx,y+dy)
            if (xy in seen or not (0<=xy[0]<mask.shape[1] and 0<=xy[1]<mask.shape[0])
                    or not mask[xy[1],xy[0]] or not region[xy[1],xy[0]]):continue
            seen.add(xy)
            try:
                candidates.append(surface_candidate(frame,mask,T,'takeout_bag',score,list(xy)))
                break
            except RuntimeError as error:errors.append(str(error))
    return candidates,errors


def strap_contact_frame(frame,mask,T,candidate):
    """Orient the jaw across the local strap, using its image-space tangent.

    A tiny depth patch's PCA minor axis is not a reliable strap-width axis.
    The wider semantic neighbourhood identifies the direction along the strap;
    back-project that direction onto the already validated local surface.
    """
    x,y=candidate['pixel'];yy,xx=np.nonzero(mask)
    uv=np.c_[xx,yy].astype(float)
    uv=uv[np.linalg.norm(uv-[x,y],axis=1)<=HANDLE_CONTOUR_RADIUS_PX]
    if len(uv)<30:raise RuntimeError('提手局部轮廓不足，无法确定带材方向')
    _,values,axes=np.linalg.svd(uv-np.mean(uv,axis=0),full_matrices=False)
    if values[0]<1.2*values[1]:raise RuntimeError('提手局部方向不明确，需要选择直带段')
    pixels=np.array([[x,y]-5*axes[0],[x,y]+5*axes[0]],np.float64)
    rays=cv2.undistortPoints(pixels[:,None,:],np.asarray(frame['camera_matrix']),
                            np.asarray(frame['distortion'])).reshape(-1,2)
    rays=np.c_[rays,np.ones(2)]@T[:3,:3].T
    pose=np.array(candidate['T_base_contact'],float);normal=pose[:3,2]
    center=np.array(candidate['contact_surface_m']);denom=rays@normal
    if np.min(abs(denom))<.15:raise RuntimeError('提手表面接近掠视，方向估计不可靠')
    on_plane=T[:3,3]+rays*((center-T[:3,3])@normal/denom)[:,None]
    tangent=on_plane[1]-on_plane[0];tangent/=np.linalg.norm(tangent)
    closing=np.cross(normal,tangent);closing/=np.linalg.norm(closing)
    pose[:3,:3]=np.c_[np.cross(closing,normal),closing,normal]
    return pose


def local_strap_band(points,center,pose):
    """Take only the contiguous material cross-section at the selected strap.

    Do not span the handle opening or include the opposite handle leg merely
    because it intersects the same infinite slicing plane.
    """
    local=(np.asarray(points)-center)@pose[:3,:3]
    band=local[(abs(local[:,0])<.008)&(abs(local[:,2])<.006)]
    if len(band)<8:raise RuntimeError('提手横截面深度点不足')
    order=np.argsort(band[:,1]);groups=np.split(order,np.flatnonzero(np.diff(band[order,1])>.005)+1)
    group=min(groups,key=lambda i:np.min(abs(band[i,1])))
    band=band[group]
    if len(band)<8 or np.min(abs(band[:,1]))>.005:
        raise RuntimeError('夹持点附近没有连续可靠的带材横截面')
    return band


def coherent_body(points):
    # SAM may include the robot fingers when they occlude the bag. Separate
    # disconnected metric foreground before constructing a bag envelope.
    centers, inverse, counts=np.unique(np.floor(points/.004).astype(int),axis=0,return_inverse=True,return_counts=True)
    cloud=(centers+.5)*.004
    graph=cKDTree(cloud).sparse_distance_matrix(cKDTree(cloud),.012,output_type='coo_matrix')
    _,labels=connected_components(graph,directed=False)
    mass=np.bincount(labels,weights=counts);chosen=int(np.argmax(mass))
    fraction=float(mass[chosen]/len(points))
    if fraction<.65:raise RuntimeError('袋体点云前景分裂，无法唯一关联袋身')
    return points[labels[inverse]==chosen],fraction


def separate_handle_residuals(bodypoints,body_uv,handle_parts):
    """Remove handle pixels missed by SAM without erasing the bag mouth.

    The whole-bag mask can contain a thin strip along the outside of a carry
    handle that the handle SAM mask misses. Treating that strip as body
    material inflates the rigid body envelope. Pixels outside expanded
    handle detector boxes provide an
    independent body-top reference.  Inside those boxes, only points more
    than 8 mm above that reference are reclassified as handle material; the
    bag mouth and folds remain in the rigid body envelope.
    """
    points=np.asarray(bodypoints,float);uv=np.asarray(body_uv,float)
    if (points.ndim!=2 or points.shape[1:]!=(3,) or uv.shape!=(len(points),2)
            or not np.isfinite(points).all() or not np.isfinite(uv).all()):
        raise RuntimeError('袋身/提手分离点云无效')
    in_handle_region=np.zeros(len(points),bool)
    regions=[]
    for part in handle_parts:
        x0,y0,x1,y1=map(float,part['bbox'])
        margin=max(8.,np.ceil(.20*(x1-x0)))
        region=((uv[:,0]>=x0-margin)&(uv[:,0]<=x1+margin)
                &(uv[:,1]>=y0-margin)&(uv[:,1]<=y1+margin))
        in_handle_region|=region
        regions.append([x0-margin,y0-margin,x1+margin,y1+margin])
    reference=points[~in_handle_region]
    if len(reference)<100:
        raise RuntimeError('提手区域外的独立袋身深度不足')
    reference,reference_fraction=coherent_body(reference)
    body_top_z=float(np.max(reference[:,2]))
    mouth_tolerance_m=.008
    residual=in_handle_region&(points[:,2]>body_top_z+mouth_tolerance_m)
    kept=points[~residual]
    if len(kept)<100:raise RuntimeError('排除提手残留后袋身深度不足')
    return kept,points[residual],{
        'method':'body reference outside expanded handle detector boxes',
        'expanded_handle_regions_px':regions,
        'reference_body_points':int(len(reference)),
        'reference_coherent_fraction':float(reference_fraction),
        'reference_body_top_z_m':body_top_z,
        'mouth_tolerance_m':mouth_tolerance_m,
        'reclassified_handle_points':int(residual.sum())}


def validate_handle_proposals(frame,masks,transform,proposals,c):
    """Apply the same measured strap pose/width checks for both visual modes."""
    validated=[];errors=[]
    for candidate in proposals:
        try:
            hp,_,_=masked_cloud(frame,masks[candidate['mask_key']],transform)
            center=np.array(candidate['contact_surface_m'])
            pose=strap_contact_frame(frame,masks[candidate['mask_key']],transform,candidate)
            band=local_strap_band(hp,center,pose)
            lo,hi=np.percentile(band[:,1],[2,98]);width=float(hi-lo)
            if not .004<=width<=c['actual_max_opening_m']-c['opening_margin_m']:
                raise RuntimeError('提手可见带宽不适合当前夹爪')
            center+=pose[:3,1]*((hi+lo)/2);pose[:3,3]=center
            candidate.update(contact_surface_m=center.tolist(),T_base_contact=pose.tolist(),
                             visible_strap_width_m=width,
                             width_policy='local tangent and contiguous strap cross-section',
                             opening_reason='可见带宽仅用于姿态及初触上界；不当作压缩后的厚度',
                             both_handles_verified=False)
            validated.append(candidate)
        except RuntimeError as error:errors.append(str(error))
    return validated,errors


def measure_direct_handle(frame,network,masks,pixel,c,segmentation_dir=None,selection_report=None):
    """Use direct strap instances and geometrically associated local occupancy."""
    from bag_handle_perception import select_handle,local_body_occupancy
    selection={} if selection_report is None else selection_report
    target,mask,refined=select_handle(frame,network['objects'],masks,pixel,selection)
    masks.update(refined)
    directory=None if segmentation_dir is None else Path(segmentation_dir)
    depth_report={'method':'direct_handle_rgbd','whole_bag_detection_used':False,
                  'selected_handle_id':target['id'],
                  'candidates':selection['candidates']}
    if directory is not None:
        directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/'depth_refined_masks.npz',**masks)
        write_json(directory/'depth_segmentation.json',depth_report)
    transform=guard.camera(frame['joint_deg'])
    proposals,errors=measured_handle_candidates(frame,mask,transform,target['mask_score'],pixel)
    proposals=[{**row,'mask_key':target['mask_key'],'both_handles_verified':False} for row in proposals]
    validated,validation_errors=validate_handle_proposals(frame,masks,transform,proposals,c)
    errors.extend(validation_errors)
    if not validated:
        raise RuntimeError('提手定位未通过：'+('；'.join(errors) or '没有可靠局部提手实体深度'))
    validated.sort(key=lambda item:-item['contact_surface_m'][2])
    candidate=validated[0];table=configured_table(c)
    other_masks=[masks[row['mask_key']] for row in selection['candidates']
                 if row.get('distance_m') is not None and not row.get('unranked_reason')]
    body,bodymask,handles,body_report=local_body_occupancy(
        frame,mask,other_masks,transform,table)
    lower,upper=body.min(0),body.max(0)
    normal=np.asarray(table['normal']);heights=body@normal+table['offset']
    support_z=[-(normal[0]*x+normal[1]*y+table['offset'])/normal[2]
               for x in (lower[0],upper[0]) for y in (lower[1],upper[1])]
    lower[2]=max(support_z) if c.get('pickup_support_surface')=='table' else min(lower[2],min(support_z))
    separation={**body_report,
                'contact_above_body_m':float(candidate['contact_surface_m'][2]-upper[2]),
                'contact_height_check_enabled':False}
    candidate.update(table=table,body_lower_m=lower.tolist(),body_upper_m=upper.tolist(),
                     body_bottom_height_m=float(np.percentile(heights,2)),
                     body_center_m=np.median(body,axis=0).tolist(),
                     handle_points_m=handles[::max(1,len(handles)//1500)].tolist(),
                     handle_id=target['id'],bag_id='direct_handle_'+str(target['id']),
                     body_mask_key='local_depth_occupancy',target_selection=selection,
                     source_joint_deg=np.asarray(frame['joint_deg']).tolist(),
                     source_timestamp_s=float(frame['timestamp_s']),
                     coherent_body_fraction=body_report['selected_component_fraction'],
                     bag_perception='handles',whole_bag_detection_used=False,
                     bag_visibility={'frame_complete':None,'full_silhouette_required':False,
                                     'contact_contour_radius_px':HANDLE_CONTOUR_RADIUS_PX,
                                     'body_extent_source':'local_rgbd_occupancy'},
                     depth_segmentation=depth_report,handle_body_separation=separation,
                     body_bottom_policy='visible local occupancy extended to calibrated support plane',
                     grasp_candidates=[dict(item) for item in validated],
                     collision_scope='机器人、相机、桌面、提手下方实测局部包络和提手实体；隐藏范围未知',
                     executable=False)
    masks['local_depth_occupancy']=bodymask
    if directory is not None:
        np.savez_compressed(directory/'depth_refined_masks.npz',**masks)
        write_json(directory/'local_body_occupancy.json',body_report)
    return candidate,bodymask|mask


def measure_handle(frame, network, masks, pixel, c, segmentation_dir=None, selection_report=None):
    selection={} if selection_report is None else selection_report
    bag = select_bag(network['objects'], pixel, frame['depth'].shape,masks,
                     frame=frame,selection_report=selection)
    depth_started=time.monotonic()
    refined,depth_report=refine_bag_depth(frame['depth'],bag,masks)
    depth_report['elapsed_s']=time.monotonic()-depth_started
    masks.update(refined)
    if segmentation_dir is not None:
        directory=Path(segmentation_dir)
        directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/'depth_refined_masks.npz',**masks)
        write_json(directory/'depth_segmentation.json',depth_report)
    bagmask = masks[bag['mask_key']].astype(bool)
    T = guard.camera(frame['joint_deg'])
    # This view often shows only a narrow tabletop strip against a large wall.
    # The arm and table are fixed, so use the plane measured in the completed
    # demo instead of fitting an ambiguous strip on every run. Live RGB-D
    # remains the source for the handle and bag body.
    table = configured_table(c)
    bagpoints, _, valid = masked_cloud(frame, bagmask, T)
    if len(bagpoints) < 100 or valid < .65:
        raise RuntimeError('袋体有效深度不足，无法检查带袋运动范围')
    proposals, errors, allhandles = [], [], np.zeros_like(bagmask)
    accepted_handle_parts=[]
    for part in bag['parts']:
        try:
            # A second detector pass can label printed graphics or a folded
            # lower body patch as a "handle". It must never be removed from
            # the body collision envelope. A real carry handle starts in the
            # upper 55% of the complete bag box.
            if not handle_part_in_upper_bag(part,bag):
                raise RuntimeError('提手候选位于袋身下部，按袋身保留')
            mask = material_mask(part, masks, bagmask)
            allhandles |= mask
            accepted_handle_parts.append(part)
            # An explicit click chooses handle material, never silently falls back.
            if pixel is not None and not mask[pixel[1], pixel[0]]:
                continue
            hp, _, fraction = masked_cloud(frame, mask, T)
            if fraction < .65: raise RuntimeError('提手整体深度缺失')
            candidates,local_errors=measured_handle_candidates(frame,mask,T,part['mask_score'],pixel)
            errors.extend(local_errors)
            if not candidates:raise RuntimeError('本提手没有可靠局部实体深度')
            # Each proposal is measured independently; no background fill or
            # relaxed depth thresholds are used to recover a rejected pixel.
            for candidate in candidates:
                proposals.append({**candidate,'mask_key':part['mask_key'],'both_handles_verified':False})
        except RuntimeError as error:
            errors.append(str(error))
    validated,validation_errors=validate_handle_proposals(frame,masks,T,proposals,c)
    errors.extend(validation_errors)
    if not validated:
        raise RuntimeError('提手定位未通过：' + ('；'.join(errors) or '没有提手实体检测或指定点不在提手上'))
    validated.sort(key=lambda item: -item['contact_surface_m'][2])
    candidate = validated[0]
    bodymask = bagmask & ~cv2.dilate(allhandles.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    bodypoints, body_uv, valid = masked_cloud(frame, bodymask, T)
    if len(bodypoints) < 100 or valid < .65: raise RuntimeError('没有独立可靠的袋身深度')
    bodypoints,residual_handle_points,separation=separate_handle_residuals(
        bodypoints,body_uv,accepted_handle_parts)
    bodypoints,coherent_fraction=coherent_body(bodypoints)
    lower, upper = np.min(bodypoints, axis=0), np.max(bodypoints, axis=0)
    # Record the observed height gap without rejecting or filtering contacts.
    separation.update(contact_above_body_m=float(candidate['contact_surface_m'][2]-upper[2]),
                      contact_height_check_enabled=False)
    hp, _, _ = masked_cloud(frame, allhandles, T)
    if len(residual_handle_points):hp=np.vstack((hp,residual_handle_points))
    heights = bodypoints @ np.array(table['normal']) + table['offset']
    # Occlusion may hide the real bag bottom. Extend the collision envelope
    # down to the observed support plane instead of treating the lowest
    # visible depth sample as proof of bottom clearance.
    normal=np.array(table['normal'])
    support_z=[-(normal[0]*x+normal[1]*y+table['offset'])/normal[2]
               for x in (lower[0],upper[0]) for y in (lower[1],upper[1])]
    if c.get('pickup_support_surface') == 'table':
        # The source-location contract says the bag is supported by this
        # calibrated plane.  A few SAM/depth edge outliers must not extend the
        # rigid collision box through the tabletop.  Use the highest plane Z
        # across the axis-aligned footprint so every lower corner remains on
        # or above the sloped support surface.
        lower[2]=max(support_z)
    else:
        lower[2]=min(lower[2],min(support_z))
    candidate.update(table=table, body_lower_m=lower.tolist(), body_upper_m=upper.tolist(),
                     body_bottom_height_m=float(np.percentile(heights, 2)),
                     body_center_m=np.median(bodypoints, axis=0).tolist(),
                     handle_points_m=hp[::max(1, len(hp)//1500)].tolist(),
                     bag_id=bag['id'], body_mask_key=bag['mask_key'],target_selection=selection,
                     bag_perception='whole-bag',whole_bag_detection_used=True,
                     source_joint_deg=np.asarray(frame['joint_deg']).tolist(),
                     source_timestamp_s=float(frame['timestamp_s']),
                     coherent_body_fraction=coherent_fraction,
                     bag_visibility={'frame_complete':bool(bag.get('frame_complete',True)),
                                     'full_silhouette_required':False,
                                     'contact_contour_radius_px':HANDLE_CONTOUR_RADIUS_PX,
                                     'body_extent_source':'visible depth and calibrated support plane'},
                     depth_segmentation=depth_report,
                     handle_body_separation=separation,
                     body_bottom_policy='collision envelope extends to table; visible depth is not the true bag bottom',
                     grasp_candidates=[dict(item) for item in validated],
                     collision_scope='机器人、相机、桌面、袋身包络及提手实体；路径外物体需保持清空',
                     executable=False)
    return candidate, bagmask


def recognize(frame, run, client, c, pixel, cancel, artifact='observed'):
    """Run DINO+SAM once and keep independent artifacts for each viewpoint."""
    if not artifact.replace('_','').isalnum():
        raise ValueError('识别产物名称只能包含字母、数字和下划线')
    save_frame(run, artifact, frame)
    network_name='network' if artifact=='observed' else artifact+'_network'
    detection_name='detection.png' if artifact=='observed' else artifact+'_detection.png'
    preview_name='preview.png' if artifact=='observed' else artifact+'_preview.png'
    geometry_name='geometry.json' if artifact=='observed' else artifact+'_geometry.json'
    selection_name='target_selection.json' if artifact=='observed' else artifact+'_target_selection.json'
    direct=c.get('bag_perception','whole-bag')=='handles'
    publish(run, '正在直接识别提手实体…' if direct else '正在识别外卖袋与提手实体…',
            snapshot=artifact+'.png',phase='detecting')
    if direct:
        analyze=client.analyze_bag_handles
    else:analyze=getattr(client,'analyze_bag',None) or client.analyze
    network = analyze(run/(artifact+'.npz'), run/network_name, cancel)
    with np.load(network['masks_path'], allow_pickle=False) as z:
        masks = {k: z[k].copy() for k in z.files}
    selection={}
    try:
        measure=measure_direct_handle if direct else measure_handle
        g,mask=measure(frame,network,masks,pixel,c,
                       segmentation_dir=run/network_name,selection_report=selection)
    except StopRequested:
        raise
    except RuntimeError as error:
        raise BagRecognitionFailure(str(error)) from error
    finally:
        if selection:write_json(run/selection_name,selection)
        # Keep raw SAM artifacts intact; display the masks actually used for
        # geometry, including when a later geometry check cannot find a grasp.
        refined_path=run/network_name/'depth_refined_masks.npz'
        detection_masks=refined_path if refined_path.exists() else network['masks_path']
        cv2.imwrite(str(run/detection_name),
                    draw_detection(frame['color'],network['objects'],detection_masks))
    image = frame['color'].copy()
    selected = masks[g['mask_key']].astype(bool)
    image[selected] = (image[selected]*.4 + np.array([0, 220, 255])*.6).astype(np.uint8)
    cv2.drawMarker(image, tuple(g['pixel']), (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
    cv2.imwrite(str(run/preview_name), image)
    write_json(run/geometry_name, g)
    publish(run, '提手实体与三维位置已识别', snapshot=preview_name, phase='measured')
    return g, mask


def box_corners(lower, upper):
    return np.array([[x, y, z] for x in (lower[0], upper[0])
                     for y in (lower[1], upper[1]) for z in (lower[2], upper[2])])


def handle_mesh(points):
    if not len(points): return None
    centers=(np.unique(np.floor(np.asarray(points)/.004).astype(int),axis=0)+.5)*.004
    cube=trimesh.creation.box(extents=[.008]*3)
    vertices=(cube.vertices[None]+centers[:,None]).reshape(-1,3)
    faces=(cube.faces[None]+np.arange(len(centers))[:,None,None]*len(cube.vertices)).reshape(-1,3)
    mesh=fcl.BVHModel();mesh.beginModel(len(vertices),len(faces))
    mesh.addSubModel(vertices,faces);mesh.endModel()
    return mesh


@lru_cache(maxsize=1)
def pad_contact_core_bounds():
    """Actual distal pad mesh bounds over the calibrated 0–70 mm sweep."""
    scene=Scene(guard.CAL,[10.,10.,.01],gripper_offset_m=[0,.0027,0])
    q=np.zeros(6);flange=model_pose(q,guard.CAL['robot_model']);pads=[]
    for opening in (0.,.070):
        scene.opening=opening;transforms=scene.transforms(q)
        for name in ('link7','link8'):
            tf=transforms[name]
            local=(scene.vertices[name]@tf[:3,:3].T+tf[:3,3]-flange[:3,3])@flange[:3,:3]
            # This is the measured start of the distal contact pad, not the
            # proximal shaft or gripper base. Include outer finger thickness.
            pads.append(local[local[:,2]>=.102])
    vertices=np.vstack(pads)
    return vertices.min(0),vertices.max(0)


@lru_cache(maxsize=1)
def pad_contact_bounds():
    """Distal pad bounds including point-cloud and IK uncertainty."""
    lo,hi=pad_contact_core_bounds()
    # 8 mm voxel half-diagonal + 2 mm contact-distance gate + 0.5 mm IK tolerance.
    allowance=np.sqrt(3)*.004+.002+.0005
    return lo-allowance,hi+allowance


def pad_contact_material(points,grasp_pose):
    """Only material near the distal finger sweep may make grasp contact."""
    pose=np.asarray(grasp_pose,float)
    local=(np.asarray(points)-pose[:3,3])@pose[:3,:3]
    lo,hi=pad_contact_bounds()
    return np.all((local>=lo)&(local<=hi),axis=1)


def require_detected_contact_on_pad(candidate,grasp_pose,margin_m=.002):
    """Keep a translated grasp's measured contact inside the real pad face.

    The collision-free fallback may move the flange centre a few millimetres
    across the wide distal pads.  It must not move the detected strap contact
    onto the proximal finger shaft or outside the physical pad footprint.
    """
    contact=np.asarray(candidate['contact_surface_m'],float)
    pose=np.asarray(grasp_pose,float)
    if contact.shape!=(3,) or pose.shape!=(4,4) or not np.isfinite(contact).all() or not np.isfinite(pose).all():
        raise RuntimeError('提手接触点或夹持位姿无效')
    if not np.isfinite(margin_m) or not 0<=margin_m<=.004:
        raise ValueError('夹持垫内缘余量必须在 0–4 mm 内')
    local=(contact-pose[:3,3])@pose[:3,:3]
    lo,hi=pad_contact_core_bounds()
    if np.any(local<lo+margin_m) or np.any(local>hi-margin_m):
        raise RuntimeError('平移后检测提手点不在夹爪末端夹持垫内')
    return local


def hanging_body(body,body_center,anchor,rot,delta,angle,settle_deg=30.):
    """Gravity suspension: unchanged at pickup, centred after a broad turn."""
    result=(np.asarray(body)-anchor)@rot.T+anchor+delta
    transformed_center=(np.asarray(body_center)-anchor)@rot.T+anchor+delta
    settle=float(np.clip(abs(angle)/np.radians(settle_deg),0.,1.))
    settle=settle*settle*(3.-2.*settle)
    hanging_center=anchor+delta
    result[:,:2]+=(hanging_center[:2]-transformed_center[:2])*settle
    return result,settle


def soft_handle_finger_contact(name,contact):
    """A grasping strap may touch either distal finger; other links stay solid."""
    return bool(contact and name in ('link7','link8'))


def experimental_handle_base_contact(name,attached,contact,c):
    """Explicit trial policy for strap contact during pinch or while held."""
    return bool(c.get('experimental_handle_base_contact') is True
                and contact and name=='gripper_base')


def experimental_handle_camera_contact(attached,contact,c):
    """The same held flexible strap policy for the wrist-mounted camera shell."""
    return bool(c.get('experimental_handle_base_contact') is True
                and attached and contact)


def experimental_handle_finger_contact(name,c):
    """Permit the flexible strap to brush the two distal fingers in trial mode."""
    return bool(c.get('experimental_handle_base_contact') is True
                and name in ('link7','link8'))


class BagScene:
    """Gravity-aligned bag envelope; no rigid bottle attachment assumptions."""
    def __init__(self, g, c, grasp_pose=None):
        self.g, self.c, self.grasp = g, c, grasp_pose
        self.release_sliding_contact=False
        self.soft_contact_evidence={'samples':0,'examples':[]}
        self.table=BoundedTable(c,g['table'])
        self.scene = Scene(guard.CAL, [10., 10., .01], gripper_offset_m=[0, .0027, 0],
                           table_geometry=self.table,check_can=False)
        self.body = box_corners(g['body_lower_m'], g['body_upper_m'])
        self.body_center = np.array(g.get('body_center_m',(self.body.min(0)+self.body.max(0))/2))
        self.anchor = np.array(g['contact_surface_m'])
        self.handles = np.array(g['handle_points_m'])
        self.allhandles_mesh=handle_mesh(self.handles)
        # Derive permitted material contact from the actual distal finger
        # footprint and its closure sweep, instead of a sphere around TCP.
        # Mesh-derived bounds include thickness and voxel/distance uncertainty.
        permitted=pad_contact_material(self.handles,grasp_pose) if grasp_pose is not None else np.zeros(len(self.handles),bool)
        self.fingerhandles_mesh=handle_mesh(self.handles[~permitted])
        self.contact_material_points=int(permitted.sum())
        self._refresh_collision_objects()

    def _refresh_collision_objects(self):
        """Reuse immutable FCL geometry while updating only sample poses."""
        self._robot_objects={name:fcl.CollisionObject(mesh,fcl.Transform())
                             for name,mesh in self.scene.meshes.items()}
        self._allhandles_object=(fcl.CollisionObject(self.allhandles_mesh,fcl.Transform())
                                 if self.allhandles_mesh is not None else None)
        self._fingerhandles_object=(fcl.CollisionObject(self.fingerhandles_mesh,fcl.Transform())
                                    if self.fingerhandles_mesh is not None else None)
        self._camera_object=fcl.CollisionObject(
            fcl.Box(*self.scene.camera_dimensions_m),fcl.Transform())

    def check(self, q, opening, attached=False, contact=False):
        self.scene.opening = opening
        problems = self.scene.check(q)['problems']
        if problems: raise RuntimeError('机器人碰撞：'+', '.join(problems))
        pose = model_pose(q, guard.CAL['robot_model'])
        body, handles = self.body.copy(), self.handles.copy()
        rot=np.eye(3); translation=np.zeros(3)
        if attached:
            if self.grasp is None: raise RuntimeError('缺少本轮夹持位姿')
            # Keep bag vertical under gravity; permit yaw following J1 only.
            angle = np.radians(float(q[0])-self.g['grasp_j1_deg'])
            co, si = np.cos(angle), np.sin(angle)
            rot = np.array([[co,-si,0],[si,co,0],[0,0,1]])
            tcp = np.array(self.c['tcp_m'])
            delta = (pose[:3,3]+pose[:3,:3]@tcp
                     - self.grasp[:3,3]-self.grasp[:3,:3]@tcp)
            body,settle=hanging_body(body,self.body_center,self.anchor,rot,delta,angle,
                                     self.c['hang_settle_deg'])
            handles = (handles-self.anchor)@rot.T + self.anchor+delta
            # A loaded fabric handle is a flexible suspension, not a rigid
            # bracket. At the grasp landmark the body remains where it was
            # observed. As the base turns, gravity brings its horizontal
            # centre under the pinch point. Blend over the first 30 degrees
            # and retain swing_margin_m around the resulting envelope.
            translation=self.anchor+delta-rot@self.anchor
        bodyobj = gripper_base_body = None
        if self.c.get('check_bag_body_robot_collision', True):
            margin = self.c['body_margin_m']
            extra = self.c['swing_margin_m'] if attached else 0.
            sag = self.c['maximum_sag_m'] if attached else 0.
            lo = body.min(0)-[margin+extra,margin+extra,margin+sag]
            hi = body.max(0)+[margin+extra,margin+extra,margin]
            center = fcl.Transform((lo+hi)/2)
            bodyobj = fcl.CollisionObject(fcl.Box(*np.maximum(hi-lo,.008)), center)
            gripper_base_body = bodyobj
            if extra and not self.c.get('check_gripper_base_swing_margin', True):
                size = np.maximum(hi-lo-[2*extra, 2*extra, 0.], .008)
                gripper_base_body = fcl.CollisionObject(fcl.Box(*size), center)
        # Only a small neighbourhood around the chosen pinch may touch fingers.
        tfhandle=fcl.Transform(rot,translation)
        allhandles=getattr(self,'_allhandles_object',None)
        if allhandles is None and self.allhandles_mesh is not None:
            allhandles=fcl.CollisionObject(self.allhandles_mesh,tfhandle)
        elif allhandles is not None:allhandles.setTransform(tfhandle)
        finger_mesh=self.fingerhandles_mesh if contact else self.allhandles_mesh
        fingerhandles=(getattr(self,'_fingerhandles_object',None) if contact
                       else allhandles)
        if fingerhandles is None and finger_mesh is not None:
            fingerhandles=fcl.CollisionObject(finger_mesh,tfhandle)
        elif fingerhandles is not allhandles and fingerhandles is not None:
            fingerhandles.setTransform(tfhandle)
        transforms = self.scene.transforms(q)
        normal = np.array(self.g['table']['normal']); offset = self.g['table']['offset']
        check_handle_links = self.c.get('check_handle_link_collision', True)
        for name, mesh in self.scene.meshes.items():
            tf = transforms[name]
            cached=getattr(self,'_robot_objects',{})
            obj=cached.get(name)
            if obj is None:obj=fcl.CollisionObject(mesh,fcl.Transform(tf[:3,:3],tf[:3,3]))
            else:obj.setTransform(fcl.Transform(tf[:3,:3],tf[:3,3]))
            # body_margin_m already contains the required static clearance.
            # Do not add another link/camera clearance outside that envelope.
            envelope = gripper_base_body if name == 'gripper_base' else bodyobj
            if envelope is not None and fcl.distance(obj, envelope)<=1e-6:
                raise RuntimeError('袋身包络碰撞：'+name)
            if not check_handle_links:
                continue
            obstacle = fingerhandles if name in ('link7','link8') else allhandles
            # The paper/fabric strap is intentionally between the fingers and
            # can bend onto either distal finger during insertion, closure,
            # carrying and release. Keep the bag body, gripper base, camera
            # and every other arm link as solid obstacles.
            if (soft_handle_finger_contact(name,contact)
                    or experimental_handle_finger_contact(name,self.c)):
                obstacle=None
            if obstacle is not None and fcl.distance(obj, obstacle) < .002:
                if experimental_handle_base_contact(name,attached,contact,self.c):
                    self.soft_contact_evidence['samples']+=1
                    if len(self.soft_contact_evidence['examples'])<8:
                        self.soft_contact_evidence['examples'].append({
                            'link':name,'joint_deg':np.asarray(q,float).tolist(),
                            'attached':bool(attached),'physical_contact_verified':False})
                    continue
                raise RuntimeError('提手非夹持区域碰撞：'+name)
        tc = guard.camera(q); cc = tc[:3,3]+tc[:3,:3]@self.scene.camera_center_camera_m
        cam=getattr(self,'_camera_object',None)
        if cam is None:
            cam=fcl.CollisionObject(fcl.Box(*self.scene.camera_dimensions_m),
                                    fcl.Transform(tc[:3,:3],cc))
        else:cam.setTransform(fcl.Transform(tc[:3,:3],cc))
        if bodyobj is not None and fcl.distance(cam, bodyobj)<=1e-6:
            raise RuntimeError('相机进入袋身净空包络')
        handle_gap = fcl.distance(cam, allhandles) if allhandles is not None else float('inf')
        if handle_gap < .008:
            if self.c.get('warn_on_camera_handle_clearance', False):
                key = ('camera_handle_overlap_warning_samples' if handle_gap <= 1e-6
                       else 'camera_handle_warning_samples')
                self.soft_contact_evidence[key] = self.soft_contact_evidence.get(key, 0) + 1
            elif experimental_handle_camera_contact(attached,contact,self.c):
                self.soft_contact_evidence['samples']+=1
                if len(self.soft_contact_evidence['examples'])<8:
                    self.soft_contact_evidence['examples'].append({
                        'link':'camera','joint_deg':np.asarray(q,float).tolist(),
                        'attached':True,'physical_contact_verified':False})
            else:
                raise RuntimeError('相机与提手模型重叠' if handle_gap <= 1e-6 else '相机与提手净空不足 8 mm')
        if attached:
            initial = np.min(self.body@normal+offset)
            # The bag may descend below tabletop height once it is outside
            # the rear edge; keep checking its entire volume against the table.
            checked_body=body
            clearance=min(initial,-.002)-.002
            pickup_center_shift=body.mean(0)-self.body.mean(0)
            supported_table_pickup=(
                self.c.get('pickup_support_surface') == 'table'
                and np.linalg.norm(pickup_center_shift[:2]) <= .030)
            if supported_table_pickup:
                # At a tabletop pickup the observed lower envelope is already
                # supported by the plane.  Do not apply the airborne sag
                # allowance until the bag has actually risen clear.  This
                # exception is restricted to the original XY pickup
                # neighbourhood; every transfer pose uses the normal strict
                # hanging-bag/table collision model below.
                lift_along_normal=float(pickup_center_shift@normal)
                if lift_along_normal < self.c['maximum_sag_m']+.004:
                    checked_body=body
                    clearance=min(initial,-.002)-.002
                else:
                    checked_body=body-np.array([0.,0.,self.c['maximum_sag_m']])
                    clearance=0.
            elif 'table_return' in self.c:
                # A pickup below the rear table edge must never authorize
                # the bag to cross the front tabletop at that same low Z.
                checked_body=body-np.array([0.,0.,self.c['maximum_sag_m']])
                clearance=0.
            if self.table.collides_vertices(checked_body,clearance_m=clearance):
                raise RuntimeError('带袋路径使袋身进入实际桌面范围')

    def path(self, a, b, opening, cancel, **kw):
        a,b=np.asarray(a,float),np.asarray(b,float)
        if a.shape!=(6,) or b.shape!=(6,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('关节路径必须是两个六轴有限姿态')
        # a may be live feedback just beyond an exact nominal boundary; it is
        # sampled for collision geometry but never sent as a target.
        from gbag_motion import check_boundary_feedback
        check_boundary_feedback(np.rint(a*1000).astype(int).tolist())
        check_targets(np.rint(b*1000).astype(int).tolist())
        points=np.linspace(a,b,max(2,int(np.ceil(max(abs(b-a))/.5))+1))
        # Early coarse rejection saves work; every 0.5° sample is still
        # required before any path can pass. These are not motion waypoints.
        order=list(range(0,len(points),10))+[len(points)-1]
        order+=list(range(len(points)))
        soft_step=float(getattr(self,'c',{}).get('soft_collision_path_step_deg',.5))
        soft_stride=max(1,int(round(soft_step/.5)))
        seen=set()
        for i in order:
            if i in seen:continue
            seen.add(i);cancel()
            try:
                full_check=(soft_stride==1 or i%soft_stride==0 or i==len(points)-1
                            or not hasattr(self,'scene'))
                if full_check:self.check(points[i],opening,**kw)
                else:
                    # Keep rigid robot/self/table sampling at 0.5 degrees.
                    # Only the compliant bag/strap model uses the configured
                    # coarser interval requested for faster supervised runs.
                    self.scene.opening=opening
                    problems=self.scene.check(points[i])['problems']
                    if problems:raise RuntimeError('机器人碰撞：'+', '.join(problems))
            except RuntimeError as error:
                error.collision_joint_deg=points[i].tolist()
                error.path_fraction=i/max(1,len(points)-1)
                raise

    def swept(self,release_sliding_contact=False):
        """One convex finger sweep encloses every opening, including closure."""
        from go_zero import make_home_scene
        other=BagScene(self.g,self.c,self.grasp)
        other.soft_contact_evidence=self.soft_contact_evidence
        other.scene=make_home_scene(self.c['actual_max_opening_m'],table_geometry=other.table)
        other._refresh_collision_objects()
        other.release_sliding_contact=release_sliding_contact
        return other


def projected_handle_metrics(frame,joints,points):
    """Project measured base-frame handle material into a candidate camera view."""
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1:]!=(3,) or len(points)<8 or not np.isfinite(points).all():
        raise RuntimeError('第二视角选择缺少可靠提手三维点')
    camera=guard.camera(np.asarray(joints,float))
    local=(points-camera[:3,3])@camera[:3,:3]
    forward=local[:,2]>.05
    if forward.sum()<8:raise RuntimeError('候选观察位看不到提手正深度')
    uv=cv2.projectPoints(local[forward],np.zeros(3),np.zeros(3),
                         np.asarray(frame['camera_matrix'],float),
                         np.asarray(frame['distortion'],float))[0][:,0]
    height,width=frame['color'].shape[:2]
    inside=((uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height))
    visible_fraction=float(inside.sum()/len(points))
    if inside.sum()<8:raise RuntimeError('候选观察位内提手有效投影不足')
    lo=np.percentile(uv[inside],2,axis=0);hi=np.percentile(uv[inside],98,axis=0)
    margin=float(min(lo[0],lo[1],width-1-hi[0],height-1-hi[1]))
    return {'visible_fraction':visible_fraction,'bounds_px':[lo.tolist(),hi.tolist()],
            'center_px':np.median(uv[inside],axis=0).tolist(),'edge_margin_px':margin}


def adaptive_second_view_reasons(frame,g,c,planning_error=None):
    """Request another view only for measurable geometry/reach ambiguity."""
    if c.get('adaptive_second_view',False) is not True:return []
    reasons=[]
    try:
        metrics=projected_handle_metrics(frame,g['source_joint_deg'],g['handle_points_m'])
        if metrics['edge_margin_px']<float(c.get('second_view_edge_margin_px',50)):
            reasons.append('提手靠近第一视角画面边缘')
        if metrics['visible_fraction']<.95:reasons.append('第一视角提手投影不完整')
    except RuntimeError as error:reasons.append(str(error))
    if float(g.get('depth_valid_fraction',1.))<.8:
        reasons.append('第一视角提手深度有效比例偏低')
    if float(g.get('surface_rms_mm',0.))>1.5:
        reasons.append('第一视角提手局部表面拟合不稳定')
    if planning_error is not None:
        report=getattr(planning_error,'planning_report',{})
        rows=report.get('candidate_rejection_details',[])
        early={'grasp_orientation','grasp_position','pregrasp_ik','grasp_ik',
               'approach_joint_envelope','start_opening'}
        if rows and all(row.get('stage') in early for row in rows):
            reasons.append('第一视角候选仅到达抓取逆解或关节包络阶段')
    return list(dict.fromkeys(reasons))


def first_view_planning_readiness(frame,g,c):
    """Decide whether a complete first-view plan is worth attempting.

    The configured second-view edge margin is an information-gain trigger, not
    proof that the current measurement is unusable.  A fully visible handle
    with reliable local RGB-D geometry can be planned first; an extra view is
    then needed only if that complete plan fails.
    """
    try:
        metrics=projected_handle_metrics(frame,g['source_joint_deg'],g['handle_points_m'])
    except RuntimeError as error:
        return {'ready':False,'reason':str(error),'checks':{
            'projection_available':False}}
    depth=float(g.get('depth_valid_fraction',0.))
    surface=float(g.get('surface_rms_mm',float('inf')))
    minimum_edge_margin_px=12.
    checks={
        'projection_available':True,
        'visible_fraction':metrics['visible_fraction'],
        'minimum_visible_fraction':.95,
        'edge_margin_px':metrics['edge_margin_px'],
        'minimum_edge_margin_px':minimum_edge_margin_px,
        'depth_valid_fraction':depth,
        'minimum_depth_valid_fraction':.8,
        'surface_rms_mm':surface,
        'maximum_surface_rms_mm':1.5,
    }
    ready=bool(metrics['visible_fraction']>=.95
               and metrics['edge_margin_px']>=minimum_edge_margin_px
               and depth>=.8 and surface<=1.5)
    return {'ready':ready,
            'reason':('第一视角提手完整且三维质量可靠'
                      if ready else '第一视角提手完整度或三维质量不足'),
            'checks':checks}


def plan_adaptive_second_view(frame,g,c,cancel=lambda:None):
    """Choose a short, checked view motion from this frame's handle geometry."""
    start=np.asarray(g['source_joint_deg'],float)
    points=np.asarray(g['handle_points_m'],float)
    initial=projected_handle_metrics(frame,start,points)
    scene=BagScene(g,c);candidates=[];rejected=[]
    for index,offset in enumerate(c.get('second_view_joint_offsets_deg',
                                        DEFAULT_SECOND_VIEW_OFFSETS),1):
        cancel();target=start+np.asarray(offset,float)
        try:
            check_targets(np.rint(target*1000).astype(int).tolist())
            metrics=projected_handle_metrics(frame,target,points)
            if metrics['visible_fraction']<.95:
                raise RuntimeError('提手投影完整比例不足 0.95')
            camera0=guard.camera(start);camera1=guard.camera(target)
            baseline=float(np.linalg.norm(camera1[:3,3]-camera0[:3,3]))
            if baseline<.025:raise RuntimeError('相机平移基线不足 25 mm')
            scene.path(start,target,0.,cancel)
            motion=float(np.max(abs(target-start)))
            gain=metrics['edge_margin_px']-initial['edge_margin_px']
            score=float(metrics['edge_margin_px']+baseline*100-motion*.8)
            candidates.append({'index':index,'target_deg':target.tolist(),
                'joint_offset_deg':np.asarray(offset,float).tolist(),
                'predicted':metrics,'edge_margin_gain_px':float(gain),
                'camera_baseline_m':baseline,'maximum_joint_motion_deg':motion,
                'score':score})
        except RuntimeError as error:
            rejected.append({'index':index,'joint_offset_deg':list(offset),'error':str(error)})
    if not candidates:
        raise RuntimeError('没有通过检查且能改善提手视角的第二观察位')
    selected=max(candidates,key=lambda row:row['score'])
    if (initial['edge_margin_px']<float(c.get('second_view_edge_margin_px',50))
            and selected['edge_margin_gain_px']<10):
        raise RuntimeError('第二观察位不能把提手有效移离画面边缘')
    return {'status':'adaptive_second_view_planned','source_joint_deg':start.tolist(),
            'initial_projection':initial,'selected':selected,
            'passed_candidates':candidates,'rejected_candidates':rejected,
            'checks':['joint_limits','robot','camera','table','bag_body','handle_material'],
            'requires_fresh_rgbd_and_sam':True,'basket_modeled':False,
            'motion_commanded':False}


def fuse_multiview_geometry(first,second,c):
    """Cross-check independently segmented RGB-D views in base coordinates."""
    body_delta=float(np.linalg.norm(np.asarray(first['body_center_m'])-
                                    np.asarray(second['body_center_m'])))
    if body_delta>.080:raise RuntimeError('两视角袋身中心不一致，不能确认同一外卖袋')
    a=np.asarray(first['handle_points_m'],float);b=np.asarray(second['handle_points_m'],float)
    if (a.ndim!=2 or b.ndim!=2 or a.shape[1:]!=(3,) or b.shape[1:]!=(3,)
            or min(len(a),len(b))<8):
        raise RuntimeError('两视角提手点云不足')
    distance_ab=cKDTree(b).query(a)[0];distance_ba=cKDTree(a).query(b)[0]
    cloud_gate=float(c.get('multiview_candidate_match_m',.025))
    overlap_ab=float(np.mean(distance_ab<=cloud_gate));overlap_ba=float(np.mean(distance_ba<=cloud_gate))
    if min(overlap_ab,overlap_ba)<.12:
        raise RuntimeError('两视角提手点云没有足够的同一实体重叠')
    first_rows=first.get('grasp_candidates') or [first]
    second_rows=second.get('grasp_candidates') or [second]
    matches=[]
    for row in second_rows:
        point=np.asarray(row['contact_surface_m'],float)
        nearest=min(first_rows,key=lambda old:np.linalg.norm(
            point-np.asarray(old['contact_surface_m'],float)))
        delta=float(np.linalg.norm(point-np.asarray(nearest['contact_surface_m'],float)))
        if delta>cloud_gate:continue
        old_pose=np.asarray(nearest['T_base_contact'],float)
        new_pose=np.asarray(row['T_base_contact'],float)
        normal_angle=float(np.degrees(np.arccos(np.clip(abs(old_pose[:3,2]@new_pose[:3,2]),-1,1))))
        closing_angle=float(np.degrees(np.arccos(np.clip(abs(old_pose[:3,1]@new_pose[:3,1]),-1,1))))
        if max(normal_angle,closing_angle)>70:continue
        merged={**row};center=(point+np.asarray(nearest['contact_surface_m'],float))/2
        pose=new_pose.copy();pose[:3,3]=center
        merged.update(contact_surface_m=center.tolist(),T_base_contact=pose.tolist(),
                      multiview_position_delta_m=delta,
                      multiview_normal_difference_deg=normal_angle,
                      multiview_closing_axis_difference_deg=closing_angle)
        matches.append(merged)
    if not matches:raise RuntimeError('两视角没有位置与方向一致的提手夹持点')
    matches.sort(key=lambda row:(-row['contact_surface_m'][2],row['multiview_position_delta_m']))
    selected=matches[0]
    lower=np.minimum(first['body_lower_m'],second['body_lower_m'])
    upper=np.maximum(first['body_upper_m'],second['body_upper_m'])
    handles=np.unique(np.round(np.vstack([a,b]),5),axis=0)
    evidence={'status':'same_handle_multiview_verified','view_count':2,
        'source_joint_deg':[first['source_joint_deg'],second['source_joint_deg']],
        'body_center_difference_m':body_delta,
        'handle_cloud_overlap_fraction':[overlap_ab,overlap_ba],
        'handle_cloud_median_error_m':[float(np.median(distance_ab)),float(np.median(distance_ba))],
        'matched_grasp_candidate_count':len(matches),'maximum_candidate_match_m':cloud_gate,
        'fusion_policy':'average matched contact position; use second centered-view orientation; union collision envelope'}
    fused={**second,**selected,'body_lower_m':lower.tolist(),'body_upper_m':upper.tolist(),
           'body_center_m':((np.asarray(first['body_center_m'])+
                             np.asarray(second['body_center_m']))/2).tolist(),
           'body_bottom_height_m':float(min(first['body_bottom_height_m'],
                                             second['body_bottom_height_m'])),
           'handle_points_m':handles.tolist(),'grasp_candidates':matches,
           'multiview_evidence':evidence,'executable':False}
    return fused,evidence


def configured_waypoints(c):
    """Retain the copied bottle task's transfer and release landmarks."""
    targets=[]
    for key in ('approach_joint_deg','release_joint_deg','retreat_joint_deg'):
        values=np.asarray(c['placement'][key],float)
        if values.shape!=(6,) or not np.isfinite(values).all():
            raise ValueError(f'{key} 必须是六个有限角度值')
        check_targets(np.rint(values*1000).astype(int).tolist())
        require_planned_j5([values],f'抓袋 {key}')
        targets.append(values)
    if not np.allclose(targets[0],targets[2],rtol=0,atol=1e-9):
        raise ValueError('释放后返回位必须与转运标点一致')
    return targets[:2]


def check_placement_before_close(arm, config):
    arm.cancel_check()
    _, release = configured_waypoints(config)
    arm.event('placement_checked_before_close', '放置点关节校验通过，允许闭爪',
              release_joint_deg=release.tolist())


def configured_observation(c, *, second=False):
    """Absolute six-axis observation angles in degrees."""
    key='second_observe_joint_deg' if second else 'observe_joint_deg'
    if second and c.get(key) is None:return None
    values=np.asarray(c[key],float)
    if values.shape!=(6,) or not np.isfinite(values).all():
        raise ValueError(f'{key} 必须是六个有限角度值')
    require_planned_j5([values],'抓袋二号观察位' if second else '抓袋观察位')
    command=np.rint(values*1000).astype(int)
    check_targets(command.tolist())
    return command.astype(float)/1000


def plan_observation_reposition(current,c,cancel=lambda:None,*,geometry_backend=None):
    """Check the route from the measured home pose to the configured view."""
    from gbag_motion import check_boundary_feedback
    from go_zero import make_home_scene
    current=np.asarray(current,float);target=configured_observation(c)
    if target is None:raise ValueError('未配置六轴观察位')
    if current.shape!=(6,) or not np.isfinite(current).all():
        raise ValueError('当前关节反馈必须是六个有限值')
    check_boundary_feedback(np.rint(current*1000).astype(int).tolist())
    if max(abs(current))>common.OBSERVATION_POSE_TOLERANCE_DEG:
        raise RuntimeError('自动前往新观察位需要从六轴零位附近启动，请先执行 up0')
    path=np.linspace(current,target,max(2,int(np.ceil(max(abs(target-current))/.5))+1))
    checks=[]
    gpu_result=None
    if geometry_backend is not None:
        gpu_result=geometry_backend.observation_path(path,c,cancel=cancel)
        if len(gpu_result['samples'])!=len(path):
            raise RuntimeError('观察路径 GPU 检查未返回完整采样')
        for q,sample in zip(path,gpu_result['samples']):
            cancel();problems=sample['problems']
            if problems:
                raise RuntimeError('零位到新观察位的路径碰撞检查未通过：'+', '.join(problems))
            checks.append(q.tolist())
    else:
        scene=make_home_scene(c['actual_max_opening_m'],table_geometry=BoundedTable(c))
        for q in path:
            cancel();problems=scene.check(q)['problems']
            if problems:
                raise RuntimeError('零位到新观察位的路径碰撞检查未通过：'+', '.join(problems))
            checks.append(q.tolist())
    result={'kind':'configured_absolute_observation','source':'user_observation_joint_deg',
            'start_deg':current.tolist(),'target_deg':target.tolist(),
            'path_deg':checks,'checked_opening_envelope_m':[0.,c['actual_max_opening_m']],
            'checks':['joint_limits','self_collision','bounded_table','camera_table'],
            'required_start':'six_axis_zero','motion_commanded':False}
    if gpu_result is not None:
        result.update(collision_backend=gpu_result['backend'],gpu_check_seconds=gpu_result['geometry_seconds'])
    return result


def fixed_second_view_pose_check(c, geometry=None):
    """Check the jaw sweep and any bag envelope measured in the first view."""
    if geometry is None:
        from go_zero import make_home_scene
        scene=make_home_scene(c['actual_max_opening_m'],table_geometry=BoundedTable(c))
    else:
        scene=BagScene(geometry,c).swept()

    def check(q, _index):
        require_planned_j5([q],'抓袋二号观察路径')
        if geometry is None:
            problems=scene.check(q)['problems']
            if problems:raise RuntimeError('二号观察位路径碰撞：'+', '.join(problems))
        else:
            scene.check(q,0.)
    return check


def capture_fixed_second_view(arm, c, target, geometry, error):
    from bottle_pick import observation_gripper
    from motion_transitions import execute_route

    run=arm.run
    report={'first_view_error':str(error),'target_deg':target.tolist(),
            'first_view_stage':'recognition' if isinstance(error,BagRecognitionFailure) else 'planning',
            'status':'checking_route'}
    if isinstance(error,BagPlanningFailure):
        write_json(run/'initial_planning_failure.json',error.planning_report)
    write_json(run/'fixed_second_view.json',report)
    arm.require_fresh_feedback_after_pause()
    observation_gripper(arm,run,'bag_second_observe')
    check=fixed_second_view_pose_check(c,geometry)
    arm.event('fixed_second_view','一号观察位未找到可执行抓取，检查前往固定二号观察位的路线')
    actual=execute_route(arm,[target],check_pose=check,label='bag_second_observation',
                         feedback_progress_budget_deg=c.get('tracking_pause_deg',2.))
    check(actual,0)
    frame,q=arm.capture()
    report.update(status='captured',actual_deg=np.asarray(q).tolist())
    write_json(run/'fixed_second_view.json',report)
    return frame,q,report


def waypoint_report(c,*,geometry_backend=None):
    """Offline robot-only endpoint checks; no camera, CAN or actuation."""
    from go_zero import make_home_scene
    scene=None
    if geometry_backend is None:
        scene=make_home_scene(c['actual_max_opening_m'],table_geometry=BoundedTable(c));scene.opening=0.
    rows=[]
    observation=configured_observation(c)
    observation_route={'status':'not_configured'}
    if observation is not None:
        pose=model_pose(observation,guard.CAL['robot_model'])
        if geometry_backend is not None:
            problems=geometry_backend.observation_path([observation],c)['samples'][0]['problems']
        else:problems=scene.check(observation)['problems']
        rows.append({'name':'新观察位','joint_deg':observation.tolist(),
                     'source_joint_deg':c['observe_joint_deg'],
                     'tcp_m':(pose[:3,3]+pose[:3,:3]@np.array(c['tcp_m'])).tolist(),
                     'problems':problems})
        try:
            options={} if geometry_backend is None else {'geometry_backend':geometry_backend}
            route=plan_observation_reposition(np.zeros(6),c,**options)
            observation_route={'status':'clear','start_deg':route['start_deg'],
                               'target_deg':route['target_deg'],
                               'sample_count':len(route['path_deg']),
                               'checks':route['checks']}
        except RuntimeError as error:
            observation_route={'status':'blocked','error':str(error)}
    for name,q in zip(('路径1','路径2'),configured_waypoints(c)):
        rows.append({'name':name,'joint_deg':q.tolist(),'problems':[],
                     'checks':['joint_limits'],'source':'user_fixed_joint_deg'})
    order=(['observe'] if observation is not None else [])+[
        'grasp','lift','image_1','above_release','image_2','open','return_image_1','home']
    if c['bag_transfer'].get('close_gripper_after_home',False):
        order.append('close_empty_gripper')
    blocked=any(row['problems'] for row in rows) or observation_route['status']=='blocked'
    return {'status':'blocked' if blocked else 'fixed_targets_valid',
            'waypoints':rows,'motion_commanded':False,
            'observation_route':observation_route,
            'table_workspace':c['table_workspace'],
            'scope':'预检观察路径和固定关节标点；带袋高位转运和下降使用现场袋身几何与本单放置位',
            'post_lift_path_planned':False,'post_lift_geometry_checked':False,
            'release_after_transfer':c.get('release_after_transfer',True),
            'table_return':c.get('table_return'),
            'dynamic_release_requires_live_bag_geometry':(
                'table_return' in c
                and (c['table_return'].get('release_joint_deg') is None
                     or c['table_return'].get('release_joint_policy')
                     == 'calibrated_seed_live_geometry')),
            'dynamic_approach_when_unconfigured':(
                'table_return' in c
                and c['table_return'].get('approach_joint_deg') is None),
            'retreat_reuses_approach_when_unconfigured':(
                'table_return' in c
                and c['table_return'].get('retreat_joint_deg') is None),
            'order':order}


def require_waypoints_clear(c,*,geometry_backend=None):
    options={} if geometry_backend is None else {'geometry_backend':geometry_backend}
    report=waypoint_report(c,**options)
    if report['status']=='blocked':
        reasons=[row['name']+'：'+', '.join(row['problems'])
                 for row in report['waypoints'] if row['problems']]
        if report['observation_route']['status']=='blocked':
            reasons.append(report['observation_route']['error'])
        raise BagPlanningFailure('固定目标或观察路径未通过检查，未发送运动：'+'；'.join(reasons),report)
    return report


def plan_fixed_release(qplace,scene,c,cancel=lambda:None):
    if 'table_return' in c:
        from gbag_table_return import plan
        return plan(qplace,scene,c,cancel)
    target=configured_waypoints(c)[1]
    sweep=scene.swept(release_sliding_contact=True)
    sweep.path(qplace,target,0.,cancel,attached=True,contact=True)
    pose=model_pose(target,guard.CAL['robot_model'])
    return {'target_deg':target.tolist(),'source':'user_image_2',
            'pitch_deg':float(np.degrees(np.arcsin(np.clip(-pose[2,2],-1,1)))),
            'opening_sweep_checked':True,'release_order':['image_1','image_2','open']}


def configured_approach_orientations(c):
    """Return the normal search followed by explicitly enabled edge poses.

    The local strap frame is reliable enough for the first, narrow search.
    Near the reach boundary, however, requiring the flange to follow that
    frame within 15 degrees can make a visible handle falsely look
    unreachable.  Wider poses remain opt-in because they change grasp
    quality; every one still goes through the unchanged opening, robot,
    camera, bag and handle collision checks in :func:`plan_pick`.
    """
    # The fixed rear-table setup most recently produced a fully checked path
    # at -20/-15. Keep the complete 30-pose grid, but try that pose first.
    pairs=[(-20,-15)]+[(tilt,yaw) for tilt in (0,-20,20,-35,35)
                       for yaw in (0,-15,15) if (tilt,yaw)!=(-20,-15)]
    standard=[(tilt,yaw,flip,'local_strap_frame')
              for tilt,yaw in pairs for flip in (False,True)]
    rows=c.get('extended_approach_orientations_deg',[])
    if not isinstance(rows,list) or len(rows)>8:
        raise ValueError('扩展提手姿态必须是不超过 8 组的 [倾角, 偏转] 列表')
    extended=[]
    for row in rows:
        if (not isinstance(row,list) or len(row)!=2
                or isinstance(row[0],bool) or isinstance(row[1],bool)):
            raise ValueError('扩展提手姿态必须是有限的 [倾角, 偏转]')
        try:values=np.asarray(row,float)
        except (TypeError,ValueError):
            raise ValueError('扩展提手姿态必须是有限的 [倾角, 偏转]') from None
        if not np.isfinite(values).all():
            raise ValueError('扩展提手姿态必须是有限的 [倾角, 偏转]')
        tilt,yaw=values.tolist()
        if abs(tilt)>80 or abs(yaw)>60:
            raise ValueError('扩展提手姿态限于倾角 ±80°、平面偏转 ±60°')
        if abs(tilt)<=35 and abs(yaw)<=15:
            raise ValueError('扩展提手姿态不得重复普通搜索范围')
        for flip in (False,True):
            item=(tilt,yaw,flip,'reach_boundary_fallback')
            if item not in extended:extended.append(item)
    return standard+extended


def configured_base_approach_rotations(c):
    """Validate stable base-frame wrist directions for a fixed basket setup."""
    rows=c.get('base_frame_approach_rotations',[])
    if not isinstance(rows,list) or len(rows)>4:
        raise ValueError('基座系备用夹持方向必须是不超过 4 组的 3x3 旋转矩阵')
    result=[]
    for row in rows:
        try:rotation=np.asarray(row,float)
        except (TypeError,ValueError):
            raise ValueError('基座系备用夹持方向必须是有限的 3x3 旋转矩阵') from None
        if (rotation.shape!=(3,3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6)
                or not np.isclose(np.linalg.det(rotation),1.,atol=1e-6)):
            raise ValueError('基座系备用夹持方向必须是有限的正交右手 3x3 旋转矩阵')
        result.append(rotation)
    return result


def configured_base_grasp_adjustments(c):
    """Return bounded palm-clearance fallbacks for fixed base-frame poses.

    Each configured row is ``[pad_x_offset_m, handle_insert_m]``.  The first
    value moves the flange centre across the broad distal pad face, while the
    second changes insertion depth.  These are intentionally unavailable to
    unconstrained local-frame poses and remain subject to the measured-point
    pad check plus every existing robot, bag, handle, camera and table check.
    """
    nominal=(0.,float(c['handle_insert_m']),'nominal_contact_center')
    rows=c.get('base_frame_grasp_adjustments_m',[])
    if not isinstance(rows,list) or len(rows)>6:
        raise ValueError('基座系夹持微调必须是不超过 6 组的 [夹持垫X偏移, 插入深度]')
    result=[nominal]
    for row in rows:
        try:values=np.asarray(row,float)
        except (TypeError,ValueError):
            raise ValueError('基座系夹持微调必须是有限的 [夹持垫X偏移, 插入深度]') from None
        if values.shape!=(2,) or not np.isfinite(values).all():
            raise ValueError('基座系夹持微调必须是有限的 [夹持垫X偏移, 插入深度]')
        pad_x,insert=values.tolist()
        if abs(pad_x)>.008 or not .002<=insert<=.010:
            raise ValueError('基座系夹持微调限于夹持垫 X 偏移 ±8 mm、插入深度 2–10 mm')
        item=(pad_x,insert,'configured_palm_clearance')
        if item[:2] not in [existing[:2] for existing in result]:result.append(item)
    return result


def configured_transfer_staging(c):
    """Validate preferred joint subsets learned from checked local routes."""
    rows=c.get('transfer_preferred_staged_joint_sets',[])
    if not isinstance(rows,list) or len(rows)>8:
        raise ValueError('优先转运避让组合必须是不超过 8 组的关节编号列表')
    result=[]
    for row in rows:
        if (not isinstance(row,list) or not 1<=len(row)<=5
                or any(isinstance(joint,bool) or not isinstance(joint,int)
                       or not 1<=joint<=6 for joint in row)
                or len(set(row))!=len(row)):
            raise ValueError('优先转运避让组合必须由 1–6 的不重复关节编号组成')
        normalized=tuple(sorted(row))
        if normalized not in result:result.append(normalized)
    return result


def select_planning_candidates(candidates,limit):
    """Keep spatially diverse representatives from one validated handle."""
    rows=list(candidates)
    if len(rows)<=limit:return rows
    points=[np.asarray(row['contact_surface_m'],float) for row in rows]
    if any(point.shape!=(3,) or not np.isfinite(point).all() for point in points):
        raise RuntimeError('提手规划候选包含无效三维接触点')
    selected=[0];remaining=set(range(1,len(rows)))
    while remaining and len(selected)<limit:
        # Preserve the detector's highest candidate, then cover the visible
        # strap rather than spending the budget on neighbouring pixels.
        index=max(remaining,key=lambda i:(
            min(float(np.linalg.norm(points[i]-points[j])) for j in selected),-i))
        selected.append(index);remaining.remove(index)
    return [rows[index] for index in selected]


def group_candidates_by_handle_height(geometry, candidates, contact_point):
    """Order each half by the measured contact's base-frame height."""
    ordered = sorted(candidates, key=lambda candidate: contact_point(candidate)[2], reverse=True)
    points = np.asarray(geometry.get('handle_points_m', []), float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        return None, [], ordered
    heights = points[:, 2]
    midpoint = float((heights.min() + heights.max()) / 2)
    upper, lower = [], []
    for candidate in ordered:
        group = upper if contact_point(candidate)[2] >= midpoint else lower
        group.append(candidate)
    return midpoint, upper, lower


def ordered_grasp_variants(alternatives,c):
    """Search constrained contact IK before fixed orientation templates.

    The old planner multiplied every measured point by a large, fixed wrist
    angle grid.  That is both slow and brittle: a noisy local surface normal
    rotates the whole grid even though the measured strap point is reachable.
    One constrained-IK variant per complete candidate lets the robot choose
    the two otherwise-free wrist degrees of freedom while retaining the
    measured contact point and strap closing direction.  The commissioned
    template grid remains as a fallback.
    """
    orientations=configured_approach_orientations(c)
    standard,extended=orientations[:30],orientations[30:]
    standard=standard[:c.get('planning_local_orientation_fallbacks',30)]
    extended=extended[:c.get('planning_extended_orientation_fallbacks',16)]
    base_rotations=configured_base_approach_rotations(c)
    base_adjustments=configured_base_grasp_adjustments(c)
    variants=[]
    contact_seeds=[None]+[np.asarray(row,float) for row in
                          c.get('contact_ik_seed_joint_deg',[])]
    # A measured contact can have feasible IK branches far from the observation pose.
    for item in alternatives:
        if all(key in item for key in ('contact_surface_m','T_base_contact')):
            for seed_index,seed in enumerate(contact_seeds):
                variants.append((item,'contact_ik',None,None,False,
                    'contact_constrained_ik',None,0.,c['handle_insert_m'],
                    'measured_contact_constrained_ik',seed_index,seed))
    # Calibrated base-frame poses produced the recent feasible gbag3 grasps.
    # They still receive all the same IK, envelope and path checks below.
    for item in alternatives:
        variants += [(item,'base_frame',None,None,flip,'base_frame_reach_fallback',rotation,
                      pad_x,insert,position_source,None,None)
                     for rotation in base_rotations
                     for pad_x,insert,position_source in base_adjustments
                     for flip in (False,True)]
    # Interleave spatial candidates so one bad local patch cannot consume the
    # whole normal-orientation grid before another measured point is tried.
    for tilt,yaw,flip,source in standard:
        variants += [(item,'relative',tilt,yaw,flip,source,None,0.,c['handle_insert_m'],
                      'nominal_contact_center',None,None) for item in alternatives]
    for tilt,yaw,flip,source in extended:
        variants += [(item,'relative',tilt,yaw,flip,source,None,0.,c['handle_insert_m'],
                      'nominal_contact_center',None,None) for item in alternatives]
    return variants


def solve_handle_contact_ik(candidate,start,c,contact_lift_m=0.,reference_pose=None):
    """Solve the pinch contact while leaving nonessential wrist angles free.

    ``solve_ik`` requires an exact six-dimensional flange pose.  For a thin,
    flexible strap only the distal-pad contact point and the jaw closing axis
    are measured constraints.  Optimising those constraints directly avoids
    turning local RGB-D normal noise into a false reachability failure.

    During lift, the closing and approach axes are softly kept near the
    already selected grasp pose.  Joint bounds retain 0.7 degrees of margin,
    and the result still passes the normal endpoint, collision and 0.5-degree
    path checks in :func:`plan_pick` before it can be executed.
    """
    contact=np.asarray(candidate['contact_surface_m'],float).copy()
    measured=np.asarray(candidate['T_base_contact'],float)
    seed=np.asarray(start,float)
    if (contact.shape!=(3,) or measured.shape!=(4,4) or seed.shape!=(6,)
            or not np.isfinite(contact).all() or not np.isfinite(measured).all()
            or not np.isfinite(seed).all() or not np.isfinite(contact_lift_m)
            or not 0<=contact_lift_m<=.060):
        raise RuntimeError('接触约束 IK 输入无效')
    contact[2]+=contact_lift_m
    reference=None if reference_pose is None else np.asarray(reference_pose,float)
    if reference is not None and (reference.shape!=(4,4) or not np.isfinite(reference).all()):
        raise RuntimeError('接触约束 IK 的参考姿态无效')
    closing=measured[:3,1] if reference is None else reference[:3,1]
    approach=None if reference is None else reference[:3,2]
    closing=closing/np.linalg.norm(closing)
    if approach is not None:approach=approach/np.linalg.norm(approach)

    # Keep a little more than the downstream hard 0.5-degree rejection
    # margin so numerical convergence cannot place a nominal target exactly
    # on that gate.
    raw_bounds=np.asarray(LIMITS_MDEG,float)/1000
    margin_deg=.7
    lower=raw_bounds[:,0]+margin_deg;upper=raw_bounds[:,1]-margin_deg
    lower[4]=max(lower[4],MIN_PLANNED_J5_DEG)
    upper[4]=min(upper[4],c.get('approach_j5_max_deg',MAX_PLANNED_J5_DEG))
    seed=np.clip(seed,lower+.001,upper-.001)
    tcp=np.asarray(c['tcp_m'],float)
    local_contact=tcp-np.array([0.,0.,float(c['handle_insert_m'])])

    def residual(q):
        pose=model_pose(q,guard.CAL['robot_model'])
        predicted=pose[:3,3]+pose[:3,:3]@local_contact
        values=list((predicted-contact)*1000.)
        values.extend(np.cross(pose[:3,1],closing)*5.)
        if approach is not None:values.extend(np.cross(pose[:3,2],approach))
        return np.asarray(values)

    fit=least_squares(residual,seed,bounds=(lower,upper),max_nfev=120)
    pose=model_pose(fit.x,guard.CAL['robot_model'])
    predicted=pose[:3,3]+pose[:3,:3]@local_contact
    position_error_mm=float(np.linalg.norm(predicted-contact)*1000.)
    closing_error_deg=float(np.degrees(np.arccos(np.clip(
        abs(pose[:3,1]@closing),-1.,1.))))
    approach_change_deg=(None if approach is None else float(np.degrees(np.arccos(
        np.clip(pose[:3,2]@approach,-1.,1.)))))
    if position_error_mm>.5:
        raise RuntimeError(f'接触约束 IK 位置误差 {position_error_mm:.2f} mm 超过 0.5 mm')
    if closing_error_deg>60.:
        raise RuntimeError(f'接触约束 IK 夹爪方向偏差 {closing_error_deg:.1f}° 超过 60°')
    if approach_change_deg is not None and approach_change_deg>15.:
        raise RuntimeError(f'抬升腕部方向变化 {approach_change_deg:.1f}° 超过 15°')
    report={'method':'contact_constrained_joint_optimization',
            'position_error_mm':position_error_mm,
            'closing_axis_error_deg':closing_error_deg,
            'approach_axis_change_deg':approach_change_deg,
            'joint_margin_deg':margin_deg,'optimizer_evaluations':int(fit.nfev),
            'contact_lift_m':float(contact_lift_m)}
    return fit.x,pose,report


def position_grasp_flange(contact_pose,tcp,pad_x_offset_m,insert_m):
    """Place the flange while retaining the measured point on a distal pad."""
    pose=np.asarray(contact_pose,float).copy();tcp=np.asarray(tcp,float)
    if (pose.shape!=(4,4) or tcp.shape!=(3,) or not np.isfinite(pose).all()
            or not np.isfinite(tcp).all() or not np.isfinite([pad_x_offset_m,insert_m]).all()):
        raise RuntimeError('无效的提手夹持平移参数')
    pose[:3,3]+=(pose[:3,0]*pad_x_offset_m+pose[:3,2]*insert_m
                 -pose[:3,:3]@tcp)
    return pose


def handle_approach_pose(candidate,tilt_deg,flip=False,yaw_offset_deg=0.):
    """Vary approach around the measured strap while preserving its point."""
    if not np.isfinite(tilt_deg) or abs(tilt_deg)>80:
        raise ValueError('提手接近倾角变化限于 ±80°')
    if not np.isfinite(yaw_offset_deg) or abs(yaw_offset_deg)>60:
        raise ValueError('提手平面内夹持偏转限于 ±60°')
    pose=np.array(candidate['T_base_contact'],float)
    pose[:3,:3]=(pose[:3,:3]
        @Rotation.from_euler('z',yaw_offset_deg,degrees=True).as_matrix()
        @Rotation.from_euler('y',tilt_deg,degrees=True).as_matrix())
    if flip:pose[:3,:2]*=-1
    return pose


def base_frame_approach_pose(candidate,rotation,flip=False):
    """Use a stable wrist direction while bounding disagreement with the strap.

    Low-resolution depth can change the fitted surface normal enough that the
    same relative tilt produces a completely different wrist pose on the next
    frame.  A fixed basket setup can reuse a base-frame direction, but only
    when its approach and closing axes still agree with this frame's measured
    strap within the same configured 80/60 degree search bounds.
    """
    measured=np.asarray(candidate['T_base_contact'],float)
    pose=measured.copy();pose[:3,:3]=np.asarray(rotation,float)
    if flip:pose[:3,:2]*=-1
    tilt=float(np.degrees(np.arccos(np.clip(pose[:3,2]@measured[:3,2],-1,1))))
    yaw=float(np.degrees(np.arccos(np.clip(abs(pose[:3,1]@measured[:3,1]),-1,1))))
    if tilt>80 or yaw>60:
        raise RuntimeError(f'基座系备用方向与本轮提手不一致（倾角 {tilt:.1f}°，偏转 {yaw:.1f}°）')
    return pose,tilt,yaw


def require_diagonal_handle_opening(candidate,closing_offset_deg,c):
    """Ensure a diagonal pinch still fits inside the verified open jaws."""
    width=candidate.get('visible_strap_width_m')
    if width is None:return None
    width=float(width)
    cosine=abs(float(np.cos(np.radians(closing_offset_deg))))
    projected=width/max(cosine,1e-6)
    usable=c['actual_max_opening_m']-c['opening_margin_m']
    if not np.isfinite(projected) or projected>usable:
        raise RuntimeError(f'斜向夹持投影带宽 {projected*1000:.1f} mm 超过可用开口 {usable*1000:.1f} mm')
    return projected


def planning_failure_summary(rejections,labels):
    """Report the deepest blocker instead of concatenating every rejection."""
    if not rejections:return '没有候选通过几何检查'
    ranks={'grasp_orientation':0,'grasp_position':1,'pregrasp_ik':2,'grasp_ik':3,
           'approach_joint_envelope':4,'start_opening':5,'approach_path':6,
           'insert_path':7,'grasp_opening':8,'lift_ik':9,'lift_path':10,
           'image_1_endpoint':11,'transfer_path':12,'image_2_path':13}
    deepest=max(rejections,key=lambda row:ranks.get(row['stage'],-1))['stage']
    rows=[row for row in rejections if row['stage']==deepest]
    counts={}
    for row in rows:counts[row['error']]=counts.get(row['error'],0)+1
    reason,count=max(counts.items(),key=lambda item:item[1])
    return f"最深可达{labels[deepest]}，主要阻塞：{reason}（{count} 个候选）"


def require_approach_joint_envelope(targets,c):
    values=np.asarray(targets,float)
    if values.shape!=(3,6) or not np.isfinite(values).all():
        raise ValueError('接近关节包络需要预抓取、夹持和抬升三个六轴目标')
    maximum=min(MAX_PLANNED_J5_DEG,float(c.get('approach_j5_max_deg',MAX_PLANNED_J5_DEG)))
    if np.min(values[:,4]) < MIN_PLANNED_J5_DEG-1e-9 or np.max(values[:,4]) > maximum+1e-9:
        raise RuntimeError(f'J5 超出抓袋规划范围 {MIN_PLANNED_J5_DEG:g}° 至 +{maximum:g}°')
    return maximum


def plan_transfer_path(scene,start,target,cancel=lambda:None,preferred_joint_sets=(),
                       max_detour_candidates=62,progress=None):
    """Check a direct carry path, then deterministic one-bend joint staging.

    A hanging handle can intersect the gripper palm while several wrist and
    shoulder joints are interpolated at once even though both endpoints are
    clear.  A staging waypoint changes a subset of joints first.  It is not a
    trusted fixed pose: the endpoint and both 0.5-degree path legs receive the
    same live bag/handle collision checks as the direct route.
    """
    start,target=np.asarray(start,float),np.asarray(target,float)
    try:
        scene.path(start,target,0.,cancel,attached=True,contact=True)
        return [],{'method':'direct','detour_candidates_tested':0}
    except (BagPlanningFailure,StopRequested):raise
    except RuntimeError as error:
        direct_error=str(error)

    # Prefer moving fewer joints before trying broader staged postures.  Every
    # candidate is a corner of the already validated start/target joint box,
    # so this search cannot invent a more extreme joint value.
    preferred=[]
    for joints in preferred_joint_sets:
        mask=sum(1<<(joint-1) for joint in joints)
        if mask not in preferred:preferred.append(mask)
    exhaustive=sorted(range(1,2**6-1),key=lambda value:(value.bit_count(),value))
    masks=(preferred+[mask for mask in exhaustive if mask not in preferred])[:max_detour_candidates]
    last_error=direct_error
    tested=0
    for mask in masks:
        cancel();waypoint=start.copy()
        for joint in range(6):
            if mask>>joint&1:waypoint[joint]=target[joint]
        check_targets(np.rint(waypoint*1000).astype(int).tolist())
        tested+=1
        if progress is not None:
            progress({'message':f'正在检查转运避让组合 {tested}/{len(masks)}',
                      'stage':'transfer_detour','detour_index':tested,
                      'detour_total':len(masks)})
        try:
            scene.check(waypoint,0.,attached=True,contact=True)
            scene.path(start,waypoint,0.,cancel,attached=True,contact=True)
            scene.path(waypoint,target,0.,cancel,attached=True,contact=True)
            return [waypoint.tolist()],{
                'method':'one_bend_joint_staging',
                'detour_candidates_tested':tested,
                'staged_joint_indices':[joint+1 for joint in range(6) if mask>>joint&1],
                'direct_error':direct_error}
        except (BagPlanningFailure,StopRequested):raise
        except RuntimeError as error:last_error=str(error)
    raise RuntimeError(f'直达及前 {tested} 个优先单避让点转运路径均未通过：'+last_error)


def plan_pick(q, g, c, cancel=lambda:None, timeout_s=30.,progress=None):
    require_planned_j5([q],'抓袋规划起点')
    budget_limit=300 if 'table_return' in c else 120
    if timeout_s is not None and (not np.isfinite(timeout_s) or not 1<=timeout_s<=budget_limit):
        raise ValueError(f'规划预算限于 1–{budget_limit} 秒')
    require_waypoints_clear(c)
    qplace,_=configured_waypoints(c)
    release_after_transfer=c.get('release_after_transfer',True)
    started=time.monotonic(); errors=[];rejections=[];candidate_index=0;stage='setup'
    if progress is None:progress=lambda update:None
    last_progress=[-float('inf')]
    labels={'grasp_orientation':'斜向夹持开口','grasp_position':'夹持垫接触位置',
            'pregrasp_ik':'预抓取IK','grasp_ik':'夹持位IK','lift_ik':'抬升IK',
            'approach_joint_envelope':'接近关节包络',
            'image_1_endpoint':'图一终点','start_opening':'起点张爪','grasp_opening':'夹持位开闭扫掠',
            'approach_path':'接近路径','insert_path':'进入提手路径','lift_path':'抬升路径',
            'transfer_path':'图一转运路径','image_2_path':'图二释放路径'}
    def check():
        cancel()
        elapsed=time.monotonic()-started
        if elapsed-last_progress[0]>=5.:
            progress({'message':f'规划 {elapsed:.1f}s：姿态 {candidate_index}/{len(variants)}，'
                      f'阶段 {labels.get(stage,stage)}','stage':stage,
                      'elapsed_s':elapsed,'variant_index':candidate_index,
                      'variant_total':len(variants),'force':True})
            last_progress[0]=elapsed
        if timeout_s is not None and elapsed>timeout_s:
            raise BagPlanningFailure('外卖袋规划超时，未发送运动',{
                'status':'planning_timeout','elapsed_s':elapsed,'planning_budget_s':timeout_s,
                'variant_index':candidate_index,'variant_total':len(variants),
                'current_stage':stage,'candidate_rejection_details':rejections,
                'motion_commanded':False})
    tcp=np.array(c['tcp_m'])
    bounds=np.array(LIMITS_MDEG)/1000
    alternatives=g.get('grasp_candidates') or [g]
    height_midpoint, upper, lower = group_candidates_by_handle_height(
        g, alternatives, lambda item: item['contact_surface_m'])
    variants = sorted(ordered_grasp_variants(upper + lower,c),
                      key=lambda variant: variant[0]['contact_surface_m'][2], reverse=True)
    progress({'message':(f'{len(alternatives)} 个识别点共 {len(variants)} 种姿态，'
                         '按提手接触高度从高到低规划'),
              'stage':'planning_start','force':True,'variant_total':len(variants)})
    for candidate_index,variant in enumerate(variants,1):
        (candidate,orientation_kind,tilt,yaw,flip,orientation_source,base_rotation,
         pad_x_offset,insert_m,position_source,contact_seed_index,contact_seed)=variant
        progress({'message':f'抓取路径规划进度 {candidate_index}/{len(variants)}',
                  'stage':'grasp_variant','variant_index':candidate_index,
                  'variant_total':len(variants)})
        check();stage='grasp_orientation'
        try:
            contact_ik_report=None;lift_contact_ik_reports=[]
            if orientation_kind=='contact_ik':
                stage='grasp_ik'
                seed=q if contact_seed is None else contact_seed
                qgrasp,grasp,contact_ik_report=solve_handle_contact_ik(candidate,seed,c)
                contact_ik_report['seed_source']=('observation_joint' if contact_seed is None
                                                  else 'configured_fallback')
                contact_ik_report['seed_index']=contact_seed_index
                measured=np.asarray(candidate['T_base_contact'],float)
                tilt=float(np.degrees(np.arccos(np.clip(
                    grasp[:3,2]@measured[:3,2],-1.,1.))))
                yaw=contact_ik_report['closing_axis_error_deg']
            elif orientation_kind=='base_frame':
                grasp,tilt,yaw=base_frame_approach_pose(candidate,base_rotation,flip)
            else:grasp=handle_approach_pose(candidate,tilt,flip,yaw)
            stage='grasp_orientation'
            projected_width=require_diagonal_handle_opening(candidate,yaw,c)
            stage='grasp_position'
            if orientation_kind!='contact_ik':
                grasp=position_grasp_flange(grasp,tcp,pad_x_offset,insert_m)
            require_detected_contact_on_pad(candidate,grasp)
            stage='pregrasp_ik'
            pre=grasp.copy();pre[:3,3]-=.06*pre[:3,2]
            # Stay on the grasp solution's IK branch.  Starting this solve
            # again at the distant observation pose can falsely reject a
            # perfectly reachable straight 60 mm approach.
            qpre=solve_ik(pre,qgrasp if orientation_kind=='contact_ik' else q,guard.CAL);check()
            stage='grasp_ik'
            if orientation_kind!='contact_ik':qgrasp=solve_ik(grasp,qpre,guard.CAL)
            check()
            # A smaller visual landmark limits close-view perspective change;
            # the final lift is verified against that already-associated frame.
            lift_heights=[]
            if (c.get('visual_lift_verification',True)
                    and c.get('lift_verification_stage_m') is not None):
                lift_heights.append(c['lift_verification_stage_m'])
            lift_heights.append(c['lift_m'])
            lift_heights=list(dict.fromkeys(lift_heights));poses=[];previous_lift=qgrasp
            previous_lift_pose=grasp
            stage='lift_ik'
            for height in lift_heights:
                if orientation_kind=='contact_ik':
                    previous_lift,previous_lift_pose,lift_report=solve_handle_contact_ik(
                        candidate,previous_lift,c,height,previous_lift_pose)
                    lift_contact_ik_reports.append(lift_report)
                else:
                    lift=grasp.copy();lift[2,3]+=height
                    previous_lift=solve_ik(lift,previous_lift,guard.CAL)
                poses.append(previous_lift);check()
            qlift=poses[-1]
            stage='approach_joint_envelope'
            j5_max=require_approach_joint_envelope([qpre,qgrasp,qlift],c)
            for target in [qpre,qgrasp,qlift]:
                if np.any(target<bounds[:,0]+.5) or np.any(target>bounds[:,1]-.5):
                    raise RuntimeError('自动抓取目标距离关节限位不足 0.5°')
            # Fixed transfer targets remain strict controller commands.  Their
            # configured J1 may include a calibrated inward boundary margin.
            gtrial={**g,**candidate,'grasp_j1_deg':float(qgrasp[0])}
            scene=BagScene(gtrial,c,grasp)
            # Approach/closure retain the selected pad-only contact area.
            # Once held, the soft strap may bend against the fingers while
            # the wrist turns; all other contacts remain checked.
            carry=scene.swept(release_sliding_contact=True)
            for opening in np.linspace(0,c['actual_max_opening_m'],15):
                check();stage='start_opening';scene.check(q,opening)
                stage='grasp_opening';scene.check(qgrasp,opening,contact=True)
            stage='approach_path';scene.path(q,qpre,c['actual_max_opening_m'],check)
            stage='insert_path';scene.path(qpre,qgrasp,c['actual_max_opening_m'],check,contact=True)
            last=qgrasp
            for target in poses:
                stage='lift_path';carry.path(last,target,0.,check,attached=True,contact=True)
                last=target
            # The user specifies the post-lift destinations; they do not
            # participate in choosing a valid pickup/lift candidate.
            transfer_waypoints=[]
            transfer_search={'method':'user_fixed_endpoints','geometry_checked':False,
                             'detour_candidates_tested':0}
            release={'target_deg':configured_waypoints(c)[1].tolist(),
                     'source':'user_fixed_joint_deg','path_planned':False,
                     'geometry_checked':False,'release_order':['image_1','image_2','open']}
            g.update(candidate);g['grasp_j1_deg']=gtrial['grasp_j1_deg']
            result={'status':'planned','pregrasp_deg':qpre.tolist(),'grasp_deg':qgrasp.tolist(),
                    'lift_deg':[p.tolist() for p in poses],'place_deg':qplace.tolist(),
                    'transfer_waypoints_deg':transfer_waypoints,
                    'transfer_path_search':transfer_search,
                    'T_base_grasp_flange':grasp.tolist(),'planning_seconds':time.monotonic()-started,
                    'j1_delta_deg':float(qplace[0]-qgrasp[0]),'lift_m':c['lift_m'],
                    'transfer_source':'user_image_1','motion':'smooth','grasp_approach_tilt_deg':tilt,
                    'grasp_yaw_offset_deg':yaw,
                    'grasp_orientation_source':orientation_source,
                    'grasp_position_source':position_source,
                    'grasp_pad_x_offset_m':pad_x_offset,
                    'handle_insert_m':insert_m,
                    'contact_constrained_ik':contact_ik_report,
                    'lift_contact_constrained_ik':lift_contact_ik_reports,
                    'detected_grasp_candidate_count':len(alternatives),
                    'planning_grasp_candidate_count':len(alternatives),
                    'planning_variant_count':len(variants),
                    'planning_budget_s':timeout_s,
                    'experimental_handle_base_contact':c.get('experimental_handle_base_contact',False),
                    'soft_contact_evidence':scene.soft_contact_evidence,
                    'planning_candidate_policy':'height_descending',
                    'handle_height_midpoint_m':height_midpoint,
                    'grasp_contact_half': (None if height_midpoint is None else
                                           'upper' if candidate['contact_surface_m'][2] >= height_midpoint else 'lower'),
                    'grasp_contact_height_m':float(candidate['contact_surface_m'][2]),
                    'rigid_collision_path_step_deg':.5,
                    'soft_collision_path_step_deg':c.get('soft_collision_path_step_deg',.5),
                    'grasp_projected_width_m':projected_width,
                    'approach_j5_max_deg':j5_max,
                    'planning_scope':['approach','closure','lift'],
                    'post_lift_path_planned':False,'post_lift_geometry_checked':False,
                    'bag_transfer_model':{'scope':'lift_only','type':'gravity_suspended_flexible_handle',
                        'horizontal_settle_deg':c['hang_settle_deg'],
                        'swing_margin_m':c['swing_margin_m']},
                    'arrival_landmarks':['pregrasp','grasp','lift']
                        +(['transfer_clearance'] if transfer_waypoints else [])+['target']
                        +(release.get('landmarks',['image_2']) if release is not None else []),
                    'release_after_transfer':release_after_transfer,
                    'source':'bag_pick adapted from bottle flow with RGB-D handle geometry',
                    'rejected_candidates':errors,'candidate_rejection_details':rejections,'executable':False,
                    'requires_live_target_recheck':c.get('recheck_target_before_grasp',False),
                    'requires_visual_lift_before_transfer':c.get('visual_lift_verification',True)}
            if release is not None:result['release_tilt']=release
            return result
        except (BagPlanningFailure,StopRequested):raise
        except RuntimeError as e:
            errors.append(f"像素 {candidate['pixel']} / 倾角 {tilt} / 偏转 {yaw} / 翻转 {flip} / "
                          f"夹持垫X偏移 {pad_x_offset*1000:g} mm / 插入 {insert_m*1000:g} mm："
                          f"{labels[stage]}：{e}")
            rejections.append({'pixel':candidate['pixel'],'approach_tilt_deg':tilt,'yaw_offset_deg':yaw,
                               'flip':flip,'orientation_source':orientation_source,
                               'grasp_position_source':position_source,
                               'grasp_pad_x_offset_m':pad_x_offset,'handle_insert_m':insert_m,
                               'contact_ik_seed_index':contact_seed_index,
                               'stage':stage,'error':str(e),
                               'collision_joint_deg':getattr(e,'collision_joint_deg',None),
                               'path_fraction':getattr(e,'path_fraction',None)})
    summary=planning_failure_summary(rejections,labels)
    raise BagPlanningFailure(f'提手接近、夹持和抬升路径未通过：已检查 {len(variants)} 个姿态组合；{summary}；详见 planning_failure.json',
        {'status':'no_feasible_path','candidate_count':len(variants),
         'detected_grasp_candidate_count':len(alternatives),
         'planning_grasp_candidate_count':len(alternatives),
         'candidate_rejections':errors,'candidate_rejection_details':rejections,'elapsed_s':time.monotonic()-started,
         'motion_commanded':False})


from piper_gripper.bag import contact_evidence


class BagController(Controller):
    max_speed_percent=18
    def __init__(self,*args,config,**kw):
        if kw.get('motion','smooth')!='smooth':
            raise ValueError('gbag 仅允许连续运动；只在阶段目标点确认到位')
        kw['motion']='smooth'
        super().__init__(*args,**kw);self.config=config;self.require_open=False
        self.smooth_motion_transitions=config.get('smooth_motion_transitions',False)
    def check_feedback_targets(self,joints_mdeg):
        # PiPER encoders can dither by a few tenths of a degree while resting at the
        # exact J2/J3 zero boundaries. This applies only to measured feedback;
        # every commanded target still passes strict check_targets().
        from gbag_motion import check_boundary_feedback
        state=getattr(self,'last_feedback_state',{'joints_mdeg':joints_mdeg})
        return common.check_live_boundary_feedback(self,{**state,'joints_mdeg':joints_mdeg})
    def capture(self):
        """Wait for fresh CAN and restart acquisition after a stale sample."""
        for attempt in range(3):
            self.require_fresh_feedback_after_pause()
            try:
                return super().capture()
            except ValueError as error:
                if str(error)!='反馈未更新或已过期，请检查 CAN' or attempt==2:
                    raise
                # Restart the entire stationary image/joint window so stale
                # feedback can never contribute to an accepted observation.
                self.event('capture_feedback_retry',
                           '采图期间 CAN 反馈暂时过期，原地等待新鲜反馈后重新采图',
                           attempt=attempt+1,maximum_attempts=3,
                           maximum_feedback_age_s=.3,motion_commanded=False)
    def go(self,target,holding=None,*,retry_stopped_short=True):
        from gbag_motion import stream_to_landmark
        require_planned_j5([target],'抓袋运动目标')
        previous=self.active_segment
        try:
            # Vision, IK and collision search can run longer than the 300 ms
            # feedback-health window. PiPER's first SDK getter afterwards may
            # still expose the last cached frames, so resynchronise at the one
            # common motion gateway before calculating or sending a trajectory.
            # This retries stale cache only; controller/drive faults still fail.
            self.require_fresh_feedback_after_pause(holding=holding)
            # Fixed post-lift landmarks use one endpoint command and its
            # arrival checks; approach/lift retain the existing stream.
            if not retry_stopped_short:
                return super().go(target,holding=holding,retry_stopped_short=False)
            # Streaming uses only strictly in-range commands, but an encoder
            # resting at a nominal boundary can report a few mdeg outside it.
            # Defer the hard feedback limit check just as Controller's endpoint
            # move does; gbag_motion applies a separate 300 mdeg feedback bound.
            self.endpoint_motion_active=True
            stream_to_landmark(self,target,holding,
                               tracking_pause_deg=self.config.get('tracking_pause_deg',2.),
                               tracking_resume_deg=self.config.get('tracking_resume_deg',1.))
            self.endpoint_motion_active=False
            # The stream has no intermediate arrival/stability test. Retain
            # the existing fresh ten-sample check only at this final landmark.
            return super().go(target,holding=holding,
                              retry_stopped_short=retry_stopped_short)
        finally:
            self.endpoint_motion_active=False
            self.active_segment=previous

    def require_fresh_feedback_after_pause(self,holding=None,timeout_s=1.2):
        """Wait for genuinely fresh CAN data after CPU-heavy vision/geometry.

        PiPER's SDK can expose its last cached messages on the first getter
        call after several seconds without polling.  Keep the 300 ms health
        gate unchanged: retry only that precise stale-cache result and never
        send a motion command until a normal ``state`` call passes.
        """
        if not np.isfinite(timeout_s) or not .3<=timeout_s<=2.:
            raise ValueError('CAN 反馈重同步时限必须在 0.3–2.0 秒内')
        started=time.monotonic();attempts=0;last_error=None
        while True:
            self.cancel_check();attempts+=1
            try:
                state=self.state(holding=holding)
                write_json(self.run/'can_feedback_refresh.json',{
                    'status':'fresh','elapsed_s':time.monotonic()-started,
                    'attempts':attempts,'timestamps':state['timestamps'],
                    'maximum_feedback_age_s':.3,'motion_commanded':False})
                return state
            except ValueError as error:
                if str(error)!='反馈未更新或已过期，请检查 CAN':raise
                last_error=error
            if time.monotonic()-started>=timeout_s:
                report={'status':'timeout','elapsed_s':time.monotonic()-started,
                        'attempts':attempts,'maximum_feedback_age_s':.3,
                        'last_error':str(last_error),'motion_commanded':False}
                write_json(self.run/'can_feedback_refresh.json',report)
                raise RuntimeError(f'视觉/几何计算后未在 {timeout_s:g} 秒内收到新的 CAN 反馈，未发送运动') from last_error
            self.wait(.02)
    def state(self,open_required=False,holding=None):
        direct=self.config.get('close_mode')=='direct'
        needs_open=open_required or self.require_open
        # A compressed soft strap can continue inward under a fixed close
        # command. Encoder shrinkage alone is not slip evidence; direct mode
        # does not apply the rigid bottle width rule; optional visual lift
        # verification is controlled separately by configuration.
        # gbag validates its calibrated open range below. The shared bottle
        # gate requires >=84 mm on every individual sample, while this gripper
        # was physically fully open at 83.7 mm during the recorded 20% move.
        state=super().state(False,None if direct else holding)
        validate_motion(self, needs_open, holding)
        return state


from piper_gripper.bag import close_handle_direct


from piper_gripper.bag import close_handle


def lift_verdict(g,points,displacement,c):
    normal=np.array(g['table']['normal']);offset=g['table']['offset']
    bottom=float(np.percentile(points@normal+offset,2))
    rise=bottom-g['body_bottom_height_m'];d=np.asarray(displacement)
    center=np.median(points,axis=0);expected=np.array(g['body_center_m'])+d
    if np.linalg.norm(center[:2]-expected[:2])>.025:raise RuntimeError('抬升后袋体位置不符合本次目标随动')
    if rise<max(.003,float(d[2])-.015) or rise>float(d[2])+.015:
        raise RuntimeError('未检测到袋体随动抬升，可能空夹或提手松脱')
    if rise<c['maximum_sag_m']+.010:raise RuntimeError('袋底净空不足，不能转角')
    return {'status':'bag_lift_observed','bottom_height_m':bottom,'bag_rise_m':rise,
            'flange_displacement_m':d.tolist(),'both_handles_verified':False}


def matched_body_lift(reference,fresh,reference_mask,fresh_mask,g,expected):
    """Match the same printed bag surface across views in calibrated base XYZ."""
    sift=cv2.SIFT_create(nfeatures=1200)
    ka,da=sift.detectAndCompute(cv2.cvtColor(reference['color'],cv2.COLOR_BGR2GRAY),reference_mask.astype(np.uint8)*255)
    kb,db=sift.detectAndCompute(cv2.cvtColor(fresh['color'],cv2.COLOR_BGR2GRAY),fresh_mask.astype(np.uint8)*255)
    if da is None or db is None:raise RuntimeError('袋身纹理不足，不能验证真实随动')
    matches=[pair[0] for pair in cv2.BFMatcher().knnMatch(da,db,k=2)
             if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
    if len(matches)<12:raise RuntimeError('袋身跨视角匹配不足 12 点，未允许转角')
    a=np.float32([ka[m.queryIdx].pt for m in matches]);b=np.float32([kb[m.trainIdx].pt for m in matches])
    _,inlier=cv2.findHomography(a,b,cv2.RANSAC,3.)
    if inlier is None:raise RuntimeError('袋身匹配几何不一致')
    def base_points(frame,pixels):
        xy=np.rint(pixels).astype(int)
        depth=frame['depth'][xy[:,1],xy[:,0]]
        rays=cv2.undistortPoints(pixels.reshape(-1,1,2),frame['camera_matrix'],frame['distortion']).reshape(-1,2)
        T=guard.camera(frame['joint_deg'])
        xyz=np.c_[rays,np.ones(len(rays))]*depth[:,None]
        return xyz@T[:3,:3].T+T[:3,3],np.isfinite(depth)&(depth>.05)&(depth<1.2)
    pa,va=base_points(reference,a);pb,vb=base_points(fresh,b)
    lo=np.array(g['body_lower_m']);hi=np.array(g['body_upper_m'])
    # At the close grasp pose the camera mainly sees the bag mouth and handle,
    # not the lower body used for the transfer collision envelope.  Both were
    # explicitly associated with this bag in the initial complete view, so use
    # their union while continuing to reject unrelated scene features.
    handles=np.asarray(g.get('handle_points_m',[]),float)
    if handles.ndim==2 and handles.shape[1:]==(3,) and len(handles):
        lo=np.minimum(lo,handles.min(axis=0))-.015
        hi=np.maximum(hi,handles.max(axis=0))+.015
    good=inlier.ravel().astype(bool)&va&vb&np.all((pa>=lo)&(pa<=hi),axis=1)
    if good.sum()<12 or np.min(np.ptp(a[good],axis=0))<20:
        raise RuntimeError('袋身有效三维匹配不足或过于集中')
    delta=pb[good]-pa[good];residual=np.linalg.norm(delta-np.asarray(expected),axis=1)
    if np.median(residual)>.008 or np.percentile(residual,90)>.015:
        raise RuntimeError('相同袋身特征未随夹爪抬升，未允许转角')
    return {'matched_points':int(good.sum()),'median_displacement_m':np.median(delta,axis=0).tolist(),
            'median_error_m':float(np.median(residual)),'p90_error_m':float(np.percentile(residual,90))}


def lift_motion_verdict(match,displacement,g,c):
    """Verify a cropped bag from calibrated same-surface 3-D motion.

    This is used only when the close eye-in-hand view cannot show the complete
    bottom.  The matched paper surface must follow the measured flange lift;
    an empty pinch leaves the bag in world coordinates and fails this test.
    """
    expected=np.asarray(displacement,float);observed=np.asarray(match['median_displacement_m'],float)
    normal=np.asarray(g['table']['normal'],float);normal/=np.linalg.norm(normal)
    commanded=float(expected@normal);rise=float(observed@normal)
    if commanded<.003:
        raise RuntimeError('末端没有形成有效离桌抬升，未允许转运')
    if rise<max(.003,commanded-.010) or rise>commanded+.010:
        raise RuntimeError('同一袋身未随夹爪完成预期抬升，未允许转运')
    predicted_clearance=rise-c['maximum_sag_m']
    if predicted_clearance<.003:
        raise RuntimeError('扣除袋体最大下垂后净空不足 3 mm，未允许转运')
    return {'status':'bag_lift_observed','bag_rise_m':rise,
            'flange_displacement_m':expected.tolist(),
            'predicted_min_clearance_m':predicted_clearance,
            'clearance_policy':'同一袋身三维随动量减去配置的最大下垂量',
            'verification_mode':'cropped close-view same-surface RGB-D motion',
            'both_handles_verified':False}


def lift_body_mask(network,frame=None,g=None,expected_shift=None):
    with np.load(network['masks_path'],allow_pickle=False) as z:
        bag=select_lift_bag(network['objects'],z,frame,g,expected_shift)
        mask=z[bag['mask_key']].astype(bool)
        for part in bag['parts']:
            mask &= ~cv2.dilate(z[part['mask_key']].astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    return bag,mask


def lift_body_candidates(network):
    """Return independent cropped-bag masks for same-surface lift proof."""
    rows=[]
    with np.load(network['masks_path'],allow_pickle=False) as z:
        for bag in network['objects']:
            if bag['category']!='takeout_bag' or bag.get('mask_score',0)<.7:continue
            mask=z[bag['mask_key']].astype(bool).copy()
            for part in bag.get('parts',[]):
                mask &= ~cv2.dilate(z[part['mask_key']].astype(np.uint8),
                                    np.ones((5,5),np.uint8)).astype(bool)
            rows.append((bag,mask))
    return rows


def verify_lift_candidates(network,frame,reference,reference_mask,g,c,displacement,
                           reference_complete=True):
    """Require exactly one SAM candidate to prove calibrated same-bag motion."""
    passed=[];rejected=[]
    for bag,mask in lift_body_candidates(network):
        diagnostic={'bag_id':bag.get('id'),'frame_complete':bool(bag.get('frame_complete',True))}
        stage='depth'
        try:
            points,_,fraction=masked_cloud(frame,mask,guard.camera(frame['joint_deg']))
            minimum=c.get('lift_depth_valid_fraction',.65)
            diagnostic.update(depth_valid_fraction=float(fraction),
                              minimum_depth_valid_fraction=float(minimum),
                              depth_points=int(len(points)))
            if fraction<minimum or len(points)<100:
                raise RuntimeError('抬升后袋体深度不足')
            points,_=coherent_body(points)
            diagnostic['coherent_points']=int(len(points));stage='same_body_motion'
            match=matched_body_lift(reference,frame,reference_mask,mask,g,displacement)
            diagnostic['same_body_features']=match;stage='lift_verdict'
            if reference_complete and bag.get('frame_complete',True):
                evidence=lift_verdict(g,points,displacement,c)
                evidence['verification_mode']='complete-bag bottom and same-surface RGB-D motion'
            else:
                evidence=lift_motion_verdict(match,displacement,g,c)
            evidence.update(same_body_features=match,
                reference_frame_complete=bool(reference_complete),
                lifted_frame_complete=bool(bag.get('frame_complete',True)),
                lift_association=bag.get('lift_association'),
                depth_valid_fraction=fraction,
                minimum_depth_valid_fraction=minimum,
                selected_bag_id=bag.get('id'))
            passed.append((bag,mask,evidence))
        except RuntimeError as error:
            diagnostic.update(rejected_stage=stage,error=str(error))
            rejected.append(diagnostic)
    if len(passed)!=1:
        error=RuntimeError(f'抬升复核没有唯一同袋随动候选（{len(passed)} 个通过，'
                           f'{len(rejected)} 个淘汰），未允许转运')
        error.vision_evidence={'stage':'lift_candidate_verification',
            'flange_displacement_m':np.asarray(displacement,float).tolist(),
            'candidate_selection':{'policy':'unique calibrated same-surface motion',
                'passed_bag_ids':[item[0].get('id') for item in passed],
                'rejected':rejected}}
        raise error
    bag,mask,evidence=passed[0]
    evidence['candidate_selection']={'policy':'unique calibrated same-surface motion',
        'passed_bag_ids':[bag.get('id')],'rejected':rejected}
    return bag,mask,evidence


def verify_incremental_lift_candidates(network,fresh,reference,reference_mask,g,c,
                                       displacement,initial_evidence):
    """Chain a verified first lift with a smaller second-lift RGB-D motion."""
    passed=[];rejected=[]
    normal=np.asarray(g['table']['normal'],float);normal/=np.linalg.norm(normal)
    commanded=float(np.asarray(displacement,float)@normal)
    for bag,mask in lift_body_candidates(network):
        row={'bag_id':bag.get('id'),'frame_complete':bool(bag.get('frame_complete',True))}
        stage='depth'
        try:
            points,_,fraction=masked_cloud(fresh,mask,guard.camera(fresh['joint_deg']))
            minimum=c.get('lift_depth_valid_fraction',.65)
            row.update(depth_valid_fraction=float(fraction),
                minimum_depth_valid_fraction=float(minimum),depth_points=int(len(points)))
            if fraction<minimum or len(points)<100:raise RuntimeError('额外抬升后袋体深度不足')
            points,_=coherent_body(points);row['coherent_points']=int(len(points))
            stage='same_body_motion'
            match=matched_body_lift(reference,fresh,reference_mask,mask,g,displacement)
            row['same_body_features']=match;stage='incremental_lift_verdict'
            observed=np.asarray(match['median_displacement_m'],float);rise=float(observed@normal)
            if commanded<.003:raise RuntimeError('额外抬升没有形成有效离桌位移')
            if rise<max(.003,commanded-.010) or rise>commanded+.010:
                raise RuntimeError('同一袋身未随夹爪完成额外抬升')
            cumulative=float(initial_evidence['bag_rise_m'])+rise
            clearance=cumulative-c['maximum_sag_m']
            if clearance<.003:raise RuntimeError('额外抬升后累计净空仍不足 3 mm')
            evidence={'status':'bag_lift_observed','bag_rise_m':cumulative,
                'incremental_bag_rise_m':rise,
                'initial_bag_rise_m':float(initial_evidence['bag_rise_m']),
                'predicted_min_clearance_m':clearance,
                'flange_displacement_m':np.asarray(displacement,float).tolist(),
                'same_body_features':match,
                'verification_mode':'chained cropped-view same-surface RGB-D motion',
                'both_handles_verified':False,'depth_valid_fraction':fraction,
                'minimum_depth_valid_fraction':minimum,'selected_bag_id':bag.get('id')}
            passed.append((bag,mask,evidence))
        except RuntimeError as error:
            row.update(rejected_stage=stage,error=str(error));rejected.append(row)
    if len(passed)!=1:
        error=RuntimeError(f'额外抬升复核没有唯一同袋随动候选（{len(passed)} 个通过，'
                           f'{len(rejected)} 个淘汰），未允许转运')
        error.vision_evidence={'stage':'incremental_lift_candidate_verification',
            'flange_displacement_m':np.asarray(displacement,float).tolist(),
            'candidate_selection':{'policy':'unique chained calibrated same-surface motion',
                'passed_bag_ids':[item[0].get('id') for item in passed],
                'rejected':rejected}}
        raise error
    bag,mask,evidence=passed[0]
    evidence['candidate_selection']={'policy':'unique chained calibrated same-surface motion',
        'passed_bag_ids':[bag.get('id')],'rejected':rejected}
    return bag,mask,evidence


def recover_insufficient_clearance(error,g,c,displacement):
    """Keep proven same-bag motion while requiring another checked lift stage."""
    details=getattr(error,'vision_evidence',{})
    rejected=details.get('candidate_selection',{}).get('rejected',[])
    recoverable=(len(rejected)==1 and rejected[0].get('rejected_stage')=='lift_verdict'
        and rejected[0].get('error')=='扣除袋体最大下垂后净空不足 3 mm，未允许转运'
        and 'same_body_features' in rejected[0])
    if not recoverable:raise error
    match=rejected[0]['same_body_features'];observed=np.asarray(match['median_displacement_m'],float)
    normal=np.asarray(g['table']['normal'],float);normal/=np.linalg.norm(normal)
    rise=float(observed@normal)
    return {'status':'same_bag_lift_clearance_insufficient','bag_rise_m':rise,
        'predicted_min_clearance_m':rise-c['maximum_sag_m'],
        'flange_displacement_m':np.asarray(displacement,float).tolist(),
        'same_body_features':match,'candidate_selection':details['candidate_selection'],
        'additional_lift_required':True,'required_predicted_clearance_m':.003,
        'verification_mode':'cropped close-view same-surface RGB-D motion'}


def capture_lift_reference(arm,client,g,c,width):
    """Freeze the close-pose bag immediately before any lift motion."""
    frame,q=arm.capture();save_frame(arm.run,'before_lift',frame)
    def monitor():arm.state(holding=width)
    network=client.analyze(arm.run/'before_lift.npz',arm.run/'before_lift_network',monitor)
    bag,mask=lift_body_mask(network,frame,g,np.zeros(3))
    points,_,fraction=masked_cloud(frame,mask,guard.camera(q))
    minimum=c.get('lift_depth_valid_fraction',.65)
    if fraction<minimum or len(points)<100:
        raise RuntimeError('抬升前近景袋体深度不足，未开始抬升')
    write_json(arm.run/'before_lift_reference.json',{
        'joint_deg':np.asarray(q).tolist(),'bag_id':bag['id'],
        'frame_complete':bag.get('frame_complete',True),'mask_score':bag['mask_score'],
        'depth_valid_fraction':fraction,'minimum_depth_valid_fraction':minimum,
        'lift_association':bag.get('lift_association'),'points':len(points)})
    return frame,mask,np.asarray(q,float),bag.get('frame_complete',True)


def verify_lift(arm,client,g,c,start,reference,reference_mask,width,reference_complete=True):
    frame,q=arm.capture();save_frame(arm.run,'lifted',frame)
    displacement=model_pose(q,guard.CAL['robot_model'])[:3,3]-start[:3,3]
    def monitor():arm.state(holding=width)
    network=client.analyze(arm.run/'lifted.npz',arm.run/'lift_network',monitor)
    try:
        bag,mask,evidence=verify_lift_candidates(network,frame,reference,reference_mask,
            g,c,displacement,reference_complete)
    except RuntimeError as error:
        if hasattr(error,'vision_evidence'):
            write_json(arm.run/'lift_check_failure.json',error.vision_evidence)
        raise
    write_json(arm.run/'lift_check.json',evidence)
    return evidence


def move_checked(arm,scene,target,opening,holding=None,attached=False,contact=False):
    current=np.array(arm.state(holding=holding)['joints_mdeg'])/1000
    scene.path(current,target,opening,arm.cancel_check,attached=attached,contact=contact)
    previous=arm.pose_guard
    check=common.live_geometry_guard(arm,'geometry_bag_motion',
        lambda q:scene.check(q,opening,attached=attached,contact=contact))
    arm.pose_guard=check
    try:
        arm.go(np.array(target),holding=holding)
        common.finish_geometry_confirmation(arm,'geometry_bag_motion',check,holding)
    finally:arm.pose_guard=previous


def check_depth_support_unchanged(reference,fresh,mask,minimum_points=30,
                                  minimum_valid_fraction=.8):
    """Verify a textureless local target patch from frozen RGB-D support.

    Whole-bag optical flow already proves lateral image stability.  Requiring
    another eight corners inside a small, plain paper-handle patch is therefore
    redundant; retain the independent local depth check so a shifted/deformed
    handle still cannot authorize an approach merely because the body is still.
    """
    mask=np.asarray(mask,bool)
    if mask.shape!=reference['depth'].shape or mask.shape!=fresh['depth'].shape:
        raise RuntimeError('目标掩膜与新图像不匹配')
    count=int(mask.sum())
    a,b=np.asarray(reference['depth'],float),np.asarray(fresh['depth'],float)
    valid=mask&np.isfinite(a)&np.isfinite(b)&(a>.05)&(b>.05)&(a<1.2)&(b<1.2)
    valid_count=int(valid.sum())
    valid_fraction=valid_count/max(1,count)
    if valid_count<minimum_points or valid_fraction<minimum_valid_fraction:
        error=RuntimeError('目标的新深度不足，请重新识别')
        error.depth_evidence={
            'reference_points':count,'fresh_valid_depth_points':valid_count,
            'fresh_valid_depth_fraction':valid_fraction,
            'minimum_depth_points':minimum_points,
            'minimum_depth_valid_fraction':minimum_valid_fraction}
        raise error
    difference=abs(a[valid]-b[valid])*1000
    median=float(np.median(difference));p90=float(np.percentile(difference,90))
    if median>3 or p90>8:
        raise RuntimeError('识别后目标深度变化，请重新识别')
    return {'valid_depth_points':valid_count,'valid_depth_fraction':valid_fraction,
            'median_depth_change_mm':median,'p90_depth_change_mm':p90,
            'texture_required':False,
            'verification_mode':'local reference-support depth; whole-body RGB-D motion already checked'}


def recheck_bag_target(reference,fresh,bagmask,g):
    """Track frozen, spatially spread reference support, not noisy bag pixels.

    SAM can include the foreground fingers. Use the measured body envelope to
    exclude those pixels, and verify the selected strap separately. Select all
    support from the reference alone; a changed fresh depth cannot remove a
    disagreeing point from the test.  The spatially broad body retains the full
    RGB-D/optical-flow check.  The small plain-paper handle uses local depth
    consistency, avoiding a duplicate hard requirement for eight texture corners.
    """
    if 'depth_consensus_m' not in reference or 'depth_consensus_m' not in fresh:
        raise RuntimeError('缺少多帧稳定深度，需重新采图核对袋子')
    a={**reference,'depth':reference['depth_consensus_m']}
    b={**fresh,'depth':fresh['depth_consensus_m']}
    T=guard.camera(reference['joint_deg'])
    points,uv,_=masked_cloud(a,bagmask,T);uv=uv.astype(int)
    lo,hi=np.array(g['body_lower_m']),np.array(g['body_upper_m'])
    body=np.all((points>=lo)&(points<=hi),axis=1)
    raw,rawuv,_=masked_cloud(reference,bagmask,T)
    rawbody=np.all((raw>=lo)&(raw<=hi),axis=1)
    if body.sum()<100 or rawbody.sum()<100:
        raise RuntimeError('袋身稳定参考深度不足，需重新识别')
    span=np.ptp(uv[body],axis=0)
    if np.any(span<40) or np.any(span<.5*np.ptp(rawuv[rawbody],axis=0)):
        raise RuntimeError('袋身稳定参考点覆盖不足，需重新识别')
    strap=np.linalg.norm(points-np.array(g['contact_surface_m']),axis=1)<.03
    if strap.sum()<30:raise RuntimeError('选中提手稳定参考深度不足，需重新识别')
    bodymask=np.zeros_like(bagmask,dtype=bool)
    bodymask[uv[body,1],uv[body,0]]=True
    handlemask=np.zeros_like(bagmask,dtype=bool)
    handlemask[uv[strap,1],uv[strap,0]]=True
    try:
        body_evidence=check_target_unchanged(a,b,bodymask)
    except RuntimeError as error:
        error.target_recheck_stage='body'
        raise
    try:
        handle_evidence=check_depth_support_unchanged(a,b,handlemask)
    except RuntimeError as error:
        error.target_recheck_stage='selected_handle'
        raise
    evidence={'body':{**body_evidence,'reference_points':int(bodymask.sum())},
              'selected_handle':{**handle_evidence,
                                 'reference_points':int(handlemask.sum())}}
    evidence['policy']=('reference-only consensus support; whole body RGB-D motion plus '
                        'texture-independent selected-handle depth')
    return evidence


def capture_target_recheck(arm,reference,bagmask,g,c):
    """Reacquire only transiently missing depth before any actuator command.

    Thin kraft-paper handles can intermittently return no depth even when the
    RGB image and every valid depth sample show that the target is stationary.
    Keep the original 80% local-support gate and acquire another independent
    five-frame consensus instead of weakening it.  Any evidence of motion,
    changed geometry, changed joints, or another fault remains an immediate
    stop.
    """
    maximum=c.get('target_recheck_capture_attempts',3)
    attempts=[]
    for attempt in range(1,maximum+1):
        arm.cancel_check()
        fresh,q=arm.capture()
        # Preserve every acquisition for diagnosis.  The canonical artifact
        # always points at the most recent attempt, including the passing one.
        save_frame(arm.run,f'target_recheck_attempt_{attempt}',fresh)
        save_frame(arm.run,'target_recheck',fresh)
        joint_delta=float(np.max(abs(q-np.array(g['source_joint_deg']))))
        row={'attempt':attempt,'maximum_joint_delta_deg':joint_delta,
             'motion_commanded':False}
        if joint_delta>.3:
            row.update(status='failed',error='规划后起点已改变，需要重新识别')
            attempts.append(row)
            write_json(arm.run/'target_recheck_attempts.json',{
                'status':'failed','attempts':attempts,'motion_commanded':False})
            raise RuntimeError(row['error'])
        try:
            evidence=recheck_bag_target(reference,fresh,bagmask,g)
        except RuntimeError as error:
            row.update(status='failed',error=str(error),
                       stage=getattr(error,'target_recheck_stage','unknown'))
            if hasattr(error,'depth_evidence'):
                row['depth_evidence']=error.depth_evidence
            attempts.append(row)
            if str(error)!='目标的新深度不足，请重新识别' or attempt==maximum:
                report={'status':'failed','attempts':attempts,
                        'maximum_attempts':maximum,'motion_commanded':False}
                write_json(arm.run/'target_recheck_attempts.json',report)
                error.vision_evidence=report
                raise
            arm.event('target_recheck_retry',
                '目标局部深度瞬时缺失，机械臂保持不动并重新采图',
                attempt=attempt,maximum_attempts=maximum,
                depth_evidence=getattr(error,'depth_evidence',None))
            continue
        row['status']='passed';attempts.append(row)
        evidence['capture_attempt']=attempt
        evidence['capture_attempts']=attempts
        evidence['depth_thresholds_unchanged']=True
        write_json(arm.run/'target_recheck.json',evidence)
        write_json(arm.run/'target_recheck_attempts.json',{
            'status':'passed','attempts':attempts,
            'maximum_attempts':maximum,'motion_commanded':False})
        return fresh,q,evidence
    raise AssertionError('目标复核采图循环意外结束')


from piper_gripper.bag import open_before_approach


def execute(arm,frame,mask,g,plan,c,client,stage,geometry_worker=None):
    if c.get('recheck_target_before_grasp',False):
        _,q,_=capture_target_recheck(arm,frame,mask,g,c)
    else:
        state=arm.require_fresh_feedback_after_pause()
        q=np.asarray(state['joints_mdeg'],float)/1000
        joint_delta=float(np.max(abs(q-np.asarray(g['source_joint_deg'],float))))
        write_json(arm.run/'target_recheck.json',{
            'status':'skipped','reason':'disabled_by_task_config',
            'maximum_joint_delta_deg':joint_delta,'new_image_captured':False,
            'motion_commanded':False})
    pose=np.array(plan['T_base_grasp_flange'])
    scene=geometry_worker.scene(g,c,pose) if geometry_worker is not None else BagScene(g,c,pose)
    for opening in np.linspace(0,c['actual_max_opening_m'],15):
        arm.cancel_check();scene.check(q,opening)
    open_before_approach(arm,c)
    previous_speed=arm.speed;arm.speed=c['approach_speed_percent']
    try:
        move_checked(arm,scene,plan['pregrasp_deg'],c['actual_max_opening_m'])
        with common.position_only_arrival(arm):
            move_checked(arm,scene,plan['grasp_deg'],c['actual_max_opening_m'],contact=True)
    finally:arm.speed=previous_speed
    if stage=='approach':
        publish(arm.run,'已到提手夹持位，夹爪保持张开',phase='approached');return
    check_placement_before_close(arm,c)
    q=np.array(arm.state()['joints_mdeg'])/1000
    for opening in np.linspace(0,c['actual_max_opening_m'],15):
        arm.cancel_check();scene.check(q,opening,contact=True)
    arm.require_open=False
    width=(close_handle_direct(arm,q,g,c) if c.get('close_mode')=='direct' else close_handle(arm,q,g,c))
    return finish_after_close(arm,frame,mask,g,plan,c,client,q,width,scene)


def finish_after_close(arm,frame,mask,g,plan,c,client,q,width,scene):
    start=model_pose(q,guard.CAL['robot_model'])
    geometry={**g,'grasp_j1_deg':float(q[0])}
    scene.grasp=start;scene.g=geometry
    lift_reference=None
    if c.get('visual_lift_verification',True) and client is not None:
        lift_reference=capture_lift_reference(arm,client,g,c,width)
        start=model_pose(lift_reference[2],guard.CAL['robot_model'])
        geometry['grasp_j1_deg']=float(lift_reference[2][0])
        scene.grasp=start;scene.g=geometry
    arm.event('lifting',f"闭合完成，按 {c['lift_speed_percent']}% 连续抬升")
    carry=scene.swept(release_sliding_contact=True)
    targets=plan['lift_deg']
    if (getattr(arm,'smooth_motion_transitions',False)
            and not c.get('visual_lift_verification',True)):
        evidence={'status':'lift_position_check_skipped','reason':'disabled_by_user',
                  'target_lift_m':c['lift_m'],'position_verified':False,
                  'visual_lift_verification':False,'gripper_hold_feedback_required':True}
        write_json(arm.run/'lift_check.json',evidence)
        return finish_fixed_waypoints(arm,width,c,evidence,
                                      lift_target=targets[-1],lift_scene=carry,
                                      lift_path=plan['lift_trajectory_deg'] if plan.get('timeopt_enabled') else None,
                                      lift_time_s=plan['lift_trajectory_time_s'] if plan.get('timeopt_enabled') else None,
                                      attachment=(geometry,start))
    staged=(c.get('visual_lift_verification',True) and client is not None
            and lift_reference is not None and c.get('lift_verification_stage_m') is not None
            and len(targets)>1)
    if staged:
        before,before_mask,_,complete=lift_reference
        previous_speed=arm.speed;arm.speed=c['lift_speed_percent']
        try:move_checked(arm,carry,targets[0],0.,width,True,True)
        finally:arm.speed=previous_speed
        first,qfirst=arm.capture();save_frame(arm.run,'lifted',first)
        first_displacement=model_pose(qfirst,guard.CAL['robot_model'])[:3,3]-start[:3,3]
        def monitor_first():arm.state(holding=width)
        first_network=client.analyze(arm.run/'lifted.npz',arm.run/'lift_network',monitor_first)
        try:
            _,first_mask,initial_evidence=verify_lift_candidates(first_network,first,before,
                before_mask,g,c,first_displacement,complete)
        except RuntimeError as error:
            initial_evidence=recover_insufficient_clearance(error,g,c,first_displacement)
            _,first_mask=lift_body_mask(first_network,first,g,first_displacement)
        write_json(arm.run/'lift_check_initial.json',initial_evidence)
        previous_speed=arm.speed;arm.speed=c['lift_speed_percent']
        try:
            for target in targets[1:-1]:move_checked(arm,carry,target,0.,width,True,True)
            with common.position_only_arrival(arm):
                move_checked(arm,carry,targets[-1],0.,width,True,True)
        finally:arm.speed=previous_speed
        final,qfinal=arm.capture();save_frame(arm.run,'relifted',final)
        def monitor_final():arm.state(holding=width)
        final_network=client.analyze(arm.run/'relifted.npz',arm.run/'relift_network',monitor_final)
        increment=(model_pose(qfinal,guard.CAL['robot_model'])[:3,3]
                   -model_pose(qfirst,guard.CAL['robot_model'])[:3,3])
        try:
            _,_,evidence=verify_incremental_lift_candidates(final_network,final,first,first_mask,
                g,c,increment,initial_evidence)
        except RuntimeError as error:
            if hasattr(error,'vision_evidence'):
                write_json(arm.run/'lift_check_failure.json',error.vision_evidence)
            raise
        write_json(arm.run/'lift_check.json',evidence)
    else:
        # Legacy/single-stage tasks keep one final lift landmark.
        previous_speed=arm.speed;arm.speed=c['lift_speed_percent']
        try:
            with common.position_only_arrival(arm):
                move_checked(arm,carry,targets[-1],0.,width,True,True)
        finally:arm.speed=previous_speed
    if c.get('visual_lift_verification',True) and not staged:
        if lift_reference is None:
            # Test doubles and legacy callers can still provide the old
            # reference; live execution always freezes the close-pose frame.
            evidence=verify_lift(arm,client,g,c,start,frame,mask,width)
        else:
            before,before_mask,_,complete=lift_reference
            evidence=verify_lift(arm,client,g,c,start,before,before_mask,width,complete)
    elif not c.get('visual_lift_verification',True):
        evidence={'status':'lift_position_check_skipped',
                  'reason':'disabled_by_user','target_lift_m':c['lift_m'],
                  'position_verified':False,'visual_lift_verification':False,
                  'gripper_hold_feedback_required':True}
        write_json(arm.run/'lift_check.json',evidence)
    arm.state(holding=width)
    return finish_fixed_waypoints(arm,width,c,evidence,attachment=(geometry,start),lift_scene=carry)


from piper_gripper.bag import transfer_hold_settings


from piper_gripper.bag import prepare_transfer_hold


def lift_route_prefix(lift_target,lift_path,lift_time_s):
    if lift_target is None:
        return [],None
    if lift_path is None:
        return np.asarray([lift_target],float),None
    from bag_smooth_motion import _path_indices
    path=np.asarray(lift_path,float)
    selected=_path_indices(path,.05)
    return path[selected[1:]],np.asarray(lift_time_s,float)[selected]


def complete_lift_for_placement(arm,width,c,lift_evidence,*,attachment,
                                lift_target=None,lift_scene=None,lift_path=None,lift_time_s=None):
    """Reach the checked lift endpoint before the scheduled placement wait."""
    if lift_target is not None:
        from bag_smooth_motion import validate_samples
        from motion_transitions import prepare_route,execute_route

        prefix,clock=lift_route_prefix(lift_target,lift_path,lift_time_s)
        current=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
        speed=c['lift_speed_percent']

        def check_route(route):
            points=[point for _,point in route.samples()]
            require_planned_j5(points,'抓袋抬升')
            validate_samples(lift_scene,points,0.,attached=True,contact=True)

        route=prepare_route(current,prefix,2.*speed,cancel=arm.cancel_check,
                            check_route=check_route,durations=None if clock is None else np.diff(clock))
        with common.position_only_arrival(arm):
            execute_route(arm,prefix,holding=width,speeds=[speed]*len(prefix),prepared_route=route,
                          label='bag_lift_to_wait',feedback_progress_budget_deg=1.5,slow_without_holding=True)
    actual=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
    _,grasp=attachment
    lifted=model_pose(actual,guard.CAL['robot_model'])
    tcp=np.asarray(c['tcp_m'])
    displacement=lifted[:3,3]-grasp[:3,3]+(lifted[:3,:3]-grasp[:3,:3])@tcp
    evidence={**lift_evidence,'target_lift_m':c['lift_m'],'position_verified':True,
              'position_feedback_source':'fresh_joint_feedback','measured_tcp_lift_m':float(displacement[2]),
              'actual_joint_deg':actual.tolist()}
    if evidence.get('status')=='lift_position_check_skipped':
        evidence['status']='lift_endpoint_verified'
        evidence.pop('reason',None)
    write_json(arm.run/'lift_check.json',evidence)
    arm.event('lift_position_verified','抬升终点已到位',target_lift_m=c['lift_m'],
              measured_tcp_lift_m=evidence['measured_tcp_lift_m'])
    return evidence


def finish_fixed_waypoints(arm,width,c,lift_evidence,*,lift_target=None,lift_scene=None,
                           lift_path=None,lift_time_s=None,attachment=None,transfer_hold=None):
    """Carry high to the current placement target and return along measured feedback."""
    from bottle_resume_release import fixed_home_route, execute_fixed_home
    from bag_return_path import (PlacementTrace, execute_reverse_return, execute_reverse_return_home,
                                 prepare_bag_return)
    path1,path2=configured_waypoints(c)
    trace=PlacementTrace(path1,path2,check_path1_position=False)
    before_transfer = getattr(lift_scene, 'soft_contact_evidence', {})
    warning_counts = {key: before_transfer.get(key, 0) for key in CAMERA_HANDLE_WARNINGS}
    old_motion,old_pose,old_speed=arm.motion_guard,arm.pose_guard,arm.speed
    arm.motion_guard=arm.pose_guard=None
    try:
        continuous=attachment is not None or getattr(arm,'smooth_motion_transitions',False)
        hold=transfer_hold
        if not continuous and hold is None:
            hold=prepare_transfer_hold(arm,width,c)
        transfer_plan={
            'waypoints':[{'name':'image_1','joint_deg':path1.tolist(),'position_accuracy_checked':False},
                         {'name':'image_2','joint_deg':path2.tolist()}],
            'post_lift_path_planned':False,'geometry_checked':False,
            'execution_profile':'continuous_route' if continuous else 'single_endpoint_then_check',
            'transfer_hold':hold,'return_policy':'reverse_recorded_placement_feedback'}
        if continuous:
            transfer_plan['intermediate_settling_required']=False
            if lift_target is not None:
                transfer_plan['prefix_lift_target_deg']=np.asarray(lift_target,float).tolist()
        write_json(arm.run/'transfer_plan.json',transfer_plan)
        if continuous:
            from bag_smooth_motion import validate_samples
            from motion_transitions import JointRoute,prepare_route,execute_route
            targets=[path1,path2]
            speeds=[c['transfer_speed_percent'],c['release_speed_percent']]
            prefix,lift_clock=lift_route_prefix(lift_target,lift_path,lift_time_s)
            lift_segments=len(prefix)
            path1_index=lift_segments
            current=np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000
            above_index=None;placement_scene=None
            if attachment is not None:
                from bag_release_entry import plan_release_entry
                try:
                    route,speeds,placement_scene,evidence=plan_release_entry(
                        current,prefix,lift_clock,path1,path2,c,*attachment,arm.cancel_check,lift_scene=lift_scene)
                except (RuntimeError,ValueError) as error:
                    transfer_plan.update(status='blocked',error=str(error))
                    write_json(arm.run/'transfer_plan.json',transfer_plan)
                    raise
                targets=route.points[1:]
                above_index=evidence['above_release_index']
                transfer_plan.update(status='planned',post_lift_path_planned=True,geometry_checked=True,
                                     release_entry=evidence)
                transfer_plan['waypoints']=[
                    {'name': ('image_1' if index==path1_index else 'image_2' if index==len(targets)-1
                              else 'above_release' if index==above_index else
                              'high_transfer' if index<above_index else 'release_descent'),
                     'joint_deg':target.tolist(),'position_accuracy_checked':index==len(targets)-1}
                    for index,target in enumerate(targets) if index>=path1_index]
            else:
                targets=list(prefix)+targets
                speeds=[c['lift_speed_percent']]*lift_segments+speeds
                def check_lift(route):
                    samples=list(route.samples())
                    require_planned_j5([q for _,q in samples],'带袋转运')
                    if lift_segments:
                        rows=[q for index,q in samples if index<lift_segments]
                        validate_samples(lift_scene,rows,0.,attached=True,contact=True)
                durations=None
                if lift_clock is not None:
                    durations=JointRoute(np.vstack([current,targets]),[2.*s for s in speeds]).durations
                    durations[:lift_segments]=np.diff(lift_clock)
                route=prepare_route(current,targets,[2.*s for s in speeds],
                                    cancel=arm.cancel_check,check_route=check_lift,durations=durations)
            if lift_time_s is not None:
                transfer_plan['lift_timeopt_duration_s']=float(lift_time_s[-1])
                transfer_plan['lift_execution_duration_s']=float(route.times[lift_segments])
            if not lift_segments and hold is None:
                hold=prepare_transfer_hold(arm,width,c)
                transfer_plan['transfer_hold']=hold
            write_json(arm.run/'transfer_plan.json',transfer_plan)
            recording=False
            previous_observer=getattr(arm,'joint_feedback_observer',None)
            def observe(q):
                if previous_observer is not None:previous_observer(q)
                if recording:trace.record(q)
            def passed(index,q):
                nonlocal hold,recording
                if lift_target is not None and index==lift_segments-1:
                    hold=prepare_transfer_hold(arm,width,c)
                    transfer_plan['transfer_hold']=hold
                    write_json(arm.run/'transfer_plan.json',transfer_plan)
                if index==path1_index:
                    trace.record(q)
                    recording=True
                name=('lift' if index<path1_index else
                      transfer_plan['waypoints'][index-path1_index]['name'])
                write_json(arm.run/'transfer_progress.json',{
                    'completed':name,
                    'actual_deg':np.asarray(q).tolist(),'continuous_passage':True,
                    'position_accuracy_checked':False})
            arm.joint_feedback_observer=observe
            try:
                with common.position_only_arrival(arm):
                    actual=execute_route(arm,targets,holding=width,speeds=speeds,prepared_route=route,
                                         on_waypoint=passed,label='bag_transfer',
                                         feedback_progress_budget_deg=1.5,slow_without_holding=True)
            finally:arm.joint_feedback_observer=previous_observer
            if placement_scene is not None:
                contact_evidence = getattr(placement_scene, 'soft_contact_evidence', {})
                before_release_check = contact_evidence.copy()
                placement_scene.check(actual,0.,attached=True,contact=True)
                for key in warning_counts:
                    warning_counts[key] += contact_evidence.get(key, 0) - before_release_check.get(key, 0)
            write_json(arm.run/'transfer_progress.json',{
                'completed':'image_2','actual_deg':actual.tolist(),
                'continuous_passage':False,'position_accuracy_checked':True})
        for name,target,speed in ([] if continuous else (
                ('image_1',path1,c['transfer_speed_percent']),
                ('image_2',path2,c['release_speed_percent']))):
            arm.cancel_check();arm.state(holding=width)
            arm.speed=speed
            arm.event('transferring',f'按固定标点前往路径{1 if name=="image_1" else 2}')
            if name=='image_2':
                trace.record(np.asarray(arm.state(holding=width)['joints_mdeg'],float)/1000)
                previous_motion=arm.motion_guard
                arm.motion_guard=trace.record
                try:
                    with common.position_only_arrival(arm):
                        arm.go(target,holding=width,retry_stopped_short=False)
                finally:arm.motion_guard=previous_motion
            else:
                with path1_motion_policy(arm):
                    arm.go(target,holding=width,retry_stopped_short=False)
            state=arm.state(holding=width)
            actual=np.asarray(state['joints_mdeg'],float)/1000
            if name!='image_1':
                state=common.confirm_joint_feedback(arm,target,.3,
                    f'{name} 六轴未到位，停止后续动作',holding=width,initial=state)
                actual=np.asarray(state['joints_mdeg'],float)/1000
            write_json(arm.run/'transfer_progress.json',{
                'completed':name,'target_deg':target.tolist(),'actual_deg':actual.tolist(),
                'position_accuracy_checked':name!='image_1',
                'state':state,'gripper':telemetry(arm),'geometry_checked':False,
                'hold_effort_mNm':hold['effort_mNm']})
        trace.record(actual)
        write_json(arm.run/'placement_outbound_path.json',trace.report())
        return_plan=trace.reverse_plan()
        home_config={**c,'bottle_transfer':c['bag_transfer']}
        if continuous:
            return_route=prepare_bag_return(return_plan,home_config,arm.cancel_check,
                                            backend=getattr(lift_scene,'backend',None))
        write_json(arm.run/'placement_return_plan.json',return_plan)
        arm.event('releasing','路径2已到位，张爪释放袋子')
        released=arm.open_empty(c['open_feedback_mm'],effort_mNm=150,
                                initial_effort_limit_nm=None,require_arm_stationary=False,release=True)
        write_json(arm.run/'release_completed.json',{
            'actual_release_deg':actual.tolist(),'released_opening_feedback_mm':released})
        route=fixed_home_route(actual,home_config)
        route['return_policy']='reverse_recorded_placement_feedback'
        route['waypoints'][0].update(execution_profile=return_plan['profile'],
                                     joint_deg=return_plan['target_deg'],
                                     source_file='placement_return_plan.json')
        if continuous:
            route.update(execution_profile='continuous_recorded_return_then_home',
                         intermediate_settling_required=False)
            route['waypoints'][1]['execution_profile']='continuous_home_leg'
        write_json(arm.run/'home_plan.json',route)
        if not continuous:
            returned=execute_reverse_return(arm,return_plan,home_config)
        with common.position_only_arrival(arm):
            if continuous:
                returned,home=execute_reverse_return_home(arm,return_plan,home_config,prepared_route=return_route)
            else:
                home=execute_fixed_home(arm,{**route,'already_at_intermediate':True},home_config)
        sequence=['grasp','lift','image_1']
        if transfer_plan['post_lift_path_planned']:
            sequence.append('above_release')
        sequence.extend(['image_2','open','return_image_1','home'])
        if c['bag_transfer'].get('close_gripper_after_home',False):
            sequence.append('close_empty_gripper')
        warnings = []
        route_evidence = transfer_plan.get('release_entry', {})
        for key, (code, message) in CAMERA_HANDLE_WARNINGS.items():
            count = warning_counts[key] + route_evidence.get(key, 0)
            if count:
                warnings.append({'code':code, 'message':message, 'sample_count':count})
        result={'status':'bag_pick_transfer_release_verified','lift':lift_evidence,
                'transfer_hold':hold,
                'placement_return':returned,
                'sequence':sequence,'released_opening_feedback_mm':released,
                'physical_release_visually_verified':False,'home':home,
                'post_lift_path_planned':transfer_plan['post_lift_path_planned'],
                'post_lift_geometry_checked':transfer_plan['geometry_checked'],
                'state':arm.state(),'gripper':telemetry(arm),'warnings':warnings}
        write_json(arm.run/'result.json',result)
        if warnings:
            summary = '，'.join(f'{item["message"]}（{item["sample_count"]} 个检查采样点）' for item in warnings)
            arm.event('task_warnings', f'本次任务预警 {summary}', warnings=warnings)
        publish(arm.run,'夹持、抬升、转运、释放、返回路径1及回零完成',phase='complete')
        return result
    finally:
        arm.motion_guard,arm.pose_guard,arm.speed=old_motion,old_pose,old_speed


def main(runtime=None):
    # Optional adapters supply the isolated GraspGenX/GPU implementation.
    # The original CLI keeps its controller, geometry and execution defaults.
    runtime={} if runtime is None else runtime
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--check-waypoints',action='store_true',help='仅离线核对配置的观察位和固定关节目标，不连接硬件')
    p.add_argument('--auto-observe',action='store_true',help='从六轴零位运动到配置的绝对观察位；旧配置仍仅调整 J5')
    p.add_argument('--stage',choices=['observe','approach','grasp'],default='grasp')
    p.add_argument('--pixel',type=int,nargs=2,metavar=('X','Y'),help='选择提手实体像素，孔洞不接受')
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--bag-perception',choices=['handles','whole-bag'],
                   help='handles直接检测提手；whole-bag回退为先识别整袋再找提手')
    p.add_argument('--speed',type=int,choices=range(1,19),help='覆盖全流程机械臂速度（任务配置最高18%%）')
    p.add_argument('--turn-speed',type=int,choices=range(1,19),help='仅覆盖转运与释放速度（任务配置最高18%%）')
    p.add_argument('--planning-timeout',type=float,default=120.)
    p.add_argument('--no-planning-timeout',action='store_true',
                   help='规划按有限候选搜完结束；保留取消和进程无响应检测')
    p.add_argument('--experimental-handle-base-contact',action='store_true',
                   help='试验：允许已夹持提手接触夹爪基座；接近、袋身、相机和桌面检查保留')
    p.add_argument('--motion',choices=['smooth'],default='smooth',help='连续运动，仅在阶段目标点确认到位')
    p.add_argument('--no-view',action='store_true')
    p.add_argument('--replay',type=Path,help='离线 RGB-D npz，仅识别规划，禁止执行')
    a=p.parse_args();c=load_config(a.config)
    if 'configure' in runtime:c=runtime['configure'](c)
    if a.bag_perception is not None:c={**c,'bag_perception':a.bag_perception}
    if a.experimental_handle_base_contact:
        c={**c,'experimental_handle_base_contact':True}
    planning_timeout=None if a.no_planning_timeout else a.planning_timeout
    if a.speed is not None:
        c={**c,**{key:a.speed for key in ('observe_speed_percent','approach_speed_percent',
            'lift_speed_percent','transfer_speed_percent','release_speed_percent',
            'retreat_speed_percent')}}
    if a.turn_speed is not None:
        c={**c,'transfer_speed_percent':a.turn_speed,'release_speed_percent':a.turn_speed}
    if a.replay and a.execute:p.error('--replay 不允许 --execute')
    budget_limit=300 if 'table_return' in c else 120
    if not np.isfinite(a.planning_timeout) or not 1<=a.planning_timeout<=budget_limit:
        p.error(f'规划预算限于 1–{budget_limit} 秒')
    if a.check_waypoints:
        report=waypoint_report(c);print(json.dumps(report,ensure_ascii=False,indent=2))
        return 2 if report['status']=='blocked' else 0
    # Reject invalid fixed endpoints before opening a camera/CAN connection,
    # including before optional observation repositioning.
    if a.stage!='observe':
        try:runtime.get('require_waypoints_clear',require_waypoints_clear)(c)
        except BagPlanningFailure as error:
            print(str(error));return 2
    stop,run=context(runtime.get('task_name','bag'))
    client=runtime.get('vision_factory',VisionClient)()
    recognize_target=runtime.get('recognize',recognize)
    camera=None;viewer=None;arm=None;geometry_worker=None
    startup_started=time.monotonic();startup={} if runtime else None
    write_json(run/'effective_config.json',c)
    if c.get('experimental_handle_base_contact'):
        print('试验模式：已夹持提手与夹爪基座的预测接触将记录并允许；筐子未建模。',flush=True)
    if planning_timeout is None:
        print('规划无总时限：有限候选搜完结束，STOP/Ctrl-C 仍可取消。',flush=True)
    def cancel():
        if stop.is_set() or (run/'STOP').exists():raise StopRequested('已停止 bag 任务')
    progress_time=[-float('inf')]
    def replay_progress(update):
        now=time.monotonic()
        if update.get('force') or now-progress_time[0]>=5.:
            print(update['message'],flush=True);progress_time[0]=now
    try:
        check_calibration()
        if a.replay:
            with np.load(a.replay,allow_pickle=False) as z:frame={k:z[k].copy() for k in z.files}
            g,_=recognize_target(frame,run,client,c,a.pixel,cancel)
            def plan_once(q,g,c,timeout):
                return runtime.get('replay_planner',plan_pick)(
                    q,g,c,cancel,timeout,progress=replay_progress)
            plan=BagCandidatePlanning(plan_once,planning_timeout).plan(np.array(frame['joint_deg']),g,c)
            write_json(run/'plan.json',plan);print('离线识别规划完成，未连接硬件');return
        require_desktop_closed()
        from bag_geometry_worker import GeometryWorker
        geometry_worker=runtime.get('geometry_factory',GeometryWorker)(cancel)
        camera=runtime.get('camera_factory',CameraSource)();viewer=Viewer(run,stop,not a.no_view)
        arm=runtime.get('controller_factory',BagController)(
            camera,stop,run,c['observe_speed_percent'],motion=a.motion,config=c)
        if 'startup_ready' in runtime:runtime['startup_ready'](run,geometry_worker,arm,c)
        camera_started=time.monotonic()
        viewer.start();camera.start();deadline=time.monotonic()+15
        while True:
            cancel()
            try:camera.health();break
            except RuntimeError:
                if getattr(camera,'failed',False) or time.monotonic()>deadline:raise RuntimeError(camera.error)
                time.sleep(.1)
        if startup is not None:
            startup['camera_start_to_ready_seconds']=time.monotonic()-camera_started
            startup['persistent_camera']=getattr(camera,'persistent',None)
            service_info=getattr(camera,'service_info',None)
            if service_info is not None:write_json(run/'camera_service.json',service_info)
        tick=time.monotonic()
        with arm.connection():
            if startup is not None:startup['can_connection_seconds']=time.monotonic()-tick
            try:
                tick=time.monotonic()
                if 'initial_state' in runtime:
                    frame,q=runtime['initial_state'](arm,run,c,execute=a.execute,auto_observe=a.auto_observe)
                else:
                    frame,q=arm.capture();save_frame(run,'initial',frame)
                if startup is not None:
                    startup.update(initial_rgbd_capture_skipped=frame is None,
                                   initial_state_seconds=time.monotonic()-tick)
                observation=configured_observation(c)
                view_tolerance=common.OBSERVATION_POSE_TOLERANCE_DEG
                if (a.execute and a.auto_observe and observation is not None
                        and max(abs(q-observation))>view_tolerance):
                    from bottle_pick import observation_gripper
                    observation_gripper(arm,run,'gbag_observe',
                        minimum_opening_mm=-2.,
                        closed_preload_limit_nm=c['carry_force_limit_nm'],
                        closed_preload_max_opening_mm=c['grasp_target_feedback_mm']+1.)
                    tick=time.monotonic()
                    viewplan=runtime.get('plan_observation',plan_observation_reposition)(q,c,arm.cancel_check)
                    if startup is not None:
                        startup.update(observation_path_check_seconds=time.monotonic()-tick,
                                       ready_to_observe_seconds=time.monotonic()-startup_started)
                    write_json(run/'observe_plan.json',viewplan)
                    from go_zero import make_home_scene
                    viewscene=(None if 'observation_check' in runtime else
                               make_home_scene(c['actual_max_opening_m'],table_geometry=BoundedTable(c)))
                    def guard_view(angles):
                        problems=(runtime['observation_check'](angles,c) if viewscene is None
                                  else viewscene.check(angles)['problems'])
                        if problems:raise RuntimeError('新观察位终点碰撞：'+', '.join(problems))
                    previous_guard=arm.pose_guard;arm.pose_guard=guard_view
                    try:runtime.get('move_observation',lambda arm,target:arm.go(target))(arm,observation)
                    finally:arm.pose_guard=previous_guard
                    frame,q=arm.capture()
                elif a.execute and a.auto_observe and observation is None and q[4]>c['observe_j5_deg']+.2:
                    from bottle_pick import observation_gripper
                    check_view_region(q)
                    observation_gripper(arm,run,'gbag_observe',
                        minimum_opening_mm=-2.,
                        closed_preload_limit_nm=c['carry_force_limit_nm'],
                        closed_preload_max_opening_mm=c['grasp_target_feedback_mm']+1.)
                    target=q.copy();target[4]=c['observe_j5_deg'];check_view_region(target)
                    viewplan=geometry_worker.call('probe',frame,target,observation_reposition=True)
                    write_json(run/'observe_plan.json',viewplan)
                    arm.go(target);frame,q=arm.capture()
                if frame is None:frame,q=arm.capture()
                if observation is not None and max(abs(q-observation))>view_tolerance:
                    raise RuntimeError('当前六轴不在配置的新观察位；请从零位使用 --execute --auto-observe，或先手动到位')
                if a.stage=='observe':save_frame(run,'observation',frame);print('观察图已保存');return
                # Explicit pixel selections belong to the first image.
                fixed_view=configured_observation(c,second=True) if a.execute and a.pixel is None else None
                adaptive_view=a.execute and fixed_view is None and c.get('adaptive_second_view',False)
                candidate_planning=BagCandidatePlanning(geometry_worker.plan,planning_timeout)
                g=None;plan=None
                try:
                    g,mask=recognize_target(frame,run,client,c,a.pixel,arm.cancel_check)
                    publish(run,'正在检查提手接近、夹持及抬升路径',phase='planning')
                    reasons=adaptive_second_view_reasons(frame,g,c) if adaptive_view else []
                    first_view_readiness=first_view_planning_readiness(frame,g,c)
                    if not reasons or first_view_readiness['ready']:
                        if reasons:
                            publish(run,'第一视角提手完整且深度可靠，先直接规划；失败时才追加观察',
                                    phase='planning')
                        try:plan=candidate_planning.plan(q,g,c,
                                retry_here=fixed_view is None and not adaptive_view)
                        except BagPlanningFailure as error:
                            if not adaptive_view:raise
                            reasons=adaptive_second_view_reasons(frame,g,c,error)
                            if reasons:
                                write_json(run/'initial_planning_failure.json',error.planning_report)
                            elif candidate_search_exhausted(error):
                                plan=candidate_planning.plan(q,g,c)
                            else:raise
                    if plan is not None:
                        plan['first_view_planning']=first_view_readiness
                        reasons=[]
                except (BagRecognitionFailure,BagPlanningFailure) as error:
                    if fixed_view is None:raise
                    frame,q,view=capture_fixed_second_view(arm,c,fixed_view,g,error)
                    g,mask=recognize_target(frame,run,client,c,None,arm.cancel_check,
                                            artifact='observed_view2')
                    publish(run,'按二号观察位的新画面规划抓袋',phase='planning')
                    plan=candidate_planning.plan(q,g,c)
                    view['status']='planned'
                    write_json(run/'fixed_second_view.json',view)
                    plan['fixed_second_view']=view
                    reasons=[]
                if reasons:
                    first_frame,first_geometry=frame,g
                    viewplan=plan_adaptive_second_view(first_frame,first_geometry,c,arm.cancel_check)
                    viewplan['trigger_reasons']=reasons
                    write_json(run/'adaptive_second_view_plan.json',viewplan)
                    target=np.asarray(viewplan['selected']['target_deg'],float)
                    viewscene=BagScene(first_geometry,c)
                    def guard_second_view(angles):viewscene.check(angles,0.)
                    previous_guard=arm.pose_guard;arm.pose_guard=guard_second_view
                    arm.event('adaptive_second_view',
                        '第一视角存在定位/可达性不确定，移动至本轮计算的第二观察位')
                    viewplan['motion_commanded']=True
                    write_json(run/'adaptive_second_view_plan.json',viewplan)
                    try:arm.go(target)
                    finally:arm.pose_guard=previous_guard
                    viewplan['feedback_resynchronized']=True
                    second_frame,second_q=arm.capture()
                    if np.max(abs(second_q-target))>view_tolerance:
                        raise RuntimeError('第二观察位关节未到位，未重新识别或抓取')
                    viewplan['actual_joint_deg']=second_q.tolist()
                    write_json(run/'adaptive_second_view_plan.json',viewplan)
                    second_geometry,second_mask=recognize_target(second_frame,run,client,c,None,
                        arm.cancel_check,artifact='observed_view2')
                    g,multiview=fuse_multiview_geometry(first_geometry,second_geometry,c)
                    frame,mask,q=second_frame,second_mask,second_q
                    viewplan['fresh_sam_completed']=True
                    write_json(run/'adaptive_second_view_plan.json',viewplan)
                    write_json(run/'multiview_evidence.json',multiview)
                    write_json(run/'geometry.json',g)
                    publish(run,'两视角提手三维位置一致，重新规划完整路径',
                            snapshot='observed_view2_preview.png',phase='planning')
                    plan=candidate_planning.plan(q,g,c)
                    plan['adaptive_second_view']=viewplan
                    plan['multiview_evidence']=multiview
                if plan is None:
                    raise RuntimeError('抓取规划没有产生可执行结果')
                write_json(run/'geometry.json',g);write_json(run/'plan.json',plan)
                if not a.execute:
                    publish(run,'提手识别与路径检查完成；未发送运动指令',phase='plan_ready');return
                runtime.get('execute',execute)(arm,frame,mask,g,plan,c,client,a.stage,geometry_worker)
            except Exception as error:fail(arm,error);raise
    except Exception as error:
        if not (run/'ERROR.json').exists():write_json(run/'ERROR.json',{'error':str(error),'time':time.time()})
        if hasattr(error,'planning_report'):write_json(run/'planning_failure.json',error.planning_report)
        publish(run,'停止：'+str(error),error=not isinstance(error,StopRequested),phase='stopped')
        if not isinstance(error,StopRequested):raise
        return 130
    finally:
        if startup is not None:
            startup['task_total_seconds']=time.monotonic()-startup_started
            write_json(run/'startup_timing.json',startup)
        if geometry_worker is not None:geometry_worker.close()
        client.close()
        if viewer:viewer.finish()
        if camera:
            camera.quit.set()
            if camera.thread:camera.thread.join(timeout=12)


if __name__=='__main__':raise SystemExit(main())
