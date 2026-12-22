#!/usr/bin/env python3
"""gbag: 从抓瓶子样例复制改造的外卖袋提手抓取任务。

默认只识别和规划；--execute 执行配置中的提手抓取与转运策略。
本任务不使用瓶径、圆柱碰撞模型或瓶子的高力矩居中闭爪判据。
"""
import argparse
import json
import time
from pathlib import Path
import common
from piper_gripper.channel import telemetry
from piper_gripper.bag import validate_motion
from functools import lru_cache

from common import (ROOT, Controller, StopRequested, context, require_desktop_closed,
                    check_calibration, save_frame, fail, segment, guard, Scene,
                    np, cv2, write_json, check_targets)
from bottle_planning import solve_ik
from multiclass_client import VisionClient
from multiclass_grasp import masked_cloud, surface_candidate
from multiclass_trial import check_target_unchanged
from grasp_camera import CameraSource
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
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

CONFIG = Path(__file__).with_name('gbag_config.json')
DEFAULT_SECOND_VIEW_OFFSETS = [
    [10., -5., 0., 0., 0., 0.],
    [10., 0., 0., 0., -5., 0.],
    [10., -5., 0., 0., -5., 0.],
    [5., -5., 0., 0., 0., 0.],
]


class BagPlanningFailure(RuntimeError):
    def __init__(self, message, report):
        super().__init__(message);self.planning_report=report


def configured_table(c):
    """Return the fixed table plane measured for this unchanged robot setup."""
    table=dict(c['table_plane'])
    BoundedTable(c,table)
    table.update(depth_source='fixed_setup_calibration',live_fit=False)
    return table


def load_config(path):
    c = json.loads(Path(path).read_text())
    if type(c.get('smooth_motion_transitions',False)) is not bool:
        raise ValueError('连续动作衔接开关必须为布尔值')
    if c.get('close_mode','guarded') not in ('direct','guarded'):
        raise ValueError('close_mode 必须为 direct 或 guarded')
    if type(c.get('visual_lift_verification',True)) is not bool:
        raise ValueError('visual_lift_verification 必须为布尔值')
    if type(c.get('release_after_transfer',True)) is not bool:
        raise ValueError('release_after_transfer 必须为布尔值')
    if type(c.get('experimental_handle_base_contact',False)) is not bool:
        raise ValueError('experimental_handle_base_contact 必须为布尔值')
    if type(c.get('check_bag_body_robot_collision',True)) is not bool:
        raise ValueError('check_bag_body_robot_collision 必须为布尔值')
    if type(c.get('adaptive_second_view',False)) is not bool:
        raise ValueError('adaptive_second_view 必须为布尔值')
    if c.get('pickup_support_surface') not in (None, 'table'):
        raise ValueError('pickup_support_surface 只支持 table')
    configured_observation(c)
    configured_waypoints(c)
    configured_table(c)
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
    open_loop_vertical=c.get('open_loop_lift_vertical_tolerance_m',.0015)
    if (isinstance(open_loop_vertical,bool) or not np.isfinite(open_loop_vertical)
            or not .0015<=open_loop_vertical<=.003):
        raise ValueError('开环抬升垂直到位容差必须为 1.5–3.0 mm')
    approach_j5_max=c.get('approach_j5_max_deg',70.)
    if not np.isfinite(approach_j5_max) or not 40 <= approach_j5_max <= 70:
        raise ValueError('预抓取与夹持 J5 上限必须在 40–70° 内')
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
    configured_transfer_staging(c)
    if not np.allclose(c['tcp_m'], [0, .0027, .120]):
        raise ValueError('当前夹爪 TCP 安装参数不匹配')
    for key in ('close_effort_mNm', 'hold_effort_mNm'):
        if type(c[key]) is not int or not 50 <= c[key] <= 200:
            raise ValueError('袋提手夹持命令力矩限于 50–200 mNm')
    boost=c.get('close_start_effort_mNm',c['close_effort_mNm'])
    if type(boost) is not int or not c['close_effort_mNm']<=boost<=200:
        raise ValueError('闭爪启动力矩必须为正常闭爪力矩至200mNm的整数')
    grip_target=c.get('grasp_target_feedback_mm',c['closed_feedback_mm'])
    if not np.isfinite(grip_target) or not c['closed_feedback_mm']<=grip_target<=c['closed_feedback_mm']+2.:
        raise ValueError('提手闭合目标必须在空爪零点以上2mm反馈范围内')
    if not .08 <= c['contact_min_nm'] < c['contact_max_nm'] < c['force_limit_nm'] <= .22:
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
        if type(value) is not int or not 1<=value<=30:
            raise ValueError('观察、接近、抬升、转运、释放及撤离速度必须为1–30%的整数')
    return c


def select_bag(objects, pixel, shape, masks=None):
    if pixel is not None:
        x, y = pixel
        if not (0 <= x < shape[1] and 0 <= y < shape[0]):
            raise ValueError('--pixel 超出本次图像范围')
    bags = [o for o in objects if o['category'] == 'takeout_bag'
            and o.get('frame_complete', True)]
    if masks is not None:
        # DINO sometimes labels the same handle as a second whole bag.
        # Require near-total mask overlap with an explicitly identified handle
        # of a much larger bag; never merge separate bags by box overlap alone.
        redundant=set()
        for i,small in enumerate(bags):
            sm=np.asarray(masks[small['mask_key']],bool);area=int(sm.sum())
            if not area:continue
            for j,parent in enumerate(bags):
                if i==j:continue
                pm=np.asarray(masks[parent['mask_key']],bool)
                if area>.35*pm.sum():continue
                for part in parent.get('parts',[]):
                    if part['kind']=='handle_material':
                        hm=np.asarray(masks[part['mask_key']],bool)
                        if (sm&hm).sum()/area>=.95:
                            redundant.add(i);break
        bags=[bag for i,bag in enumerate(bags) if i not in redundant]
    if pixel is not None:
        bags = [o for o in bags if o['bbox'][0] <= x <= o['bbox'][2]
                and o['bbox'][1] <= y <= o['bbox'][3]]
    if len(bags) != 1:
        raise RuntimeError(f'未找到唯一完整外卖袋（{len(bags)} 个）；需让袋体及提手完整入画')
    if bags[0]['mask_score'] < .7:
        raise RuntimeError('袋体分割质量不足')
    return bags[0]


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
    """Reject whole-bag masks and cropped straps; never fill handle holes."""
    mask = np.asarray(masks[part['mask_key']], bool).copy()
    if mask.shape != bagmask.shape or part['kind'] != 'handle_material':
        raise RuntimeError('无效的提手分割')
    if part['mask_score'] < .7 or part['score'] < .20:
        raise RuntimeError('提手分割置信度不足')
    ys, xs = np.where(mask)
    # A 5-pixel margin is too aggressive for this low-resolution observation:
    # the complete handle crown is legitimately only 2-4 pixels from the top.
    # Reject real truncation (multiple material pixels on the image boundary),
    # while tolerating a single SAM speckle on that boundary.
    edge_pixels=max(int(mask[0].sum()),int(mask[-1].sum()),
                    int(mask[:,0].sum()),int(mask[:,-1].sum()))
    if len(xs) < 12 or edge_pixels >= 2:
        raise RuntimeError('提手被画面裁切或实体像素不足')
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


def handle_pixels(frame, mask, pixel=None):
    if pixel is not None:return [pixel]
    rank=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    rank*=np.linspace(1.3,.7,rank.shape[0])[:,None]
    rank[~np.isfinite(frame['depth']) | (frame['depth']<=.05) | (frame['depth']>=1.2)]=0
    result=[]
    for _ in range(45):
        y,x=np.unravel_index(np.argmax(rank),rank.shape)
        if rank[y,x]<1.4:break
        result.append([int(x),int(y)])
        cv2.circle(rank,(int(x),int(y)),10,0,-1)
    return result


def measured_handle_candidates(frame,mask,T,score,pixel=None):
    candidates=[];errors=[];seen=set()
    for point in handle_pixels(frame,mask,pixel):
        x,y=point
        # The 10px suppression used for coverage can otherwise discard a
        # valid neighbouring patch when only its centre has mixed depth.
        offsets=[(0,0)] if pixel is not None else [(0,0),(-4,-4),(0,-4),(4,-4),(-4,0),(4,0),(-4,4),(0,4),(4,4)]
        for dx,dy in offsets:
            xy=(x+dx,y+dy)
            if xy in seen or not (0<=xy[0]<mask.shape[1] and 0<=xy[1]<mask.shape[0]) or not mask[xy[1],xy[0]]:continue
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
    uv=np.c_[xx,yy].astype(float);uv=uv[np.linalg.norm(uv-[x,y],axis=1)<=25.]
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


def measure_handle(frame, network, masks, pixel, c):
    bag = select_bag(network['objects'], pixel, frame['depth'].shape,masks)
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
    validated=[]
    for candidate in proposals:
        try:
            hp,_,_=masked_cloud(frame,masks[candidate['mask_key']],T)
            center = np.array(candidate['contact_surface_m'])
            pose = strap_contact_frame(frame,masks[candidate['mask_key']],T,candidate)
            band = local_strap_band(hp,center,pose)
            lo, hi = np.percentile(band[:, 1], [2, 98])
            width = float(hi-lo)
            if not .004 <= width <= c['actual_max_opening_m']-c['opening_margin_m']:
                raise RuntimeError('提手可见带宽不适合当前夹爪')
            # Centre between both visible edges, rather than on one strap edge.
            center += pose[:3, 1] * ((hi+lo)/2)
            pose[:3, 3] = center
            candidate.update(contact_surface_m=center.tolist(), T_base_contact=pose.tolist(),
                             visible_strap_width_m=width,
                             width_policy='local tangent and contiguous strap cross-section',
                             opening_reason='可见带宽仅用于姿态及初触上界；不当作压缩后的厚度',
                             both_handles_verified=False)
            validated.append(candidate)
        except RuntimeError as error:
            errors.append(str(error))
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
                     bag_id=bag['id'], body_mask_key=bag['mask_key'],
                     source_joint_deg=np.asarray(frame['joint_deg']).tolist(),
                     source_timestamp_s=float(frame['timestamp_s']),
                     coherent_body_fraction=coherent_fraction,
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
    publish(run, '正在识别外卖袋与提手实体…', snapshot=artifact+'.png', phase='detecting')
    network = client.analyze(run/(artifact+'.npz'), run/network_name, cancel)
    cv2.imwrite(str(run/detection_name), draw_detection(frame['color'], network['objects'], network['masks_path']))
    with np.load(network['masks_path'], allow_pickle=False) as z:
        masks = {k: z[k].copy() for k in z.files}
    g, mask = measure_handle(frame, network, masks, pixel, c)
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
        bodyobj = None
        if self.c.get('check_bag_body_robot_collision', True):
            margin = self.c['body_margin_m']
            extra = self.c['swing_margin_m'] if attached else 0.
            sag = self.c['maximum_sag_m'] if attached else 0.
            lo = body.min(0)-[margin+extra,margin+extra,margin+sag]
            hi = body.max(0)+[margin+extra,margin+extra,margin]
            bodyobj = fcl.CollisionObject(fcl.Box(*np.maximum(hi-lo,.008)), fcl.Transform((lo+hi)/2))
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
        for name, mesh in self.scene.meshes.items():
            tf = transforms[name]
            cached=getattr(self,'_robot_objects',{})
            obj=cached.get(name)
            if obj is None:obj=fcl.CollisionObject(mesh,fcl.Transform(tf[:3,:3],tf[:3,3]))
            else:obj.setTransform(fcl.Transform(tf[:3,:3],tf[:3,3]))
            # body_margin_m already contains the required static clearance.
            # Do not add another link/camera clearance outside that envelope.
            if bodyobj is not None and fcl.distance(obj, bodyobj)<=1e-6:
                raise RuntimeError('袋身包络碰撞：'+name)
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
        if allhandles is not None and fcl.distance(cam,allhandles)<.008:
            if experimental_handle_camera_contact(attached,contact,self.c):
                self.soft_contact_evidence['samples']+=1
                if len(self.soft_contact_evidence['examples'])<8:
                    self.soft_contact_evidence['examples'].append({
                        'link':'camera','joint_deg':np.asarray(q,float).tolist(),
                        'attached':True,'physical_contact_verified':False})
            else:
                raise RuntimeError('相机与提手净空不足 8 mm')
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
    """Use screenshot poses with the user-authorized inward J1 offset."""
    j1_command=float(c['fixed_j1_command_deg'])
    j1_tolerance=float(c['fixed_j1_allowed_error_deg'])
    if (not np.isfinite([j1_command,j1_tolerance]).all() or not 0<j1_tolerance<=1.5):
        raise ValueError('固定转角 J1 允许误差必须在 0–1.5° 内')
    targets=[]
    keys=('transfer_joint_rad',) if 'table_return' in c else ('transfer_joint_rad','release_joint_rad')
    for key in keys:
        values=np.asarray(c[key],float)
        if values.shape!=(6,) or not np.isfinite(values).all():
            raise ValueError(f'{key} 必须是六个有限弧度值')
        reference_j1=float(np.degrees(values[0]))
        if abs(j1_command-reference_j1)>j1_tolerance:
            raise ValueError(f'固定转角 J1 命令偏离图示参考值超过 {j1_tolerance:g}°')
        command=np.rint(np.degrees(values)*1000).astype(int)
        command[0]=round(j1_command*1000)
        check_targets(command.tolist())
        targets.append(command.astype(float)/1000)
    if 'table_return' in c:targets.append(None)  # Current bag geometry determines release IK.
    return targets


def configured_observation(c):
    """Return an optional absolute camera observation pose from screenshot radians."""
    if 'observe_joint_rad' not in c:
        return None
    values=np.asarray(c['observe_joint_rad'],float)
    if values.shape!=(6,) or not np.isfinite(values).all():
        raise ValueError('observe_joint_rad 必须是六个有限弧度值')
    command=np.rint(np.degrees(values)*1000).astype(int)
    # -2.618 is the screenshot's rounded representation of the -150°
    # slider endpoint, not a request to exceed it by 0.00035°.
    if abs(values[0]+2.618)<1e-9:command[0]=-150000
    check_targets(command.tolist())
    return command.astype(float)/1000


def plan_observation_reposition(current,c,cancel=lambda:None):
    """Check the one supported automatic route: six-axis zero to the new view."""
    from gbag_motion import check_boundary_feedback
    from go_zero import make_home_scene
    current=np.asarray(current,float);target=configured_observation(c)
    if target is None:raise ValueError('未配置六轴观察位')
    if current.shape!=(6,) or not np.isfinite(current).all():
        raise ValueError('当前关节反馈必须是六个有限值')
    check_boundary_feedback(np.rint(current*1000).astype(int).tolist())
    if max(abs(current))>.3:
        raise RuntimeError('自动前往新观察位只接受从六轴零位启动；请先执行 up0')
    path=np.linspace(current,target,max(2,int(np.ceil(max(abs(target-current))/.5))+1))
    scene=make_home_scene(c['actual_max_opening_m'],table_geometry=BoundedTable(c))
    checks=[]
    for q in path:
        cancel();problems=scene.check(q)['problems']
        if problems:
            raise RuntimeError('零位到新观察位的路径碰撞检查未通过：'+', '.join(problems))
        checks.append(q.tolist())
    return {'kind':'configured_absolute_observation','source':'user_screenshot',
            'start_deg':current.tolist(),'target_deg':target.tolist(),
            'path_deg':checks,'checked_opening_envelope_m':[0.,c['actual_max_opening_m']],
            'checks':['joint_limits','self_collision','bounded_table','camera_table'],
            'required_start':'six_axis_zero','motion_commanded':False}


def waypoint_report(c):
    """Offline robot-only endpoint checks; no camera, CAN or actuation."""
    from go_zero import make_home_scene
    scene=make_home_scene(c['actual_max_opening_m'],table_geometry=BoundedTable(c));scene.opening=0.
    rows=[]
    observation=configured_observation(c)
    observation_route={'status':'not_configured'}
    if observation is not None:
        pose=model_pose(observation,guard.CAL['robot_model'])
        rows.append({'name':'新观察位','joint_deg':observation.tolist(),
                     'source_joint_rad':c['observe_joint_rad'],
                     'tcp_m':(pose[:3,3]+pose[:3,:3]@np.array(c['tcp_m'])).tolist(),
                     'problems':scene.check(observation)['problems']})
        try:
            route=plan_observation_reposition(np.zeros(6),c)
            observation_route={'status':'clear','start_deg':route['start_deg'],
                               'target_deg':route['target_deg'],
                               'sample_count':len(route['path_deg']),
                               'checks':route['checks']}
        except RuntimeError as error:
            observation_route={'status':'blocked','error':str(error)}
    names=['目标：提袋位'];targets=[configured_waypoints(c)[0]]
    if c.get('release_after_transfer',True) and 'table_return' not in c:
        names.append('图二：释放目标');targets.append(configured_waypoints(c)[1])
    elif 'table_return' in c:
        spec=c['table_return']
        for key,label in (('approach_joint_deg','配置：上方位'),
                          ('release_joint_deg','配置：释放位'),
                          ('retreat_joint_deg','配置：撤离位')):
            if spec.get(key) is not None:
                if (key == 'release_joint_deg'
                        and spec.get('release_joint_policy')
                        == 'calibrated_seed_live_geometry'):
                    label = '配置：释放位求解种子'
                names.append(label);targets.append(np.asarray(spec[key],float))
    for name,q in zip(names,targets):
        pose=model_pose(q,guard.CAL['robot_model'])
        rows.append({'name':name,'joint_deg':q.tolist(),
                     'j1_reference_deg':float(np.degrees(c['transfer_joint_rad'][0])),
                     'j1_allowed_error_deg':c['fixed_j1_allowed_error_deg'],
                     'tcp_m':(pose[:3,3]+pose[:3,:3]@np.array(c['tcp_m'])).tolist(),
                     'problems':scene.check(q)['problems']})
    order=(['observe'] if observation is not None else [])+['grasp','lift','target']
    if 'table_return' in c:
        order+=['raise_clearance','turn_above_table','above_table',
                'lower_to_table','open','retreat']
    elif c.get('release_after_transfer',True):order+=['image_2','open']
    else:order+=['hold']
    blocked=any(row['problems'] for row in rows) or observation_route['status']=='blocked'
    return {'status':'blocked' if blocked else 'endpoints_clear',
            'waypoints':rows,'motion_commanded':False,
            'observation_route':observation_route,
            'table_workspace':c['table_workspace'],
            'scope':'桌沿边界、机器人及全开闭包络；执行前仍需本轮视觉目标与完整路径检查',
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


def require_waypoints_clear(c):
    report=waypoint_report(c)
    if report['status']=='blocked':
        reasons=[row['name']+'：'+', '.join(row['problems'])
                 for row in report['waypoints'] if row['problems']]
        if report['observation_route']['status']=='blocked':
            reasons.append(report['observation_route']['error'])
        raise BagPlanningFailure('固定目标未通过本机碰撞检查，未发送运动：'+'；'.join(reasons),report)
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
    # Exhaust the inverse-kinematics branches of the highest detected point
    # before moving down the handle.  A six-axis arm can have several remote
    # joint solutions for the same pad contact; one observation-pose seed is
    # not evidence that the measured top contact is unreachable.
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
    maximum=float(c.get('approach_j5_max_deg',70.))
    if np.max(values[:,4])>maximum:
        raise RuntimeError(f'J5 超过已验证接近范围 {maximum:g}°')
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
    detected_alternatives=g.get('grasp_candidates') or [g]
    alternatives=select_planning_candidates(
        detected_alternatives,c.get('planning_max_grasp_candidates',24))
    variants=ordered_grasp_variants(alternatives,c)
    progress({'message':('规划候选已分层：'
                         f'{len(detected_alternatives)} 个识别点选取 {len(alternatives)} 个空间代表，'
                         f'共 {len(variants)} 种姿态；优先检查接触约束 IK'),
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
            stage='image_1_endpoint';carry.check(qplace,0.,attached=True,contact=True)
            for opening in np.linspace(0,c['actual_max_opening_m'],15):
                check();stage='start_opening';scene.check(q,opening)
                stage='grasp_opening';scene.check(qgrasp,opening,contact=True)
            stage='approach_path';scene.path(q,qpre,c['actual_max_opening_m'],check)
            stage='insert_path';scene.path(qpre,qgrasp,c['actual_max_opening_m'],check,contact=True)
            last=qgrasp
            for target in poses:
                stage='lift_path';carry.path(last,target,0.,check,attached=True,contact=True)
                last=target
            stage='transfer_path'
            transfer_waypoints,transfer_search=plan_transfer_path(carry,last,qplace,check,
                configured_transfer_staging(c),
                c.get('transfer_max_detour_candidates_per_grasp',62),progress)
            release=None
            if release_after_transfer:
                stage='image_2_path';release=plan_fixed_release(qplace,scene,c,check)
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
                    'detected_grasp_candidate_count':len(detected_alternatives),
                    'planning_grasp_candidate_count':len(alternatives),
                    'planning_variant_count':len(variants),
                    'planning_budget_s':timeout_s,
                    'experimental_handle_base_contact':c.get('experimental_handle_base_contact',False),
                    'soft_contact_evidence':scene.soft_contact_evidence,
                    'planning_candidate_policy':'highest-first spatially diverse handle representatives',
                    'rigid_collision_path_step_deg':.5,
                    'soft_collision_path_step_deg':c.get('soft_collision_path_step_deg',.5),
                    'grasp_projected_width_m':projected_width,
                    'approach_j5_max_deg':j5_max,
                    'bag_transfer_model':{'type':'gravity_suspended_flexible_handle',
                        'horizontal_settle_deg':c['hang_settle_deg'],
                        'swing_margin_m':c['swing_margin_m']},
                    'arrival_landmarks':['pregrasp','grasp','lift']
                        +(['transfer_clearance'] if transfer_waypoints else [])+['target']
                        +(release.get('landmarks',['image_2']) if release is not None else []),
                    'release_after_transfer':release_after_transfer,
                    'source':'bottle_pick copied; handle geometry and compliant-bag guards replaced',
                    'rejected_candidates':errors,'candidate_rejection_details':rejections,'executable':False,
                    'requires_live_target_recheck':True,'requires_visual_lift_before_transfer':c.get('visual_lift_verification',True)}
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
    raise BagPlanningFailure(f'提手抓取完整路径未通过：已检查 {len(variants)} 个姿态组合；{summary}；详见 planning_failure.json',
        {'status':'no_feasible_path','candidate_count':len(variants),
         'detected_grasp_candidate_count':len(detected_alternatives),
         'planning_grasp_candidate_count':len(alternatives),
         'candidate_rejections':errors,'candidate_rejection_details':rejections,'elapsed_s':time.monotonic()-started,
         'motion_commanded':False})


from piper_gripper.bag import contact_evidence


class BagController(Controller):
    max_speed_percent=30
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
    def go(self,target,holding=None):
        from gbag_motion import stream_to_landmark
        previous=self.active_segment
        try:
            # Vision, IK and collision search can run longer than the 300 ms
            # feedback-health window. PiPER's first SDK getter afterwards may
            # still expose the last cached frames, so resynchronise at the one
            # common motion gateway before calculating or sending a trajectory.
            # This retries stale cache only; controller/drive faults still fail.
            self.require_fresh_feedback_after_pause(holding=holding)
            if self.smooth_motion_transitions:
                from motion_transitions import execute_route
                return execute_route(self,[target],holding=holding,label='bag_motion')
            # Streaming uses only strictly in-range commands, but an encoder
            # resting at a nominal boundary can report a few mdeg outside it.
            # Defer the hard feedback limit check just as Controller's endpoint
            # move does; gbag_motion applies a separate 300 mdeg feedback bound.
            self.endpoint_motion_active=True
            stream_to_landmark(self,target,holding)
            self.endpoint_motion_active=False
            # The stream has no intermediate arrival/stability test. Retain
            # the existing fresh ten-sample check only at this final landmark.
            return super().go(target,holding=holding)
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


def move_checked_route(arm,scene,targets,opening,holding=None,attached=False,contact=False,
                       *,speeds=None,contacts=None,label='bag_route',on_waypoint=None):
    """Certify one C2 route and stop only where the next task action needs it."""
    from motion_transitions import execute_route
    targets=list(targets)
    contacts=[contact]*len(targets) if contacts is None else list(contacts)
    previous=arm.pose_guard
    check=common.live_geometry_guard(arm,'geometry_bag_motion',
        lambda q:scene.check(q,opening,attached=attached,contact=contacts[-1]))
    arm.pose_guard=check
    try:
        result=execute_route(arm,targets,holding=holding,speeds=speeds,
            check_pose=lambda q,index:scene.check(q,opening,attached=attached,contact=contacts[index]),
            on_waypoint=on_waypoint,label=label)
        common.finish_geometry_confirmation(arm,'geometry_bag_motion',check,holding)
        return result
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


def execute(arm,frame,mask,g,plan,c,client,stage,geometry_worker=None):
    _,q,_=capture_target_recheck(arm,frame,mask,g,c)
    pose=np.array(plan['T_base_grasp_flange'])
    scene=geometry_worker.scene(g,c,pose) if geometry_worker is not None else BagScene(g,c,pose)
    for opening in np.linspace(0,c['actual_max_opening_m'],15):
        arm.cancel_check();scene.check(q,opening)
    arm.open_empty(c['open_feedback_mm'],effort_mNm=150,initial_effort_limit_nm=None,
                   require_arm_stationary=False)
    arm.require_open=True
    previous_speed=arm.speed;arm.speed=c['approach_speed_percent']
    try:
        if getattr(arm,'smooth_motion_transitions',False):
            move_checked_route(arm,scene,[plan['pregrasp_deg'],plan['grasp_deg']],
                c['actual_max_opening_m'],contacts=[False,True],label='bag_approach')
        else:
            move_checked(arm,scene,plan['pregrasp_deg'],c['actual_max_opening_m'])
            move_checked(arm,scene,plan['grasp_deg'],c['actual_max_opening_m'],contact=True)
    finally:arm.speed=previous_speed
    if stage=='approach':
        publish(arm.run,'已到提手夹持位，夹爪保持张开',phase='approached');return
    q=np.array(arm.state()['joints_mdeg'])/1000
    for opening in np.linspace(0,c['actual_max_opening_m'],15):
        arm.cancel_check();scene.check(q,opening,contact=True)
    arm.require_open=False
    width=(close_handle_direct(arm,q,g,c) if c.get('close_mode')=='direct' else close_handle(arm,q,g,c))
    return finish_after_close(arm,frame,mask,g,plan,c,client,q,width,scene)


def open_loop_lift_evidence(start_pose,lifted_pose,plan,c,tolerance_m=.0015):
    """Verify the held strap contact moved, not the freely rotating flange.

    Contact-constrained IK may rotate the wrist slightly during lift.  The
    flange origin then moves sideways even while the same point on the distal
    pad follows the intended vertical trajectory.  Use that physical pinch
    point for the execution check and retain the flange displacement only as
    diagnostic data.
    """
    start=np.asarray(start_pose,float);lifted=np.asarray(lifted_pose,float)
    if (start.shape!=(4,4) or lifted.shape!=(4,4) or not np.isfinite(start).all()
            or not np.isfinite(lifted).all() or not np.isfinite(tolerance_m)
            or not .0005<=tolerance_m<=.003):
        raise RuntimeError('抬升执行复核输入无效')
    pad_x=float(plan.get('grasp_pad_x_offset_m',0.))
    insert=float(plan.get('handle_insert_m',c['handle_insert_m']))
    local_contact=np.asarray(c['tcp_m'],float)-np.array([pad_x,0.,insert])
    start_contact=start[:3,3]+start[:3,:3]@local_contact
    lifted_contact=lifted[:3,3]+lifted[:3,:3]@local_contact
    contact_displacement=lifted_contact-start_contact
    flange_displacement=lifted[:3,3]-start[:3,3]
    reports=plan.get('lift_contact_constrained_ik') or []
    target_lift=float(reports[-1]['contact_lift_m']
                      if reports and 'contact_lift_m' in reports[-1] else c['lift_m'])
    vertical_error=abs(float(contact_displacement[2])-target_lift)
    horizontal_drift=float(np.linalg.norm(contact_displacement[:2]))
    vertical_tolerance=float(c.get('open_loop_lift_vertical_tolerance_m',tolerance_m))
    evidence={'status':'open_loop_lift_completed',
              'grasp_contact_displacement_m':contact_displacement.tolist(),
              'flange_displacement_m':flange_displacement.tolist(),
              'target_contact_lift_m':target_lift,
              'vertical_error_m':vertical_error,
              'horizontal_drift_m':horizontal_drift,
              'tolerance_m':float(tolerance_m),
              'vertical_tolerance_m':vertical_tolerance,
              'horizontal_tolerance_m':float(tolerance_m),
              'gripper_hold_feedback_required':True,
              'visual_lift_verification':False,
              'policy':'held_pad_contact_motion_then_transfer'}
    if vertical_error>vertical_tolerance or horizontal_drift>tolerance_m:
        error=RuntimeError('夹持点抬升位移未达到目标，未执行转角')
        error.lift_evidence={**evidence,'status':'open_loop_lift_motion_rejected'}
        raise error
    return evidence


def finish_after_close(arm,frame,mask,g,plan,c,client,q,width,scene):
    start=model_pose(q,guard.CAL['robot_model'])
    scene.grasp=start;scene.g={**g,'grasp_j1_deg':float(q[0])}
    lift_reference=None
    if c.get('visual_lift_verification',True) and client is not None:
        lift_reference=capture_lift_reference(arm,client,g,c,width)
        start=model_pose(lift_reference[2],guard.CAL['robot_model'])
        scene.grasp=start
    arm.event('lifting',f"闭合完成，按 {c['lift_speed_percent']}% 连续抬升")
    carry=scene.swept(release_sliding_contact=True)
    targets=plan['lift_deg']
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
            for target in targets[1:]:move_checked(arm,carry,target,0.,width,True,True)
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
        try:move_checked(arm,carry,targets[-1],0.,width,True,True)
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
        lifted=np.array(arm.state(holding=width)['joints_mdeg'])/1000
        try:
            evidence=open_loop_lift_evidence(
                start,model_pose(lifted,guard.CAL['robot_model']),plan,c)
        except RuntimeError as error:
            if hasattr(error,'lift_evidence'):
                write_json(arm.run/'lift_check_failure.json',error.lift_evidence)
            raise
        write_json(arm.run/'lift_check.json',evidence)
    arm.state(holding=width)
    detours=plan.get('transfer_waypoints_deg',[])
    if (getattr(arm,'smooth_motion_transitions',False) and 'table_return' in c
            and c.get('release_after_transfer',True)):
        from gbag_table_return import finish
        return finish(arm,{**g,'grasp_j1_deg':float(q[0])},c,plan,width,scene,start,
                      prefix_waypoints=[*detours,plan['place_deg']])
    arm.event('transferring',('抬升完成，经安全避让点连续运动至图一固定目标'
              if detours else '抬升完成，连续运动至图一固定目标'))
    previous_speed=arm.speed;arm.speed=c.get('transfer_speed_percent',arm.speed)
    try:
        if getattr(arm,'smooth_motion_transitions',False):
            move_checked_route(arm,carry,[*detours,plan['place_deg']],0.,width,True,True,
                               label='bag_transfer')
        else:
            for target in [*detours,plan['place_deg']]:
                move_checked(arm,carry,target,0.,width,True,True)
    finally:arm.speed=previous_speed
    actual=np.array(arm.state(holding=width)['joints_mdeg'])/1000
    if max(abs(actual-np.array(plan['place_deg'])))>.3:
        suffix='，未进入图二' if c.get('release_after_transfer',True) else ''
        raise RuntimeError('提袋目标六轴未到位'+suffix)
    write_json(arm.run/'transfer_waypoint.json',{'source':'user_image_1',
               'target_deg':plan['place_deg'],'actual_deg':actual.tolist(),
               'transfer_waypoints_deg':detours,
               'transfer_path_search':plan.get('transfer_path_search',{'method':'legacy_direct'})})
    if not c.get('release_after_transfer',True):
        deadline=time.monotonic()+c['hold_seconds']
        while time.monotonic()<deadline:
            arm.cancel_check();arm.state(holding=width);arm.wait(.05)
        result={'status':'gbag_target_reached_holding','lift':evidence,
                'j1_delta_deg':float(actual[0]-q[0]),
                'target_deg':plan['place_deg'],'actual_deg':actual.tolist(),
                'released':False,'sequence':['grasp','lift','target','hold'],
                'hold_verified_seconds':c['hold_seconds'],
                'state':arm.state(holding=width),'gripper':telemetry(arm)}
        write_json(arm.run/'result.json',result)
        publish(arm.run,'已到达新目标位并保持夹紧；未张爪、未执行旧释放段',phase='complete')
        return result
    if 'table_return' in c:
        from gbag_table_return import finish
        return finish(arm,{**g,'grasp_j1_deg':float(q[0])},c,plan,width,scene,start)
    tilt=plan['release_tilt'];sweep=scene.swept(release_sliding_contact=True)
    arm.event('tilting_release','图一已到位，连续运动至图二固定目标')
    previous_speed=arm.speed;arm.speed=c.get('release_speed_percent',1)
    try:move_checked(arm,sweep,tilt['target_deg'],0.,width,True,True)
    finally:arm.speed=previous_speed
    tilted=np.array(arm.state(holding=width)['joints_mdeg'])/1000
    tilted_pose=model_pose(tilted,guard.CAL['robot_model'])
    actual_pitch=float(np.degrees(np.arcsin(np.clip(-tilted_pose[2,2],-1,1))))
    if max(abs(tilted-np.array(tilt['target_deg'])))>.3:
        raise RuntimeError('图二六轴目标未到位，未松爪')
    sweep.check(tilted,0.,attached=True,contact=True)
    write_json(arm.run/'release_tilt.json',{'planned':tilt,'actual_deg':tilted.tolist(),'actual_pitch_deg':actual_pitch})
    arm.event('releasing','图二已到位，张爪释放外卖袋')
    released=arm.open_empty(c['open_feedback_mm'],effort_mNm=150,initial_effort_limit_nm=None,
                            require_arm_stationary=False)
    result={'status':'gbag_transfer_release_completed','lift':evidence,'j1_delta_deg':float(actual[0]-q[0]),
            'released_opening_feedback_mm':released,'physical_release_visually_verified':False,
            'release_pitch_deg':actual_pitch,'sequence':['image_1','image_2','open'],
            'state':arm.state(),'gripper':telemetry(arm)}
    write_json(arm.run/'result.json',result)
    try:
        after,_=arm.capture();save_frame(arm.run,'after_release',after)
        result['release_image']='after_release.png'
    except RuntimeError as error:
        result['release_image_error']=str(error)
    write_json(arm.run/'result.json',result)
    publish(arm.run,'闭合、抬升、转角与张爪指令流程完成',phase='complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--check-waypoints',action='store_true',help='仅离线核对配置的观察位和固定关节目标，不连接硬件')
    p.add_argument('--auto-observe',action='store_true',help='从六轴零位运动到配置的绝对观察位；旧配置仍仅调整 J5')
    p.add_argument('--stage',choices=['observe','approach','grasp'],default='grasp')
    p.add_argument('--pixel',type=int,nargs=2,metavar=('X','Y'),help='选择提手实体像素，孔洞不接受')
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--speed',type=int,choices=range(1,31),help='覆盖全流程机械臂速度（任务配置最高30%%）')
    p.add_argument('--turn-speed',type=int,choices=range(1,31),help='仅覆盖转运与释放速度（任务配置最高30%%）')
    p.add_argument('--planning-timeout',type=float,default=30.)
    p.add_argument('--no-planning-timeout',action='store_true',
                   help='规划按有限候选搜完结束；保留取消和进程无响应检测')
    p.add_argument('--experimental-handle-base-contact',action='store_true',
                   help='试验：允许已夹持提手接触夹爪基座；接近、袋身、相机和桌面检查保留')
    p.add_argument('--motion',choices=['smooth'],default='smooth',help='连续运动，仅在阶段目标点确认到位')
    p.add_argument('--no-view',action='store_true')
    p.add_argument('--replay',type=Path,help='离线 RGB-D npz，仅识别规划，禁止执行')
    a=p.parse_args();c=load_config(a.config)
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
        try:require_waypoints_clear(c)
        except BagPlanningFailure as error:
            print(str(error));return 2
    stop,run=context('gbag');client=VisionClient();camera=None;viewer=None;arm=None;geometry_worker=None
    write_json(run/'effective_config.json',c)
    if c.get('experimental_handle_base_contact'):
        print('试验模式：已夹持提手与夹爪基座的预测接触将记录并允许；筐子未建模。',flush=True)
    if planning_timeout is None:
        print('规划无总时限：有限候选搜完结束，STOP/Ctrl-C 仍可取消。',flush=True)
    def cancel():
        if stop.is_set() or (run/'STOP').exists():raise StopRequested('已停止 gbag 任务')
    progress_time=[-float('inf')]
    def replay_progress(update):
        now=time.monotonic()
        if update.get('force') or now-progress_time[0]>=5.:
            print(update['message'],flush=True);progress_time[0]=now
    try:
        check_calibration()
        if a.replay:
            with np.load(a.replay,allow_pickle=False) as z:frame={k:z[k].copy() for k in z.files}
            g,_=recognize(frame,run,client,c,a.pixel,cancel)
            plan=plan_pick(np.array(frame['joint_deg']),g,c,cancel,planning_timeout,
                           progress=replay_progress)
            write_json(run/'plan.json',plan);print('离线识别规划完成，未连接硬件');return
        require_desktop_closed()
        from gbag_geometry_worker import GeometryWorker
        geometry_worker=GeometryWorker(cancel)
        camera=CameraSource();viewer=Viewer(run,stop,not a.no_view)
        arm=BagController(camera,stop,run,c['observe_speed_percent'],motion=a.motion,config=c)
        viewer.start();camera.start();deadline=time.monotonic()+15
        while True:
            cancel()
            try:camera.health();break
            except RuntimeError:
                if getattr(camera,'failed',False) or time.monotonic()>deadline:raise RuntimeError(camera.error)
                time.sleep(.1)
        with arm.connection():
            try:
                frame,q=arm.capture();save_frame(run,'initial',frame)
                observation=configured_observation(c)
                if a.execute and a.auto_observe and observation is not None and max(abs(q-observation))>.3:
                    from bottle_pick import observation_gripper
                    observation_gripper(arm,run,'gbag_observe',
                        closed_preload_limit_nm=c['carry_force_limit_nm'],
                        closed_preload_max_opening_mm=c['grasp_target_feedback_mm']+1.)
                    viewplan=plan_observation_reposition(q,c,arm.cancel_check)
                    write_json(run/'observe_plan.json',viewplan)
                    from go_zero import make_home_scene
                    viewscene=make_home_scene(c['actual_max_opening_m'],table_geometry=BoundedTable(c))
                    def guard_view(angles):
                        problems=viewscene.check(angles)['problems']
                        if problems:raise RuntimeError('新观察位终点碰撞：'+', '.join(problems))
                    previous_guard=arm.pose_guard;arm.pose_guard=guard_view
                    try:arm.go(observation)
                    finally:arm.pose_guard=previous_guard
                    frame,q=arm.capture()
                elif a.execute and a.auto_observe and observation is None and q[4]>c['observe_j5_deg']+.2:
                    from bottle_pick import observation_gripper
                    check_view_region(q)
                    observation_gripper(arm,run,'gbag_observe',
                        closed_preload_limit_nm=c['carry_force_limit_nm'],
                        closed_preload_max_opening_mm=c['grasp_target_feedback_mm']+1.)
                    target=q.copy();target[4]=c['observe_j5_deg'];check_view_region(target)
                    viewplan=geometry_worker.call('probe',frame,target,observation_reposition=True)
                    write_json(run/'observe_plan.json',viewplan)
                    arm.go(target);frame,q=arm.capture()
                if observation is not None and max(abs(q-observation))>.3:
                    raise RuntimeError('当前六轴不在配置的新观察位；请从零位使用 --execute --auto-observe，或先手动到位')
                if a.stage=='observe':save_frame(run,'observation',frame);print('观察图已保存');return
                g,mask=recognize(frame,run,client,c,a.pixel,arm.cancel_check)
                publish(run,'正在检查提手接近、抬升及转角路径',phase='planning')
                first_geometry=g;first_frame=frame
                reasons=adaptive_second_view_reasons(frame,g,c) if a.execute else []
                first_view_readiness=first_view_planning_readiness(frame,g,c)
                plan=None;initial_error=None
                # Edge proximity alone is only a reason to prefer another
                # observation.  If all measured handle material is still in
                # frame and its RGB-D fit is reliable, first try the complete
                # single-view path. A successful path avoids both extra motion
                # and a second SAM mask that can introduce new edge leakage.
                if not reasons or first_view_readiness['ready']:
                    if reasons:
                        publish(run,'第一视角提手完整且深度可靠，先直接规划；失败时才追加观察',
                                phase='planning')
                    try:plan=geometry_worker.plan(q,g,c,planning_timeout)
                    except BagPlanningFailure as error:
                        initial_error=error
                        reasons=(adaptive_second_view_reasons(frame,g,c,error)
                                 if a.execute else [])
                        if not reasons:raise
                        write_json(run/'initial_planning_failure.json',error.planning_report)
                if plan is not None:
                    plan['first_view_planning']=first_view_readiness
                    reasons=[]
                if reasons:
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
                    if np.max(abs(second_q-target))>.3:
                        raise RuntimeError('第二观察位关节未到位，未重新识别或抓取')
                    viewplan['actual_joint_deg']=second_q.tolist()
                    write_json(run/'adaptive_second_view_plan.json',viewplan)
                    second_geometry,second_mask=recognize(second_frame,run,client,c,None,
                        arm.cancel_check,artifact='observed_view2')
                    g,multiview=fuse_multiview_geometry(first_geometry,second_geometry,c)
                    frame,mask,q=second_frame,second_mask,second_q
                    viewplan['fresh_sam_completed']=True
                    write_json(run/'adaptive_second_view_plan.json',viewplan)
                    write_json(run/'multiview_evidence.json',multiview)
                    write_json(run/'geometry.json',g)
                    publish(run,'两视角提手三维位置一致，重新规划完整路径',
                            snapshot='observed_view2_preview.png',phase='planning')
                    plan=geometry_worker.plan(q,g,c,planning_timeout)
                    plan['adaptive_second_view']=viewplan
                    plan['multiview_evidence']=multiview
                if plan is None:
                    if initial_error is not None:raise initial_error
                    raise RuntimeError('抓取规划没有产生可执行结果')
                write_json(run/'geometry.json',g);write_json(run/'plan.json',plan)
                if not a.execute:
                    publish(run,'提手识别与路径检查完成；未发送运动指令',phase='plan_ready');return
                execute(arm,frame,mask,g,plan,c,client,a.stage,geometry_worker)
            except Exception as error:fail(arm,error);raise
    except Exception as error:
        if not (run/'ERROR.json').exists():write_json(run/'ERROR.json',{'error':str(error),'time':time.time()})
        if hasattr(error,'planning_report'):write_json(run/'planning_failure.json',error.planning_report)
        publish(run,'停止：'+str(error),error=not isinstance(error,StopRequested),phase='stopped')
        if not isinstance(error,StopRequested):raise
        return 130
    finally:
        if geometry_worker is not None:geometry_worker.close()
        client.close()
        if viewer:viewer.finish()
        if camera:
            camera.quit.set()
            if camera.thread:camera.thread.join(timeout=12)


if __name__=='__main__':raise SystemExit(main())
