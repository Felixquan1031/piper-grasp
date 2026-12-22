#!/usr/bin/env python3
"""Experimental RGB-D bottle pick: detect, plan, approach, close, short lift.

Default is a live preview without any motion. --execute is an explicit hardware
command. Intended for ONE upright light bottle in a cleared workspace.
"""
import argparse
import copy
import itertools
import json
import shutil
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

# GPU/bridge helpers import bottle_pick at runtime. A CLI execution must share
# that module, so their PlanningFailure is caught by this entry's retry logic.
if __name__=='__main__':
    sys.modules['bottle_pick']=sys.modules[__name__]

import common
from piper_gripper.channel import telemetry
from piper_gripper.resume import check_unloaded
from piper_gripper import Close, channel
from common import *
from bottle_controller import (BottleController as Controller, SynchronizedBottleController,
                               fresh_bottle_state, MAX_JOINT_SPEED_PERCENT, zero_view_speed_limit,
                               PathRecoveryGuard, PATH_TOLERANCE_DEG,
                               endpoint_checks_only, stream_bottle_fixed_time,
                               BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR, go_bottle_observation)
from bottle_perception import measure_scene, BottleGeometryError, geometry_observation_retryable
from bottle_target_selection import select_bottle_target, BottleSelectionError
from bottle_obstacles import (build_bottle_obstacles,scene_obstacles,approach_geometry,
                              apply_scene_obstacle_policy)
from bottle_planning import grasp_candidates,solve_ik,object_transform
from multiclass_client import VisionClient
from multiclass_grasp import masked_cloud
from grasp_camera import CameraSource
from high_table_task import stage as table_stage
from grasp_engine import stationary_image_check
from eye_in_hand_toolkit.joint_model import model_pose
from joint_response_probe import plan_probe
from j1_sweep_test import ObservationReposition
from observation_tilt import check_view_region
from visualization import Viewer,publish,draw_detection
from grasp_visibility import rank_candidates as rank_visible_candidates
from grasp_preference import rank_middle_candidates

CONFIG=Path(__file__).with_name('config.json')
VIEW_RETRY_DEGREES=20.
HEIGHT_ENVELOPE_METHODS=('rgb_mask_cylinder_height_envelope','multiview_rgb_height_envelopes')
# Retain the legacy feedback-paced approach's measured J2/J3 headroom.
# The current fixed-time approach uses the selectable factor, default 1.0.
BOTTLE_APPROACH_TRAJECTORY_SPEED_FACTOR=.60
# Keep the restored 25 Hz command cadence. Endpoint-only mode reads health
# at this cadence without geometry calculations or feedback-based pacing.
BOTTLE_APPROACH_COMMAND_PERIOD_S=.04
BOTTLE_PLANNING_CLEARANCE_M=.020
BOTTLE_RUNTIME_CLEARANCE_TOLERANCE_M=.005
BOTTLE_CAPTURE_DEFAULTS={
    'stability_gate_enabled':False,
    'consensus_frames':2,
    'max_attempts':6,
    'max_j6_span_mdeg':320.,
    'max_image_motion_median_px':.50,
    'max_image_motion_p90_px':.90,
    'max_radius_spread_m':.001,
    'max_axis_spread_deg':2.,
    'max_bottom_spread_m':.004,
    'max_height_spread_m':.008,
}


class BottleCaptureUnstableError(RuntimeError):
    """The RGB-D sample is too mobile for bottle geometry fitting."""
    def __init__(self,report):
        self.report=report
        super().__init__('瓶子采图未达到几何测量所需的静止条件')


def bottle_capture_settings(config):
    """Validate the bottle-specific capture/consensus policy."""
    raw=config.get('bottle_capture',{})
    if not isinstance(raw,dict):
        raise ValueError('瓶子采图配置必须是对象')
    out={**BOTTLE_CAPTURE_DEFAULTS,**raw}
    frames=out['consensus_frames'];attempts=out['max_attempts']
    if isinstance(frames,bool) or not isinstance(frames,int) or not 2<=frames<=3:
        raise ValueError('瓶身几何共识采图数量必须为2–3帧')
    if isinstance(attempts,bool) or not isinstance(attempts,int) or not frames<=attempts<=12:
        raise ValueError('瓶子采图最大尝试次数必须覆盖共识帧数且不超过12次')
    for key,low,high in (
            ('max_j6_span_mdeg',0.,400.),('max_image_motion_median_px',.05,1.),
            ('max_image_motion_p90_px',.10,2.5),('max_radius_spread_m',.0001,.005),
            ('max_axis_spread_deg',.1,8.),('max_bottom_spread_m',.0005,.020),
            ('max_height_spread_m',.001,.040)):
        value=out[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or not low<=value<=high:
            raise ValueError(f'瓶子采图参数 {key} 超出范围')
    if out['max_image_motion_median_px']>=out['max_image_motion_p90_px']:
        raise ValueError('瓶子图像运动中位数门限必须小于 P90 门限')
    return out


def validate_bottle_capture_frame(frame,config,*,require_metadata=False):
    """Reject borderline moving frames before they contaminate depth fitting."""
    settings=bottle_capture_settings(config)
    span=frame.get('joint_span_mdeg');motion=frame.get('capture_image_motion_px')
    if span is None or motion is None:
        if require_metadata:
            raise BottleCaptureUnstableError({'reason':'missing_capture_stability_metadata'})
        return {'status':'metadata_unavailable'}
    span=np.asarray(span,float);motion=np.asarray(motion,float)
    if span.shape!=(6,) or motion.shape!=(2,) or not np.isfinite(span).all() or not np.isfinite(motion).all():
        raise BottleCaptureUnstableError({'reason':'invalid_capture_stability_metadata',
                                          'joint_span_mdeg':span.tolist(),'image_motion_px':motion.tolist()})
    report={'status':'rejected' if (span[5]>settings['max_j6_span_mdeg']
                                    or motion[0]>settings['max_image_motion_median_px']
                                    or motion[1]>settings['max_image_motion_p90_px']) else 'accepted',
            'joint_span_mdeg':span.tolist(),'image_motion_px':motion.tolist(),
            'limits':{'j6_span_mdeg':settings['max_j6_span_mdeg'],
                      'image_median_px':settings['max_image_motion_median_px'],
                      'image_p90_px':settings['max_image_motion_p90_px']}}
    if report['status']!='accepted':
        report['violations']=[]
        if span[5]>settings['max_j6_span_mdeg']:report['violations'].append('j6_span')
        if motion[0]>settings['max_image_motion_median_px']:report['violations'].append('image_median')
        if motion[1]>settings['max_image_motion_p90_px']:report['violations'].append('image_p90')
        raise BottleCaptureUnstableError(report)
    return report


def capture_bottle_observation_set(arm,initial,initial_q,config,stop):
    """Collect several stable same-pose RGB-D frames before bottle fitting."""
    settings=bottle_capture_settings(config)
    if not settings['stability_gate_enabled']:
        arm.cancel_check()
        report={'stability_gate_enabled':False,'mode':'single_frame',
                'required_frames':1,'accepted_frames':1,'attempts':[],
                'motion_commanded':False}
        if 'capture_stability_checked' in initial:
            report.update(stability_checked=bool(initial['capture_stability_checked']),
                          raw_frame_count=int(initial['capture_frame_count']),
                          capture_policy=str(initial['capture_policy']))
        if getattr(arm,'run',None) is not None:write_json(arm.run/'bottle_capture_quality.json',report)
        return initial,[],np.asarray(initial_q,float),report
    accepted=[];attempts=[];pending=(initial,np.asarray(initial_q,float))
    anchor_q=None
    for attempt in range(settings['max_attempts']):
        arm.cancel_check()
        frame,q=pending;pending=None
        try:
            quality=validate_bottle_capture_frame(frame,config,require_metadata=True)
            q=np.asarray(q,float)
            if anchor_q is None:anchor_q=q.copy()
            elif np.max(abs(q-anchor_q))>.20:
                raise BottleCaptureUnstableError({'reason':'joint_pose_changed_between_consensus_frames',
                                                  'anchor_joint_deg':anchor_q.tolist(),'current_joint_deg':q.tolist()})
            accepted.append((frame,q.copy(),quality))
        except BottleCaptureUnstableError as error:
            attempts.append({'attempt':attempt+1,**error.report})
        else:
            attempts.append({'attempt':attempt+1,**quality})
        if len(accepted)>=settings['consensus_frames']:break
        arm.wait(.25)
        pending=arm.capture()
    report={'required_frames':settings['consensus_frames'],'accepted_frames':len(accepted),
            'attempts':attempts,'motion_commanded':False}
    if getattr(arm,'run',None) is not None:write_json(arm.run/'bottle_capture_quality.json',report)
    if len(accepted)<settings['consensus_frames']:
        raise RuntimeError('瓶子连续采图未达到稳定共识帧数；请停止机械臂余振后重试：'
                           +'; '.join(','.join(row.get('violations',[])) for row in attempts if row.get('violations')))
    primary=accepted[0]
    return primary[0], [row[0] for row in accepted[1:]], primary[1], report


def bottle_geometry_consensus(geometries,config):
    """Require repeated same-view fits to agree before using bottle geometry."""
    settings=bottle_capture_settings(config)
    if len(geometries)<2:
        raise BottleGeometryError('同一观察位有效瓶身几何不足两组，不能形成深度共识',
                                  reason_code='geometry_consensus_insufficient',retryable=True)
    radii=np.asarray([g['radius_m'] for g in geometries],float)
    axes=np.asarray([g['axis'] for g in geometries],float);axes/=np.linalg.norm(axes,axis=1)[:,None]
    bottoms=np.asarray([g['bottom_center_m'] for g in geometries],float)
    heights=np.asarray([g['height_m'] for g in geometries],float)
    axis_reference=axes[0]
    axis_angles=np.degrees(np.arccos(np.clip(axes@axis_reference,-1,1)))
    bottom_center=np.median(bottoms,axis=0)
    report={'frame_count':len(geometries),'radius_spread_mm':float(np.ptp(radii)*1000),
            'axis_spread_deg':float(np.max(axis_angles)),
            'bottom_spread_mm':float(np.max(np.linalg.norm(bottoms-bottom_center,axis=1))*1000),
            'height_spread_mm':float(np.ptp(heights)*1000),
            'limits':{'radius_spread_mm':settings['max_radius_spread_m']*1000,
                      'axis_spread_deg':settings['max_axis_spread_deg'],
                      'bottom_spread_mm':settings['max_bottom_spread_m']*1000,
                      'height_spread_mm':settings['max_height_spread_m']*1000}}
    violations=[]
    if report['radius_spread_mm']>report['limits']['radius_spread_mm']:violations.append('radius')
    if report['axis_spread_deg']>report['limits']['axis_spread_deg']:violations.append('axis')
    if report['bottom_spread_mm']>report['limits']['bottom_spread_mm']:violations.append('bottom')
    if report['height_spread_mm']>report['limits']['height_spread_mm']:violations.append('height')
    if violations:
        raise BottleGeometryError('同一观察位多帧瓶身几何不一致：'+','.join(violations),
                                  reason_code='geometry_consensus_inconsistent',
                                  diagnostics={**report,'violations':violations},retryable=True)
    return report


def open_bottle_gripper(arm, config, *, release=False, require_arm_stationary=False):
    """Open with bounded command effort and verified position feedback.

    Measured effort during opening is telemetry, not a contact verdict. The
    20261005_155906 run advanced normally before the shared 0.22 Nm single-
    sample trip interrupted it. Use this policy for preparation and release,
    including continuation/reset paths; closure and loaded motion keep their
    separate contact/holding checks.
    """
    return arm.open_empty(config['open_feedback_mm'],
                          effort_mNm=100 if release else 200,
                          initial_effort_limit_nm=None,
                          require_arm_stationary=require_arm_stationary,release=release)


class NoBottleDetected(RuntimeError):
    """Only an empty semantic bottle detection can trigger a view retry."""


class BottleGeometryFailure(RuntimeError):
    """Measured target exists, but geometry needs more independent evidence."""
    def __init__(self,measurement,frame,mask,selected):
        self.measurement=measurement
        self.frame,self.mask,self.selected=frame,mask,selected
        rejected=measurement.get('rejected',[])
        self.retryable=bool(rejected and not measurement.get('objects')
                            and all(item.get('retryable',False) for item in rejected))
        reasons='；'.join(dict.fromkeys(item['reason'] for item in rejected))
        super().__init__('瓶体几何未通过：'+(reasons or '没有唯一可用的三维目标'))


class ActivePerceptionTimeout(RuntimeError):
    """The bounded observation budget expired; never retry this as geometry."""


class ObjectConsistencyError(RuntimeError):
    def __init__(self,evidence):
        self.vision_evidence=evidence
        limits=evidence['limits_mm']
        super().__init__(f"瓶子视觉复核未通过：中位误差 {evidence['median_error_mm']:.3f} mm"
                         f"（上限 {limits['median']:.3f}），P90 {evidence['p90_error_mm']:.3f} mm"
                         f"（上限 {limits['p90']:.3f}），匹配 {evidence['matched_points']} 点；"
                         '详细偏差已保存到 ERROR.json')


class PlanningFailure(RuntimeError):
    def __init__(self,message,report):
        self.planning_report=report
        super().__init__(message)


class BottleTargetRejected(RuntimeError):
    """A target-specific acceptance failure; never a stop or device failure."""
    def __init__(self,message,reason_code,phase='geometry'):
        self.reason_code,self.phase=reason_code,phase
        super().__init__(message)


class BottleTargetSearch:
    """One captured scene, one network result, nearest-first target attempts.

    This object contains no hardware APIs. Changing the observed frame resets
    instance identities; a planning rejection can only advance within the same
    frozen scene, before any opening or grasp command is sent.
    """
    def __init__(self):
        self.frame=None
        self.view_reference=None
        self.independent_observation_used=False
        self.recover_geometry_before_next_target=False
        self.cancel_check=lambda:None

    def matches(self,frame):
        return (self.frame is frame and self.timestamp==frame.get('timestamp_s')
                and np.array_equal(self.joint_deg,frame.get('joint_deg')))

    def initialize(self,frame,network,extra_frames,config,pixel):
        self.frame=None
        with np.load(network['masks_path'],allow_pickle=False) as archive:
            masks={key:archive[key].copy() for key in archive}
        bottles=[obj for obj in network['objects'] if obj['category']=='bottle']
        if self.view_reference is not None:
            from bottle_multiview import select_associated_bottle
            selected,association=select_associated_bottle(
                self.view_reference,frame,bottles,masks,guard.CAL,cancel=self.cancel_check)
            _,_,report=select_bottle_target(frame,[selected],masks,policy='single')
            report.update(policy='active_view_locked',association=association,
                          detected_bottle_count=len(bottles))
        else:
            selected,_,report=select_bottle_target(frame,bottles,masks,
                policy=config.get('bottle_target_selection','nearest'),pixel=pixel)
        ordered=sorted(report['candidates'],key=lambda row:
            float('inf') if row['distance_m'] is None else row['distance_m'])
        keys=([row['mask_key'] for row in ordered if row['distance_m'] is not None]
              if report['policy']=='nearest' and len(bottles)>1 else [selected['mask_key']])
        self.choices=[next(obj for obj in bottles if obj['mask_key']==key) for key in keys]
        self.network,self.masks,self.base_report=network,masks,report
        self.bottles=bottles;self.index=0;self.attempts=[]
        self.observations=[frame]+list(extra_frames or [])
        self.timestamp=copy.deepcopy(frame.get('timestamp_s'))
        self.joint_deg=copy.deepcopy(frame.get('joint_deg'))
        self.frame=frame

    def adopt(self,other):
        """Continue planning against the accepted fresh view's target search."""
        self.__dict__=other.__dict__.copy()

    def current(self):
        selected=self.choices[self.index]
        return selected,self.masks[selected['mask_key']].copy()

    def record(self,status,phase,reason=None,**details):
        selected=self.choices[self.index];key=selected['mask_key']
        row=next((row for row in self.attempts if row['mask_key']==key),None)
        if row is None:
            entry=next(row for row in self.base_report['candidates'] if row['mask_key']==key)
            row={'id':entry['id'],'mask_key':key,'distance_m':entry['distance_m']}
            self.attempts.append(row)
        row.update(status=status,phase=phase,**details)
        if reason is not None:row['reason']=str(reason)

    def advance(self):
        if self.base_report['policy']!='nearest' or self.index+1>=len(self.choices):return False
        self.index+=1
        return True

    def report(self,status):
        selected=self.choices[self.index]
        entry=next(row for row in self.base_report['candidates'] if row['mask_key']==selected['mask_key'])
        return {**self.base_report,'selected_id':entry['id'],
                'independent_observation_used':self.independent_observation_used,
                'selected_mask_key':entry['mask_key'],'selected_bbox':entry['bbox'],
                'selected_distance_m':entry['distance_m'],'status':status,
                'attempts':copy.deepcopy(self.attempts),'motion_commanded':False,
                'acceptance_policy':('nearest_fully_feasible' if self.base_report['policy']=='nearest'
                                     else 'explicit_target_locked')}


class ObjectAssociationError(RuntimeError):
    def __init__(self,report):
        self.association_evidence=report
        super().__init__('已验证目标与当前深度前景无法唯一关联，停止接近：'
                         f"有效连通块 {len(report['components'])}，"
                         f"主体重叠占比 {100*report['dominant_overlap_fraction']:.1f}%（要求至少 95%）")


def configured_lift_speed(c):
    speed=c.get('lift_speed_percent',9)
    if isinstance(speed,bool) or not isinstance(speed,int) or not 1<=speed<=MAX_JOINT_SPEED_PERCENT:
        raise ValueError(f'水瓶抬升速度必须为 1–{MAX_JOINT_SPEED_PERCENT}% 的整数')
    return speed


@contextmanager
def bottle_lift_speed(arm,c):
    previous=getattr(arm,'speed',MAX_JOINT_SPEED_PERCENT)
    arm.speed=min(previous,configured_lift_speed(c))
    try:
        yield
    finally:
        arm.speed=previous


def load_config(path):
    c=json.loads(Path(path).read_text())
    bottle_capture_settings(c)
    configured_lift_speed(c)
    if c.get('bottle_motion_profile','staged') not in ('staged','synchronized','endpoint'):
        raise ValueError('未知水瓶关节轨迹策略（可选 staged、synchronized、endpoint）')
    if c.get('bottle_motion_checks','continuous') not in ('continuous','endpoint_only'):
        raise ValueError('未知水瓶运动检查策略（可选 continuous、endpoint_only）')
    if type(c.get('allow_observation_reposition',True)) is not bool:
        raise ValueError('观察补拍移动开关必须为布尔值')
    if type(c.get('bottle_body_coverage_check_enabled',True)) is not bool:
        raise ValueError('瓶身可见覆盖检查开关必须为布尔值')
    if type(c.get('bottle_fit_quality_check_enabled',True)) is not bool:
        raise ValueError('瓶身拟合质量检查开关必须为布尔值')
    if type(c.get('smooth_motion_transitions',False)) is not bool:
        raise ValueError('连续动作衔接开关必须为布尔值')
    runtime_tolerance=c.get('bottle_runtime_clearance_tolerance_m',
                             BOTTLE_RUNTIME_CLEARANCE_TOLERANCE_M)
    if (isinstance(runtime_tolerance,bool) or not isinstance(runtime_tolerance,(int,float))
            or not np.isfinite(runtime_tolerance)
            or not 0<=runtime_tolerance<=.015):
        raise ValueError('瓶子运行时桌面净空容差必须在0–15 mm内')
    if type(c.get('planning_approach_screening',False)) is not bool:
        raise ValueError('接近路径筛选开关必须为布尔值')
    screen_spacing=c.get('planning_screen_spacing_deg',2.0)
    if (isinstance(screen_spacing,bool) or not isinstance(screen_spacing,(int,float))
            or not np.isfinite(screen_spacing) or not 1.0<=screen_spacing<=5.0):
        raise ValueError('接近路径筛选步长必须在1–5°内')
    if c.get('bottle_table_candidate_policy','base_z_strip') not in ('base_z_strip','tilted_plane_envelope'):
        raise ValueError('未知水瓶桌面候选点策略')
    if c.get('bottle_table_roi_px') is not None:
        roi=np.asarray(c['bottle_table_roi_px'],float)
        if (roi.shape!=(4,) or not np.isfinite(roi).all() or np.any(roi!=np.rint(roi))
                or not 0<=roi[0]<roi[2]<=848 or not 0<=roi[1]<roi[3]<=530
                or c.get('observe_joint_deg') is None):
            raise ValueError('固定桌面取样区需要 848×530 图像内的整数矩形及标定观察位')
    if 'bottle_active_perception' in c:
        from bottle_active_view import validate_settings
        validate_settings(c['bottle_active_perception'])
    if 'bottle_transfer' in c:
        from bottle_resume_release import transfer_hold_settings, configured_home_speed
        transfer_hold_settings(c)
        configured_home_speed(c)
    if not .020<=c['actual_max_opening_m']<=.070: raise ValueError('实际最大开口必须在20–70mm内')
    if not 0<c['open_feedback_mm']<=100: raise ValueError('开口反馈配置无效')
    if not .010<=c['opening_margin_m']<=.025: raise ValueError('开口余量必须在10–25mm内')
    if c.get('bottle_opening_policy','diameter_plus_margin') not in (
            'diameter_plus_margin','maximum_opening_checked_sweep'):
        raise ValueError('未知水瓶开爪策略')
    if type(c.get('align_grasp_to_bottle_axis',False)) is not bool:
        raise ValueError('瓶身轴线对齐开关必须为布尔值')
    if not 50<=c['hold_effort_mNm']<=c['close_effort_mNm']<=200: raise ValueError('样例闭爪力矩上限为200mNm')
    if c.get('continuous_close_profile','torque_threshold') not in ('torque_threshold','incremental','body_width_target'):
        raise ValueError('未知水瓶连续闭爪策略')
    if c.get('bottle_close_motion','incremental') not in ('incremental','fast'):
        raise ValueError('未知闭爪推进方式（可选 incremental、fast）')
    if not 500<c.get('continuous_contact_effort_mNm',620)<=650:
        raise ValueError('阈值闭爪命令必须大于 500 且不超过 650 mNm')
    contact_effort=int(c.get('continuous_contact_effort_mNm',620))
    hold_effort=c.get('continuous_hold_effort_mNm',500)
    if (isinstance(hold_effort,bool) or not isinstance(hold_effort,int)
            or not 300<=hold_effort<contact_effort):
        raise ValueError('连续夹持保持命令必须为 300 mNm 以上且低于闭爪驱动命令的整数')
    if not .001<=c['lift_m']<=.040: raise ValueError('提起高度限于1–40mm')
    if not 3<=c['hold_seconds']<=10: raise ValueError('保持验证必须为3–10秒')
    if not np.allclose(c['tcp_m'],[0,.0027,.120]): raise ValueError('该样例只适用于当前已记录的夹爪安装')
    standoff_limit=(.040 if c.get('bottle_opening_policy')=='maximum_opening_checked_sweep' else .012)
    if not 0<=c.get('grasp_standoff_m',.012)<=standoff_limit:
        raise ValueError(f'夹持后退量限于 0–{standoff_limit*1000:g} mm；每个姿态仍须通过完整闭爪扫掠')
    insertion=c.get('minimum_pad_insertion_m',0.)
    if (isinstance(insertion,bool) or not isinstance(insertion,(int,float))
            or not np.isfinite(insertion) or not 0<=insertion<=.015):
        raise ValueError('瓶身进入指尖的最小深度必须为 0–15 mm')
    pre_distance=c.get('pregrasp_distance_m',.060)
    if (isinstance(pre_distance,bool) or not isinstance(pre_distance,(int,float))
            or not np.isfinite(pre_distance) or not .010<=pre_distance<=.080):
        raise ValueError('预抓取后退距离必须为 10–80 mm')
    band=np.asarray(c.get('grasp_height_fraction',[.70,.85]),float)
    if band.shape!=(2,) or not np.isfinite(band).all() or not 0<=band[0]<band[1]<=1:
        raise ValueError('夹持高度比例必须是 0–1 内递增的两个数')
    preferred_height=float(c.get('preferred_grasp_height_fraction',np.mean(band)))
    if not band[0]<=preferred_height<=band[1]:
        raise ValueError('首选夹持高度必须位于允许瓶身高度范围内')
    if c.get('grasp_height_range_m') is not None:
        absolute=np.asarray(c['grasp_height_range_m'],float)
        if absolute.shape!=(2,) or not np.isfinite(absolute).all() or not .030<=absolute[0]<absolute[1]<=.300:
            raise ValueError('瓶身绝对夹持高度必须是桌面以上 30–300 mm 内递增的两个数')
        target=float(c.get('preferred_grasp_height_m',np.mean(absolute)))
        if not absolute[0]<=target<=absolute[1]:
            raise ValueError('首选瓶身绝对夹持高度必须位于允许范围内')
    measured_height=c.get('verified_bottle_height_m')
    height_uncertainty=c.get('verified_bottle_height_uncertainty_m')
    if (measured_height is None)!=(height_uncertainty is None):
        raise ValueError('人工复核瓶高及其误差必须同时配置')
    if measured_height is not None:
        if (isinstance(measured_height,bool) or not isinstance(measured_height,(int,float))
                or not .055<=measured_height<=.36):
            raise ValueError('人工复核瓶高必须为 55–360 mm')
        if (isinstance(height_uncertainty,bool) or not isinstance(height_uncertainty,(int,float))
                or not .002<=height_uncertainty<=.020):
            raise ValueError('人工复核瓶高误差必须为 2–20 mm')
        if not str(c.get('verified_bottle_height_source','')).strip():
            raise ValueError('人工复核瓶高须记录实物测量来源')
    if type(c.get('grasp_table_contact_reviewed',True)) is not bool:
        raise ValueError('夹爪碰桌复核标记必须为布尔值')
    pitches=np.asarray(c.get('grasp_pitch_candidates_deg',[15,20,25,30]),float)
    if pitches.ndim!=1 or not len(pitches) or not np.isfinite(pitches).all() or np.any((pitches<0)|(pitches>45)):
        raise ValueError('水平夹取俯角候选必须在 0–45°')
    if not .003<=c.get('planning_camera_clearance_m',.0075)<=.020:
        raise ValueError('规划相机净空必须在 3–20 mm 范围')
    if not isinstance(c.get('bottle_camera_clearance_check_enabled',True),bool):
        raise ValueError('相机与目标瓶体净空检查开关必须为布尔值')
    if not .003<=c.get('planning_object_margin_m',.004)<=.006:
        raise ValueError('规划物体径向包络余量必须在 3–6 mm 范围')
    if not .3<=c.get('joint_limit_margin_deg',.5)<=2:
        raise ValueError('规划关节限位余量必须在 0.3–2° 范围')
    if not 1<=c.get('place_j1_delta_deg',150)<=150:
        raise ValueError('放爪转运的 J1 增量必须在 1–150° 范围')
    observe=c.get('observe_joint_deg')
    if observe is not None:
        observe=np.asarray(observe,float)
        if observe.shape!=(6,) or not np.isfinite(observe).all():
            raise ValueError('饮料瓶观测位必须是六个有限关节角')
        check_targets(np.rint(observe*1000).astype(int).tolist())
    placement=c.get('placement')
    if placement is not None:
        if not isinstance(placement,dict):raise ValueError('饮料瓶放置配置必须是对象')
        for key,label,required in (
                ('release_joint_deg','释放位',True),
                ('approach_joint_deg','上方位',False),
                ('retreat_joint_deg','撤离位',False)):
            value=placement.get(key)
            if value is None:
                if required:raise ValueError(f'饮料瓶{label}未标定')
                continue
            joints=np.asarray(value,float)
            if joints.shape!=(6,) or not np.isfinite(joints).all():
                raise ValueError(f'饮料瓶{label}必须是六个有限关节角')
            check_targets(np.rint(joints*1000).astype(int).tolist())
        raise_m=placement.get('dynamic_approach_raise_m',.080)
        if isinstance(raise_m,bool) or not isinstance(raise_m,(int,float)) or not .03<=raise_m<=.15:
            raise ValueError('饮料瓶临时上方位抬高量必须在 30–150 mm')
    if c.get('bottle_transfer',{}).get('profile')=='fixed_waypoints':
        from bottle_resume_release import fixed_waypoint_settings
        fixed_waypoint_settings(c)
    return c


def configured_observation(c):
    value=c.get('observe_joint_deg')
    return None if value is None else np.asarray(value,float)


def at_configured_observation(current,c):
    target=configured_observation(c)
    current=np.asarray(current,float)
    tolerance=.4 if c.get('bottle_table_roi_px') is not None else common.OBSERVATION_POSE_TOLERANCE_DEG
    return bool(target is not None and current.shape==(6,) and np.isfinite(current).all()
                and np.max(abs(current-target))<=tolerance)


def initial_observation_state(arm,run,*,joint_feedback=False):
    """The fixed-view move needs a fresh joint pose, not a zero-pose RGB-D set."""
    if joint_feedback:
        state=fresh_bottle_state(arm)
        q=np.asarray(state['joints_mdeg'],float)/1000
        write_json(Path(run)/'initial_state.json',{'source':'fresh_joint_feedback','state':state,
            'joint_deg':q.tolist(),'initial_rgbd_capture_skipped':True,'time':time.time()})
        arm.event('initial_joint_feedback','使用新鲜关节反馈规划固定观察位，观察图像在到位后采集')
        return None,q
    frame,q=arm.capture();save_frame(run,'initial',frame)
    return frame,q


def plan_configured_observation(current,c,cancel=lambda:None,*,geometry_backend=None):
    """Plan from the measured home pose, or admit a retry at the same view."""
    target=configured_observation(c)
    if target is None:raise ValueError('未配置饮料瓶观测位')
    current=np.asarray(current,float)
    if current.shape!=(6,) or not np.isfinite(current).all():
        raise ValueError('当前关节反馈必须是六个有限值')
    if at_configured_observation(current,c):
        cancel();check_targets(np.rint(current*1000).astype(int).tolist())
        return {'start_deg':current.tolist(),'target_deg':target.tolist(),
                'already_at_observation':True,'motion_commanded':False,'sample_count':0,
                'checks':['joint_limits','configured_observation_match']}
    if np.max(abs(current))>common.OBSERVATION_POSE_TOLERANCE_DEG:
        raise RuntimeError('自动前往观测位需要从六轴零位启动，当前姿态已偏离零位')
    from go_zero import make_home_scene
    path=segment(current,target)
    if geometry_backend is not None:
        result=geometry_backend.observation_path(path,c['actual_max_opening_m'],cancel=cancel)
        for sample in result['samples']:
            cancel()
            if sample['problems']:
                raise RuntimeError('零位到饮料瓶观测位路径碰撞：'+', '.join(sample['problems']))
        return {'start_deg':current.tolist(),'target_deg':target.tolist(),'sample_count':len(path),
                'checks':['joint_limits','robot','table'],'collision_backend':result['backend'],
                'gpu_check_seconds':result['geometry_seconds']}
    scene=make_home_scene(c['actual_max_opening_m'])
    for q in path:
        cancel();problems=scene.check(q)['problems']
        if problems:raise RuntimeError('零位到饮料瓶观测位路径碰撞：'+', '.join(problems))
    return {'start_deg':current.tolist(),'target_deg':target.tolist(),
            'sample_count':len(path),'checks':['joint_limits','robot','table']}


def waypoint_report(c):
    """Offline endpoint report used by the parameterized dispatcher."""
    from go_zero import make_home_scene
    scene=make_home_scene(c['actual_max_opening_m']);rows=[]
    fixed=c.get('bottle_transfer',{}).get('profile')=='fixed_waypoints'
    stop_at_transition=fixed and c['bottle_transfer'].get('stop_at_observation_transition',False)
    observe=configured_observation(c)
    route={'status':'not_configured'}
    if observe is not None:
        problems=scene.check(observe)['problems']
        rows.append({'name':'观测位','joint_deg':observe.tolist(),'problems':problems})
        try:route={'status':'clear',**plan_configured_observation(np.zeros(6),c)}
        except RuntimeError as error:route={'status':'blocked','error':str(error)}
    placement=None if stop_at_transition else c.get('placement')
    if stop_at_transition:
        rows.append({'name':'持瓶停靠过渡位','joint_deg':observe.tolist(),
                     'problems':[],'checks':['joint_limits']})
    if placement:
        for key,label in (('approach_joint_deg','上方位'),
                          ('release_joint_deg','释放位'),
                          ('retreat_joint_deg','撤离位')):
            if placement.get(key) is None:continue
            q=np.asarray(placement[key],float)
            check_targets(np.rint(q*1000).astype(int).tolist())
            rows.append({'name':label,'joint_deg':q.tolist(),
                         'problems':[] if fixed else scene.check(q)['problems'],
                         'checks':['joint_limits'] if fixed else ['joint_limits','robot','table']})
    blocked=any(row['problems'] for row in rows) or route['status']=='blocked'
    return {'status':('blocked' if blocked else 'fixed_targets_valid' if fixed else 'endpoints_clear'),
            'motion_commanded':False,'waypoints':rows,'observation_route':route,
            'post_lift_path_planned':False if fixed else None,
            'dynamic_approach_when_unconfigured':bool(
                placement and placement.get('approach_joint_deg') is None),
            'retreat_reuses_approach_when_unconfigured':bool(
                placement and placement.get('retreat_joint_deg') is None),
            'scope':('闭爪提起 40 mm 后转到第一观测位停稳，保持夹持。带瓶转运段仅检查关节限位。'
                     if stop_at_transition else
                     '固定标点仅检查关节限位；抓取候选只规划接近、夹持和 40 mm 抬升；'
                     '转运、释放、返回图一与回零按用户标点执行，到位后验收关节和夹爪反馈，'
                     '不套用桌面/瓶体几何模型'
                     if fixed else '离线仅检查关节限位和固定机器人/桌面；实行前再用本轮瓶子几何检查完整路径')}


def apply_verified_bottle_height(geometry,config):
    """Use an explicitly measured total height only within the RGB-D bounds."""
    value=config.get('verified_bottle_height_m')
    if value is None:return geometry
    uncertainty=float(config['verified_bottle_height_uncertainty_m'])
    top=geometry.get('height_estimation',{})
    if top.get('method') not in HEIGHT_ENVELOPE_METHODS:
        if abs(value-geometry['height_m'])>uncertainty+.003:
            raise RuntimeError('人工瓶高与已核验瓶顶深度不一致，不得覆盖')
        return geometry
    lower=float(top['height_lower_bound_m']);upper=float(top['height_upper_bound_m'])
    if (value+uncertainty<max(lower,geometry['height_m'])-.001
            or value-uncertainty>upper+.001):
        raise RuntimeError('人工瓶高与实测瓶身或完整 RGB 轮廓包络不一致，不得覆盖')
    result=dict(geometry)
    result['height_m']=float(value)
    result['collision_height_m']=float(value+uncertainty)
    result['top_center_m']=(np.asarray(result['bottom_center_m'])+value*np.asarray(result['axis'])).tolist()
    result['height_estimation']={'method':'verified_physical_height_with_rgbd_crosscheck',
        'height_m':float(value),'collision_height_m':float(value+uncertainty),
        'uncertainty_m':uncertainty,'source':config['verified_bottle_height_source'],
        'rgbd_height_envelope':top}
    return result


def recognize(f,run,client,c,pixel,stop,*,cancel_check=None,extra_frames=None,target_search=None):
    started=time.monotonic()
    if c.get('bottle_table_roi_px') is not None and not at_configured_observation(f['joint_deg'],c):
        raise RuntimeError('当前关节不在桌面取样区的标定观察位；未沿用旧像素区域')
    search=target_search if target_search is not None else BottleTargetSearch()
    reused=search.matches(f)
    if not reused:save_frame(run,'observed',f)
    publish(run,'正在识别饮料容器…',snapshot='observed.png',phase='detecting')
    timings={'observed_frame_write_seconds':time.monotonic()-started,
             'network_result_reused':reused,'geometry_fit_seconds':0.,
             'geometry_seconds':0.,'consensus_frame_write_seconds':0.}
    def cancel():
        if stop.is_set() or (run/'STOP').exists():raise StopRequested('已停止识别')
        if cancel_check is not None:cancel_check()
    search.cancel_check=cancel
    cancel()
    if reused:
        network=search.network
        timings.update(network_roundtrip_seconds=0.,detection_drawing_seconds=0.,mask_read_seconds=0.)
    else:
        analyze=getattr(client,'analyze_bottle',client.analyze)
        tick=time.monotonic()
        network=analyze(run/'observed.npz',run/'network',cancel)
        timings['network_roundtrip_seconds']=time.monotonic()-tick
        tick=time.monotonic()
        cv2.imwrite(str(run/'detection.png'),draw_detection(f['color'],network['objects'],network['masks_path']))
        timings['detection_drawing_seconds']=time.monotonic()-tick
        bottles=[obj for obj in network['objects'] if obj['category']=='bottle']
        if not bottles:raise NoBottleDetected('未检出瓶子，请让目标完整入画')
        tick=time.monotonic()
        try:search.initialize(f,network,extra_frames,c,pixel)
        except BottleSelectionError as error:
            write_json(run/'target_selection.json',error.selection_report)
            raise
        timings['mask_read_seconds']=time.monotonic()-tick
    timings.update(network_reported_seconds=network.get('inference_s'),
                   network_model_load_seconds=network.get('model_load_seconds'),
                   network_worker_reused=network.get('worker_reused'),network_device=network.get('device'))
    while True:
        cancel();selected,mask=search.current()
        search.record('checking','geometry')
        selection=search.report('checking_geometry')
        write_json(run/'target_selection.json',selection)
        selected={**selected,'target_selection':selection}
        if c.get('bottle_scene_obstacles',False) and len(search.bottles)>1:
            selected['scene_context']={'objects':search.bottles,'masks_path':network['masks_path']}
        distance=selection['selected_distance_m']
        description='距离未单独计算' if distance is None else f'距相机约 {distance*1000:.0f} mm'
        publish(run,f"尝试目标 {selection['selected_id']}，{description}，正在核验三维几何",phase='target_selected')
        metrics={}
        try:
            if selected['mask_score']<.7:
                raise BottleTargetRejected('瓶体分割质量不足','target_mask_quality','mask')
            geometry=measure_bottle_target(f,run,c,selected,mask,search.observations,cancel,metrics,pixel=pixel)
        except (BottleGeometryFailure,BottleTargetRejected) as error:
            phase=getattr(error,'phase','geometry')
            search.record('rejected',phase,error,reason_code=getattr(error,'reason_code','target_geometry_rejected'))
            write_json(run/'target_selection.json',search.report('target_rejected'))
            archive_bottle_target(run,search)
            if (isinstance(error,BottleGeometryFailure) and error.retryable
                    and search.recover_geometry_before_next_target):
                raise
            if not search.advance():
                if len(search.attempts)>1:
                    details='；'.join(f"目标 {row['id']}：{row.get('reason','未通过验收')}" for row in search.attempts)
                    report=search.report('no_feasible_target')
                    write_json(run/'target_selection.json',report)
                    raise BottleSelectionError('检测的瓶子均未通过抓取验收：'+details,report) from error
                raise
            clear_bottle_target_outputs(run)
            publish(run,'当前目标未通过验收，使用同一批观测数据尝试下一个瓶子',phase='target_retry')
            continue
        finally:
            for key,value in metrics.items():timings[key]=timings.get(key,0.)+value
            timings['recognition_total_seconds']=time.monotonic()-started
            write_json(run/'perception_timing.json',timings)
        cancel();search.record('geometry_ready','geometry')
        report=search.report('geometry_ready')
        geometry['target_selection']=report
        write_json(run/'target_selection.json',report);write_json(run/'geometry.json',geometry)
        return geometry


def measure_bottle_target(f,run,c,selected,mask,observations,cancel,metrics,*,pixel=None):
    """Measure one instance from the existing observation set, without motion."""
    extra_frames=observations[1:]
    f['bottle_target_mask']=mask
    f['bottle_target_bbox']=np.asarray(selected['bbox'],int)
    center=pixel or [(selected['bbox'][0]+selected['bbox'][2])//2,(selected['bbox'][1]+selected['bbox'][3])//2]
    geometry_started=time.monotonic()
    table_options={}
    if c.get('bottle_body_coverage_check_enabled',True) is False:
        table_options['require_body_coverage']=False
    if c.get('bottle_fit_quality_check_enabled',True) is False:
        table_options['require_fit_quality']=False
    if c.get('verified_bottle_height_m') is not None:
        height=float(c['verified_bottle_height_m'])
        uncertainty=float(c['verified_bottle_height_uncertainty_m'])
        # Carry the measured same-bottle prior to the envelope stage so a
        # finite but wide RGB bound can reach the final physical-height
        # crosscheck. Unbounded/cropped/body-depth failures still reject.
        table_options['verified_height_bounds_m']=[height-uncertainty,height+uncertainty]
    if c.get('bottle_table_candidate_policy','base_z_strip')!='base_z_strip':
        table_options['table_candidate_policy']=c['bottle_table_candidate_policy']
    if c.get('bottle_table_roi_px') is not None:
        table_options['table_roi_px']=c['bottle_table_roi_px']
    frame_measurements=[];frame_rejections=[];consensus_write_seconds=0.;geometry_fit_seconds=0.
    for index,observation in enumerate(observations):
        cancel()
        if observation is not f:
            if observation['color'].shape!=f['color'].shape or observation['depth'].shape!=f['depth'].shape:
                frame_rejections.append({'frame_index':index,'reason':'共识帧画幅不一致',
                                         'reason_code':'consensus_frame_shape_mismatch','retryable':True})
                continue
            observation['bottle_target_mask']=mask
            observation['bottle_target_bbox']=np.asarray(selected['bbox'],int)
            save_started=time.monotonic()
            save_frame(run,f'observed_consensus_{index:02d}',observation)
            consensus_write_seconds+=time.monotonic()-save_started
        fit_started=time.monotonic()
        try:
            one=measure_scene(observation,guard.camera(observation['joint_deg']),
                              [{'bbox':selected['bbox'],'confidence':selected['score']}],center,
                              object_mask=mask,**table_options)
            if len(one.get('objects',[]))!=1:
                rejected=one.get('rejected',[])
                source_rejection=rejected[0] if rejected else {}
                reasons=list(dict.fromkeys(row.get('reason','本帧没有唯一可用瓶身几何') for row in rejected))
                frame_rejections.append({'frame_index':index,
                                         'reason':'；'.join(reasons) or '本帧没有唯一可用瓶身几何',
                                         'reason_code':source_rejection.get('reason_code','consensus_frame_geometry_missing'),
                                         'diagnostics':rejected,
                                         'retryable':geometry_observation_retryable(rejected)})
                continue
            frame_measurements.append((index,observation,one,one['objects'][0]))
        except BottleGeometryError as error:
            frame_rejections.append({'frame_index':index,'reason':str(error),
                                     'reason_code':error.reason_code,'diagnostics':error.diagnostics,
                                     'retryable':error.retryable})
        finally:geometry_fit_seconds+=time.monotonic()-fit_started
    primary_row=next((row for row in frame_measurements if row[0]==0),None)
    if not frame_measurements or (primary_row is None and not extra_frames):
        measured={'objects':[],'rejected':frame_rejections or [{
            'reason':'首帧没有可用瓶身几何','reason_code':'primary_geometry_missing','retryable':True}]}
    else:
        # A transient fit failure in the first stable frame may be recovered
        # by two later same-pose fits. Keep the source index explicit; the
        # capture set already bounded joint drift to 0.2 degrees.
        primary_index,primary_frame,primary_measurement,primary_geometry=(
            primary_row if primary_row is not None else frame_measurements[0])
        measured=dict(primary_measurement)
        if extra_frames:
            if len(frame_measurements)<2:
                measured={'objects':[],'rejected':frame_rejections or [{
                    'reason':'同一观察位有效瓶身几何不足两组，不能形成深度共识',
                    'reason_code':'geometry_consensus_insufficient','retryable':True}]}
            else:
                try:
                    consensus=bottle_geometry_consensus([row[3] for row in frame_measurements],c)
                    primary_geometry['geometry_consensus']=consensus
                    primary_geometry['geometry_consensus']['valid_frame_indices']=[row[0] for row in frame_measurements]
                    primary_geometry['geometry_consensus']['rejected_frames']=frame_rejections
                    measured['objects']=[primary_geometry]
                    measured['geometry_consensus']={**consensus,
                                                   'source_frame_index':primary_index}
                except BottleGeometryError as error:
                    measured={'objects':[],'rejected':frame_rejections+[{
                        'reason':str(error),'reason_code':error.reason_code,
                        'diagnostics':error.diagnostics,'retryable':error.retryable}]}
        if measured.get('objects'):
            measured['consensus_frames']={'requested':len(observations),
                                          'valid':len(frame_measurements),
                                          'rejected':frame_rejections}
    write_json(run/'measurement.json',measured)
    metrics.update(consensus_frame_write_seconds=consensus_write_seconds,
                   geometry_fit_seconds=geometry_fit_seconds,
                   geometry_seconds=time.monotonic()-geometry_started)
    if len(measured['objects'])!=1:
        raise BottleGeometryFailure(measured,f,mask,selected)
    cancel()
    geometry=finish_bottle_recognition(f,measured['objects'][0],run,c,selected,mask,measured)
    if scene_obstacles(geometry):
        metrics['scene_obstacle_build_seconds']=geometry['scene_obstacle_build_seconds']
    return geometry



def apply_bottle_opening_policy(g,c,available=None):
    """Use the configured diameter test. Mesh and contact checks remain mandatory."""
    available=float(c['actual_max_opening_m'] if available is None else available)
    if not 0<available<=c['actual_max_opening_m']:
        raise ValueError('实测开口超过已标定范围')
    maximum_opening=c.get('bottle_opening_policy')=='maximum_opening_checked_sweep'
    g['required_opening_m']=(available if maximum_opening
                             else 2*g['radius_m']+c['opening_margin_m'])
    g['fits_gripper']=bool(2*g['radius_m']<available if maximum_opening
                           else g['required_opening_m']<=available)
    g['bottle_opening_policy']=c.get('bottle_opening_policy','diameter_plus_margin')
    g['planning_object_margin_m']=float(c.get('planning_object_margin_m',.004))
    return maximum_opening


def finish_bottle_recognition(f,geometry,run,c,selected,mask,measured):
    """Common acceptance for a single view or cross-checked fused geometry."""
    try:g=apply_verified_bottle_height(geometry,c)
    except RuntimeError as error:
        raise BottleTargetRejected(str(error),'target_height_inconsistent') from error
    g=apply_scene_obstacle_policy(g,c)
    if selected.get('target_selection') is not None:g['target_selection']=selected['target_selection']
    measured['objects'][0]=g
    maximum_opening=apply_bottle_opening_policy(g,c)
    diameter=2*g['radius_m'];available=c['actual_max_opening_m']
    measured['opening_policy']={
        'actual_max_opening_m':available,'margin_m':c['opening_margin_m'],
        'measured_diameter_m':diameter,'required_opening_m':g['required_opening_m'],
        'nominal_centered_gap_per_side_m':(available-diameter)/2,
        'required_gap_per_side_m':c['opening_margin_m']/2,
        'policy':g['bottle_opening_policy'],
        'diameter_plus_margin_m':diameter+c['opening_margin_m'],
        'status':('requires_full_opening_mesh_check' if maximum_opening else 'fits_nominal_opening')
                  if g['fits_gripper'] else 'insufficient_opening_margin',
        'depth_only_diameter_m':(2*g['depth_only_radius_m']
                                 if g.get('depth_only_radius_m') is not None else None),
        'full_path_and_closure_checks_still_required':True}
    write_json(run/'measurement.json',measured)
    if not g['fits_gripper']:
        if maximum_opening:
            raise BottleTargetRejected(f'瓶径 {diameter*1000:.1f}mm 不小于实际最大开口 {available*1000:.1f}mm；'
                               '最大张爪也不能包住瓶身，未执行接近或闭爪',
                               'target_exceeds_gripper_opening','gripper_opening')
        raise BottleTargetRejected(f"瓶径 {diameter*1000:.1f}mm + 总余量 {c['opening_margin_m']*1000:.1f}mm"
                           f" = {g['required_opening_m']*1000:.1f}mm，超过实际夹爪开口 {available*1000:.1f}mm；"
                           f"居中理论单侧余量仅 {(available-diameter)*500:.1f}mm，"
                           f"要求 {c['opening_margin_m']*500:.1f}mm；请核实瓶身中部外径，不能强行夹取",
                           'target_exceeds_gripper_opening','gripper_opening')
    g['parallel_opening']=bool(c.get('bottle_parallel_open',True))
    if selected.get('scene_context') is not None and g['scene_obstacles_enabled']:
        context=selected['scene_context']
        def scene_cancel():
            if (run/'STOP').exists():raise StopRequested('收到停止请求')
        scene=build_bottle_obstacles(f,context['objects'],context['masks_path'],selected['mask_key'],g,
            transform=guard.camera(f['joint_deg']),cancel=scene_cancel)
        g['scene_obstacles']=scene['obstacles'];g['scene_obstacles_enabled']=True
        g['scene_obstacle_build_seconds']=scene['build_seconds']
        write_json(run/'scene_obstacles.json',scene)
    f['can_mask']=cv2.erode(mask.astype(np.uint8)*255,np.ones((5,5),np.uint8))
    f['minimum_depth_m']=.05
    g['reference_roi']=selected['bbox'];g['tcp_reference_m']=c['tcp_m']
    image=f['color'].copy();a,b,d,e=selected['bbox'];cv2.rectangle(image,(a,b),(d,e),(0,220,0),2)
    height_label=('H>=' if g.get('height_estimation',{}).get('method') in HEIGHT_ENVELOPE_METHODS else 'H=')
    cv2.putText(image,f"D={2*g['radius_m']*1000:.1f}mm {height_label}{g['height_m']*1000:.1f}mm",(a,max(20,b-8)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,180,0),2)
    cv2.imwrite(str(run/'preview.png'),image);write_json(run/'geometry.json',g)
    return g


def archive_bottle_target(run,search,planning_failure=None):
    """Keep rejected-target diagnostics while promoting the next target."""
    folder=run/'target_attempts'/f'target_{search.index+1:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    for name in ('target_selection.json','measurement.json','geometry.json',
                 'preview.png','scene_obstacles.json','perception_timing.json'):
        path=run/name
        if path.is_file():shutil.copy2(path,folder/name)
    if planning_failure is not None:write_json(folder/'planning_failure.json',planning_failure)


def clear_bottle_target_outputs(run):
    """Do not label a previous target's geometry as the next failed attempt."""
    for name in ('measurement.json','geometry.json','preview.png','scene_obstacles.json'):
        (run/name).unlink(missing_ok=True)


def plan_bottle_targets(geometry,frame,run,search,planner,reselect,*,timeout_s,cancel=lambda:None):
    """Check targets lazily under one budget; no target is moved before return.

    ``planner`` retains native/GPU acceptance. Only explicit geometric/path
    infeasibility permits advancing; STOP, deadlines, devices and worker errors
    always propagate. ``reselect`` reuses this search's frozen frames/network.
    """
    if not np.isfinite(timeout_s) or not 1<=timeout_s<=120:
        raise ValueError('规划时间预算必须为 1–120 秒')
    started=time.monotonic()
    def check():
        cancel()
        if time.monotonic()-started>=timeout_s:
            raise PlanningFailure(f'选瓶及抓取规划超过 {timeout_s:g} 秒；未发送抓取运动',
                {'status':'timeout','elapsed_s':time.monotonic()-started,
                 'budget_s':timeout_s,'motion_commanded':False})
    while True:
        check();remaining=timeout_s-(time.monotonic()-started)
        if remaining<1.:
            raise PlanningFailure('剩余抓取规划预算不足 1 秒；未发送抓取运动',
                {'status':'timeout','elapsed_s':time.monotonic()-started,
                 'budget_s':timeout_s,'motion_commanded':False})
        try:
            plan=planner(geometry,remaining,check)
            check()
        except PlanningFailure as error:
            status=error.planning_report.get('status')
            if status not in ('no_feasible_path','no_body_candidates','no_feasible_gpu_path'):
                raise
            if not search.matches(frame):raise
            search.record('rejected','planning',error,reason_code='target_no_feasible_path',
                          planning_status=status)
            write_json(run/'target_selection.json',search.report('target_rejected'))
            archive_bottle_target(run,search,error.planning_report)
            if not search.advance():
                report=search.report('no_feasible_target')
                write_json(run/'target_selection.json',report)
                if len(search.attempts)>1:
                    details='；'.join(f"目标 {row['id']}：{row.get('reason','未通过验收')}" for row in search.attempts)
                    raise PlanningFailure('检测的瓶子均未通过抓取验收：'+details,
                        {'status':'no_feasible_target','target_selection':report,
                         'last_target_report':error.planning_report,'motion_commanded':False}) from error
                raise
            clear_bottle_target_outputs(run)
            publish(run,'当前瓶子没有通过完整抓取路径验收，尝试下一个目标',phase='target_retry')
            geometry=reselect(check)
            continue
        if search.matches(frame):
            search.record('planned','planning')
            report=search.report('planned')
            geometry['target_selection']=report;plan['target_selection']=report
            write_json(run/'target_selection.json',report)
        plan['target_search_seconds']=time.monotonic()-started
        plan['planning_seconds']=max(float(plan.get('planning_seconds',0.)),plan['target_search_seconds'])
        plan['planning_budget_s']=timeout_s
        return geometry,plan


def plan_detection_view_raise(frame,*,cancel=lambda:None):
    """User-requested direct observation tilt, restricted to the view region."""
    cancel()
    current=np.asarray(frame['joint_deg'],float);check_view_region(current)
    target=current.copy();target[4]-=VIEW_RETRY_DEGREES
    if target[4]<-40:raise RuntimeError(f'上仰 {VIEW_RETRY_DEGREES:.0f}° 会超过 J5 -40° 的观察边界，未自动移动')
    check_view_region(target)
    cancel()
    return {'kind':'direct_upward_view_retry','amount_deg':VIEW_RETRY_DEGREES,
            'path_deg':[current.tolist(),target.tolist()],
            'scene_collision_checked':False,'background_matching_required':False,
            'checks':['joint_limits','observation_region','live_feedback','stop_request'],
            'gripper_commands':False}


from piper_gripper.opening import observation_gripper


def _copy_recognition_artifacts(source,destination,*,replace=False):
    """Keep every original view; only promote task-owned recognition outputs."""
    destination.mkdir(parents=True,exist_ok=True)
    names=['observed.png','observed.npz','detection.png','preview.png',
           'measurement.json','geometry.json','perception_timing.json','network',
           'target_selection.json','scene_obstacles.json','bottle_capture_quality.json','target_attempts']
    names.extend(path.name for path in sorted(source.glob('observed_consensus_*')) if path.is_file())
    if replace:
        old_names=set(names)|{path.name for path in destination.glob('observed_consensus_*') if path.is_file()}
        for name in old_names:
            path=destination/name
            if path.is_dir():shutil.rmtree(path)
            else:path.unlink(missing_ok=True)
    for name in names:
        path=source/name
        if path.is_dir():shutil.copytree(path,destination/name,dirs_exist_ok=True)
        elif path.is_file():shutil.copy2(path,destination/name)


def independent_second_observation_enabled(c):
    active=c.get('bottle_active_perception',{})
    return (c.get('allow_observation_reposition',True) and active.get('enabled',False)
            and active.get('observation_joint_deg') is not None
            and active.get('max_extra_views',2)>0)


def observation_target_failure(error):
    """Only scene/target failures authorize observing again before grasping."""
    if isinstance(error,PlanningFailure):
        return error.planning_report.get('status') in (
            'no_feasible_path','no_body_candidates','no_feasible_gpu_path','no_feasible_target')
    return isinstance(error,(NoBottleDetected,BottleGeometryFailure,BottleSelectionError,BottleTargetRejected))


def observation_recognition_config(c,search):
    if search.independent_observation_used:
        return {key:value for key,value in c.items() if key!='bottle_table_roi_px'}
    return c


def plan_bottle_observations(arm,geometry,frame,q,run,client,c,pixel,stop,search,planner,*,
                             execute,timeout_s):
    """Plan against this view; retry a target/path rejection at position 2 once.

    Each position gets its own planning budget and frozen observation set.
    Deadlines, STOP, workers and devices never authorize an observation move.
    """
    while True:
        view_config=observation_recognition_config(c,search)
        def plan_target(target_geometry,remaining,planning_cancel):
            return planner(target_geometry,frame,q,view_config,remaining,planning_cancel)
        def next_target(planning_cancel):
            return recognize(frame,run,client,view_config,pixel,stop,
                cancel_check=planning_cancel,target_search=search)
        try:
            geometry,plan=plan_bottle_targets(geometry,frame,run,search,plan_target,next_target,
                timeout_s=timeout_s,cancel=arm.cancel_check)
        except (PlanningFailure,BottleGeometryFailure,BottleSelectionError,BottleTargetRejected) as error:
            if (not execute or pixel is not None or not independent_second_observation_enabled(c)
                    or search.independent_observation_used or not observation_target_failure(error)):
                raise
            geometry,frame,q=recover_bottle_geometry(arm,error,run,client,c,stop,
                target_search=search,observation_frame=frame)
            continue
        return geometry,plan,frame,q


def recover_bottle_geometry(arm,initial_error,run,client,c,stop,*,target_search=None,
                            observation_frame=None):
    """Bounded, bottle-only active perception before any grasp approach.

    A rejected offline side may be skipped. Once motion begins, every motion,
    association, stop or device failure aborts; it never starts another side.
    """
    from bottle_active_view import (validate_settings,plan_lateral_view,plan_observation_view,
                                    make_view_guard,ViewPlanningFailure)
    from bottle_multiview import make_evidence,associate_views,fuse_views,FusionFailure
    settings=validate_settings(c['bottle_active_perception'])
    frame=observation_frame if observation_frame is not None else initial_error.frame
    mask=getattr(initial_error,'mask',None)
    initial_q=np.asarray(frame['joint_deg'],float)
    camera_pose=guard.camera(initial_q)
    settings={**settings,'anchor_camera_position_m':camera_pose[:3,3].tolist(),
              'anchor_camera_x_base':camera_pose[:3,0].tolist(),
              'anchor_joint_deg':initial_q.tolist(),
              'actual_max_opening_m':c['actual_max_opening_m']}
    taught_view=settings.get('observation_joint_deg')
    independent=taught_view is not None
    if independent and target_search is not None and target_search.independent_observation_used:
        raise initial_error
    views=('observation_2',) if taught_view is not None else ('left','right')
    started=time.monotonic();deadline=started+settings['total_budget_s']
    report={'status':'checking','maximum_extra_views':min(1,settings['max_extra_views']) if independent else settings['max_extra_views'],
            'settings':settings,
            'observation_mode':'configured_second_view' if taught_view is not None else 'lateral_views',
            'initial_rejections':getattr(initial_error,'measurement',{}).get('rejected',[]),
            'initial_error':str(initial_error),
            'views':[],'motion_commanded':False,'gripper_commands':False,
            'initial_target':{key:getattr(initial_error,'selected',{})[key]
                              for key in ('id','mask_key','bbox') if key in getattr(initial_error,'selected',{})},
            'cross_view_association_required':not independent,
            'cross_view_fusion_enabled':not independent,
            'policy':('first_observation_then_independent_second_observation' if independent else
                      'single_view_first_then_associated_multiview_no_threshold_relaxation')}
    def save():
        report['elapsed_s']=time.monotonic()-started
        write_json(run/'active_perception.json',report)
    def budget():
        arm.cancel_check()
        if time.monotonic()>=deadline:
            raise ActivePerceptionTimeout('主动观察已到时间预算；未确认尺寸，不执行抓取')
    save()
    try:
        arm.event('active_view',('1号位未通过，检查2号位路径；到位后独立识别并重新规划抓取'
                                if independent else '瓶体几何证据不足，保留当前目标，开始检查补拍视角'))
        _copy_recognition_artifacts(run,run/'active_views'/'00_initial')
        evidences=[] if independent else [make_evidence(frame,mask,guard.CAL)]
        for index,side in enumerate(views,1):
            if (index>settings['max_extra_views'] if independent
                    else len(evidences)-1>=settings['max_extra_views']):break
            budget()
            view_run=run/'active_views'/f'{index:02d}_{side}'
            view_run.mkdir(parents=True,exist_ok=False)
            row={'side':side,'run':str(view_run),'status':'planning'}
            report['views'].append(row);save()
            ready=arm.state()
            if np.max(abs(np.asarray(ready['joints_mdeg'])/1000-frame['joint_deg']))>.35:
                raise RuntimeError('主动观察规划前关节已偏离采图姿态，不能沿用场景')
            grip=observation_gripper(arm,view_run,'active_view')
            width=grip['opening_mm']
            if not (width<=2. or width>=c['open_feedback_mm']-1.5):
                raise RuntimeError('主动观察前不能确认空爪状态，未移动')
            try:
                plan=(plan_observation_view(frame,None,guard.CAL,settings,cancel=budget)
                      if taught_view is not None else
                      plan_lateral_view(frame,mask,side,guard.CAL,settings,cancel=budget))
            except ViewPlanningFailure as error:
                row.update(status='view_blocked',reason=str(error),diagnostics=error.report)
                save();continue
            budget();write_json(view_run/'view_plan.json',plan)
            guard_options=({'observation_target_deg':taught_view} if taught_view is not None else {})
            live_guard=make_view_guard(frame,None if independent else mask,
                                       guard.CAL,settings,cancel=budget,**guard_options)
            fresh=arm.state(holding=width)
            if np.max(abs(np.asarray(fresh['joints_mdeg'])/1000-frame['joint_deg']))>.35:
                raise RuntimeError('主动观察发送前关节偏离已检查起点，未移动')
            old_pose=arm.pose_guard;old_motion=arm.motion_guard;old_speed=arm.speed
            try:
                arm.pose_guard=live_guard;arm.motion_guard=live_guard
                arm.speed=min(old_speed,settings['speed_percent'])
                row['status']='moving';report['motion_commanded']=True;save()
                label='第二观测位' if taught_view is not None else f'{side}侧观察位'
                arm.event('active_view',(f'使用已检查的{label}，到位后重新观察和选瓶'
                                        if independent else f'瓶体尺寸证据不足，使用已检查的{label}补充深度'))
                for waypoint in plan['path_deg']:
                    budget();go_bottle_observation(arm,np.asarray(waypoint,float),holding=width)
            finally:
                arm.pose_guard=old_pose;arm.motion_guard=old_motion;arm.speed=old_speed
            budget();new_frame,new_q=arm.capture();budget()
            consensus_frames=[]
            if ('capture_stability_checked' in new_frame or
                    ('capture_image_motion_px' in new_frame and 'joint_span_mdeg' in new_frame)):
                new_frame,consensus_frames,new_q,capture_quality=capture_bottle_observation_set(
                    arm,new_frame,new_q,c,stop)
                write_json(view_run/'bottle_capture_quality.json',capture_quality)
                budget()
            if np.max(abs(np.asarray(new_q)-np.asarray(plan['target_deg'])))>.35:
                raise RuntimeError('主动观察采图姿态未到达计划终点，停止')
            geometry=None
            view_search=BottleTargetSearch()
            view_search.independent_observation_used=independent
            if not independent:view_search.view_reference=evidences[0]
            # A pixel ROI belongs to the original camera pose; fit the table
            # from this new observation's own depth.
            view_config={key:value for key,value in c.items() if key!='bottle_table_roi_px'}
            if independent:
                row['status']='recognizing';save()
                try:
                    geometry=recognize(new_frame,view_run,client,view_config,None,stop,
                        cancel_check=budget,extra_frames=consensus_frames,target_search=view_search)
                finally:
                    # Even a failed new observation must not display the old
                    # view's masks, geometry or same-pose consensus frames.
                    _copy_recognition_artifacts(view_run,run,replace=True)
                budget()
                if target_search is not None:target_search.adopt(view_search)
                row['status']='accepted'
                report.update(status='accepted',method='independent_single_view',
                    accepted_view=str(view_run),extra_views_used=1,
                    selected_target=geometry.get('target_selection',{}))
                save()
                arm.event('active_view_ready','2号位独立识别和几何核验通过，使用本位新图像与关节角规划抓取')
                return geometry,new_frame,np.asarray(new_q,float)
            try:
                geometry=recognize(new_frame,view_run,client,view_config,None,stop,
                                   cancel_check=budget,extra_frames=consensus_frames,
                                   target_search=view_search)
                new_mask=new_frame['bottle_target_mask']
                selected={'bbox':new_frame['bottle_target_bbox'].tolist()}
            except BottleGeometryFailure as error:
                row['rejections']=error.measurement.get('rejected',[])
                if not error.retryable:raise
                new_mask=error.mask;selected=error.selected
            budget()
            new_evidence=make_evidence(new_frame,new_mask,guard.CAL)
            row['association']=associate_views(evidences[0],new_evidence)
            if len(evidences)>1:
                row['previous_view_association']=associate_views(evidences[-1],new_evidence)
            evidences.append(new_evidence)
            frame,mask=new_frame,new_mask
            if geometry is None:
                try:
                    fit_options=({'require_body_coverage':False}
                        if c.get('bottle_body_coverage_check_enabled',True) is False else {})
                    if c.get('bottle_fit_quality_check_enabled',True) is False:
                        fit_options['require_fit_quality']=False
                    fused,diagnostics=fuse_views(evidences,cancel=budget,**fit_options)
                except FusionFailure as error:
                    row.update(status='geometry_insufficient',fusion=error.report,reason=str(error))
                    save();continue
                budget()
                measurement={'objects':[fused],'rejected':[],'multiview':diagnostics}
                geometry=finish_bottle_recognition(frame,fused,view_run,c,selected,mask,measurement)
                write_json(view_run/'measurement.json',measurement)
                row['fusion']=diagnostics
                method='multi_view_fusion'
            else:method='new_single_view'
            if view_search.matches(new_frame):
                view_search.record('geometry_ready','geometry')
                selection=view_search.report('geometry_ready')
                geometry['target_selection']=selection
                write_json(view_run/'target_selection.json',selection)
                write_json(view_run/'geometry.json',geometry)
                if target_search is not None:target_search.adopt(view_search)
            budget()
            row['status']='accepted';report.update(status='accepted',method=method,
                    accepted_view=str(view_run),extra_views_used=len(evidences)-1)
            save();_copy_recognition_artifacts(view_run,run)
            arm.event('active_view_ready','补拍后的当前瓶体几何已通过，使用新视点继续规划抓取')
            # The returned frame/pose and promoted image must belong to the
            # accepted view, never the original camera pose or clicked pixel.
            return geometry,frame,np.asarray(new_q,float)
        report['status']='exhausted';save()
        blocked=[row for row in report['views'] if row['status']=='view_blocked']
        if blocked and len(blocked)==len(report['views']):
            report['failure_stage']='view_planning';save()
            details='；'.join(f"{row['side']}：{row['reason']}" for row in blocked)
            raise RuntimeError('补拍观察路径均未通过，未发送补拍运动：'+details)
        raise RuntimeError('主动观察未获得可靠瓶体几何或安全侧视路径；详见 active_perception.json，未执行抓取')
    except Exception as error:
        if report['status']!='exhausted':report['status']='stopped'
        if independent and report['views'] and report['views'][-1]['status']=='recognizing':
            report['views'][-1].update(status='rejected',reason=str(error))
            report['failure_stage']='second_observation_recognition'
        report['error']=str(error)
        if hasattr(error,'report'):report['failure_diagnostics']=error.report
        save();raise


def recognize_with_view_retry(arm,before,q,run,client,c,pixel,stop,*,execute,extra_frames=None,
                              target_search=None):
    """Use a configured independent second observation or legacy view retry."""
    allow_reposition=execute and c.get('allow_observation_reposition',True)
    independent=(allow_reposition and pixel is None and independent_second_observation_enabled(c))
    recover_geometry=(allow_reposition and pixel is None
                      and not independent
                      and c.get('bottle_active_perception',{}).get('enabled',False))
    search_options={'target_search':target_search} if target_search is not None else {}
    try:
        previous_recovery=(target_search.recover_geometry_before_next_target
                           if target_search is not None else False)
        if target_search is not None:target_search.recover_geometry_before_next_target=recover_geometry
        try:
            result=(recognize(before,run,client,c,pixel,stop,extra_frames=extra_frames,**search_options)
                    if extra_frames else recognize(before,run,client,c,pixel,stop,**search_options))
        finally:
            if target_search is not None:target_search.recover_geometry_before_next_target=previous_recovery
        return result,before,q
    except (BottleGeometryFailure,BottleSelectionError,BottleTargetRejected) as error:
        if independent:
            return recover_bottle_geometry(arm,error,run,client,c,stop,
                observation_frame=before,**search_options)
        if not isinstance(error,BottleGeometryFailure):raise
        if (not allow_reposition or pixel is not None or not error.retryable
                or not c.get('bottle_active_perception',{}).get('enabled',False)):
            raise
        return recover_bottle_geometry(arm,error,run,client,c,stop,**search_options)
    except NoBottleDetected as error:
        # A pixel belongs to the original image; never transfer that selection
        # to a moved camera or select a different bottle automatically.
        if not allow_reposition or pixel is not None:raise
        if independent:
            return recover_bottle_geometry(arm,error,run,client,c,stop,
                observation_frame=before,**search_options)
        if configured_observation(c) is not None:
            write_json(run/'view_retry.json',{
                'status':'not_applicable','reason':'fixed_observation_requires_detected_target',
                'original_error':str(error),
                'motion_commanded':False})
            raise
        # The legacy J5-only tilt is valid solely near joint zero. A fixed
        # six-axis observation pose cannot inherit that motion on a semantic
        # miss; retain the real detection failure instead of masking it with
        # the old tilt-region error.
        try:
            check_view_region(q)
        except RuntimeError:
            write_json(run/'view_retry.json',{
                'status':'not_applicable','reason':'outside_legacy_zero_view_region',
                'original_error':str(error),'joint_deg':np.asarray(q,float).tolist(),
                'motion_commanded':False})
            raise NoBottleDetected(str(error)+'；当前为非零位观察姿态，未执行旧式抬头重试') from error
    report={'status':'checking','amount_deg':VIEW_RETRY_DEGREES,'maximum_retries':1}
    write_json(run/'view_retry.json',report)
    archive=run/'recognition_first';archive.mkdir()
    for name in ('observed.png','observed.npz','detection.png','network'):
        source=run/name
        if source.is_dir():shutil.copytree(source,archive/name)
        elif source.exists():shutil.copy2(source,archive/name)
    try:
        arm.event('view_retry',f'初次未检出瓶子，准备上仰 {VIEW_RETRY_DEGREES:.0f}°；到位后重新检测一次')
        fresh,current=arm.capture();save_frame(run,'view_retry_before',fresh)
        if max(abs(current-q))>.2:raise RuntimeError('识别期间机械臂位置改变，未自动抬高视野')
        check_view_region(current)
        grip=observation_gripper(arm,run,'before_plan');width=grip['opening_mm']
        report['gripper']=grip;write_json(run/'view_retry.json',report)
        arm.event('view_retry',f'夹爪反馈稳定：{width:.1f} mm；保持当前开口上仰 {VIEW_RETRY_DEGREES:.0f}°')
        plan=plan_detection_view_raise(fresh,cancel=arm.cancel_check)
        write_json(run/'view_retry_plan.json',plan)
        target=np.asarray(plan['path_deg'][-1],float)
        ready=arm.state(holding=width)
        if max(abs(np.asarray(ready['joints_mdeg'])/1000-current))>.2:
            raise RuntimeError('抬高视野前机械臂位置改变')
        arm.cancel_check()
        go_bottle_observation(arm,target,holding=width)
        after,actual=arm.capture();save_frame(run,'view_retry_after',after)
        consensus_frames=[]
        if ('capture_stability_checked' in after or
                ('capture_image_motion_px' in after and 'joint_span_mdeg' in after)):
            after,consensus_frames,actual,_=capture_bottle_observation_set(
                arm,after,actual,c,stop)
            save_frame(run,'view_retry_after',after)
        if max(abs(actual-target))>.2 or max(abs((actual-current)[[0,1,2,3,5]]))>.2:
            raise RuntimeError('抬高视野后关节未到位或其他关节发生偏移')
        arm.state(holding=width)
        report.update(status='redetecting',initial_deg=current.tolist(),target_deg=target.tolist(),
                      actual_deg=actual.tolist(),motion_verification='fresh_joint_feedback',
                      background_matching_required=False)
        write_json(run/'view_retry.json',report)
        arm.event('view_retry','视野已上仰到位，正在用新图像重新检测瓶子')
        try:
            g=(recognize(after,run,client,c,None,stop,extra_frames=consensus_frames,**search_options)
               if consensus_frames else recognize(after,run,client,c,None,stop,**search_options))
        except BottleGeometryFailure as error:
            active=c.get('bottle_active_perception',{})
            # The legacy semantic-miss tilt already consumed one extra view.
            # Geometry recovery shares, rather than resets, the view-count cap.
            remaining=int(active.get('max_extra_views',2))-1
            if not active.get('enabled',False) or not error.retryable or remaining<1:raise
            report['status']='geometry_recovery';write_json(run/'view_retry.json',report)
            recovered=recover_bottle_geometry(arm,error,run,client,
                {**c,'bottle_active_perception':{**active,'max_extra_views':remaining}},stop,**search_options)
            report['status']='detected';write_json(run/'view_retry.json',report)
            return recovered
        report['status']='detected';write_json(run/'view_retry.json',report)
        return g,after,actual
    except Exception as error:
        report.update(status='stopped',error=str(error));write_json(run/'view_retry.json',report)
        raise


def planning_progress_text(report,label='抓取规划'):
    evaluated=report['candidate_search']['evaluated_candidates']
    title=label+'完成' if report['status']=='planned' else label
    text=(f"{title}：{report['elapsed_s']:.1f}/{report['budget_s']:g} 秒，"
          f"已评估 {evaluated}/{report['candidate_count']}")
    if report['candidate_index']:
        text+=f"，当前候选 {report['candidate_index']} 号"
    return text+f"，{report['phase']}"


def plan_pick(q,g,c,cancel=lambda:None,*,timeout_s=30.,progress=None,reference=None,
              candidate_provider=None,geometry_backend=None,route_validator=None):
    if not np.isfinite(timeout_s) or not 1<=timeout_s<=120:
        raise ValueError('规划时间预算必须为 1–120 秒')
    g={**g,'planning_object_margin_m':float(c.get('planning_object_margin_m',.004)),
       'camera_target_collision_check_enabled':c.get('bottle_camera_clearance_check_enabled',True),
       'parallel_opening':bool(c.get('bottle_parallel_open',True))}
    errors=[];rejections=[];started=time.monotonic();last_progress=-float('inf')
    candidate_index=0;phase='生成候选';candidates=[];location_policy={}
    search={'policy':'first_fully_feasible','evaluated_candidates':0,
            'endpoint_check_attempts':0,'endpoint_feasible_candidates':0,
            'full_path_attempts':0,'selected_candidate_index':None,'stop_reason':None}
    evaluations=[]
    def search_summary():
        remaining=max(0,len(candidates)-search['evaluated_candidates'])
        return {**search,'unevaluated_candidates':remaining,
                'stopped_early':search['selected_candidate_index'] is not None and remaining>0}
    def report(status):
        return {'status':status,'elapsed_s':time.monotonic()-started,'budget_s':timeout_s,
                'candidate_index':candidate_index,'candidate_count':len(candidates),'phase':phase,
                'rejected_candidates':list(rejections),'motion_commanded':False,
                'grasp_location_policy':location_policy,'candidate_search':search_summary()}
    def check(status='planning'):
        nonlocal last_progress
        cancel()
        elapsed=time.monotonic()-started
        if elapsed>timeout_s:
            raise PlanningFailure(f'抓取规划超过 {timeout_s:g} 秒，正在检查候选 {candidate_index}/{len(candidates)} 的{phase}；'
                                  '未发送运动，详见 planning_failure.json',report('timeout'))
        if progress and elapsed-last_progress>=2:
            progress(report(status));last_progress=elapsed
    # Use straight body bands verified in this frame. A fixed low center can
    # put the wrist camera inside a tall bottle even when the fingers fit.
    centers=g.get('grip_centers_m') or [g['grip_center_m']]
    centers=sorted(centers,key=lambda point:point[2],reverse=True)
    pitch_candidates=tuple(c.get('grasp_pitch_candidates_deg',[15,20,25,30]))
    preferred_pitch=float(c.get('preferred_grasp_pitch_deg',15))
    alignment_options=({'align_to_object_axis':True} if c.get('align_grasp_to_bottle_axis',False) else {})
    # External generators replace proposals only; all geometry, IK, path,
    # closure and loaded-lift checks below remain shared with the native flow.
    candidates=(candidate_provider or grasp_candidates)({**g,'grip_centers_m':centers},guard.CAL,
                                pitches=pitch_candidates,**alignment_options)
    visibility={'status':'unavailable','reason':'未提供本次观察帧'}
    if reference is not None:
        phase='视野保持评估';check()
        candidates,visibility=rank_visible_candidates(candidates,reference,g,c,cancel=check)
    candidates,location_policy=rank_middle_candidates(candidates,g,c)
    if location_policy.get('status')=='enabled':
        if location_policy.get('height_mode')=='absolute_m':
            allowed=location_policy['allowed_body_band_m']
            band_label=f'桌面以上 {allowed[0]*1000:g}–{allowed[1]*1000:g} mm'
        else:
            allowed=location_policy['allowed_body_band_fraction']
            band_label=f'瓶高 {allowed[0]*100:g}%–{allowed[1]*100:g}%'
        candidates=[item for item in candidates if item['grasp_location']['in_allowed_body_band']]
        location_policy.update(require_middle=False,require_body_band=True,fallback_to_other_heights=False,
                               candidate_count=len(candidates),
                               policy=f'{band_label}；优先尝试 {preferred_pitch:g}° 俯角，组内沿用高度和视野排序；首条完整可行路径即采用')
        if not candidates:
            raise PlanningFailure(f'未找到有可靠深度支持的瓶身 {band_label} 夹持候选；未发送运动',report('no_body_candidates'))
    # Apply pitch priority after visibility/height ranking so these earlier
    # sorts cannot displace the preferred pitch. Stable sorting retains their
    # order within the preferred group and within the complete fallback set.
    candidates=sorted(candidates,key=lambda candidate:
        abs(float(candidate.get('pitch_deg',preferred_pitch))-preferred_pitch)>1e-9)
    # Preserve every candidate and return the first fully checked path.
    # There is no candidate cap; other pitches remain available as fallback.
    search['candidate_count_after_filter']=len(candidates)
    from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
    joint_bounds=np.asarray(LIMITS_MDEG,float)/1000
    joint_margin=float(c.get('joint_limit_margin_deg',.5))
    # Use only the physical nominal joint limits for the bottle approach.
    approach_joint_margin=0.0
    def check_joint_margin(*poses,margin=joint_margin):
        for pose in poses:
            pose=np.asarray(pose,float)
            if np.any(pose<=joint_bounds[:,0]+margin) or np.any(pose>=joint_bounds[:,1]-margin):
                axis=int(np.flatnonzero((pose<=joint_bounds[:,0]+margin)
                                        |(pose>=joint_bounds[:,1]-margin))[0])
                raise RuntimeError(f'J{axis+1} 目标 {pose[axis]:.3f}° 距名义限位不足 {margin:.1f}°')
    for candidate_index,candidate in enumerate(candidates,1):
        search['evaluated_candidates']=candidate_index
        phase='逆运动学';candidate_started=time.monotonic();check()
        evaluation={'index':candidate_index}
        try:
            grasp=candidate['T_base_flange'].copy()
            grasp[:3,3]-=c.get('grasp_standoff_m',.012)*grasp[:3,2]
            pre=grasp.copy();pre[:3,3]-=c.get('pregrasp_distance_m',.060)*pre[:3,2]
            gpu=candidate.get('gpu_solution')
            if gpu:
                qpre=np.asarray(gpu['pregrasp_deg'],float)
                qgrasp=np.asarray(gpu['grasp_deg'],float);check()
            else:
                qpre=solve_ik(pre,q,guard.CAL);check()
                qgrasp=solve_ik(grasp,qpre,guard.CAL);check()
            check_joint_margin(qpre,qgrasp,margin=approach_joint_margin)
            travel=float(np.abs(qpre-q).sum()+np.abs(qgrasp-qpre).sum())
            # Keep these diagnostics without using them to defer validation
            # in favour of another, not-yet-feasible candidate.
            evaluation.update(
                height_cost_mm=float(candidate.get('grasp_location',{}).get('distance_from_middle_mm',0.)),
                pitch_cost_deg=abs(float(candidate.get('pitch_deg',preferred_pitch))-preferred_pitch),
                joint_travel_deg=travel)
            prepare=np.asarray(q,float).copy()
            # Validate this IK solution immediately. Never promote a colliding
            # endpoint to a provisional best or solve four more candidates first.
            phase='端点碰撞'
            search['endpoint_check_attempts']+=1
            endpoint_options={}
            if geometry_backend is not None and geometry_backend.mesh_collision:
                values=geometry_backend.kinematics([qpre,qgrasp],g,c['actual_max_opening_m'],cancel=check)
                endpoint_options['kinematics']=values['samples']
            robot_collision([qpre,qgrasp],g,opening=c['actual_max_opening_m'],cancel=check,
                            stop_on_first=True,**endpoint_options)
            phase='双指夹持位置'
            closure_options=({'geometry_backend':geometry_backend}
                             if geometry_backend is not None and geometry_backend.mesh_collision else {})
            closure=check_closure_geometry(qgrasp,g,c,check,**closure_options)
            camera_clearance=min((row['camera_can_clearance_m'] for row in closure),default=float('inf'))
            required_clearance=c.get('planning_camera_clearance_m',.0075)
            camera_target_check=c.get('bottle_camera_clearance_check_enabled',True)
            checked_camera_clearance=(camera_clearance if camera_target_check else
                min((row['camera_obstacle_clearance_m'] for row in closure
                     if row.get('camera_obstacle_clearance_m') is not None),default=float('inf')))
            if checked_camera_clearance<required_clearance:
                subject='瓶体' if camera_target_check else '邻近障碍物'
                raise RuntimeError(f'相机与{subject}规划净空 {checked_camera_clearance*1000:.5f} mm，'
                                   f'小于停位余量要求 {required_clearance*1000:.2f} mm')
            search['endpoint_feasible_candidates']+=1
            search['full_path_attempts']+=1
            path_rank=search['full_path_attempts']
            phase='端点通过，验收完整路径';check('candidate_selected')
            phase='提起逆运动学';check()
            if geometry_backend is None:
                lift=grasp.copy();lift[:3,3]+=planned_lift_displacement(g,c);qlift=solve_ik(lift,qgrasp,guard.CAL)
                attached=np.linalg.inv(grasp)@object_transform(g)
            phase='接近路径'
            if gpu:
                from curobo_bridge import dense_joint_path
                if geometry_backend is not None:
                    minimum=float('inf')
                    for row in gpu['approach_route']['waypoints']:
                        path=dense_joint_path(row['trajectory_deg'])
                        path_g=approach_geometry(g,row['name'],c['actual_max_opening_m'])
                        values=geometry_backend.kinematics(path,path_g,c['actual_max_opening_m'],cancel=check)
                        robot_collision(path,path_g,opening=c['actual_max_opening_m'],cancel=check,
                                        stop_on_first=True,kinematics=values['samples'])
                        minimum=min(minimum,float(min(values['finger_table_clearance_m'])))
                        if minimum<BOTTLE_PLANNING_CLEARANCE_M:
                            raise RuntimeError(f'GPU 接近路径离桌仅 {minimum*1000:.1f} mm；'
                                               f'低于现有 {BOTTLE_PLANNING_CLEARANCE_M*1000:g} mm 余量')
                else:
                    scene=bottle_approach_scene(g,c)
                    minimum=float('inf')
                    for waypoint in gpu['approach_route']['waypoints']:
                        path=dense_joint_path(waypoint['trajectory_deg'])
                        path_g=approach_geometry(g,waypoint['name'],c['actual_max_opening_m'])
                        robot_collision(path,path_g,
                                        opening=c['actual_max_opening_m'],cancel=check,stop_on_first=True)
                        for pose in path:
                            check();clearance=finger_table_clearance(scene,pose,g['table'])
                            minimum=min(minimum,clearance)
                            if clearance<BOTTLE_PLANNING_CLEARANCE_M:
                                raise RuntimeError(f'GPU 接近路径离桌仅 {clearance*1000:.1f} mm；'
                                                   f'低于现有 {BOTTLE_PLANNING_CLEARANCE_M*1000:g} mm 余量')
                gpu['approach_route'].update(minimum_finger_table_clearance_m=minimum,
                    minimum_required_clearance_m=BOTTLE_PLANNING_CLEARANCE_M)
            else:
                for a,b in ((q,qpre),(qpre,qgrasp)):
                    robot_collision(segment(a,b),g,opening=c['actual_max_opening_m'],cancel=check,
                                    stop_on_first=True)
            # Validate the chosen execution path. The synchronized profile
            # follows a common host progress clock; the endpoint profile
            # checks the same direct nominal route but leaves interpolation to
            # the PiPER controller; staged remains the historical fallback.
            approach_route=gpu['approach_route'] if gpu else plan_approach_waypoints(q,qpre,qgrasp,g,c,check)
            phase='带瓶提起路径'
            lift_options={'geometry_backend':geometry_backend} if geometry_backend is not None else {}
            lift_route=plan_guarded_lift(qgrasp,g,c,check,**lift_options)
            qlift=np.asarray(lift_route['lift_deg'])
            attached=np.asarray(lift_route['T_flange_object'])
            placement=c.get('placement')
            if c.get('bottle_transfer',{}).get('profile')=='fixed_waypoints':
                # The commissioned fixed cycle begins after the checked lift.
                # Keep its original controller-owned endpoints in clutter too.
                from bottle_resume_release import fixed_placement
                placement_plan=fixed_placement(c)
                qplace=placement_plan['release_deg']
            elif placement:
                phase='带瓶转运与放置路径'
                qplace=np.asarray(placement['release_joint_deg'],float)
                configured_approach=placement.get('approach_joint_deg')
                if configured_approach is None:
                    raised=model_pose(qplace,guard.CAL['robot_model']).copy()
                    raised[2,3]+=float(placement.get('dynamic_approach_raise_m',.080))
                    qapproach=solve_ik(raised,qplace,guard.CAL)
                    approach_source='dynamic_from_release_cartesian_raise'
                else:
                    qapproach=np.asarray(configured_approach,float)
                    approach_source='calibrated_joint_deg'
                configured_retreat=placement.get('retreat_joint_deg')
                qretreat=(qapproach.copy() if configured_retreat is None
                          else np.asarray(configured_retreat,float))
                retreat_source=('reuse_approach' if configured_retreat is None
                                else 'calibrated_joint_deg')
                check_joint_margin(qapproach,qplace,qretreat)
                transfer_route=None
                if c.get('bottle_transfer',{}).get('profile')=='low_v2':
                    from bottle_resume_release import plan_transfer
                    transfer_route=plan_transfer(qlift,qplace,g,attached,c,check)
                else:
                    previous=qlift
                    for target in (qapproach,qplace):
                        robot_collision(segment(previous,target),g,opening=2*g['radius_m'],
                                        attached=attached,cancel=check,stop_on_first=True)
                        previous=target
                    robot_collision(segment(qplace,qretreat),g,
                                    opening=c['actual_max_opening_m'],attached=attached,cancel=check,
                                    stop_on_first=True)
                placement_plan={'release_deg':qplace.tolist(),
                                'release_source':'calibrated_joint_deg',
                                'approach_deg':qapproach.tolist(),
                                'approach_source':approach_source,
                                'retreat_deg':qretreat.tolist(),
                                'retreat_source':retreat_source,'transfer_route':transfer_route}
            else:
                phase='带瓶转运与放置路径'
                qplace=qlift.copy();qplace[0]+=float(c.get('place_j1_delta_deg',150.))
                check_joint_margin(qlift,qplace)
                robot_collision(segment(qlift,qplace),g,opening=2*g['radius_m'],
                                attached=attached,cancel=check,stop_on_first=True)
                placement_plan=None
            if route_validator is not None:
                phase='高桌接近、闭爪和持瓶路径'
                route_validator(approach_route,qlift,check)
            check()
            center=grasp[:3,3]+grasp[:3,:3]@np.asarray(c['tcp_m'])
            search.update(selected_candidate_index=candidate_index,stop_reason='first_fully_feasible')
            evaluation.update(outcome='planned',phase=phase,
                              elapsed_s=time.monotonic()-candidate_started)
            evaluations.append(evaluation)
            if progress:progress(report('planned'))
            return {'prepare_deg':prepare.tolist(),'pregrasp_deg':qpre.tolist(),'grasp_deg':qgrasp.tolist(),
                    'lift_deg':qlift.tolist(),'place_deg':None if qplace is None else np.asarray(qplace).tolist(),
                    'lift_route':lift_route,'approach_route':approach_route,
                    'prepare_required':False,'joint_travel_deg':travel,'path_rank':path_rank,
                    'path_policy':'单次 RGB-D 定位后直接求解预抓取/夹取姿态；运动中不重新检测或修改目标',
                    'motion_profile':c.get('bottle_motion_profile','staged'),
                    'initial_deg':q.tolist(),'T_flange_object':attached.tolist(),
                    'grasp_tcp_m':center.tolist(),'grasp_standoff_m':c.get('grasp_standoff_m',.012),
                    'pregrasp_distance_m':c.get('pregrasp_distance_m',.060),
                    'grasp_proposal':candidate.get('proposal',{}),
                    'closure_geometry':closure,'grasp_contact_geometry':g.get('grasp_contact_geometry'),
                    'planning_seconds':time.monotonic()-started,
                    'camera_clearance_m':camera_clearance,
                    'camera_target_collision_check_enabled':camera_target_check,
                    'required_planning_camera_clearance_m':required_clearance,
                    'planning_budget_s':timeout_s,'candidate_index':candidate_index,'candidate_count':len(candidates),
                    'candidate_search':{**search_summary(),'evaluations':evaluations},
                    'candidate_rejections':rejections,
                    'visibility_planning':visibility,'visibility_prediction':candidate.get('visibility_prediction'),
                    'grasp_location_policy':location_policy,'grasp_location':candidate.get('grasp_location'),
                    'grasp_pitch_deg':candidate.get('pitch_deg'),'grasp_yaw_deg':candidate.get('yaw_deg'),
                    'preferred_grasp_pitch_deg':preferred_pitch,
                    'pose_source':'single_rgbd_base_coordinates','relocalization_during_motion':False,
                    'place_j1_delta_deg':(None if placement_plan and placement_plan.get('profile')=='fixed_waypoints'
                                          else float(c.get('place_j1_delta_deg',150.))),
                    'placement':placement_plan,
                    'T_base_grasp_flange':grasp.tolist(),
                    'rejected_candidates':errors,
                    'planning_scope':('approach_grasp_40mm_lift_only'
                                      if placement_plan and placement_plan.get('profile')=='fixed_waypoints'
                                      else 'complete_pick_place_path'),
                    'collision_scope':('接近/夹持/提起含独立邻瓶，提起后使用固定标点'
                                       if scene_obstacles(g) and placement_plan and placement_plan.get('profile')=='fixed_waypoints' else
                                       '仅接近、夹持和抬升的机器人/桌面/相机/目标瓶模型'
                                       if placement_plan and placement_plan.get('profile')=='fixed_waypoints'
                                       else '机器人/桌面/相机/目标瓶；要求其余物体已移出完整路径'),
                    'experimental':True}
        except (StopRequested,PlanningFailure):raise
        except RuntimeError as e:
            errors.append(str(e))
            evaluation.update(outcome='rejected',phase=phase,reason=str(e),
                              elapsed_s=time.monotonic()-candidate_started)
            evaluations.append(evaluation)
            rejections.append({'index':candidate_index,'pitch_deg':candidate.get('pitch_deg'),
                               'yaw_deg':candidate.get('yaw_deg'),'phase':phase,'reason':str(e),
                               'grasp_location':candidate.get('grasp_location'),
                               'transfer_diagnostic':getattr(e,'transfer_report',None),
                               'elapsed_s':time.monotonic()-candidate_started})
    search['stop_reason']='candidates_exhausted'
    transfer_rejections=[row for row in rejections if row['phase']=='带瓶转运与放置路径']
    if transfer_rejections:
        details=report('no_feasible_path')
        details.update(deepest_phase='带瓶转运与放置路径',
                       grasp_and_lift_feasible_candidates=len(transfer_rejections))
        reasons=list(dict.fromkeys(row['reason'] for row in transfer_rejections))
        raise PlanningFailure('已有可行的瓶身抓取和抬升姿态，但后续转运/放置规划未通过：'
                              +'；'.join(reasons)+'；详见 planning_failure.json',details)
    if location_policy.get('status')=='enabled':
        if location_policy.get('height_mode')=='absolute_m':
            allowed=location_policy['allowed_body_band_m']
            prefix=f'桌面以上 {allowed[0]*1000:g}–{allowed[1]*1000:g} mm 瓶身范围内没有可行的近水平抓取路径'
        else:
            allowed=location_policy['allowed_body_band_fraction']
            prefix=f'瓶身 {allowed[0]*100:g}%–{allowed[1]*100:g}% 范围内没有可行的近水平抓取路径'
    else:prefix='没有可行抓取路径'
    raise PlanningFailure(prefix+'：'+'；'.join(dict.fromkeys(errors)),report('no_feasible_path'))


def verify_object(before,after,q,g,median=2.5,p90=8,*,allow_tracking=False):
    try:evidence=guard.vision_check(before,after,q,g['reference_roi'],feature_contrast=.01)
    except guard.VisualFeatureError as error:
        if not allow_tracking:raise
        evidence=guard.optical_flow_check(before,after,q,g['reference_roi'])
        evidence['sift_feature_failure']=error.vision_evidence
    evidence['base_check_passed']=evidence['passed']
    evidence['limits_mm']={'median':median,'p90':p90}
    errors=np.array([evidence['median_error_mm'],evidence['p90_error_mm']])
    evidence['passed']=bool(np.isfinite(errors).all() and np.all(errors<=[median,p90]))
    if not evidence['passed']:raise ObjectConsistencyError(evidence)
    # Preserve only the matched target region for the next visual check.
    bounds=np.array(evidence['feature_bounds_px'])
    after['can_mask']=np.zeros(after['depth'].shape,np.uint8)
    x0,y0,x1,y1=np.rint(bounds).astype(int)
    after['can_mask'][max(0,y0):min(530,y1+1),max(0,x0):min(848,x1+1)]=255
    after['minimum_depth_m']=.05
    g['reference_roi']=[int(max(0,x0)),int(max(0,y0)),int(min(848,x1+1)),int(min(530,y1+1))]
    return evidence


def refresh_approach_mask(frame,q,g):
    """Include newly visible target texture, using frozen geometry and live depth.

    Only for an ungrasped stationary target. Never use this on a lifted object.
    Geometry is not refitted and metric motion acceptance is not relaxed.
    """
    measured={**frame,'depth':frame['depth_consensus_m']}
    points,uv,_=masked_cloud(measured,np.ones(frame['depth'].shape,bool),guard.camera(q))
    axis=np.asarray(g['axis']);bottom=np.asarray(g['bottom_center_m'])
    delta=points-bottom;along=delta@axis
    radius=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    keep=(along>.020)&(along<g.get('collision_height_m',g['height_m'])+.004)&(radius<g['radius_m']+.004)
    pixels=uv[keep].astype(int);mask=np.zeros(frame['depth'].shape,np.uint8)
    mask[pixels[:,1],pixels[:,0]]=255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    mask=cv2.erode(mask,np.ones((3,3),np.uint8))
    # Depth holes can split one bottle into a dominant body and small islands.
    # Rank by overlap with the verified region, not global component size;
    # never merge islands or select a comparably supported second foreground.
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    x0,y0,x1,y1=g['reference_roi']
    ids,counts=np.unique(labels[max(0,y0):min(mask.shape[0],y1),max(0,x0):min(mask.shape[1],x1)],return_counts=True)
    total=int(counts[ids!=0].sum())
    components=sorted([{'label':int(i),'area_px':int(stats[i,cv2.CC_STAT_AREA]),'overlap_px':int(n)}
                       for i,n in zip(ids,counts) if i and stats[i,cv2.CC_STAT_AREA]>=100],
                      key=lambda item:item['overlap_px'],reverse=True)
    fraction=components[0]['overlap_px']/total if components and total else 0.
    report={'components':components,'verified_roi':list(g['reference_roi']),
            'total_overlap_px':total,'dominant_overlap_fraction':fraction,
            'minimum_overlap_px':100,'minimum_dominant_fraction':.95}
    if not components or components[0]['overlap_px']<100 or fraction<.95:
        raise ObjectAssociationError(report)
    mask=(labels==components[0]['label']).astype(np.uint8)*255
    ys,xs=np.where(mask)
    frame['can_mask']=mask;frame['minimum_depth_m']=.05
    g['reference_roi']=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]
    return {**report,'status':'associated','selected_label':components[0]['label']}


def finger_table_clearance(scene,q,table):
    """Signed fingertip clearance against both the observed and nominal table."""
    transforms=scene.transforms(q)
    normal=np.asarray(table['normal'],float)
    offset=float(table['offset'])
    minimum=float('inf')
    for name in ('link7','link8'):
        pose=transforms[name]
        vertices=scene.vertices[name]@pose[:3,:3].T+pose[:3,3]
        minimum=min(minimum,float(np.min(vertices@normal+offset)),
                    float(np.min(vertices[:,2]-.015)))
    return minimum


def bottle_approach_scene(g,c):
    """Build the shared lightweight robot scene used by approach checks."""
    bottom=np.asarray(g['bottom_center_m']);axis=np.asarray(g['axis'])
    height=g.get('collision_height_m',g['height_m']);center=bottom+axis*height/2
    return Scene(guard.CAL,[*center[:2],g['radius_m']],opening=c['actual_max_opening_m'],
                 can_center_z=center[2],can_axis=axis,can_height=height+.004,
                 gripper_offset_m=[0,.0027,0],
                 # Execution's live Scene guard uses a 4 mm minimum margin.
                 # Never accept an approach that only passes a smaller margin.
                 can_radius_margin=max(.004,c.get('planning_object_margin_m',.004)),
                 obstacles=scene_obstacles(g),neighbor_opening_sweep_m=g.get('neighbor_opening_sweep_m'),
                 camera_target_check_enabled=c.get('bottle_camera_clearance_check_enabled',True))


def approach_allowed_contacts(name):
    """Share the grasp-descent contact policy across planning and execution."""
    return ('link7','link8') if name=='grasp' or name.startswith('grasp_step_') else ()


def plan_approach_waypoints(start,pregrasp,grasp,g,c,cancel=lambda:None,*,scene=None,
                            full_async_envelope=None):
    """Check the selected bottle approach before any motion is sent.

    ``endpoint`` keeps the direct pregrasp/grasp route, but its bottle
    approach is executed on the same shared six-axis time base as the
    explicit ``synchronized`` profile. The final lift and transfer may still
    use controller-owned endpoints. Offline checks follow the coordinated
    joint progress for all six axes. The configured check policy determines
    whether measured geometry is checked during travel or only at arrival.
    """
    screening=(full_async_envelope is None and
               bool(c.get('planning_approach_screening',False)))
    if full_async_envelope is None:
        full_async_envelope=True
    screen_spacing=float(c.get('planning_screen_spacing_deg',2.0)) if screening else .5
    start=np.asarray(start,float);pregrasp=np.asarray(pregrasp,float)
    grasp=np.asarray(grasp,float)
    wrist=start.copy();wrist[4]=pregrasp[4]
    prefix=[('wrist_orientation',wrist),('pregrasp',pregrasp)]
    profiles=[('direct',prefix+[('grasp',grasp)])]
    # A coordinated alignment waypoint can keep the subsequent joint segment
    # clear of the bottle even when the final pregrasp is clear. All six axes
    # remain part of each target; unchanged axes simply hold their values.
    aligned=wrist.copy();aligned[[0,3,5]]=pregrasp[[0,3,5]]
    aligned_prefix=[('wrist_orientation',wrist),('align_before_descent',aligned),
                    ('pregrasp',pregrasp)]
    profiles.append(('aligned_direct',aligned_prefix+[('grasp',grasp)]))
    motion_profile=c.get('bottle_motion_profile','staged')
    synchronized=motion_profile=='synchronized'
    endpoint=motion_profile=='endpoint'
    if synchronized or endpoint:
        # Do not use the old fixed-J5 preparation.  Try direct six-axis
        # endpoints first and then a high-clearance multi-axis alignment
        # waypoint. The selected approach route is paced by the shared
        # six-axis clock at execution time.
        if synchronized:
            profiles=[('synchronized',[('pregrasp',pregrasp),('grasp',grasp)])]
        else:
            profiles=[('endpoint_direct',[('pregrasp',pregrasp),('grasp',grasp)]),
                      ('endpoint_aligned',[('align_before_descent',aligned),
                                           ('pregrasp',pregrasp),('grasp',grasp)])]
    if scene is None:
        scene=bottle_approach_scene(g,c)
    def critical_corner_poses(previous,target,delta):
        """Return the small asynchronous screening set used before full FCL."""
        seen=set()
        def add(pose):
            key=tuple(np.asarray(pose,float))
            if key in seen:return None
            seen.add(key);return pose
        for axis_index in delta:
            pose=previous.copy();pose[axis_index]=target[axis_index]
            value=add(pose)
            if value is not None:yield value
            pose=target.copy();pose[axis_index]=previous[axis_index]
            value=add(pose)
            if value is not None:yield value
        if any(axis_index in delta for axis_index in (1,2)) and 4 in delta:
            pose=target.copy();pose[4]=previous[4]
            value=add(pose)
            if value is not None:yield value
            pose=previous.copy();pose[4]=target[4]
            value=add(pose)
            if value is not None:yield value

    pose_checks={}
    def check_profile(waypoints, *, use_full_corners, spacing):
        minimum=float('inf');previous=start
        for name,target in waypoints:
            # Only final grasp descent may touch the target with the open
            # fingers. Preparation stages remain contact-free.
            allowed=approach_allowed_contacts(name)
            path_g=approach_geometry(g,name,c['actual_max_opening_m'])
            if scene_obstacles(g):scene.neighbor_opening_sweep_m=path_g.get('neighbor_opening_sweep_m')
            delta=np.flatnonzero(abs(target-previous)>1e-9)
            poses=segment(previous,target,spacing=spacing)
            check_scope=('同步插值路径' if synchronized else
                         'MOVEJ六轴联合路径' if endpoint else
                         ('名义插值路径' if name=='grasp' else '异步关节包络'))
            # Endpoint MOVEJ is judged as one coordinated six-axis joint
            # segment. Do not synthesize partial-joint corner poses: those
            # represent a single-axis-first motion that is not commanded.
            if not endpoint and name!='grasp' and not synchronized:
                if use_full_corners:
                    def all_corners():
                        for bits in itertools.product((0,1),repeat=len(delta)):
                            pose=previous.copy();pose[delta]=np.where(bits,target[delta],previous[delta])
                            yield pose
                    corners=all_corners()
                else:
                    corners=critical_corner_poses(previous,target,delta)
                poses=itertools.chain(poses,corners)
            for pose in poses:
                cancel()
                key=(allowed,tuple(path_g.get('neighbor_opening_sweep_m',())),tuple(pose))
                if key not in pose_checks:
                    clearance=finger_table_clearance(scene,pose,g['table'])
                    problems=(scene.check(pose,allowed_can_contacts=allowed,stop_on_first=True)['problems']
                              if clearance>=BOTTLE_PLANNING_CLEARANCE_M else [])
                    pose_checks[key]=(clearance,problems)
                clearance,problems=pose_checks[key]
                minimum=min(minimum,clearance)
                if clearance<BOTTLE_PLANNING_CLEARANCE_M:
                    raise RuntimeError(f'{name} 的{check_scope}离桌仅 {clearance*1000:.1f} mm；'
                                       f'低于 {BOTTLE_PLANNING_CLEARANCE_M*1000:g} mm 余量')
                if problems:
                    raise RuntimeError(f'{name} {check_scope}碰撞：'+', '.join(problems))
            previous=target
        return minimum

    rejected=[]
    for profile,waypoints in profiles:
        try:
            if screening:
                # Reject obvious candidates with a coarse coordinated path.
                # A passing candidate immediately gets the fine check before
                # it is returned.
                check_profile(waypoints,use_full_corners=False,spacing=screen_spacing)
            minimum=check_profile(waypoints,use_full_corners=bool(full_async_envelope),spacing=.5)
            break
        except (StopRequested,PlanningFailure):
            raise
        except RuntimeError as error:
            rejected.append({'profile':profile,'reason':str(error)})
    else:
        raise RuntimeError(('水瓶同步接近路径未通过：' if synchronized else
                            '水瓶控制器终点接近路径未通过：' if endpoint else
                            '水瓶单终点接近路径未通过：')
                           +'; '.join(row['reason'] for row in rejected))
    endpoint_only=c.get('bottle_motion_checks','continuous')=='endpoint_only'
    execution_profile=(('fixed_time_synchronized' if endpoint_only else 'feedback_synchronized')
                       if (synchronized or endpoint) else None)
    return {'waypoints':[{'name':name,'joint_deg':pose.tolist(),
                         **({'execution_profile':execution_profile} if execution_profile else
                            {'execution_profile':'single_endpoint_then_check'} if name=='grasp' else {})}
                        for name,pose in waypoints],
            'minimum_finger_table_clearance_m':minimum,
            'minimum_required_clearance_m':BOTTLE_PLANNING_CLEARANCE_M,
            'profile':profile,'rejected_smoother_profiles':rejected,
            'async_corner_mode':('coordinated_joint_path' if endpoint else
                                 'screened_full' if screening else
                                 'full' if full_async_envelope else 'critical'),
            'grasp_intermediate_targets':0,'grasp_async_envelope_checked':False,
            'grasp_joint_path_checked':bool(endpoint),
            'grasp_path_check':('synchronized_joint_interpolation' if (synchronized or endpoint) else
                                'nominal_joint_interpolation'),
            'joint_progress':('shared_quintic_clock' if (synchronized or endpoint) else
                              'controller_movej_endpoint' if endpoint else 'stage_endpoints'),
            'motion_checks':c.get('bottle_motion_checks','continuous'),
            'clock_policy':('monotonic_wall_time' if endpoint_only and (synchronized or endpoint)
                            else 'feedback_paced' if (synchronized or endpoint) else 'controller'),
            'policy':('接近段按 25 Hz 六轴共享五次时间曲线连续推进，反馈不收速、不暂停轨迹时钟；运动前检查整段路径，到每段终点检查实测姿态，途中仅保留停止、通信、驱动和夹爪状态检查'
                      if endpoint_only and (synchronized or endpoint) else
                      '六轴共享五次时间曲线，同步到预抓取位和夹持位；不插入单轴固定动作；保留整段碰撞、离桌净空与实测反馈检查'
                      if synchronized else
                      '瓶子接近段使用 25 Hz 六轴共享五次时间曲线，避免 PiPER 单次 MOVEJ 的各轴相位差；提起和转运仍使用完整六轴终点；保留整段碰撞、离桌净空与实测反馈检查'
                      if endpoint else
                      '先调整腕部并到预抓取位；预抓取到夹持位只下发一次终点，不生成中间目标；保留名义路径、净空及运动中实测碰撞检查')}


def load_resume_evidence(source):
    """Only resume the specific stopped, never-lifted bottle attempt."""
    source=Path(source).resolve()
    root=(ROOT/'results/user_samples').resolve()
    try:source.relative_to(root)
    except ValueError as error:raise ValueError('续抓记录必须位于本项目的 user_samples 目录') from error
    required=('geometry.json','plan.json','grasp_motion.json',
              'gripper_close_failure.json','error_frame.npz')
    if any(not (source/name).is_file() for name in required):
        raise RuntimeError('续抓记录不完整，不能复用旧抓取位')
    geometry=json.loads((source/'geometry.json').read_text())
    plan=json.loads((source/'plan.json').read_text())
    motion=json.loads((source/'grasp_motion.json').read_text())
    failure=json.loads((source/'gripper_close_failure.json').read_text())
    if failure.get('contact_confirmed') or failure.get('lift_started'):
        raise RuntimeError('原记录不是“到位后闭爪未通过、尚未提起”，不能续抓')
    if np.max(abs(np.asarray(motion['target_deg'])-np.asarray(plan['grasp_deg'])))>.01:
        raise RuntimeError('原记录的夹持目标与到位反馈不一致')
    with np.load(source/'error_frame.npz',allow_pickle=False) as archive:
        reference={key:archive[key].copy() for key in archive.files}
    reference['joint_deg']=np.asarray(motion['actual_deg'],float)
    return geometry,plan,motion,failure,reference


def load_approach_resume_evidence(source):
    """Load only a stopped, open-jaw J5-boundary approach attempt."""
    source=Path(source).resolve();root=(ROOT/'results/user_samples').resolve()
    try:source.relative_to(root)
    except ValueError as error:raise ValueError('续接近记录必须位于本项目的 user_samples 目录') from error
    required=('geometry.json','plan.json','observed.npz','ERROR.json')
    if any(not (source/name).is_file() for name in required):
        raise RuntimeError('续接近记录不完整，不能复用旧瓶体几何')
    if any((source/name).exists() for name in ('contact.json','grasp_check.json','lift_progress.json')):
        raise RuntimeError('原记录已经开始闭爪或提起，不能按空夹爪接近流程续跑')
    error=json.loads((source/'ERROR.json').read_text())
    message=str(error.get('error',''))
    if '关节 5 读数/目标超出名义范围' not in message:
        raise RuntimeError('原记录不是 J5 名义限位导致的接近中止，不能使用此续跑入口')
    geometry=json.loads((source/'geometry.json').read_text())
    old_plan=json.loads((source/'plan.json').read_text())
    if not old_plan.get('placement') or not old_plan.get('approach_route',{}).get('waypoints'):
        raise RuntimeError('原记录缺少完整接近/转运规划，不能续跑')
    names=[row.get('name') for row in old_plan['approach_route']['waypoints']]
    if 'pregrasp' not in names:
        raise RuntimeError('原记录没有可核对的预抓取停位')
    with np.load(source/'observed.npz',allow_pickle=False) as archive:
        reference={key:archive[key].copy() for key in archive.files}
    return geometry,old_plan,reference,error


def resume_placement_config(config,old_plan):
    """Keep current fixed points; otherwise reuse historical basket endpoints."""
    if config.get('bottle_transfer',{}).get('profile')=='fixed_waypoints':
        # Historical runs must not replace the newly requested fixed points.
        return copy.deepcopy(config)
    placement=old_plan['placement'];result=copy.deepcopy(config)
    result['placement']={
        'release_joint_deg':placement['release_deg'],
        'approach_joint_deg':placement['approach_deg'],
        'retreat_joint_deg':placement['retreat_deg'],
    }
    return result


def validate_complete_resume_source(source,plan,config):
    """Full-cycle resume cannot invent a destination or replay an old pick."""
    source=Path(source)
    placement=plan.get('placement') or {}
    fixed=config.get('bottle_transfer',{}).get('profile')=='fixed_waypoints'
    if fixed:
        from bottle_resume_release import fixed_waypoint_settings
        fixed_waypoint_settings(config)
    if (not placement or (not fixed and (
            placement.get('release_source')!='calibrated_joint_deg'
            or not placement.get('transfer_route')
            or config.get('bottle_transfer',{}).get('profile')!='low_v2'
            or config['bottle_transfer'].get('return_home_after_release') is not True))):
        raise RuntimeError('原位完整续抓缺少已标定释放位或完整转运/回零配置')
    if not (fixed and config['bottle_transfer'].get('stop_at_observation_transition',False)):
        check_targets(np.rint(np.asarray(placement['release_deg'])*1000).astype(int).tolist())
    if any((source/name).exists() for name in (
            'bottle_complete_resume_claim.json','contact.json','lift_progress.json',
            'release.json','result.json')):
        raise RuntimeError('来源已有续抓、夹持或提起/释放记录；禁止重复完整续跑')


def verify_approach_resume_state(frame,q,gripper,geometry,old_plan):
    """Fail closed unless the arm is still open at the old pregrasp pose."""
    q=np.asarray(q,float);anchor=np.asarray(old_plan['pregrasp_deg'],float)
    if (q.shape!=(6,) or not np.isfinite(q).all() or anchor.shape!=(6,)
            or np.max(abs(q-anchor))>.5):
        raise RuntimeError('续接近前关节不在上次预抓取停位 0.5° 范围内，不能复用旧瓶体几何')
    if (not gripper.get('enabled') or not 80<=gripper.get('opening_mm',float('nan'))<=86
            or abs(gripper.get('effort_nm',float('inf')))>.22):
        raise RuntimeError('续接近前夹爪不是无负载张开状态，不能继续')
    live_geometry=copy.deepcopy(geometry)
    upper_object_mask(frame,q,live_geometry)
    support=int(np.count_nonzero(frame['can_mask']))
    return {'joint_max_change_deg':float(np.max(abs(q-anchor))),
            'opening_feedback_mm':float(gripper['opening_mm']),
            'effort_nm':float(gripper['effort_nm']),
            'live_upper_bottle_depth_pixels':support,
            'verification':'old_pregrasp_pose_open_jaws_and_live_expected_bottle_geometry'}


def verify_resume_state(reference,q,opening,previous_opening):
    """Both automatic and operator-confirmed resume require the same arm pose."""
    q=np.asarray(q,float)
    anchor=np.asarray(reference['joint_deg'],float)
    if (q.shape!=(6,) or anchor.shape!=(6,) or not np.isfinite(q).all()
            or not np.isfinite(anchor).all() or np.max(abs(q-anchor))>.35):
        raise RuntimeError('续抓前关节姿态已改变超过 0.35°，不能复用旧夹持位')
    if (not np.isfinite(previous_opening) or not 5<opening<86
            or abs(opening-previous_opening)>1.):
        raise RuntimeError('续抓前夹爪开口已改变，不能复用旧夹持状态')
    return {'joint_max_change_deg':float(np.max(abs(q-anchor))),
            'opening_change_mm':float(abs(opening-previous_opening))}


def verify_operator_confirmed_resume(reference,q,g,c,opening,previous_opening):
    """Human confirms the bottle is between the jaws; never assert RGB-D proof."""
    state=verify_resume_state(reference,q,opening,previous_opening)
    scene=Scene(guard.CAL,[10.,10.,.01],opening=c['actual_max_opening_m'],
                gripper_offset_m=[0,.0027,0],check_can=False)
    clearance=finger_table_clearance(scene,q,g['table'])
    problems=scene.check(q)['problems']
    if clearance<BOTTLE_PLANNING_CLEARANCE_M or problems:
        raise RuntimeError(f'续抓当前姿态净空检查未通过：离桌 {clearance*1000:.1f} mm；'
                           +', '.join(problems))
    return {**state,'verification':'operator_confirmed_target_between_jaws',
            'visual_depth_verified':False,'operator_confirmed':True,
            'geometry_source':'previous_run_nominal_geometry',
            'finger_table_clearance_mm':float(clearance*1000)}


def verify_resume_frame(reference,live,q,g,opening,previous_opening):
    """Automatic resume requires matching geometry and an unchanged image."""
    state=verify_resume_state(reference,q,opening,previous_opening)
    if live['color'].shape!=reference['color'].shape or live['depth'].shape!=reference['depth'].shape:
        raise RuntimeError('续抓前相机画幅已改变，无法复核目标')
    upper_object_mask(reference,reference['joint_deg'],g)
    mask=cv2.erode(reference['can_mask'],np.ones((5,5),np.uint8))>0
    depth_a=np.asarray(reference['depth'],float)
    depth_b=np.asarray(live['depth'],float)
    reference_valid=mask&np.isfinite(depth_a)&(depth_a>.05)
    valid=(mask&np.isfinite(depth_a)&np.isfinite(depth_b)
           &(depth_a>.05)&(depth_b>.05))
    if (np.count_nonzero(valid)<3000
            or np.count_nonzero(valid)<.85*np.count_nonzero(reference_valid)):
        fraction=np.count_nonzero(valid)/max(1,np.count_nonzero(reference_valid))
        raise RuntimeError(f'续抓前瓶身有效深度不足：共同有效像素 {np.count_nonzero(valid)}，'
                           f'覆盖率 {fraction:.1%}（要求 85%）；自动复核无法确认目标未移动')
    depth_error=np.abs(depth_a[valid]-depth_b[valid])
    gray_a=cv2.cvtColor(reference['color'],cv2.COLOR_BGR2GRAY)
    gray_b=cv2.cvtColor(live['color'],cv2.COLOR_BGR2GRAY)
    color_error=np.abs(gray_a[valid].astype(float)-gray_b[valid].astype(float))
    result={'matched_bottle_pixels':int(np.count_nonzero(valid)),
            'median_depth_change_mm':float(np.median(depth_error)*1000),
            'p90_depth_change_mm':float(np.percentile(depth_error,90)*1000),
            'median_gray_change':float(np.median(color_error)),
            'p90_gray_change':float(np.percentile(color_error,90)),
            **state,'verification':'rgbd_unchanged_target','visual_depth_verified':True}
    if (result['median_depth_change_mm']>10 or result['p90_depth_change_mm']>25
            or result['median_gray_change']>22 or result['p90_gray_change']>70):
        raise RuntimeError('续抓前瓶身画面或深度已改变，不能沿用上次抓取位：'+json.dumps(result,ensure_ascii=False))
    return result


def move_bottle_approach(arm,target,holding=None,*,target_sent_at_s=None):
    """Advance a bottle-only intermediate endpoint without a settling dwell.

    Send once and advance only on fresh feedback within the existing position
    tolerance. This is not open-loop streaming or Cartesian path blending.
    The final grasp endpoint still uses Controller.go's single settling check.
    Shared/bag motion policies are deliberately not changed.
    """
    target=np.asarray(target,float)
    if target.shape!=(6,) or not np.isfinite(target).all():
        raise ValueError('关节目标必须是六个有限数值')
    command=np.rint(target*1000).astype(int)
    check_targets(command.tolist());arm.cancel_check()
    try:
        arm.endpoint_motion_active=True
        initial=fresh_bottle_state(arm,holding=holding)
        arm.check_feedback_targets(initial['joints_mdeg'])
        baseline=np.asarray(initial['timestamps'],float)
        start=np.asarray(initial['joints_mdeg'],float)
        distance=float(np.max(abs(command-start)))/1000
        timeout=min(300.,8.+distance*5/arm.speed)
        arm.cancel_check()
        if target_sent_at_s is None:
            arm.robot.MotionCtrl_2(1,1,arm.speed,0)
            arm.robot.JointCtrl(*command.tolist());arm.touched_arm=True
        sent_at=time.time() if target_sent_at_s is None else target_sent_at_s
        arm.event('moving','连续接近至 '+str(np.round(target,3).tolist()),
                  target_mdeg=command.tolist(),speed_percent=arm.speed)
        started=time.monotonic();progress_at=started
        best_error=float(np.max(abs(command-start)))
        arrived=False;failure_reason='total_timeout'
        while True:
            arm.cancel_check();s=arm.state(holding=holding)
            arm.check_feedback_targets(s['joints_mdeg'])
            actual=np.asarray(s['joints_mdeg'],float)/1000
            if not endpoint_checks_only(arm) and arm.motion_guard is not None:
                arm.motion_guard(actual)
            error=command-np.asarray(s['joints_mdeg'])
            fresh=bool(np.all(np.asarray(s['timestamps'],float)>np.maximum(baseline,sent_at)))
            now=time.monotonic()
            if fresh and best_error-float(np.max(abs(error)))>=100:
                best_error=float(np.max(abs(error)));progress_at=now
            row={'time':time.time(),'target_mdeg':command.tolist(),
                 'actual_mdeg':s['joints_mdeg'],'error_mdeg':error.tolist(),
                 'elapsed_s':now-started,'transmissions':1,'state':s,
                 'motion':'smooth','timeout_s':timeout,'speed_percent':arm.speed,
                 'arrival_tolerance_mdeg':arm.arrival_tolerance_mdeg,
                 'arrival_policy':'fresh_position_without_settling_dwell',
                 'fresh_after_command':fresh}
            with (arm.run/'joint_motion.jsonl').open('a') as log:
                log.write(json.dumps(row)+'\n')
            if fresh and np.max(abs(error))<arm.arrival_tolerance_mdeg:
                arrived=True
                arm.event('waypoint_reached','中间接近点已达位置容差，直接衔接下一段',**row)
                break
            if now-progress_at>=8.:
                failure_reason='no_progress';break
            if now-started>=timeout:break
            arm.wait(.05)
        if not arrived:
            arm.motion_failure={**row,'reason':failure_reason}
            write_json(arm.run/'joint_motion_failure.json',arm.motion_failure)
            raise RuntimeError('水瓶连续接近未取得新鲜到位反馈；停止，不继续下一段')
    finally:
        arm.endpoint_motion_active=False
        arm.active_segment=None
    arm.check_pose(actual)
    if (endpoint_checks_only(arm) and arm.motion_guard is not None
            and arm.motion_guard is not arm.pose_guard):
        arm.motion_guard(actual)
    return actual


def stream_bottle_approach(arm,target,holding=None,*,joint_path_deg=None):
    """Keep the bottle approach on one shared six-axis time base.

    The PiPER ``JointCtrl`` endpoint command does not synchronize arrival
    times for independently rate-limited joints.  The bottle approach
    therefore uses a 25 Hz setpoint stream; each setpoint contains all six
    joints and follows the prechecked joint line. In endpoint-only mode,
    measured lag never slows or pauses the planned time curve.
    """
    from gbag_motion import stream_to_landmark
    fresh_bottle_state(arm,holding=holding)
    if endpoint_checks_only(arm):
        if joint_path_deg is not None:
            raise ValueError('连续轨迹禁止降级为仅检查终点')
        return stream_bottle_fixed_time(arm,target,holding,
                       speed_factor=getattr(arm,'bottle_approach_speed_factor',BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR),
                       command_period_s=BOTTLE_APPROACH_COMMAND_PERIOD_S)
    options = {} if joint_path_deg is None else {'joint_path_deg':joint_path_deg}
    stream_to_landmark(arm,target,holding,**options,
                       tracking_pause_deg=.30,tracking_resume_deg=.20,
                       wrist_tracking_allowance_deg=.15,
                       command_error_budget_deg=.48,
                       trajectory_speed_factor=BOTTLE_APPROACH_TRAJECTORY_SPEED_FACTOR,
                       command_period_s=BOTTLE_APPROACH_COMMAND_PERIOD_S)


def approach_bottle(arm,before,q,target,g,opening,name,*,trajectory=None,
                    trajectory_times_s=None,target_sent_at_s=None,checked_gpu_path=False):
    """Move to a checked waypoint using the configured live/end-only checks."""
    arm.cancel_check()
    allowed=approach_allowed_contacts(name)
    g=approach_geometry(g,name,opening)
    if trajectory is not None:
        from curobo_bridge import dense_joint_path
        path=dense_joint_path(np.vstack([q,np.asarray(trajectory)[1:]]))
    else:path=segment(q,target)
    geometry_backend=getattr(arm,'gpu_geometry_backend',None)
    collision_options={}
    if geometry_backend is not None:
        values=geometry_backend.kinematics(path,g,opening,cancel=arm.cancel_check)
        collision_options['kinematics']=values['samples']
    robot_collision(path,g,opening=opening,cancel=arm.cancel_check,
                    allowed_can_contacts=allowed,**collision_options)
    bottom,axis=np.asarray(g['bottom_center_m']),np.asarray(g['axis'])
    height=g.get('collision_height_m',g['height_m']);center=bottom+axis*height/2
    scene=Scene(guard.CAL,[*center[:2],g['radius_m']],opening=opening,
                can_center_z=center[2],can_axis=axis,can_height=height+.004,
                gripper_offset_m=[0,.0027,0],obstacles=scene_obstacles(g),
                neighbor_opening_sweep_m=g.get('neighbor_opening_sweep_m'),
                camera_target_check_enabled=g.get('camera_target_collision_check_enabled',True))
    planning_clearance=float(getattr(arm,'bottle_planning_clearance_m',
                                     BOTTLE_PLANNING_CLEARANCE_M))
    runtime_clearance=float(getattr(
        arm,'bottle_runtime_clearance_m',
        planning_clearance-float(getattr(arm,'bottle_runtime_clearance_tolerance_m',
                                         BOTTLE_RUNTIME_CLEARANCE_TOLERANCE_M))))
    if (not np.isfinite([planning_clearance,runtime_clearance]).all()
            or not 0<runtime_clearance<=planning_clearance):
        raise ValueError('瓶子运行时桌面净空保护参数无效')
    endpoint_only=endpoint_checks_only(arm)
    clearance_key='approach_clearance_'+name
    def measured_geometry_guard(actual):
        gpu_sample=None
        if geometry_backend is not None and geometry_backend.mesh_collision:
            # Match this live Scene's existing default radius margin.
            values=geometry_backend.kinematics([actual],{**g,'planning_object_margin_m':.004},
                                               opening,cancel=arm.cancel_check)
            clearance=values['finger_table_clearance_m'][0];gpu_sample=values['samples'][0]
        else:clearance=finger_table_clearance(scene,actual,g['table'])
        # A geometric violation is already evaluated against the calibrated
        # runtime tolerance. The streaming callback cannot defer a bad pose.
        low=clearance<runtime_clearance
        if endpoint_only:
            low=common.feedback_trip(arm,clearance_key,low,getattr(arm,'last_feedback_state',None))
        if not np.isfinite(clearance) or low:
            write_json(arm.run/'approach_clearance_failure.json',{
                'waypoint':name,'start_deg':np.asarray(q).tolist(),
                'target_deg':np.asarray(target).tolist(),
                'actual_deg':np.asarray(actual).tolist(),
                'finger_table_clearance_m':clearance,
                'planning_required_clearance_m':planning_clearance,
                'runtime_hard_stop_clearance_m':runtime_clearance,
                'runtime_tolerance_m':planning_clearance-runtime_clearance,
                'time':time.time()})
            stage='到位后' if endpoint_only else '运动中'
            raise RuntimeError(f'{stage}夹爪离桌仅 {clearance*1000:.1f} mm；'
                               f'低于运行硬停下限 {runtime_clearance*1000:.1f} mm，已请求原位停止')
        options={'kinematics':gpu_sample} if gpu_sample is not None else {}
        result=scene.check(actual,allowed_can_contacts=allowed,**options)
        if result['problems']:
            write_json(arm.run/'approach_collision_failure.json',{
                'waypoint':name,'start_deg':np.asarray(q).tolist(),
                'target_deg':np.asarray(target).tolist(),
                'actual_deg':np.asarray(actual).tolist(),
                'opening_feedback_mm':arm.approach_opening,
                'finger_table_clearance_m':clearance,
                'collision_check':result,'time':time.time()})
            stage='到位后' if endpoint_only else '运动中'
            raise RuntimeError(stage+'实测姿态碰撞风险：'+', '.join(result['problems']))
    previous_guard=arm.pose_guard
    previous_motion_guard=getattr(arm,'motion_guard',None)
    arm.pose_guard=None if endpoint_only else measured_geometry_guard
    arm.motion_guard=None if endpoint_only else measured_geometry_guard
    single_grasp_endpoint=name=='grasp'
    motion_profile=getattr(arm,'bottle_motion_profile','staged')
    synchronized=bool(getattr(arm,'synchronized_motion',False)) or motion_profile=='synchronized'
    endpoint_profile=motion_profile=='endpoint'
    # A single PiPER JointCtrl endpoint does not synchronize the arrival time
    # of independently rate-limited joints.  Keep the endpoint profile for
    # lift/transfer, but pace every bottle approach segment on the checked
    # six-axis stream.  This is the fix for the observed J2/J5 phase lag and
    # the resulting end-effector "nodding" motion.
    coordinated=(synchronized or endpoint_profile or
                  (motion_profile!='endpoint' and not single_grasp_endpoint
                   and np.count_nonzero(abs(np.asarray(target)-np.asarray(q))>.5)>1))
    coordinated=coordinated or trajectory is not None
    sent_at_s=target_sent_at_s
    settle_grasp = (single_grasp_endpoint and synchronized and not endpoint_only
                    and getattr(arm,'endpoint_settle_check',True))
    if checked_gpu_path and single_grasp_endpoint and not settle_grasp:
        raise ValueError('高桌 GPU 夹持前必须确认停稳')
    try:
        if target_sent_at_s is not None:
            pass  # The continuous route already sent this exact six-axis endpoint.
        elif checked_gpu_path:
            if trajectory is None or not synchronized or endpoint_only or trajectory_times_s is not None:
                raise ValueError('高桌 GPU 路径必须通过连续反馈执行')
            stream_bottle_approach(arm,target,holding=arm.approach_opening,joint_path_deg=trajectory)
            sent_at_s=time.time()
        elif trajectory is not None:
            sent_at_s=stream_bottle_fixed_time(arm,target,holding=arm.approach_opening,
                speed_factor=getattr(arm,'bottle_approach_speed_factor',BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR),
                command_period_s=BOTTLE_APPROACH_COMMAND_PERIOD_S,trajectory=trajectory,
                trajectory_times_s=trajectory_times_s)
        elif coordinated and not (single_grasp_endpoint and synchronized):
            # A distant MOVEJ lets J2 finish while J5 is still far behind.
            # Pace all six commanded axes along the checked line before the
            # final endpoint acknowledgement.
            sent_at_s=stream_bottle_approach(arm,target,holding=arm.approach_opening)
        sent_options=({'target_sent_at_s':sent_at_s} if sent_at_s is not None
            and (checked_gpu_path or getattr(arm,'smooth_motion_transitions',False)) else {})
        if single_grasp_endpoint:
            with (nullcontext() if settle_grasp else common.position_only_arrival(arm)):
                arm.go(target,holding=arm.approach_opening,retry_stopped_short=False,**sent_options)
            actual=np.asarray(arm.state(holding=arm.approach_opening)['joints_mdeg'])/1000
        else:
            actual=move_bottle_approach(arm,target,holding=arm.approach_opening,**sent_options)
        if endpoint_only:
            # No geometry/path/recovery callbacks were installed during the
            # stream or its endpoint acknowledgement. Reject here before close
            # or the next segment; this cannot detect a past in-flight collision.
            measured_geometry_guard(actual)
            common.finish_geometry_confirmation(arm,clearance_key,measured_geometry_guard,
                                                holding=arm.approach_opening)
    finally:
        arm.pose_guard=previous_guard
        arm.motion_guard=previous_motion_guard
    write_json(arm.run/(name+'_motion.json'),{'target_deg':np.asarray(target).tolist(),
               'actual_deg':np.asarray(actual).tolist(),'direct_pose_execution':True,
               'feedback_synchronized':bool(coordinated and not endpoint_only),
               'fixed_time_synchronized':bool(coordinated and endpoint_only),
               'validation_policy':'endpoint_only' if endpoint_only else 'continuous',
               'intermediate_geometry_checks':not endpoint_only,
               'intermediate_tracking_guard':bool(coordinated and not endpoint_only),
               'settling_required':bool(settle_grasp),
               'planning_required_clearance_m':planning_clearance,
               'runtime_hard_stop_clearance_m':runtime_clearance,
               'runtime_clearance_tolerance_m':planning_clearance-runtime_clearance,
               'execution_profile':('fixed_time_synchronized' if coordinated and endpoint_only else
                                    'feedback_synchronized' if coordinated else
                                    'controller_movej_endpoint' if endpoint_profile else
                                    'single_endpoint_then_check' if single_grasp_endpoint
                                    else 'prepared_approach_landmark')})
    message=('最终夹持位已到位' if single_grasp_endpoint else f'{name} 已到达接近目标')
    arm.event('approach_verified',message,joint_deg=np.asarray(actual).tolist())
    return before,actual


def bottle_approach_route_check(arm,g,c,waypoints):
    opening=c['actual_max_opening_m']
    scenes=[bottle_approach_scene(approach_geometry(g,row['name'],opening),c)
            for row in waypoints]
    def check(q,index):
        arm.cancel_check()
        if finger_table_clearance(scenes[index],q,g['table'])<BOTTLE_PLANNING_CLEARANCE_M:
            raise RuntimeError('连续接近曲线夹指桌面净空低于20 mm')
        result=scenes[index].check(q,allowed_can_contacts=approach_allowed_contacts(waypoints[index]['name']))
        if result['problems']:
            raise RuntimeError('连续接近曲线碰撞：'+', '.join(result['problems']))
    return check


def prepare_bottle_approach_route(arm,start,g,c,route):
    """Certify a flowing curve before replacing the GPU approach trajectory."""
    from motion_transitions import prepare_route
    waypoints=route['waypoints']
    speed=float(arm.speed)*getattr(arm,'bottle_approach_speed_factor',BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR)
    return prepare_route(start,[row['joint_deg'] for row in waypoints],speed,
        cancel=arm.cancel_check,check_pose=bottle_approach_route_check(arm,g,c,waypoints))


def approach_bottle_route(arm,before,g,c,route,*,before_motion=None,before_grasp_segment=None,
                          prepared_route=None):
    """Use one checked C2 clock through all native pregrasp landmarks."""
    from motion_transitions import execute_route
    waypoints=route['waypoints'];opening=c['actual_max_opening_m']
    check=bottle_approach_route_check(arm,g,c,waypoints)
    def passed(index,actual):
        if index==len(waypoints)-1:return
        row=waypoints[index]
        write_json(arm.run/(row['name']+'_motion.json'),{
            'target_deg':row['joint_deg'],'actual_deg':np.asarray(actual).tolist(),
            'continuous_passage':True,'position_accuracy_checked':False,'settling_required':False})
    def finalize(target,receipt):
        current=np.asarray(arm.state(holding=arm.approach_opening)['joints_mdeg'])/1000
        approach_bottle(arm,before,current,target,g,opening,waypoints[-1]['name'],
                        target_sent_at_s=receipt)
    def before_segment(phase):
        if before_grasp_segment is not None and approach_allowed_contacts(waypoints[phase]['name']):
            return before_grasp_segment()
    speed=float(arm.speed)*getattr(arm,'bottle_approach_speed_factor',BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR)
    actual=execute_route(arm,[row['joint_deg'] for row in waypoints],holding=arm.approach_opening,
        velocities=speed,check_pose=check,on_waypoint=passed,finalize=finalize,
        before_motion=before_motion,before_segment=before_segment,
        prepared_route=prepared_route,label='bottle_approach')
    return before,actual


def check_bottle_pad_insertion(q,g,c,scene):
    """Require the bottle axis inside both finger spans, not ahead of their tips."""
    flange=model_pose(q,guard.CAL['robot_model']);rotation=flange[:3,:3]
    tcp=flange[:3,3]+rotation@np.asarray(c['tcp_m'])
    bottom=np.asarray(g['bottom_center_m']);axis=np.asarray(g['axis'],float)
    axis=axis/np.linalg.norm(axis)
    foot=bottom+axis*((tcp-bottom)@axis)
    local=(foot-flange[:3,3])@rotation
    transforms=scene.transforms(q);bounds=[]
    for name in ('link7','link8'):
        t=transforms[name];world=scene.vertices[name]@t[:3,:3].T+t[:3,3]
        z=((world-flange[:3,3])@rotation)[:,2]
        bounds.append((float(z.min()),float(z.max())))
    base=max(bound[0] for bound in bounds);tip=min(bound[1] for bound in bounds)
    insertion=float(tip-local[2]);required=float(c.get('minimum_pad_insertion_m',0.))
    if required>0 and (insertion<required or local[2]<base+required):
        raise RuntimeError(f'瓶轴未进入双指有效夹持区：指尖内深度 {insertion*1000:.1f} mm，'
                           f'至少需要 {required*1000:g} mm；拒绝浅抓')
    return {'bottle_axis_in_flange_m':local.tolist(),'shared_finger_span_m':[base,tip],
            'pad_insertion_m':insertion,'minimum_required_insertion_m':required,
            'method':'measured_bottle_axis_and_both_finger_mesh_spans'}


def predict_two_pad_contact_opening(q,g,c,cancel=lambda:None):
    """Predict actual pad span at this pose, not the bottle's widest diameter.

    A shallow, checked side grasp contacts a cylinder off its centreline. Use
    the unexpanded observed cylinder only to predict the opening; the complete
    subsequent closure sweep still checks the original expanded obstacle.
    """
    import fcl
    bottom=np.asarray(g['bottom_center_m']);axis=np.asarray(g['axis'])
    height=g.get('collision_height_m',g['height_m']);center=bottom+axis*height/2
    diameter=2*g['radius_m'];maximum=c['actual_max_opening_m']
    scene=Scene(guard.CAL,[*center[:2],g['radius_m']],opening=maximum,
                can_center_z=center[2],can_axis=axis,can_height=height+.004,
                gripper_offset_m=[0,.0027,0],can_radius_margin=0,
                camera_target_check_enabled=c.get('bottle_camera_clearance_check_enabled',True))
    insertion=check_bottle_pad_insertion(q,g,c,scene)
    minimum=max(.010,diameter-.020);count=int(np.ceil((maximum-minimum)/.001))+1
    for opening in np.linspace(maximum,minimum,count):
        cancel();scene.opening=float(opening);transforms=scene.transforms(q)
        for name in ('link7','link8'):
            t=transforms[name]
            scene.objects[name].setTransform(fcl.Transform(t[:3,:3],t[:3,3]))
        if all(fcl.collide(scene.objects[name],scene.can) for name in ('link7','link8')):
            minimum_checked=max(.005,float(opening)-MAX_DIAMETER_COMPRESSION_FEEDBACK_MM
                                *maximum/(c['open_feedback_mm']-c['closed_feedback_mm']))
            return {'contact_opening_m':float(opening),'model_diameter_m':float(diameter),
                    'minimum_sweep_opening_m':minimum_checked,
                    'maximum_sampling_step_m':.001,'joint_deg':np.asarray(q).tolist(),
                    'pad_insertion_geometry':insertion,
                    'method':'unexpanded_observed_bottle_and_both_finger_meshes',
                    'not_a_physical_contact_confirmation':True}
    raise RuntimeError('最大开口抓取姿态无法预测双指实体接触，未闭爪')


def check_closure_geometry(q,g,c,cancel=lambda:None,*,geometry_backend=None):
    """Check the finger sweep in physical metres, never feedback millimetres."""
    if geometry_backend is not None:
        result=geometry_backend.closure(q,g,MAX_DIAMETER_COMPRESSION_FEEDBACK_MM,cancel)
        if result['prediction'] is not None:g['grasp_contact_geometry']=result['prediction']
        return result['rows']
    bottom=np.asarray(g['bottom_center_m']);axis=np.asarray(g['axis'])
    height=g.get('collision_height_m',g['height_m']);center=bottom+axis*height/2
    diameter=2*g['radius_m'];maximum=c['actual_max_opening_m']
    size_fits=(diameter<maximum if c.get('bottle_opening_policy')=='maximum_opening_checked_sweep'
               else diameter<=maximum-c['opening_margin_m'])
    if not np.isfinite(diameter) or not .01<diameter or not size_fits:
        raise RuntimeError('瓶径和开口余量不能通过闭爪检查')
    prediction=None
    if g.get('bottle_opening_policy')=='maximum_opening_checked_sweep':
        prediction=predict_two_pad_contact_opening(q,g,c,cancel)
    minimum=prediction['minimum_sweep_opening_m'] if prediction else diameter
    rows=[]
    scene=Scene(guard.CAL,[*center[:2],g['radius_m']],opening=float(maximum),
                can_center_z=center[2],can_axis=axis,can_height=height+.004,
                gripper_offset_m=[0,.0027,0],
                can_radius_margin=c.get('planning_object_margin_m',.004),obstacles=scene_obstacles(g),
                camera_target_check_enabled=c.get('bottle_camera_clearance_check_enabled',True))
    for opening in np.linspace(maximum,minimum,int(np.ceil((maximum-minimum)/.001))+1):
        cancel()
        scene.opening=float(opening)
        result=scene.check(q);problems=set(result['problems'])
        if problems-{'can:link7','can:link8'} or (not rows and problems):
            raise RuntimeError('闭爪扫掠碰撞检查未通过：'+', '.join(sorted(problems)))
        rows.append({'physical_opening_m':float(opening),**result})
    if set(rows[-1]['problems'])!={'can:link7','can:link8'}:
        raise RuntimeError('该夹持位置不能由双指接触瓶身，未闭爪')
    if prediction is not None:g['grasp_contact_geometry']=prediction
    return rows


from piper_gripper.contact import (
    fresh_grip_window, CLOSE_STEP_MM, CONTINUOUS_CONTACT_FORCE_LIMIT_NM,
    CONTINUOUS_CONTACT_HARD_LIMIT_NM, MAX_DIAMETER_COMPRESSION_FEEDBACK_MM,
    MIN_CENTERING_MOTION_MM, MIN_CENTERING_PRELOAD_MM, two_sided_seating_evidence,
    GRASP_SUCCESS_TORQUE_NM, BOTTLE_CLOSE_TIMEOUT_S, BOTTLE_FAST_CLOSE_TIMEOUT_S,
    BOTTLE_HOLD_PRELOAD_FEEDBACK_MM, BOTTLE_CLOSE_FOLLOW_INTERVAL_S,
    BOTTLE_FAST_CLOSE_RATE_FEEDBACK_MM_S, grasp_contact_confirmed,
    stabilize_existing_bottle_hold,
)


def close_bottle_by_torque(arm,c,*,continuous,operator_confirmed_target=False):
    return channel(arm).publish(Close(c, continuous, operator_confirmed_target))


def close_bottle(arm,frame,q,g,c):
    width,_=close_bottle_by_torque(arm,c,continuous=False)
    return width,frame


def close_bottle_continuous(arm,q,g,c,operator_confirmed_target=False):
    return close_bottle_by_torque(arm,c,continuous=True,
                                operator_confirmed_target=operator_confirmed_target)


def upper_object_mask(frame,q,g):
    """Visible upper bottle material, excluding expanded gripper volumes."""
    mask=np.ones(frame['depth'].shape,bool)
    points,uv,_=masked_cloud(frame,mask,guard.camera(q))
    axis=np.array(g['axis']);bottom=np.array(g['bottom_center_m'])
    delta=points-bottom;along=delta@axis
    radius=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    keep=(along>.65*g['height_m'])&(along<g.get('collision_height_m',g['height_m'])+.004)&(radius<g['radius_m']+.003)
    # A high grip can leave less than 25 mm below the lid. Exclude actual
    # finger volumes instead of demanding an impossible strip above them.
    # Test in 3-D: the gripper base crosses the camera plane, where projecting
    # an entire mesh would be invalid and can mask the whole image.
    from scipy.spatial import ConvexHull
    scene=Scene(guard.CAL,[10.,10.,.01],opening=2*g['radius_m'],gripper_offset_m=[0,.0027,0])
    transforms=scene.transforms(q)
    for name in ('link6','gripper_base','link7','link8'):
        if name not in scene.vertices:continue
        transform=transforms[name];indices=np.flatnonzero(keep)
        local=(points[indices]-transform[:3,3])@transform[:3,:3]
        planes=ConvexHull(scene.vertices[name]).equations
        inside=np.all(local@planes[:,:3].T+planes[:,3]<=.004,axis=1)
        keep[indices[inside]]=False
    pixels=uv[keep].astype(int);result=np.zeros(mask.shape,np.uint8)
    result[pixels[:,1],pixels[:,0]]=255
    result=cv2.erode(result,np.ones((3,3),np.uint8))
    if np.count_nonzero(result)<100:raise RuntimeError('瓶体上部有效深度不足，不能排除夹爪并验证随动')
    frame['can_mask']=result
    y,x=np.where(result>0);g['reference_roi']=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def lift_offsets(total):
    if not np.isfinite(total) or not .001<=total<=.040:raise ValueError('提起高度必须为 1–40 mm')
    return np.minimum(np.arange(1,int(np.ceil(total/.005))+1)*.005,total)


def attached_bottle_table_clearance(q,attached,g):
    """Lowest point of the attached cylinder, including its tilted bottom rim."""
    pose=model_pose(q,guard.CAL['robot_model'])@attached
    normal=np.asarray(g['table']['normal'],float)
    alignment=float(np.clip(pose[:3,2]@normal,-1.,1.))
    bottom=float(pose[:3,3]@normal+g['table']['offset'])
    top=bottom+g.get('collision_height_m',g['height_m'])*alignment
    return min(bottom,top)-g['radius_m']*np.sqrt(max(0.,1-alignment**2))


def planned_lift_displacement(g,c):
    if not g.get('lift_along_table_normal'):
        return np.array([0.,0.,c['lift_m']])
    normal=np.asarray(g['table']['normal'],float)
    if (normal.shape!=(3,) or not np.isfinite(normal).all() or normal[2]<.96
            or abs(np.linalg.norm(normal)-1.)>1e-5 or not (g.get('surface_groups_verified')==3 or (g.get('surface_groups_verified')==1 and g.get('near_planes')))):
        raise RuntimeError('提起方向缺少有效的高桌法向')
    return normal*c['lift_m']


def plan_guarded_lift(qgrasp,g,c,cancel=lambda:None,*,geometry_backend=None):
    """Check the selected lift route before closing or sending a target."""
    qgrasp=np.asarray(qgrasp,float)
    gpu_ik=None
    if geometry_backend is None:
        start=model_pose(qgrasp,guard.CAL['robot_model'])
        pose=start.copy();pose[:3,3]+=planned_lift_displacement(g,c)
        qlift=solve_ik(pose,qgrasp,guard.CAL)
        attached=np.linalg.inv(start)@object_transform(g)
        initial_clearance=attached_bottle_table_clearance(qgrasp,attached,g)
    else:
        gpu_ik=geometry_backend.lift_ik(qgrasp,g,cancel)
        qlift=np.asarray(gpu_ik['lift_deg'])
        attached=np.asarray(gpu_ik['T_flange_object'])
        initial_clearance=float(gpu_ik['initial_support_clearance_m'])
    clear=qgrasp.copy();clear[1]=qlift[1]
    if initial_clearance<-.003:
        raise RuntimeError('提起前瓶底模型已明显穿过桌面，不能继续沿用旧几何')
    motion_profile=c.get('bottle_motion_profile','staged')
    synchronized=motion_profile=='synchronized'
    endpoint=motion_profile=='endpoint'
    def path_geometry(path):
        if geometry_backend is not None:
            values=geometry_backend.kinematics(path,g,2*g['radius_m'],attached=attached,cancel=cancel)
            return values['attached_clearance_m'],{'kinematics':values['samples']}
        heights=[]
        for sample in path:
            cancel();heights.append(attached_bottle_table_clearance(sample,attached,g))
        return heights,{}
    computation=({'geometry_backend':'cuda_float64',
                  'mesh_collision_backend':'warp_mesh_float64' if geometry_backend.mesh_collision else 'FCL',
                  'gpu_lift_ik':{key:value for key,value in gpu_ik.items()
                                 if key not in ('start_transform','T_flange_object')}}
                 if gpu_ik is not None else {})
    if synchronized or endpoint:
        samples=segment(qgrasp,qlift,spacing=.25)
        heights,collision_options=path_geometry(samples)
        if min(heights)<initial_clearance-.0005 or np.any(np.diff(heights)<-1e-5):
            raise RuntimeError(('六轴同步提起路径会使瓶底下探，未闭爪或发送提起动作'
                                if synchronized else
                                '控制器 MOVEJ 提起路径会使瓶底下探，未闭爪或发送提起动作'))
        robot_collision(samples,g,opening=2*g['radius_m'],attached=attached,cancel=cancel,
                        stop_on_first=True,**collision_options)
        waypoint_name='synchronized_lift' if synchronized else 'endpoint_lift'
        return {**computation,'start_deg':qgrasp.tolist(),'lift_deg':qlift.tolist(),
                'waypoints':[{'name':waypoint_name,'joint_deg':qlift.tolist(),
                              'minimum_support_clearance_m':initial_clearance-.001}],
                'T_flange_object':attached.tolist(),
                'initial_support_clearance_m':float(initial_clearance),
                'minimum_support_clearance_m':float(min(heights)),
                'joint_progress':('shared_quintic_clock' if synchronized else 'controller_movej_endpoint'),
                'policy':('六轴同步提起；检查整个插值路径的带瓶碰撞与瓶底单调离桌，不插入 J2 先行动作'
                          if synchronized else
                          '一次性下发六轴 MOVEJ 提起目标，由 PiPER 控制器插补；离线检查整段名义路径的带瓶碰撞与瓶底单调离桌，不插入 J2 先行动作')}
    first=segment(qgrasp,clear,spacing=.25)
    heights,collision_options=path_geometry(first)
    if (min(heights)<initial_clearance-.0005 or np.any(np.diff(heights)<-1e-5)
            or heights[-1]-initial_clearance<c['lift_m']*.5):
        raise RuntimeError('J2 先行不能使瓶底单调离桌，未闭爪或发送提起动作')
    robot_collision(first,g,opening=2*g['radius_m'],attached=attached,cancel=cancel,
                    stop_on_first=True,**collision_options)
    changed=np.flatnonzero(abs(qlift-clear)>1e-8)
    samples=list(segment(clear,qlift,spacing=.25))
    for bits in itertools.product((0,1),repeat=len(changed)):
        sample=clear.copy();sample[changed]=np.where(bits,qlift[changed],clear[changed])
        samples.append(sample)
    floor=initial_clearance+min(.010,c['lift_m']*.25)
    second_minimum=float('inf')
    second_heights,collision_options=path_geometry(samples)
    for clearance in second_heights:
        cancel()
        second_minimum=min(second_minimum,clearance)
        if clearance<floor:
            raise RuntimeError('提起后腕部调整的异步包络仍接近桌面，未闭爪或发送提起动作')
    robot_collision(samples,g,opening=2*g['radius_m'],attached=attached,cancel=cancel,
                    stop_on_first=True,**collision_options)
    return {**computation,'start_deg':qgrasp.tolist(),'lift_deg':qlift.tolist(),
            'waypoints':[{'name':'raise_clearance','joint_deg':clear.tolist(),
                          'minimum_support_clearance_m':initial_clearance-.001},
                         {'name':'align_lift','joint_deg':qlift.tolist(),
                          'minimum_support_clearance_m':floor}],
            'T_flange_object':attached.tolist(),
            'initial_support_clearance_m':float(initial_clearance),
            'second_leg_minimum_support_clearance_m':float(second_minimum),
            'policy':'先单独抬动 J2 离桌，再调整其余关节；检查倾斜瓶底及异步关节包络'}


def lift_bottle(arm,before,qgrasp,width,g,c):
    """Lift to the final pose and verify once after arrival."""
    from paper_can_lift_test import background_flow
    start=model_pose(qgrasp,guard.CAL['robot_model'])
    attached=np.linalg.inv(start)@object_transform(g)
    previous_image=before['color'];qcurrent=qgrasp;steps=[]
    # Keep one object anchor to prevent accumulating visual tracking drift.
    anchor_roi=list(g['reference_roi'])
    for height in (c['lift_m'],):
        pose=start.copy();pose[2,3]+=height;qlift=solve_ik(pose,qcurrent,guard.CAL)
        robot_collision(segment(qcurrent,qlift),g,opening=2*g['radius_m'],attached=attached,cancel=arm.cancel_check)
        arm.event('lifting',f'提起验证：目标离开起点 {height*1000:.0f} mm')
        arm.go(qlift,holding=width);after,qafter=arm.capture();save_frame(arm.run,f'lift_{height*1000:02.0f}mm',after)
        g['reference_roi']=anchor_roi
        relative=verify_object(before,after,qgrasp,g,median=1.5,p90=3)
        flow=background_flow(previous_image,after['color'])
        displacement=model_pose(qafter,guard.CAL['robot_model'])[:3,3]-start[:3,3]
        if flow['points']<8 or flow['median_flow_px']<2 or abs(displacement[2]-height)>.0015 or np.linalg.norm(displacement[:2])>.0015:
            raise RuntimeError('提起随动证据不足；保持夹爪，不继续升高或自动松开')
        steps.append({'target_lift_mm':height*1000,'model_displacement_mm':(displacement*1000).tolist(),'object':relative,'background':flow})
        write_json(arm.run/'lift_progress.json',{'steps':steps,'requested_lift_mm':c['lift_m']*1000})
        previous_image=after['color'];qcurrent=qafter
    g['reference_roi']=anchor_roi;save_frame(arm.run,'lift',after)
    return relative,flow,displacement,steps


def lift_bottle_direct(arm,before,qgrasp,width,g,c,planned_route=None):
    """Execute the checked lift route without another visual detection."""
    start=model_pose(qgrasp,guard.CAL['robot_model'])
    route=(plan_guarded_lift(qgrasp,g,c,arm.cancel_check)
           if planned_route is None else planned_route)
    attached=np.asarray(route['T_flange_object'])
    write_json(arm.run/'lift_plan.json',route)
    previous_guard=arm.pose_guard
    previous_motion_guard=getattr(arm,'motion_guard',None)
    previous_settle=getattr(arm,'endpoint_settle_check',True)
    geometry_backend=getattr(arm,'gpu_geometry_backend',None)
    try:
        for waypoint in route['waypoints']:
            def measured_lift_guard(actual):
                options={}
                if geometry_backend is not None and geometry_backend.mesh_collision:
                    values=geometry_backend.kinematics([actual],g,2*g['radius_m'],attached=attached,cancel=arm.cancel_check)
                    clearance=values['attached_clearance_m'][0];options['kinematics']=values['samples']
                else:clearance=attached_bottle_table_clearance(actual,attached,g)
                if clearance<waypoint['minimum_support_clearance_m']:
                    raise RuntimeError('提起中瓶底实测模型低于已检查的离桌路径；停止后续动作')
                robot_collision([actual],g,opening=2*g['radius_m'],
                                attached=attached,cancel=arm.cancel_check,**options)
            arm.pose_guard=measured_lift_guard;arm.motion_guard=measured_lift_guard
            arm.event('lifting',('先抬动 J2，使瓶底离开桌面' if waypoint['name']=='raise_clearance'
                                else f"调整到距起点 {c['lift_m']*1000:.0f} mm 的提起姿态"))
            one_shot_profile=c.get('bottle_motion_profile') in ('endpoint','synchronized')
            if one_shot_profile:
                arm.endpoint_settle_check=False
                arm.go(np.asarray(waypoint['joint_deg']),holding=width,
                       retry_stopped_short=False)
            else:
                arm.go(np.asarray(waypoint['joint_deg']),holding=width)
    finally:
        arm.pose_guard=previous_guard;arm.motion_guard=previous_motion_guard
        arm.endpoint_settle_check=previous_settle
    qafter=np.asarray(arm.state(holding=width)['joints_mdeg'])/1000
    displacement=model_pose(qafter,guard.CAL['robot_model'])[:3,3]-start[:3,3]
    error=displacement-planned_lift_displacement(g,c)
    if abs(error[2])>.0015 or np.linalg.norm(error[:2])>.0015:
        raise RuntimeError('连续提起未达到预计算末端位移；保持夹爪，不自动松开')
    relative={'status':'not_sampled_during_one_shot_execution',
              'policy':'初始 RGB-D 坐标冻结后不再检测目标；抓取由力矩绝对值大于 0.5 N·m 判定；提起由关节反馈和带瓶碰撞模型约束'}
    flow={'status':'not_sampled_during_one_shot_execution'}
    motion_profile=c.get('bottle_motion_profile','staged')
    synchronized=motion_profile=='synchronized'
    endpoint=motion_profile=='endpoint'
    direct_lift=synchronized or endpoint
    step={'target_lift_mm':c['lift_m']*1000,'model_displacement_mm':(displacement*1000).tolist(),
          'object':relative,'background':flow,'continuous_direct_lift':direct_lift,
          'lift_motion_policy':('feedback_synchronized' if synchronized else
                                'controller_movej_endpoint' if endpoint else
                                'j2_clearance_then_wrist_alignment'),
          'mid_motion_vision_feedback':False}
    write_json(arm.run/'lift_progress.json',{'steps':[step],'requested_lift_mm':c['lift_m']*1000,
                                             'continuous_direct_lift':direct_lift})
    return relative,flow,displacement,[step]


def transfer_behind_and_release(arm,qgrasp,qheld,width,g,c,placement_plan=None):
    """Execute the configured bottle transfer, release and return sequence."""
    if c.get('bottle_transfer',{}).get('profile')=='fixed_waypoints':
        from bottle_resume_release import fixed_transfer_and_release
        scene=getattr(arm,'high_table_scene',None)
        if scene is not None:
            table_stage(arm,'return_review')
            from bottle_high_table_geometry import VIEW
            attachment=np.linalg.inv(model_pose(qgrasp,guard.CAL['robot_model']))@object_transform(g)
            report=scene.segment('return',qheld,VIEW,attachment,cancel=arm.cancel_check)
            write_json(arm.run/'held_return_check.json',report)
            # Original transfer controller owns grip feedback and load monitoring.
            arm.additional_scene_check=None
            table_stage(arm,'return')
        return fixed_transfer_and_release(arm,width,c)
    if c.get('bottle_transfer',{}).get('profile')=='low_v2':
        if placement_plan is None:
            raise RuntimeError('低位水瓶流程必须使用标定释放位，不允许隐式 J1 加角度')
        from bottle_resume_release import plan_transfer,transfer_and_release
        attached=np.linalg.inv(model_pose(qgrasp,guard.CAL['robot_model']))@object_transform(g)
        route=plan_transfer(qheld,np.asarray(placement_plan['release_deg'],float),
                            g,attached,c,arm.cancel_check)
        write_json(arm.run/'transfer_plan.json',route)
        previous_speed=arm.speed
        speed=c['bottle_transfer'].get('speed_percent',18)
        if isinstance(speed,bool) or not isinstance(speed,int) or not 1<=speed<=MAX_JOINT_SPEED_PERCENT:
            raise ValueError('水瓶转运/回零速度须为 1–18% 整数')
        arm.speed=speed
        try:return transfer_and_release(arm,route,width,g,attached,c)
        finally:arm.speed=previous_speed
    delta=float(c.get('place_j1_delta_deg',150.))
    if placement_plan is None:
        target=np.asarray(qheld,float).copy();target[0]+=delta
        targets=[target]
    else:
        targets=[np.asarray(placement_plan['approach_deg'],float),
                 np.asarray(placement_plan['release_deg'],float)]
        target=targets[-1]
    # The bottle remains attached in the same flange frame established at the
    # grasp.  Check the complete J1 sweep against robot/table geometry before
    # sending its single endpoint, and check the actual pose after arrival.
    attached=np.linalg.inv(model_pose(qgrasp,guard.CAL['robot_model']))@object_transform(g)
    paths=[];previous=np.asarray(qheld,float)
    for waypoint in targets:
        path=segment(previous,waypoint);paths.append(path)
        robot_collision(path,g,opening=2*g['radius_m'],attached=attached,cancel=arm.cancel_check)
        previous=waypoint
    write_json(arm.run/'transfer_plan.json',{'start_deg':np.asarray(qheld).tolist(),
               'target_deg':target.tolist(),'j1_delta_deg':delta,
               'waypoints_deg':[q.tolist() for q in targets],
               'samples_checked':sum(len(path) for path in paths),
               'attached_bottle':True,'release_target_feedback_mm':c['open_feedback_mm']})
    arm.event('transferring',('夹持验证通过，前往已配置目标释放位'
              if placement_plan is not None
              else f'夹持验证通过，J1 连续旋转 {delta:.0f}° 到机械臂后方'))
    previous_guard=arm.pose_guard
    arm.pose_guard=lambda actual:robot_collision([actual],g,opening=2*g['radius_m'],
                                                  attached=attached,cancel=arm.cancel_check)
    try:
        for waypoint in targets:arm.go(waypoint,holding=width)
    finally:arm.pose_guard=previous_guard
    actual=np.asarray(arm.state(holding=width)['joints_mdeg'])/1000
    measured_delta=float(actual[0]-qheld[0])
    if np.max(abs(actual-target))>.3:
        raise RuntimeError('饮料瓶释放位关节未到位，保持夹持')
    arm.event('releasing',('已到配置释放位，连续张爪释放瓶子'
              if placement_plan is not None else '已到机械臂后方，连续张爪释放瓶子'))
    released_width=open_bottle_gripper(arm,c,release=True,
                                      require_arm_stationary=False)
    retreat=None
    if placement_plan is not None:
        retreat=np.asarray(placement_plan['retreat_deg'],float)
        robot_collision(segment(target,retreat),g,opening=c['actual_max_opening_m'],
                        attached=attached,cancel=arm.cancel_check)
        arm.event('retreating',('释放后前往已标定撤离位'
                  if placement_plan['retreat_source']=='calibrated_joint_deg'
                  else '释放后复用上方位撤离'))
        previous_guard=arm.pose_guard
        arm.pose_guard=lambda q:robot_collision([q],g,opening=c['actual_max_opening_m'],
                                                 attached=attached,cancel=arm.cancel_check)
        try:arm.go(retreat)
        finally:arm.pose_guard=previous_guard
    result={'status':'released_behind','target_deg':target.tolist(),'actual_deg':actual.tolist(),
            'j1_delta_deg':measured_delta,'released_opening_feedback_mm':released_width,
            'placement':placement_plan,
            'retreat_actual_deg':None if retreat is None else (
                np.asarray(arm.state()['joints_mdeg'],float)/1000).tolist(),
            'gripper':telemetry(arm),'state':arm.state(),'automatic_release':True}
    write_json(arm.run/'release.json',result)
    arm.event('released','J1 后方转运与张爪完成',result=result)
    return result


def execute_grasp(arm,before,qgrasp,g,c,continuous=False,transfer_release=False,
                  placement_plan=None,operator_confirmed_target=False,
                  preverified_contact=None, *, review_before_close=None):
    """Confirm grasp by torque, then execute the checked lift/placement flow."""
    run=arm.run
    geometry_backend=getattr(arm,'gpu_geometry_backend',None)
    closure_options=({'geometry_backend':geometry_backend}
                     if geometry_backend is not None and geometry_backend.mesh_collision else {})
    closure=check_closure_geometry(qgrasp,g,c,arm.cancel_check,**closure_options)
    lift_route=None
    if continuous:
        options={'geometry_backend':geometry_backend} if geometry_backend is not None else {}
        lift_route=plan_guarded_lift(qgrasp,g,c,arm.cancel_check,**options)
        qlift=np.asarray(lift_route['lift_deg'])
    else:
        start=model_pose(qgrasp,guard.CAL['robot_model']);end=start.copy();end[:3,3]+=planned_lift_displacement(g,c)
        qlift=solve_ik(end,qgrasp,guard.CAL)
        attached=np.linalg.inv(start)@object_transform(g)
        robot_collision(segment(qgrasp,qlift),g,opening=2*g['radius_m'],attached=attached,cancel=arm.cancel_check)
    if review_before_close is not None:
        if not continuous or preverified_contact is not None:
            raise ValueError('闭爪复核只适用于空爪连续抓取')
        before=review_before_close(closure,lift_route)
    write_json(run/'grasp_check.json',{'joint_deg':qgrasp.tolist(),'closure_geometry':closure,
                                     'contact_confirmation':'absolute_torque_threshold',
                                     'grasp_success_torque_nm':GRASP_SUCCESS_TORQUE_NM,'close_visual_check':False,
                                     'operator_confirmed_target':bool(operator_confirmed_target),
                                     'lift_deg':qlift.tolist(),'lift_route':lift_route})
    if preverified_contact is not None:
        if not continuous:
            raise ValueError('已验证夹持续跑只适用于连续提起流程')
        width=float(preverified_contact[0])
        if not 5<width<86 or not grasp_contact_confirmed(preverified_contact[1]):
            raise ValueError('续抬升夹持证据无效')
    else:
        table_stage(arm,'closing')
        width,_=(close_bottle_continuous(arm,qgrasp,g,c,operator_confirmed_target) if continuous
                 else close_bottle(arm,before,qgrasp,g,c))
    if continuous:
        table_stage(arm,'lift')
        # After torque confirmation, keep the requested one-shot flow:
        # lift, rear transfer and release use only the already solved poses,
        # live joint/gripper feedback, and collision guards.  Do not pause to
        # capture or redetect the target between those motions.
        with bottle_lift_speed(arm,c):
            relative,flow,displacement,lift_steps=lift_bottle_direct(arm,before,qgrasp,width,g,c,lift_route)
        hold_check={'status':'not_sampled_during_one_shot_execution'}
        qheld=np.asarray(arm.state(holding=width)['joints_mdeg'])/1000
    else:
        # Step/diagnostic mode keeps the visual lift and hold verification.
        arm.event('lift_baseline','接触已确认，采集提起随动基准；尚未提起')
        arm.state(holding=width)
        before,qfresh=arm.capture();save_frame(run,'before_lift',before)
        arm.state(holding=width)
        if max(abs(np.asarray(qfresh)-qgrasp))>.2:raise RuntimeError('夹持后机械臂位置改变，未提起')
        upper_object_mask(before,qgrasp,g)
        with bottle_lift_speed(arm,c):
            relative,flow,displacement,lift_steps=lift_bottle(arm,before,qgrasp,width,g,c)
        until=time.monotonic()+c['hold_seconds']
        arm.event('holding',f"瓶子随动提起检查通过，继续保持验证 {c['hold_seconds']:.0f} 秒")
        while time.monotonic()<until:arm.state(holding=width);arm.wait(.1)
        held,qheld=arm.capture();save_frame(run,'held',held)
        hold_check=verify_object(before,held,qgrasp,g,median=1.5,p90=3)
    transfer=None
    if transfer_release:
        qtransfer=np.asarray(arm.state(holding=width)['joints_mdeg'])/1000
        transfer=transfer_behind_and_release(
            arm,qgrasp,qtransfer,width,g,c,placement_plan=placement_plan)
    result={'model_lift_mm':(displacement*1000).tolist(),
            'object_relative_motion':relative,'background':flow,'hold_check':hold_check,'lift_steps':lift_steps,
            'hold_seconds':c['hold_seconds'],'contact_evidence':'contact.json'}
    if transfer and transfer.get('status')=='bottle_held_at_transition':
        result.update(transfer,transfer_release=None)
        message=('机械臂已到第一观测位，维持原夹持指令，物品状态待确认。'
                 if result.get('gripper_state') in ('uncertain', 'fault') else
                 '瓶子已提起 40 mm，机械臂在第一观测位停稳，夹爪保持夹持。')
    else:
        result.update(status='bottle_pick_transfer_release_verified' if transfer else 'bottle_pick_verified',
                      state=arm.state() if transfer else arm.state(holding=width),
                      gripper=telemetry(arm),automatic_release=bool(transfer),transfer_release=transfer)
        if transfer and c.get('bottle_transfer',{}).get('profile')=='fixed_waypoints':
            message=('瓶子抓取、40 mm 抬升、途经1号观察位、路径1转运、图二释放、返回路径1和回零全部通过。'
                     if c['bottle_transfer'].get('via_observation_before_path1',False) else
                     '瓶子抓取、40 mm 抬升、图一转运、图二释放、返回图一和回零全部通过。')
        elif transfer:
            message='瓶子识别、夹持、提起、J1 后方转运和张爪释放全部通过。'
        else:
            message='瓶子夹持、随动提起和保持检查通过。'
    write_json(run/'result.json',result)
    publish(run,message,phase='holding_at_transition' if result['status']=='bottle_held_at_transition' else 'complete')
    print(message,flush=True)
    return result


def start_act_approach_recording(arm, config):
    """Use the existing camera and cached CAN getters; never issue commands."""
    from eye_in_hand_toolkit.act_dataset import ApproachRecorder
    from eye_in_hand_toolkit.jog_control import read_state, check_state

    def snapshot():
        frame=arm.camera_source.frame()
        state=read_state(arm.robot)
        check_state(state)
        gripper=telemetry(arm)
        return {'color_bgr':frame['color'],'camera_timestamp_s':frame['timestamp_s'],
                'joints_deg':np.asarray(state['joints_mdeg'],float)/1000,
                'joint_timestamp_s':state['timestamps'][0],
                'state_timestamps_s':state['timestamps'],'gripper':gripper,
                'read_time_s':time.time()}

    recorder=ApproachRecorder(arm.run/'act_approach',snapshot,calibration=guard.CAL,
        task_config=config,camera_metadata=copy.deepcopy(arm.camera_source.metadata),
        camera_source=arm.camera_source.source,opening_mm=arm.approach_opening)
    recorder.start()
    print('ACT 接近数据采集已开始（20 Hz），目录：',recorder.directory,flush=True)
    return recorder


def finish_act_approach_recording(recorder, run, result):
    """Torque confirmation plus completion of the original cycle is the label."""
    try:
        contact=json.loads((run/'contact.json').read_text())
        confirmed=grasp_contact_confirmed(contact)
    except (OSError,ValueError,TypeError,AttributeError):
        contact={};confirmed=False
    status=result.get('status') if isinstance(result,dict) else None
    evidence={'contact_confirmed':bool(confirmed),'contact':contact,'result_status':status,
              'label_source':'existing_torque_guard_and_completed_cycle'}
    summary=recorder.finish(confirmed and status=='bottle_pick_transfer_release_verified',
                            '夹持确认或完整抓放流程未通过',evidence)
    text=('可用于训练' if summary['grasp_verified']
          else '已排除：'+str(summary['rejection_reason']))
    print(f"ACT 接近数据：{summary['sample_count']} 帧，{text}。",flush=True)


def discard_act_approach_recording(recorder, reason):
    try:
        recorder.finish(False,reason)
    except Exception as error:
        # stop() joins the worker before writing metadata. A disk error must
        # neither mask the original motion failure nor prevent its hold command.
        recorder.finalized=True
        print('ACT 失败记录保存异常，本轮不能用于训练：'+str(error),flush=True)


def resume_high_table(arm,source,c,timeout,execute,restore_opening=False):
    """One supervised continuation with the regular synchronized bottle controller."""
    import bottle_high_table as high
    import bottle_resume_after_approach_collision as rejoin
    if source.get('held'):
        table_stage(arm,'return_review')
        import bottle_resume_release as transfer
        q,width=high.held_state(arm,source,'lift_hold')
        route=transfer.fixed_transfer_route(q,c)
        from bottle_high_table_geometry import check_held_return, near_table_rows
        check_held_return(route)
        g=source['geometry']
        rows=near_table_rows(g) if 'near_planes' in g else [g]
        scene=high.Check(g,c,rows)
        if source.get('reviewed_return_patch') is not None:
            scene.reviewed_low.add(source['reviewed_return_patch'])
        remaining=source.get('remaining_lift')
        qreturn=q
        if remaining:
            remaining,report=high.verify_remaining_lift(scene,source,q,c,arm.cancel_check)
            write_json(arm.run/'remaining_lift_check.json',report)
            qreturn=np.asarray(remaining['lift_deg'])
            print('剩余抬升路径复核通过',report,flush=True)
        audit=scene.segment('return',qreturn,high.VIEW,source['attached'],cancel=arm.cancel_check)
        write_json(arm.run/'held_return_check.json',audit)
        print('已提起，持瓶返回路径核对通过',audit,flush=True)
        fresh,width=high.held_state(arm,source,'before_return')
        high.require(max(abs(fresh-q))<.2,'带瓶规划期间关节改变')
        write_json(arm.run/'resume_validation.json',dict(source_run=str(source['source']),
                lift_step=source['lift_step'],operator_confirmed_held=execute))
        if not execute:return
        phase='lift' if remaining else 'return'
        arm.cancel_check()
        state=high.fresh_hold(arm,width,q,source)
        actual=np.asarray(state['joints_mdeg'])/1000
        transfer.verify_held(source,actual,telemetry(arm))
        arm.additional_scene_check=lambda actual:scene.pose(
            actual,phase,2*source['geometry']['radius_m'],source['attached'])
        arm.additional_scene_check(actual)
        transfer.claim_source(source['source'],arm.run)
        table_stage(arm,phase)
        if remaining:
            write_json(arm.run/'geometry.json',g)
            write_json(arm.run/'contact.json',source['contact'])
            arm.bottle_hold_command=source['hold_command']
            start=np.asarray(remaining['start_deg'])
            with bottle_lift_speed(arm,c):
                lift_bottle_direct(arm,None,start,width,g,c,remaining)
            qheld=np.asarray(arm.state(holding=width)['joints_mdeg'])/1000
            high.require(max(abs(qheld-qreturn))<.30,'剩余提起未到达原计划终点')
            arm.high_table_scene=scene
            result=transfer_behind_and_release(arm,start,qheld,width,g,c)
            high.require(result['status']=='bottle_held_at_transition','未确认持瓶停靠')
            table_stage(arm,'held_at_view_1')
            save_frame(arm.run,'held_at_view_1',arm.camera_source.frame())
            return result
        arm.high_table_scene=scene
        result=transfer.fixed_transfer_and_release(arm,width,c,contact=source['contact'])
        high.require(result['status']=='bottle_held_at_transition','未确认持瓶停靠')
        table_stage(arm,'held_at_view_1')
        save_frame(arm.run,'held_at_view_1',arm.camera_source.frame())
        return result
    def claim():
        arm.cancel_check()
        with (source['source']/high.CLAIM).open('x') as stream:
            json.dump({'run':str(arm.run),'time':time.time(),'restore_opening':restore_opening},stream)
    if restore_opening:
        folder=arm.run/'before_open'
        folder.mkdir()
        frames=high.capture(arm,source,folder)
        q0,grip=high.opening_sweep(arm,source,frames,c)
        if not execute:
            write_json(arm.run/'preview.json',{'motion_commanded':False,'opening_sweep_only':True})
            print('空爪外张扫掠预览通过，后续路径须按张开后实测开口重新规划',flush=True)
            return
        def stationary(q):
            high.require(max(abs(q-q0))<.15,'空爪张开期间六轴发生变化')
        claim()
        arm.additional_scene_check=stationary
        try:
            arm.open_empty(c['open_feedback_mm'],effort_mNm=200,initial_effort_limit_nm=.22,
                           require_arm_stationary=True)
        finally:
            arm.additional_scene_check=None
        report=json.loads((arm.run/'gripper_open_result.json').read_text())
        high.use_settled_opening(source,c,report['samples'])
        print('空爪稳定反馈 %.2f mm，保守物理开口 %.2f mm'%(
            source['opening_mm'],source['opening_m']*1000),flush=True)
    arm.event('high_table_capture','核对停机记录、空爪和 33 帧近距离 RGB-D')
    frames=high.capture(arm,source)
    initial,plan=high.prepare(source,frames,arm.run,c,arm.cancel_check,timeout)
    exit_plan,route,grip=high.checked_start(arm,source,plan,c,initial)
    if not execute:
        write_json(arm.run/'preview.json',{'motion_commanded':False,
                   'target':'hold_at_observation_1','source':str(source['source'])})
        print('高桌续抓现场预览通过，未下发运动或夹爪命令',flush=True)
        return
    if not restore_opening:claim()
    g=source['geometry']
    scene=source['guard']
    minimum=source.get('opening_m',high.LOW)
    def verify_open(q):
        check_unloaded(arm, minimum=source.get('feedback_floor',high.MIN_OPEN_FEEDBACK_MM))
    arm.additional_scene_check=verify_open
    arm.approach_opening=grip['opening_mm']
    if exit_plan is not None:
        rejoin.execute_exit(arm,exit_plan,source,c)
        before,q,_=high.verify_stationary(arm,source,'exit',exit_plan['target_deg'])
    else:
        high.require(source.get('outward_done'),'缺少退让完成记录')
        before=source['start_frame']
        q=before['joint_deg']
    for wp in route['waypoints']:
        name=wp['name']
        target=np.asarray(wp['joint_deg'])
        qnow=np.asarray(fresh_bottle_state(arm,holding=arm.approach_opening)['joints_mdeg'])/1000
        high.require(max(abs(qnow-q))<.15,'现场位置在复核后发生变化')
        for width in (minimum,c['actual_max_opening_m']):
            scene.segment(name,qnow,target,cancel=arm.cancel_check,empty_opening=width)
        def check_approach(actual):
            verify_open(actual)
            scene.pose(actual,name,minimum)
        arm.additional_scene_check=check_approach
        approach_bottle(arm,before,qnow,target,g,c['actual_max_opening_m'],name)
        before,q,_=high.verify_stationary(arm,source,name,target)
    return high.finish_aligned(arm,c,source,q,plan,scene,execute)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true',help='实际执行抓取和提起，再按配置持瓶停靠或放置回零')
    p.add_argument('--record-act-approach',action='store_true',
                   help='执行原有完整抓瓶流程，同步采集张爪后的接近段，成功后标为 ACT 训练数据')
    p.add_argument('--check-waypoints',action='store_true',
                   help='仅离线检查观测位和已启用的停靠或放置目标，不连接相机或 CAN')
    p.add_argument('--auto-observe',action='store_true',help='执行时从零位附近将 J5 调到 -30°，改善观察；预览模式不移动')
    resume=p.add_mutually_exclusive_group()
    resume.add_argument('--high-table',action='store_true',
                        help='趴卧高桌新任务，1 号位小幅补拍，重新定位，提起后持瓶返回 1 号位')
    checkpoint=p.add_mutually_exclusive_group()
    checkpoint.add_argument('--resume-at-pregrasp',type=Path,
                            help='只用于高桌预抓取位的航向或近景桌面配准停机，原位二次定位')
    checkpoint.add_argument('--resume-at-grasp',type=Path,
                            help='仅续接已到达 GPU 夹持位、闭爪前返回余量复核中止的任务')
    p.add_argument('--reviewed-return-patch',help='已现场确认的低位深度点集 SHA-256')
    p.add_argument('--confirm-single-bottle',action='store_true',
                   help='现场已复核此次停点的桌上仅有目标瓶，检查瓶盖和标签边缘的疑似深度杂点')
    checkpoint.add_argument('--reobserve-from',type=Path,
                   help='仅供高桌在接近起段航向中止后复核空爪、原路短退补拍')
    resume.add_argument('--resume-run',type=Path,
                        help='仅在上次失败的夹持位续闭爪并提起；核对实时关节、开口和瓶身画面，不回零或转运')
    resume.add_argument('--resume-approach-run',type=Path,
                        help='仅续跑 J5 限位中止且仍在旧预抓取位的空夹爪任务，重新规划后执行到当前配置的终点')
    resume.add_argument('--resume-high-table',type=Path,
                        help='从已核对的高桌对中停点重新定位和规划；默认仅预览，执行时持瓶停在 1 号观察位')
    p.add_argument('--confirm-held',action='store_true',help='已现场确认提起后稳定夹持，仅续持瓶返回')
    p.add_argument('--restore-empty-opening',action='store_true',
                   help='仅用于高桌续抓，单独复核原位向外张爪，再以实测开口规划')
    p.add_argument('--confirm-target-in-gripper',action='store_true',
                   help='仅用于续抓：操作者已现场确认瓶身仍在两指之间；使用人工目标确认，保留关节、开口、碰撞和夹持保护')
    p.add_argument('--resume-complete-cycle',action='store_true',
                   help='原位续抓后执行到当前配置的终点，必须确认瓶身仍在两指之间')
    p.add_argument('--stage',choices=['observe','approach','grasp'],default='grasp',help='执行停靠阶段：仅观察/到夹持位不闭爪/完整抓取')
    p.add_argument('--pixel',type=int,nargs=2,metavar=('X','Y'))
    p.add_argument('--bottle-target',choices=['nearest','single'],default='nearest',
                   help='默认按相机三维距离由近到远尝试，采用首个几何和完整路径均可行的瓶子；single 仅允许单瓶，--pixel 锁定目标')
    p.add_argument('--scene-obstacles',action=argparse.BooleanOptionalAction,default=None,
                   help='邻瓶建模及碰撞检查，默认关闭；仅显式开启时把其他瓶子加入障碍场景')
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--grasp-generator',choices=['native','graspgenx'],default='native',
                   help='抓取候选来源；默认沿用原有瓶身候选，graspgenx 使用预训练模型')
    p.add_argument('--graspgenx-planner',choices=['graspmoe','diffusion'],default='graspmoe')
    p.add_argument('--graspgenx-lab',type=Path,default=Path.home()/'piper-graspgenx-lab')
    p.add_argument('--graspgenx-num-grasps',type=int,default=200)
    p.add_argument('--graspgenx-topk',type=int,default=50)
    p.add_argument('--graspgenx-threshold',type=float,default=.7)
    p.add_argument('--motion-planner',choices=['native','curobo'],default='native')
    p.add_argument('--curobo-lab',type=Path,default=Path.home()/'piper-curobo-lab')
    p.add_argument('--curobo-grasp-selection',choices=['legacy','paper_ik'],default='legacy')
    p.add_argument('--curobo-timeopt-timing',action='store_true')
    p.add_argument('--speed',type=int,default=18,choices=range(1,MAX_JOINT_SPEED_PERCENT+1),help='关节运动速度 1–18%%；默认 18%%')
    p.add_argument('--gpu-view-reference',type=Path,help='本次 1 号位的 view_arrival.json 或补拍停点记录')
    p.add_argument('--restore-empty-look',action='store_true',
                   help='仅限补拍位桌面检测停机后，现场确认空爪，复查后原位调整开度与腕部角度')
    p.add_argument('--prepare-empty-gripper',action='store_true',
                   help='仅供已现场确认的空爪启动，在 1 号位完成全开口检查后原位张爪')
    view_jaw=p.add_mutually_exclusive_group()
    view_jaw.add_argument('--arm-only-view',action='store_true',
                   help='现场确认空爪，以全开口检查观察路径，项目不读写夹爪')
    view_jaw.add_argument('--prepare-open-view',action='store_true',
                   help='已现场确认空爪和张爪空间，允许在零位按需张爪再前往 1 号位')
    view_jaw.add_argument('--prepare-closed-view',action='store_true',
                   help='仅限现场已确认的闭合空爪和近零起点，保持原开度，沿已检查路径归零去 1 号位')
    p.add_argument('--high-table-gpu-socket', type=Path,
                   help='仅新高桌任务。使用已连接的工作站 GraspGenX 和 cuRobo，失败即停止')
    p.add_argument('--high-table-return-speed',type=int,
                   help='高桌任务持瓶返回速度，受固定转运上限约束，省略时不超过接近速度')
    p.add_argument('--high-table-look-lift-speed',type=int,
                   help='仅高桌 GPU 新任务，指定补拍和抬升速度，省略时沿用原配置')
    p.add_argument('--approach-speed-factor',type=float,default=BOTTLE_APPROACH_DEFAULT_SPEED_FACTOR,
                   help='固定时间接近轨迹整体速度系数 0.25–1.0，默认 1.0；0.6 恢复原接近节拍，控制器仍使用 --speed')
    p.add_argument('--parallel-open',action=argparse.BooleanOptionalAction,default=True,
                   help='在前往预抓取位时张爪，最终接近瓶身前确认张爪到位；--no-parallel-open 恢复先张爪再前往')
    p.add_argument('--planning-timeout',type=float,default=30.,help='抓取规划预算秒数，默认 30，范围 1–120；不改变运动速度或碰撞阈值')
    p.add_argument('--persistent-workers',action=argparse.BooleanOptionalAction,default=True,
                   help='复用视觉、GraspGenX 和 cuRobo 常驻 worker；--no-persistent-workers 恢复每次任务独立进程')
    p.add_argument('--persistent-camera',action=argparse.BooleanOptionalAction,default=True,
                   help='复用常驻 RGB-D 相机服务，退出任务只关闭客户端；可用 stop_persistent_workers.py --name camera 释放设备')
    p.add_argument('--observe-from-joint-feedback',action=argparse.BooleanOptionalAction,default=True,
                   help='自动前往固定观察位时使用新鲜关节反馈，省去零位 RGB-D 采集；到观察位后仍采集新图像')
    p.add_argument('--gpu-observation',action=argparse.BooleanOptionalAction,default=True,
                   help='cuRobo GPU 几何模式下使用原全开闭夹指凸包检查观察路径；--no-gpu-observation 恢复 CPU/FCL')
    p.add_argument('--gpu-geometry',action=argparse.BooleanOptionalAction,default=True,
                   help='cuRobo 模式下用 CUDA 计算提起逆解、轨迹 FK 和离桌距离；--no-gpu-geometry 恢复原 CPU 计算')
    p.add_argument('--gpu-collision',action=argparse.BooleanOptionalAction,default=True,
                   help='cuRobo GPU 几何模式下在 CUDA 上执行原网格碰撞、距离查询及闭爪扫掠；--no-gpu-collision 使用 FCL')
    p.add_argument('--gripper-close-mode',choices=['incremental','fast'],default=None,
                   help='fast 按时间连续推进闭爪目标；incremental 使用原 0.5 mm 逐步闭爪；不改变力矩与夹持成功条件')
    p.add_argument('--motion',choices=['smooth','step'],default='smooth',help='按预计算路径执行，实测姿态检查遵循 bottle_motion_checks；step 保留为兼容别名')
    p.add_argument('--no-view',action='store_true',help='显式关闭可视化，用于无桌面的终端和自动测试')
    a=p.parse_args();c=load_config(a.config)
    if a.restore_empty_opening and a.resume_high_table is None:
        p.error('--restore-empty-opening 需要 --resume-high-table')
    high_source=None
    if a.high_table_return_speed is not None and not (a.high_table or a.resume_high_table):
        p.error('--high-table-return-speed 需要 --high-table')
    if a.resume_at_pregrasp and (not a.high_table or a.stage!='grasp'):
        p.error('预抓取停点仅允许高桌完整任务')
    if a.confirm_single_bottle and not (a.resume_at_pregrasp or a.resume_at_grasp):
        p.error('--confirm-single-bottle 仅适用于已复核的抓取停点')
    if a.resume_at_grasp is not None:
        if (not a.high_table or not a.high_table_gpu_socket or a.stage!='grasp'
                or not a.confirm_single_bottle or not a.reviewed_return_patch
                or a.high_table_return_speed!=9 or a.speed!=9):
            p.error('夹持位续接要求同一 GPU 任务、单瓶确认、已复核点集及 9% 速度')
    elif a.reviewed_return_patch:
        p.error('返回点集只适用于夹持位续接')
    if a.reobserve_from and not a.high_table:
        p.error('--reobserve-from 需要 --high-table')
    remote_gpu = a.high_table_gpu_socket is not None
    gpu_view = remote_gpu and a.high_table and a.auto_observe and a.stage=='observe'
    if (a.arm_only_view or a.prepare_closed_view or a.prepare_open_view) and not gpu_view:
        p.error('近零准备仅适用于 GPU 高桌观察位入口')
    if gpu_view and a.speed>zero_view_speed_limit(a.arm_only_view):
        p.error(f'零位到 1 号位限速 {zero_view_speed_limit(a.arm_only_view)}%')
    if a.restore_empty_look and (not a.gpu_view_reference or a.prepare_empty_gripper):
        p.error('补拍复核需要原观察记录，禁止同时启用夹爪启动')
    if a.gpu_view_reference and not (remote_gpu and a.high_table and a.stage=='grasp'
                                     and a.gpu_view_reference.is_file()):
        p.error('观察记录仅供高桌 GPU 抓取入口使用')
    if a.prepare_empty_gripper and not (remote_gpu and a.high_table and a.stage=='grasp' and a.execute):
        p.error('空爪启动仅用于已确认的高桌 GPU 新任务')
    if a.high_table_look_lift_speed is not None and not a.prepare_empty_gripper:
        p.error('补拍和抬升调速仅适用于高桌 GPU 空爪新任务')
    gpu_resume = remote_gpu and (a.resume_at_pregrasp is not None or a.resume_at_grasp is not None)
    if gpu_resume and (not a.confirm_single_bottle or a.gpu_view_reference or a.prepare_empty_gripper
                       or a.restore_empty_look or a.speed>9 or (a.high_table_return_speed or 0)>9):
        p.error('GPU 预抓取续接需要现场确认单瓶，禁止启动空爪或恢复观察动作，限速 9%')
    if remote_gpu and (not a.high_table or (a.stage!='grasp' and not gpu_view)
            or a.reobserve_from or a.grasp_generator!='graspgenx' or a.motion_planner!='curobo'
            or not a.high_table_gpu_socket.is_socket() or a.curobo_grasp_selection!='legacy'
            or a.graspgenx_planner!='graspmoe' or not a.gpu_geometry or not a.gpu_collision
            or (a.graspgenx_threshold,a.graspgenx_topk,a.graspgenx_num_grasps)!=(.7,50,200)):
        p.error('GPU 高桌入口需要工作站专用通道及 GraspGenX + cuRobo 的默认参数，禁止续用旧位姿')
    if a.high_table:
        if ((a.auto_observe and not gpu_view) or a.pixel or a.check_waypoints or a.record_act_approach
                or a.stage not in ('observe','grasp')
                or (not remote_gpu and (a.grasp_generator!='native' or a.motion_planner!='native'))
                or a.motion!='smooth' or a.config.resolve()!=CONFIG.resolve()
                or not 1<=a.planning_timeout<=120):
            p.error('--high-table 仅支持单瓶观察或抓取，GPU 需指定工作站通道，无回零或放置')
        import bottle_high_table_start as fresh_table
        c=fresh_table.configuration(c,a.speed,return_speed=a.high_table_return_speed,
                                    look_lift_speed=a.high_table_look_lift_speed)
        if remote_gpu:
            c.update(gpu_high_table_socket=str(a.high_table_gpu_socket), gpu_approach_speed=a.speed,
                     prepare_open_view=a.prepare_open_view,
                     prepare_empty_gripper=a.prepare_empty_gripper,restore_empty_look=a.restore_empty_look)
        a.bottle_target='single'
        # The wrist camera takes a near view before insertion. Open before
        # observation, never in parallel with this two-stage movement.
        a.parallel_open=a.persistent_camera=a.persistent_workers=False
    gpu_held=False
    if a.resume_high_table is not None:
        gpu_held=(a.grasp_generator=='graspgenx' and a.motion_planner=='curobo')
        if (a.auto_observe or a.pixel or a.check_waypoints or a.record_act_approach
                or a.stage!='grasp' or (not gpu_held and (a.grasp_generator!='native' or a.motion_planner!='native'))
                or a.motion!='smooth' or a.scene_obstacles is False or a.gripper_close_mode=='fast'
                or a.config.resolve()!=CONFIG.resolve() or not 1<=a.planning_timeout<=120):
            p.error('--resume-high-table 仅支持当前原生抓瓶配置，禁止回零、换目标或关闭障碍物检查')
        from bottle_high_table import config_for_resume,evidence
        c=config_for_resume(c)
        high_source=evidence(a.resume_high_table)
        if gpu_held != high_source.get('gpu',False) or (
                gpu_held and not (a.speed==9 and (
                    (high_source.get('remaining_lift') and a.high_table_return_speed==9)
                    or (high_source.get('refresh_can') and a.high_table_return_speed is None)))):
            p.error('GPU 持瓶续接仅允许原 9% 提起停点及其返回轨迹')
        if high_source.get('held') and (a.restore_empty_opening or (a.execute and not a.confirm_held)):
            p.error('提起后的停点只允许 --confirm-held 持瓶返回')
        if high_source.get('already_open') and a.restore_empty_opening:
            p.error('本次停机已完成张爪，禁止重放张爪动作')
        if high_source.get('remaining_lift'):
            from bottle_high_table_start import configuration
            c=configuration(load_config(CONFIG),a.speed,return_speed=a.high_table_return_speed)
        else:
            if a.high_table_return_speed is not None:
                p.error('仅高桌新任务或中途续抬升可指定返回速度')
            a.speed=min(a.speed,13 if high_source.get('refresh_can') else 5)
        if high_source.get('refresh_can'):
            c['bottle_transfer']['speed_percent']=a.speed
        a.parallel_open=False
        a.persistent_camera=False
    if a.confirm_held and not (high_source and high_source.get('held')):
        p.error('--confirm-held 仅用于已提起后的高桌续接')
    c['bottle_target_selection']=a.bottle_target
    if a.scene_obstacles is not None:c['bottle_scene_obstacles']=a.scene_obstacles
    c['bottle_parallel_open']=a.parallel_open
    if a.gripper_close_mode is not None:c['bottle_close_motion']=a.gripper_close_mode
    if not .25<=a.approach_speed_factor<=1.:
        p.error('--approach-speed-factor 必须在 0.25–1.0')
    if a.motion_planner=='curobo' and a.grasp_generator!='graspgenx':
        p.error('--motion-planner curobo 需要 --grasp-generator graspgenx')
    if a.curobo_timeopt_timing and (a.motion_planner!='curobo' or a.curobo_grasp_selection!='paper_ik'):
        p.error('--curobo-timeopt-timing 需要 cuRobo paper_ik 抓取选择')
    if a.record_act_approach and (not a.execute or a.stage!='grasp' or a.check_waypoints
                                 or a.resume_run is not None or a.resume_approach_run is not None):
        p.error('--record-act-approach 仅适用于 --execute 的正常完整 grasp 流程，不支持预览/续跑')
    if a.resume_run is not None and (not a.execute or a.stage!='grasp' or a.auto_observe or a.pixel):
        p.error('--resume-run 仅可与 --execute 和默认 grasp 阶段一起使用；不得自动观察或指定像素')
    if a.resume_approach_run is not None and (not a.execute or a.stage!='grasp' or a.auto_observe or a.pixel):
        p.error('--resume-approach-run 仅可与 --execute 和默认 grasp 阶段一起使用；不得自动观察或指定像素')
    if a.confirm_target_in_gripper and a.resume_run is None:
        p.error('--confirm-target-in-gripper 仅适用于 --execute --resume-run 的原位续抓')
    if a.resume_complete_cycle and (a.resume_run is None or not a.confirm_target_in_gripper):
        p.error('--resume-complete-cycle 必须与 --execute --resume-run --confirm-target-in-gripper 一起使用')
    if (a.execute and a.stage=='grasp' and a.resume_run is None
            and a.resume_approach_run is None and high_source is None and not a.high_table and c.get('placement') is None):
        raise RuntimeError('完整水瓶抓取缺少目标位置标定；基础抓取脚本不能隐式把 J1 再加 150°。'
                           '请使用 ./pick-and-place table basket bottle --execute，'
                           '由位置适配层注入已标定篮内释放位、撤离位和回零路径')
    if a.check_waypoints:
        print(json.dumps(waypoint_report(c),ensure_ascii=False,indent=2));return
    if a.execute and a.stage=='grasp' and not c.get('grasp_table_contact_reviewed',True):
        raise RuntimeError('水瓶夹爪碰桌记录尚未复核，禁止自动回零/抓取')
    require_desktop_closed();check_calibration()
    from project_access_client import shared_camera,project_access
    if shared_camera():
        a.persistent_camera=True
    stop,run=context('bottle');camera=CameraSource()
    startup_started=time.monotonic();startup={'persistent_camera':a.persistent_camera}
    client=None if (a.resume_run is not None or a.resume_approach_run is not None or high_source is not None) else VisionClient()
    if client is not None:client.persistent=a.persistent_workers
    viewer=Viewer(run,stop,not a.no_view)
    controller_type=Controller
    if c.get('bottle_motion_profile')=='synchronized':
        controller_type=SynchronizedBottleController
    arm=controller_type(camera,stop,run,a.speed,motion=a.motion)
    # Select before connection() asks for its first fresh feedback sample.
    arm.arm_only_observation=gpu_view and a.arm_only_view
    camera.persistent=a.persistent_camera
    arm.bottle_approach_speed_factor=a.approach_speed_factor
    # Apply both selections to approach, lift and transfer execution. Only the
    # bottle controller reads this policy; the shared bag runtime is unchanged.
    arm.bottle_motion_profile=c.get('bottle_motion_profile','staged')
    arm.bottle_motion_checks=c.get('bottle_motion_checks','continuous')
    arm.smooth_motion_transitions=c.get('smooth_motion_transitions',False)
    arm.bottle_capture_stability_checks=bottle_capture_settings(c)['stability_gate_enabled']
    arm.bottle_planning_clearance_m=BOTTLE_PLANNING_CLEARANCE_M
    arm.bottle_runtime_clearance_tolerance_m=float(
        c.get('bottle_runtime_clearance_tolerance_m',BOTTLE_RUNTIME_CLEARANCE_TOLERANCE_M))
    arm.bottle_runtime_clearance_m=(
        arm.bottle_planning_clearance_m-arm.bottle_runtime_clearance_tolerance_m)
    act_recorder=None;gpu_client=None
    if a.motion_planner=='curobo' and a.gpu_geometry and not remote_gpu and not gpu_held:
        from curobo_bridge import CuroboClient,GpuGeometryBackend
        gpu_client=CuroboClient(run,a.curobo_lab,persistent=a.persistent_workers)
        arm.gpu_geometry_backend=GpuGeometryBackend(gpu_client,guard.CAL,c,timeout_s=a.planning_timeout,
                                                    mesh_collision=a.gpu_collision)
    try:
        camera_started=time.monotonic();camera.start()
        tick=time.monotonic();viewer.start();startup['viewer_seconds']=time.monotonic()-tick
        deadline=time.monotonic()+15
        while True:
            arm.cancel_check()
            try:camera.health();break
            except RuntimeError:
                if getattr(camera,'failed',False) or time.monotonic()>deadline:raise RuntimeError(camera.error)
                time.sleep(.1)
        startup['camera_start_to_ready_seconds']=time.monotonic()-camera_started
        service_info=getattr(camera,'service_info',None)
        if service_info is not None:write_json(run/'camera_service.json',service_info)
        tick=time.monotonic()
        with project_access(arm.cancel_check),arm.connection():
            startup['can_connection_seconds']=time.monotonic()-tick
            try:
                if a.high_table or high_source is not None:
                    from high_table_task import attempt
                    parent=(a.resume_at_grasp or a.resume_at_pregrasp or a.reobserve_from
                            or a.resume_high_table or (a.gpu_view_reference and a.gpu_view_reference.parent))
                    with attempt(arm,a.execute,parent):
                        if high_source is not None:
                            resume_high_table(arm,high_source,c,a.planning_timeout,
                                              a.execute,a.restore_empty_opening)
                        else:
                            fresh_table.run_task(arm,c,a,client,gpu_view)
                    return
                if a.resume_approach_run is not None:
                    g,old_plan,reference,source_error=load_approach_resume_evidence(a.resume_approach_run)
                    g=apply_scene_obstacle_policy(g,c)
                    current,q=arm.capture();save_frame(run,'resume_approach_current',current)
                    gripper=check_unloaded(arm, confirm=True)
                    evidence=verify_approach_resume_state(current,q,gripper,g,old_plan)
                    resume_config=resume_placement_config(c,old_plan)
                    plan=plan_pick(reference['joint_deg'],g,resume_config,
                                   cancel=arm.cancel_check,timeout_s=a.planning_timeout,
                                   reference=reference)
                    plan['approach_route']=plan_approach_waypoints(
                        q,plan['pregrasp_deg'],plan['grasp_deg'],g,resume_config,arm.cancel_check)
                    write_json(run/'resume_approach_validation.json',{
                        'source_run':str(a.resume_approach_run.resolve()),
                        'source_error':source_error['error'],**evidence,
                        'nominal_joint_limits_only':True})
                    write_json(run/'geometry.json',g);write_json(run/'plan.json',plan)
                    arm.event('resume_approach_verified',
                              '旧接近中止、张开夹爪和现场瓶体几何已复核；按当前名义关节范围重新规划并继续')
                    arm.approach_opening=float(gripper['opening_mm'])
                    before=current
                    for waypoint in plan['approach_route']['waypoints']:
                        name=waypoint['name'];qnow=np.asarray(arm.state()['joints_mdeg'])/1000
                        before,_=approach_bottle(arm,before,qnow,np.asarray(waypoint['joint_deg']),
                                                 g,resume_config['actual_max_opening_m'],name)
                    qgrasp=np.asarray(arm.state()['joints_mdeg'])/1000
                    execute_grasp(arm,before,qgrasp,g,resume_config,True,True,
                                  plan.get('placement'))
                    return
                if a.resume_run is not None:
                    g,plan,motion,failure,reference=load_resume_evidence(a.resume_run)
                    g=apply_scene_obstacle_policy(g,c)
                    if a.resume_complete_cycle:
                        validate_complete_resume_source(a.resume_run,plan,c)
                        c=resume_placement_config(c,plan)
                    current,q=arm.capture();save_frame(run,'resume_current',current)
                    gripper=check_unloaded(arm)
                    if a.confirm_target_in_gripper:
                        evidence=verify_operator_confirmed_resume(reference,q,g,c,gripper['opening_mm'],
                                                  failure['last_feedback']['opening_mm'])
                        message='采用现场确认：瓶身位于两指之间；关节、开口和桌面净空已复核，仅续闭爪并提起'
                    else:
                        evidence=verify_resume_frame(reference,current,q,g,gripper['opening_mm'],
                                                      failure['last_feedback']['opening_mm'])
                        message='当前夹持位、瓶身画面与上次停位一致；仅续闭爪并提起'
                    write_json(run/'resume_validation.json',{'source_run':str(a.resume_run.resolve()),
                               'grasp_joint_deg':np.asarray(q).tolist(),**evidence})
                    if a.resume_complete_cycle:
                        from bottle_resume_release import plan_transfer
                        lift=plan_guarded_lift(np.asarray(q,float),g,c,arm.cancel_check)
                        transfer=plan_transfer(np.asarray(lift['lift_deg']),
                            np.asarray(plan['placement']['release_deg']),g,
                            np.asarray(lift['T_flange_object']),c,arm.cancel_check)
                        write_json(run/'resume_completion_plan.json',{'lift':lift,'transfer':transfer})
                        # Never replay the same complete-cycle resume source.
                        claim=Path(a.resume_run)/'bottle_complete_resume_claim.json'
                        with claim.open('x') as stream:
                            json.dump({'run':str(run.resolve()),'time':time.time()},stream)
                        message=('原位与目标已确认，40 mm 抬升已检查，提起后到过渡位停稳并保持夹持'
                                 if c.get('bottle_transfer',{}).get('stop_at_observation_transition',False) else
                                 '原位与目标已确认，40 mm 抬升已检查；按图一、图二、图一、零位完成循环'
                                 if c.get('bottle_transfer',{}).get('profile')=='fixed_waypoints'
                                 else '原位与目标已确认，抬升/转运/释放/回零路径已重新检查；直接续闭爪完成循环')
                    arm.event('resume_verified',message)
                    execute_grasp(arm,current,np.asarray(q,float),g,c,True,a.resume_complete_cycle,
                                  plan.get('placement') if a.resume_complete_cycle else None,
                                  operator_confirmed_target=a.confirm_target_in_gripper)
                    return
                joint_initial=(a.observe_from_joint_feedback and a.execute and a.auto_observe
                               and configured_observation(c) is not None)
                tick=time.monotonic()
                before,q=initial_observation_state(arm,run,joint_feedback=joint_initial)
                startup.update(initial_rgbd_capture_skipped=joint_initial,
                               initial_state_seconds=time.monotonic()-tick)
                if a.execute and a.auto_observe:
                    configured=configured_observation(c)
                    if configured is not None:
                        tick=time.monotonic();options={}
                        backend=getattr(arm,'gpu_geometry_backend',None)
                        if a.gpu_observation and backend is not None:options['geometry_backend']=backend
                        route=plan_configured_observation(q,c,arm.cancel_check,**options)
                        startup['observation_path_check_seconds']=time.monotonic()-tick
                        startup['ready_to_observe_seconds']=time.monotonic()-startup_started
                        write_json(run/'observe_plan.json',route)
                        if route.get('already_at_observation'):
                            arm.event('observing','已在标定水瓶观察位，使用本次新采集画面重新识别，不重复移动')
                            if before is None:before,q=arm.capture()
                        else:
                            arm.event('observing','按五次缓动曲线连续前往已标定饮料瓶观察位')
                            go_bottle_observation(arm,configured);before,q=arm.capture()
                    elif abs(q[0])>.25:
                        controller=ObservationReposition(camera,stop,lambda e:None,kind='home')
                        target=controller.make_target(q);plan_probe(before,target,observation_reposition=True)
                        go_bottle_observation(arm,target);before,q=arm.capture()
                    if configured is None and q[4]>-29.8:
                        controller=ObservationReposition(camera,stop,lambda e:None,kind='tilt')
                        target=controller.make_target(q);plan_probe(before,target,observation_reposition=True)
                        go_bottle_observation(arm,target);before,q=arm.capture()
                if a.stage=='observe':
                    save_frame(run,'observation',before);publish(run,'观察图已保存；未张爪或抓取。',snapshot='observation.png')
                    print('观察图已保存；未张爪或抓取。');return
                if ('capture_stability_checked' in before or
                        ('capture_image_motion_px' in before and 'joint_span_mdeg' in before)):
                    before,consensus_frames,q,_=capture_bottle_observation_set(arm,before,q,c,stop)
                else:
                    # Lightweight/offline test doubles and historical callers
                    # may not carry live capture-quality metadata. Preserve
                    # their single-frame behavior. Live bottle captures carry
                    # either unchecked-depth metadata or the opt-in motion metrics.
                    consensus_frames=[]
                target_search=BottleTargetSearch()
                g,before,q=recognize_with_view_retry(arm,before,q,run,client,c,a.pixel,stop,
                    execute=a.execute,extra_frames=consensus_frames,target_search=target_search)
                def planning_progress(report):
                    write_json(run/'planning_progress.json',report)
                    text=planning_progress_text(report)
                    publish(run,text,phase='planning')
                    print(text,flush=True)
                def plan_target(target_geometry,planning_frame,planning_q,planning_config,
                                remaining,planning_cancel):
                    before,q,c=planning_frame,planning_q,planning_config
                    g=target_geometry
                    planning_options={}
                    if a.grasp_generator=='graspgenx':
                        from graspgenx_bridge import generate_candidates,NoGraspCandidates
                        publish(run,'正在运行 GraspGenX 抓取生成和评分',phase='planning')
                        try:
                            proposals,generator_report=generate_candidates(
                                before,c,run,lab=a.graspgenx_lab,planner=a.graspgenx_planner,
                                num_grasps=a.graspgenx_num_grasps,topk=a.graspgenx_topk,
                                threshold=a.graspgenx_threshold,cancel=planning_cancel,
                                geometry=g if a.motion_planner=='curobo' else None,
                                defer_topk=a.motion_planner=='curobo',persistent=a.persistent_workers)
                        except NoGraspCandidates as error:
                            raise PlanningFailure(str(error),
                                {'status':'no_body_candidates','generator':'graspgenx'}) from error
                        planning_options['candidate_provider']=lambda *args,**kwargs:proposals
                    publish(run,f'目标几何已通过，正在规划抓取路径（预算 {a.planning_timeout:g} 秒）',phase='planning')
                    if a.motion_planner=='curobo':
                        from curobo_bridge import plan_pick_gpu
                        plan=plan_pick_gpu(q,g,c,proposals,run,lab=a.curobo_lab,cancel=planning_cancel,
                                           selection_policy=a.curobo_grasp_selection,
                                           timeopt_timing=a.curobo_timeopt_timing,
                            timeout_s=remaining,progress=planning_progress,reference=before,
                            topk=a.graspgenx_topk,persistent=a.persistent_workers,client=gpu_client,
                            geometry_backend=getattr(arm,'gpu_geometry_backend',None))
                    else:
                        plan=plan_pick(q,g,c,cancel=planning_cancel,timeout_s=remaining,progress=planning_progress,reference=before,**planning_options)
                    if a.grasp_generator=='graspgenx':plan['grasp_generator']=generator_report
                    return plan
                g,plan,before,q=plan_bottle_observations(
                    arm,g,before,q,run,client,c,a.pixel,stop,target_search,plan_target,
                    execute=a.execute,timeout_s=a.planning_timeout)
                c=observation_recognition_config(c,target_search)
                if isinstance(plan.get('grasp_contact_geometry'),dict):
                    g['grasp_contact_geometry']=plan['grasp_contact_geometry']
                if not plan.get('approach_route'):
                    plan['approach_route']=plan_approach_waypoints(
                        q,plan['pregrasp_deg'],plan['grasp_deg'],g,c,arm.cancel_check)
                write_json(run/'geometry.json',g);write_json(run/'plan.json',plan)
                publish(run,'识别和路径检查通过',phase='plan_ready')
                print(f"识别和路径检查通过，规划耗时 {plan.get('planning_seconds',0):.2f} 秒。预览：",run/'preview.png',flush=True)
                location=plan.get('grasp_location')
                if location:
                    print(f"夹持位置：桌面以上 {location['height_m']*1000:.1f} mm；"
                          +'在实测直筒接触带内按总关节行程选择可行路径',flush=True)
                view=plan.get('visibility_prediction')
                if view:
                    print(f"视野优先规划（预测值）：预抓取可见 {view['views']['pregrasp']['predicted_visible_points']} 个已测特征，"
                          f"夹持位可见 {view['views']['grasp']['predicted_visible_points']} 个；运动途中不重新检测目标。",flush=True)
                if not a.execute:
                    publish(run,'识别和规划通过；本次仅预览，未发送运动或夹爪命令。')
                    print('未发送运动/夹爪命令。加 --execute 执行。');return
                print('执行模式：自动复核现场并开始张爪、接近、夹持和提起。',flush=True)
                def after_open():
                    nonlocal act_recorder
                    if a.record_act_approach:
                        act_recorder=start_act_approach_recording(arm,c)
                if a.parallel_open:
                    arm.start_approach_opening(c['open_feedback_mm'],on_open=after_open)
                else:
                    arm.approach_opening=open_bottle_gripper(arm,c)
                    after_open()
                if plan.get('prepare_required',False):
                    current=np.array(arm.state()['joints_mdeg'])/1000
                    target=np.array(plan['prepare_deg'])
                    before,actual=approach_bottle(arm,before,current,target,g,c['actual_max_opening_m'],'prepare')
                continuous_approach=getattr(arm,'smooth_motion_transitions',False)
                prepared_approach=None
                gpu_approach=any('trajectory_deg' in row for row in plan['approach_route']['waypoints'])
                if continuous_approach and gpu_approach:
                    current=np.asarray(arm.state()['joints_mdeg'])/1000
                    try:
                        prepared_approach=prepare_bottle_approach_route(
                            arm,current,g,c,plan['approach_route'])
                    except RuntimeError as error:
                        arm.event('approach_blend_unavailable',str(error))
                        continuous_approach=False
                    else:
                        if not prepared_approach.blend:
                            arm.event('approach_blend_unavailable',
                                      getattr(prepared_approach,'fallback_reason','连续过渡不可用'))
                            continuous_approach=False
                if continuous_approach:
                    before,actual=approach_bottle_route(arm,before,g,c,plan['approach_route'],
                        before_grasp_segment=arm.finish_approach_opening if a.parallel_open else None,
                        prepared_route=prepared_approach)
                for waypoint in ([] if continuous_approach else plan['approach_route']['waypoints']):
                    name=waypoint['name']
                    if a.parallel_open and approach_allowed_contacts(name):arm.finish_approach_opening()
                    current=np.array(arm.state()['joints_mdeg'])/1000
                    target=np.array(waypoint['joint_deg'])
                    options=({'trajectory':waypoint['trajectory_deg'],
                              'trajectory_times_s':waypoint.get('trajectory_time_s')}
                             if 'trajectory_deg' in waypoint else {})
                    before,actual=approach_bottle(arm,before,current,target,g,c['actual_max_opening_m'],name,**options)
                if a.parallel_open:arm.finish_approach_opening()
                write_json(run/'geometry.json',g)
                if a.stage=='approach':print('已到夹持位置，夹爪保持张开；尚未抓取。');return
                qgrasp=np.array(arm.state()['joints_mdeg'])/1000
                if act_recorder is not None:act_recorder.stop()
                result=execute_grasp(arm,before,qgrasp,g,c,True,True,
                                     plan.get('placement'))
                if act_recorder is not None:finish_act_approach_recording(act_recorder,run,result)
            except Exception as error:
                cancel_opening=getattr(arm,'cancel_approach_opening',None)
                if cancel_opening is not None:cancel_opening()
                try:fail(arm,error)
                finally:
                    if act_recorder is not None:discard_act_approach_recording(act_recorder,str(error))
                raise
            finally:
                cancel_opening=getattr(arm,'cancel_approach_opening',None)
                if cancel_opening is not None:cancel_opening()
                # Stop the reader before the connection context disconnects CAN,
                # including cancellation and exceptions during grasp/transfer.
                if act_recorder is not None and not act_recorder.finalized:
                    discard_act_approach_recording(act_recorder,'流程未完整完成')
    except Exception as error:
        if not (run/'ERROR.json').exists():write_json(run/'ERROR.json',{'error':str(error),'time':time.time()})
        publish(run,'停止：'+str(error),error=not isinstance(error,StopRequested),
                phase='cancelled' if isinstance(error,StopRequested) else 'stopped')
        if isinstance(error,StopRequested):
            print(str(error),flush=True)
            return
        raise
    finally:
        if gpu_client is not None:
            backend=getattr(arm,'gpu_geometry_backend',None)
            if backend is not None:write_json(run/'curobo/gpu_geometry_report.json',backend.report())
            gpu_client.close()
        if client is not None:client.close()
        write_json(run/'startup_timing.json',startup)
        viewer.finish();camera.quit.set()
        if camera.thread:camera.thread.join(timeout=12)


if __name__=='__main__':main()
