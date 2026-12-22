"""Resolve a per-task AS2W basket release target without opening arm hardware."""
import asyncio
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

from formation_core import robot_pose,FRAMES
from pickup_heading_policy import HEAD_MIN_RAD,HEAD_MAX_RAD
from piper_grasp_runner.placement_math import (region_weights,MAX_EXTRAPOLATION_M,
    BOTTLE_RELEASE_HEIGHT_OFFSET_M,BAG_RELEASE_HEIGHT_OFFSET_M,release_height_offset)
from piper_grasp_runner.calibrated_placement import reference as current_reference,STATION_REFERENCE,STATION_RECIPIENTS

ROOT=Path(__file__).resolve().parent
MODES=('as2w_calibrated','fixed')


def checked_mode(value,default='as2w_calibrated',*,allow_station_reference=False):
    value=default if value is None else value
    if allow_station_reference and value=='station_reference':return value
    if value not in MODES:raise ValueError('请选择按 AS2W 标定放置或原固定放置')
    return value


def placement_heading_range(model):
    taught=model['orientation_by_robot_heading']['headings_rad']
    return (min(HEAD_MIN_RAD,taught[0]),max(HEAD_MAX_RAD,taught[-1]))


def math_modules():
    folder=ROOT/'piper_placement_calibration'
    for name in ('offline_planar_calibration','limit_aware_placement','offline_basket_geometry','offline_bag_placement'):
        path=folder/(name+'.py')
        if name in sys.modules:
            if Path(sys.modules[name].__file__).resolve()!=path.resolve():raise ValueError('放置数学模块来源不匹配')
            continue
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return {name:sys.modules[name] for name in ('offline_planar_calibration','limit_aware_placement','offline_basket_geometry','offline_bag_placement')}


class PlacementResolver:
    def __init__(self,state,settings=None):
        self.state=state;self.settings=settings or {};self.default_mode=self.settings.get('default_mode','as2w_calibrated')
        self.reference=current_reference()
        self.device_id='as2w'
        self.max_extrapolation_m=float(self.settings.get('max_extrapolation_m',MAX_EXTRAPOLATION_M))
        if not 0<=self.max_extrapolation_m<=MAX_EXTRAPOLATION_M:raise ValueError('放置标定外扩范围仅支持 0–30 cm')

    def for_station_reference(self,state,device):
        if device not in STATION_RECIPIENTS:raise ValueError('固定工位参考的机械狗无效')
        bound=copy.copy(self)
        bound.state=state;bound.device_id=device;bound.default_mode='station_reference'
        return bound

    def public(self):
        try:
            self.ensure_valid();ready=True;blocker=None
        except (ValueError,OSError,KeyError) as error:
            ready=False;blocker=str(error)
        active=current_reference()
        return {'enabled':True,'ready':ready,'blocker':blocker,
            'calibration_status':active.get('calibration_status','READY'),
            'new_samples_recorded':active.get('new_samples_recorded'),
            'new_samples_required':active.get('new_samples_required'),
            'calibration_session_id':active.get('new_calibration_session_id'),
            'source_sample_ids':list(active['model'].get('sample_ids',[])),
            'field_accuracy_validated':active.get('field_accuracy_validated',False),
            'default_mode':self.default_mode,'profile_id':self.reference['profile_id'],
            'bottle_height_offset_m':BOTTLE_RELEASE_HEIGHT_OFFSET_M,
            'bag_height_offset_m':BAG_RELEASE_HEIGHT_OFFSET_M,'max_extrapolation_m':self.max_extrapolation_m,
            'heading_range_rad':list(placement_heading_range(self.reference['model'])),
            'basket_along_lidar_m':.28,'basket_across_lidar_m':.42,
            'description':'按 AS2W 到站位姿解算；放瓶比原标定抬高 5 cm，放袋高度不变（原标定 +25 cm），近限位时筐内内收'}

    def ensure_valid(self):
        active=current_reference()
        if active.get('calibration_valid') is False:
            raise ValueError(active.get('calibration_blocker') or '旧四点放置标定已作废，请完成新的联合标定')
        if active['profile_id']!=self.reference['profile_id']:
            raise ValueError('放置标定版本已变化，请重新加载后再执行')

    def pose(self):
        self.ensure_valid()
        device=self.device_id
        packet=self.state.public();pose=robot_pose(device,packet);t=packet['telemetry'];loc=t['localization']
        nav=t.get('navigation') or {}
        if nav.get('formation',{}).get('queue_id') or nav.get('job',{}).get('phase') in ('CHECKING','STANDING','PLANNING','MOVING','ALIGNING','STARTING','STOPPING','CROUCHING'):
            raise ValueError(device.upper()+' 正在导航或编队，暂不启动标定放置')
        if device=='as2w' and loc.get('child_frame_id')!='as2w_base_link':raise ValueError('AS2W 机身参考与放置标定不一致')
        if t['workflow']['posture']['state']!='standing':raise ValueError('标定放置需要 '+device.upper()+' 在承接位置保持站立')
        if pose['speed']>.05 or abs(pose['yaw_speed_rad_s'])>.12:raise ValueError(device.upper()+' 尚在移动，暂不计算释放位')
        return dict(device_id=device,frame_id=FRAMES[device],boot_id=t['boot_id'],agent_instance_id=t['agent_instance_id'],
            x=pose['x'],y=pose['y'],yaw_rad=pose['yaw_rad'])

    def claim(self,owner):
        if getattr(self.state,'handoff_owner',None) not in (None,owner):raise ValueError(self.device_id.upper()+' 正在被其他任务使用')
        self.state.handoff_owner=owner

    def release(self,owner):
        if getattr(self.state,'handoff_owner',None) is owner:self.state.handoff_owner=None

    def guard(self,placement,*,arrival_latched=False):
        now=self.pose();before=placement['robot_pose']
        if any(now[k]!=before[k] for k in ('boot_id','agent_instance_id')):raise ValueError(self.device_id.upper()+' 会话已变化，未继续使用旧释放目标')
        if arrival_latched:return  # Queue guard checks the live standing, stationary body.
        if math.hypot(now['x']-before['x'],now['y']-before['y'])>.08:
            raise ValueError(self.device_id.upper()+' 已离开本次放置计算的位置，停止交接')
        angle=math.atan2(math.sin(now['yaw_rad']-before['yaw_rad']),math.cos(now['yaw_rad']-before['yaw_rad']))
        if abs(angle)>math.radians(5):raise ValueError(self.device_id.upper()+' 朝向已改变，停止使用旧放置目标')

    def solve(self,action,pose):
        self.ensure_valid()
        if action not in ('grasp_bottle','grasp_bag','place_only_home'):raise ValueError('标定放置动作无效')
        recipient=copy.deepcopy(pose)
        station=self.default_mode=='station_reference'
        if station:
            if action!='place_only_home' or pose.get('device_id')!=self.device_id:
                raise ValueError('固定参考仅用于本狗的放置点回零任务')
            pose=STATION_REFERENCE
        modules=math_modules();core=modules['limit_aware_placement']
        planar=modules['offline_planar_calibration'];np=planar.np
        # The active immutable profile is the only source of taught targets.
        # Reusing the legacy selector loaders also read the revoked samples.
        model=copy.deepcopy(self.reference['model'])
        snapshot=self.reference.get('kinematics_snapshot_dir')
        if snapshot is None:
            snapshot=json.loads((ROOT/'runtime/piper-dog-calibration-latest.json').read_text(encoding='utf-8'))['path']
        snapshot=Path(snapshot)
        if not snapshot.is_absolute():snapshot=ROOT/snapshot
        env=planar.frozen_kinematics(snapshot,model)
        from eye_in_hand_toolkit.planning_limits import MIN_PLANNED_J5_DEG, MAX_PLANNED_J5_DEG
        env['LIMITS_MDEG']=[list(pair) for pair in env['LIMITS_MDEG']]
        env['LIMITS_MDEG'][4][0]=max(env['LIMITS_MDEG'][4][0],int(MIN_PLANNED_J5_DEG*1000))
        env['LIMITS_MDEG'][4][1]=min(env['LIMITS_MDEG'][4][1],int(MAX_PLANNED_J5_DEG*1000))
        policy=copy.deepcopy(self.reference.get('placement_policy') or
            json.loads((ROOT/'piper_placement_calibration/placement-policy.json').read_text(encoding='utf-8'))['policy'])
        policy['basket_long_axis_in_robot_deg']=self.reference['basket_long_axis_in_robot_deg']
        selector_height=BAG_RELEASE_HEIGHT_OFFSET_M if action=='grasp_bag' else 0.
        model['nominal_tcp_height_in_arm_base_m']+=selector_height
        ik=lambda transform,seed:env['solve_ik'](transform,seed,{'robot_model':model['arm_kinematic_model']})
        fk=lambda joints:env['model_pose'](joints,model['arm_kinematic_model'])
        base=core.TargetSelector(model,core.Policy(**policy),np.array(env['LIMITS_MDEG'])/1000,ik,fk)
        max_distance=self.max_extrapolation_m
        heading_range=placement_heading_range(model)
        class BoundedSelector(core.TargetSelector):
            flange_rotation=None

            def center_prediction(self,xy,yaw):
                p=np.asarray(xy,float)
                weights,projected,distance=region_weights(self.model,p.tolist(),max_distance)
                projected=np.array(projected)
                target=planar.predict(self.model,projected,yaw,heading_range_rad=heading_range)
                delta=np.array(self.model['planar_fit']['R_arm_map_xy'])@(p-projected)
                transform=np.array(target['T_arm_base_flange'])
                if self.flange_rotation is not None:
                    transform[:3,:3]=self.flange_rotation
                    transform[:3,3]=np.array(target['bottle_tcp_in_arm_base_m'])-self.flange_rotation@np.array(self.model['bottle_tcp_offset_in_flange_m'])
                transform[:2,3]+=delta
                tcp=np.array(target['bottle_tcp_in_arm_base_m']);tcp[:2]+=delta
                target.update(robot_xy_m=p.tolist(),T_arm_base_flange=transform.tolist(),bottle_tcp_in_arm_base_m=tcp.tolist(),
                    barycentric_weights=list(weights),extrapolation_m=distance)
                return target
        selector=BoundedSelector(base.model,base.policy,base.limits,base.ik,base.fk)
        result=selector.plan([pose['x'],pose['y']],pose['yaw_rad']);selected=result['selected']
        orientation_policy='heading_interpolation_with_boundary_hold'
        if selected is None:
            # The four taught wrist orientations also reflect different arm
            # reach positions. Reuse a feasible taught orientation, nearest
            # position first, without changing the actual yaw or basket center.
            orientations=model['orientation_by_robot_heading']
            order=np.argsort(np.linalg.norm(np.array(model['taught_robot_xy_m'])-[pose['x'],pose['y']],axis=1))
            initial=np.array(selector.center_prediction([pose['x'],pose['y']],pose['yaw_rad'])['T_arm_base_flange'])[:3,:3]
            for index in order:
                heading=model['taught_robot_headings_rad'][int(index)]
                orientation_index=int(np.argmin(abs(np.array(orientations['headings_rad'])-heading)))
                rotation=np.array(orientations['flange_rotations'][orientation_index])
                if np.allclose(rotation,initial,atol=1e-10,rtol=0):continue
                selector.flange_rotation=rotation
                result=selector.plan([pose['x'],pose['y']],pose['yaw_rad']);selected=result['selected']
                if selected is not None:
                    orientation_policy='nearest_feasible_taught_orientation'
                    break
        if selected is None:raise ValueError('当前停靠位无法解出满足关节余量的释放目标，未启动机械臂')
        center=selector.center_prediction([pose['x'],pose['y']],pose['yaw_rad'])
        height=release_height_offset(action)
        if height!=selector_height:
            # Raise only world Z after selection, retaining the existing XY,
            # basket inset and wrist orientation rather than selecting a new spot.
            target=copy.deepcopy(selected)
            target['T_arm_base_flange'][2][3]+=height-selector_height
            target['bottle_tcp_in_arm_base_m'][2]+=height-selector_height
            seeds=[selected['joint_deg']]+model['taught_joint_deg']
            solutions=selector._solutions(target,seeds,np.array(selected['joint_deg']),{'ik_attempts':0})
            if not solutions:raise ValueError('抬高后的放瓶目标无法满足现有关节余量，未启动机械臂')
            selected=min(solutions,key=lambda item:item['joint_travel_from_input_deg'])
        bottle_tcp=list(center['bottle_tcp_in_arm_base_m']);bottle_tcp[2]-=selector_height
        payload={'version':1,'profile_id':self.reference['profile_id'],'object_kind':'bag' if action=='grasp_bag' else 'bottle',
            'robot_pose':recipient,'bottle_center_tcp_m':bottle_tcp,
            'release_tcp_m':selected['bottle_tcp_in_arm_base_m'],'release_flange_matrix':selected['T_arm_base_flange'],
            'release_joint_deg':selected['joint_deg'],'height_offset_m':height,'offset_arm_xy_m':selected['offset_arm_xy_m'],
            'arm_calibration_sha256':base.model['arm_calibration_sha256'],'arm_model_source_sha256':base.model['arm_model_source_sha256']}
        from piper_grasp_runner.calibrated_placement import validate_payload
        if station:payload['station_reference']=copy.deepcopy(STATION_REFERENCE)
        if action=='place_only_home':
            from piper_basket_path import basket_path
            payload['basket_entry_exit']=basket_path(payload,self.reference,
                lambda target,seed:ik(np.array(target),np.array(seed)))
        validate_payload(payload,action,self.reference)
        return {'payload':payload,'status':result['status'],'minimum_joint_margin_deg':selected['minimum_joint_margin_deg'],
            'joint_warning':selected['minimum_joint_margin_deg']<base.policy.near_limit_warning_deg,
            'offset_distance_m':selected['offset_distance_m'],'extrapolation_m':center['extrapolation_m'],
            'flange_orientation_policy':orientation_policy,'heading_range_rad':list(heading_range),
            'websocket_integration_enabled':True,'field_accuracy_validated':False,'motion_commands_sent':False}

    async def prepare(self,action,*,arrival_latched=False):
        pose=self.pose();result=await asyncio.to_thread(self.solve,action,pose)
        self.guard(result['payload'],arrival_latched=arrival_latched);return result
