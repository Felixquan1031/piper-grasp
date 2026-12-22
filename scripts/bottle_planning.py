"""Grasp/place planning in the calibrated joint model. No hardware imports.

Generated plans are previews. New bottle profiles and transport routes require
real-device commissioning before an executor may consume them.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
from plan_bottle_approach import Scene

ROOT=Path(__file__).resolve().parents[1]
LOCATIONS=ROOT/'config/place_locations.json'


def calibration_digest():
    return hashlib.sha256((ROOT/'results/eye_in_hand.yaml').read_bytes()).hexdigest()


def save_location(name,point,normal,path=LOCATIONS,source=None):
    if not re.fullmatch(r'[\w\-\u4e00-\u9fff]{1,40}',name):raise ValueError('放置点名称格式无效')
    p=np.asarray(point,float);n=np.asarray(normal,float)
    if p.shape!=(3,) or n.shape!=(3,) or not np.isfinite([*p,*n]).all():raise ValueError('放置点必须为有限三维坐标')
    if not .15<=p[0]<=.65 or abs(p[1])>.35 or not -.03<=p[2]<=.06:raise ValueError('放置点超出当前桌面规划范围')
    if np.linalg.norm(n)<.9 or n[2]/np.linalg.norm(n)<np.cos(np.radians(12)):raise ValueError('放置平面倾斜过大')
    value=json.loads(path.read_text()) if path.exists() else {'schema_version':1,'locations':{}}
    entry={'position_m':p.tolist(),'normal':(n/np.linalg.norm(n)).tolist(),'calibration_sha256':calibration_digest(),
           'source':source or {},'transport_validated':False}
    value['locations'][name]=entry
    from grasp_ipc import write_json
    write_json(path,value)
    return entry


def load_location(name,path=LOCATIONS):
    value=json.loads(path.read_text())['locations'][name]
    if value['calibration_sha256']!=calibration_digest():raise RuntimeError('固定放置点对应的标定已改变，需要重新示教')
    return value


def object_transform(geometry):
    z=np.array(geometry['axis']);z/=np.linalg.norm(z)
    x=np.cross([0.,1.,0.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    out=np.eye(4);out[:3,:3]=np.c_[x,y,z];out[:3,3]=geometry['bottom_center_m'];return out


def place_flange(T_base_flange,T_base_object,location):
    """Preserve the measured flange-to-object transform, not the old grasp Z."""
    T_flange_object=np.linalg.inv(T_base_flange)@T_base_object
    target=T_base_object.copy();normal=np.array(location['normal'],float);normal/=np.linalg.norm(normal)
    old=target[:3,2];rot=Rotation.align_vectors([normal],[old])[0].as_matrix()
    target[:3,:3]=rot@target[:3,:3];target[:3,3]=location['position_m']
    return target@np.linalg.inv(T_flange_object),T_flange_object


def solve_ik(target,start,calibration):
    bounds=np.array(LIMITS_MDEG)/1000
    def fun(q):
        t=model_pose(q,calibration['robot_model'])
        rot=Rotation.from_matrix(target[:3,:3]@t[:3,:3].T).as_rotvec()
        return np.r_[(t[:3,3]-target[:3,3])*1000,rot*100]
    seed=np.clip(start,bounds[:,0]+.001,bounds[:,1]-.001)
    fit=least_squares(fun,seed,bounds=(bounds[:,0],bounds[:,1]),max_nfev=160)
    error=fun(fit.x)
    if np.linalg.norm(error[:3])>.5 or np.linalg.norm(error[3:])/100>np.radians(.5):
        raise RuntimeError('目标姿态不可达或 IK 未收敛')
    return fit.x


def grasp_candidates(geometry,calibration,pitches=(35,25,45),*,align_to_object_axis=False):
    if not geometry['fits_gripper']:return []
    tcp=np.array([0.,.0027,.120]);out=[]
    for center in geometry.get('grip_centers_m',[geometry['grip_center_m']]):
        center=np.array(center);yaw0=np.arctan2(center[1],center[0])
        for pitch in pitches:
            for delta in (0,-15,15):
                yaw=yaw0+np.radians(delta);p=np.radians(pitch)
                z=np.array([np.cos(p)*np.cos(yaw),np.cos(p)*np.sin(yaw),-np.sin(p)])
                if align_to_object_axis:
                    axis=np.asarray(geometry['axis'],float)
                    if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-9:
                        raise ValueError('双指对齐需要有效瓶身轴线')
                    y=np.cross(axis/np.linalg.norm(axis),z)
                    if np.linalg.norm(y)<.1:continue
                    y/=np.linalg.norm(y)
                else:y=np.array([-np.sin(yaw),np.cos(yaw),0.])
                x=np.cross(y,z)
                T=np.eye(4);T[:3,:3]=np.c_[x,y,z];T[:3,3]=center-T[:3,:3]@tcp
                out.append({'T_base_flange':T,'pitch_deg':pitch,'yaw_deg':float(np.degrees(yaw)),
                            'opening_m':geometry['required_opening_m']})
    return out


def collision_scene(geometry,calibration,opening=None,T_base_object=None):
    t=object_transform(geometry) if T_base_object is None else T_base_object
    height=geometry.get('collision_height_m',geometry['height_m'])
    axis=t[:3,2];center=t[:3,3]+axis*height/2
    return Scene(calibration,[*center[:2],geometry['radius_m']+.002],opening=opening or geometry['required_opening_m'],
                 can_center_z=center[2],can_axis=axis,can_height=height+.006,
                 gripper_offset_m=[0,.0027,0])


def check_segment(a,b,geometry,calibration,T_flange_object=None,obstacles=()):
    path=np.linspace(a,b,max(2,int(np.ceil(max(abs(b-a))/.5))+1))
    scene=collision_scene(geometry,calibration)
    for q in path:
        if T_flange_object is not None:
            attached=model_pose(q,calibration['robot_model'])@T_flange_object
            scene=collision_scene(geometry,calibration,2*geometry['radius_m'],attached)
            plane=geometry.get('table',{'normal':[0,0,1],'offset':-.015})
            if attached[:3,3]@np.array(plane['normal'])+plane['offset'] < -.0005:
                raise RuntimeError('搬运中的瓶底穿过支撑桌面')
        check=scene.check(q,allowed_can_contacts=('link7','link8') if T_flange_object is not None else ())
        if check['problems']:raise RuntimeError('路径碰撞：'+','.join(check['problems']))
        # Other observed bottles must remain obstacles throughout transport.
        for obstacle in obstacles:
            other=collision_scene(obstacle,calibration)
            if other.check(q)['problems']:raise RuntimeError('路径接近其他瓶子')
            if T_flange_object is not None:
                center=attached[:3,3]+attached[:3,2]*geometry['height_m']/2
                oc=np.array(obstacle['bottom_center_m'])+np.array(obstacle['axis'])*obstacle['height_m']/2
                if abs(center[2]-oc[2])<(geometry['height_m']+obstacle['height_m'])/2+.01 and np.linalg.norm(center[:2]-oc[:2])<geometry['radius_m']+obstacle['radius_m']+.012:
                    raise RuntimeError('搬运物体接近其他瓶子')
    return path


def plan_pick_place(start,geometry,calibration,location=None,obstacles=(),cancel=lambda:None):
    failures=[];solutions=[];deadline=time.monotonic()+8.
    for candidate in grasp_candidates(geometry,calibration):
        cancel()
        if time.monotonic()>deadline:
            failures.append('候选规划已到 8 秒预算，保留拒绝原因，未自动执行');break
        try:
            grasp=candidate['T_base_flange'];pre=grasp.copy();pre[:3,3]-=.06*pre[:3,2]
            qpre=solve_ik(pre,start,calibration);qgrasp=solve_ik(grasp,qpre,calibration)
            # Reject infeasible endpoints before evaluating a long connector.
            for q in (qpre,qgrasp):
                check=collision_scene(geometry,calibration).check(q)
                if check['problems']:raise RuntimeError('候选姿态碰撞：'+','.join(check['problems']))
            first=check_segment(np.asarray(start),qpre,geometry,calibration,obstacles=obstacles)
            second=check_segment(qpre,qgrasp,geometry,calibration,obstacles=obstacles)
            stages=[{'name':'pregrasp','joints_deg':first.tolist()},{'name':'approach','joints_deg':second.tolist()},
                    {'name':'close_until_contact','actual_opening_m':candidate['opening_m'],'requires_contact_feedback':True}]
            lift=grasp.copy();lift[2,3]+=.05;qlift=solve_ik(lift,qgrasp,calibration)
            obj=object_transform(geometry);attachment=np.linalg.inv(grasp)@obj
            stages.append({'name':'lift','joints_deg':check_segment(qgrasp,qlift,geometry,calibration,attachment,obstacles).tolist()})
            if location:
                placed,attachment=place_flange(grasp,obj,location);hover=placed.copy();hover[:3,3]+=.05*np.array(location['normal'])
                qhover=solve_ik(hover,qlift,calibration);qplace=solve_ik(placed,qhover,calibration)
                placed_geometry={**geometry,'bottom_center_m':location['position_m'],'axis':location['normal']}
                stages.extend([{'name':'transfer','joints_deg':check_segment(qlift,qhover,geometry,calibration,attachment,obstacles).tolist()},
                               {'name':'place','joints_deg':check_segment(qhover,qplace,geometry,calibration,attachment,obstacles).tolist()},
                               {'name':'release','requires_support_and_stationary':True},
                               {'name':'retreat','requires_release_verified':True,'joints_deg':check_segment(qplace,qhover,placed_geometry,calibration,obstacles=obstacles).tolist()}])
            cost=float(np.sum(abs(qpre-start))+np.sum(abs(qgrasp-qpre)))
            bounds=np.array(json.loads((ROOT/'assets/grasp/profile.json').read_text())['joint_bounds_deg'])
            joint_rows=np.array([q for stage in stages for q in stage.get('joints_deg',[])])
            outside=bool(np.any(joint_rows<bounds[:,0]) or np.any(joint_rows>bounds[:,1]))
            solutions.append({'joint_travel_cost':cost,'pitch_deg':candidate['pitch_deg'],'yaw_deg':candidate['yaw_deg'],
                              'outside_validated_joint_region':outside,'stages':stages})
            # Return the first fully checked feasible candidate. Do not spend
            # another several seconds scoring unused grasp alternatives.
            break
        except RuntimeError as e:failures.append(str(e))
    solutions.sort(key=lambda x:x['joint_travel_cost'])
    return {'status':'preview_feasible' if solutions else 'no_safe_preview','executable':False,
            'reason':'新瓶型/搬运路径尚未实机验收；本结果不会发送运动或松爪指令',
            'best':solutions[0] if solutions else None,'candidate_count':len(solutions),'rejections':failures,
            'place_configured':location is not None,'calibration_sha256':calibration_digest(),
            'collision_scope':'机器人网格、相机包络、桌面及检测到的瓶子；未包含不可见或未分割障碍物'}
