"""One bounded joint round trip, with CAN, encoder, image and collision evidence."""
from piper_gripper.channel import telemetry
import time
import uuid
import json
from pathlib import Path
import numpy as np
import fcl
import trimesh

from observation_tilt import ObservationTilt, check_view_region, check_empty_closed_gripper
from grasp_engine import check_calibration, stationary_image_check
from grasp_ipc import ROOT, write_json
from eye_in_hand_toolkit.jog_control import check_targets
from bottle_perception import cloud_from_frame, fit_table
from plan_bottle_approach import Scene
from view_motion_check import check_view_motion
import guarded_can_approach as guard


def probe_target(q, joint, degrees=.4):
    if isinstance(joint, bool) or not isinstance(joint,int) or joint not in (1, 2, 3, 4, 6):
        raise ValueError('单关节测试仅接受 J1、J2、J3、J4、J6')
    if isinstance(degrees,bool) or not isinstance(degrees,(int,float)) or not np.isfinite(degrees) or not .4<=degrees<=5:
        raise ValueError('单关节测试总幅度必须在 0.4–5° 内')
    check_view_region(q)
    target=np.asarray(q, float).copy()
    target[joint-1] += -degrees if joint == 3 else degrees
    check_targets(np.rint(target*1000).astype(int).tolist())
    return target


def check_corridor(q, initial, target, joint):
    q=np.asarray(q, float);initial=np.asarray(initial);target=np.asarray(target)
    check_targets(np.rint(q*1000).astype(int).tolist())
    other=np.arange(6)!=joint-1
    if np.max(abs(q[other]-initial[other]))>.2:
        raise RuntimeError('非测试关节离开保持范围')
    lo=min(initial[joint-1],target[joint-1])-.2
    hi=max(initial[joint-1],target[joint-1])+.2
    if not lo<=q[joint-1]<=hi:
        raise RuntimeError('测试关节离开本次往返范围')


def plan_probe(frame, target, *, j1_sweep=False, observation_reposition=False, gripper_openings_m=None,
               cancel=lambda:None,progress=None):
    cancel();started=time.monotonic()
    q=np.asarray(frame['joint_deg'],float)
    limit=40.21 if observation_reposition else (30.21 if j1_sweep else 5.2)
    if np.max(abs(target-q))>limit:
        raise RuntimeError(f'测试总行程超过 {limit:g}°')
    if j1_sweep and (np.max(abs(target[1:]-q[1:]))>1e-8 or not 0<target[0]-q[0]<=30.01):
        raise RuntimeError('30° 测试仅允许 J1 正向，其他五轴保持')
    if observation_reposition:
        changed=np.flatnonzero(abs(target-q)>1e-8)
        home=(len(changed)==1 and changed[0]==0 and .2<q[0]<=30.2 and abs(target[0])<1e-8)
        tilt=(len(changed)==1 and changed[0]==4 and -40<=target[4]<q[4]<=.1 and abs(q[0])<=.25)
        if not (home or tilt) or np.max(abs(q[[1,2,3,5]]))>.25:
            raise RuntimeError('观察位准备只允许 J1 返回 0° 或 J5 向上观察')
    if np.count_nonzero(abs(target-q)>1e-8)!=1:
        raise RuntimeError('测试路径必须只改变一个关节')
    if 'depth_consensus_m' not in frame:
        raise RuntimeError('测试需要五帧深度一致性数据')
    cloud,uv=cloud_from_frame({**frame,'depth':frame['depth_consensus_m']},guard.camera(q))
    table=fit_table(cloud)
    height=cloud@np.array(table['normal'])+table['offset']
    # Upper scene excludes the visible fingers. Also include the measured
    # lower-right tabletop object, outside the robot's central image region.
    selected=((uv[:,1]<350)&(height>.025))|((uv[:,0]>600)&(cloud[:,0]>.19)&(height>.01))
    points=cloud[selected]
    if len(points)<30:raise RuntimeError('可见障碍物深度不足')
    centers=(np.unique(np.floor(points/.010).astype(int),axis=0)+.5)*.010
    cube=trimesh.creation.box(extents=[.020]*3)
    vertices=(cube.vertices[None]+centers[:,None]).reshape(-1,3)
    faces=(cube.faces[None]+np.arange(len(centers))[:,None,None]*len(cube.vertices)).reshape(-1,3)
    mesh=fcl.BVHModel();mesh.beginModel(len(vertices),len(faces));mesh.addSubModel(vertices,faces);mesh.endModel()
    obstacles=fcl.CollisionObject(mesh,fcl.Transform())
    openings=np.asarray([.079] if gripper_openings_m is None else gripper_openings_m,float)
    if openings.ndim!=1 or not 1<=len(openings)<=32 or not np.isfinite(openings).all() or np.any((openings<0)|(openings>.079)):
        raise ValueError('观察路径夹爪模型开口无效')
    scenes=[Scene(guard.CAL,[10.,10.,.01],opening=float(opening),gripper_offset_m=[0,.0027,0]) for opening in openings]
    path=np.linspace(q,target,max(2,int(np.ceil(np.max(abs(target-q))/(.25 if (j1_sweep or observation_reposition) else .1)))+1))
    checks=[]
    total=len(path)*len(openings)
    if progress:progress(0,total,time.monotonic()-started)
    for angles in path:
        cancel()
        # At one joint pose only link7/link8 change with opening. Cache the
        # unchanged bodies and camera, retaining every finger/self/table check.
        distances={}
        c=guard.camera(angles)
        cam=fcl.CollisionObject(fcl.Sphere(.065),fcl.Transform(c[:3,3]))
        camera_clearance=fcl.distance(cam,obstacles)
        for opening,scene in zip(openings,scenes):
            cancel()
            problems=scene.check(angles)['problems']
            if problems:raise RuntimeError('单关节路径碰撞：'+str(problems))
            tf=scene.transforms(angles);clearance=10.
            for name,body in scene.meshes.items():
                cancel()
                if name in ('link7','link8') or name not in distances:
                    t=tf[name]
                    obj=fcl.CollisionObject(body,fcl.Transform(t[:3,:3],t[:3,3]))
                    distance=fcl.distance(obj,obstacles)
                    if name not in ('link7','link8'):distances[name]=distance
                else:distance=distances[name]
                clearance=min(clearance,distance)
            if min(clearance,camera_clearance)<.020:
                raise RuntimeError('单关节路径与可见物体间隙不足 20 mm')
            checks.append({'joint_deg':angles.tolist(),'physical_opening_m':float(opening),'arm_clearance_m':float(clearance),
                           'camera_clearance_m':float(camera_clearance)})
            if progress:progress(len(checks),total,time.monotonic()-started)
    return {'path_deg':path.tolist(),'checks':checks,'table':table,
            'scene_voxels':len(centers),'gripper_commands':False,'checked_openings_m':openings.tolist()}


class JointResponseProbe(ObservationTilt):
    def check_pose(self,q):
        if hasattr(self,'initial'):
            check_corridor(q,self.initial,self.target,self.joint)
        else:check_view_region(q)

    def move_to(self,target,holding):
        """Reuse fresh feedback at each bounded waypoint, no repeated captures."""
        for _ in range(30):
            q=np.array(self.state(holding=holding)['joints_mdeg'])/1000
            error=target[self.joint-1]-q[self.joint-1]
            if abs(error)<.18:return
            next_q=q.copy();next_q[self.joint-1]+=np.clip(error,-.4,.4)
            self.move(np.array([q,next_q]),holding=holding)
        raise RuntimeError('单关节测试未能在限定步数内到达目标')

    def execute(self,joint,degrees=5.):
        # Validate selector before opening hardware.
        probe_target(np.zeros(6),joint,degrees)
        check_calibration()
        self.joint=joint
        self.run=ROOT/'results/desktop_grasp'/('joint_probe_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        self.run.mkdir(parents=True)
        with self.connection():
            try:
                before,q=self.capture();grip=telemetry(self);check_empty_closed_gripper(grip)
                self.initial=q.copy();self.target=probe_target(q,joint,degrees)
                np.savez_compressed(self.run/'before.npz',**before)
                rows=[]
                for phase in ('outbound','return'):
                    target=self.target.copy() if phase=='outbound' else q.copy()
                    if phase=='return':
                        target[joint-1]=self.initial[joint-1]
                    plan=plan_probe(before,target);write_json(self.run/(phase+'_plan.json'),plan)
                    if time.time()-float(before['timestamp_s'])>8:raise RuntimeError('测试图像过期')
                    self.event('joint_testing',f'J{joint} 单关节测试：'+(f'转动 {degrees:.1f}°' if phase=='outbound' else '返回测试起点'))
                    self.move_to(target,holding=grip['opening_mm'])
                    after,actual=self.capture();np.savez_compressed(self.run/(phase+'.npz'),**after)
                    delta=float(actual[joint-1]-q[joint-1])
                    if abs(delta)<.2 or np.sign(delta)!=np.sign(target[joint-1]-q[joint-1]):
                        raise RuntimeError('测试关节反馈没有出现足够的正确方向运动')
                    # A 0.4° J6 roll predicts subpixel motion at this view.
                    # Its 0.5px minimum is diagnostic only; retain all RGB-D
                    # error and flow/residual checks, never use it for grasping.
                    visual=check_view_motion(before,after,actual,minimum_flow_px=.5 if joint==6 and degrees<1 else 1.,wide_motion=degrees>=1)
                    rows.append({'phase':phase,'command_deg':target.tolist(),'actual_deg':actual.tolist(),
                                 'delta_deg':delta,'vision':visual})
                    write_json(self.run/'progress.json',rows)
                    before,q=after,actual
                if np.max(abs(q-self.initial))>.2:raise RuntimeError('未回到测试前角度的 0.2° 以内')
                result={'status':'joint_round_trip_verified','joint':joint,'amplitude_deg':degrees,'initial_deg':self.initial.tolist(),
                        'final_deg':q.tolist(),'steps':rows,'gripper_commanded':False,'run':str(self.run)}
                write_json(self.run/'result.json',result)
                self.event('joint_verified',f'J{joint} 往返测试通过，编码器与图像均已核验',result=result)
                return result
            except Exception as e:
                self.hold_after_stop();write_json(self.run/'STOP.json',{'time':time.time(),'reason':str(e)})
                raise

    def return_from_record(self, source):
        """Resume only a recorded outbound test after independent image review."""
        source=Path(source).resolve()
        if source.parent != (ROOT/'results/desktop_grasp').resolve() or not source.name.startswith('joint_probe_'):
            raise ValueError('仅接受本程序保存的单关节测试记录')
        if (source/'result.json').exists() or (source/'return.npz').exists():
            raise ValueError('该记录已经返回或完成')
        with np.load(source/'before.npz') as z:original={k:z[k].copy() for k in z.files}
        with np.load(source/'outbound.npz') as z:outbound={k:z[k].copy() for k in z.files}
        if not 0<time.time()-float(outbound['timestamp_s'])<600:
            raise RuntimeError('返回依据已超过十分钟')
        plan=json.loads((source/'outbound_plan.json').read_text())
        self.initial=np.array(original['joint_deg']);self.target=np.array(plan['path_deg'][-1])
        changed=np.flatnonzero(abs(self.target-self.initial)>.01)
        if len(changed)!=1:raise RuntimeError('记录不是单关节测试')
        self.joint=int(changed[0])+1
        degrees=float(abs(self.target[self.joint-1]-self.initial[self.joint-1]))
        probe_target(self.initial,self.joint,degrees)
        visual=check_view_motion(original,outbound,outbound['joint_deg'],wide_motion=True)
        self.run=source
        write_json(source/'outbound_review.json',visual)
        check_calibration()
        with self.connection():
            try:
                before,q=self.capture();grip=telemetry(self);check_empty_closed_gripper(grip)
                if max(abs(q-outbound['joint_deg']))>.15:raise RuntimeError('当前位置已离开记录终点')
                stationary_image_check(outbound['color'],before['color'])
                target=q.copy();target[self.joint-1]=self.initial[self.joint-1]
                plan=plan_probe(before,target);write_json(source/'return_plan.json',plan)
                if time.time()-float(before['timestamp_s'])>8:raise RuntimeError('返回图像过期')
                self.event('joint_testing',f'J{self.joint} 画面复核通过，沿已检查路线返回测试起点')
                self.move_to(target,grip['opening_mm'])
                after,actual=self.capture();np.savez_compressed(source/'return.npz',**after)
                returned=check_view_motion(before,after,actual,wide_motion=True)
                if max(abs(actual-self.initial))>.2:raise RuntimeError('未返回测试起点 0.2° 以内')
                result={'status':'joint_round_trip_verified','joint':self.joint,'amplitude_deg':degrees,
                        'initial_deg':self.initial.tolist(),'final_deg':actual.tolist(),
                        'steps':[{'phase':'outbound','actual_deg':outbound['joint_deg'].tolist(),'vision':visual},
                                 {'phase':'return','actual_deg':actual.tolist(),'vision':returned}],
                        'resumed_after_visual_review':True,'gripper_commanded':False,'run':str(source)}
                write_json(source/'result.json',result)
                self.event('joint_verified',f'J{self.joint} 5° 往返测试已完成',result=result)
                return result
            except Exception as e:
                self.hold_after_stop();write_json(source/'return_STOP.json',{'time':time.time(),'reason':str(e)})
                raise
