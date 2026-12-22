"""Bounded upward viewing adjustment near today's zero pose, not a grasp path."""
from piper_gripper.channel import telemetry
import time
import uuid
import contextlib
import json

import fcl
import numpy as np
import trimesh

from grasp_engine import Engine,check_calibration
from grasp_ipc import ROOT,write_json
from bottle_perception import cloud_from_frame,fit_table
from plan_bottle_approach import Scene
from eye_in_hand_toolkit.jog_control import check_targets
from eye_in_hand_toolkit.joint_model import model_pose
import guarded_can_approach as guard


OTHER=np.array([0,1,2,3,5])


from piper_gripper.resume import check_empty_closed_gripper


def execution_waypoints(path):
    path=np.asarray(path,float)
    amount=path[0,4]-path[-1,4]
    steps=round(amount/.4)
    if not 1<=steps<=5 or abs(amount-steps*.4)>1e-6:
        raise ValueError('观察运动使用已实测响应的 0.4° 小步，总量需为 0.4/0.8/1.2/1.6/2.0°')
    if np.max(abs(path[:,OTHER]-path[0,OTHER]))>1e-8:
        raise ValueError('观察运动只能改变 J5')
    return np.linspace(path[0],path[-1],steps+1)


def check_view_region(q):
    q=np.asarray(q,float)
    if q.shape!=(6,) or not np.isfinite(q).all():raise RuntimeError('观察位角度无效')
    check_targets(np.rint(q*1000).astype(int).tolist())
    if max(abs(q[OTHER]))>.25 or not -40.1<=q[4]<=.1:
        raise RuntimeError('抬头准备仅适用于其余五轴在零位附近、J5 在 0 到 -40° 的区域')


def plan_view_tilt(frame,amount=1.):
    """Only J5 decreases; one call <=2 degrees, <=0.2 degrees per waypoint."""
    if isinstance(amount,bool) or not np.isfinite(amount) or not 0<amount<=2:
        raise ValueError('抬头一次只允许 0–2°')
    q=np.asarray(frame['joint_deg'],float);check_view_region(q)
    target=q.copy();target[4]-=amount
    if target[4]<-40:raise RuntimeError('已达到本次观察位调整边界')
    path=np.linspace(q,target,int(np.ceil(amount/.2))+1)
    if 'depth_consensus_m' not in frame:raise RuntimeError('观察位调整需要五帧一致的深度证据')
    measured={**frame,'depth':frame['depth_consensus_m']}
    cloud,uv=cloud_from_frame(measured,guard.camera(q));table=fit_table(cloud)
    # The lower image includes the robot fingers. Use the visible upper scene
    # plus the full robot/table model; unseen areas require the on-site clear
    # workspace check, never infer that missing depth means free space.
    selected=(uv[:,1]<350)&(cloud@np.array(table['normal'])+table['offset']>.025)
    points=cloud[selected]
    if len(points)<30:raise RuntimeError('可见物体深度不足，无法检查抬头路径')
    centers=(np.unique(np.floor(points/.010).astype(int),axis=0)+.5)*.010
    cube=trimesh.creation.box(extents=[.020,.020,.020])
    vertices=(cube.vertices[None,:,:]+centers[:,None,:]).reshape(-1,3)
    faces=(cube.faces[None,:,:]+np.arange(len(centers))[:,None,None]*len(cube.vertices)).reshape(-1,3)
    model=fcl.BVHModel();model.beginModel(len(vertices),len(faces));model.addSubModel(vertices,faces);model.endModel()
    obstacle=fcl.CollisionObject(model,fcl.Transform())
    scene=Scene(guard.CAL,[10.,10.,.01],opening=.079,gripper_offset_m=[0,.0027,0])
    rows=[];previous=None
    for angles in path:
        check_view_region(angles);problems=scene.check(angles)['problems']
        if problems:raise RuntimeError('抬头路径模型碰撞：'+str(problems))
        transforms=scene.transforms(angles);clearance=10.
        closest=None
        for name,mesh in scene.meshes.items():
            tf=transforms[name];body=fcl.CollisionObject(mesh,fcl.Transform(tf[:3,:3],tf[:3,3]))
            distance=fcl.distance(body,obstacle)
            if distance<clearance:clearance=distance;closest=name
        tc=guard.camera(angles);cam=fcl.CollisionObject(fcl.Sphere(.065),fcl.Transform(tc[:3,3]))
        camera_clearance=fcl.distance(cam,obstacle)
        if min(clearance,camera_clearance)<.020:
            raise RuntimeError(f'抬头路径与可见物体间隙不足 20 mm：{closest} {clearance*1000:.1f} mm，相机 {camera_clearance*1000:.1f} mm')
        end=model_pose(angles,guard.CAL['robot_model']);tip=end[:3,3]+end[:3,:3]@np.array([0,.0027,.12])
        if previous is not None and (tip[2]<previous[0] or tc[2,2]<previous[1]):
            raise RuntimeError('候选方向未同时抬高指尖和相机视线')
        previous=(tip[2],tc[2,2])
        rows.append({'joint_deg':angles.tolist(),'tip_z_m':float(tip[2]),'camera_z_m':float(tc[2,3]),
                     'arm_clearance_m':float(clearance),'camera_clearance_m':float(camera_clearance)})
    return {'kind':'upward_view_only','path_deg':path.tolist(),'amount_deg':amount,'checks':rows,
            'table':table,'scene_voxels':len(centers),'gripper_commands':False,
            'depth_policy':'at least 4 of 5 stationary frames agree within 3 mm; invalid samples remain unknown',
            'collision_scope':'机器人、自身、桌面、相机及上部画面可见物体；未观察区域需现场清理确认'}


class ObservationTilt(Engine):
    @contextlib.contextmanager
    def connection(self):
        from piper_tx_audit import audit_transmit
        with super().connection():
            def record(item):
                with (self.run/'can_transmit.jsonl').open('a') as stream:
                    stream.write(json.dumps(item)+'\n')
            with audit_transmit(self.robot, record):
                yield

    def check_pose(self,q):
        check_view_region(q)
        if hasattr(self,'start_q'):
            if max(abs(np.asarray(q)[OTHER]-self.start_q[OTHER]))>.2:
                raise RuntimeError('非 J5 关节离开本次保持姿态')
            if not self.end_j5-.25<=q[4]<=self.start_q[4]+.25:
                raise RuntimeError('反馈离开本次抬头小步范围')

    def execute(self,amount=.4,single_segment_probe=False):
        if amount != .4:
            raise ValueError('每次观测和验证只执行一个 0.4° 小步；下一步需以新反馈为起点')
        check_calibration()
        self.run=ROOT/'results/desktop_grasp'/('view_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        self.run.mkdir(parents=True)
        with self.connection():
            try:
                before,q=self.capture();grip=telemetry(self)
                check_empty_closed_gripper(grip)
                np.savez_compressed(self.run/'before.npz',**before)
                plan=plan_view_tilt(before,amount);self.start_q=q.copy();self.end_j5=q[4]-amount
                plan['single_segment_probe']=single_segment_probe
                write_json(self.run/'plan.json',plan)
                self.cancel_check()
                if time.time()-float(before['timestamp_s'])>8:raise RuntimeError('路径检查耗时过长，重新观测后再调整')
                self.event('preparing_view',f'J5 低速抬头 {amount:.1f}°，保持其余关节与夹爪')
                path=execution_waypoints(plan['path_deg'])
                # Every intermediate 0.2° pose was checked above. This explicit
                # diagnostic sends the 0.4° endpoint once, still subject to
                # Engine.move's independent 0.45° command/feedback bound.
                if single_segment_probe:path=path[[0,-1]]
                self.move(path,holding=grip['opening_mm'])
                after,actual=self.capture();np.savez_compressed(self.run/'after.npz',**after)
                if abs(actual[4]-self.end_j5)>.2:raise RuntimeError('J5 实际反馈未到达本次目标')
                from view_motion_check import check_view_motion
                visual=check_view_motion(before,after,actual)
                if visual['median_error_mm']>2.5 or visual['p90_error_mm']>8:
                    raise RuntimeError('抬头后的视觉变化与模型预测不一致：'+str(visual))
                result={'status':'view_step_verified','initial_deg':q.tolist(),'final_deg':actual.tolist(),
                        'vision':visual,'gripper_commanded':False,'run':str(self.run)}
                write_json(self.run/'result.json',result)
                self.event('view_ready','抬头小步已验证，重新检查整瓶是否进入画面',result=result)
                return result
            except Exception as e:
                self.hold_after_stop();write_json(self.run/'STOP.json',{'time':time.time(),'reason':str(e)})
                raise
