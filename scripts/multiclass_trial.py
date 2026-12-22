"""First commissioning step: one checked non-contact 5 mm move, no gripper commands."""
from piper_gripper.channel import telemetry
import time
from pathlib import Path

import fcl
import cv2
import numpy as np

from grasp_engine import Engine,check_calibration,check_profile,stationary_image_check
from eye_in_hand_toolkit.jog_control import check_targets
from grasp_ipc import write_json
from bottle_planning import calibration_digest
from multiclass_grasp import masked_cloud,noncontact_plan
from plan_bottle_approach import Scene
import guarded_can_approach as guard


class ObservationCapture(Engine):
    """Read-only capture outside the previous can's narrow operating profile."""
    def check_pose(self,q):check_targets(np.rint(np.asarray(q)*1000).astype(int).tolist())


def validate_trial(current,ident,now=None):
    now=time.time() if now is None else now
    if not current or current['report']['observation_id']!=ident:raise RuntimeError('本次三类识别编号无效')
    r=current['report']
    if r['offline']:raise RuntimeError('历史回放不得驱动机械臂')
    if current['used']:raise RuntimeError('本次试验已用过，重新识别后才能继续')
    if not current['accepted']:raise RuntimeError('先核对并标记类别与抓取部位正确')
    if not 0<=now-r['time']<45 or not 0<=now-r['frame_timestamp_s']<60:raise RuntimeError('观测已过期，请重新识别')
    if r['calibration_sha256']!=calibration_digest():raise RuntimeError('标定已变化，需要重新识别')
    if r['candidate'] is None or r['plan'] is None or r['reasons']:raise RuntimeError('当前部位/路径检查未通过，不能移动')


def check_trial_collision(path,frame,objects,masks,cal=guard.CAL):
    """Robot/self/table/camera and conservative boxes of visible detected objects."""
    scene=Scene(cal,[10.,10.,.01],opening=.079,gripper_offset_m=[0,.0027,0])
    T=guard.camera(frame['joint_deg']);obstacles=[]
    for obj in objects:
        points,_,fraction=masked_cloud(frame,masks[obj['mask_key']],T)
        if len(points)<30 or fraction<.5:raise RuntimeError('可见物体的深度不完整，尚不能检查接近路径')
        lo,hi=np.percentile(points,[1,99],axis=0);size=np.maximum(hi-lo,.008)+.016
        obstacles.append(fcl.CollisionObject(fcl.Box(*size),fcl.Transform((hi+lo)/2)))
    for q in path:
        check_profile(q)
        result=scene.check(q)
        if result['problems']:raise RuntimeError('非接触试验碰撞检查失败：'+str(result['problems']))
        transforms=scene.transforms(q)
        for name,mesh in scene.meshes.items():
            robot=fcl.CollisionObject(mesh,fcl.Transform(transforms[name][:3,:3],transforms[name][:3,3]))
            if any(fcl.distance(robot,obstacle)<.01 for obstacle in obstacles):
                raise RuntimeError('非接触试验与物体净空不足 10 mm：'+name)
        tc=guard.camera(q)
        camera=fcl.CollisionObject(fcl.Sphere(.065),fcl.Transform(tc[:3,3]))
        if any(fcl.distance(camera,obstacle)<.01 for obstacle in obstacles):raise RuntimeError('相机包络与物体净空不足')


def check_target_unchanged(reference,fresh,mask):
    """A stationary background alone must not authorize approaching a moved target."""
    mask=np.asarray(mask,bool)
    if mask.shape!=reference['depth'].shape or mask.shape!=fresh['depth'].shape:
        raise RuntimeError('目标掩膜与新图像不匹配')
    a,b=reference['depth'],fresh['depth']
    valid=mask&np.isfinite(a)&np.isfinite(b)&(a>.05)&(b>.05)&(a<1.2)&(b<1.2)
    if valid.sum()<12 or valid.sum()/max(1,mask.sum())<.65:
        raise RuntimeError('目标的新深度不足，请重新识别')
    difference=abs(a[valid]-b[valid])*1000
    if np.median(difference)>3 or np.percentile(difference,90)>8:
        raise RuntimeError('识别后目标深度变化，请重新识别')
    before=cv2.cvtColor(reference['color'],cv2.COLOR_BGR2GRAY)
    after=cv2.cvtColor(fresh['color'],cv2.COLOR_BGR2GRAY)
    points=cv2.goodFeaturesToTrack(before,100,.01,3,mask=mask.astype(np.uint8)*255)
    if points is None or len(points)<8:raise RuntimeError('目标自身纹理不足，尚不能核实其保持不动')
    moved,ok,_=cv2.calcOpticalFlowPyrLK(before,after,points,None)
    if moved is None:raise RuntimeError('无法跟踪目标自身特征')
    back,reverse,_=cv2.calcOpticalFlowPyrLK(after,before,moved,None)
    if back is None:raise RuntimeError('目标特征反向检查失败')
    good=ok.ravel().astype(bool)&reverse.ravel().astype(bool)&(np.linalg.norm(back-points,axis=2).ravel()<.5)
    if good.sum()<8:raise RuntimeError('目标自身可靠特征不足，请重新识别')
    flow=np.linalg.norm(moved[good]-points[good],axis=2).ravel()
    if np.median(flow)>1 or np.percentile(flow,90)>2.5:
        raise RuntimeError('识别后目标位置变化，请重新识别')
    return {'points':int(good.sum()),'median_flow_px':float(np.median(flow)),
            'p90_depth_change_mm':float(np.percentile(difference,90))}


class NoncontactTrial(Engine):
    def run_trial(self,current,ident):
        validate_trial(current,ident);check_calibration()
        r=current['report'];self.run=Path(r['run']);current['used']=True
        with self.connection():
            try:
                before,q=self.capture()
                if np.max(abs(q-current['frame']['joint_deg']))>.25:raise RuntimeError('识别后机械臂姿态变化，请重新识别')
                stationary_image_check(current['frame']['color'],before['color'])
                selected=next(o for o in r['objects'] if o['id']==r['selection'])
                key=r['candidate'].get('mask_key',selected['mask_key'])
                fresh_evidence=check_target_unchanged(current['frame'],before,current['masks'][key])
                gripper=telemetry(self)
                from piper_gripper.can import check_trial
                check_trial(gripper)
                plan=noncontact_plan(q,r['candidate'],None,r['table'])
                path=np.array(plan['path_deg'])
                check_trial_collision(path,before,r['objects'],current['masks'])
                if not 0<=time.time()-r['time']<45 or not 0<=time.time()-r['frame_timestamp_s']<60:
                    raise RuntimeError('路径检查期间观测已过期，请重新识别')
                self.cancel_check()
                write_json(self.run/'noncontact_plan.json',plan)
                self.event('trial','非接触验证：最多移动 5 mm，保持当前夹爪开口')
                self.move(path,open_required=True)
                after,qa=self.capture()
                visual=guard.vision_check(before,after,qa,[0,0,848,530])
                if visual['median_error_mm']>2.5 or visual['p90_error_mm']>8:raise RuntimeError('非接触试验视觉变化与运动预测不一致')
                result={'status':'noncontact_step_verified','final_joint_deg':qa.tolist(),'vision':visual,
                        'requested_translation_mm':plan['distance_m']*1000,'fresh_target_check':fresh_evidence,
                        'gripper_commanded':False,'requires_new_observation':True,
                        'collision_scope':'已检测物体包络、机器人自身、桌面和相机；现场需核对未识别障碍物'}
                write_json(self.run/'noncontact_result.json',result)
                self.event('trial_complete','本次非接触小步通过；重新识别后检查下一步',result=result)
                return result
            except Exception as e:
                self.hold_after_stop()
                write_json(self.run/'trial_STOP.json',{'time':time.time(),'reason':str(e)})
                raise
