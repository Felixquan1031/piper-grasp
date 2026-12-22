"""Explicitly requested J1 +30 degree test; no grasp or automatic return."""
from piper_gripper.channel import telemetry
import json
import time
import uuid
import cv2
import numpy as np
from observation_tilt import ObservationTilt,check_view_region,check_empty_closed_gripper
from joint_response_probe import plan_probe,check_corridor
from grasp_engine import check_calibration,joint_window_stable,stationary_image_check
from grasp_ipc import ROOT,write_json
from eye_in_hand_toolkit.jog_control import check_targets


def sweep_target(q):
    check_view_region(q)
    target=np.asarray(q,float).copy();target[0]+=30.
    check_targets(np.rint(target*1000).astype(int).tolist())
    return target


class J1Sweep(ObservationTilt):
    joint=1
    run_prefix='j1_30deg'

    def check_start(self,q):check_view_region(q)
    def make_target(self,q):return sweep_target(q)
    def make_plan(self,frame):return plan_probe(frame,self.target,j1_sweep=True)

    def check_pose(self,q):
        if hasattr(self,'initial'):check_corridor(q,self.initial,self.target,self.joint)
        else:self.check_start(q)

    def execute(self):
        check_calibration()
        self.run=ROOT/'results/desktop_grasp'/(self.run_prefix+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
        self.run.mkdir(parents=True)
        with self.connection():
            try:
                before,q=self.capture();grip=telemetry(self);check_empty_closed_gripper(grip)
                self.initial=q.copy();self.target=self.make_target(q)
                np.savez_compressed(self.run/'before.npz',**before)
                plan=self.make_plan(before);write_json(self.run/'plan.json',plan)
                # Re-observe after the full sweep calculation. The arm and
                # scene must still match the evidence used for collision checks.
                fresh,current=self.capture()
                if max(abs(current-q))>.1:raise RuntimeError('路径检查后机械臂已移动')
                stationary_image_check(before['color'],fresh['color'])
                if time.time()-float(fresh['timestamp_s'])>1:raise RuntimeError('最新图像过期')
                self.state(holding=grip['opening_mm']);self.cancel_check()
                target=np.rint(self.target*1000).astype(int).tolist()
                self.event('joint_testing',f'J{self.joint} 移动到 {self.target[self.joint-1]:.3f}°，速度参数 5%，其余关节和夹爪保持',target_mdeg=target)
                self.robot.MotionCtrl_2(1,1,5,0)
                self.robot.JointCtrl(*target);self.touched_arm=True
                started=time.monotonic();stable=[];samples=[];last_image=0.
                while time.monotonic()-started<25:
                    s=self.state(holding=grip['opening_mm']);now=time.monotonic()
                    sample={'elapsed_s':now-started,'joint_deg':(np.array(s['joints_mdeg'])/1000).tolist()}
                    samples.append(sample)
                    with (self.run/'feedback.jsonl').open('a') as stream:stream.write(json.dumps(sample)+'\n')
                    if now-last_image>.5:
                        f=self.camera_source.frame();cv2.imwrite(str(self.run/f'frame_{len(samples):04d}.jpg'),f['color']);last_image=now
                    stable=(stable+[s['joints_mdeg']])[-10:]
                    if len(stable)==10 and joint_window_stable(stable,target):break
                    if now-started>3 and max(abs(x['joint_deg'][self.joint-1]-q[self.joint-1]) for x in samples)<.2:
                        raise RuntimeError('指令发送后未出现实际运动')
                    self.wait(.05)
                else:raise RuntimeError('关节到位等待超时')
                after,actual=self.capture();np.savez_compressed(self.run/'after.npz',**after)
                cv2.imwrite(str(self.run/'after.png'),after['color'])
                if abs(actual[self.joint-1]-self.target[self.joint-1])>.2:raise RuntimeError('关节未到达目标')
                result={'status':self.run_prefix+'_reached','joint':self.joint,'initial_deg':q.tolist(),'target_deg':self.target.tolist(),
                        'final_deg':actual.tolist(),'measured_delta_deg':float(actual[self.joint-1]-q[self.joint-1]),
                        'motion_elapsed_s':samples[-1]['elapsed_s'],'feedback_samples':len(samples),
                        'speed_parameter_percent':5,'gripper_commanded':False,'auto_return':False,
                        'run':str(self.run),'verification_scope':'关节反馈到位；运动图像已保存，未声明抓取或定位精度通过'}
                write_json(self.run/'result.json',result)
                self.event('joint_verified',f'J{self.joint} 实际转动 {actual[self.joint-1]-q[self.joint-1]:.3f}°，已到位保持',result=result)
                return result
            except Exception as e:
                self.hold_after_stop();write_json(self.run/'STOP.json',{'time':time.time(),'reason':str(e)})
                raise


class ObservationReposition(J1Sweep):
    run_prefix='observation_reposition'

    def __init__(self,*args,kind,**kwargs):
        if kind not in ('home','tilt'):raise ValueError('未知观察位准备动作')
        self.kind=kind;self.joint=1 if kind=='home' else 5
        super().__init__(*args,**kwargs)

    def check_start(self,q):
        q=np.asarray(q,float);check_targets(np.rint(q*1000).astype(int).tolist())
        if np.max(abs(q[[1,2,3,5]]))>.25 or not -40<=q[4]<=.1:
            raise RuntimeError('当前位置不在检查过的观察准备区域')
        if self.kind=='home' and not .2<q[0]<=30.2:raise RuntimeError('J1 不在 0–30° 返回区域')
        if self.kind=='tilt' and (abs(q[0])>.25 or q[4]<=-29.8):raise RuntimeError('J5 抬头起点不符合本次范围')

    def make_target(self,q):
        self.check_start(q);target=np.asarray(q,float).copy()
        target[self.joint-1]=0. if self.kind=='home' else -30.
        return target

    def make_plan(self,frame):return plan_probe(frame,self.target,observation_reposition=True)
