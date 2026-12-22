"""Three grasp strategies and evidence records. Geometry never actuates hardware."""
import hashlib
import json
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from bottle_perception import cloud_from_frame,fit_table,rays,measure_scene
from bottle_planning import calibration_digest,solve_ik
from grasp_ipc import ROOT,write_json
from multiclass_client import VisionClient
import guarded_can_approach as guard
from eye_in_hand_toolkit.joint_model import model_pose

CLASSES={'takeout_bag':'外卖袋','bottle':'水瓶','package':'包装袋'}
POSES={'upright','horizontal','keep'}


def frame_digest(frame):
    h=hashlib.sha256()
    for name in ('color','depth','joint_deg','timestamp_s'):
        h.update(np.ascontiguousarray(frame[name]).tobytes())
    return h.hexdigest()


def masked_cloud(frame,mask,T):
    if mask.shape!=frame['depth'].shape:raise ValueError('掩膜与深度尺寸不一致')
    uv,ray=rays(mask.shape,tuple(frame['camera_matrix'].ravel()),tuple(frame['distortion'].ravel()),1)
    z=frame['depth'].ravel();inside=mask.ravel().astype(bool)
    good=inside&np.isfinite(z)&(z>.05)&(z<1.2)
    points=(ray[good]*z[good,None])@T[:3,:3].T+T[:3,3]
    return points,uv[good],float(good.sum()/max(1,inside.sum()))


def surface_candidate(frame,mask,T,category,mask_score,click=None):
    """Choose actual foreground material. Missing/unsupported depth is fatal."""
    mask=np.asarray(mask,bool)
    if mask.sum()<12 or mask_score<.7:raise RuntimeError('抓取部位分割证据不足')
    distance=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    valid=np.isfinite(frame['depth'])&(frame['depth']>.05)&(frame['depth']<1.2)&mask
    if click is not None:
        x,y=map(int,click)
        if not (0<=y<mask.shape[0] and 0<=x<mask.shape[1]) or not mask[y,x]:
            raise RuntimeError('所点位置不在提手/包装的实体掩膜内，不能采用孔洞或背景深度')
    else:
        # Material clearance first; for handle straps prefer their upper portion.
        ranking=distance.copy();ranking[~valid]=0
        if category=='takeout_bag':ranking*=np.linspace(1.3,.7,mask.shape[0])[:,None]
        y,x=np.unravel_index(np.argmax(ranking),mask.shape)
    if not valid[y,x]:raise RuntimeError('抓取点缺少真实有效深度')
    if distance[y,x]<1.4:raise RuntimeError('可见抓取带材过薄，缺少可靠内部像素')
    yy,xx=np.mgrid[:mask.shape[0],:mask.shape[1]]
    local=mask&((xx-x)**2+(yy-y)**2<=10**2)
    points,uv,fraction=masked_cloud(frame,local,T)
    if len(points)<8 or fraction<.65:raise RuntimeError('抓取部位深度缺失，需改变观察视角')
    depths=frame['depth'][uv[:,1].astype(int),uv[:,0].astype(int)]
    middle=np.median(depths);inlier=abs(depths-middle)<.004
    if inlier.mean()<.8:raise RuntimeError('抓取带材与背景深度混杂，不能定位')
    points=points[inlier];center=np.median(points,axis=0)
    _,values,axes=np.linalg.svd(points-center,full_matrices=False)
    if values[1]<.001:raise RuntimeError('部位深度几何退化，需换视角')
    normal=axes[2]
    if normal@(T[:3,3]-center)<0:normal=-normal
    residual=float(np.sqrt(np.mean(((points-center)@normal)**2)))
    if residual>.0025:raise RuntimeError('局部表面变化过大，需重新观察')
    z=-normal;yaxis=axes[1];xaxis=np.cross(yaxis,z);xaxis/=np.linalg.norm(xaxis);yaxis=np.cross(z,xaxis)
    pose=np.eye(4);pose[:3,:3]=np.c_[xaxis,yaxis,z];pose[:3,3]=center
    return {'strategy':'handle_pinch' if category=='takeout_bag' else 'package_pinch',
            'pixel':[int(x),int(y)],'contact_surface_m':center.tolist(),'T_base_contact':pose.tolist(),
            'depth_valid_fraction':fraction,'surface_rms_mm':residual*1000,'evidence_points':len(points),
            'opening_m':None,'opening_reason':'单面深度不能确定可压缩带材厚度；接触试验前需核对实际开口与夹持方式',
            'part':'提手实体' if category=='takeout_bag' else '包装实体',
            'executable':False}


def placement_target(surface_point,normal,axis,mode,height,radius):
    """Cylinder center/orientation for arbitrary table points; no fixed XYZ."""
    p=np.asarray(surface_point,float);n=np.asarray(normal,float);a=np.asarray(axis,float)
    if mode not in POSES or p.shape!=(3,) or not np.isfinite([*p,*n,*a,height,radius]).all():raise ValueError('放置参数无效')
    if min(np.linalg.norm(n),np.linalg.norm(a),height,radius)<=0:raise ValueError('放置几何无效')
    n/=np.linalg.norm(n);a/=np.linalg.norm(a)
    if mode=='upright':z=n
    elif mode=='horizontal':
        z=np.array([1.,0.,0.]);z-=n*(z@n)
        if np.linalg.norm(z)<.1:z=np.array([0.,1.,0.])-n*n[1]
        z/=np.linalg.norm(z)
    else:z=a
    # Support function of an oriented cylinder, not a fixed bottle-height Z.
    support=height/2*abs(z@n)+radius*np.sqrt(max(0,1-(z@n)**2))
    helper=np.eye(3)[np.argmin(abs(z))];x=np.cross(helper,z);x/=np.linalg.norm(x);y=np.cross(z,x)
    t=np.eye(4);t[:3,:3]=np.c_[x,y,z];t[:3,3]=p+n*support
    return t


def noncontact_plan(q,candidate,points,table,cal=guard.CAL):
    """Preview a <=5 mm translation, current orientation, >=30 mm target gap."""
    current=model_pose(q,cal['robot_model']);tcp=np.array([0.,.0027,.120])
    start=current[:3,3]+current[:3,:3]@tcp;contact=np.array(candidate['contact_surface_m'])
    normal=-np.array(candidate['T_base_contact'])[:3,2]
    pre=contact+.06*normal;delta=pre-start;distance=np.linalg.norm(delta)
    if distance<.003:raise RuntimeError('已在预接近位置附近，应复查姿态而非继续前进')
    q2=None
    for step in (.005,.002,.001):
        target=current.copy();target[:3,3]+=delta/distance*min(step,distance)
        try:proposed=solve_ik(target,np.asarray(q),cal)
        except RuntimeError:continue
        if max(abs(proposed-q))<=2:q2=proposed;break
    if q2 is None:raise RuntimeError('1–5 mm 测试所需关节变化超过 2°，请调整观察位')
    path=np.linspace(q,q2,max(2,int(np.ceil(max(abs(q2-q))/.15))+1))
    candidate_path=[]
    for angles in path:
        t=model_pose(angles,cal['robot_model']);p=t[:3,3]+t[:3,:3]@tcp
        if np.linalg.norm(p-contact)<.03:raise RuntimeError('测试会进入 30 mm 接触保留区')
        if p@np.array(table['normal'])+table['offset']<.025:raise RuntimeError('测试目标过低')
        candidate_path.append(p.tolist())
    return {'path_deg':path.tolist(),'tcp_path_m':candidate_path,'distance_m':min(step,distance),
            'standoff_m':.03,'requires_scene_collision_check':True,'executable':False}


def resolve_selection(objects,click,category):
    eligible=[x for x in objects if category=='auto' or x['category']==category]
    if click is not None:
        eligible=[x for x in eligible if x['bbox'][0]<=click[0]<=x['bbox'][2] and x['bbox'][1]<=click[1]<=x['bbox'][3]]
    if not eligible:return None
    if len(eligible)>1:
        if click is None:return None
        if len({x['category'] for x in eligible})>1:return None
        eligible.sort(key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))
    return eligible[0]


class MultiClass:
    def __init__(self,client=None):self.client=client or VisionClient();self.current=None
    def close(self):self.client.close()
    def analyze(self,frame,output,category='auto',click=None,place_pixel=None,place_mode='keep',offline=False,cancel=lambda:None):
        if category not in {'auto',*CLASSES}:raise ValueError('未知物体类别')
        if place_mode not in POSES:raise ValueError('未知放置姿态')
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output/'frame.npz',**frame)
        result=self.client.analyze(output/'frame.npz',output,cancel)
        cancel();T=guard.camera(frame['joint_deg']);points,_=cloud_from_frame(frame,T)
        table=fit_table(points);objects=result['objects']
        selection=resolve_selection(objects,click,category)
        report={'observation_id':uuid.uuid4().hex,'time':time.time(),'frame_timestamp_s':float(frame['timestamp_s']),
                'calibration_sha256':calibration_digest(),'frame_sha256':frame_digest(frame),'offline':offline,
                'network':result,'objects':objects,'selection':selection['id'] if selection else None,'category':category,
                'candidate':None,'plan':None,'placement':None,'reasons':[],'table':table,'run':str(output),'executable':False}
        with np.load(result['masks_path'],allow_pickle=False) as z:masks={k:z[k] for k in z.files}
        if selection is None:report['reasons'].append('未找到唯一目标：请点击一个物体，或调整类别后重新识别')
        else:
            try:
                if selection['category']=='ambiguous':raise RuntimeError('类别冲突，需核对后重新识别')
                if selection['category']=='bottle':
                    measured=measure_scene(frame,T,[{'bbox':selection['bbox'],'confidence':selection['score'],'label':'bottle'}],click)
                    if not measured['objects']:raise RuntimeError('瓶体几何不可靠：'+str([x['reason'] for x in measured['rejected']]))
                    geometry=measured['objects'][0];point=np.array(geometry['grip_center_m']);axis=np.array(geometry['axis'])
                    normal=T[:3,3]-point;normal-=axis*(normal@axis);normal/=np.linalg.norm(normal)
                    yaxis=np.cross(axis,normal);yaxis/=np.linalg.norm(yaxis);zaxis=-normal;xaxis=np.cross(yaxis,zaxis)
                    pose=np.eye(4);pose[:3,:3]=np.c_[xaxis,yaxis,zaxis];pose[:3,3]=point+normal*geometry['radius_m']
                    report['candidate']={'strategy':'bottle_grip','part':'瓶身','contact_surface_m':pose[:3,3].tolist(),'T_base_contact':pose.tolist(),
                                         'opening_m':geometry['required_opening_m'],'geometry':geometry,'executable':False}
                    if not geometry['fits_gripper']:raise RuntimeError('瓶体及预留间隙超出当前实际夹爪开口')
                elif selection['category']=='takeout_bag':
                    if not selection['parts']:raise RuntimeError('找到外卖袋，但没有可靠提手；请让提手完整可见')
                    parts=sorted(selection['parts'],key=lambda x:-x['score']);errors=[]
                    for part in parts:
                        try:
                            use_click=click if click is not None and masks[part['mask_key']][click[1],click[0]] else None
                            report['candidate']=surface_candidate(frame,masks[part['mask_key']],T,'takeout_bag',part['mask_score'],use_click)
                            report['candidate']['handle_count']=len(parts)
                            report['candidate']['both_handles_verified']=False
                            report['candidate']['mask_key']=part['mask_key'];break
                        except RuntimeError as e:errors.append(str(e))
                    if report['candidate'] is None:raise RuntimeError('提手定位未通过：'+'；'.join(errors))
                else:
                    report['candidate']=surface_candidate(frame,masks[selection['mask_key']],T,'package',selection['mask_score'],click)
                    report['candidate']['mask_key']=selection['mask_key']
                report['plan']=noncontact_plan(np.asarray(frame['joint_deg']),report['candidate'],points,table)
            except (RuntimeError,ValueError) as e:report['reasons'].append(str(e))
        if place_pixel is not None:
            try:
                x,y=map(int,place_pixel)
                if not (0<=x<frame['depth'].shape[1] and 0<=y<frame['depth'].shape[0]):raise ValueError('放置点不在画面内')
                mask=np.zeros(frame['depth'].shape,bool);mask[max(0,y-2):y+3,max(0,x-2):x+3]=True
                pc,_,valid=masked_cloud(frame,mask,T)
                if valid<.8:raise ValueError('放置点深度不足')
                p=np.median(pc,axis=0)
                if abs(p@np.array(table['normal'])+table['offset'])>.005:raise ValueError('放置点不在空桌面上')
                if selection and selection['category']=='takeout_bag' and place_mode!='keep':raise ValueError('外卖袋使用自然下垂、袋底支撑放置，不执行刚体翻转')
                report['placement']={'surface_point_m':p.tolist(),'mode':place_mode,'pixel':[x,y],'executable':False}
                if report['candidate'] and 'geometry' in report['candidate']:
                    g=report['candidate']['geometry'];report['placement']['T_base_object_center']=placement_target(p,table['normal'],g['axis'],place_mode,g['height_m'],g['radius_m']).tolist()
            except (RuntimeError,ValueError) as e:report['reasons'].append(str(e))
        self.current={'report':report,'frame':frame,'masks':masks,'accepted':False,'used':False}
        write_json(output/'assessment.json',report);self.draw(frame,report,masks,output/'preview.png')
        return report

    def feedback(self,ident,correct,note=''):
        if self.current is None or self.current['report']['observation_id']!=ident:raise RuntimeError('先识别本次目标，不能标记旧观测')
        report=self.current['report'];self.current['accepted']=bool(correct)
        value={'time':time.time(),'observation_id':ident,'correct':bool(correct),'note':note,'frame_sha256':report['frame_sha256'],
               'scope':'用户核对类别和抓取部位；不等同于物理抓取验收'}
        write_json(Path(report['run'])/'visual_feedback.json',value)
        return value

    @staticmethod
    def draw(frame,report,masks,path):
        color=frame['color'].copy()
        for obj in report['objects']:
            mask=masks[obj['mask_key']];color[mask]=(color[mask]*.65+np.array([60,190,90])*.35).astype(np.uint8)
            a,b,c,d=obj['bbox'];cv2.rectangle(color,(a,b),(c,d),(50,210,80),2)
            cv2.putText(color,obj['id']+': '+obj['category'],(a,max(18,b-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(30,170,60),2)
            for part in obj['parts']:
                contours,_=cv2.findContours(masks[part['mask_key']].astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(color,contours,-1,(255,170,30),2)
        candidate=report['candidate']
        if candidate:
            pixel=candidate.get('pixel')
            if pixel is None:
                T=guard.camera(frame['joint_deg']);pc=(np.array(candidate['contact_surface_m'])-T[:3,3])@T[:3,:3]
                pixel=cv2.projectPoints(pc[None],np.zeros(3),np.zeros(3),frame['camera_matrix'],frame['distortion'])[0].ravel().astype(int).tolist()
            cv2.drawMarker(color,tuple(pixel),(0,0,255),cv2.MARKER_CROSS,24,2)
        if report['placement']:cv2.circle(color,tuple(report['placement']['pixel']),9,(255,80,200),2)
        cv2.imwrite(str(path),color)
