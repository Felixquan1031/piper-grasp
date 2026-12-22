"""High-table view registration and mesh checks. No motor or camera connection."""
import copy
import hashlib
import json

import cv2
import fcl
import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

import bottle_pick as bp
import bottle_perception as perception
from grasp_ipc import write_json
from high_table_distances import ClearancePairs

VIEW=np.array([-81.36,44.92,-63.78,3.10,11.29,-9.70])
LOW=.0690


class ArmPatchClearanceError(RuntimeError):
    """A measured obstacle conflicts with the arm, independent of bottle padding."""
    def __init__(self,phase,q,gap,scene,patches,keys):
        self.phase=phase
        self.q=np.asarray(q,float).copy()
        detail=''
        if hasattr(scene,'objects') and patches:
            links={**scene.objects,'camera':scene.camera_object}
            _,name,i=min((fcl.distance(obj,patch),name,i)
                         for name,obj in links.items() for i,patch in enumerate(patches))
            detail=f'，部件 {name}，点集 {i} ({keys[i][:12]})'
        super().__init__(f'{phase} 机械臂与实测凸起余量不足 {gap_text(gap)}，要求 10 mm'
                         f'{detail}，关节 {np.round(self.q,3).tolist()}')


class PatchClearanceError(RuntimeError):
    pass


def require(value,message):
    if not value:
        raise RuntimeError(message)


def approach_widths(g,c):
    """Cover the measured gap up to full travel, in at most 1 mm steps."""
    low=float(g.get('approach_min_opening_m',LOW))
    high=c['actual_max_opening_m']
    require(0<low<=LOW<=high,'空爪几何检查范围无效')
    intervals=int(np.ceil((high-low)*1000-1.e-9))
    return np.linspace(low,high,intervals+1).tolist()


def gap_text(distance):
    # Default unsigned FCL distance uses a negative sentinel on overlap.
    if not np.isfinite(distance):
        return '距离无效'
    return '模型相交' if distance<0 else f'{distance*1000:.3f} mm'


def component_key(part):
    return hashlib.sha256(np.asarray(part['points'],dtype='<f8').tobytes()).hexdigest()


def small_low_patch(g,part):
    """Only the measured, compact outer band near the bottle base qualifies."""
    points=np.asarray(part['points'])
    if (g.get('surface_groups_verified')!=3 or points.ndim!=2 or points.shape[1]!=3
            or not 0<len(points)<=72 or len(points)%3 or not np.isfinite(points).all()):
        return False
    rel=points-g['bottom_center_m']
    z=rel@g['axis']
    radius=np.linalg.norm(np.cross(rel,g['axis']),axis=1)
    return bool(z.min()>.015 and z.max()<.060 and np.ptp(points,axis=0).max()<.030
                and radius.min()>g['radius_m']+.008 and radius.max()<g['radius_m']+.025)


def reviewed_return_index(g,key):
    parts=g['surface_components']
    indices=[i for i,p in enumerate(parts) if component_key(p)==key]
    require(len(indices)==1,'返回复核点集不属于本次场景')
    require(small_low_patch(g,parts[indices[0]]),'复核点集不属于瓶底外侧的小片低位凸起')
    return indices[0]


def near_table_rows(g):
    """Recheck the fitted table and all independent near-view planes."""
    return [g]+[dict(table=dict(g['table'],**p)) for p in g['near_planes']]


def check_held_return(transfer):
    require(len(transfer['waypoints'])==1
            and np.allclose(transfer['target_deg'],VIEW,rtol=0,atol=.001)
            and not any(transfer[k] for k in ('automatic_home','automatic_retreat','automatic_release')),
            '项目转运终点必须为 1 号观察位持瓶')


def check_observation_finish(plan,transfer):
    placement=plan['placement']
    require(plan['prepare_required'] is False and placement['automatic_release'] is False
            and np.allclose(placement['transition_deg'],VIEW,rtol=0,atol=.001),
            '项目规划包含未核对的动作')
    check_held_return(transfer)


def read_frame(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


class InsufficientBottleMatches(RuntimeError):
    """Only a shortage of usable correspondences can select the depth solver."""
    def __init__(self, message, count):
        super().__init__(message)
        self.count = int(count)


def matched_points(ref,mask,frame):
    sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.025)
    ka,da=sift.detectAndCompute(ref['color'],mask)
    kb,db=sift.detectAndCompute(frame['color'],None)
    if da is None or db is None or len(db)<2:
        raise InsufficientBottleMatches('瓶身标签无有效特征',0)
    good=[i for i,j in cv2.BFMatcher().knnMatch(da,db,k=2) if i.distance<.65*j.distance]
    if 'near_target_mask' in frame:
        # Preserve the original ratio test against all scene descriptors.
        visible=frame['near_target_mask']
        good=[m for m in good if visible[tuple(np.asarray(kb[m.trainIdx].pt,int)[::-1])]]
    if len(good)<12:
        raise InsufficientBottleMatches('两个视角的瓶身特征不足',len(good))
    pa=np.float32([ka[m.queryIdx].pt for m in good])
    pb=np.float32([kb[m.trainIdx].pt for m in good])
    _,use=cv2.findHomography(pa,pb,cv2.RANSAC,1.5)
    if use is None or int(use.sum())<12:
        raise InsufficientBottleMatches('跨视角标签匹配不一致',0 if use is None else use.sum())
    pa,pb=pa[use.ravel()>0],pb[use.ravel()>0]
    a,b=[bp.guard.points_base(pix,row['depth'],row['joint_deg'],.05,max_patch_span_m=.01)
         for pix,row in [(pa,ref),(pb,frame)]]
    valid=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
    if valid.sum()<12 or min(np.ptp(pb[valid],axis=0))<=50:
        raise InsufficientBottleMatches('有效标签三维匹配不足或过度集中',valid.sum())
    return a[valid],b[valid]


class RegistrationShiftExceeded(RuntimeError):
    """A converged fit passed the rotation check but exceeded translation range."""
    def __init__(self,shift,degrees):
        self.shift_mm=float(shift*1000)
        self.degrees=float(degrees)
        super().__init__(f'跨视角变换超过本次配准范围，平移 {self.shift_mm:.2f} mm，旋转 {degrees:.2f}°')


def registration(a,b,*,jitter_groups=0):
    """Fit the cross-view correction.

    For near views, jitter_groups counts independent depth acquisitions,
    regardless of RGB motion. Zero preserves the legacy single-view solver.
    """
    center=a.mean(0)
    init=np.median(b-a,axis=0)
    def errors(v):
        e=(a-center)@Rotation.from_rotvec(v[:3]).as_matrix().T+center+v[3:]-b
        if jitter_groups:
            # Cauchy cost on each 3-D distance at the 1.5 mm cylinder-fit
            # scale. Average across groups so observing the same landmarks
            # three times does not triple their weight against the prior.
            u=np.sum(e*e,axis=1)/.0015**2
            weight=np.divide(np.log1p(u),u,out=np.ones_like(u),where=u>0)
            e=e*np.sqrt(weight[:,None]/jitter_groups)
        return np.r_[e.ravel(),v[:3]*.025]
    fit=least_squares(errors,[0,0,0,*init],loss='linear' if jitter_groups else 'soft_l1',f_scale=.001)
    r=Rotation.from_rotvec(fit.x[:3]).as_matrix()
    t=center+fit.x[3:]-r@center
    shift=np.linalg.norm(fit.x[3:])
    degrees=np.rad2deg(np.linalg.norm(fit.x[:3]))
    require(fit.success and np.isfinite(shift) and degrees<4,
            f'跨视角变换超过本次配准范围，平移 {shift*1000:.2f} mm，旋转 {degrees:.2f}°')
    if shift>=.022:
        raise RegistrationShiftExceeded(shift,degrees)
    return r,t


def red_pixels(color):
    h,s,v=cv2.split(cv2.cvtColor(color,cv2.COLOR_BGR2HSV))
    return ((h<=16)|(h>=158))&(s>48)&(v>30)


def label_geometry(frame,q,g):
    cam=bp.guard.camera(q)
    points,uv=perception.cloud_from_frame(frame,cam,stride=1)
    x,y=uv.astype(int).T
    axis=np.array(g['axis'])
    origin=np.array(g['bottom_center_m'])
    lateral=np.cross(axis,cam[:3,3]-origin)
    lateral/=np.linalg.norm(lateral)
    toward=np.cross(lateral,axis)
    xyz=(points-origin) @ np.array([lateral,toward,axis]).T
    red=red_pixels(frame['color'])[y,x]
    tube=xyz[red&(xyz[:,2]>.030)&(xyz[:,2]<.126)&
             (abs(xyz[:,0])<.042)&(xyz[:,1]>.001)&(xyz[:,1]<.050)]
    require(len(tube)>250,'标签区域没有足够的瓶身深度')
    radius=g['radius_m']
    result=least_squares(lambda shift:np.linalg.norm(tube[:,:2]-shift,axis=1)-radius,
                         [0.,0.],loss='soft_l1',f_scale=.0015)
    good=abs(result.fun)<.004
    lo,hi=np.percentile(tube[good,0],[5,95]) if good.any() else (0.,0.)
    report=dict(label_pixels=len(tube),inlier_fraction=float(good.mean()),
                lateral_span_mm=(hi-lo)*1000,offset_mm=(result.x*1000).tolist(),
                median_error_mm=float(np.median(abs(result.fun))*1000))
    require(result.success and good.mean()>.48 and lo<-.009 and hi>.009 and
            abs(result.x[0])<.004 and np.linalg.norm(result.x)<.006,
            '瓶身实测与规划不一致 '+str(report))
    return report


def cap_box(fr):
    h,s,b=cv2.split(cv2.cvtColor(fr['color'],cv2.COLOR_BGR2HSV))
    red=((h<9)|(h>171))&(s>95)&(b>45)&(b<220)
    k=np.ones((7,7),np.uint8)
    red=cv2.morphologyEx(red.astype('uint8'),cv2.MORPH_OPEN,k)
    red[:,:275]=0
    red[:,706:]=0
    red[390:]=0
    _,labels,blobs,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(red,cv2.MORPH_CLOSE,k))
    ids=[i for i,(x,y,w,h,area) in enumerate(blobs) if i and y<240 and area>6000 and w>100 and h>50]
    require(len(ids)==1,'红色瓶盖轮廓缺失或不唯一')
    yy,xx=np.nonzero(labels==ids[0])
    return np.percentile(np.c_[xx,yy],[1,99],axis=0).ravel()


def project(frame,t,dims):
    r,lo,up=dims
    a=np.linspace(0.,2*np.pi,80,endpoint=False)
    circle=np.c_[np.cos(a),np.sin(a)]*r
    cloud=np.vstack([np.c_[circle,np.full(len(a),h)] for h in (lo,up)])
    pc=cloud@t[:3,:3].T+t[:3,3]
    require(np.min(pc[:,2])>.015,'相机过于靠近瓶盖')
    uv=cv2.projectPoints(pc,np.zeros(3),np.zeros(3),frame['camera_matrix'],frame['distortion'])[0].reshape(-1,2)
    return np.r_[np.min(uv,axis=0),np.max(uv,axis=0)]


def fit_cap(frame,q,g,*,groups=(),report=None):
    t=np.linalg.inv(bp.guard.camera(q))@bp.object_transform(g)
    # The 33-frame aggregate and the last group share their RGB exposure.
    # Keep joint projections separate even when their pixel box is identical.
    boxes_by_image={}
    def measured(fr):
        key=id(fr.get('color',fr))
        if key not in boxes_by_image:
            boxes_by_image[key]=cap_box(fr)
        return boxes_by_image[key]
    box=measured(frame)
    fit=least_squares(lambda dims:project(frame,t,dims)-box,[.020,.158,.177],
                      bounds=([.015,.145,.170],[.024,.167,.183]))
    edge=float(np.max(abs(fit.fun)))
    height=float(abs(fit.x[2]-g['height_m'])*1000)
    thickness=float((fit.x[2]-fit.x[1])*1000)
    # A consistent image shift affects both horizontal edges equally.
    # Allow it only with three matching independent stationary acquisitions.
    repeated=False
    spread=None
    if len(groups)==3 and g.get('surface_groups_verified')==3:
        boxes=np.vstack([box]+[measured(fr) for fr in groups])
        spread=float(np.max(np.ptp(boxes,axis=0)))
        repeated=spread<=3
    px_limit,mm_limit=(14,8) if repeated else (8,6)
    if report is not None:
        report.update(max_edge_error_px=edge,top_height_error_mm=height,cap_height_mm=thickness,
                      group_spread_px=spread,edge_limit_px=px_limit,top_limit_mm=mm_limit)
    require(fit.success and edge<=px_limit and 10<thickness<30 and height<=mm_limit,
            f'红色瓶盖轮廓不符合本次瓶身几何，边缘误差 {edge:.2f}/{px_limit} px，'
            f'盖顶高度差 {height:.2f}/{mm_limit} mm，盖厚 {thickness:.2f} mm（需在 10–30 mm 之间）')
    if edge>8 or height>6 or (groups and report is not None):
        checks=[verify_cap(fr,fr['joint_deg'],g,fit.x,None,measured(fr)) for fr in [*groups,frame]]
        if report is not None:
            report['checks']=checks
    return fit.x


def verify_cap(frame,q,g,dims,initial=None,actual=None):
    # A carried object should retain the same camera-relative pose.
    t=np.linalg.inv(bp.guard.camera(q))@bp.object_transform(g)
    model=project(frame,t,dims)
    if actual is None:actual=cap_box(frame)
    scale=(actual[2:]-actual[:2])/(model[2:]-model[:2])
    distance=(t@np.array([0.,0.,np.mean(dims[1:]),1.]))[2]
    offset=(actual[:2]+actual[2:]-model[:2]-model[2:])*.5
    err=offset/np.diag(frame['camera_matrix'])[:2]*distance*1000
    require(np.max(abs(scale-1))<.20 and abs(err[0])<4 and np.linalg.norm(err)<6,
            f'瓶盖轮廓与规划不符，中心偏差 {err.round(2)} mm，比例 {scale.round(2)}')
    if initial is not None:
        ref=np.asarray(initial['actual_px'])
        drift=((actual[:2]+actual[2:]-ref[:2]-ref[2:])*.5/np.diag(frame['camera_matrix'])[:2])*distance
        require(np.linalg.norm(drift)<.003 and
                np.max(abs((actual[2:]-actual[:2])/(ref[2:]-ref[:2])-1.))<.10,'持瓶后瓶盖相对夹爪滑移')
    return dict(actual_px=actual.tolist(),model_px=model.tolist(),center_error_mm=err.tolist(),scale=scale.tolist())


def measure(fr,checkpoint,old,*,recent=None,radius_ref=None):
    q=fr['joint_deg']
    require(q.shape==(6,) and np.isfinite(q).all(),'关节反馈数据不完整')
    match=bp.guard.vision_check(checkpoint,fr,q,[375,300,550,520])
    require(match['passed'] and match['centered_p90_mm']<2,
            '与停机位的标签配准不一致 '+str(match))
    if recent is not None:
        fresh=bp.guard.vision_check(recent,fr,q,[375,300,550,520])
        require(fresh['passed'] and fresh['median_error_mm']<2 and fresh['p90_error_mm']<4,
                '张爪后的同机位标签发生变化 '+str(fresh))
    mask=np.zeros((530,848),np.uint8)
    mask[285:520,373:566]=255
    a,b=matched_points(checkpoint,mask,fr)
    r,t=registration(a,b)
    err=np.linalg.norm(a@r.T+t-b,axis=1)
    require(np.percentile(err,90)<.003,'标签三维配准不可靠')
    cam=bp.guard.camera(q)
    axis=np.asarray(old['axis']);bot=np.asarray(old['bottom_center_m'])
    side=np.cross(axis,cam[:3,3]-bot);side/=np.linalg.norm(side)
    basis=np.stack([side,np.cross(side,axis),axis])
    points,uv=perception.cloud_from_frame(fr,cam,stride=1)
    x,y=uv.T.astype(int)
    xyz=(points-bot)@basis.T
    tube=xyz[red_pixels(fr['color'])[y,x]&(xyz[:,2]>.030)&(xyz[:,2]<.126)&
             (abs(xyz[:,0])<.042)&(xyz[:,1]>.001)&(xyz[:,1]<.050)]
    require(len(tube)>1800 and np.ptp(tube[:,0])>.030,'近处瓶身标签深度不足')
    fit=least_squares(lambda u:np.linalg.norm(tube[:,:2]-u[:2],axis=1)-u[2],
                      [0.,0.,old['radius_m']],loss='soft_l1',f_scale=.0015)
    reference_radius=old['radius_m'] if radius_ref is None else radius_ref
    require(fit.success and np.median(abs(fit.fun))<.001 and
            abs(fit.x[2]-reference_radius)<.0015,
            f'瓶径或残差异常，半径 {fit.x[2]*1000:.2f} mm，参考 {reference_radius*1000:.2f} mm')
    return (a,b),float(fit.x[2]),dict(pairs=len(a),p90_mm=float(np.percentile(err,90)*1000),
           checkpoint_error_mm=match['median_error_mm'],radius_mm=float(fit.x[2]*1000))


def local_scene(out,frames,prior,src,c,opening_m=LOW,*,recent=None):
    pre=read_frame(src/'observation.npz')
    checkpoint=read_frame(src/'checkpoint.npz')
    # The last completed waypoint and the emergency hold are different
    # camera poses. Resolve their measured transform once. Test subsequent
    # scene stability at the actual hold, with no commanded motion in between.
    stopped=dict(read_frame(src/'stopped.npz'),minimum_depth_m=.05)
    hold_pair,_,hold_check=measure(stopped,checkpoint,prior)
    hold_r,hold_t=registration(*hold_pair)
    # The older view anchors the transform. Change detection and diameter
    # consistency use the nearest validated image at the same wrist pose.
    reference=stopped if recent is None else dict(recent,minimum_depth_m=.05)
    _,radius_ref,_=measure(reference,stopped,prior)
    dims=fit_cap(pre,pre['joint_deg'],prior)
    pairs=[];radii=[];reports=[]
    for fr in frames:
        flow=bp.stationary_image_check(frames[0]['color'],fr['color'])
        require(flow['median_px']<=.5 and flow['p90_px']<=.9,'中途停点画面不稳定')
        pair,radius,report=measure(fr,stopped,prior,recent=reference,radius_ref=radius_ref)
        direct=bp.guard.vision_check(checkpoint,fr,fr['joint_deg'],[375,300,550,520])
        require(direct['passed'] and direct['centered_p90_mm']<2,
                '跨视角深度一致性复核失败')
        report['cross_view']=direct
        pairs.append(pair);radii.append(radius);reports.append(report)
    require(np.ptp(radii)<.001,'近距离测量的瓶径不稳定')
    mask=np.zeros((530,848),np.uint8)
    mask[285:520,373:566]=255
    a,b=matched_points(pre,mask,checkpoint)
    first,dt=registration(a,b)
    require(np.percentile(np.linalg.norm(a@first.T+dt-b,axis=1),90)<.003,'对中点配准残差过大')
    second,dt2=registration(*(np.vstack([pair[i] for pair in pairs[:3]]) for i in (0,1)))
    r,t=second@hold_r@first,second@(hold_r@dt+hold_t)+dt2
    g=copy.deepcopy(prior)
    for k in ('bottom_center_m','top_center_m','grip_center_m','grip_centers_m','raised_patch_vertices'):
        g[k]=(np.array(prior[k])@r.T+t).tolist()
    n=r@prior['table']['normal']
    g['table']['normal']=n.tolist()
    g['table']['offset']-=float(t@n)
    g['table']['edge']['guard_y_m']+=.010
    g['radius_m']=max(prior['radius_m'],float(np.median(radii)))
    g['axis']=(r@prior['axis']).tolist()
    g['relative_tilt_deg']=float(np.rad2deg(np.arccos(np.clip(n@g['axis'],-1.,1.))))
    require(g['relative_tilt_deg']<5 and abs(g['relative_tilt_deg']-prior['relative_tilt_deg'])<.1,
            '瓶身相对高桌法线角度不一致')
    bp.apply_bottle_opening_policy(g,c,opening_m)
    require(LOW<=opening_m<=.070 and g['fits_gripper'],
            '瓶身与实测最小张爪宽度不兼容，四次拟合直径 mm '+str(np.round(np.array(radii)*2000,3)))
    for fr,report in zip(frames,reports):
        report['cap']=verify_cap(fr,fr['joint_deg'],g,dims)
        label=label_geometry(fr,fr['joint_deg'],g)
        require(np.linalg.norm(label['offset_mm'])<2 and abs(label['offset_mm'][0])<1.,
                '新配准中心与圆柱表面不一致')
        report['label']=label
    write_json(out/'current_scene.json',dict(geometry=g,evidence=reports,checkpoint_to_stop=hold_check))
    return g,dims


class Table:
    def __init__(self, rows):
        # The highest of the measured planes is also the fitted plane.
        planes = list(dict.fromkeys((*g['table']['normal'],g['table']['offset']) for g in rows))
        self.n = np.array(planes,float)[:,:3]
        self.d = np.array(planes,float)[:,3]
        self.front = max(g['table']['edge']['guard_y_m'] for g in rows)
        self.reset()

    def reset(self):
        self.over = np.inf
        self.near = np.inf
        self.floor = np.inf

    def collides_vertices(self, vertices, collision_object=None):
        # Entire solid below each allowed tabletop plane, anywhere past the front
        # tangent padded 40 mm toward the robot. Reject a straddling mesh on doubt.
        bottom = vertices[:,2].min()
        self.floor = min(self.floor, bottom)
        if not np.isfinite(vertices).all() or bottom < .015:
            return True
        separation = vertices[:,1].min()-self.front
        if separation>0:
            self.near = min(self.near, separation)
            return False
        height = (vertices @ self.n.T + self.d).min()
        self.over = min(self.over, height)
        return height < .020

    def held_clearance(self, obj, g):
        a = np.clip(self.n @ obj[:3,2], -1., 1.)
        z = self.n @ obj[:3,3] + self.d
        return float(np.min(z+np.minimum(0.,a*g['collision_height_m'])
                              -g['radius_m']*np.sqrt(1.-a**2)))


def support(vertices):
    # Minima of linear support functions occur on hull vertices. Keep the full
    # original mesh in FCL for all non-table collision pairs.
    v = np.asarray(vertices)
    return v[ConvexHull(v).vertices]


def tool(q):
    return bp.model_pose(q,bp.guard.CAL['robot_model'])


class Check:
    # Only a live GPU near-view session installs a workstation evaluator.
    measured_sweep = None

    def __init__(self,g,c,rows):
        self.table = Table(rows)
        self.g, self.c = g, c
        self.scene = bp.bottle_approach_scene(g,c)
        self.scene.table_geometry = self.table
        # Disconnected components must not create an imaginary solid spanning
        # the space between them. Keep legacy stop evidence as one hull.
        parts=g.get('surface_components')
        if not c.get('bottle_scene_obstacles',True):
            parts=[]
        elif parts is None:
            require(len(g['raised_patch_vertices'])>=100,'未取得完整桌面障碍物模型')
            parts=[dict(vertices=g['raised_patch_vertices'])]
        else:
            require(g.get('surface_groups_verified')==3,'未复核三组桌面深度')
        self.patches=[]
        self.clearance_pairs=ClearancePairs([p['vertices'] for p in parts])
        self.patch_keys=[component_key(p) if 'points' in p else 'legacy' for p in parts]
        self.reviewed_low=set()
        self.legacy_lift_index=None
        for key in g.get('reviewed_low_patches',()) if parts else ():
            self.reviewed_low.add(reviewed_return_index(g,key))
        for part in parts:
            vertices=np.asarray(part['vertices'],float)
            require(vertices.ndim==2 and vertices.shape[1]==3 and np.isfinite(vertices).all()
                    and len(vertices)>=4,'桌面障碍物点集无效')
            hull=trimesh.convex.convex_hull(vertices)
            faces=np.column_stack([np.full(len(hull.faces),3),hull.faces]).ravel()
            self.patches.append(fcl.CollisionObject(
                fcl.Convex(hull.vertices,len(hull.faces),faces),fcl.Transform()))
        self.scene.vertices = {k:support(v) for k,v in self.scene.vertices.items()}
        from go_zero import make_home_scene
        self.sweep = make_home_scene(c['actual_max_opening_m'],self.table)
        self.sweep.can = self.scene.can
        self.sweep.can_half_box = self.scene.can_half_box
        self.sweep.camera_target_check_enabled=c.get('bottle_camera_clearance_check_enabled',True)
        self.sweep.vertices = {k:support(v) if k in ('link7','link8') else self.scene.vertices[k]
                               for k,v in self.sweep.vertices.items()}
        self.bottle = bp.object_transform(g)
        self.center_z = g['collision_height_m']/2
        center=self.bottle[:3,3]+self.center_z*self.bottle[:3,2]
        cylinder=fcl.Cylinder(float(g['radius_m']),float(g['collision_height_m']+.004))
        self.physical_bottle=fcl.CollisionObject(cylinder,fcl.Transform(self.bottle[:3,:3],center))
        self.held_bottle=fcl.CollisionObject(cylinder,fcl.Transform())
        self.upper_guard=None
        if 'cap_guard_radius_m' in g:
            radius=float(g['cap_guard_radius_m'])
            require(g['radius_m']<=radius<=g['radius_m']+.009,'瓶盖附加包络无效')
            high=g['collision_height_m']+.006
            low=float(g.get('cap_guard_bottom_m',.135))
            require(.135<=low<=.150 and high>low,'瓶盖高度包络无效')
            self.upper_center=(high+low)/2
            self.upper_guard=fcl.CollisionObject(fcl.Cylinder(radius,high-low))
        self.cap_protrusions=[]
        for group in g.get('cap_guard_points_m',[]):
            measurements=np.asarray(group,float)
            require(measurements.ndim==2 and measurements.shape[1]==3 and len(measurements)
                    and np.isfinite(measurements).all(), '瓶盖点无效')
            local=(measurements-self.bottle[:3,3])@self.bottle[:3,:3]
            require(local[:,2].min()>.140 and local[:,2].max()<g['collision_height_m']+.003
                    and np.linalg.norm(local[:,:2],axis=1).max()<=g['radius_m']+.005,
                    '瓶盖点超出测量范围')
            core=local.copy()
            core[:,:2]=0.
            pad=(np.indices((2,2,2)).reshape(3,-1).T*2-1)*[.004,.004,.005]
            vertices=(np.vstack((local,core))[:,None]+pad).reshape(-1,3)
            hull=trimesh.convex.convex_hull(vertices)
            faces=np.column_stack([np.full(len(hull.faces),3),hull.faces]).ravel()
            self.cap_protrusions.append(fcl.CollisionObject(
                fcl.Convex(hull.vertices,len(hull.faces),faces),fcl.Transform()))
        self.camera_requirement = c['planning_camera_clearance_m']
        self.outward_pregrasp=False
        self.patch_physical=np.inf

    def check_patches(self,scene,phase,q,patch_arm,attached,transform,*,fixed=None):
        # Stationary objects in the far view are re-registered before insertion.
        # The arm must still clear every obstacle during that first approach.
        stationary=phase=='pregrasp' and getattr(self,'observation_only',False)
        carrying=attached and phase in ('lift','return','hold')
        if carrying and (self.reviewed_low or self.legacy_lift_index is not None):
            self.held_bottle.setTransform(transform)
        self.patch_arm=min(getattr(self,'patch_arm',np.inf),patch_arm)
        if not patch_arm>=.010:
            raise ArmPatchClearanceError(phase,q,patch_arm,scene,self.patches,self.patch_keys)
        # Only the robot moves on an empty approach. Never reuse distances
        # across a segment, a live sample, or after attachment.
        for i,patch in enumerate(self.patches):
            if fixed is not None and not attached:
                if i not in fixed:
                    fixed[i]=fcl.distance(scene.can,patch)
                d=fixed[i]
            else:
                d=fcl.distance(scene.can,patch)
            self.patch_can=min(getattr(self,'patch_can',np.inf),d)
            if stationary:
                continue
            physical=None
            if carrying and (i in self.reviewed_low or (phase=='lift' and i==self.legacy_lift_index)):
                # The planning cylinder already includes a radial pad. Check
                # the unexpanded radius too, as the end faces are different.
                physical=fcl.distance(self.held_bottle,patch)
                self.patch_physical=min(self.patch_physical,physical)
                valid=d>=.004 and physical>=.008
            else:
                valid=d>=.005
            if not valid:
                gap='' if physical is None else f'，原半径 {gap_text(physical)}'
                raise PatchClearanceError(f'{phase} 实测凸起余量不足，机械臂 {gap_text(patch_arm)}，'
                                   f'扩大瓶身 {gap_text(d)}{gap}，点集 {self.patch_keys[i]}，关节 {np.asarray(q).tolist()}')

    def pose(self,q,phase,opening,attachment=None,*,fixed=None):
        require(np.isfinite(q).all() and .0<=opening<=.07001,'关节反馈或物理开口无效')
        obj = self.bottle if attachment is None else tool(q) @ attachment
        center = obj[:3,3] + self.center_z*obj[:3,2]
        transform=fcl.Transform(obj[:3,:3],center)
        self.scene.can.setTransform(transform)
        self.scene.opening = opening
        contacts = (('link7','link8') if phase in ('close','lift','return','hold')
                    else bp.approach_allowed_contacts(phase))
        # Only the outward pregrasp has an independent dual-scene exit audit.
        # The native full-open approach still checks every padded pair.
        outward=self.outward_pregrasp and phase=='pregrasp' and opening<self.c['actual_max_opening_m']
        if outward:contacts=('link7',)
        scene = self.sweep if attachment is not None else self.scene
        info = scene.check_path_pose(q, allowed_can_contacts=contacts)
        require(not info['problems'],f"{phase} 碰撞或余量不足 {info['problems']} {np.round(q,3)}")
        if phase=='grasp' or outward:
            # The normal approach allows contact with the finger pads at
            # grasp. Still require positive physical gaps until actual close.
            gap=min(fcl.distance(scene.objects[k],self.physical_bottle) for k in contacts)
            require(gap>0,'闭爪前手指与实测瓶体相交')
            self.finger_gap=min(getattr(self,'finger_gap',np.inf),gap)
        # The camera is fixed to gripper_base. All moving links, including
        # the prismatic fingers, must clear its padded housing.
        arm_gap,patch_arm=self.clearance_pairs.minimums(scene,self.patches)
        require(arm_gap>0,f'{phase} 相机与机械臂活动部件距离不足')
        self.arm_gap=min(getattr(self,'arm_gap',np.inf),arm_gap)
        self.check_patches(scene,phase,q,patch_arm,attachment is not None,transform,fixed=fixed)
        cam = info['camera_can_clearance_m']
        if self.upper_guard is not None:
            self.upper_guard.setTransform(fcl.Transform(
                obj[:3,:3],obj[:3,3]+self.upper_center*obj[:3,2]))
            gap,link=min((fcl.distance(o,self.upper_guard),k) for k,o in scene.objects.items())
            require(gap>=self.c['planning_object_margin_m'],
                    f'{phase} {link} 接近扩大的瓶盖包络，间隔 {gap_text(gap)}')
            require(all(fcl.distance(p,self.upper_guard)>=.005 for p in self.patches),
                    '瓶盖包络接近桌面凸起')
            cam=min(cam,fcl.distance(scene.camera_object,self.upper_guard))
        for guard in self.cap_protrusions:
            guard.setTransform(fcl.Transform(obj[:3,:3],obj[:3,3]))
            require(all(fcl.distance(o,guard)>=self.c['planning_object_margin_m']
                        for o in scene.objects.values()), f'{phase} 机械臂靠近瓶盖凸起')
            require(all(fcl.distance(p,guard)>=.005 for p in self.patches),
                    '瓶盖凸起与桌面障碍间隔不足')
            cam=min(cam,fcl.distance(scene.camera_object,guard))
        # A padded cylinder overlap is not a collision with the measured
        # body. Keep only physical mesh intersections when padding is off.
        if not self.c.get('bottle_camera_clearance_check_enabled',True):
            self.held_bottle.setTransform(transform)
            gap=fcl.distance(scene.camera_object,self.held_bottle)
            require(gap>0,f'{phase} 相机外壳与实测瓶体相交')
            self.body_gap=min(getattr(self,'body_gap',np.inf),gap)
        if self.c.get('bottle_camera_clearance_check_enabled',True) and not cam >= self.camera_requirement:
            raise RuntimeError(f'{phase} 相机与瓶身余量不足 {gap_text(cam)}，要求 {gap_text(self.camera_requirement)}')
        h = None if attachment is None else self.table.held_clearance(obj,self.g)
        if phase in ('return','hold'):
            require(h>=.020,'持瓶返回时瓶底距桌面不足 20 mm')
        if phase=='lift':
            require(h>=-.003,'抬升时瓶底与桌面模型干涉')
        return cam,h

    def approach(self,phase,start,target,cancel):
        return [self.segment(phase,start,target,cancel=cancel,empty_opening=width)
                for width in approach_widths(self.g,self.c)]

    def segment(self,phase,a,b,attachment=None,openings=None,cancel=lambda:None,*,
                empty_opening=None,via=None,omit_shared_end=False):
        if via is None:
            path=bp.segment(a,b,spacing=.25)
        else:
            require(empty_opening is not None and phase in ('pregrasp','grasp'),
                    '仅空爪接近支持多段轨迹')
            points=np.vstack((a,via,b))
            # Each edge gets its own dense sampling, including every bend.
            # A shared endpoint needs just one mesh check for this opening.
            path=np.vstack([bp.segment(x,y,spacing=.25)[int(i>0):]
                            for i,(x,y) in enumerate(zip(points,points[1:]))])
        # A split GPU curve owns its seam in the reusable tail, even if
        # the live start changes. Never skip a commanded target at the end.
        if omit_shared_end:
            require(empty_opening is not None and phase in ('pregrasp','grasp'), '仅接近路径可分段')
            path=path[:-1]
        if len(path)>1 and openings is None and attachment is None:
            path=path[np.r_[True,np.any(np.diff(path,axis=0)!=0,axis=1)]]
        maximum = self.c['actual_max_opening_m']
        width = 2*self.g['radius_m'] if attachment is not None else maximum
        if empty_opening is not None:
            require(attachment is None and openings is None and 0<empty_opening<=maximum,
                    '空爪几何检查参数错误')
            width=empty_opening
        samples = ([(np.asarray(a),w) for w in openings] if openings is not None
                   else [(q,width) for q in path])
        if self.measured_sweep is not None and phase in ('close','lift','return'):
            report=self.measured_sweep(self,phase,samples,attachment,cancel)
            if report is not None:
                return report
        return self.check_samples(phase,samples,attachment,cancel)

    def check_samples(self,phase,samples,attachment,cancel):
        """Evaluate the exact controller samples, including both endpoints."""
        self.table.reset()
        self.body_gap=np.inf
        self.arm_gap=np.inf
        self.finger_gap=np.inf
        self.patch_arm=self.patch_can=np.inf
        self.patch_physical=np.inf
        cameras,heights=[],[]
        fixed={} if attachment is None else None
        for q,w in samples:
            cancel()
            cam,h=self.pose(q,phase,w,attachment,fixed=fixed)
            cameras.append(cam)
            if h is not None:
                heights.append(h)
        mm=lambda x: round(x*1000,3) if np.isfinite(x) else None
        result=dict(phase=phase,samples=len(samples),min_camera_to_padded_bottle_mm=mm(max(0.,min(cameras))),
                    min_camera_to_measured_bottle_mm=mm(self.body_gap),
                    min_arm_to_patch_mm=mm(self.patch_arm),min_padded_bottle_to_patch_mm=mm(self.patch_can),
                    min_camera_to_arm_mm=mm(self.arm_gap),min_mesh_over_table_mm=mm(self.table.over),
                    min_base_plane_z_mm=mm(self.table.floor))
        if np.isfinite(self.patch_physical):
            result['min_physical_bottle_to_reviewed_patch_mm']=mm(self.patch_physical)
        if heights:
            result.update(min_bottle_to_table_mm=mm(min(heights)),end_bottle_to_table_mm=mm(heights[-1]))
        if phase=='grasp' or (self.outward_pregrasp and phase=='pregrasp'
                              and samples[0][1]<self.c['actual_max_opening_m']):
            result.update(min_finger_gap_mm=mm(self.finger_gap))
        return result

    def loaded(self,grasp,cancel=lambda:None):
        q = np.asarray(grasp)
        closure = bp.check_closure_geometry(q,self.g,self.c,cancel)
        lift = bp.plan_guarded_lift(q,self.g,self.c,cancel)
        return lift,self.check_loaded_route(q,closure,lift,cancel)

    def check_loaded_route(self,q,closure,lift,cancel):
        """Validate the same closure and lift the controller will actually use."""
        require(np.array_equal(lift['start_deg'],q),'提起路径与夹持起点不符')
        # The native sweep computes a fresh prediction at q on this branch.
        pads=(self.g['grasp_contact_geometry']
              if self.g.get('bottle_opening_policy')=='maximum_opening_checked_sweep'
              else bp.predict_two_pad_contact_opening(q,self.g,self.c,cancel))
        minimum=pads['minimum_sweep_opening_m']
        openings=np.linspace(self.c['actual_max_opening_m'],minimum,
                             int(np.ceil((self.c['actual_max_opening_m']-minimum)/.001))+1)
        name='endpoint_lift' if self.c.get('bottle_motion_profile')=='endpoint' else 'synchronized_lift'
        require(len(lift['waypoints'])==1 and lift['waypoints'][0]['name']==name,
                '提起路径与原项目配置不一致')
        attachment = np.asarray(lift['T_flange_object'])
        target = np.asarray(lift['lift_deg'])
        checks = [self.segment('close',q,q,openings=openings,cancel=cancel),
                  self.segment('lift',q,target,attachment,cancel=cancel),
                  self.segment('return',target,VIEW,attachment,cancel=cancel)]
        checks[0].update(contact=pads,stock_samples=len(closure))
        return checks

