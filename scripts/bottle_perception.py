"""Metric bottle proposals, independent of CAN. Detections are not motion goals.

NanoDet provides semantic ROIs; RGB-D measures geometry. A click can select a
missed can/bottle. No previous bottle radius or artificial depth is substituted.
"""
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]

# Depth pixels are sampled from the current camera projection.  A fixed
# absolute count is therefore too strict for a small/oblique projection, while
# accepting a handful of pixels would make the cylinder fit under-constrained.
# Below the historical 150-point floor, require at least 80 stable points and
# 70% temporal retention of the valid, workspace-filtered target depth pixels.
# Dense and unmasked observations retain their historical acceptance path.
TARGET_MIN_STABLE_POINTS = 80
TARGET_MIN_STABLE_FRACTION = .70
TARGET_UNMASKED_MIN_POINTS = 150
MAX_BODY_RMS_MM = 2.0
MAX_SIZE_STD_MM = 1.0


def target_depth_requirement(mask_stats):
    """Return the minimum stable target points for one observation.

    ``mask_stats`` contains counts from the already sampled RGB-D cloud, so
    this calculation does not acquire another frame or rescan the point cloud.
    The cap preserves the old path for observations with 150 stable points.
    Below that count, a consensus depth map, the retention ratio and the
    absolute floor all apply.
    ``target_mask_points`` counts valid depth samples inside the target mask,
    not every RGB mask pixel; raw depth holes do not become measured points.
    """
    if not mask_stats or not mask_stats.get('depth_consensus_available',False):
        return TARGET_UNMASKED_MIN_POINTS
    mask_points = max(0, int(mask_stats.get('target_mask_points', 0)))
    normalized = int(np.ceil(TARGET_MIN_STABLE_FRACTION * mask_points))
    return min(TARGET_UNMASKED_MIN_POINTS,
               max(TARGET_MIN_STABLE_POINTS, normalized))


class BottleGeometryError(RuntimeError):
    """A measured geometry failure with an explicit, bounded recovery policy."""

    def __init__(self,message,*,reason_code,diagnostics=None,retryable=False):
        super().__init__(message)
        self.reason_code=str(reason_code)
        self.diagnostics=dict(diagnostics or {})
        self.retryable=bool(retryable)


def geometry_failure_record(error):
    """Unknown runtime failures are never silently made observation-retryable."""
    return {'reason':str(error),'reason_code':getattr(error,'reason_code','geometry_unclassified'),
            'retryable':bool(getattr(error,'retryable',False)),
            'diagnostics':dict(getattr(error,'diagnostics',{}))}


def geometry_observation_retryable(rejected):
    """A failed optional union cannot veto a retryable single-component fit.

    Spatially inconsistent fragments reject that union, not the separately
    segmented target. Another checked view can measure it without merging
    those fragments. Identity failures, unknown failures and nonretryable
    primary fits still block observation recovery.
    """
    primary=[row for row in rejected if not row.get('recovery_attempt')]
    if not primary or not all(row.get('retryable',False) for row in primary):
        return False
    return all(row.get('retryable',False) or (
        row.get('recovery_attempt')=='same_mask_fragments'
        and row.get('reason_code')=='fragments_spatially_inconsistent') for row in rejected)


class BottleDetector:
    def __init__(self):
        folder=ROOT/'vendor/opencv_nanodet'
        source=json.loads((folder/'SOURCE.json').read_text())
        for name,digest in source['sha256'].items():
            if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('瓶子检测模型/源码校验失败')
        spec=importlib.util.spec_from_file_location('bottle_nanodet',folder/'nanodet.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.model=module.NanoDet(str(folder/'object_detection_nanodet_2022nov.onnx'),prob_threshold=.30)

    def detect(self,color):
        h,w=color.shape[:2];scale=min(416/w,416/h);nw,nh=round(w*scale),round(h*scale)
        x,y=(416-nw)//2,(416-nh)//2
        image=np.full((416,416,3),114,np.uint8);image[y:y+nh,x:x+nw]=cv2.resize(color,(nw,nh))
        result=[]
        for a,b,c,d,score,cls in self.model.infer(image):
            if int(cls)!=39:continue  # COCO bottle, not wine glass/cup.
            box=np.array([(a-x)/scale,(b-y)/scale,(c-x)/scale,(d-y)/scale])
            box=np.clip(box,[0,0,0,0],[w-1,h-1,w-1,h-1])
            result.append({'label':'bottle','confidence':float(score),'bbox':box.astype(int).tolist(),'source':'NanoDet-Plus / COCO'})
        return result


@lru_cache(maxsize=4)
def rays(shape,k,d,stride):
    y,x=np.mgrid[0:shape[0]:stride,0:shape[1]:stride]
    uv=np.c_[x.ravel(),y.ravel()].astype(np.float32)
    xy=cv2.undistortPoints(uv[:,None],np.array(k).reshape(3,3),np.array(d)).reshape(-1,2)
    return uv,np.c_[xy,np.ones(len(xy))]


def cloud_from_frame(frame,T_base_camera,stride=3):
    depth=frame['depth'];uv,ray=rays(depth.shape,tuple(np.asarray(frame['camera_matrix']).ravel()),tuple(np.asarray(frame['distortion']).ravel()),stride)
    z=depth[uv[:,1].astype(int),uv[:,0].astype(int)]
    valid=np.isfinite(z)&(z>.05)&(z<1.2)
    pc=ray[valid]*z[valid,None]
    return pc@T_base_camera[:3,:3].T+T_base_camera[:3,3],uv[valid]


def fit_table(points,*,candidate_policy='base_z_strip'):
    """Fit a supported tabletop near the base, including narrow visible strips.

    Keep the 30% support and 2.5 mm inlier limits. More deterministic RANSAC
    trials and local refitting prevent a valid near-threshold plane from being
    rejected simply because the first 100 random triplets missed it.
    """
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3:raise ValueError('桌面点云必须为 N×3')
    finite=np.isfinite(points).all(axis=1)
    if candidate_policy=='base_z_strip':
        selected=finite&(points[:,2]>-.04)&(points[:,2]<.06)
    elif candidate_policy=='tilted_plane_envelope':
        # Candidate selection must include every plane accepted below:
        # n.z >= cos(12deg), |offset| <= .06, ||n.xy|| <= sin(12deg).
        # A valid tilted tabletop can be below -40 mm at a distant XY.
        # This only broadens measured candidates, not final plane acceptance.
        angle=np.radians(12.)
        height=(.06+np.sin(angle)*np.hypot(points[:,0],points[:,1]))/np.cos(angle)
        selected=finite&(abs(points[:,2])<=height)
    else:
        raise ValueError('未知桌面候选点策略：'+str(candidate_policy))
    p=points[selected]
    if len(p)<100:raise RuntimeError('画面内缺少足够桌面深度')
    rng=np.random.default_rng(71);p=p[rng.choice(len(p),min(3000,len(p)),replace=False)]
    best=None;count=0;minimum_normal_z=np.cos(np.radians(12))
    for _ in range(2000):
        a,b,c=p[rng.choice(len(p),3,replace=False)]
        normal=np.cross(b-a,c-a);norm=np.linalg.norm(normal)
        if norm<1e-8:continue
        normal/=norm
        if normal[2]<0:normal=-normal
        if normal[2]<minimum_normal_z:continue
        offset=-normal@a;inside=abs(p@normal+offset)<.0025
        n=int(inside.sum())
        if n>count:best=inside;count=n
    if best is None or count<100 or count/len(p)<.3:
        raise RuntimeError(f'桌面平面拟合不可靠：有效支持 {count}/{len(p)}，要求至少100点且占比30%')
    inside=best
    for _ in range(4):
        v=p[inside];center=v.mean(0)
        normal=np.linalg.svd(v-center,full_matrices=False)[2][-1]
        if normal[2]<0:normal=-normal
        offset=float(-normal@center)
        refined=abs(p@normal+offset)<.0025
        if np.array_equal(refined,inside):break
        if refined.sum()<100 or refined.mean()<.3:
            raise RuntimeError('桌面平面精修后支持不足')
        inside=refined
    # Refit the final support set before reporting its residual/coverage.
    v=p[inside];center=v.mean(0);_,_,axes=np.linalg.svd(v-center,full_matrices=False)
    normal=axes[-1]
    if normal[2]<0:normal=-normal
    offset=float(-normal@center);residual=v@normal+offset
    rms=float(np.sqrt(np.mean(residual**2)))
    local=(v-center)@axes[:2].T
    spans=np.sort(np.percentile(local,95,axis=0)-np.percentile(local,5,axis=0))
    if normal[2]<minimum_normal_z or abs(offset)>.06 or rms>.002:
        raise RuntimeError('桌面平面倾角、高度或残差不可靠')
    if spans[0]<.04 or spans[1]<.10:
        raise RuntimeError('桌面平面有效覆盖不足，不能用窄线或局部小块代替桌面')
    return {'normal':normal.tolist(),'offset':offset,'rms_mm':rms*1000,'points':len(v),
            'candidate_points':len(p),'inlier_fraction':float(len(v)/len(p)),
            'support_spans_m':spans.tolist(),'ransac_trials':2000}


def fit_bottle(points,table,minimum_points=TARGET_UNMASKED_MIN_POINTS,*,
               require_body_coverage=True,require_fit_quality=True):
    """Fit a locally straight cylinder with unknown radius and tilt.

    The measured body band, not neck/rim geometry, provides grip width. The
    Coverage and RMS/bootstrap rejection are independently selectable. RMS
    and uncertainty remain measured diagnostics when quality rejection is off.
    """
    if not isinstance(require_body_coverage,(bool,np.bool_)):
        raise ValueError('瓶身可见覆盖检查开关必须为布尔值')
    if not isinstance(require_fit_quality,(bool,np.bool_)):
        raise ValueError('瓶身拟合质量检查开关必须为布尔值')
    p=np.asarray(points,float);normal=np.array(table['normal']);height=p@normal+table['offset']
    minimum_points=max(TARGET_MIN_STABLE_POINTS,int(minimum_points))
    if len(p)<minimum_points:
        raise BottleGeometryError('瓶体有效深度点不足',reason_code='body_depth_insufficient',
                                  diagnostics={'points':len(p),'minimum_points':minimum_points},retryable=True)
    lo,hi=np.percentile(height,[5,98]);total=float(hi)
    if not .055<total<.36:
        raise BottleGeometryError('瓶体高度不在当前测量范围',reason_code='body_height_out_of_range',
                                  diagnostics={'measured_height_m':total,'height_range_m':[.055,.36]},
                                  retryable=total<=.055)
    band=(height>max(.020,.25*total))&(height<.72*total)
    body=p[band]
    # The straight band covers roughly 25--72% of the visible bottle height.
    # Scale its support with a sparse cloud instead of imposing another fixed
    # 100-point gate after the adaptive target gate. Cylinder solvability,
    # curvature and the independently selected checks below still apply.
    minimum_body_points=(max(40,int(np.ceil(.40*len(p))))
                         if minimum_points<TARGET_UNMASKED_MIN_POINTS
                         and len(p)<TARGET_UNMASKED_MIN_POINTS else 100)
    coverage={'enabled':bool(require_body_coverage),'body_points':len(body),
              'minimum_body_points':minimum_body_points,
              'body_span_m':float(np.ptp(body[:,2])) if len(body) else 0.,
              'minimum_body_span_m':.025}
    if require_body_coverage and (len(body)<minimum_body_points or coverage['body_span_m']<.025):
        raise BottleGeometryError('瓶身可见高度不足，不能估计宽度',reason_code='body_coverage_insufficient',
                                  diagnostics=coverage,retryable=True)
    # The cylinder has five unknowns. Empty/unsolvable bands must produce a
    # typed depth failure instead of NaNs, an optimizer crash or made-up width.
    if len(body)<6:
        raise BottleGeometryError('瓶身实测深度不足以求解瓶径和轴线',reason_code='body_depth_insufficient',
            diagnostics={'body_points':len(body),'minimum_solver_points':6,
                         'body_coverage_check':coverage},retryable=True)
    z0=float(np.median(body[:,2]));xy=body[:,:2];mean=xy.mean(0)
    # Algebraic circle seed, followed by robust nonlinear cylinder refinement.
    centered=xy-mean;a=np.c_[2*centered,np.ones(len(centered))]
    sol=np.linalg.lstsq(a,(centered**2).sum(1),rcond=None)[0]
    initial_r=np.sqrt(max(1e-6,sol[2]+sol[:2]@sol[:2]));initial_center=mean+sol[:2]
    initial=np.r_[initial_center,np.clip(initial_r,.0121,.0499),0.,0.]
    lower=np.r_[mean-.08,.012,-.18,-.18];upper=np.r_[mean+.08,.05,.18,.18]
    initial=np.clip(initial,lower+1e-7,upper-1e-7)
    def residual(v,cloud=body):
        axis=np.r_[v[3:],1.];axis/=np.linalg.norm(axis);delta=cloud-np.r_[v[:2],z0]
        return np.linalg.norm(delta-np.outer(delta@axis,axis),axis=1)-v[2]
    fit=least_squares(residual,initial,bounds=(lower,upper),loss='soft_l1',f_scale=.001,max_nfev=100)
    inliers=abs(residual(fit.x))<.003
    if inliers.mean()<.75:
        raise BottleGeometryError('瓶身不是可可靠拟合的直筒段，需换视角或抓取模型',
            reason_code='body_not_cylindrical',diagnostics={'depth_inlier_fraction':float(inliers.mean()),
            'minimum_depth_inlier_fraction':.75,'body_points':len(body)},retryable=False)
    fit=least_squares(lambda v:residual(v,body[inliers]),fit.x,bounds=(lower,upper),loss='soft_l1',f_scale=.001,max_nfev=100)
    rms=float(np.sqrt(np.mean(fit.fun**2))*1000)
    boot=[];rng=np.random.default_rng(83);b=body[inliers]
    for _ in range(6):
        sub=b[rng.integers(0,len(b),len(b))]
        f=least_squares(lambda v:residual(v,sub),fit.x,bounds=(lower,upper),loss='soft_l1',f_scale=.001,max_nfev=60)
        boot.append(f.x[:3])
    std=np.std(boot,axis=0)*1000;axis=np.r_[fit.x[3:],1.];axis/=np.linalg.norm(axis)
    anchor=np.r_[fit.x[:2],z0]
    along=(p-anchor)@axis
    radial=body-anchor;radial-=np.outer(radial@axis,axis)
    directions=radial/np.maximum(np.linalg.norm(radial,axis=1)[:,None],1e-9)
    # Circular arc evidence in XY, robust to angle wrapping at ±pi.
    angle=np.sort(np.mod(np.arctan2(directions[:,1],directions[:,0]),2*np.pi))
    arc=float(2*np.pi-max(np.diff(np.r_[angle,angle[0]+2*np.pi])))
    quality_violations=[]
    if rms>MAX_BODY_RMS_MM:quality_violations.append('body_rms')
    if max(std)>MAX_SIZE_STD_MM:quality_violations.append('size_std')
    quality_check={'enabled':bool(require_fit_quality),
                   'body_rms_mm':rms,'maximum_body_rms_mm':MAX_BODY_RMS_MM,
                   'size_std_mm':std.tolist(),'maximum_size_std_mm':MAX_SIZE_STD_MM,
                   'exceeded_limits':quality_violations}
    violated=quality_violations.copy() if require_fit_quality else []
    if arc<np.radians(70):violated.append('arc_coverage')
    if axis[2]<np.cos(np.radians(12)):violated.append('axis_tilt')
    if violated:
        diagnostics={'body_rms_mm':rms,'maximum_body_rms_mm':MAX_BODY_RMS_MM,'size_std_mm':std.tolist(),
                     'maximum_size_std_mm':MAX_SIZE_STD_MM,'arc_deg':float(np.degrees(arc)),'minimum_arc_deg':70.,
                     'axis_tilt_deg':float(np.degrees(np.arccos(np.clip(axis[2],-1,1)))),
                     'maximum_axis_tilt_deg':12.,'violated_checks':violated,'body_points':len(body),
                     'depth_inlier_fraction':float(inliers.mean()),'body_coverage_check':coverage,
                     'fit_quality_check':quality_check}
        # A tilt from a short/sparse or uncertain body band is not evidence of
        # the physical bottle's orientation. Reject this fit, but let a new
        # view measure it. A well-supported tilted cylinder remains unsupported.
        axis_evidence_sufficient=(len(body)>=minimum_body_points
            and coverage['body_span_m']>=coverage['minimum_body_span_m']
            and not quality_violations)
        unsupported_tilt=violated==['axis_tilt'] and axis_evidence_sufficient
        diagnostics['axis_evidence_sufficient']=bool(axis_evidence_sufficient)
        raise BottleGeometryError('瓶体尺寸/轴线不确定：需要更完整且有效的深度',
            reason_code='body_axis_unsupported' if unsupported_tilt else 'body_fit_uncertain',
            diagnostics=diagnostics,retryable=not unsupported_tilt)
    bottom=anchor-axis*((anchor@normal+table['offset'])/(axis@normal))
    top=anchor+np.percentile(along,98)*axis
    measured_height=float((top-bottom)@axis)
    grip_height=float(np.clip(.60*measured_height,.035,.72*measured_height))
    grip=bottom+grip_height*axis
    diameter=float(2*fit.x[2]);opening=diameter+.020
    return {'kind':'measured_bottle','bottom_center_m':bottom.tolist(),'top_center_m':top.tolist(),
            'grip_center_m':grip.tolist(),'axis':axis.tolist(),'radius_m':float(fit.x[2]),'height_m':measured_height,
            'required_opening_m':opening,'fits_gripper':opening<=.070,'body_rms_mm':rms,
            'size_std_mm':std.tolist(),'arc_deg':float(np.degrees(arc)),'depth_consensus_fraction':float(inliers.mean()),
            'body_points':len(body),'body_coverage_check':coverage,'fit_quality_check':quality_check,
            'scope':'直立饮料容器的实测直筒夹持段；不是任意瓶型保证'}


def _silhouette_borderline_policy(edge_rms,depth_agreement,depth_rms,
                                  cross_sections,body_points,diameter_difference_mm):
    """Return (strong_depth_crosscheck, borderline_silhouette_accepted)."""
    values=np.asarray([edge_rms,depth_agreement,depth_rms,diameter_difference_mm],float)
    if not np.isfinite(values).all():return False,False
    strong=(depth_agreement>=.95 and depth_rms<=1.5 and cross_sections>=8
            and body_points>=200 and diameter_difference_mm<=4.)
    return bool(strong),bool(1.5<edge_rms<=1.8 and strong)


def _refine_silhouette_once(frame,T_base_camera,points,geometry,bbox,segmentation_seed,foreground_mask=None):
    """Cross-check unknown radius against RGB silhouette, not depth RMS alone.

    A shiny curved surface can have a low residual yet bias radius by millimeters.
    The color outline supplies an independent constraint on diameter.
    """
    x0,y0,x1,y1=bbox;h,w=frame['color'].shape[:2]
    if foreground_mask is None:
        mask=np.zeros((h,w),np.uint8)
        cv2.setRNGSeed(segmentation_seed)
        cv2.grabCut(frame['color'],mask,(max(1,x0-5),max(1,y0-5),min(w-2,x1+5)-max(1,x0-5),min(h-2,y1+5)-max(1,y0-5)),
                    np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),4,cv2.GC_INIT_WITH_RECT)
        foreground=(mask==cv2.GC_FGD)|(mask==cv2.GC_PR_FGD)
    else:
        foreground=np.asarray(foreground_mask,bool)
        if foreground.shape!=(h,w):raise ValueError('目标分割掩膜与图像尺寸不一致')
        # bbox belongs to one connected *depth* component. The semantic RGB
        # mask can extend beyond it where the bottle's depth is missing. Use
        # that mask's real visible rows, never the depth patch's row limits.
        visible_rows=np.flatnonzero(foreground.any(axis=1))
        y0,y1=((int(visible_rows[0]),int(visible_rows[-1])) if len(visible_rows) else (0,-1))
    rows=[];left=[];right=[]
    for y in range(y0,y1+1):
        xs=np.where(foreground[y])[0]
        if len(xs)>12:rows.append(y);left.append(xs.min());right.append(xs.max())
    if len(rows)<35:
        raise BottleGeometryError('RGB 轮廓不足，不能独立核实瓶径',reason_code='silhouette_coverage_insufficient',
                                  diagnostics={'supported_rows':len(rows),'minimum_rows':35},retryable=True)
    axis=np.array(geometry['axis']);bottom=np.array(geometry['bottom_center_m']);height=geometry['height_m']
    # Do not refit the poorly visible neck. Use the same straight body segment.
    e1=np.cross(axis,[0,1.,0]);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    angles=np.linspace(0,2*np.pi,180,endpoint=False);circle=np.cos(angles)[:,None]*e1+np.sin(angles)[:,None]*e2
    levels=np.linspace(.3,.70,10)*height
    invR=T_base_camera[:3,:3].T;origin=T_base_camera[:3,3]
    if foreground_mask is not None:
        # Never extrapolate the last visible RGB edge into rows hidden by the
        # fingers. Only compare cylinder cross sections with two visible edges.
        widths=np.array(right)-np.array(left)+1
        usable=np.zeros(h,bool)
        for y,l,r,width in zip(rows,left,right,widths):
            usable[y]=width>=.8*np.percentile(widths,75) and foreground[y,l:r+1].mean()>.9
        initial_surface=bottom+levels[:,None,None]*axis+geometry['radius_m']*circle[None,:,:]
        initial_pc=(initial_surface.reshape(-1,3)-origin)@invR.T
        initial_uv=cv2.projectPoints(initial_pc,np.zeros(3),np.zeros(3),frame['camera_matrix'],frame['distortion'])[0].reshape(len(levels),180,2)
        ends=np.stack([initial_uv[np.arange(len(levels)),initial_uv[:,:,0].argmin(1)],initial_uv[np.arange(len(levels)),initial_uv[:,:,0].argmax(1)]],axis=1)
        ys=ends[:,:,1];floors=np.floor(ys).astype(int);ceils=np.ceil(ys).astype(int)
        supported=(floors>=y0)&(ceils<=y1)&(floors>=0)&(ceils<h)
        supported &= usable[np.clip(floors,0,h-1)] & usable[np.clip(ceils,0,h-1)]
        levels=levels[supported.all(1)]
        if len(levels)<4 or np.ptp(levels)<.020:
            raise BottleGeometryError('完整瓶身轮廓不足：夹爪遮挡或可见直筒段太短，不能外推被遮挡边缘',
                reason_code='silhouette_coverage_insufficient',diagnostics={'visible_cross_sections':len(levels),
                'visible_span_m':float(np.ptp(levels)) if len(levels) else 0.},retryable=True)
    count=len(levels)
    body=points[((points-bottom)@axis>.25*height)&((points-bottom)@axis<.72*height)]
    def residual(v,details=False):
        center=bottom+np.r_[v[:2],0.]
        surface=center+levels[:,None,None]*axis+v[2]*circle[None,:,:]
        pc=(surface.reshape(-1,3)-origin)@invR.T
        uv=cv2.projectPoints(pc,np.zeros(3),np.zeros(3),frame['camera_matrix'],frame['distortion'])[0].reshape(count,180,2)
        ends=np.concatenate([uv[np.arange(count),uv[:,:,0].argmin(1)],uv[np.arange(count),uv[:,:,0].argmax(1)]])
        target=np.r_[np.interp(ends[:count,1],rows,left),np.interp(ends[count:,1],rows,right)]
        # Pixel edge residual -> approximate metric residual at each tangent.
        errors=(ends[:,0]-target)*np.median(pc[:,2])/frame['camera_matrix'][0,0]
        delta=body-center;dist=np.linalg.norm(delta-np.outer(delta@axis,axis),axis=1)-v[2]
        if details:return errors,dist,ends
        return np.r_[dist/np.sqrt(max(1,len(dist))),errors*2/np.sqrt(len(errors))]
    fit=least_squares(residual,[0,0,geometry['radius_m']],bounds=([-.02,-.02,.012],[.02,.02,.05]),loss='soft_l1',f_scale=.0004,max_nfev=100)
    edges,depth,ends=residual(fit.x,True)
    if foreground_mask is not None:
        floors=np.floor(ends[:,1]).astype(int);ceils=np.ceil(ends[:,1]).astype(int)
        supported=(floors>=y0)&(ceils<=y1)&(floors>=0)&(ceils<h)
        supported &= usable[np.clip(floors,0,h-1)] & usable[np.clip(ceils,0,h-1)]
        if not supported.all():
            raise BottleGeometryError('拟合轮廓超出完整可见瓶身，不能外推被遮挡边缘',
                reason_code='silhouette_coverage_insufficient',diagnostics={'unsupported_edge_count':int((~supported).sum())},
                retryable=True)
    edge_rms=float(np.sqrt(np.mean(edges**2))*1000)
    depth_rms=float(np.sqrt(np.mean(np.minimum(abs(depth),.01)**2))*1000)
    depth_agreement=float(np.mean(abs(depth)<.003))
    depth_diameter_mm=float(geometry['radius_m']*2000)
    refined_diameter_mm=float(fit.x[2]*2000)
    diameter_difference_mm=abs(depth_diameter_mm-refined_diameter_mm)
    # A hard 1.5 mm silhouette cutoff rejected the 20260923_132950 frame at
    # 1.5807 mm despite ten independently visible cross sections, 294 depth
    # body points, 98.98% depth agreement and a 1.29 mm depth RMS.  Admit this
    # narrow borderline band only when every independent depth condition is
    # substantially stronger than the ordinary acceptance requirements.  This
    # is not a general threshold relaxation: sparse/noisy/depth-disagreeing
    # bottles still fail at the original 1.5 mm rule.
    strong_depth_crosscheck,borderline_silhouette=_silhouette_borderline_policy(
        edge_rms,depth_agreement,depth_rms,count,len(body),diameter_difference_mm)
    diagnostics={'silhouette_rms_mm':edge_rms,'depth_agreement_fraction':depth_agreement,
                 'refined_depth_rms_mm':depth_rms,'depth_only_diameter_mm':geometry['radius_m']*2000,
                 'refined_diameter_mm':refined_diameter_mm,
                 'diameter_difference_mm':diameter_difference_mm,
                 'visible_cross_sections':count,'visible_levels_m':levels.tolist(),
                 'rgb_row_bounds_px':[int(y0),int(y1)],'depth_component_bbox_px':list(map(int,bbox)),
                 'body_points':len(body),'uses_target_mask':foreground_mask is not None,
                 'strict_silhouette_limit_mm':1.5,'borderline_silhouette_limit_mm':1.8,
                 'strong_depth_crosscheck':bool(strong_depth_crosscheck),
                 'acceptance_mode':('strong_depth_borderline_silhouette'
                                    if borderline_silhouette else 'strict')}
    if (edge_rms>1.5 and not borderline_silhouette) or depth_agreement<.75:
        raise BottleGeometryError(f'瓶径的 RGB 轮廓与深度不一致（轮廓 {edge_rms:.2f} mm，深度一致率 {depth_agreement:.0%}），需额外视角或调整照明',
            reason_code='silhouette_depth_inconsistent',diagnostics=diagnostics,retryable=True)
    result=dict(geometry);shift=np.r_[fit.x[:2],0.]
    for key in ['bottom_center_m','top_center_m','grip_center_m']:result[key]=(np.array(result[key])+shift).tolist()
    result.update(radius_m=float(fit.x[2]),required_opening_m=float(2*fit.x[2]+.020),fits_gripper=bool(2*fit.x[2]+.020<=.070),
                  silhouette_rms_mm=edge_rms,refined_depth_rms_mm=depth_rms,depth_only_radius_m=geometry['radius_m'],silhouette_diagnostics=diagnostics)
    return result,foreground


def _silhouette_height_envelope(frame,T_base_camera,foreground,geometry,*,
                                verified_height_bounds_m=None):
    """Bound a masked bottle's height without treating cap depth as a plane.

    The upper bound is deliberately the height at which *every* point in a
    full-radius cylinder cross-section projects above the observed top edge.
    It is an obstacle envelope, not a claim that the cap has that height.
    """
    mask=np.asarray(foreground,bool);image_h,image_w=frame['depth'].shape
    ys,xs=np.where(mask)
    if len(xs)<100 or xs.min()<3 or xs.max()>=image_w-3 or ys.min()<3 or ys.max()>=image_h-3:
        raise BottleGeometryError('瓶体轮廓不完整，无法建立保守高度包络',
                                  reason_code='silhouette_incomplete',retryable=True)
    bottom=np.asarray(geometry['bottom_center_m'],float)
    axis=np.asarray(geometry['axis'],float);axis/=np.linalg.norm(axis)
    radius=float(geometry['radius_m'])
    reference=np.array([0.,1.,0.]) if abs(axis[1])<.9 else np.array([1.,0.,0.])
    e1=np.cross(axis,reference);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    angles=np.linspace(0,2*np.pi,72,endpoint=False)
    circle=np.cos(angles)[:,None]*e1+np.sin(angles)[:,None]*e2
    heights=np.arange(.055,.361,.001)
    surface=bottom+heights[:,None,None]*axis+radius*circle[None,:,:]
    origin=T_base_camera[:3,3];R=T_base_camera[:3,:3]
    camera_points=(surface-origin)@R
    valid=np.isfinite(camera_points).all(axis=(1,2))&(camera_points[:,:,2]>.05).all(axis=1)
    # A tall hypothetical cylinder may cross the camera plane even when the
    # actual top is well below it. Keep only the continuous valid prefix; never
    # cross the singularity, bridge an invalid interval, or use its edge as a top.
    invalid=np.flatnonzero(~valid)
    stop=int(invalid[0]) if len(invalid) else len(heights)
    projection_diagnostics={'searched_height_range_m':[float(heights[0]),float(heights[-1])],
                            'valid_projection_levels':stop,'rejected_projection_levels':int(len(heights)-stop)}
    if stop<3:
        raise BottleGeometryError('瓶顶高度包络接近相机平面，无法可靠投影',
            reason_code='height_projection_insufficient',diagnostics=projection_diagnostics,retryable=True)
    heights=heights[:stop];camera_points=camera_points[:stop].reshape(-1,3)
    projected=cv2.projectPoints(camera_points,np.zeros(3),np.zeros(3),
                                frame['camera_matrix'],frame['distortion'])[0].reshape(len(heights),len(angles),2)
    top_y=int(ys.min())
    min_y=projected[:,:,1].min(1);max_y=projected[:,:,1].max(1)
    lower=np.flatnonzero(min_y<=top_y+3)
    upper=np.flatnonzero(max_y<top_y-3)
    # Both bounds must be actual crossings on the same finite, monotone branch.
    # In particular, an image top not reached before the camera plane is NOT a
    # bounded height, and the lowest sampled level is not an inferred bottom.
    if (not np.isfinite(projected).all() or np.any(np.diff(min_y)>0) or np.any(np.diff(max_y)>0)
            or not len(lower) or not len(upper) or lower[0]==0 or upper[0]==0
            or heights[upper[0]]+.002>heights[-1]+1e-9):
        raise BottleGeometryError('瓶顶轮廓无法形成有限的高度包络',reason_code='height_envelope_unbounded',
            diagnostics={**projection_diagnostics,'observed_top_row_px':top_y,
                         'lower_crossing_found':bool(len(lower) and lower[0]>0),
                         'upper_crossing_found':bool(len(upper) and upper[0]>0)},retryable=True)
    lower_m=float(heights[lower[0]])
    upper_m=float(heights[upper[0]]+.002)
    verified_crosscheck=None
    if verified_height_bounds_m is not None:
        bounds=np.asarray(verified_height_bounds_m,float)
        if (bounds.shape!=(2,) or not np.isfinite(bounds).all()
                or not .035<=bounds[0]<bounds[1]<=.380
                or bounds[1]-bounds[0]>.040+1e-9):
            raise ValueError('人工瓶高范围必须为有限递增区间，宽度不超过 40 mm')
        if (bounds[1]<max(lower_m,float(geometry['height_m']))-.001
                or bounds[0]>upper_m+.001):
            raise BottleGeometryError('人工瓶高与实测瓶身或完整 RGB 轮廓包络不一致',
                reason_code='verified_height_inconsistent',retryable=False,
                diagnostics={'verified_height_bounds_m':bounds.tolist(),
                             'height_lower_bound_m':lower_m,'height_upper_bound_m':upper_m,
                             'measured_body_height_m':float(geometry['height_m'])})
        verified_crosscheck={'verified_height_bounds_m':bounds.tolist(),
                             'measured_body_height_m':float(geometry['height_m'])}
    if upper_m-lower_m>.080 and verified_crosscheck is None:
        raise BottleGeometryError('瓶顶轮廓高度包络过宽，无法安全规划搬运',reason_code='height_envelope_uncertain',
            diagnostics={'height_lower_bound_m':lower_m,'height_upper_bound_m':upper_m,
                         'maximum_bound_width_m':.080},retryable=True)
    return {'method':'rgb_mask_cylinder_height_envelope',
            'observed_top_row_px':top_y,'height_lower_bound_m':lower_m,
            'height_upper_bound_m':upper_m,'assumed_max_radius_m':radius,
            'projection_margin_px':3,'projection_diagnostics':projection_diagnostics,
            **({'verified_height_crosscheck':verified_crosscheck} if verified_crosscheck is not None else {})}


def _supported_body_bands(points,geometry):
    """Return measured 20 mm straight-wall contact bands, independent of cap."""
    bottom=np.asarray(geometry['bottom_center_m'],float)
    axis=np.asarray(geometry['axis'],float);axis/=np.linalg.norm(axis)
    delta=np.asarray(points,float)-bottom;along=delta@axis
    radial=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    radius=float(geometry['radius_m']);height=float(geometry['height_m'])
    bands=[];evidence=[]
    for center in np.arange(.035,max(.035,height-.014),.005):
        edges=np.linspace(center-.010,center+.010,4)
        slices=[(along>=edges[i])&(along<edges[i+1]) for i in range(3)]
        counts=[int(part.sum()) for part in slices]
        if min(counts)<6 or sum(counts)<40:continue
        inlier=[float(np.mean(abs(radial[part]-radius)<.003)) for part in slices]
        if min(inlier)<.70 or sum(n*p for n,p in zip(counts,inlier))/sum(counts)<.80:continue
        bands.append((bottom+center*axis).tolist())
        evidence.append({'height_m':float(center),'points':sum(counts),
                         'slice_points':counts,'slice_inlier_fraction':inlier})
    return bands,evidence


def refine_silhouette(frame,T_base_camera,points,geometry,bbox,foreground_mask=None,
                      top_support_points=None,*,verified_height_bounds_m=None):
    # SAM's mask is fixed evidence, not two independent GrabCut estimates.
    estimates=[_refine_silhouette_once(frame,T_base_camera,points,geometry,bbox,seed,foreground_mask) for seed in ((42,71) if foreground_mask is None else (42,))]
    if len(estimates)==1:estimates.append(estimates[0])
    a,b=[x[0] for x in estimates]
    radius_difference=abs(a['radius_m']-b['radius_m'])
    center_difference=np.linalg.norm(np.array(a['grip_center_m'])-b['grip_center_m'])
    if radius_difference>.0008 or center_difference>.0015:
        raise BottleGeometryError(f'RGB 轮廓分割不稳定：半径变化 {radius_difference*1000:.2f} mm，不能据此生成抓取尺寸',
            reason_code='silhouette_unstable',diagnostics={'radius_difference_mm':radius_difference*1000,
            'center_difference_mm':center_difference*1000},retryable=True)
    a['segmentation_radius_spread_mm']=float(radius_difference*1000) if foreground_mask is None else None
    a['segmentation_center_spread_mm']=float(center_difference*1000) if foreground_mask is None else None
    a['segmentation_repeatability_tested']=foreground_mask is None
    a['silhouette_source']='SAM fixed target mask' if foreground_mask is not None else 'two GrabCut seeds'
    bottom=np.array(a['bottom_center_m']);axis=np.array(a['axis']);delta=points-bottom;along=delta@axis
    radial=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    # Flying depth pixels near the silhouette bias a raw maximum height.
    # Require a supported, approximately flat cap interior instead.
    cap=(radial<a['radius_m']*.6)&(along>.75*a['height_m'])&(along<1.10*a['height_m'])
    cap_height=float(np.median(along[cap])) if cap.sum() else None
    scatter=float(np.median(abs(along[cap]-cap_height))*1.4826) if cap.sum() else None
    a['cap_scatter_mm']=scatter*1000 if scatter is not None else None
    if cap.sum()>=20 and scatter<=.003:
        a['height_m']=cap_height+.0015
        a['height_estimation']={'method':'flat_cap_depth','cap_points':int(cap.sum())}
        # A locally flat patch may belong to the shoulder, not the lid. The
        # complete target outline must not imply a taller visible bottle.
        envelope=_silhouette_height_envelope(frame,T_base_camera,estimates[0][1],a,
                                            verified_height_bounds_m=verified_height_bounds_m)
        if a['height_m']+.003<envelope['height_lower_bound_m']:
            a['height_m']=envelope['height_lower_bound_m']
            a['collision_height_m']=envelope['height_upper_bound_m']
            a['height_estimation']={**envelope,'rejected_flat_patch_height_m':cap_height+.0015,
                                    'reason':'flat depth patch below complete RGB silhouette'}
    else:
        from bottle_top_geometry import estimate_depth_cap,estimate_round_top
        support=points if top_support_points is None else top_support_points
        try:
            top=estimate_round_top(frame,T_base_camera,estimates[0][1],support,a)
        except RuntimeError as round_failure:
            try:top=estimate_depth_cap(support,a)
            except RuntimeError as cap_failure:
                envelope=_silhouette_height_envelope(frame,T_base_camera,estimates[0][1],a,
                                                    verified_height_bounds_m=verified_height_bounds_m)
                if a['height_m']>envelope['height_upper_bound_m']+.003:
                    raise BottleGeometryError('瓶身深度高度超出完整 RGB 轮廓包络',
                        reason_code='height_depth_inconsistent',diagnostics={'depth_height_m':a['height_m'],
                        'height_upper_bound_m':envelope['height_upper_bound_m']},retryable=True) from cap_failure
                a['height_m']=max(a['height_m'],envelope['height_lower_bound_m'])
                a['collision_height_m']=envelope['height_upper_bound_m']
                a['height_estimation']={**envelope,'top_depth_failure':str(round_failure)+'；'+str(cap_failure)}
                top=None
        if top is not None:
            if not isinstance(top,dict):raise RuntimeError('顶部核验未返回有效模型')
            if top['method']=='semantic_mask_depth_cap':
                a['cap_scatter_mm']=top['cap_scatter_mm']
            a['height_m']=top['height_m'];a['collision_height_m']=top['collision_height_m']
            a['height_estimation']=top
    a['top_center_m']=(bottom+a['height_m']*axis).tolist()
    bands,evidence=_supported_body_bands(points,a)
    a['grip_centers_m']=bands;a['grip_band_evidence']=evidence
    if not bands:
        raise BottleGeometryError('瓶身没有尺寸一致且深度可靠的夹持高度',
                                  reason_code='grip_band_depth_insufficient',retryable=True)
    _verify_minor_fragment_crosscheck(points,a)
    return a,estimates[0][1]


def _verify_minor_fragment_crosscheck(points,geometry):
    """A sparse wall patch needs strong whole-body RGB/depth evidence."""
    recovery=geometry.get('geometry_recovery',{})
    pending=[row for row in recovery.get('fragment_support',[])
             if row.get('validation_mode')=='minor_fragment_pending_crosscheck']
    if not pending:return
    silhouette=geometry.get('silhouette_diagnostics',{})
    if (not silhouette.get('uses_target_mask')
            or not silhouette.get('strong_depth_crosscheck')
            or silhouette.get('silhouette_rms_mm',float('inf'))>1.5):
        raise BottleGeometryError('小深度碎片缺少可靠的完整瓶身 RGB/深度交叉证据，不能自动合并',
            reason_code='minor_fragment_crosscheck_insufficient',
            diagnostics={'fragment_support':pending,'silhouette':silhouette},retryable=True)
    points=np.asarray(points,float)
    bottom=np.asarray(geometry['bottom_center_m']);axis=np.asarray(geometry['axis'])
    checked=[]
    for row in recovery['fragment_support']:
        row=dict(row)
        if row.get('validation_mode')=='minor_fragment_pending_crosscheck':
            sample=points[np.asarray(row['point_indices'],int)]-bottom
            errors=abs(np.linalg.norm(sample-np.outer(sample@axis,axis),axis=1)-geometry['radius_m'])
            fraction=float(np.mean(errors<.003));rms=float(np.sqrt(np.mean(errors**2))*1000)
            row.update(refined_cylinder_inlier_fraction=fraction if np.isfinite(fraction) else None,
                       refined_cylinder_rms_mm=rms if np.isfinite(rms) else None)
            if not np.isfinite([fraction,rms]).all() or fraction<.90 or rms>1.5:
                raise BottleGeometryError('小深度碎片与 RGB/深度交叉验证后的瓶壁仍不一致，不能自动合并',
                    reason_code='fragment_cylinder_inconsistent',
                    diagnostics={'fragment_support':checked+[row],'silhouette':silhouette},retryable=False)
            row['validation_mode']='minor_fragment_rgb_depth_crosschecked'
        checked.append(row)
    geometry['geometry_recovery']={**recovery,'fragment_support':checked,
                                   'minor_fragment_crosscheck_completed':True}


def _fit_mask_fragments(points,labels,table,object_mask,minimum_points=TARGET_UNMASKED_MIN_POINTS,*,
                         require_body_coverage=True,require_fit_quality=True):
    """Join disconnected depth only with one RGB object and shared wall evidence.

    This is deliberately not a generic point-cloud union: each substantial depth
    fragment independently supports the same cylinder, as well as the pooled fit
    passing the selected dimensional uncertainty policy. A patch with fewer than
    30 body points and at most 2% of all depth may instead support the common wall;
    it remains provisional until strong RGB/depth and refined-wall checks pass.
    The caller must still perform silhouette and finite-height checks afterwards.
    """
    points=np.asarray(points,float);labels=np.asarray(labels)
    sizes=np.bincount(labels);substantial=np.flatnonzero(sizes>=12)
    diagnostics={'component_sizes':sizes.tolist(),'minimum_fragment_points':12,
                 'xy_spans_m':np.ptp(points[:,:2],axis=0).tolist()}
    if len(substantial)<2:
        raise BottleGeometryError('缺少可联合验证的瓶身深度碎片',reason_code='fragment_support_insufficient',
                                  diagnostics=diagnostics,retryable=True)
    if np.any(np.ptp(points[:,:2],axis=0)>.11):
        raise BottleGeometryError('目标掩膜内深度横向包络过大，不能把背景或多个物体合成瓶体',
            reason_code='fragments_spatially_inconsistent',diagnostics=diagnostics,retryable=False)
    mask=np.asarray(object_mask,np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    areas=stats[1:,cv2.CC_STAT_AREA]
    dominant=float(areas.max()/areas.sum()) if len(areas) else 0.
    diagnostics['dominant_mask_component_fraction']=dominant
    if dominant<.98:
        raise BottleGeometryError('瓶体掩膜包含明显分离的区域，不能跨物体联合拟合',
            reason_code='target_mask_not_single_object',diagnostics=diagnostics,retryable=False)
    fit_options=({'require_body_coverage':False} if not require_body_coverage else {})
    if not require_fit_quality:fit_options['require_fit_quality']=False
    geometry=fit_bottle(points,table,minimum_points,**fit_options)
    bottom=np.asarray(geometry['bottom_center_m']);axis=np.asarray(geometry['axis'])
    radius=float(geometry['radius_m']);height=float(geometry['height_m'])
    delta=points-bottom;along=delta@axis
    radial=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    # Even tiny connected components must not introduce remote points. The
    # normal robust-fit outlier allowance cannot hide another background object.
    diagnostics['maximum_radial_excess_m']=float(np.max(radial-radius))
    diagnostics['outside_cylinder_fraction']=float(np.mean(radial>radius+.003))
    if np.max(radial-radius)>.020 or np.mean(radial>radius+.003)>.02:
        raise BottleGeometryError('深度碎片不在同一瓶体柱形包络内',reason_code='fragments_spatially_inconsistent',
                                  diagnostics=diagnostics,retryable=False)
    e1=np.cross(axis,[0.,1.,0.]);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    evidence=[];minor_points=int(sizes[sizes<12].sum())
    for index in substantial:
        body=points[(labels==index)&(along<.72*height)]
        if len(body)<12:
            raise BottleGeometryError('某个深度碎片缺少独立瓶壁证据，不能自动并入瓶身',
                reason_code='fragment_support_insufficient',diagnostics={**diagnostics,'component':int(index),
                'body_points':len(body)},retryable=True)
        xy=np.c_[(body-bottom)@e1,(body-bottom)@e2]
        local=least_squares(lambda v:np.linalg.norm(xy-v[:2],axis=1)-v[2],
                            [0.,0.,radius],bounds=([-.02,-.02,.012],[.02,.02,.05]),
                            loss='soft_l1',f_scale=.001,max_nfev=100)
        residual=np.linalg.norm(xy-local.x[:2],axis=1)-local.x[2]
        inside=abs(residual)<.003
        local_rms=float(np.sqrt(np.mean(residual[inside]**2))) if inside.any() else float('inf')
        center_difference=float(np.linalg.norm(local.x[:2]));radius_difference=float(abs(local.x[2]-radius))
        common_fraction=float(np.mean(abs(np.linalg.norm(xy,axis=1)-radius)<.003))
        angles=np.sort(np.mod(np.arctan2(xy[:,1],xy[:,0]),2*np.pi))
        arc=float(np.degrees(2*np.pi-max(np.diff(np.r_[angles,angles[0]+2*np.pi]))))
        row={'component':int(index),'component_points':int(sizes[index]),
             'body_points':len(body),'local_inlier_fraction':float(inside.mean()),
             'local_rms_mm':local_rms*1000 if np.isfinite(local_rms) else None,
             'common_cylinder_inlier_fraction':common_fraction,
             'independent_center_difference_mm':center_difference*1000,
             'independent_radius_difference_mm':radius_difference*1000,'arc_deg':arc}
        evidence.append(row)
        support_ok=inside.mean()>=.75 and local_rms<=.0015 and common_fraction>=.75 and arc>=35.
        independent=center_difference<=.003 and radius_difference<=.003
        minor=(len(body)<30 and sizes[index]<=.02*len(points)
               and inside.mean()>=.90 and common_fraction>=.90)
        if not support_ok or (not independent and not minor):
            raise BottleGeometryError('深度碎片的独立瓶壁拟合与共同瓶体不一致，不能自动合并',
                reason_code='fragment_cylinder_inconsistent',diagnostics={**diagnostics,'fragment_support':evidence},
                retryable=False)
        if independent:
            row['validation_mode']='independent_cylinder'
        else:
            minor_points+=int(sizes[index])
            if minor_points>.05*len(points):
                raise BottleGeometryError('缺少独立瓶壁证据的小碎片占比过高，不能自动合并',
                    reason_code='fragment_support_insufficient',
                    diagnostics={**diagnostics,'minor_fragment_points':minor_points,
                                 'maximum_minor_fragment_fraction':.05},retryable=True)
            row.update(validation_mode='minor_fragment_pending_crosscheck',
                       point_indices=np.flatnonzero(labels==index).tolist())
    diagnostics['fragment_support']=evidence
    diagnostics['method']='same_mask_disconnected_wall_consensus'
    geometry['geometry_recovery']=diagnostics
    return geometry


def measure_scene(frame,T_base_camera,detections=(),click=None,object_mask=None,*,
                  table_candidate_policy='base_z_strip',table_roi_px=None,
                  verified_height_bounds_m=None,measured_table=None,filter_workspace=None,
                  require_body_coverage=True,require_fit_quality=True):
    # A semantic mask already isolates the target. The historical base-frame
    # XY crop is a scene-search heuristic, not the arm's reachable workspace;
    # clipping a known target here can erase it or bias its fitted cylinder.
    # Unmasked scene searches retain the original crop. Explicit callers may
    # still request it, with an honest outside-workspace diagnostic below.
    if not isinstance(require_body_coverage,(bool,np.bool_)):
        raise ValueError('瓶身可见覆盖检查开关必须为布尔值')
    fit_options=({'require_body_coverage':False} if not require_body_coverage else {})
    if not require_fit_quality:fit_options['require_fit_quality']=False
    if filter_workspace is None:filter_workspace=object_mask is None
    height_options=({'verified_height_bounds_m':verified_height_bounds_m}
                    if verified_height_bounds_m is not None else {})
    points,uv=cloud_from_frame(frame,T_base_camera)
    table_points=points
    if table_roi_px is not None:
        roi=np.asarray(table_roi_px,float)
        height,width=frame['depth'].shape
        if (roi.shape!=(4,) or not np.isfinite(roi).all() or np.any(roi!=np.rint(roi))
                or not 0<=roi[0]<roi[2]<=width or not 0<=roi[1]<roi[3]<=height):
            raise ValueError('桌面取样区必须是图像内的整数矩形')
        selected=(uv[:,0]>=roi[0])&(uv[:,0]<roi[2])&(uv[:,1]>=roi[1])&(uv[:,1]<roi[3])
        table_points=points[selected]
    table=(dict(measured_table) if measured_table is not None else
           fit_table(table_points) if table_candidate_policy=='base_z_strip' else
           fit_table(table_points,candidate_policy=table_candidate_policy))
    if table_roi_px is not None:
        table={**table,'sampling_roi_px':list(map(int,table_roi_px)),
               'sampling_points':len(table_points),'candidate_policy':table_candidate_policy}
    n=np.array(table['normal']);above=points@n+table['offset']
    height_keep=(above>.012)&(above<.36)
    keep=height_keep.copy()
    if filter_workspace:keep&=(points[:,0]>.12)&(points[:,0]<.65)&(abs(points[:,1])<.35)
    mask_stats=None
    if object_mask is not None:
        mask=np.asarray(object_mask,bool)
        if mask.shape!=frame['depth'].shape:raise ValueError('目标掩膜与深度尺寸不一致')
        px=uv.astype(int);in_mask=mask[px[:,1],px[:,0]]
        stable=np.ones(len(points),bool)
        if 'depth_consensus_m' in frame:stable=frame['depth_consensus_m'][px[:,1],px[:,0]]>.05
        mask_stats={'workspace_points':int(keep.sum()),'target_mask_points':int((keep&in_mask).sum()),
                    'target_stable_points':int((keep&in_mask&stable).sum()),'outside_mask_rejected':int((keep&~in_mask).sum())}
        mask_stats.update(raw_target_depth_points=int(in_mask.sum()),
                          target_above_table_points=int((height_keep&in_mask).sum()),
                          workspace_filter_applied=bool(filter_workspace))
        mask_points=mask_stats['target_mask_points']
        stable_points=mask_stats['target_stable_points']
        mask_stats['stable_depth_fraction']=(float(stable_points/mask_points)
                                             if mask_points else 0.)
        mask_stats['depth_consensus_available']='depth_consensus_m' in frame
        mask_stats['minimum_stable_points']=target_depth_requirement(mask_stats)
        mask_stats['acceptance_mode']=('adaptive_sparse_depth' if
            mask_stats['minimum_stable_points']<TARGET_UNMASKED_MIN_POINTS and
            stable_points<TARGET_UNMASKED_MIN_POINTS else 'standard_depth')
        keep &= in_mask&stable
    points,uv=points[keep],uv[keep]
    minimum_points=target_depth_requirement(mask_stats)
    if len(points)<minimum_points:
        message='没有可靠的桌面上方物体深度'
        reason='target_depth_insufficient';retryable=True
        if mask_stats:
            raw=mask_stats['raw_target_depth_points']
            elevated=mask_stats['target_above_table_points']
            if not raw:message+='：目标掩膜内没有有效实测深度'
            elif not elevated:
                message+='：目标有效深度不在桌面以上 12–360 mm 高度范围内'
                reason='target_height_outside_range'
            elif filter_workspace and not mask_stats['target_mask_points']:
                message='目标深度位于固定 XY 采样工作区之外，不能据此判定机械臂不可达'
                reason='target_outside_sampling_workspace';retryable=False
            else:
                message+=f'：保留 {len(points)} 个稳定目标点，至少需要 {minimum_points} 个'
        raise BottleGeometryError(message,reason_code=reason,
            diagnostics={'points':len(points),'minimum_points':minimum_points,
                         'minimum_stable_fraction':TARGET_MIN_STABLE_FRACTION if mask_stats else None,
                         'mask_filter':mask_stats},retryable=retryable)
    graph=cKDTree(points).sparse_distance_matrix(cKDTree(points),.009,output_type='coo_matrix')
    count,labels=connected_components(graph,directed=False)
    candidates=[];rejected=[]
    for index in range(count):
        selected=labels==index
        if selected.sum()<minimum_points:continue
        pix=uv[selected];lo=pix.min(0);hi=pix.max(0);bbox=np.r_[lo,hi].astype(int).tolist()
        chosen=click is not None and np.linalg.norm(pix-np.array(click),axis=1).min()<18
        matches=[d for d in detections if d['bbox'][0]<=pix[:,0].mean()<=d['bbox'][2] and d['bbox'][1]<=pix[:,1].mean()<=d['bbox'][3]]
        if click is not None and not chosen:continue
        try:
            if min(lo)<3 or hi[0]>=frame['depth'].shape[1]-4 or hi[1]>=frame['depth'].shape[0]-4:
                raise BottleGeometryError('瓶体被画面裁切，请先退到完整观察位',
                                          reason_code='silhouette_incomplete',retryable=True)
            g=fit_bottle(points[selected],table,minimum_points,**fit_options)
            g,_=refine_silhouette(frame,T_base_camera,points[selected],g,bbox,object_mask,
                                  points if object_mask is not None else None,
                                  **height_options)
            g.update({'bbox':bbox,'selection':'click' if chosen else 'detector' if matches else 'geometry_candidate',
                      'table':table,
                      'semantic_confidence':max([d['confidence'] for d in matches],default=None),
                      'timestamp_s':float(frame['timestamp_s'])})
            candidates.append(g)
        except RuntimeError as e:rejected.append({'bbox':bbox,**geometry_failure_record(e)})
    # Preserve every formerly successful component path. Recovery applies only
    # to a single supplied semantic mask after all ordinary components failed.
    if not candidates and object_mask is not None and count>1:
        ys,xs=np.where(np.asarray(object_mask,bool))
        bbox=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())] if len(xs) else [0,0,0,0]
        chosen=click is not None and np.linalg.norm(uv-np.asarray(click),axis=1).min()<18
        matches=[d for d in detections if d['bbox'][0]<=uv[:,0].mean()<=d['bbox'][2]
                 and d['bbox'][1]<=uv[:,1].mean()<=d['bbox'][3]]
        if click is None or chosen:
            try:
                g=_fit_mask_fragments(points,labels,table,object_mask,minimum_points,**fit_options)
                g,_=refine_silhouette(frame,T_base_camera,points,g,bbox,object_mask,points,
                                      **height_options)
                g.update({'bbox':bbox,'selection':'click' if chosen else 'detector' if matches else 'geometry_candidate',
                          'table':table,'semantic_confidence':max([d['confidence'] for d in matches],default=None),
                          'timestamp_s':float(frame['timestamp_s'])})
                g['geometry_recovery']['original_component_failures']=list(rejected)
                candidates.append(g)
            except RuntimeError as e:
                rejected.append({'bbox':bbox,'recovery_attempt':'same_mask_fragments',**geometry_failure_record(e)})
    candidates.sort(key=lambda g:(g['selection']=='geometry_candidate',g['body_rms_mm']))
    return {'table':table,'objects':candidates,'rejected':rejected,'detections':list(detections),
            'point_count':len(points),'mask_filter':mask_stats,
            'body_coverage_check_enabled':bool(require_body_coverage),
            'fit_quality_check_enabled':bool(require_fit_quality)}
