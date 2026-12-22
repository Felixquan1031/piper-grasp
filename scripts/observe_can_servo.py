"""RGB-D can geometry for local visual servoing. This module sends no commands."""
import time
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from guarded_can_approach import frame, camera, K, D, vision_check


def apply_cap_mask(f,q,geometry):
    """Exclude the fingers from object-motion evidence during grip/lift tests."""
    y,x=np.mgrid[0:530:2,0:848:2];uv=np.c_[x.ravel(),y.ravel()].astype(np.float32)
    xy=cv2.undistortPoints(uv[:,None],K,D).reshape(-1,2)
    pc=np.c_[xy,np.ones(len(xy))]*f['depth'][y,x].reshape(-1,1)
    t=camera(q);pb=pc@t[:3,:3].T+t[:3,3]
    axis=np.array(geometry['axis']);delta=pb-geometry['top_center_m'];along=delta@axis
    radial=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    support=(pc[:,2]>float(geometry.get('minimum_depth_m',.08)))&(radial<geometry['radius_m']*.8)&(abs(along)<.009)
    if support.sum()<200:raise RuntimeError('Can lid interior is not sufficiently visible')
    f['can_mask']=cv2.erode(cv2.resize(support.reshape(y.shape).astype(np.uint8)*255,(848,530),interpolation=cv2.INTER_NEAREST),np.ones((3,3),np.uint8))


def track(f,q,seed,limits_mm=(1.,2.5)):
    """Track a previously measured rigid can after its body leaves the image."""
    with np.load(seed['tracking_anchor_npz']) as z:reference={k:z[k].copy() for k in z.files}
    anchor=json.loads(Path(seed['tracking_anchor_geometry']).read_text())
    check=vision_check(reference,f,q,anchor['reference_roi'])
    if check['centered_median_mm']>limits_mm[0] or check['centered_p90_mm']>limits_mm[1]:
        raise RuntimeError('Tracked object features are not rigidly consistent')
    bias=np.array(check['median_bias_xyz_mm'])/1000
    if np.linalg.norm(bias)>.008:raise RuntimeError('Tracking correction exceeds inspected local region')
    top=np.array(anchor['top_center_m'])+bias;axis=np.array(anchor['axis']);radius=anchor['radius_m']
    root=np.array(seed.get('tracking_root_top_center_m',anchor['top_center_m']))
    if np.linalg.norm(top-root)>.008:raise RuntimeError('Accumulated tracking correction exceeds local region')
    y,x=np.mgrid[0:530:2,0:848:2];uv=np.c_[x.ravel(),y.ravel()].astype(np.float32)
    xy=cv2.undistortPoints(uv[:,None],K,D).reshape(-1,2)
    pc=np.c_[xy,np.ones(len(xy))]*f['depth'][y,x].reshape(-1,1)
    t=camera(q);pb=pc@t[:3,:3].T+t[:3,3];delta=pb-top;along=delta@axis
    radial=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    minimum=float(seed.get('minimum_depth_m',.08))
    support=(pc[:,2]>minimum)&(pc[:,2]<.65)&(radial<radius+.004)&(along>-.14)&(along<.004)
    selected=uv[support]
    if len(selected)<200:raise RuntimeError('Tracked object has too little depth support')
    lo=np.maximum([0,0],np.floor(selected.min(0)-3)).astype(int)
    hi=np.minimum([848,530],np.ceil(selected.max(0)+3)).astype(int)
    f['can_mask']=cv2.erode(cv2.resize(support.reshape(y.shape).astype(np.uint8)*255,(848,530),interpolation=cv2.INTER_NEAREST),np.ones((5,5),np.uint8))
    f['minimum_depth_m']=minimum
    result=dict(anchor)
    result.update({k:seed[k] for k in ['tracking_anchor_npz','tracking_anchor_geometry']})
    result.update({'top_center_m':top.tolist(),'joint_deg':np.asarray(q).tolist(),
                   'timestamp_s':float(f['timestamp_s']),'shape_measurement_time':anchor.get('shape_measurement_time',anchor['timestamp_s']),
                   'tracking_root_top_center_m':root.tolist(),
                   'pose_source':'anchored_rgbd_features','tracking_report':check,
                   'tracking_limits_mm':list(limits_mm),
                   'reference_roi':[*lo.tolist(),*hi.tolist()],'minimum_depth_m':minimum})
    return result


def capture():
    frames=[]
    for _ in range(5):
        frames.append(frame());time.sleep(.12)
    f=frames[-1]
    f['depth']=np.median([x['depth'] for x in frames],axis=0)
    return f


def observe(f,q,seed):
    if seed.get('tracking_anchor_npz'):return track(f,q,seed)
    y,x=np.mgrid[0:530:2,0:848:2]
    uv=np.c_[x.ravel(),y.ravel()].astype(np.float32)
    xy=cv2.undistortPoints(uv[:,None],K,D).reshape(-1,2)
    pc=np.c_[xy,np.ones(len(xy))]*f['depth'][y,x].reshape(-1,1)
    t=camera(q);pb=pc@t[:3,:3].T+t[:3,3]
    top=np.array(seed['top_center_m']);radius=seed['radius_m']
    axis=np.array(seed.get('axis',[0.,0.,1.]),dtype=float);axis/=np.linalg.norm(axis)
    delta=pb-top;along=delta@axis
    radial=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    minimum=float(seed.get('minimum_depth_m',.08))
    valid=(pc[:,2]>minimum)&(pc[:,2]<.65)
    take=valid&(abs(radial-radius)<.010)&(along>-.105)&(along<-.025)
    pts=pb[take]
    if len(pts)<150:raise RuntimeError('Too little visible can body for geometry')
    slope=axis[:2]/axis[2]
    lock_axis=bool(seed.get('lock_axis',False))
    def body_res(v,cloud=pts):
        direction=axis.copy() if lock_axis else np.r_[v[2:],1.]
        direction/=np.linalg.norm(direction)
        d=cloud-np.r_[v[:2],top[2]]
        return np.linalg.norm(d-np.outer(d@direction,direction),axis=1)-radius
    start=top[:2].copy() if lock_axis else np.r_[top[:2],slope]
    spread=np.percentile(pts[:,2],90)-np.percentile(pts[:,2],10)
    angular_bound=.10 if spread>.035 else .015
    bound=np.array([.010,.010]) if lock_axis else np.array([.010,.010,angular_bound,angular_bound])
    fit=least_squares(body_res,start,bounds=(start-bound,start+bound),loss='soft_l1',f_scale=.001)
    raw_rms=float(np.sqrt(np.mean(fit.fun**2))*1000)
    # Metal-print patches can produce coherent, incorrect depth. Require a
    # large metric consensus and a stable center; never count rejected depth
    # as evidence of an accurate fit.
    inliers=abs(fit.fun)<.003
    fraction=float(inliers.mean())
    if fraction<.75:raise RuntimeError(f'Can depth consensus only {fraction:.1%}')
    fit=least_squares(lambda v:body_res(v,pts[inliers]),fit.x,bounds=(start-bound,start+bound),loss='soft_l1',f_scale=.001)
    rms=float(np.sqrt(np.mean(fit.fun**2))*1000)
    if rms>1.5:raise RuntimeError(f'Can consensus RMS {rms:.2f} mm')
    rng=np.random.default_rng(42);fits=[];cloud=pts[inliers]
    for _ in range(12):
        sample=cloud[rng.integers(0,len(cloud),len(cloud))]
        boot=least_squares(lambda v:body_res(v,sample),fit.x,bounds=(start-bound,start+bound),loss='soft_l1',f_scale=.001)
        fits.append(boot.x[:2])
    center_std=np.std(fits,axis=0)*1000
    if max(center_std)>.7:raise RuntimeError('Can center estimate is unstable')
    direction=axis.copy() if lock_axis else np.r_[fit.x[2:],1.]
    direction/=np.linalg.norm(direction)
    anchor=np.r_[fit.x[:2],top[2]]
    delta=pb-anchor;along=delta@direction
    radial=np.linalg.norm(delta-np.outer(along,direction),axis=1)
    cap=valid&(radial<radius*.60)&(abs(along)<.016)
    if cap.sum()<60:raise RuntimeError('Too little reliable cap depth')
    heights=along[cap]
    height=float(np.median(heights))+.0015 # Rim approximately 1.5 mm above central lid.
    scatter=float(np.median(abs(heights-np.median(heights)))*1.4826*1000)
    if scatter>3:raise RuntimeError(f'Cap depth scatter {scatter:.2f} mm')
    top=anchor+height*direction
    # Body/cap mask is recomputed from the measured object, not the background.
    delta=pb-top;along=delta@direction
    radial=np.linalg.norm(delta-np.outer(along,direction),axis=1)
    support=valid&(radial<radius+.004)&(along>-.14)&(along<.003)
    mask_points=uv[support]
    if len(mask_points)<200:raise RuntimeError('Insufficient object support')
    lo=np.maximum([0,0],np.floor(mask_points.min(axis=0)-3)).astype(int)
    hi=np.minimum([848,530],np.ceil(mask_points.max(axis=0)+3)).astype(int)
    f['can_mask']=cv2.erode(cv2.resize(support.reshape(y.shape).astype(np.uint8)*255,(848,530),interpolation=cv2.INTER_NEAREST),np.ones((5,5),np.uint8))
    f['minimum_depth_m']=minimum
    return {'top_center_m':top.tolist(),'radius_m':radius,'axis':direction.tolist(),
            'lock_axis':lock_axis,'axis_source':'earlier_wide_body_observation' if lock_axis else 'current_body_depth',
            'minimum_depth_m':minimum,
            'tcp_reference_m':seed.get('tcp_reference_m',[0.,0.,.120]),
            'gripper_offset_m':seed.get('gripper_offset_m',[0.,0.,0.]),
            'body_rms_mm':rms,'raw_body_rms_mm':raw_rms,'depth_consensus_fraction':fraction,
            'center_bootstrap_std_mm':center_std.tolist(),'body_points':len(pts),'cap_scatter_mm':scatter,
            'cap_points':int(cap.sum()),'reference_roi':[*lo.tolist(),*hi.tolist()],
            'joint_deg':np.asarray(q).tolist(),'timestamp_s':float(f['timestamp_s'])}
