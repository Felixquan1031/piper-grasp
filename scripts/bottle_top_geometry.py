"""Estimate a visible circular top rim, independently of a flat lid depth model.

Only used for approximately upright, axially symmetric drink containers. A pull
tab, recessed lid, or neck is not a set of equal-height cap samples. RGB rays and
the measured body axis constrain the rim; depth must corroborate it. No hardware.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares


def estimate_depth_cap(points,geometry):
    """Measure a raised screw-cap plane that is disconnected from the body.

    Transparent bottle necks often split the depth cloud into a lower body and
    an upper cap component.  Body fitting must keep using only the connected
    straight-wall component, while this check may use all stable depth points
    inside the already selected semantic bottle mask.  The uppermost support
    still has to form a broad, repeatable plane; a few flying pixels cannot
    authorize a height estimate.
    """
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1:]!=(3,) or not np.isfinite(points).all():
        raise ValueError('旋盖深度点必须是有限的三维坐标')
    bottom=np.asarray(geometry['bottom_center_m'],float)
    axis=np.asarray(geometry['axis'],float);axis/=np.linalg.norm(axis)
    radius=float(geometry['radius_m']);body_height=float(geometry['height_m'])
    delta=points-bottom;along=delta@axis
    radial_vectors=delta-np.outer(along,axis)
    radial=np.linalg.norm(radial_vectors,axis=1)
    # A separate cap is only considered well above the observed straight-wall
    # component and near the bottle axis.  This prevents shoulder/label points
    # from being promoted to a top plane.
    minimum_height=max(body_height+.035,.100)
    central=(radial<radius*.50)&(along>minimum_height)&(along<.36)
    values=along[central]
    if len(values)<20:
        raise RuntimeError('旋盖顶部中心深度不足 20 点')
    ceiling=float(np.percentile(values,98))
    plane=central&(along>ceiling-.004)
    heights=along[plane]
    if len(heights)<15:
        raise RuntimeError('旋盖最高平面深度不足 15 点')
    median=float(np.median(heights))
    scatter=float(np.median(abs(heights-median))*1.4826)
    if scatter>.0025 or np.ptp(heights)>.006:
        raise RuntimeError('旋盖最高深度不是稳定平面')
    if median-body_height<.040:
        raise RuntimeError('旋盖平面未与已测直筒段可靠分离')
    # Require two-dimensional support on the cap, not a depth streak along one
    # image row.  The basis is constructed in the plane normal to the bottle.
    reference=np.array([0.,1.,0.]) if abs(axis[1])<.9 else np.array([1.,0.,0.])
    e1=np.cross(axis,reference);e1/=np.linalg.norm(e1);e2=np.cross(axis,e1)
    support=np.c_[radial_vectors[plane]@e1,radial_vectors[plane]@e2]
    spans=np.ptp(support,axis=0)
    if np.min(spans)<.008:
        raise RuntimeError('旋盖顶部深度只形成窄条，二维覆盖不足')
    height=median+.0015
    uncertainty=max(.002,2*scatter)
    collision_height=max(height+uncertainty,ceiling+.003)
    return {'method':'semantic_mask_depth_cap','height_m':height,
            'collision_height_m':float(collision_height),
            'cap_points':int(len(heights)),'candidate_points':int(len(values)),
            'cap_scatter_mm':scatter*1000,'cap_height_median_m':median,
            'height_uncertainty_mm':uncertainty*1000,
            'support_spans_mm':(spans*1000).tolist(),
            'support_radius_m':float(np.percentile(radial[plane],95))}


def estimate_round_top(frame,T_base_camera,foreground,points,geometry):
    mask=np.asarray(foreground,bool);h,w=frame['depth'].shape
    if mask.shape!=(h,w):raise ValueError('顶部掩膜与相机图像尺寸不一致')
    ys,xs=np.where(mask)
    if len(xs)<100:raise RuntimeError('顶部轮廓不足')
    x0,x1=int(xs.min()),int(xs.max());y0,y1=int(ys.min()),int(ys.max())
    if x0<3 or x1>=w-3 or y0<3 or y1>=h-3:raise RuntimeError('目标轮廓被裁切，不能估计顶部')
    columns=np.arange(x0+4,x1-3)
    top=np.array([np.flatnonzero(mask[:,x])[0] if mask[:,x].any() else h for x in columns])
    # Keep the upper contour, excluding shoulder/body edges and side tangencies.
    keep=top<=y0+.12*(y1-y0)
    pixels=np.c_[columns[keep],top[keep]].astype(float)
    if len(pixels)<24 or np.ptp(pixels[:,0])<20 or np.max(np.diff(pixels[:,0]))>3:
        raise RuntimeError('连续顶部圆弧不足，需完整看到瓶盖/罐口轮廓')
    bottom=np.asarray(geometry['bottom_center_m']);axis=np.asarray(geometry['axis']);axis=axis/np.linalg.norm(axis)
    origin=T_base_camera[:3,3];radius=geometry['radius_m']
    rays=np.c_[cv2.undistortPoints(pixels[:,None],frame['camera_matrix'],frame['distortion']).reshape(-1,2),np.ones(len(pixels))]@T_base_camera[:3,:3].T
    cosine=rays@axis
    if np.any(cosine>=-.12):raise RuntimeError('观察角度过平，顶部高度不可可靠观测')
    def radial(height):
        distance=((bottom-origin)@axis+height)/cosine
        return np.linalg.norm(origin+distance[:,None]*rays-(bottom+height*axis),axis=1)
    maximum_height=min(.36,float((origin-bottom)@axis)-.020)
    if maximum_height<=.056:raise RuntimeError('相机未位于可观测顶部的高度')
    bounds=([.055,.005],[maximum_height,1.05*radius])
    # Height/radius has a second numerical basin where the fitted rays land
    # on the opposite arc. Seed globally in height instead of relying on the
    # provisional depth maximum to pick a basin.
    grid=np.linspace(.0551,maximum_height-.0001,300)
    all_radii=np.array([radial(height) for height in grid])
    medians=np.median(all_radii,axis=1)
    scores=np.mean((all_radii-medians[:,None])**2,axis=1)
    scores[(medians<=.005)|(medians>=radius*1.05)]=np.inf
    if not np.isfinite(scores).any():raise RuntimeError('顶部圆弧没有合理尺寸解')
    best=int(np.argmin(scores));seed=[grid[best],medians[best]]
    def fit_rows(selected):
        return least_squares(lambda v:(radial(v[0])-v[1])[selected],seed,bounds=bounds,
                             loss='soft_l1',f_scale=.0005,max_nfev=120)
    fit=fit_rows(np.ones(len(pixels),bool));height,top_radius=fit.x
    seed=fit.x
    errors=radial(height)-top_radius
    rms=float(np.sqrt(np.mean(errors**2)))
    inliers=abs(errors)<.002
    if not fit.success or inliers.mean()<.8 or rms>.0015 or top_radius>=radius*1.049 or height<=.056 or height>=.359:
        raise RuntimeError('顶部不符合可观测圆形轮廓，不能套用圆口模型')
    # A narrow/straight arc can fit many heights. Require both sufficient arc
    # curvature and agreement when independently fitting either side.
    ray_points=origin+(((bottom-origin)@axis+height)/cosine)[:,None]*rays
    directions=(ray_points-(bottom+height*axis))/np.maximum(radial(height)[:,None],1e-9)
    arc=float(np.degrees(np.arccos(np.clip(directions[0]@directions[-1],-1,1))))
    halves=[pixels[:,0]<=np.median(pixels[:,0]),pixels[:,0]>=np.median(pixels[:,0])]
    partial=[fit_rows(part) for part in halves]
    split_spread=float(np.ptp([p.x[0] for p in partial]))
    if arc<70 or any(not p.success for p in partial) or split_spread>.002:
        raise RuntimeError('顶部两侧轮廓给出的高度不一致或圆弧过短')
    # Uncertainty includes a full image-row quantization interval, not only
    # least-squares scatter from many correlated mask pixels.
    jac=fit.jac
    if np.linalg.matrix_rank(jac)<2:raise RuntimeError('顶部高度拟合退化')
    covariance=np.linalg.pinv(jac.T@jac)*max(rms,.0005)**2
    distance=float(np.linalg.norm(bottom+height*axis-origin))
    row_size=distance/frame['camera_matrix'][1,1]
    uncertainty=max(.0015,2*np.sqrt(covariance[0,0])+row_size,split_spread)
    if uncertainty>.003:raise RuntimeError('顶部轮廓高度不确定度超过 3 mm')
    delta=np.asarray(points)-bottom;along=delta@axis
    radial_distance=np.linalg.norm(delta-np.outer(along,axis),axis=1)
    # The body wall directly below the rim is not a lid sample. Restrict the
    # corroborating depth to the fitted opening interior, not the body radius.
    nearby=(radial_distance<top_radius*.8)&(along>height-.020)&(along<height+.020)
    heights=along[nearby]
    if len(heights)<30 or np.count_nonzero(abs(heights-height)<.003)<15:
        raise RuntimeError('顶部轮廓缺少邻近深度支持，不能仅凭 RGB 放行')
    median_gap=float(abs(np.median(heights)-height))
    envelope=along[(radial_distance<radius+.004)&(along>height-.020)]
    upper=float(np.percentile(envelope,98))
    # Lower lid/neck points need not be coplanar. Large unmodelled protrusions
    # or a systematically displaced depth surface must still stop the pipeline.
    above=along[(radial_distance<radius+.004)&(along>height+.008)]
    if median_gap>.006 or upper>height+.006 or len(above)>=5:
        raise RuntimeError('顶部轮廓与深度范围不一致，存在突出物或深度偏差')
    collision_height=max(height+uncertainty,upper)+.002
    return {'method':'rgb_round_rim_with_depth_support','height_m':float(height),
            'collision_height_m':float(collision_height),'top_radius_m':float(top_radius),
            'height_uncertainty_mm':float(uncertainty*1000),'rim_rms_mm':rms*1000,
            'rim_inlier_fraction':float(inliers.mean()),'rim_arc_deg':arc,
            'split_height_spread_mm':split_spread*1000,'depth_points':len(heights),
            'depth_median_gap_mm':median_gap*1000,'depth_upper_m':upper,
            'rim_pixels':pixels.tolist()}
