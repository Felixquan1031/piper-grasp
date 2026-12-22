"""Independent RGB-D verification of viewing movements using the background."""
import cv2
import numpy as np
import guarded_can_approach as guard


def check_view_motion(before,after,q,minimum_flow_px=1.,wide_motion=False):
    a=cv2.cvtColor(before['color'],cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(after['color'],cv2.COLOR_BGR2GRAY)
    mask=np.zeros_like(a);mask[80:345,40:808]=255
    # Larger motions leave fewer common features. Detect more candidates, but
    # keep the same reverse tracking, spatial coverage and metric error gates.
    points=cv2.goodFeaturesToTrack(a,500 if wide_motion else 250,.005 if wide_motion else .01,7,mask=mask)
    if points is None or len(points)<20:raise RuntimeError('观察运动缺少足够桌面特征')
    moved,ok,_=cv2.calcOpticalFlowPyrLK(a,b,points,None)
    if moved is None:raise RuntimeError('桌面特征跟踪失败')
    back,reverse,_=cv2.calcOpticalFlowPyrLK(b,a,moved,None)
    if back is None:raise RuntimeError('桌面特征反向跟踪失败')
    take=ok.ravel().astype(bool)&reverse.ravel().astype(bool)&(np.linalg.norm(back-points,axis=2).ravel()<.5)
    pa,pb=points[take,0],moved[take,0]
    if len(pa)<20:raise RuntimeError('可靠桌面特征不足')
    A=guard.points_base(pa,before['depth_consensus_m'],before['joint_deg'],.05)
    B=guard.points_base(pb,after['depth_consensus_m'],q,.05)
    valid=np.isfinite(A).all(1)&np.isfinite(B).all(1)
    A,B,pa,pb=A[valid],B[valid],pa[valid],pb[valid]
    if len(A)<20 or np.any(np.ptp(pa,axis=0)<[160,100]):
        raise RuntimeError('桌面特征的有效深度或空间覆盖不足')
    tc=guard.camera(q);pc=(A-tc[:3,3])@tc[:3,:3]
    predicted=cv2.projectPoints(pc,np.zeros(3),np.zeros(3),guard.K,guard.D)[0][:,0]
    pixel_error=np.linalg.norm(predicted-pb,axis=1)
    observed_rays=cv2.undistortPoints(pb[:,None],guard.K,guard.D)[:,0]
    ray_error=np.linalg.norm(observed_rays-pc[:,:2]/pc[:,2,None],axis=1)*pc[:,2]*1000
    base_error=np.linalg.norm(A-B,axis=1)*1000
    flow=np.linalg.norm(pb-pa,axis=1)
    predicted_flow=np.linalg.norm(predicted-pa,axis=1)
    report={'matched_points':len(A),'median_error_mm':float(np.median(base_error)),
            'p90_error_mm':float(np.percentile(base_error,90)),
            'median_pixel_error':float(np.median(pixel_error)),
            'p90_pixel_error':float(np.percentile(pixel_error,90)),
            'median_ray_error_mm':float(np.median(ray_error)),
            'p90_ray_error_mm':float(np.percentile(ray_error,90)),
            'measured_flow_px':float(np.median(flow)),
            'predicted_flow_px':float(np.median(predicted_flow)),
            'feature_bounds_px':np.r_[pa.min(0),pa.max(0)].tolist()}
    if (report['median_error_mm']>2.5 or report['p90_error_mm']>8 or
        report['median_ray_error_mm']>2.5 or report['p90_ray_error_mm']>8 or
        report['predicted_flow_px']<minimum_flow_px or report['measured_flow_px']<minimum_flow_px or
        report['median_pixel_error']>.5*report['measured_flow_px']):
        raise RuntimeError('桌面图像运动与关节预测不一致：'+str(report))
    report['passed']=True
    return report
