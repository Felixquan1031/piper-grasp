"""Prefer views retaining measured target texture; predictions are not matches."""
import cv2
import numpy as np

import guarded_can_approach as guard


def reference_features(frame,geometry):
    """Use measured depths only; no inferred points on unseen bottle surfaces."""
    if 'depth_consensus_m' not in frame:
        return None,{'status':'unavailable','reason':'缺少多帧一致性深度'}
    mask=np.zeros(frame['color'].shape[:2],np.uint8)
    x0,y0,x1,y1=map(int,geometry['reference_roi'])
    mask[max(0,y0):min(mask.shape[0],y1),max(0,x0):min(mask.shape[1],x1)]=255
    if 'can_mask' in frame:mask=cv2.bitwise_and(mask,frame['can_mask'])
    keys=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.01).detect(frame['color'],mask)
    if not keys:return None,{'status':'unavailable','reason':'目标缺少可预测的纹理特征'}
    uv=np.array([key.pt for key in keys],np.float32)
    points=guard.points_base(uv,frame['depth_consensus_m'],frame['joint_deg'],.05)
    axis=np.asarray(geometry['axis'],float);axis=axis/np.linalg.norm(axis)
    delta=points-np.asarray(geometry['bottom_center_m']);height=delta@axis
    radial=delta-height[:,None]*axis;radius=np.linalg.norm(radial,axis=1)
    top=height>=geometry['height_m']-.010
    keep=(np.isfinite(points).all(1)&(height>.010)&(height<geometry.get('collision_height_m',geometry['height_m'])+.004)
          &(radius<geometry['radius_m']+.006)&(top|(radius>geometry['radius_m']-.006)))
    points,radial,radius,top=points[keep],radial[keep],radius[keep],top[keep]
    normals=radial/np.maximum(radius[:,None],1e-9);normals[top]=axis
    # Initial-facing points are the only known texture we can carry forward.
    camera=guard.camera(frame['joint_deg']);rays=camera[:3,3]-points
    facing=np.sum(normals*rays,axis=1)/np.maximum(np.linalg.norm(rays,axis=1),1e-9)>.15
    points,normals=points[facing],normals[facing]
    report={'status':'enabled' if len(points)>=20 else 'unavailable','source_features':len(keys),
            'measured_features':len(points),'prediction_only':True,
            'scope':'仅预测已见纹理在端点的视场和表面朝向，不保证实际匹配或未建模遮挡'}
    if len(points)<20:
        report['reason']='有可靠深度和表面朝向的已见特征少于 20 个';return None,report
    return {'points':points,'normals':normals,'shape':frame['color'].shape[:2],
            'initial_camera_axis':camera[:3,2]},report


def visibility_at(model,flange):
    camera=flange@np.asarray(guard.CAL['T_gripper_camera'])
    local=(model['points']-camera[:3,3])@camera[:3,:3]
    # projectPoints is only used on measured points in front of the camera.
    visible=(local[:,2]>.05)&(local[:,2]<.8)
    uv=np.full((len(local),2),np.nan)
    if np.any(visible):
        uv[visible]=cv2.projectPoints(local[visible],np.zeros(3),np.zeros(3),guard.K,guard.D)[0][:,0]
    h,w=model['shape']
    visible&=(uv[:,0]>=8)&(uv[:,0]<w-8)&(uv[:,1]>=8)&(uv[:,1]<h-8)
    rays=camera[:3,3]-model['points']
    facing=np.sum(model['normals']*rays,axis=1)/np.maximum(np.linalg.norm(rays,axis=1),1e-9)
    visible&=facing>.25  # Avoid retaining only grazing-angle body texture.
    turn=float(np.degrees(np.arccos(np.clip(camera[:3,2]@model['initial_camera_axis'],-1,1))))
    return {'predicted_visible_points':int(visible.sum()),'camera_axis_change_deg':turn}


def rank_candidates(candidates,frame,geometry,config,cancel=lambda:None):
    cancel();model,report=reference_features(frame,geometry)
    if model is None:return candidates,report
    ranked=[]
    for index,candidate in enumerate(candidates):
        cancel()
        grasp=candidate['T_base_flange'].copy()
        grasp[:3,3]-=config.get('grasp_standoff_m',.012)*grasp[:3,2]
        pre=grasp.copy();pre[:3,3]-=.060*pre[:3,2]
        views={'pregrasp':visibility_at(model,pre),'grasp':visibility_at(model,grasp)}
        retained=min(v['predicted_visible_points'] for v in views.values())
        angle=max(v['camera_axis_change_deg'] for v in views.values())
        view={'minimum_predicted_visible_points':retained,'source_measured_points':len(model['points']),
              'predicted_retained_fraction':retained/len(model['points']),'views':views,'prediction_only':True}
        ranked.append(((-retained,angle,index),{**candidate,'visibility_prediction':view}))
    ranked.sort(key=lambda row:row[0])
    report['candidate_count']=len(ranked)
    report['ranking']='优先保留预抓取和夹持端点均可见的已测特征；并列时优先较小视线转角'
    return [candidate for _,candidate in ranked],report
