"""Measured neighbouring bottles shared by CPU and CUDA scene models."""
import time

import numpy as np


def apply_scene_obstacle_policy(geometry,config):
    """Use the current task setting, including when resuming saved geometry."""
    result={**geometry,'scene_obstacles_enabled':bool(config.get('bottle_scene_obstacles',False))}
    if 'bottle_camera_clearance_check_enabled' in config:
        result['camera_target_collision_check_enabled']=config['bottle_camera_clearance_check_enabled']
    else:result.pop('camera_target_collision_check_enabled',None)
    if not result['scene_obstacles_enabled']:
        for name in ('scene_obstacles','neighbor_opening_sweep_m','scene_obstacle_build_seconds'):
            result.pop(name,None)
    return result


def scene_obstacles(geometry):
    if not geometry or not geometry.get('scene_obstacles_enabled',True):return []
    return geometry.get('scene_obstacles',[])


def approach_geometry(geometry,name,opening):
    """The existing parallel opening travels from closed to fully open.

    Only preparation/pregrasp can overlap that travel. Final descent starts
    after finish_approach_opening, so its target-contact policy stays intact.
    """
    if (not scene_obstacles(geometry) or not geometry.get('parallel_opening',True)
            or name=='grasp' or name.startswith('grasp_step_')):return geometry
    return {**geometry,'neighbor_opening_sweep_m':[0.,float(opening)]}


def finger_sweep_meshes(meshes,lower,upper,anchor):
    """Same full-travel convex finger envelope used by fixed observation checks."""
    import trimesh
    result={}
    for name in ('link7','link8'):
        local=np.asarray(anchor[name])[:3,:3].T
        shift_low=local@(np.asarray(lower[name])[:3,3]-np.asarray(anchor[name])[:3,3])
        shift_high=local@(np.asarray(upper[name])[:3,3]-np.asarray(anchor[name])[:3,3])
        vertices=np.asarray(meshes[name].vertices)
        result[name]=trimesh.convex.convex_hull(np.vstack([vertices+shift_low,vertices+shift_high]))
    return result


def cylinder_pose(geometry):
    axis=np.array(geometry['axis'],float)
    axis=axis/np.linalg.norm(axis)
    reference=np.eye(3)[np.argmin(abs(axis))]
    x=np.cross(reference,axis);x/=np.linalg.norm(x)
    height=float(geometry.get('collision_height_m',geometry['height_m']))
    pose=np.eye(4)
    pose[:3,:3]=np.column_stack([x,np.cross(axis,x),axis])
    pose[:3,3]=np.asarray(geometry['bottom_center_m'],float)+axis*height/2
    return pose,height


def _observed_envelope(points,table):
    """Enclose measured material when occlusion prevents a complete fit.

    No target radius or nominal bottle height is copied into an unseen bottle.
    The fallback describes observed material; hidden geometry remains unknown.
    """
    normal=np.array(table['normal'],float);normal/=np.linalg.norm(normal)
    heights=points@normal+float(table['offset'])
    points=points[heights>.012];heights=heights[heights>.012]
    if not len(points):raise RuntimeError('邻瓶缺少桌面上方的有效实测深度，无法构建独立障碍物')
    reference=np.eye(3)[np.argmin(abs(normal))]
    x=np.cross(reference,normal);x/=np.linalg.norm(x);y=np.cross(normal,x)
    local=points@np.column_stack([x,y])
    center=(local.min(0)+local.max(0))/2
    radius=float(np.linalg.norm(local-center,axis=1).max())
    height=float(heights.max())
    if radius<=0 or height<=0:raise RuntimeError('邻瓶实测深度不能形成三维障碍物')
    bottom=x*center[0]+y*center[1]-float(table['offset'])*normal
    return {'bottom_center_m':bottom.tolist(),'axis':normal.tolist(),
            'radius_m':radius,'height_m':height,'collision_height_m':height,
            'model_source':'observed_depth_cylinder_envelope',
            'hidden_geometry_reconstructed':False,'measured_points':len(points)}


def build_bottle_obstacles(frame,objects,masks_path,selected_key,target,*,
                           transform,cancel=lambda:None):
    """Fit each other instance independently using the same measured table."""
    from bottle_perception import cloud_from_frame,measure_scene
    started=time.monotonic();obstacles=[]
    neighbours=[obj for obj in objects if obj['mask_key']!=selected_key]
    fallback_cloud=None
    with np.load(masks_path,allow_pickle=False) as masks:
        for index,obj in enumerate(neighbours):
            cancel();mask=np.asarray(masks[obj['mask_key']],bool)
            if mask.shape!=frame['depth'].shape:raise ValueError('邻瓶掩膜与深度尺寸不一致')
            rejection=None
            try:
                measured=measure_scene(frame,transform,
                    [{'bbox':obj['bbox'],'confidence':obj['score']}],object_mask=mask,
                    measured_table=target['table'],filter_workspace=False)
                if len(measured['objects'])!=1:
                    raise RuntimeError(str(measured.get('rejected',[])))
                geometry=measured['objects'][0]
                model={key:geometry[key] for key in
                       ('bottom_center_m','axis','radius_m','height_m')}
                model['collision_height_m']=geometry.get('collision_height_m',geometry['height_m'])
                model['model_source']='verified_rgbd_cylinder'
            except RuntimeError as error:
                rejection=str(error)
                if fallback_cloud is None:fallback_cloud=cloud_from_frame(frame,transform,stride=1)
                points,pixels=fallback_cloud;pixels=pixels.astype(int)
                model=_observed_envelope(points[mask[pixels[:,1],pixels[:,0]]],target['table'])
            model.update(id='bottle_'+str(obj.get('id',index+1)),
                detection_id=str(obj.get('id',index+1)),mask_key=obj['mask_key'],
                bbox=list(map(int,obj['bbox'])),timestamp_s=float(frame['timestamp_s']))
            if rejection is not None:model['complete_fit_rejection']=rejection
            obstacles.append(model)
    return {'obstacles':obstacles,'obstacle_count':len(obstacles),
            'selected_mask_key':selected_key,'coordinate_frame':'base_link',
            'build_seconds':time.monotonic()-started,'source':'current_rgbd_instances'}
