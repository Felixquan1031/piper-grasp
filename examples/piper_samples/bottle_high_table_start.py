"""Single high-table pick. Use bottle_pick's camera, planner and controller."""
from piper_gripper.channel import telemetry
import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import bottle_pick as bp
from piper_gripper import resume as jaw
import bottle_high_table as ht
import bottle_perception as perception
import bottle_active_surface as active
from bottle_high_table_geometry import (VIEW, Check, LOW, require, read_frame,
    component_key, small_low_patch, reviewed_return_index, check_observation_finish, near_table_rows,
    registration, matched_points, InsufficientBottleMatches, RegistrationShiftExceeded,
    label_geometry, red_pixels, fit_cap, verify_cap)
from grasp_ipc import write_json
from high_table_task import stage, read_task, stopped_at, boot_id

LOOK=VIEW-np.array([0.,0.,0.,0.,1.70,0.])


def configuration(original,speed,*,return_speed=None,look_lift_speed=None):
    from bottle_resume_release import FIXED_TRANSFER_MAX_SPEED_PERCENT
    # A fresh pick inherits the same config as the original bottle controller.
    # Historical recovery settings must not leak into the normal GPU path.
    c=copy.deepcopy(original)
    require(type(speed) is int and 1<=speed<=bp.MAX_JOINT_SPEED_PERCENT,'高桌接近速度超出原项目范围')
    limit=min(original['bottle_transfer']['speed_percent'],FIXED_TRANSFER_MAX_SPEED_PERCENT)
    if return_speed is None:
        return_speed=min(speed,limit)
    require(type(return_speed) is int and 1<=return_speed<=limit,'高桌返回速度超出标定转运速度范围')
    c['lift_speed_percent']=min(speed,original['lift_speed_percent'])
    if look_lift_speed is not None:
        require(type(look_lift_speed) is int and 1<=look_lift_speed<=speed,
                '高桌补拍和抬升速度应在 1% 到本次接近速度之间')
        c['lift_speed_percent']=look_lift_speed
        c['bottle_active_perception']['speed_percent']=look_lift_speed
    c['bottle_transfer']['speed_percent']=return_speed
    # Keep the calibrated viewing direction for the second RGB-D image.
    # These are ranking preferences, not additional acceptance thresholds.
    c.update(bottle_target_selection='single',bottle_parallel_open=False,
             align_grasp_to_bottle_axis=True,preferred_grasp_pitch_deg=0,
             preferred_grasp_height_m=c['grasp_height_range_m'][1])
    return c


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1., 1.))))


def plane_axes(normal):
    z = np.asarray(normal, float)
    require(z.shape == (3,) and np.isfinite(z).all() and abs(np.linalg.norm(z)-1) < 1.e-6
            and z[2] > .95, '桌面法向无效')
    x = np.cross([0., 1., 0.], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def estimate_plane(points):
    # A height prior from the independently observed table. Preserve 2.5 mm inliers,
    # 2 mm RMS and 30% support. No fake origin shift in base-frame collision checks.
    require(len(points) >= 500 and np.isfinite(points).all(), '桌面有效深度不足')
    rng = np.random.default_rng(41)
    p = points if len(points) <= 6500 else points[rng.choice(len(points), 6500, replace=False)]
    best, count = None, 0
    for _ in range(1250):
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b-a, c-a)
        norm = np.linalg.norm(n)
        if norm < 1.e-7:
            continue
        n = n/norm if n[2] > 0 else -n/norm
        if n[2] < .95:
            continue
        sel = abs(p @ n - n @ a) < .0025
        if sel.sum() > count:
            best, count = sel, int(sel.sum())
    require(count >= 100 and count / len(p) >= .30, '桌面初始支持不足')
    for _ in range(12):
        cloud = p[best]
        center = cloud.mean(axis=0)
        axes = np.linalg.svd(cloud-center, full_matrices=False)[2]
        n = axes[-1] if axes[-1, 2] > 0 else -axes[-1]
        offset = float(-n @ center)
        best = abs(p @ n + offset) < .0025
        require(best.sum() >= 100 and best.mean() >= .30, '平面内点不足')
    spans = np.sort(np.ptp(np.percentile((cloud-center) @ axes[:2].T, [5,95], axis=0),axis=0))
    rms = float(np.sqrt(np.mean((cloud @ n + offset)**2)) * 1000)
    require(rms <= 2 and spans[0] >= .04 and spans[1] >= .10, '平面覆盖或残差不合格')
    return dict(normal=n.tolist(), offset=offset, rms_mm=rms, points=len(cloud),
                candidate_points=len(p), inlier_fraction=len(cloud)/len(p),
                support_spans_m=spans.tolist(), tilt_deg=angle(n,[0.,0.,1.]))


def rim(frame, cam, table):
    # Only the lower/front arc is fully visible. The back of the collision volume
    # is unbounded; use the nearest tangent of the measured arc, never a guessed back edge.
    n = np.asarray(table['normal'])
    axes = plane_axes(n)
    hsv = cv2.cvtColor(frame['color'], cv2.COLOR_BGR2HSV)
    white = ((hsv[:,:,1] < 80) & (hsv[:,:,2] > 140)).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    require(contours, '未找到白色圆桌')
    edge = max(contours, key=cv2.contourArea).reshape(-1,2)
    x, y = edge.T
    dark = ((hsv[:,:,2]<85)&(hsv[:,:,1]<145)).astype('uint8')
    dark[:365]=0
    dark = cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((9,9),np.uint8))
    _,labels,regions,_=cv2.connectedComponentsWithStats(dark)
    fingers=[i for i,(u,v,w,h,a) in enumerate(regions) if i and a>1500 and v+h>518]
    occluded = cv2.dilate(np.isin(labels,fingers).astype('uint8'),np.ones((31,31),np.uint8))
    pixels = edge[(occluded[y,x]==0) & (x>6) & (x<841) & (y>195) & (y<462)]
    require(len(pixels) > 440 and np.ptp(pixels[:,0]) > 480, '桌沿可见范围不足')
    ray = cv2.undistortPoints(pixels.astype(float).reshape(-1,1,2),
                              frame['camera_matrix'], frame['distortion']).reshape(-1,2)
    ray = np.c_[ray,np.ones(len(ray))] @ cam[:3,:3].T
    origin = cam[:3,3]
    require(np.max(ray @ n) < -.12, '桌沿视线不可靠')
    xyz = origin - ((n @ origin + table['offset'])/(ray @ n))[:,None]*ray
    uv = xyz @ axes[:2].T
    fit = least_squares(lambda v: np.linalg.norm(uv-v[:2],axis=1)-v[2],
                        [0.,-1.,.55], loss='soft_l1', f_scale=.003)
    center = axes.T @ np.r_[fit.x[:2],-table['offset']]
    radius = float(fit.x[2])
    error = float(np.percentile(abs(fit.fun),95))
    near_y = float(center[1] + radius*np.linalg.norm(axes[:2,1]))
    require(fit.success and radius>0 and error <= .005 and
            abs(near_y - np.max(xyz[:,1])) <= .012,
            '当前画面无法复核圆桌近沿')
    return dict(center_m=center.tolist(), radius_m=radius, near_y_m=near_y,
                p95_mm=1000*error, guard_y_m=near_y+.040)


class ViewVolume:
    """Before segmentation keep all links outside the entire tabletop half space."""
    def __init__(self,frame,recovery=False,*,obstacles=True):
        q=frame['joint_deg']
        require(max(abs(q-VIEW))<.30 or max(abs(q-LOOK))<.30 or (recovery and max(abs(q-LOOK))<7),'仅支持 1 号位或其补拍位')
        cam=bp.guard.camera(q)
        points,uv=perception.cloud_from_frame(frame,cam,stride=2)
        x,y=uv.astype(int).T
        plane=estimate_plane(points[(x>220)&(x<735)&((x<350)|(x>570))&(y>184)&(y<315)])
        self.edge=rim(frame,cam,plane)
        self.front=self.edge['guard_y_m']
        inside=(abs(points[:,0])<.16)&(points[:,2]>.19)&(points[:,2]<.52)&(y<370)
        self.near_points=points[inside & (points[:,1]>self.front)] if obstacles else ()
        self.nearest=np.inf

    def collides_vertices(self,vertices,collision_object=None):
        gap=vertices[:,1].min()-self.front
        self.nearest=min(self.nearest,gap)
        return not np.isfinite(vertices).all() or gap<.02 or vertices[:,2].min()<.015


def view_plan(frame,c,cancel,*,recovery=None):
    from go_zero import make_home_scene
    import fcl
    volume=ViewVolume(frame,recovery is not None,obstacles=c.get('bottle_scene_obstacles',False))
    scene=make_home_scene(c['actual_max_opening_m'],volume)
    # Check even isolated close points against all swept meshes. The
    # tabletop half space alone cannot model returns in front of its rim.
    obstacles=[fcl.CollisionObject(fcl.Sphere(.010),fcl.Transform(np.eye(3),p))
               for p in volume.near_points]
    q=frame['joint_deg']
    target=q.copy()
    if max(abs(q-VIEW))<.30:
        target[4]=LOOK[4]
    if recovery is not None:target=np.asarray(recovery)
    require(max(abs(target-q))<=(2 if recovery is None else 7) and max(abs(target-LOOK))<.30,'补拍超过已复核范围')
    def checked(actual):
        cancel()
        # Check the measured pose against the same scene as the planned sweep.
        bp.check_targets(np.rint(actual*1000).astype(int).tolist())
        info=scene.check(actual)
        require(all(fcl.distance(o,m)>=.020 for o in obstacles
                    for m in [*scene.objects.values(),scene.camera_object]),
                '补拍时近距离深度点靠近机械臂或相机')
        require(not info['problems'],'补拍扫掠检查未通过 '+str(info['problems']))
        require(all(fcl.distance(scene.camera_object,obj)>0 for name,obj in scene.objects.items()
                    if name!='gripper_base'),'补拍相机与活动部件间隙不足')
    for point in (bp.segment(q,target,spacing=.10) if not np.array_equal(q,target) else [q]):
        checked(point)
    return checked,target,dict(start=q.tolist(),target=target.tolist(),edge=volume.edge,
                               min_clearance_to_guard_mm=float(1000*volume.nearest))


from piper_gripper.resume import unloaded


def stationary_start(arm,anchor,holding=None):
    return ht.stationary_window(arm,'start',lambda:_stationary_start(arm,anchor,holding))


def _stationary_start(arm,anchor,holding):
    """Check a stationary window, with the same wrist noise model as capture."""
    from grasp_engine import joint_window_stable
    rows=[]
    stamps=set()
    deadline=time.monotonic()+1.5
    while time.monotonic()<deadline:
        state=bp.fresh_bottle_state(arm,holding) if not rows else arm.state(holding=holding)
        key=tuple(state['timestamps'])
        if key not in stamps:
            stamps.add(key)
            rows=(rows+[state['joints_mdeg']])[-10:]
            require(np.max(abs(np.array(rows[-1])/1000-anchor))<.30,'实际起点已离开已检查位置')
            if len(rows)==10 and joint_window_stable(rows,np.asarray(anchor)*1000,arrival_tolerance_mdeg=150):
                return np.median(rows,axis=0)/1000
        arm.wait(.045)
    raise RuntimeError('未能确认运动前关节停稳')


def run_task(arm,c,a,client,gpu_view):
    """Dispatch a single entry. A resumed task never falls through to a new pick."""
    import high_table_gpu as gpu
    if gpu_view:
        if getattr(arm,'arm_only_observation',False) or a.prepare_closed_view or c.get('prepare_open_view'):
            stage(arm,'near_zero')
            gpu.prepare_view_start(arm,c,a.execute)
            if not a.execute:
                return
        stage(arm,'to_view')
        return gpu.observe_from_zero(arm,c,a.execute)
    if a.resume_at_grasp:
        stage(arm,'resume_grasp')
        return resume_aligned(arm,c,a.resume_at_grasp,a.reviewed_return_patch,a.execute)
    if a.resume_at_pregrasp:
        stage(arm,'resume_near')
        return pick(arm,c,None,a.execute,a.planning_timeout,stopped=a.resume_at_pregrasp,
                    single=a.confirm_single_bottle)
    stage(arm,'observation')
    if a.gpu_view_reference:
        gpu.confirm_view_reference(arm,c,a.gpu_view_reference)
    if a.reobserve_from:
        reobserve(arm,c,a.reobserve_from,a.execute)
        if not a.execute:return
    if a.restore_empty_look:
        gpu.restore_look(arm,c,a.gpu_view_reference.parent,a.execute)
        if not a.execute:return
    if c.get('gpu_high_table_socket') and c.get('prepare_empty_gripper'):
        client=gpu.WorkstationVision(c['gpu_high_table_socket'])
    frames=observe(arm,c,a.execute)
    if frames:
        stage(arm,'detection')
        arm.event('table_detection','重新识别高桌上的单瓶')
        result=client.analyze_bottle(arm.run/'observed.npz',arm.run/'network',cancel=arm.cancel_check)
        print('本轮识别',result['objects'],flush=True)
        if a.stage=='grasp':
            return pick(arm,c,frames,a.execute,a.planning_timeout,client=client)


def empty_window(arm,name):
    """Fresh enabled jaw samples. A transient peak alone is not a load estimate."""
    row=ht.stationary_window(arm,'empty',lambda:bp.observation_gripper(arm,arm.run,name))
    return row


def observe(arm,c,execute):
    arm.event('table_view','检查高桌补拍与全开口扫掠')
    origin=c.get('stationary_look_reference')
    if not origin:
        arm.wait(1.8)
        frame,q=ht.stationary_window(arm,'capture',arm.capture)
        bp.save_frame(arm.run,'initial',frame)
        verify,target,audit=view_plan(frame,c,arm.cancel_check)
        edge=c.get('view_edge_reference')
        if edge is not None:
            require(abs(audit['edge']['near_y_m']-edge)<.005,'到位后桌沿位置变化')
        write_json(arm.run/'view_plan.json',audit)
        if execute and c.get('prepare_empty_gripper'):
            import high_table_gpu
            if high_table_gpu.prepare_empty(arm,c,q,verify):
                frame,q=ht.stationary_window(arm,'capture',arm.capture)
                bp.save_frame(arm.run,'prepared',frame)
                verify,target,audit=view_plan(frame,c,arm.cancel_check)
                write_json(arm.run/'view_plan.json',audit)
    prepared=c.get('prepare_empty_gripper') and execute
    if prepared and not origin:
        from piper_gripper import channel
        check = dict(channel(arm).opening)
    else:
        check = empty_window(arm,'opened' if prepared else 'high_table')
        if prepared:
            ht.use_settled_opening(check,c,check['samples'],measured_scene=True)
    if prepared:
        c['prepared_opening'] = dict(check)
        write_json(arm.run/'prepared_opening.json',check)
    if not origin and max(abs(target-q))>.3:
        if not execute:
            print('仅预览补拍，不移动')
            return None
        speed=arm.speed
        arm.additional_scene_check=verify
        try:
            arm.speed=min(speed,c['bottle_active_perception']['speed_percent'])
            bp.go_bottle_observation(arm,target,holding=check['opening_mm'])
        finally:
            arm.speed=speed
            arm.additional_scene_check=None
    stage(arm,'capture')
    frames=capture_scene(arm,c,{})
    return frames


def robust_plane(points,estimate):
    # Fit all supported observations, using robust weights rather than a hard
    # inlier cutoff during fitting. Apply the original tests to final inliers.
    p=np.asarray(points,float)
    n=np.asarray(estimate['normal'],float)
    d=estimate['offset']
    for _ in range(24):
        errors=p@n+d
        weights=1/np.sqrt(1+(errors/.0025)**2)
        weights[abs(errors)>.020]=0
        require(np.count_nonzero(weights)>=100, '桌面有效深度不足')
        center=np.average(p,axis=0,weights=weights)
        _,axes=np.linalg.eigh(((p-center).T*weights)@(p-center))
        n=axes[:,0] if axes[2,0]>0 else -axes[:,0]
        d=float(-n@center)
    inlier=abs(p@n+d)<.0025
    cloud=p[inlier]
    require(len(cloud)>=100, '平面内点不足')
    spans=np.sort(np.ptp(np.percentile((cloud-center)@axes[:,1:],[5,95],axis=0),axis=0))
    rms=float(np.sqrt(np.mean((cloud@n+d)**2))*1000)
    require(n[2]>=.95 and inlier.mean()>=.30 and rms<=2
            and spans[0]>=.04 and spans[1]>=.10, '桌面全点复核未通过')
    return dict(normal=n.tolist(),offset=d,rms_mm=rms,points=len(cloud),candidate_points=len(p),
                inlier_fraction=float(inlier.mean()),support_spans_m=spans.tolist(),tilt_deg=angle(n,[0,0,1.]))


def capture_scene(arm,c,source,folder=None):
    # Use the original depth-supported observation. Only multi-group features
    # need the archived 3 x 11 capture format.
    if (bp.bottle_capture_settings(c)['stability_gate_enabled']
            or c.get('bottle_scene_obstacles') or c.get('bottle_fit_quality_check_enabled')
            or source.get('review_depth_series')):
        if folder is None:
            return ht.capture(arm,source,validate=lambda *_:None,group_motion=True)
        return ht.capture(arm,source,folder,group_motion=True)
    frame,q=ht.stationary_window(arm,'capture',arm.capture)
    frame=dict(frame,joint_deg=np.asarray(q))
    bp.save_frame(folder or arm.run,'observed',frame)
    return [frame]


def measure(frame, obj, mask, evidence, *, refine_table=False,config=None):
    c={} if config is None else config
    require(frame['depth'].shape == mask.shape == (530,848) and
            np.max(abs(frame['joint_deg'] - LOOK)) <= .3, '请先确认相机和 1 号观察位')
    cam = bp.guard.camera(frame['joint_deg'])
    points, uv = perception.cloud_from_frame(frame, cam, stride=2)
    x, y = uv.astype(int).T
    exclude = cv2.dilate(mask.astype('uint8'),np.ones((29,29),np.uint8)).astype(bool)
    select = ((x >= 310) & (x <= 780) & (y >= 228) & (y <= 349) & ~exclude[y,x])
    table = estimate_plane(points[select])
    if refine_table:
        table = robust_plane(points[select], table)
    n, d = np.asarray(table['normal']), table['offset']
    # Fit the tabletop in the pitched base frame, independent of the ground.
    table['edge'] = rim(frame,cam,table)
    if c.get('bottle_scene_obstacles',False):
        # Preserve protrusions even when the detector labels only one bottle.
        inside = (x>315)&(x<758)&(y>75)&(y<340)&~exclude[y,x]
        high = inside & (points@n+d>.020)
        # Depth dropouts cannot be assumed to be free space.
        require(np.mean(inside)>.06 and np.mean(select)>.02, '桌面有效覆盖不足')
        suspect = np.zeros(mask.shape,np.uint8)
        suspect[y[high],x[high]]=1
        hsv=cv2.cvtColor(frame['color'],cv2.COLOR_BGR2HSV)
        white=(hsv[:,:,1]<60)&(hsv[:,:,2]>165)
        require(not np.any(suspect.astype(bool)&~white),'桌上有未识别的非白色突出物')
        evidence.append((suspect,frame['depth'],cam,frame['camera_matrix'],frame['distortion'],n,d))
    to_local = np.eye(4)
    to_local[:3,:3], to_local[2,3] = plane_axes(n), d
    local_plane = dict(normal=[0.,0.,1.], offset=0., rms_mm=table['rms_mm'],
                       points=table['points'],inlier_fraction=table['inlier_fraction'])
    result = perception.measure_scene(frame, to_local@cam,
                [{'bbox':obj['bbox'],'confidence':obj['score']}], object_mask=mask,
                measured_table=local_plane, require_body_coverage=c.get('bottle_body_coverage_check_enabled',False),
                require_fit_quality=c.get('bottle_fit_quality_check_enabled',False),
                verified_height_bounds_m=[.16,.18])
    require(len(result.get('objects',[])) == 1, '瓶身拟合失败 '+str(result.get('rejected',[]))[:500])
    g=result['objects'][0]
    for key in ('bottom_center_m','top_center_m','grip_center_m','grip_centers_m'):
        if key in g:
            g[key]=((np.array(g[key])-to_local[:3,3])@to_local[:3,:3]).tolist()
    axis = np.array(g['axis']) @ to_local[:3,:3]
    g.update(axis=axis.tolist(), table=table, relative_tilt_deg=angle(n,axis))
    bottom = np.asarray(g['bottom_center_m'])
    require(abs(bottom @ n + d)<.002, '瓶底与实测桌面不一致')
    edge=table['edge']
    require(edge['radius_m'] - np.linalg.norm(bottom-edge['center_m']) > g['radius_m'],
            '瓶底距桌沿过近')
    return g


def check_surface(samples):
    # A bright tabletop produces isolated, heavily time-varying false ranges.
    # Keep persistent white protrusions even when their colour matches the table.
    require(len(samples)==3, '缺少独立深度组')
    high=np.stack([s[0] for s in samples]).astype(bool)
    depth=np.stack([s[1] for s in samples])
    stable=high.all(axis=0)&(np.ptp(depth,axis=0)<=.015)
    _,indices,blobs,_=cv2.connectedComponentsWithStats(cv2.dilate(stable.astype('uint8'),np.ones((3,3),np.uint8)))
    largest=int(blobs[1:,-1].max()) if len(blobs)>1 else 0
    # Pixel count changes with viewing distance, occlusion and depth speckle.
    # Model every coherent component regardless of the total count. The
    # path check and registered close view decide whether it obstructs motion.
    solids=[];parts=[]
    for i,(x,y,w,h,area) in enumerate(blobs[1:],1):
        # Reconstruct coherent raised areas for this capture only. Never
        # import the previous bottle's shadows or old base coordinates.
        if area<30:
            continue
        yy,xx=np.nonzero((indices==i)&stable)
        vertices=[];points=[]
        for _,z,cam,k,dist,n,d in samples:
            ray=cv2.undistortPoints(np.c_[xx,yy].astype(float),k,dist).reshape(-1,2)
            cloud=cam[:3,3]+(np.c_[ray,np.ones(len(xx))]*z[yy,xx,None])@cam[:3,:3].T
            height=cloud@n+d
            require(np.isfinite(cloud).all() and np.max(height)<=.20,
                    '持续凸起超出高桌建模范围')
            # Model the ENTIRE volume down to the table, including occluded material.
            points.extend(cloud.tolist())
            vertices.extend(cloud.tolist())
            vertices.extend((cloud-(height+.005)[:,None]*n).tolist())
        parts.append(dict(vertices=vertices,points=points))
        solids.extend(vertices)
    return dict(repeated_high_pixels=int(stable.sum()),largest_area_pixels=largest,
                modeled_components=len(parts),component_policy='geometry_and_near_view',
                raised_patch_vertices=solids,surface_components=parts)


def consensus(rows,config):
    require(len(rows)>=3, '需要三组独立的深度测量')
    evidence = bp.bottle_geometry_consensus(rows, config)
    edges=[g['table']['edge']['near_y_m'] for g in rows]
    normals=[g['table']['normal'] for g in rows]
    require(np.ptp(edges)<.008 and max(angle(n,m) for i,n in enumerate(normals)
                                        for m in normals[:i])<2.0,
            '桌沿位置或桌面法向不稳定')
    return evidence


def check_capture_motion(frames,config,folder=None):
    """Allow a subpixel excursion only in the middle of a stable RGB-D set."""
    require(len(frames)==4,'需要三组 11 帧和 33 帧总中值')
    gate=config['bottle_capture']
    median=gate['max_image_motion_median_px']
    p90=gate['max_image_motion_p90_px']
    middle_limit=min(1.5*median,.75)
    pairs={}
    report=dict(pairs=pairs,median_limit_px=median,p90_limit_px=p90,
                middle_limit_px=middle_limit,accepted=False)
    def measure(a,b):
        flow=bp.stationary_image_check(frames[a]['color'],frames[b]['color'])
        require(np.isfinite([flow['median_px'],flow['p90_px']]).all() and
                0<=flow['median_px']<=flow['p90_px'],
                f'组间静止图像检查未通过，{a+1}-{b+1} 组光流统计无效')
        pairs[f'{a+1}-{b+1}']=flow
        return flow
    def within(flow,bound):
        return flow['median_px']<=bound and flow['p90_px']<=p90
    try:
        middle=measure(0,1)
        end=measure(0,2)
        # The aggregate normally uses the very same final RGB exposure.
        stable=within(end,median)
        if not np.array_equal(frames[2]['color'],frames[3]['color']):
            stable=within(measure(0,3),median) and stable
        transient=not within(middle,median)
        if transient:
            stable=(stable and within(middle,middle_limit)
                    and within(measure(1,2),middle_limit))
        report.update(accepted=bool(stable),middle_jitter=bool(stable and transient))
        if not stable:
            details='，'.join(f"{k} 组中位 {v['median_px']:.3f}、P90 {v['p90_px']:.3f} px"
                             for k,v in pairs.items())
            raise RuntimeError('组间静止图像检查未通过，'+details)
        return report
    except RuntimeError as error:
        report['error']=str(error)
        raise
    finally:
        if folder is not None:
            write_json(folder/'capture_motion.json',report)


class OpeningTooNarrow(RuntimeError):
    def __init__(self, diameter):
        super().__init__("夹爪物理开度不足")
        self.diameter = diameter


def check_opening(g,config):
    """Use the project's selected width policy before the full mesh sweep."""
    if 'prepared_opening' in config:
        g['approach_min_opening_m']=min(LOW,config['prepared_opening']['opening_m'])
    bp.apply_bottle_opening_policy(g,config,g.get('approach_min_opening_m',LOW))
    if not g['fits_gripper']:
        raise OpeningTooNarrow(2 * g['radius_m'])


def apply_scene_policy(g,c):
    g.update(camera_target_collision_check_enabled=c.get('bottle_camera_clearance_check_enabled',True),
             scene_obstacles_enabled=c.get('bottle_scene_obstacles',False))
    if not g['scene_obstacles_enabled']:
        g.update(scene_obstacles=[],raised_patch_vertices=[],surface_components=[])
        g.pop('reviewed_low_patches',None)


def localize(folder,frames,c):
    stable=bp.bottle_capture_settings(c)['stability_gate_enabled']
    if stable:
        check_capture_motion(frames,c,folder)
    objects=json.loads((folder/'network/network.json').read_text())['objects']
    require(len(objects)==1 and objects[0]['category']=='bottle','需要唯一可确认的瓶子')
    obj=objects[0]
    mask=read_frame(folder/'network/masks.npz')[obj['mask_key']].astype(bool)
    rows,samples=[],[]
    multiple=stable or c.get('bottle_scene_obstacles',False)
    for frame in (frames if multiple else frames[-1:]):
        rows.append(measure(frame,obj,mask,samples,refine_table='gpu_high_table_socket' in c,config=c))
    surface=check_surface(samples[:3]) if samples else {}
    evidence=consensus(rows,c) if stable else dict(stability_gate_enabled=False)
    groups=3 if len(rows)==4 else 1
    evidence['independent_groups']=groups
    g=bp.apply_verified_bottle_height(rows[-1],c)
    g.update(parallel_opening=False,reference_roi=obj['bbox'],tcp_reference_m=c['tcp_m'],
             scene_obstacles=[],raised_patch_vertices=surface.get('raised_patch_vertices',[]),
             surface_components=surface.get('surface_components',[]),surface_groups_verified=groups)
    apply_scene_policy(g,c)
    check_opening(g,c)
    frame.update(bottle_target_mask=mask,can_mask=cv2.erode(mask.astype('uint8')*255,
                 np.ones((5,5),np.uint8)),minimum_depth_m=.05)
    write_json(folder/'measured.json',dict(frames=rows,geometry=g,consensus=evidence,surface=surface))
    print('本轮瓶底中心 mm',np.round(np.array(g['bottom_center_m'])*1000,1),
          '瓶径 %.2f mm，相对桌面倾角 %.2f°'%(2000*g['radius_m'],g['relative_tilt_deg']),flush=True)
    return g,rows


def near_surface(fr,src,*,depth_only=False):
    q=fr['joint_deg']
    cam=bp.guard.camera(q)
    points,uv=perception.cloud_from_frame(fr,cam,stride=2)
    x,y=uv.T.astype(int)
    sides=((x<345)|(x>610))&(y>256)&(y<397)
    if not depth_only:
        n0=np.array(src['table']['normal'])
        hsv=cv2.cvtColor(fr['color'],cv2.COLOR_BGR2HSV)[y,x]
        roi=sides&(hsv[:,1]<80)&(hsv[:,2]>140)&(abs(points@n0+src['table']['offset']-.010)<.032)
        return cam,points,x,y,roi,estimate_plane(points[roi])
    # A far-plane cut can remove a whole side on a pitched base. For an
    # independent fit, apply the height prior at the bottle after RANSAC.
    # Exclude distant background/floor returns before estimating support.
    # Keep a full bottle height on either side so tilted table strips survive.
    vicinity=abs(points@src['table']['normal']+src['table']['offset'])<src['height_m']
    plane=estimate_plane(points[sides&vicinity])
    height=-(np.dot(plane['normal'],src['bottom_center_m'])+plane['offset'])
    require(abs(height-.010)<.032,'点云定位的桌面超出本次观测高度范围')
    roi=sides&(abs(points@plane['normal']+plane['offset'])<.020)
    return cam,points,x,y,roi,plane

class NearRadiusMismatch(RuntimeError):
    """Only the near radius is inconsistent, while the pose and surface fit hold."""


def depth_alignment(src,normal,clouds):
    """Align support without inventing a rotation about a circular bottle."""
    old=np.asarray(src['table']['normal'])
    cross=np.cross(old,normal)
    sine=np.linalg.norm(cross)
    rot=Rotation.from_rotvec(cross*(np.arctan2(sine,old@normal)/sine if sine else 0.)).as_matrix()
    bottom=np.asarray(src['bottom_center_m'])
    # The aggregate image is not an extra independent observation.
    heights=[-(bottom@p['normal']+p['offset'])/(normal@p['normal'])
             for *_,p in clouds[:3]]
    return rot,bottom+normal*np.median(heights)-rot@bottom


def depth_arc_evidence(tube,fit,errors,correction):
    """Test the measured arc, excluding the far radius prior from all statistics."""
    good=(abs(errors)<.003)&(tube[:,1]>fit[1])
    require(good.sum()>=100 and good.mean()>=.75,'点云定位缺少一致的圆柱表面')
    visible=tube[good]
    x,y=(visible[:,:2]-fit[:2]).T
    angles=np.degrees(np.arctan2(x,y))
    lo,hi=np.percentile(angles,[5,95])
    rms=float(np.sqrt(np.mean(errors[good]**2))*1000)
    require(np.ptp(visible[:,2])>=.025 and lo<0<hi and hi-lo>=70
            and rms<=perception.MAX_BODY_RMS_MM,
            '点云定位的瓶身覆盖或圆弧拟合不足')
    require(np.linalg.norm(correction)<.022,'近景瓶身偏离远景预测位置')
    return dict(arc_deg=float(hi-lo),body_inliers=int(good.sum()),
                body_inlier_fraction=float(good.mean()),body_rms_mm=rms)


def body_and_table(fr,src,r,t,cloud,normal,*,quality=True,depth_only=False):
    cam,points,x,y,roi,independent=cloud
    origin=r@src['bottom_center_m']+t
    axis=r@src['axis']
    n=r@src['table']['normal']
    # All three acquisitions view one stationary surface. Fit a common
    # orientation and independently refit its offset for each acquisition.
    if quality or depth_only:
        require(angle(normal,independent['normal'])<1.5,'近景各组平面方向不稳定')
    nfit=np.asarray(normal)
    values=points[roi]@nfit
    offset=-float(np.median(values))
    for _ in range(15):
        use=abs(values+offset)<.0025
        require(use.sum()>=100,'近景平面有效支持不足')
        offset=-float(values[use].mean())
    plane=dict(independent,normal=nfit.tolist(),offset=offset,tilt_deg=angle(nfit,[0,0,1]),
               inlier_fraction=float(use.mean()),points=int(use.sum()),
               rms_mm=float(np.sqrt(np.mean((values[use]+offset)**2))*1000),
               independent_normal=independent['normal'],independent_offset=independent['offset'])
    # The signed offset is checked for all measured planes after the
    # cylinder fit, with the bottle axis and the shared tabletop normal.
    if quality:require(angle(nfit,n)<2,'实测近景桌面偏离本次配准范围')
    n,d=nfit,plane['offset']
    h=points[roi]@n+d
    inliers=abs(h)<.0025
    if quality or depth_only:
        require(len(h)>=3500,'预抓取视角缺少桌面有效点')
        require(inliers.mean()>=.30 and abs(np.median(h))<.003 and
                np.sqrt(np.mean(h[inliers]**2))<=.002,'近景桌面与配准平面不一致')
        require(np.sum(x[roi][inliers]<345)>300 and np.sum(x[roi][inliers]>610)>300,
                '缺少瓶身两侧的独立桌面证据')
    lateral=np.cross(axis,cam[:3,3]-origin)
    lateral/=np.linalg.norm(lateral)
    basis=np.stack([lateral,np.cross(lateral,axis),axis])
    xyz=(points-origin)@basis.T
    if depth_only:
        # Same straight band as the far cylinder fit. Use all depth returns,
        # including white lettering and untextured packaging.
        keep=((xyz[:,2]>.25*src['height_m'])&(xyz[:,2]<.72*src['height_m'])
              &(np.linalg.norm(xyz[:,:2],axis=1)<src['radius_m']+.022))
    else:
        keep=(red_pixels(fr['color'])[y,x]&(xyz[:,2]>.065)&(xyz[:,2]<.122)
              &(abs(xyz[:,0])<.040)&(xyz[:,1]>0)&(xyz[:,1]<.05))
    # Only restrict the cylinder fit. The table, surrounding depth,
    # protrusions and collision checks keep the complete RGB-D frame.
    if 'near_target_mask' in fr:
        keep &= fr['near_target_mask'][y,x]
    tube=xyz[keep]
    if len(tube)<3 or np.linalg.matrix_rank(tube[:,:2]-tube[:,:2].mean(axis=0))<2:
        raise RuntimeError('瓶身夹持段无法拟合')
    if quality:require(len(tube)>1200 and np.ptp(tube[:,2])>.04,'瓶身夹持段可用深度不足')
    # A short arc couples center depth and radius. Retain the far silhouette
    # as a soft radius prior, separate from the measured near points.
    radius=src['radius_m']
    def residual(p):
        return np.r_[np.linalg.norm(tube[:,:2]-p[:2],axis=1)-p[2],
                     np.full(max(1,len(tube)//4),p[2]-radius)]
    fit=least_squares(residual,[0.,0.,radius],loss='soft_l1',f_scale=.0015)
    arc_errors=fit.fun[:len(tube)]
    correction=basis[:2].T@fit.x[:2]
    # Refine the cylinder laterally, keeping the reconstructed bottom on its support.
    correction-=axis*(correction@n)/(axis@n)
    require(fit.success and np.isfinite(fit.x).all() and fit.x[2]>0,'近景圆柱拟合失败')
    extra={}
    if depth_only:
        extra=depth_arc_evidence(tube,fit.x,arc_errors,correction)
    elif quality:
        require(np.linalg.norm(correction)<.003 and np.median(abs(arc_errors))<.0015
                and np.mean(abs(arc_errors)<.003)>.80,'近景圆柱与跨视角解不一致')
    if (quality or depth_only) and abs(fit.x[2]-radius)>=.0015:
        raise NearRadiusMismatch(f'近景半径 {fit.x[2]*1000:.3f} mm 与远景轮廓半径 {radius*1000:.3f} mm 不一致')
    return correction,float(fit.x[2]),dict(plane=plane,table_points=len(h),support=float(inliers.mean()),
              support_median_mm=float(np.median(h)*1000),body_points=len(tube),
              body_median_mm=float(np.median(abs(arc_errors))*1000),radius_mm=float(fit.x[2]*1000),
              correction_mm=(correction*1000).tolist(),**extra)


class DepthPatch:
    """One projected patch shared by the obstacle and reviewed-edge tests."""
    dy,dx=np.indices((9,9)).reshape(2,-1)-4
    center=40
    inner=(abs(dx)<=3)&(abs(dy)<=3)

    @classmethod
    def project(cls,cloud,frame):
        cam=bp.guard.camera(frame['joint_deg'])
        pc=(cloud-cam[:3,3])@cam[:3,:3]
        if not np.isfinite(pc).all() or np.min(pc[:,2])<=.06:
            return None
        uv=cv2.projectPoints(pc,np.zeros(3),np.zeros(3),frame['camera_matrix'],
                             frame['distortion'])[0].reshape(-1,2)
        x,y=np.rint(uv).astype(int).T
        h,w=frame['depth'].shape
        if not np.all((x>=5)&(x<w-5)&(y>=5)&(y<h-5)):
            return None
        return cls(frame,x,y,pc[:,2])

    def __init__(self,frame,x,y,z):
        self.frame=frame
        self.xx=x[None,:]+self.dx[:,None]
        self.yy=y[None,:]+self.dy[:,None]
        self.z=z
        self.depth=frame['depth'][self.yy,self.xx]
        self.valid=np.isfinite(self.depth)&(self.depth>.05)
        self.behind=self.valid&(self.depth>z+.020)
        self.near=self.valid&(self.depth<=z+.010)

    def clear(self):
        return bool(self.behind[self.center].any() and np.all(self.behind.mean(axis=0)>=.90)
                    and not self.near.any())

    def white(self):
        colors=self.frame['color'][self.yy[self.inner],self.xx[self.inner]]
        hsv=cv2.cvtColor(colors,cv2.COLOR_BGR2HSV)
        return np.mean((hsv[:,:,1]<50)&(hsv[:,:,2]>170))>=.99

    def median_support(self):
        # Invalid ranges never count as proof of background.
        at=self.center
        if (not self.behind[at].any() or (self.valid[at]&~self.behind[at]).any()
                or self.valid.mean()<.05):
            return None
        return float(self.behind.sum()/self.valid.sum())


def mark_reviewed_component(src,g):
    """Bind a reviewed speck to its original samples, never to a pixel or region."""
    path=src/'reviewed_depth_component.json'
    if not path.exists():return
    review=json.loads(path.read_text())
    require(review['source']==src.name and review['classification']=='bottle_edge_speck',
            '深度点记录与停点不符')
    matches=[p for p in g['surface_components'] if component_key(p)==review['points_sha256']]
    require(len(matches)==1 and 0<len(matches[0]['points'])<=30,'无法确认原始稀疏点')
    matches[0]['reviewed_edge']=True


def background_series(groups, audit):
    """Check actual returns in the 3 x 11 stationary samples; zero is unknown."""
    if len(groups)!=3:
        return False
    direct=[];area=[];votes=[]
    size=len(groups[0][1])
    if not size:return False
    for ranges,z in groups:
        if ranges.shape!=(11,81,size) or np.shape(z)!=(size,) or not np.isfinite(z).all():
            return False
        valid=np.isfinite(ranges)&(ranges>.05)
        behind=valid&(ranges>z[None,None,:]+.020)
        near=valid&~behind
        direct.append([int(behind[:,DepthPatch.center].sum()),int(valid[:,DepthPatch.center].sum())])
        area.append([int(behind.sum()),int(valid.sum())])
        votes.append(near.sum(axis=0))
    counts=np.array(votes)
    audit.update(direct_background_valid=direct,area_background_valid=area,
                 max_foreground_frames=int(counts.sum(0).max()),
                 repeated_groups=int(((counts>=6).sum(0)>=2).sum()))
    # A surface persisting in two independent medians, or in the 33-frame
    # median, must stay in the collision model even on a white table.
    if audit['max_foreground_frames']>=17 or audit['repeated_groups']:
        return False
    for counts,minimum in ((direct,11*size),(area,11*81*size)):
        bg,seen=np.asarray(counts).T
        if np.any(seen<.05*minimum) or np.any(bg<.80*seen) or bg.sum()<.90*seen.sum():
            return False
    return True


def reviewed_white_edge(cloud, g, frames, audit=None, *, patches=None):
    """Test at most 24 original pixels, each reconstructed from three views."""
    cloud=np.asarray(cloud,float)
    if len(frames)<3 or not 0<len(cloud)<=3*24 or len(cloud)%3 or not np.isfinite(cloud).all():
        return False
    rel=cloud-np.asarray(g['bottom_center_m'])
    axial=rel@g['axis']
    radial=np.linalg.norm(np.cross(rel,g['axis']),axis=1)
    if not (.05<axial.min() and axial.max()<.13 and
            radial.min()>g['radius_m']+.005 and radial.max()<g['radius_m']+.020 and
            np.max(np.ptp(cloud,axis=0))<.030):
        return False
    if patches is None:
        patches=[DepthPatch.project(cloud,fr) for fr in frames[:3]]
    return edge_background(cloud,frames,patches,{} if audit is None else audit)


def edge_background(cloud,frames,patches,audit):
    """All reviewed edge categories need both colour and depth evidence."""
    if len(patches)!=3 or not all(p is not None and p.white() for p in patches):
        return False
    if any('_depth_series' in p.frame for p in patches):
        raw=[]
        for p in patches:
            series=p.frame.get('_depth_series',[])
            if len(series)!=11:return False
            raw.append((np.stack([d[p.yy,p.xx] for d in series]),p.z))
        return background_series(raw,audit)

    support=[p.median_support() for p in patches]
    audit['median_background_fraction']=support
    if None in support:return False
    votes=np.sum([p.near for p in patches],axis=0)
    if min(support)>=.90:
        return bool(not np.any(votes==3) and np.mean(votes>=2)<.005)
    # Only one transient neighbourhood can be reconciled with the full
    # median. It cannot act as a fourth independent vote.
    if (len(frames)!=4 or sum(s>=.90 for s in support)!=2
            or np.mean(support)<.90 or np.any(votes>=2)):
        return False
    full=DepthPatch.project(cloud,frames[-1])
    return bool(full is not None and full.white() and not full.near.any()
                and (full.median_support() or 0.)>=.90)


def reviewed_edges(src,g,frames,rotation,translation):
    """Bind the operator's observation to the original point set at this stop."""
    return {component_key(p) for p in src['surface_components']
            if reviewed_white_edge(np.asarray(p['points'])@rotation.T+translation,g,frames)}


def resolve_components(out,g,src,frames,r,t,*,single=False,reviewed=None):
    """Resolve raised components in the new frame and retain uncertain solids."""
    require(len(frames)>=3,'缺少独立近景深度组')
    kept=[];proof=[]
    for part in src['surface_components']:
        cloud=np.asarray(part['points'])@r.T+t
        patches=[DepthPatch.project(cloud,fr) for fr in frames[:3]]
        checks=[p is not None and p.clear() for p in patches]
        local=cloud-g['bottom_center_m']
        along=local@g['axis']
        radial=np.linalg.norm(np.cross(local,g['axis']),axis=1)
        category='separate_solid'
        audit={}
        if all(checks):
            category='clear_in_all_views'
        elif (part.get('reviewed_edge') and along.min()>.115
              and along.max()<.15 and radial.min()>g['radius_m']
              and radial.max()<g['radius_m']+.013 and np.max(np.ptp(cloud,axis=0))<.020
              and edge_background(cloud,frames,patches,audit)):
            category='reviewed_bottle_edge_speck'
        elif (single and along.min()>.140 and along.max()<g['collision_height_m']+.003
              and radial.max()<=g['radius_m']+.005
              and radial.min()<=g['radius_m']+(.001 if reviewed is not None else 0.)):
            # Do not extend points on the upper bottle all the way down as
            # a second object. Enclose them in an additional moving cylinder.
            category='enlarged_cap'
            if reviewed is not None:
                # Each measured protrusion stays on its observed side. Enclose
                # its whole volume to the bottle axis, with explicit padding.
                category='directional_cap_guard'
                g.setdefault('cap_guard_points_m',[]).append(cloud.tolist())
            else:
                g['cap_guard_bottom_m']=min(g.get('cap_guard_bottom_m',.150),float(along.min())-.005)
                g['cap_guard_radius_m']=max(g.get('cap_guard_radius_m',0.),float(radial.max())+.003)
        elif (single and reviewed is not None and component_key(part) in reviewed
              and reviewed_white_edge(cloud,g,frames,audit,patches=patches)):
            category='operator_verified_white_background'
        elif (single and reviewed is None and along.min()>.05 and along.max()<.13
              and radial.min()>g['radius_m'] and radial.max()<g['radius_m']+.013
              and len(cloud)<=24 and np.max(np.ptp(cloud,axis=0))<=.020
              and edge_background(cloud,frames,patches,audit)
              and all(not np.any(p.valid&(p.depth<=p.z+.003)) for p in patches)
              and sum(p.near.any() for p in patches)<2):
            category='unconfirmed_label_edge_on_verified_empty_table'
        else:
            kept.append(dict(points=cloud.tolist(),vertices=(np.asarray(part['vertices'])@r.T+t).tolist()))
        proof.append(dict(points=len(cloud),center_m=cloud.mean(0).tolist(),clear=checks,category=category,**audit))
    write_json(out/'surface_review.json',proof)
    g.update(surface_components=kept,raised_patch_vertices=[v for p in kept for v in p['vertices']])


REGISTRATION_LIMITS=dict(relative_rotation_deg=2.,target_error_mm=2.)


def near_registration(out,pairs,target,stop_bias=None,*,stable=True,report='registration.json'):
    """Fit three depth groups and check all three plus their aggregate median."""
    bias=0. if stop_bias is None else stop_bias
    def register(a,b,groups=1):
        # RGB flow detects motion, not depth outliers. Give each 3-D match
        # one robust loss and normalize the data term against the same prior.
        rot,offset=registration(a,b-bias,jitter_groups=groups)
        return rot,offset+bias

    if not stable:
        a,b=pairs[-1]
        r,t=register(a,b)
        rows=[dict(name='observed',matched_points=len(a))]
        write_json(out/report,dict(groups=rows,mode='observed'))
        return r,t,rows
    fits=[register(a,b) for a,b in pairs]
    # The median reuses the same exposures. Never give it a fourth vote.
    r,t=register(*(np.vstack([pair[i] for pair in pairs[:3]]) for i in (0,1)),groups=3)
    limits=REGISTRATION_LIMITS
    rows=[]
    for name,(a,b),(rot,offset) in zip(('near_1','near_2','near_3','observed'),pairs,fits):
        error=float(np.linalg.norm((rot-r)@target+offset-t)*1000)
        degrees=float(np.rad2deg(Rotation.from_matrix(rot@r.T).magnitude()))
        residual=np.linalg.norm(a@r.T+t-b,axis=1)*1000
        rows.append(dict(name=name,matched_points=len(a),
                         distinct_pairs=len(np.unique(np.column_stack((a,b)),axis=0)),
                         rotation_deg=float(np.rad2deg(Rotation.from_matrix(rot).magnitude())),
                         relative_rotation_deg=degrees,target_error_mm=error,
                         max_before_refinement_mm=float(residual.max()),
                         accepted=degrees<limits['relative_rotation_deg'] and error<limits['target_error_mm']))
    failed=[row for row in rows if not row['accepted']]
    write_json(out/report,dict(limits=limits,groups=rows,accepted=not failed))
    if failed:
        detail='，'.join(f"{row['name']} 偏差 {row['relative_rotation_deg']:.3f}°、"
                        f"{row['target_error_mm']:.3f} mm" for row in failed)
        raise RuntimeError(f'三组近景配准结果不一致，{detail}')
    return r,t,rows


def confirm_depth_fit(out,pairs,src,g,r,stop_bias,stable,grip_heights):
    """Use measured support only as the normal prior; never subtract the fitted bottle shift."""
    n=np.asarray(g['table']['normal'])
    bottom=np.asarray(src['bottom_center_m'])
    support=-(n@bottom+g['table']['offset'])
    bias=np.zeros(3) if stop_bias is None else np.asarray(stop_bias)
    prior=bias+n*(support-n@bias)
    axis=np.asarray(src['axis'])
    # Recheck *all* groups, including the original 22 mm and 4 degree bounds.
    sr,st,_=near_registration(out,pairs,bottom+.110*axis,prior,stable=stable,
                              report='sift_after_support.json')
    # Rigid transforms vary linearly along the axis. The largest discrepancy
    # anywhere in the allowed grip band occurs at one of its endpoints.
    heights=np.asarray(grip_heights)[:,None]
    sift=(bottom+heights*axis)@sr.T+st
    depth=np.asarray(g['bottom_center_m'])+heights*np.asarray(g['axis'])
    errors=np.linalg.norm(sift-depth,axis=1)*1000
    degrees=float(np.degrees(Rotation.from_matrix(sr@r.T).magnitude()))
    agreement=dict(support_mm=float(support*1000),grip_heights_m=list(grip_heights),
                   grip_error_mm=errors.tolist(),relative_rotation_deg=degrees,
                   residual_shift_mm=[float(np.linalg.norm((sr-np.eye(3))@a.mean(0)+st-prior)*1000)
                                      for a,_ in pairs])
    write_json(out/'depth_agreement.json',agreement)
    require(degrees<REGISTRATION_LIMITS['relative_rotation_deg'] and
            errors.max()<REGISTRATION_LIMITS['target_error_mm'],
            f'点云与标签定位不一致，夹持段最大偏差 {errors.max():.2f} mm，旋转差 {degrees:.2f}°')
    return agreement


def relocate(out,src,ref,frames,anchor,c,*,single=False,reviewed=None,stop_bias=None):
    stable=bp.bottle_capture_settings(c)['stability_gate_enabled']
    quality=c.get('bottle_fit_quality_check_enabled',False)
    if stable:
        check_capture_motion(frames,c,out)
    all_frames=frames
    if not stable:
        frames=frames[-1:]
    # Refit from the current near view even if the two far radii disagree.
    outline,depth=src['radius_m'],src['depth_only_radius_m']
    require(all(np.isfinite(v) and v>0 for v in (outline,depth)),'远景瓶身半径无效')
    gap=abs(depth-outline)
    if gap>=.0015:
        print(f'远景轮廓半径 {outline*1000:.3f} mm，纯深度 {depth*1000:.3f} mm，继续用近景重算',flush=True)
    if stable:
        for fr in frames:
            require(np.max(abs(fr['joint_deg']-anchor))<.30,'不在已确认的预抓取位')
    target=np.array(src['bottom_center_m'])+.110*np.array(src['axis'])
    fallback=None
    try:
        pairs=[matched_points(ref,ref['can_mask'],fr) for fr in frames]
    except InsufficientBottleMatches as exc:
        # Never mix SIFT and geometry votes within one stationary batch.
        pairs=[]
        fallback=dict(mode='depth_cylinder',sift_reason=str(exc),sift_count=exc.count)
        print(f'{exc}（{exc.count} 对），改用近景桌面和瓶身点云定位',flush=True)
    else:
        try:
            r,t,evidence=near_registration(out,pairs,target,stop_bias,stable=stable)
        except RegistrationShiftExceeded as exc:
            # Never pass the out-of-range transform to planning. Retain all
            # paired points as an independent check on the depth solution.
            fallback=dict(mode='depth_cylinder',sift_reason=str(exc),trigger='translation',
                          sift_shift_mm=exc.shift_mm,sift_rotation_deg=exc.degrees)
            print(f'{exc}，用实测桌面和瓶身点云交叉复核',flush=True)
    if fallback:
        write_json(out/'registration.json',dict(fallback,accepted=False))
    centers=[];radii=[]
    clouds=[near_surface(fr,src,depth_only=bool(fallback)) for fr in frames]
    normals=np.array([cloud[-1]['normal'] for cloud in clouds[:3]])
    # Check every independent fit against the shared normal in body_and_table.
    # Pairwise spread double-counts deviations on opposite sides of the estimate.
    normal=normals.mean(axis=0)
    normal/=np.linalg.norm(normal)
    if fallback:
        r,t=depth_alignment(src,normal,clouds)
        names=('near_1','near_2','near_3','observed') if stable else ('observed',)
        evidence=[dict(name=name) for name in names]
        for row,(a,b) in zip(evidence,pairs):
            row.update(matched_points=len(a),distinct_pairs=len(np.unique(np.column_stack((a,b)),axis=0)))
    for fr,stats,cloud in zip(frames,evidence,clouds):
        adjustment,radius,report=body_and_table(fr,src,r,t,cloud,normal,quality=quality,
                                                depth_only=bool(fallback))
        stats.update(report)
        centers.append(adjustment);radii.append(radius)
    if stable:require(np.max(np.ptp(centers,axis=0))<.0015,'近景夹持中心不稳定')
    if stable and np.ptp(radii)>=.001:
        raise NearRadiusMismatch(f'近景半径极差 {np.ptp(radii)*1000:.3f} mm，瓶径不稳定')
    delta=np.median(centers,axis=0)
    # Revalidate the translation against all of the original SIFT matches.
    for report,(a,b) in zip(evidence,pairs):
        residual=np.linalg.norm(a@r.T+t+delta-b,axis=1)
        report.update(median_mm=float(np.median(residual)*1000),p90_mm=float(np.percentile(residual,90)*1000))
        if quality or fallback:require(report['median_mm']<3 and report['p90_mm']<5,'重定位后仍有系统性偏差')
    g=copy.deepcopy(src)
    n=r@src['table']['normal']
    g['table'].update(normal=n.tolist(),offset=src['table']['offset']-float(n@t),
                      tilt_deg=angle(n,[0,0,1]))
    edge=g['table']['edge']
    center=r@edge['center_m']+t
    near=center[1]+edge['radius_m']*np.sqrt(1-n[1]**2)
    edge.update(center_m=center.tolist(),near_y_m=float(near),
                guard_y_m=max(edge['guard_y_m'],float(near)+.040))
    for k in ['bottom_center_m','top_center_m','grip_center_m','grip_centers_m']:
        g[k]=(np.asarray(src[k])@r.T+t+delta).tolist()
    g['axis']=(r@src['axis']).tolist()
    # Preserve the larger envelope for opening, label, cap and path checks.
    g['radius_m']=max(outline,depth,float(np.median(radii)))
    write_json(out/'radius_fit.json',dict(far_outline_mm=outline*1000,far_depth_mm=depth*1000,
               far_difference_mm=gap*1000,near_groups_mm=[v*1000 for v in radii[:3]],
               near_aggregate_mm=radii[-1]*1000,model_radius_mm=g['radius_m']*1000))
    planes=[v['plane'] for v in evidence]
    write_json(out/'plane_consistency.json',dict(normal=normal.tolist(),
               deviations_deg=[angle(p['independent_normal'],normal) for p in planes]))
    def displacement(plane):
        normal=np.array(plane['normal'])
        return -(normal@g['bottom_center_m']+plane['offset'])/(normal@g['axis'])
    heights=[displacement(p) for p in planes]
    # A pair of planes has uncertainty from both fits. Retain every measured
    # plane for collision tests and use the highest support under the bottle.
    pair_noise=np.sqrt(sum(p['rms_mm']**2 for p in sorted(planes,key=lambda v:-v['rms_mm'])[:2]))/1000
    tolerance=min(.004,max(.003,2*pair_noise))
    write_json(out/'table_support.json',dict(heights_m=heights,tolerance_m=tolerance))
    if stable:require(np.ptp(heights)<tolerance and max(np.abs(heights))<.006,'近景各组桌高不一致')
    highest=planes[int(np.argmax(heights))]
    n=np.array(highest['normal'])
    g['table'].update(highest)
    g['relative_tilt_deg']=angle(n,g['axis'])
    g['near_planes']=planes
    g['lift_along_table_normal']=True
    apply_scene_policy(g,c)
    for key in ('bottom_center_m','top_center_m','grip_center_m','grip_centers_m'):
        g[key]=(np.asarray(g[key])+max(heights)*np.asarray(g['axis'])).tolist()
    require(abs(n@g['bottom_center_m']+g['table']['offset'])<.002,
            '近景支撑或倾角不符合抓取条件')
    check_opening(g,c)
    if fallback:
        # A circular section and a plane do not locate unrelated raised
        # components about the bottle axis. Never clear them using this fit.
        require(not (g['scene_obstacles_enabled'] and
                (src.get('surface_components') or src.get('raised_patch_vertices'))),
                '点云已定位瓶身，独立凸起仍需跨视角定位')
        if pairs:
            fallback['agreement']=confirm_depth_fit(out,pairs,src,g,r,stop_bias,stable,
                                                     c['grasp_height_range_m'])
    # The obstacle is registered with the table, independent of the bottle fit.
    if g['scene_obstacles_enabled'] and 'surface_components' in src:
        resolve_components(out,g,src,all_frames,r,t,single=single,reviewed=reviewed)
        # Only this registered scene can use the confirmed single-bottle rule.
        g.pop('reviewed_low_patches',None)
        if single and reviewed is not None:
            g['reviewed_low_patches']=[component_key(p) for p in g['surface_components']
                                       if small_low_patch(g,p)]
    elif g['scene_obstacles_enabled']:
        g['raised_patch_vertices']=(np.asarray(src['raised_patch_vertices'])@r.T+t).tolist()
    proof=label_geometry(frames[-1],frames[-1]['joint_deg'],g) if quality else None
    adjustment=r@target+t+delta-target
    if fallback:
        adjustment+=max(heights)*np.asarray(g['axis'])
        write_json(out/'registration.json',dict(fallback,accepted=True,groups=evidence,
                   support_shift_mm=float(normal@(r@src['bottom_center_m']+t-src['bottom_center_m'])*1000),
                   in_plane_shift_mm=float(np.linalg.norm(delta)*1000)))
    output=dict(geometry=g,source='current_observation',groups=evidence,
                registration_mode=fallback['mode'] if fallback else 'sift',angle_deg=Rotation.from_matrix(r).as_rotvec(degrees=True).tolist(),
                rotation=r.tolist(),translation_m=t.tolist(),center_change_mm=(adjustment*1000).tolist(),
                label=proof,query=frames[-1]['joint_deg'].tolist())
    write_json(out/'secondary.json',output)
    print('二次定位',np.round(adjustment*1000,2),'mm，瓶径',round(2000*g['radius_m'],2),'mm',flush=True)
    if not quality:return g,None
    cap_fit={}
    try:
        dims=fit_cap(frames[-1],frames[-1]['joint_deg'],g,groups=all_frames[:3],report=cap_fit)
    finally:
        write_json(out/'cap_fit.json',cap_fit)
    checks=cap_fit['checks']
    write_json(out/'cap.json',dict(dimensions=dims.tolist(),checks=checks))
    return g,dims


def plan_pick(frame,g,rows,c,folder,cancel,timeout,*,near=False):
    if 'gpu_high_table_socket' in c:
        import high_table_gpu
        return high_table_gpu.plan_pick(frame, g, rows, c, folder, cancel, timeout, near=near)
    q=frame['joint_deg']
    audits=[]
    if near:
        rows=near_table_rows(g) if 'near_planes' in g else [g]
    scene=Check(g,c,rows)
    scene.observation_only=not near
    def audit(route,qlift,check):
        require([v['name'] for v in route['waypoints']]==['pregrasp','grasp'],
                '高桌仅支持直接接近')
        previous=q
        evaluated=[]
        for wp in route['waypoints']:
            current=np.asarray(wp['joint_deg'])
            if near:
                require(max(abs(current-q))<18 and (wp['name']=='grasp' or max(abs(current-previous))<10),
                        '二次定位后接近距离过大')
            evaluated.extend(scene.approach(wp['name'],previous,current,check))
            previous=current
            if not near:
                audits.extend(evaluated)
                return
        lift,loaded=scene.loaded(previous,check)
        require(np.allclose(lift['lift_deg'],qlift,atol=.001),'提起解与复核不一致')
        audits.extend(evaluated+loaded)
    def progress(report):
        write_json(folder/'planning_progress.json',report)
        print(bp.planning_progress_text(report),flush=True)
    plan=bp.plan_pick(q,g,c,cancel=cancel,timeout_s=timeout,reference=frame,route_validator=audit,
                      progress=progress)
    check_observation_finish(plan,ht.fixed_transfer_route(plan['lift_deg'],c))
    write_json(folder/'geometry.json',g)
    write_json(folder/'plan.json',plan)
    write_json(folder/'high_table_audit.json',dict(checks=audits,target='hold_at_observation_1' if near else 'pregrasp_only'))
    if near:
        print('高桌全路径检查通过，返回段最小瓶底净空 %.1f mm'%audits[-1]['min_bottle_to_table_mm'],flush=True)
    else:
        print('仅允许到预抓取位复核桌面和瓶身，后续须重新规划',flush=True)
    return plan,scene

def verify_target(arm,ref,roi,name):
    fr,q=ht.stationary_window(arm,'capture',arm.capture)
    require(max(abs(q-ref['joint_deg']))<.15,'复核位置已偏离拍摄点')
    check=bp.guard.vision_check(ref,fr,q,roi)
    write_json(arm.run/('target_'+name+'.json'),check)
    require(check['passed'] and check['median_error_mm']<2 and check['p90_error_mm']<5,
            '规划后瓶身发生变化')
    return fr,q


def near_record(arm,src,*,gpu=False):
    require(src.resolve().parent==arm.run.resolve().parent,'请使用本项目停点')
    read=lambda name:json.loads((src/name).read_text())
    err=read('ERROR.json')
    task=read_task(src)
    legacy=task is None
    hold=read('stop_hold.json')
    plan=read('primary/plan.json')
    legacy_stop=(legacy and not gpu and err['error'].startswith('机身状态变化')
              and not (src/'pregrasp_motion.json').exists() and not (src/'secondary').exists())
    if gpu:
        if legacy:
            allowed=(err['error'].startswith('工作站规划未通过 cuRobo 轨迹未通过原有抓取或路径验收')
                     and read('view_reference.json')['boot_id']==boot_id())
        else:
            allowed=((stopped_at(src,'near_plan') and task['reason']=='planning') or
                     (stopped_at(src,'near_localize') and task['reason']=='error'))
        require(allowed and hold['gripper_hold_sent'] and
                not (src/'gpu_receipt.json').exists() and not (src/'gpu_near_pregrasp.json').exists()
                and 0<=time.time()-err['time']<1800, 'GPU 停点不在本次预抓取规划阶段')
        ht.gpu_proof(plan,read('primary/gpu_receipt.json'),near=False)
    plane_stop=((gpu or err['error']=='实测近景桌面偏离本次配准范围' or
                 err['error'].startswith('红色瓶盖轮廓不符合本次瓶身几何'))
                and (src/'secondary/observed.npz').is_file() and (src/'pregrasp_motion.json').is_file())
    require((legacy_stop or plane_stop) and hold['arm_hold_sent']
            and not any((src/name).exists() for name in ('contact.json','grasp_check.json',
                         'reobservation_claim.json','near_claim.json','grasp_motion.json',
                         'transfer_plan.json','gripper_close.jsonl','lift_plan.json','STOP')),
            '不是可复核的张爪预抓取停点，或已有续接记录')
    command=json.loads((src/'joint_stream.jsonl').read_text().splitlines()[-1])
    anchor=np.asarray(command['actual_mdeg'])/1000
    target=np.asarray(plan['pregrasp_deg'])
    require(max(abs(anchor-target))<.5 and not plan['prepare_required'] and
            max(abs(np.asarray(command['final_target_mdeg'])/1000-target))<.002 and
            read('primary/high_table_audit.json')['target']=='pregrasp_only','停点未在已检查的预抓取位置')
    ref=read_frame(src/'observed.npz')
    mask=read_frame(src/'network/masks.npz')['object_1'].astype(bool)
    ref.update(minimum_depth_m=.05,bottle_target_mask=mask,
               can_mask=cv2.erode(mask.astype('uint8')*255,np.ones((5,5),np.uint8)))
    g=read('measured.json')['geometry']
    mark_reviewed_component(src,g)
    old=read_frame(src/('secondary/observed.npz' if plane_stop else 'error_frame.npz'))
    if plane_stop:
        motion=read('pregrasp_motion.json')
        require(motion['feedback_synchronized'] and motion['validation_policy']=='continuous'
                and motion['intermediate_geometry_checks'] and motion['intermediate_tracking_guard']
                and max(abs(target-motion['target_deg']))<.002
                and max(abs(anchor-motion['actual_deg']))<.002
                and max(abs(anchor-old['joint_deg']))<.30,'预抓取到位记录与近景不符')
        anchor=old['joint_deg']
    old.update(joint_deg=anchor,minimum_depth_m=.05)
    current=np.asarray(bp.fresh_bottle_state(arm)['joints_mdeg'])/1000
    opening=read('prepared_opening.json') if (src/'prepared_opening.json').is_file() else {}
    ht.verify(dict(opening_mm=read('view_retry_gripper_opened.json')['opening_mm'],anchor_deg=anchor,
                   feedback_floor=opening.get('feedback_floor',ht.MIN_OPEN_FEEDBACK_MM)),current,telemetry(arm))
    return ref,g,anchor,old


def check_stop_registration(checks, *, refit=False):
    """Distinguish a coherent offset before refitting from motion during capture."""
    require(len(checks)==4 and all(i['passed'] and i['matched_points']>=30 for i in checks),
            '停点画面与当前瓶身不符')
    if all(i['median_error_mm']<2 and i['p90_error_mm']<4 for i in checks):
        return
    # Keep the project's absolute vision limits. A coherent change is allowed
    # only before full re-localisation, never to validate an existing path.
    require(refit and all(i['matched_points']>=50 and i['centered_median_mm']<.75
                         and i['centered_p90_mm']<1.5 for i in checks)
            and np.linalg.norm(np.ptp([i['median_bias_xyz_mm'] for i in checks],axis=0))<1.,
            '停点画面与当前瓶身不符')
    shift=np.median([i['median_bias_xyz_mm'] for i in checks[:3]],axis=0)
    require(np.linalg.norm(shift)<=5,'停点偏移超过原项目视觉匹配范围')
    return shift/1000


def localize_near(arm,source,folder,g,ref,anchor,c,*,stopped=None,old=None,single=False,client=None):
    """Retake one stationary batch only for a radius fit. Never replay an approach."""
    for attempt in range(2):
        arm.cancel_check()
        stage(arm,'near_capture')
        near=capture_scene(arm,c,source,folder)
        stage(arm,'near_localize')
        stop_bias=None
        if stopped:
            checks=[bp.guard.vision_check(old,fr,fr['joint_deg'],[375,290,552,510]) for fr in near]
            write_json(folder/'stop_registration.json',checks)
            stop_bias=check_stop_registration(checks,refit=source['review_depth_series'])
        if single:
            require(stopped is not None,'现场确认必须关联本次停点')
            write_json(folder/'single_bottle_review.json',dict(source=stopped.name,operator_confirmed=True))
        reviews=None
        previous_fit=stopped and (stopped/'secondary/secondary.json').is_file()
        if single and 'gpu_high_table_socket' in c and previous_fit:
            saved=json.loads((stopped/'secondary/secondary.json').read_text())
            earlier=[read_frame(stopped/'secondary'/('near_%d.npz'%i)) for i in (1,2,3)]
            reviews=reviewed_edges(g,saved['geometry'],earlier,np.asarray(saved['rotation']),
                                   np.asarray(saved['translation_m']))
            write_json(folder/'reviewed_edges.json',dict(source=stopped.name,point_hashes=sorted(reviews)))
        # A failed fit permits remeasurement, never an exception for an unverified obstacle.
        use_review=single and ('gpu_high_table_socket' not in c or reviews is not None)
        try:
            use_surface=client is not None and 'gpu_high_table_socket' in c and active.enabled(c)
            if use_surface:
                arm.event('near_segmentation','独立分割预抓取视角的可见瓶身')
                active.segment_near(client,folder,near,arm.cancel_check)
            refined,dims=relocate(folder,g,ref,near,anchor,c,single=use_review,reviewed=reviews,stop_bias=stop_bias)
            if use_surface:
                report=active.prepare_cloud(folder,ref,near[-1],g,refined,bp.guard.camera)
                if report['mode']=='fused':
                    arm.event('surface_fused',f"两视角融合得到 {report['voxels']} 个瓶身体素")
                else:
                    arm.event('surface_fallback','本轮使用配准后的远景点云 '+report['reason'])
            return near,refined,dims
        except NearRadiusMismatch as error:
            if attempt:
                raise
            arm.cancel_check()
            write_json(folder/'radius_retry.json',dict(reason=str(error)))
            folder.rename(folder.with_name('secondary_radius_first'))
            folder.mkdir()
            arm.event('table_radius_retry',f'{error}，原位重新采集一组 33 帧近景')
        finally:
            for fr in near:
                fr.pop('_depth_series',None)


def localize_for_pick(arm, c, frames, execute, client):
    """Recover once at LOOK, before any approach. Rebuild all image-derived inputs."""
    try:
        g, rows = localize(arm.run, frames, c)
        return frames[-1], g, rows
    except OpeningTooNarrow as error:
        if not (execute and client is not None and c.get('prepare_empty_gripper')
                and c.get('gpu_high_table_socket') and 'prepared_opening' in c
                and not c.get('stationary_look_reference')
                and c.get('bottle_opening_policy') == 'maximum_opening_checked_sweep'
                and c['prepared_opening']['opening_m'] <= error.diameter < LOW):
            raise
        diameter = error.diameter
    import high_table_gpu as gpu
    from piper_gripper import channel
    stage(arm, 'empty_ready')
    frame, q = ht.stationary_window(arm, 'capture', arm.capture)
    verify, _, audit = view_plan(frame, c, arm.cancel_check)
    archive = arm.run / 'before_open_correction'
    archive.mkdir()
    write_json(archive/'sweep.json', audit)
    for name in ('observed.npz', 'observed.png', 'network', 'prepared_opening.json',
                 'view_retry_gripper_opened.json'):
        src = arm.run / name
        if src.exists():
            src.rename(archive/name)
    arm.event('table_open', '实测开口不足，在补拍位按瓶径补张后重拍')
    gpu.prepare_empty(arm, c, q, verify, required_gap_m=diameter)
    c['prepared_opening'] = dict(channel(arm).opening)
    write_json(arm.run/'prepared_opening.json', c['prepared_opening'])
    stage(arm, 'capture')
    frames = capture_scene(arm, c, {})
    stage(arm, 'detection')
    client.analyze_bottle(arm.run/'observed.npz', arm.run/'network', cancel=arm.cancel_check)
    stage(arm, 'localize')
    g, rows = localize(arm.run, frames, c)
    return frames[-1], g, rows


def pick(arm,c,frames,execute,timeout,*,stopped=None,single=False,client=None):
    if stopped:
        arm.event('table_resume_near','复核预抓取停点和开度，不回零、不张爪')
        ref,g,anchor,old=near_record(arm,stopped,gpu='gpu_high_table_socket' in c)
        if 'gpu_high_table_socket' in c:
            require(single,'GPU 近景续抓要求现场确认单瓶')
            c['gpu_resume_receipt']=json.loads((stopped/'primary/gpu_receipt.json').read_text())
        scene=None
    else:
        arm.event('table_plan','按原项目配置拟合瓶身并规划高桌路径')
        folder=arm.run/'primary'
        folder.mkdir()
        stage(arm,'localize')
        ref,g,rows=localize_for_pick(arm,c,frames,execute,client)
        stage(arm,'far_plan')
        if 'prepared_opening' not in c:
            verify,_,audit=view_plan(ref,c,arm.cancel_check)
            write_json(arm.run/'view_plan.json',audit)
        plan,scene=plan_pick(ref,g,rows,c,folder,arm.cancel_check,timeout)
        if not execute:
            print('仅预览，未张爪或接近',flush=True)
            return
        stage(arm,'empty_ready')
        if 'prepared_opening' not in c:
            arm.additional_scene_check=verify
            try:
                jaw.legacy_open(arm, c, ht.open_ready_mm(c))
            finally:
                arm.additional_scene_check=None
    if 'prepared_opening' in c:
        source=dict(c['prepared_opening'])
    else:
        samples=empty_window(arm,'opened')
        source={}
        ht.use_settled_opening(source,c,samples['samples'],measured_scene=True)
        if stopped:
            c['prepared_opening']=dict(source)
    arm.approach_opening=source['opening_mm']
    print('张爪实测反馈',source,flush=True)
    def measured():
        return np.asarray(bp.fresh_bottle_state(arm,arm.approach_opening)['joints_mdeg'],float)/1000

    def approach(before,q,wp,g,scene):
        name=wp['name']
        target=np.asarray(wp['joint_deg'])
        arm.additional_scene_check=None
        qnow=measured()
        options = {}
        if 'gpu_high_table_socket' in c:
            import high_table_gpu
            path, checks = high_table_gpu.recheck(scene, wp, qnow, arm.cancel_check)
            write_json(arm.run/('gpu_'+('primary_' if scene is primary_scene else 'near_')+name+'.json'),
                       dict(trajectory_deg=path.tolist(), checks=checks))
            options.update(trajectory=path, checked_gpu_path=not bp.endpoint_checks_only(arm) and c.get('bottle_motion_profile')=='synchronized')
        elif not np.array_equal(q,qnow) or not np.array_equal(before['joint_deg'],qnow) or name=='grasp':
            scene.approach(name,qnow,target,arm.cancel_check)
        if not bp.endpoint_checks_only(arm):
            arm.additional_scene_check=lambda actual:scene.pose(actual,name,g.get('approach_min_opening_m',LOW))
        if (name=='pregrasp' and scene is primary_scene
                and bp.bottle_capture_settings(c)['stability_gate_enabled']):
            before,_=verify_target(arm,ref,g['reference_roi'],'departure')
        stage(arm,'far_approach' if scene is primary_scene else 'near_'+name)
        arm.event('table_'+name,'项目沿已检查路径接近 '+name)
        bp.approach_bottle(arm,before,qnow,target,g,g.get('approach_min_opening_m',c['actual_max_opening_m']),name,**options)
        arm.additional_scene_check=None
        return target
    primary_scene=scene
    if not stopped:
        wp=plan['approach_route']['waypoints'][0]
        anchor=approach(ref,ref['joint_deg'],wp,g,scene)
    arm.event('table_relocalization','预抓取位静止，重新定位并重算夹持和返回')
    folder=arm.run/'secondary'
    folder.mkdir()
    source.update(anchor_deg=anchor)
    source['review_depth_series']=bool(single and stopped and 'gpu_high_table_socket' in c)
    near,refined,dims=localize_near(arm,source,folder,g,ref,anchor,c,stopped=stopped,
                                    old=old if stopped else None,single=single,client=client)
    stage(arm,'near_plan')
    before=near[-1]
    q=before['joint_deg']
    source.update(geometry=refined,cap_dims=dims)
    plan,scene=plan_pick(before,refined,[refined],c,arm.run,arm.cancel_check,timeout,near=True)
    if dims is not None:
        before,_,_=ht.verify_stationary(arm,source,'secondary',q)
    if not execute:return
    if stopped:
        with (stopped/'near_claim.json').open('x') as claim:
            json.dump(dict(run=arm.run.name),claim)
    for wp in plan['approach_route']['waypoints']:
        target=approach(before,q,wp,refined,scene)
        if dims is None:
            q=measured()
        else:
            before,q,_=ht.verify_stationary(arm,source,wp['name'],target)
    return ht.finish_aligned(arm,c,source,q,plan,scene,execute)


def resume_aligned(arm,c,src,key,execute):
    """Resume only the open-jaw, settled endpoint of the completed GPU approach."""
    src=src.resolve()
    require(src.parent==arm.run.resolve().parent,'停点不属于当前项目')
    load=lambda name:json.loads((src/(name+'.json')).read_text())
    err=load('ERROR')
    task=read_task(src)
    allowed=(stopped_at(src,'grasp_review') and task['reason']=='clearance'
             if task else err['error'].startswith('return 实测凸起余量不足'))
    require(allowed and 0<=time.time()-err['time']<1800
            and load('stop_hold')['arm_hold_sent']
            and not any((src/name).exists() for name in ('STOP','contact.json','grasp_check.json',
                        'gripper_close.jsonl','gripper_close_commands.jsonl','lift_plan.json',
                        'result.json','aligned_claim.json','transfer_plan.json','high_table_grasp_check.json')),
            '不是未闭爪的持瓶返回规划停点，或已续接')
    review=load('secondary/single_bottle_review')
    prior=(src.parent/review['source']).resolve()
    require(review['operator_confirmed'] and prior.parent==src.parent and
            json.loads((prior/'near_claim.json').read_text())['run']==src.name and
            (read_task(prior) or json.loads((prior/'view_reference.json').read_text()))['boot_id']==boot_id(),'预抓取记录与当前停点不符')
    plan=load('plan')
    receipt=load('gpu_receipt')
    motion=load('grasp_motion')
    target=np.asarray(plan['grasp_deg'])
    ht.gpu_proof(plan,receipt)
    require(load('high_table_audit')['target']=='hold_at_observation_1'
            and not plan['placement']['automatic_release']
            and np.allclose(plan['placement']['transition_deg'],VIEW,atol=.001)
            and motion['feedback_synchronized'] and motion['validation_policy']=='continuous'
            and motion['intermediate_geometry_checks'] and motion['intermediate_tracking_guard']
            and max(abs(target-load('gpu_near_grasp')['trajectory_deg'][-1]))<.002
            and max(abs(target-motion['target_deg']))<.002,'不是已完成的 GPU 夹持位接近')
    rows=[json.loads(row) for row in (src/'can_transmit.jsonl').read_text().splitlines()]
    require(not any(row['can_id']=='0x159' for row in rows),'停点记录含夹爪指令')
    anchor=np.array(ht.hold_joints(rows,err))
    require(max(abs(anchor-target))<.30 and max(abs(anchor-motion['actual_deg']))<.15,
            '保持位置偏离已验证的夹持位')
    g=load('geometry')
    require({k:v for k,v in g.items() if k!='grasp_contact_geometry'}==load('secondary/secondary')['geometry'],
            '几何与二次定位记录不符')
    scene=Check(g,c,near_table_rows(g))
    scene.reviewed_low.add(reviewed_return_index(g,key))
    arm.event('table_aligned_review','夹持位重验停点、空爪、瓶盖以及完整持瓶路径')
    source=dict(geometry=g,anchor_deg=anchor,opening_mm=load('view_retry_gripper_opened')['opening_mm'],
                cap_dims=load('secondary/cap')['dimensions'],cap_reference=load('verify_grasp')['cap'])
    ht.verify(source,np.asarray(bp.fresh_bottle_state(arm)['joints_mdeg'])/1000,telemetry(arm))
    samples=empty_window(arm,'opened')
    ht.use_settled_opening(source,c,samples['samples'])
    ref=read_frame(src/'verify_grasp.npz')
    before,q,_=ht.verify_stationary(arm,source,'grasp',anchor)
    match=bp.guard.vision_check(ref,before,q,[305,35,721,508])
    write_json(arm.run/'aligned_review.json',dict(source=src.name,patch=key,match=match,
               proposal=plan['grasp_proposal'],receipt=receipt['sha256'],operator_confirmed=True))
    require(match['passed'] and match['matched_points']>=12 and match['median_error_mm']<2.5
            and match['p90_error_mm']<4 and match['centered_p90_mm']<2,'停点瓶身或相机相对位置变化')
    scene.approach('grasp',q,q,arm.cancel_check)
    write_json(arm.run/'geometry.json',g)
    write_json(arm.run/'plan.json',plan)
    return ht.finish_aligned(arm,c,source,q,plan,scene,execute,src=src)


def reobserve(arm,c,src,execute):
    """Validate a stopped prefix and retrace only the part outside the table."""
    require(src.resolve().parent==arm.run.resolve().parent,'应使用同一项目的任务记录')
    read=lambda name:json.loads((src/name).read_text())
    err=read('ERROR.json')
    require(read_task(src) is None and err['error'].startswith('机身状态变化')
            and read('stop_hold.json')['arm_hold_sent']
            and not any((src/name).exists() for name in ('pregrasp_motion.json','contact.json',
                         'grasp_check.json','reobservation_claim.json','secondary')),
            '停机记录不属于首次接近起段的航向停机')
    ref=read_frame(src/'observed.npz')
    old=read('measured.json')['geometry']
    plan=read('primary/plan.json')
    start=np.asarray(ref['joint_deg'])
    end=np.asarray(plan['pregrasp_deg'])
    require(max(abs(start-LOOK))<.30 and not plan['prepare_required'],'缺少补拍位直接接近记录')
    record=json.loads((src/'joint_stream.jsonl').read_text().splitlines()[-1])
    anchor=np.array(record['command_mdeg'])/1000
    require(max(abs(anchor-start))<7 and max(abs(np.array(record['final_target_mdeg'])/1000-end))<.002,
            '已离开起始段')
    require(np.min(np.max(abs(np.asarray(bp.segment(start,end,spacing=.05))-anchor),axis=1))<.10,
            '原命令不在已检查的接近线上')
    ref.update(minimum_depth_m=.05,can_mask=cv2.erode(
        read_frame(src/'network/masks.npz')['object_1'].astype('uint8')*255,np.ones((5,5),np.uint8)))
    source=dict(anchor_deg=anchor,opening_mm=read('view_retry_gripper_opened.json')['opening_mm'])
    out=arm.run/'interruption'
    out.mkdir()
    arm.event('table_recovery','复核张爪、原接近路径、桌沿和瓶身')
    frames=ht.capture(arm,source,out)
    proofs=[]
    for fr in frames:
        q=fr['joint_deg']
        check=bp.guard.vision_check(ref,fr,q,old['reference_roi'])
        require(check['passed'] and check['matched_points']>=30 and
                np.linalg.norm(check['median_bias_xyz_mm'])<.003*1000 and check['p90_error_mm']<5,
                '停机后目标与本次出发时不一致')
        proofs.append(check)
    verify,goal,audit=view_plan(frames[-1],c,arm.cancel_check,recovery=start)
    require(abs(audit['edge']['near_y_m']-old['table']['edge']['near_y_m'])<.008,
            '桌沿在停机后发生变化')
    # A pre-segmentation retreat must also stay outside the entire new table
    # half-space, even though the original obstacle scene already passed.
    previous=Check(old,c,[old])
    path=[previous.segment('pregrasp',q,goal,cancel=arm.cancel_check,empty_opening=w)
          for w in (LOW,c['actual_max_opening_m'])]
    write_json(out/'reobserve.json',dict(registration=proofs,audit=audit,path=path))
    print('停点复核通过，返回补拍位',audit,flush=True)
    if not execute:return
    def guard(actual):
        verify(actual)
        jaw.check_wrist(arm,actual,ht.MIN_OPEN_FEEDBACK_MM,'短退期间开度变化')
        previous.pose(actual,'pregrasp',LOW)
    grip=telemetry(arm)
    fresh=np.asarray(bp.fresh_bottle_state(arm,source['opening_mm'])['joints_mdeg'])/1000
    ht.verify(source,fresh,grip)
    require(max(abs(fresh-q))<.15,'短退前反馈变化')
    guard(fresh)
    with (src/'reobservation_claim.json').open('x') as claim:
        json.dump(dict(run=arm.run.name),claim)
    arm.additional_scene_check=guard
    speed=arm.speed
    try:
        arm.speed=min(speed,c['bottle_active_perception']['speed_percent'])
        bp.go_bottle_observation(arm,goal,holding=grip['opening_mm'])
    finally:
        arm.additional_scene_check=None
        arm.speed=speed
    fr,actual=verify_target(arm,ref,old['reference_roi'],'rephoto')
    unloaded(actual,telemetry(arm),LOOK)
    stage(arm,'rephoto')



