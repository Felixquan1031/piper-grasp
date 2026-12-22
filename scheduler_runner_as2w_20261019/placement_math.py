"""Pure placement geometry shared by the PC and runner; no hardware imports."""
import math

MAX_EXTRAPOLATION_M = .30
BOTTLE_RELEASE_HEIGHT_OFFSET_M = .05
BAG_RELEASE_HEIGHT_OFFSET_M = .30


def release_height_offset(action):
    """Offsets from the immutable taught bottle reference, in arm-base Z."""
    if action in ('grasp_bottle','place_only_home'):return BOTTLE_RELEASE_HEIGHT_OFFSET_M
    if action=='grasp_bag':return BAG_RELEASE_HEIGHT_OFFSET_M
    raise ValueError('标定放置动作无效')


def _weights(point, a, b, c):
    x,y=point[0]-a[0],point[1]-a[1]
    bx,by=b[0]-a[0],b[1]-a[1];cx,cy=c[0]-a[0],c[1]-a[1]
    determinant=bx*cy-by*cx
    if abs(determinant)<1e-12:raise ValueError('Degenerate taught placement triangle')
    u=(x*cy-y*cx)/determinant;v=(bx*y-by*x)/determinant
    return [1-u-v,u,v]


def region_weights(model, xy, max_extrapolation_m=0.):
    """Return weights at the nearest supported point, never clamp the robot pose."""
    points=model['taught_robot_xy_m']
    triangles=model.get('region_triangles',[[0,1,2]])
    def inside(point):
        for indices in triangles:
            values=_weights(point,*(points[i] for i in indices))
            if min(values)>=-1e-8:
                values=[max(0.,v) for v in values];total=sum(values)
                weights=[0.]*len(points)
                for i,value in zip(indices,values):weights[i]=value/total
                return weights
        return None
    weights=inside(xy)
    if weights is not None:return weights,list(xy),0.
    candidates=[]
    for indices in triangles:
        for i,j in zip(indices,indices[1:]+indices[:1]):
            a,b=points[i],points[j];edge=[b[k]-a[k] for k in range(2)]
            norm=sum(v*v for v in edge)
            if norm<1e-12:raise ValueError('Repeated taught placement position')
            t=max(0.,min(1.,sum((xy[k]-a[k])*edge[k] for k in range(2))/norm))
            projected=[a[k]+t*edge[k] for k in range(2)]
            candidates.append(projected)
    closest=min(candidates,key=lambda p:math.dist(p,xy));distance=math.dist(closest,xy)
    if distance>max_extrapolation_m+1e-9:
        raise ValueError('AS2W 超出放置标定邻域，请靠近示教位置或选择原固定放置')
    weights=inside(closest)
    if weights is None:raise ValueError('Taught placement region is invalid')
    return weights,closest,distance


def bottle_center(model, pose, max_extrapolation_m=MAX_EXTRAPOLATION_M):
    fit=model['planar_fit'];yaw=pose['yaw_rad'];c,s=math.cos(yaw),math.sin(yaw)
    u=fit['tcp_offset_in_robot_reference_xy_m'];rotation=fit['R_arm_map_xy']
    point=[pose['x']+c*u[0]-s*u[1],pose['y']+s*u[0]+c*u[1]]
    center=[sum(rotation[i][j]*point[j] for j in range(2))+fit['t_arm_map_xy_m'][i] for i in range(2)]
    center.append(model['nominal_tcp_height_in_arm_base_m'])
    residuals=model.get('taught_residuals_arm_xyz_m')
    if residuals is not None:
        weights,_,_=region_weights(model,[pose['x'],pose['y']],max_extrapolation_m)
        if len(residuals)!=len(weights):raise ValueError('Taught placement correction count differs')
        center=[v+sum(w*r[axis] for w,r in zip(weights,residuals)) for axis,v in enumerate(center)]
    return center
