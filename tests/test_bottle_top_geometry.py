"""Known geometry cases for nonplanar lids; no robot/camera connection."""
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from bottle_top_geometry import estimate_depth_cap,estimate_round_top


def scene(radius=.028,height=.15):
    rng=np.random.default_rng(93);bottom=np.array([.43,.02,.015]);axis=np.array([0.,0,1.])
    focus=bottom+[0,0,height*.65];origin=focus+[-.30,-.02,.16]
    z=focus-origin;z/=np.linalg.norm(z);x=np.cross(z,[0,0,1.]);x/=np.linalg.norm(x);y=np.cross(z,x)
    t=np.eye(4);t[:3,:3]=np.c_[x,y,z];t[:3,3]=origin
    k=np.array([[620.,0,424],[0,620,265],[0,0,1]])
    theta=np.linspace(0,2*np.pi,360,endpoint=False)
    circle=radius*np.c_[np.cos(theta),np.sin(theta),np.zeros(360)]
    surface=np.r_[bottom+circle,bottom+circle+[0,0,height]]
    pc=(surface-origin)@t[:3,:3]
    pix=cv2.projectPoints(pc,np.zeros(3),np.zeros(3),k,np.zeros(8))[0].reshape(-1,2)
    mask=np.zeros((530,848),np.uint8);cv2.fillConvexPoly(mask,cv2.convexHull(np.rint(pix).astype(np.int32)),1)
    # A recessed, smoothly uneven lid: same upper rim, intentionally not flat.
    angle=rng.uniform(0,2*np.pi,800);r=radius*np.sqrt(rng.uniform(0,1,800))
    lid=bottom+np.c_[r*np.cos(angle),r*np.sin(angle),height-.006*(1-r/radius)**2]
    angle=rng.uniform(0,2*np.pi,800)
    body=bottom+np.c_[radius*np.cos(angle),radius*np.sin(angle),rng.uniform(.02,height,800)]
    points=np.r_[lid,body]+rng.normal(0,.0002,(1600,3))
    frame={'depth':np.ones(mask.shape),'camera_matrix':k,'distortion':np.zeros(8)}
    geometry={'bottom_center_m':bottom,'axis':axis,'radius_m':radius,'height_m':height*.98}
    return frame,t,mask,points,geometry


@pytest.mark.parametrize('radius,height',[(.018,.12),(.028,.15),(.034,.22)])
def test_round_rim_recovers_size_with_recessed_lid(radius,height):
    f,t,m,p,g=scene(radius,height);result=estimate_round_top(f,t,m,p,g)
    assert abs(result['height_m']-height)<.002
    assert abs(result['top_radius_m']-radius)<.002
    assert result['collision_height_m']>height
    assert result['height_uncertainty_mm']<=3


def test_rgb_cannot_pass_when_top_depth_is_missing_or_displaced():
    f,t,m,p,g=scene()
    for cloud in (p[p[:,2]<.12],p+np.array([0,0,.025])):
        with pytest.raises(RuntimeError,match='深度|突出物'):
            estimate_round_top(f,t,m,cloud,g)


def test_protruding_object_is_not_trimmed_out_as_lid_noise():
    f,t,m,p,g=scene()
    p=np.r_[p,np.tile(np.array(g['bottom_center_m'])+[0,0,.18],(12,1))]
    with pytest.raises(RuntimeError,match='突出物'):
        estimate_round_top(f,t,m,p,g)


def test_cropped_and_rectangular_top_are_rejected():
    f,t,m,p,g=scene()
    m[:,:]=0;m[0:280,380:450]=1
    with pytest.raises(RuntimeError,match='裁切'):estimate_round_top(f,t,m,p,g)
    m[:,:]=0;m[160:400,380:470]=1
    with pytest.raises(RuntimeError):estimate_round_top(f,t,m,p,g)


def depth_cap_scene(*,count=40,scatter=.0004,narrow=False):
    rng=np.random.default_rng(14);bottom=np.array([.46,.03,.012]);axis=np.array([0.,0.,1.])
    geometry={'bottom_center_m':bottom,'axis':axis,'radius_m':.029,'height_m':.131}
    x=rng.uniform(-.010,.010,count)
    y=(rng.uniform(-.010,.010,count) if not narrow else rng.uniform(-.001,.001,count))
    z=.212+rng.normal(0,scatter,count)
    cap=bottom+np.c_[x,y,z]
    body=bottom+np.c_[rng.uniform(-.025,.025,200),rng.uniform(-.025,.025,200),rng.uniform(.02,.13,200)]
    return np.r_[body,cap],geometry


def test_disconnected_depth_cap_recovers_transparent_bottle_height():
    points,geometry=depth_cap_scene();result=estimate_depth_cap(points,geometry)
    assert result['method']=='semantic_mask_depth_cap'
    assert abs(result['height_m']-.2135)<.002
    assert result['collision_height_m']>result['height_m']
    assert result['cap_points']>=15
    assert min(result['support_spans_mm'])>=8


@pytest.mark.parametrize('kwargs,match',[
    ({'count':12},'不足'),
    ({'narrow':True},'二维覆盖'),
    ({'scatter':.006},'不足|稳定平面'),
])
def test_depth_cap_rejects_sparse_narrow_or_rough_support(kwargs,match):
    points,geometry=depth_cap_scene(**kwargs)
    with pytest.raises(RuntimeError,match=match):estimate_depth_cap(points,geometry)
