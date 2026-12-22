"""Actual CUDA narrow-phase tests, independent of camera/CAN and cuRobo models."""
from pathlib import Path
import sys

import numpy as np
import pytest

wp=pytest.importorskip('warp')
torch=pytest.importorskip('torch')
if not torch.cuda.is_available():pytest.skip('CUDA unavailable',allow_module_level=True)
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from gpu_mesh_collision import convex_cylinder_distance,triangle_intersection,cylinder_pair_distances


@wp.kernel
def triangle_distance_cases(triangles:wp.array2d(dtype=wp.vec3d),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    out[i]=convex_cylinder_distance(triangles[i,0],triangles[i,1],triangles[i,2],0,
                                   wp.mat44d(0.0),wp.vec3d(0.0),wp.float64(.01),wp.float64(.01))


@wp.kernel
def triangle_intersection_cases(first:wp.array2d(dtype=wp.vec3d),second:wp.array2d(dtype=wp.vec3d),out:wp.array(dtype=int)):
    i=wp.tid()
    out[i]=int(triangle_intersection(first[i,0],first[i,1],first[i,2],second[i,0],second[i,1],second[i,2]))


@wp.kernel
def box_distance_cases(poses:wp.array(dtype=wp.mat44d),out:wp.array(dtype=wp.float64)):
    i=wp.tid()
    out[i]=convex_cylinder_distance(wp.vec3d(0.0),wp.vec3d(0.0),wp.vec3d(0.0),1,
        poses[i],wp.vec3d(.01),wp.float64(.01),wp.float64(.01))


def test_analytic_cylinder_support_planes_include_contact_and_old_distance_thresholds():
    rng=np.random.default_rng(11)
    normals=rng.normal(size=(128,3));normals/=np.linalg.norm(normals,axis=1)[:,None]
    # Positive distances include the existing 2, 3 and 7.5 mm thresholds,
    # with neighbouring cases rather than a new physical clearance.
    distances=np.resize(np.array([-.001,0.,.0019999,.0020001,.0029999,.0030001,.0074999,.0075001]),128)
    triangles=[]
    for normal,distance in zip(normals,distances):
        axis=np.eye(3)[np.argmin(abs(normal))]
        first=np.cross(normal,axis);first/=np.linalg.norm(first);second=np.cross(normal,first)
        support=.01*np.linalg.norm(normal[:2])+.01*abs(normal[2])
        origin=normal*(support+distance)
        triangles.append([origin-first-second,origin+first-second,origin+second])
    data=wp.array(np.asarray(triangles),dtype=wp.vec3d,device='cuda')
    out=wp.empty(128,dtype=wp.float64,device='cuda')
    wp.launch(triangle_distance_cases,dim=128,inputs=[data,out],device='cuda')
    np.testing.assert_allclose(out.numpy(),np.maximum(distances,0.),atol=2e-9,rtol=0.)


@pytest.mark.parametrize('scale',[1.,1e-3,1e-6])
def test_self_collision_keeps_separated_tiny_stl_faces_separate(scale):
    a=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])*scale
    first=np.repeat(a[None],5,axis=0)
    second=np.array([a+[0,0,scale*.001],a,a+np.array([.2,.2,0])*scale,
        a+np.array([.6,.6,0])*scale,[[.2*scale,.2*scale,-scale],[.2*scale,.2*scale,scale],[.3*scale,.2*scale,0]]])
    out=wp.zeros(5,dtype=int,device='cuda')
    wp.launch(triangle_intersection_cases,dim=5,inputs=[
        wp.array(first,dtype=wp.vec3d,device='cuda'),wp.array(second,dtype=wp.vec3d,device='cuda'),out],device='cuda')
    np.testing.assert_array_equal(out.numpy(),[0,1,1,0,1])


def test_analytic_box_cylinder_distances_cover_radial_axial_and_diagonal_cases():
    positions=np.array([[.03,0,0],[0,0,.03],[.03,.03,0],[0,0,0],[.02,0,0]])
    poses=np.repeat(np.eye(4)[None],len(positions),axis=0);poses[:,:3,3]=positions
    expected=[.01,.01,np.sqrt(.02**2+.02**2)-.01,0.,0.]
    out=wp.empty(len(poses),dtype=wp.float64,device='cuda')
    wp.launch(box_distance_cases,dim=len(poses),inputs=[wp.array(poses,dtype=wp.mat44d,device='cuda'),out],device='cuda')
    np.testing.assert_allclose(out.numpy(),expected,atol=2e-9,rtol=0.)


def test_carried_cylinder_distances_cover_original_two_mm_contact_threshold():
    positions=np.array([[0,0,0],[.025,0,0],[.0269999,0,0],[.0270001,0,0],
                        [0,0,.035],[.035,0,.04],[.05,.04,.06]])
    poses=np.repeat(np.eye(4)[None],len(positions),axis=0);poses[:,:3,3]=positions
    radial=np.maximum(0,np.linalg.norm(positions[:,:2],axis=1)-.025)
    vertical=np.maximum(0,abs(positions[:,2])-.03)
    expected=np.hypot(radial,vertical)
    out=wp.empty(len(poses),dtype=wp.float64,device='cuda')
    wp.launch(cylinder_pair_distances,dim=len(poses),inputs=[wp.array(poses,dtype=wp.mat44d,device='cuda'),
        .015,.02,.01,.01,out],device='cuda')
    np.testing.assert_allclose(out.numpy(),expected,atol=2e-9,rtol=0.)


def test_carried_cylinder_can_rotate_relative_to_upright_obstacles():
    poses=np.repeat(np.eye(4)[None],3,axis=0)
    poses[:,:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
    poses[:,:3,3]=[[.04,0,0],[.03,0,0],[0,0,0]]
    out=wp.empty(len(poses),dtype=wp.float64,device='cuda')
    wp.launch(cylinder_pair_distances,dim=len(poses),inputs=[wp.array(poses,dtype=wp.mat44d,device='cuda'),
        .015,.02,.01,.01,out],device='cuda')
    np.testing.assert_allclose(out.numpy(),[.01,0.,0.],atol=2e-9,rtol=0.)


def test_cylinder_wholly_inside_solid_opening_sweep_is_a_collision():
    import trimesh
    from gpu_mesh_collision import MeshCollision
    collision=MeshCollision({'finger':trimesh.creation.box(extents=[.1,.1,.1])},(),
                            convex_links=('finger',))
    pose=torch.eye(4,device='cuda',dtype=torch.float64)[None]
    camera=pose.clone();camera[:,0,3]=1.
    distance,_=collision.object_distances({'finger':pose},pose,.001,.002,camera)
    assert distance.item()==0.
    outside=pose.clone();outside[:,0,3]=.1
    distance,_=collision.object_distances({'finger':pose},outside,.001,.002,camera)
    np.testing.assert_allclose(distance.cpu().numpy(),[[.049]],atol=2e-9,rtol=0.)
