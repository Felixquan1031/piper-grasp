"""Solid convex finger semantics on CUDA; synthetic geometry, no hardware."""
from pathlib import Path
import sys

import numpy as np
import pytest

torch=pytest.importorskip('torch')
wp=pytest.importorskip('warp')
trimesh=pytest.importorskip('trimesh')
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from gpu_mesh_collision import MeshCollision


@pytest.mark.parametrize('convex,offset,expected',[
    ((),0.,0),  # Raw BVH meshes have surface-intersection semantics.
    (('outer',),0.,1),  # A mesh triangle wholly inside a convex solid collides.
    (('inner',),0.,0),  # A BVH shell does not become a solid volume.
    (('outer','inner'),0.,1),
    (('outer',),1.1,1),  # Touching the original convex boundary.
    (('outer',),1.2,0),
])
@pytest.mark.parametrize('reverse',[False,True])
def test_convex_containment_preserves_collision_object_semantics(convex,offset,expected,reverse):
    wp.init()
    meshes={'outer':trimesh.creation.box(extents=[2.,2.,2.]),
            'inner':trimesh.creation.box(extents=[.2,.2,.2])}
    if reverse:meshes=dict(reversed(list(meshes.items())))
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        collision=MeshCollision(meshes,set(),convex_links=convex)
    frames={name:torch.eye(4,device='cuda',dtype=torch.float64)[None] for name in meshes}
    frames['inner'][0,0,3]=offset
    hits=collision.self_collisions(frames).cpu().numpy()
    assert int(np.sum(hits))==expected
