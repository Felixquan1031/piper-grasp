"""CUDA narrow phase on original triangles, analytic cylinders and boxes.

The float32 BVH is only a candidate generator; all narrow-phase coordinates
and distance calculations use float64. Broad-phase rounding padding never
enters a physical distance or collision decision.
"""
from __future__ import annotations

import numpy as np
import gemini305g_geometry as housing
import warp as wp


@wp.struct
class Simplex:
    a: wp.vec3d
    b: wp.vec3d
    c: wp.vec3d
    d: wp.vec3d
    point: wp.vec3d
    count: int


@wp.func
def point_simplex(a: wp.vec3d):
    out = Simplex()
    out.a = a; out.point = a; out.count = 1
    return out


@wp.func
def closest_edge(a: wp.vec3d, b: wp.vec3d):
    delta = b - a
    denominator = wp.dot(delta, delta)
    fraction = wp.float64(0.0)
    if denominator > wp.float64(1.0e-30):
        fraction = wp.clamp(-wp.dot(a, delta) / denominator, wp.float64(0.0), wp.float64(1.0))
    out = point_simplex(a)
    if fraction >= wp.float64(1.0):
        out = point_simplex(b)
    elif fraction > wp.float64(0.0):
        out.b = b; out.count = 2; out.point = a + fraction * delta
    return out


@wp.func
def closest_triangle(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d):
    ab = b - a; ac = c - a
    normal = wp.cross(ab, ac)
    if wp.dot(normal, normal) <= wp.float64(1.0e-30):
        out = closest_edge(a, b)
        second = closest_edge(a, c); third = closest_edge(b, c)
        if wp.dot(second.point, second.point) < wp.dot(out.point, out.point):
            out = second
        if wp.dot(third.point, third.point) < wp.dot(out.point, out.point):
            out = third
        return out
    ap = -a; d1 = wp.dot(ab, ap); d2 = wp.dot(ac, ap)
    if d1 <= wp.float64(0.0) and d2 <= wp.float64(0.0):
        return point_simplex(a)
    bp = -b; d3 = wp.dot(ab, bp); d4 = wp.dot(ac, bp)
    if d3 >= wp.float64(0.0) and d4 <= d3:
        return point_simplex(b)
    vc = d1 * d4 - d3 * d2
    if vc <= wp.float64(0.0) and d1 >= wp.float64(0.0) and d3 <= wp.float64(0.0):
        return closest_edge(a, b)
    cp = -c; d5 = wp.dot(ab, cp); d6 = wp.dot(ac, cp)
    if d6 >= wp.float64(0.0) and d5 <= d6:
        return point_simplex(c)
    vb = d5 * d2 - d1 * d6
    if vb <= wp.float64(0.0) and d2 >= wp.float64(0.0) and d6 <= wp.float64(0.0):
        return closest_edge(a, c)
    va = d3 * d6 - d5 * d4
    if va <= wp.float64(0.0) and d4 - d3 >= wp.float64(0.0) and d5 - d6 >= wp.float64(0.0):
        return closest_edge(b, c)
    out = Simplex(); out.a = a; out.b = b; out.c = c; out.count = 3
    denominator = va + vb + vc
    out.point = a + (vb / denominator) * ab + (vc / denominator) * ac
    return out


@wp.func
def closest_simplex(s: Simplex):
    if s.count == 1:
        return point_simplex(s.a)
    if s.count == 2:
        return closest_edge(s.a, s.b)
    if s.count == 3:
        return closest_triangle(s.a, s.b, s.c)
    degenerate = wp.abs(wp.dot(wp.cross(s.b - s.a, s.c - s.a), s.d - s.a)) < wp.float64(1.0e-24)
    out = Simplex(); out.count = 4; out.point = wp.vec3d(0.0)
    best = wp.float64(1.0e30)
    for face in range(4):
        a = s.a; b = s.b; c = s.c; opposite = s.d
        if face == 1:
            b = s.c; c = s.d; opposite = s.b
        elif face == 2:
            b = s.d; c = s.b; opposite = s.c
        elif face == 3:
            a = s.b; b = s.d; c = s.c; opposite = s.a
        normal = wp.cross(b - a, c - a)
        outside = wp.dot(normal, -a) * wp.dot(normal, opposite - a) < wp.float64(0.0)
        if outside or degenerate:
            candidate = closest_triangle(a, b, c)
            distance = wp.dot(candidate.point, candidate.point)
            if distance < best:
                best = distance; out = candidate
    return out


@wp.func
def support(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, kind: int,
            pose: wp.mat44d, half: wp.vec3d, direction: wp.vec3d,
            radius: wp.float64, height: wp.float64):
    pa = a
    if kind == 0:
        maximum = wp.dot(a, direction)
        if wp.dot(b, direction) > maximum:
            pa = b; maximum = wp.dot(b, direction)
        if wp.dot(c, direction) > maximum:
            pa = c
    else:
        local = wp.vec3d(
            pose[0, 0] * direction[0] + pose[1, 0] * direction[1] + pose[2, 0] * direction[2],
            pose[0, 1] * direction[0] + pose[1, 1] * direction[1] + pose[2, 1] * direction[2],
            pose[0, 2] * direction[0] + pose[1, 2] * direction[1] + pose[2, 2] * direction[2])
        corner = wp.vec3d(half[0], half[1], half[2])
        if kind == 2:
            radial = wp.sqrt(local[0]*local[0]+local[1]*local[1])
            corner=wp.vec3d(0.0)
            if radial > wp.float64(1.0e-30):
                corner[0]=half[0]*local[0]/radial
                corner[1]=half[0]*local[1]/radial
            if local[2] > wp.float64(0.0):corner[2]=half[2]
            elif local[2] < wp.float64(0.0):corner[2]=-half[2]
        else:
            for axis in range(3):
                if local[axis] < wp.float64(0.0):
                    corner[axis] = -half[axis]
        pa = wp.transform_point(pose, corner)
    opposite = -direction
    radial = wp.sqrt(opposite[0] * opposite[0] + opposite[1] * opposite[1])
    pb = wp.vec3d(0.0)
    if radial > wp.float64(1.0e-30):
        pb[0] = radius * opposite[0] / radial
        pb[1] = radius * opposite[1] / radial
    if opposite[2] > wp.float64(0.0):
        pb[2] = height
    elif opposite[2] < wp.float64(0.0):
        pb[2] = -height
    return pa - pb


@wp.func
def convex_cylinder_distance(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                             kind: int, pose: wp.mat44d, half: wp.vec3d,
                             radius: wp.float64, height: wp.float64):
    direction = wp.vec3d(1.0, 0.0, 0.0)
    s = point_simplex(support(a, b, c, kind, pose, half, direction, radius, height))
    for iteration in range(256):
        distance2 = wp.dot(s.point, s.point)
        if distance2 <= wp.float64(1.0e-20):
            return wp.float64(0.0)
        vertex = support(a, b, c, kind, pose, half, -s.point, radius, height)
        gap = distance2 - wp.dot(s.point, vertex)
        if gap <= wp.float64(1.0e-12) * wp.sqrt(distance2):
            return wp.sqrt(distance2)
        if s.count == 1:
            s.b = vertex; s.count = 2
        elif s.count == 2:
            s.c = vertex; s.count = 3
        else:
            s.d = vertex; s.count = 4
        s = closest_simplex(s)
    return wp.length(s.point)


@wp.func
def component_min(a: wp.vec3d, b: wp.vec3d):
    return wp.vec3d(wp.min(a[0], b[0]), wp.min(a[1], b[1]), wp.min(a[2], b[2]))


@wp.func
def component_max(a: wp.vec3d, b: wp.vec3d):
    return wp.vec3d(wp.max(a[0], b[0]), wp.max(a[1], b[1]), wp.max(a[2], b[2]))


@wp.func
def separating_axis(axis: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                    d: wp.vec3d, e: wp.vec3d, f: wp.vec3d):
    length=wp.length(axis)
    if length==wp.float64(0.0):
        return False
    unit=axis/length
    first_min=wp.min(wp.min(wp.dot(unit,a),wp.dot(unit,b)),wp.dot(unit,c))
    first_max=wp.max(wp.max(wp.dot(unit,a),wp.dot(unit,b)),wp.dot(unit,c))
    second_min=wp.min(wp.min(wp.dot(unit,d),wp.dot(unit,e)),wp.dot(unit,f))
    second_max=wp.max(wp.max(wp.dot(unit,d),wp.dot(unit,e)),wp.dot(unit,f))
    return first_min>second_max+wp.float64(1.0e-12) or second_min>first_max+wp.float64(1.0e-12)


@wp.func
def triangle_intersection(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                          d: wp.vec3d, e: wp.vec3d, f: wp.vec3d):
    # Normalize projection axes: a fixed epsilon on unnormalized plane
    # equations incorrectly treats small STL faces as coplanar.
    first_normal=wp.cross(b-a,c-a);second_normal=wp.cross(e-d,f-d)
    if separating_axis(first_normal,a,b,c,d,e,f) or separating_axis(second_normal,a,b,c,d,e,f):
        return False
    for i in range(3):
        first=b-a
        if i==1:first=c-b
        elif i==2:first=a-c
        if separating_axis(wp.cross(first_normal,first),a,b,c,d,e,f):return False
        for j in range(3):
            second=e-d
            if j==1:second=f-e
            elif j==2:second=d-f
            if separating_axis(wp.cross(first,second),a,b,c,d,e,f):return False
            if i==0 and separating_axis(wp.cross(second_normal,second),a,b,c,d,e,f):return False
    return True


@wp.kernel
def cylinder_triangles(triangles: wp.array2d(dtype=wp.vec3d), owners: wp.array(dtype=int),
                       poses: wp.array2d(dtype=wp.mat44d), radius: wp.float64, height: wp.float64,
                       distances: wp.array2d(dtype=wp.float64)):
    batch, index = wp.tid()
    link = owners[index]; pose = poses[batch, link]
    a = wp.transform_point(pose, triangles[index, 0])
    b = wp.transform_point(pose, triangles[index, 1])
    c = wp.transform_point(pose, triangles[index, 2])
    lower = component_min(component_min(a, b), c)
    upper = component_max(component_max(a, b), c)
    gap = wp.vec3d(wp.max(wp.max(lower[0] - radius, -radius - upper[0]), wp.float64(0.0)),
                   wp.max(wp.max(lower[1] - radius, -radius - upper[1]), wp.float64(0.0)),
                   wp.max(wp.max(lower[2] - height, -height - upper[2]), wp.float64(0.0)))
    if wp.dot(gap, gap) >= distances[batch, link] * distances[batch, link]:
        return
    distance = convex_cylinder_distance(a, b, c, 0, wp.mat44d(0.0), wp.vec3d(0.0), radius, height)
    wp.atomic_min(distances, batch, link, distance)


@wp.kernel
def initial_distances(meshes: wp.array(dtype=wp.uint64), offsets: wp.array(dtype=int),
                      triangles: wp.array2d(dtype=wp.vec3d), poses: wp.array2d(dtype=wp.mat44d),
                      inverse_poses: wp.array2d(dtype=wp.mat44d), radius: wp.float64,
                      height: wp.float64, distances: wp.array2d(dtype=wp.float64)):
    batch, link = wp.tid()
    center = wp.transform_point(inverse_poses[batch, link], wp.vec3d(0.0))
    query = wp.mesh_query_point_no_sign(meshes[link], wp.vec3(center), 1.0e6)
    result = wp.float64(1.0e6)
    if query.result:
        index = offsets[link] + query.face
        pose = poses[batch, link]
        a = wp.transform_point(pose, triangles[index, 0])
        b = wp.transform_point(pose, triangles[index, 1])
        c = wp.transform_point(pose, triangles[index, 2])
        closest = closest_triangle(a, b, c).point
        radial = wp.max(wp.sqrt(closest[0] * closest[0] + closest[1] * closest[1]) - radius, wp.float64(0.0))
        vertical = wp.max(wp.abs(closest[2]) - height, wp.float64(0.0))
        result = wp.sqrt(radial * radial + vertical * vertical)
    distances[batch, link] = result


@wp.kernel
def box_distances(poses: wp.array(dtype=wp.mat44d), radius: wp.float64, height: wp.float64,
                  half: wp.vec3d, distances: wp.array(dtype=wp.float64)):
    batch = wp.tid()
    distances[batch] = convex_cylinder_distance(wp.vec3d(0.0), wp.vec3d(0.0), wp.vec3d(0.0),
                                                1, poses[batch], half, radius, height)


@wp.kernel
def cylinder_pair_distances(poses:wp.array(dtype=wp.mat44d),first_radius:wp.float64,
                            first_half_height:wp.float64,second_radius:wp.float64,
                            second_half_height:wp.float64,distances:wp.array(dtype=wp.float64)):
    batch=wp.tid()
    distances[batch]=convex_cylinder_distance(wp.vec3d(0.0),wp.vec3d(0.0),wp.vec3d(0.0),
        2,poses[batch],wp.vec3d(first_radius,first_radius,first_half_height),
        second_radius,second_half_height)


@wp.kernel
def mesh_self_intersections(triangles: wp.array2d(dtype=wp.vec3d), owners: wp.array(dtype=int),
                            offsets: wp.array(dtype=int), meshes: wp.array(dtype=wp.uint64),
                            relative: wp.array3d(dtype=wp.mat44d), active: wp.array3d(dtype=int),
                            hits: wp.array3d(dtype=int), link_count: int):
    batch, index = wp.tid()
    first = owners[index]
    for second in range(link_count):
        if active[batch, first, second] == 0 or hits[batch, first, second] != 0:
            continue
        pose = relative[batch, first, second]
        a = wp.transform_point(pose, triangles[index, 0])
        b = wp.transform_point(pose, triangles[index, 1])
        c = wp.transform_point(pose, triangles[index, 2])
        # Outward rounding for the float32 BVH; narrow phase uses no padding.
        lo = wp.vec3(component_min(component_min(a, b), c) - wp.vec3d(1.0e-6))
        hi = wp.vec3(component_max(component_max(a, b), c) + wp.vec3d(1.0e-6))
        query = wp.mesh_query_aabb(meshes[second], lo, hi)
        for face in query:
            triangle = offsets[second] + face
            hit = triangle_intersection(a, b, c, triangles[triangle, 0],
                                         triangles[triangle, 1], triangles[triangle, 2])
            if hit:
                wp.atomic_max(hits, batch, first, second, 1)
                break


@wp.kernel
def convex_containment(points: wp.array(dtype=wp.vec3d), first: wp.array(dtype=int),
                       second: wp.array(dtype=int), normals: wp.array(dtype=wp.vec3d),
                       anchors: wp.array(dtype=wp.vec3d), starts: wp.array(dtype=int),
                       ends: wp.array(dtype=int), relative: wp.array3d(dtype=wp.mat44d),
                       active: wp.array3d(dtype=int), hits: wp.array3d(dtype=int)):
    batch,index=wp.tid()
    a=first[index];b=second[index];lo=wp.min(a,b);hi=wp.max(a,b)
    if active[batch,lo,hi]!=0 and hits[batch,lo,hi]==0:
        point=wp.transform_point(relative[batch,a,b],points[index])
        inside=bool(True)
        for face in range(starts[b],ends[b]):
            if wp.dot(normals[face],point-anchors[face])>wp.float64(1.0e-12):
                inside=False
                break
        if inside:wp.atomic_max(hits,batch,lo,hi,1)


class MeshCollision:
    def __init__(self, meshes, ignore, *, device='cuda:0',convex_links=()):
        import torch
        wp.init()
        self.device=device;self.names=list(meshes);self.meshes=[]
        triangles=[];owners=[];offsets=[];offset=0
        for index,(name,mesh) in enumerate(meshes.items()):
            vertices=np.asarray(mesh.vertices,np.float64);faces=np.asarray(mesh.faces,np.int32)
            self.meshes.append(wp.Mesh(points=wp.array(vertices,dtype=wp.vec3,device=device),
                                       indices=wp.array(faces.reshape(-1),dtype=int,device=device)))
            offsets.append(offset);offset+=len(faces)
            triangles.append(vertices[faces]);owners.extend([index]*len(faces))
        self.triangle_count=offset
        self.triangles=wp.array(np.concatenate(triangles),dtype=wp.vec3d,device=device)
        self.owners=wp.array(owners,dtype=int,device=device)
        self.offsets=wp.array(offsets,dtype=int,device=device)
        self.ids=wp.array([mesh.id for mesh in self.meshes],dtype=wp.uint64,device=device)
        enabled=np.zeros((len(self.names),len(self.names)),np.int32)
        bounds=[]
        for index,name in enumerate(self.names):
            v=np.asarray(meshes[name].vertices)
            bounds.append([v.min(axis=0),v.max(axis=0)])
            for second in range(index+1,len(self.names)):
                if frozenset([name,self.names[second]]) not in ignore:enabled[index,second]=1
        self.enabled=torch.as_tensor(enabled,device=device)
        self.bounds=torch.as_tensor(np.asarray(bounds),device=device,dtype=torch.float64)
        self.containment_count=0;self.convex_planes={}
        if convex_links:
            normals=[];anchors=[];starts=[];ends=[];points=[];first=[];second=[]
            for name in self.names:
                starts.append(len(normals))
                if name in convex_links:
                    mesh=meshes[name]
                    self.convex_planes[name]=(
                        torch.as_tensor(np.array(mesh.face_normals,copy=True),device=device,dtype=torch.float64),
                        torch.as_tensor(np.asarray(mesh.vertices)[np.asarray(mesh.faces)[:,0]],device=device,dtype=torch.float64))
                    normals.extend(np.asarray(mesh.face_normals,np.float64))
                    anchors.extend(np.asarray(mesh.vertices)[np.asarray(mesh.faces)[:,0]])
                ends.append(len(normals))
            for a in range(len(self.names)):
                for b in range(a+1,len(self.names)):
                    if not enabled[a,b]:continue
                    for left,right in ((a,b),(b,a)):
                        if self.names[right] not in convex_links:continue
                        vertices=np.unique(np.asarray(meshes[self.names[left]].vertices,np.float64),axis=0)
                        points.extend(vertices);first.extend([left]*len(vertices));second.extend([right]*len(vertices))
            self.containment_count=len(points)
            self.containment_data=[wp.array(points,dtype=wp.vec3d,device=device),
                wp.array(first,dtype=int,device=device),wp.array(second,dtype=int,device=device),
                wp.array(normals,dtype=wp.vec3d,device=device),wp.array(anchors,dtype=wp.vec3d,device=device),
                wp.array(starts,dtype=int,device=device),wp.array(ends,dtype=int,device=device)]

    def self_collisions(self,frames):
        import torch
        matrix=torch.stack([frames[name] for name in self.names],dim=1).contiguous()
        count,links=matrix.shape[:2]
        relative=(torch.linalg.inv(matrix)[:,None]@matrix[:,:,None]).contiguous()
        middle=(self.bounds[:,0]+self.bounds[:,1])/2;extent=(self.bounds[:,1]-self.bounds[:,0])/2
        centers=(matrix[:,:,:3,:3]@middle[:,:,None]).squeeze(-1)+matrix[:,:,:3,3]
        extents=(matrix[:,:,:3,:3].abs()@extent[:,:,None]).squeeze(-1)
        active=((centers[:,:,None]-centers[:,None,:]).abs()<=
                (extents[:,:,None]+extents[:,None,:]+1e-6)).all(-1).to(torch.int32)*self.enabled
        hits=torch.zeros((count,links,links),device=self.device,dtype=torch.int32)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
            wp.launch(mesh_self_intersections,dim=(count,self.triangle_count),inputs=[self.triangles,self.owners,
                self.offsets,self.ids,wp.from_torch(relative,dtype=wp.mat44d),wp.from_torch(active),
                wp.from_torch(hits),links],device=self.device)
            if self.containment_count:
                wp.launch(convex_containment,dim=(count,self.containment_count),inputs=[*self.containment_data,
                    wp.from_torch(relative,dtype=wp.mat44d),wp.from_torch(active),wp.from_torch(hits)],device=self.device)
        return hits

    def object_distances(self, frames, cylinder, radius, height, camera):
        import torch
        count=len(camera);links=len(self.names)
        matrix=torch.stack([frames[name] for name in self.names],dim=1).contiguous()
        inverse_cylinder=torch.linalg.inv(cylinder)
        relative=(inverse_cylinder[:,None]@matrix).contiguous()
        inverse=torch.linalg.inv(relative).contiguous()
        distances=torch.empty((count,links),device=self.device,dtype=torch.float64)
        camera_local=(inverse_cylinder@camera).contiguous()
        camera_distances=torch.empty(count,device=self.device,dtype=torch.float64)
        stream=wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            wp.launch(initial_distances,dim=(count,links),inputs=[self.ids,self.offsets,self.triangles,
                wp.from_torch(relative,dtype=wp.mat44d),wp.from_torch(inverse,dtype=wp.mat44d),
                radius,height/2,wp.from_torch(distances)],device=self.device)
            wp.launch(cylinder_triangles,dim=(count,self.triangle_count),inputs=[self.triangles,self.owners,
                wp.from_torch(relative,dtype=wp.mat44d),radius,height/2,wp.from_torch(distances)],device=self.device)
            wp.launch(box_distances,dim=count,inputs=[wp.from_torch(camera_local,dtype=wp.mat44d),
                radius,height/2,wp.vec3d(*housing.HALF_M),wp.from_torch(camera_distances)],device=self.device)
        # Triangle surfaces do not intersect when the cylinder is entirely
        # inside a solid swept hull. The center-in-hull test covers containment.
        for name,(normals,anchors) in self.convex_planes.items():
            index=self.names.index(name);center=inverse[:,index,:3,3]
            inside=((center[:,None,:]-anchors)*normals).sum(-1).amax(-1)<=1e-12
            distances[:,index]=torch.where(inside,torch.zeros_like(distances[:,index]),distances[:,index])
        return distances,camera_distances

    def query(self,frames,cylinder,radius,height,camera):
        distances,camera_distances=self.object_distances(frames,cylinder,radius,height,camera)
        return distances,camera_distances,self.self_collisions(frames)

    def cylinder_distances(self,first,first_radius,first_height,second,second_radius,second_height):
        import torch
        relative=(torch.linalg.inv(second)@first).contiguous()
        distances=torch.empty(len(first),device=self.device,dtype=torch.float64)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
            wp.launch(cylinder_pair_distances,dim=len(first),inputs=[wp.from_torch(relative,dtype=wp.mat44d),
                first_radius,first_height/2,second_radius,second_height/2,wp.from_torch(distances)],device=self.device)
        return distances
