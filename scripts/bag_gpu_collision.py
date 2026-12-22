"""CUDA distances for the bag's original voxel boxes and robot triangles.

The BVH only selects triangles. GJK and clipped-table tests use float64;
neither a robot sphere approximation nor a cylinder replaces the bag.
"""
from __future__ import annotations

import numpy as np
import gemini305g_geometry as housing
import warp as wp

from gpu_mesh_collision import point_simplex, closest_simplex, component_min, component_max


@wp.func
def box_support(half: wp.vec3d, direction: wp.vec3d):
    result = half
    for axis in range(3):
        if direction[axis] < wp.float64(0.0):
            result[axis] = -result[axis]
    return result


@wp.func
def support_box_pair(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                     kind: int, pose: wp.mat44d, first_half: wp.vec3d,
                     second_half: wp.vec3d, direction: wp.vec3d):
    first = a
    if kind == 0:
        maximum = wp.dot(a, direction)
        if wp.dot(b, direction) > maximum:
            first = b
            maximum = wp.dot(b, direction)
        if wp.dot(c, direction) > maximum:
            first = c
    else:
        local = wp.vec3d(
            pose[0, 0]*direction[0]+pose[1, 0]*direction[1]+pose[2, 0]*direction[2],
            pose[0, 1]*direction[0]+pose[1, 1]*direction[1]+pose[2, 1]*direction[2],
            pose[0, 2]*direction[0]+pose[1, 2]*direction[1]+pose[2, 2]*direction[2])
        first = wp.transform_point(pose, box_support(first_half, local))
    return first - box_support(second_half, -direction)


@wp.func
def box_pair_distance(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                      kind: int, pose: wp.mat44d, first_half: wp.vec3d,
                      second_half: wp.vec3d):
    direction = wp.vec3d(1.0, 0.0, 0.0)
    simplex = point_simplex(support_box_pair(a, b, c, kind, pose,
                                            first_half, second_half, direction))
    for iteration in range(256):
        distance2 = wp.dot(simplex.point, simplex.point)
        if distance2 <= wp.float64(1.0e-20):
            return wp.float64(0.0)
        vertex = support_box_pair(a, b, c, kind, pose, first_half, second_half, -simplex.point)
        gap = distance2 - wp.dot(simplex.point, vertex)
        if gap <= wp.float64(1.0e-12)*wp.sqrt(distance2):
            return wp.sqrt(distance2)
        if simplex.count == 1:
            simplex.b = vertex
            simplex.count = 2
        elif simplex.count == 2:
            simplex.c = vertex
            simplex.count = 3
        else:
            simplex.d = vertex
            simplex.count = 4
        simplex = closest_simplex(simplex)
    return wp.length(simplex.point)


@wp.kernel
def mesh_box_thresholds(meshes: wp.array(dtype=wp.uint64),
                        triangles: wp.array2d(dtype=wp.vec3d), offsets: wp.array(dtype=int),
                        box_in_link: wp.array3d(dtype=wp.mat44d),
                        link_in_box: wp.array3d(dtype=wp.mat44d),
                        halves: wp.array2d(dtype=wp.vec3d),
                        thresholds: wp.array2d(dtype=wp.float64),
                        enabled: wp.array2d(dtype=int), gripper_base: int,
                        ignored_base_swing: wp.float64, hits: wp.array3d(dtype=int)):
    batch, link, obstacle = wp.tid()
    if enabled[link, obstacle] == 0:
        return
    half = halves[batch, obstacle]
    if link == gripper_base and obstacle == 0:
        half[0] = wp.max(half[0]-ignored_base_swing, wp.float64(.004))
        half[1] = wp.max(half[1]-ignored_base_swing, wp.float64(.004))
    pose = box_in_link[batch, link, obstacle]
    center = wp.transform_point(pose, wp.vec3d(0.0))
    extent = wp.vec3d(0.0)
    for axis in range(3):
        extent[axis] = (wp.abs(pose[axis, 0])*half[0] + wp.abs(pose[axis, 1])*half[1]
                        + wp.abs(pose[axis, 2])*half[2])
    threshold = thresholds[batch, obstacle]
    padding = wp.vec3d(threshold + wp.float64(1.0e-6))
    query = wp.mesh_query_aabb(meshes[link], wp.vec3(center-extent-padding),
                               wp.vec3(center+extent+padding))
    inverse = link_in_box[batch, link, obstacle]
    for face in query:
        index = offsets[link] + face
        a = wp.transform_point(inverse, triangles[index, 0])
        b = wp.transform_point(inverse, triangles[index, 1])
        c = wp.transform_point(inverse, triangles[index, 2])
        lower = component_min(component_min(a, b), c)
        upper = component_max(component_max(a, b), c)
        gap = wp.vec3d(0.0)
        for axis in range(3):
            gap[axis] = wp.max(wp.max(lower[axis]-half[axis], -half[axis]-upper[axis]), wp.float64(0.0))
        if wp.dot(gap, gap) > threshold*threshold:
            continue
        distance = box_pair_distance(a, b, c, 0, wp.mat44d(0.0), wp.vec3d(0.0), half)
        if distance <= threshold:
            hits[batch, link, obstacle] = 1
            return


@wp.kernel
def camera_box_thresholds(relative: wp.array2d(dtype=wp.mat44d), camera_half: wp.vec3d,
                          halves: wp.array2d(dtype=wp.vec3d),
                          thresholds: wp.array2d(dtype=wp.float64),
                          hits: wp.array2d(dtype=int)):
    batch, obstacle = wp.tid()
    distance = box_pair_distance(wp.vec3d(0.0), wp.vec3d(0.0), wp.vec3d(0.0), 1,
                                 relative[batch, obstacle], camera_half,
                                 halves[batch, obstacle])
    if distance <= thresholds[batch, obstacle]:
        # Separate model contact from a positive clearance inside the buffer.
        hits[batch, obstacle] = 2 if distance <= wp.float64(1e-6) else 1


@wp.func
def triangle_in_table(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
                      normal: wp.vec3d, offset: wp.float64,
                      boundary: wp.float64, clearance: wp.float64):
    result = False
    for i in range(3):
        first = a
        second = b
        if i == 1:
            first = b
            second = c
        elif i == 2:
            first = c
            second = a
        if first[0] >= boundary and wp.dot(first, normal)+offset <= clearance:
            result = True
        if (first[0] < boundary and second[0] > boundary) or (first[0] > boundary and second[0] < boundary):
            fraction = (boundary-first[0])/(second[0]-first[0])
            point = first+fraction*(second-first)
            if wp.dot(point, normal)+offset <= clearance:
                result = True
    return result


@wp.kernel
def robot_table_triangles(triangles: wp.array2d(dtype=wp.vec3d), owners: wp.array(dtype=int),
                           poses: wp.array2d(dtype=wp.mat44d), normal: wp.vec3d,
                           offset: wp.float64, boundary: wp.float64,
                           enabled: wp.array(dtype=int), hits: wp.array2d(dtype=int)):
    batch, index = wp.tid()
    link = owners[index]
    if enabled[link] == 0 or hits[batch, link] != 0:
        return
    pose = poses[batch, link]
    a = wp.transform_point(pose, triangles[index, 0])
    b = wp.transform_point(pose, triangles[index, 1])
    c = wp.transform_point(pose, triangles[index, 2])
    if triangle_in_table(a, b, c, normal, offset, boundary, wp.float64(.015)):
        wp.atomic_max(hits, batch, link, 1)


class BagMeshQueries:
    def __init__(self, collision):
        self.collision = collision
        self.device = collision.device

    def query(self, frames, boxes, halves, enabled, camera, normal, offset, boundary, *, ignored_base_swing=0.):
        import torch
        collision = self.collision
        count, obstacles = boxes.shape[:2]
        links = len(collision.names)
        gripper_base = collision.names.index('gripper_base') if ignored_base_swing else -1
        matrix = torch.stack([frames[name] for name in collision.names], dim=1).contiguous()
        box_in_link = (torch.linalg.inv(matrix)[:, :, None] @ boxes[:, None]).contiguous()
        link_in_box = torch.linalg.inv(box_in_link).contiguous()
        robot_threshold = torch.full((count, obstacles), .002-1e-12, device=self.device, dtype=torch.float64)
        robot_threshold[:, 0] = 1e-6
        camera_threshold = torch.full_like(robot_threshold, .008-1e-12)
        camera_threshold[:, 0] = 1e-6
        camera_relative = (torch.linalg.inv(boxes) @ camera[:, None]).contiguous()
        robot_hits = torch.zeros((count, links, obstacles), device=self.device, dtype=torch.int32)
        camera_hits = torch.zeros((count, obstacles), device=self.device, dtype=torch.int32)
        table_hits = torch.zeros((count, links), device=self.device, dtype=torch.int32)
        table_enabled = torch.tensor([name != 'base_link' for name in collision.names], device=self.device, dtype=torch.int32)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
            wp.launch(mesh_box_thresholds, dim=(count, links, obstacles), inputs=[collision.ids,
                collision.triangles, collision.offsets, wp.from_torch(box_in_link, dtype=wp.mat44d),
                wp.from_torch(link_in_box, dtype=wp.mat44d), wp.from_torch(halves.contiguous(), dtype=wp.vec3d),
                wp.from_torch(robot_threshold), wp.from_torch(enabled.contiguous()),
                gripper_base, ignored_base_swing, wp.from_torch(robot_hits)], device=self.device)
            wp.launch(camera_box_thresholds, dim=(count, obstacles), inputs=[
                wp.from_torch(camera_relative, dtype=wp.mat44d), wp.vec3d(*housing.HALF_M),
                wp.from_torch(halves.contiguous(), dtype=wp.vec3d),
                wp.from_torch(camera_threshold), wp.from_torch(camera_hits)], device=self.device)
            wp.launch(robot_table_triangles, dim=(count, collision.triangle_count), inputs=[collision.triangles,
                collision.owners, wp.from_torch(matrix, dtype=wp.mat44d), wp.vec3d(*normal), float(offset),
                float(boundary), wp.from_torch(table_enabled), wp.from_torch(table_hits)], device=self.device)
        if hasattr(collision, 'self_collisions'):
            self_hits = collision.self_collisions(frames)
        else:
            # Also support the committed bottle backend before the optional
            # observation-sweep extension introduced this convenience method.
            from gpu_mesh_collision import mesh_self_intersections
            inverse = torch.linalg.inv(matrix)
            relative = (inverse[:, None]@matrix[:, :, None]).contiguous()
            middle = (collision.bounds[:, 0]+collision.bounds[:, 1])/2
            extent = (collision.bounds[:, 1]-collision.bounds[:, 0])/2
            centers = (matrix[:, :, :3, :3]@middle[:, :, None]).squeeze(-1)+matrix[:, :, :3, 3]
            extents = (matrix[:, :, :3, :3].abs()@extent[:, :, None]).squeeze(-1)
            active = (((centers[:, :, None]-centers[:, None]).abs() <=
                       (extents[:, :, None]+extents[:, None]+1e-6)).all(-1).to(torch.int32)*collision.enabled)
            self_hits = torch.zeros((count, links, links), device=self.device, dtype=torch.int32)
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
                wp.launch(mesh_self_intersections, dim=(count, collision.triangle_count), inputs=[
                    collision.triangles, collision.owners, collision.offsets, collision.ids,
                    wp.from_torch(relative, dtype=wp.mat44d), wp.from_torch(active.contiguous()),
                    wp.from_torch(self_hits), links], device=self.device)
        return robot_hits, camera_hits, table_hits, self_hits
