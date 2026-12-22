"""Calibrated GPU kinematics and flexible-handle bag collision policy."""
from __future__ import annotations

import inspect
import time
import xml.etree.ElementTree as ET

import numpy as np
import gemini305g_geometry as housing

from curobo_geometry import GpuBottleGeometry
from curobo_model import SRDF


class GpuBagGeometry(GpuBottleGeometry):
    def __init__(self, calibration, *, device='cuda'):
        super().__init__(calibration, device=device)
        self.bag_meshes = {}

    def mesh_runtime(self, swept, opening):
        import trimesh
        import warp as wp
        from gpu_mesh_collision import MeshCollision
        from bag_gpu_collision import BagMeshQueries
        key = (bool(swept), float(opening))
        if key not in self.bag_meshes:
            wp.init()
            meshes = dict(self.mesh_assets)
            if swept:
                closed, _ = self.frames(self.tensor(np.zeros((1, 6))), 0.)
                opened, _ = self.frames(self.tensor(np.zeros((1, 6))), opening)
                for name in ('link7', 'link8'):
                    shift = (closed[name][0, :3, :3].T @
                             (opened[name][0, :3, 3]-closed[name][0, :3, 3])).cpu().numpy()
                    vertices = np.asarray(meshes[name].vertices)
                    meshes[name] = trimesh.convex.convex_hull(np.vstack([vertices, vertices+shift]))
            ignore = {frozenset([row.get('link1'), row.get('link2')])
                      for row in ET.parse(SRDF).getroot().findall('disable_collisions')}
            options = {}
            if 'convex_links' in inspect.signature(MeshCollision).parameters:
                options['convex_links'] = ('link7', 'link8') if swept else ()
            with wp.ScopedStream(wp.stream_from_torch(self.torch.cuda.current_stream(self.device))):
                mesh = MeshCollision(meshes, ignore, device=str(self.device), **options)
            self.bag_meshes[key] = BagMeshQueries(mesh)
        return self.bag_meshes[key]

    def table_boxes(self, vertices, normal, offset, boundary, clearance):
        """Clip the twelve box edges at the measured rear table boundary."""
        torch = self.torch
        heights = vertices @ normal + offset
        clearances = self.tensor(clearance).reshape(-1)
        hit = ((vertices[:, :, 0] >= boundary) & (heights <= clearances[:, None])).any(1)
        for first in range(8):
            for bit in (1, 2, 4):
                second = first ^ bit
                if first >= second:
                    continue
                a, b = vertices[:, first], vertices[:, second]
                crossing = (a[:, 0]-boundary)*(b[:, 0]-boundary) < 0
                denominator = b[:, 0]-a[:, 0]
                denominator = torch.where(denominator.abs() > 1e-15, denominator, torch.ones_like(denominator))
                fraction = (boundary-a[:, 0])/denominator
                height = heights[:, first]+fraction*(heights[:, second]-heights[:, first])
                hit |= crossing & (height <= clearances)
        return hit

    def evaluate_bag(self, request):
        torch = self.torch
        started = time.monotonic()
        degrees = self.tensor(request['joint_path_deg']).reshape(-1, 6)
        if not len(degrees) or not bool(torch.isfinite(degrees).all()):
            raise ValueError('袋子 GPU 几何需要有限的非空六轴路径')
        g, c = request['geometry'], request['config']
        check_body = c.get('check_bag_body_robot_collision', True)
        count = len(degrees)
        attached, contact = bool(request.get('attached')), bool(request.get('contact'))
        swept = bool(request.get('swept'))
        opening = request.get('opening_path_m', request.get('opening_m', 0.))
        normal, offset = self.tensor(g['table']['normal']), float(g['table']['offset'])
        boundary = float(c['table_workspace']['rear_edge_x_m']-c['table_workspace']['edge_margin_m'])
        runtime = self.mesh_runtime(swept, c['actual_max_opening_m'])
        with torch.inference_mode():
            frames, flange = self.frames(degrees, 0. if swept else opening)
            camera = flange @ self.camera
            camera_box = camera.clone()
            camera_box[:, :3, 3] += camera[:, :3, :3] @ self.tensor(housing.CENTER_M)
            body = self.tensor([[x, y, z] for x in (g['body_lower_m'][0], g['body_upper_m'][0])
                                for y in (g['body_lower_m'][1], g['body_upper_m'][1])
                                for z in (g['body_lower_m'][2], g['body_upper_m'][2])])
            initial_body = body.clone()
            body = body[None].repeat(count, 1, 1)
            handles = np.asarray(g['handle_points_m'], float).reshape(-1, 3)
            centers = (np.unique(np.floor(handles/.004).astype(int), axis=0)+.5)*.004
            handle_centers = self.tensor(centers)[None].repeat(count, 1, 1)
            rotation = self.identity(count)[:, :3, :3].clone()
            if attached:
                if request.get('grasp') is None:
                    raise ValueError('带袋 GPU 检查缺少夹持位姿')
                grasp = self.tensor(request['grasp'])
                angle = torch.deg2rad(degrees[:, 0]-float(g['grasp_j1_deg']))
                rotation = self.rotation(angle)[:, :3, :3]
                tcp = self.tensor(c['tcp_m'])
                delta = flange[:, :3, 3]+flange[:, :3, :3]@tcp-grasp[:3, 3]-grasp[:3, :3]@tcp
                anchor = self.tensor(g['contact_surface_m'])
                body = (body-anchor)@rotation.transpose(1, 2)+anchor+delta[:, None]
                body_center = self.tensor(g.get('body_center_m', initial_body.mean(0).cpu().numpy()))
                transformed_center = ((body_center-anchor)[None, None]@rotation.transpose(1, 2))[:, 0]+anchor+delta
                settle = (angle.abs()/np.radians(c['hang_settle_deg'])).clamp(0., 1.)
                settle = settle.square()*(3.-2.*settle)
                body[:, :, :2] += ((anchor+delta-transformed_center)[:, :2]*settle[:, None])[:, None]
                handle_centers = (handle_centers-anchor)@rotation.transpose(1, 2)+anchor+delta[:, None]
            margin, extra = float(c['body_margin_m']), float(c['swing_margin_m']) if attached else 0.
            sag = float(c['maximum_sag_m']) if attached else 0.
            lower = body.amin(1)-self.tensor([margin+extra, margin+extra, margin+sag])
            upper = body.amax(1)+self.tensor([margin+extra, margin+extra, margin])
            boxes = self.identity(count*(1+len(centers))).reshape(count, 1+len(centers), 4, 4)
            boxes[:, 0, :3, 3] = (lower+upper)/2
            boxes[:, 1:, :3, :3] = rotation[:, None]
            boxes[:, 1:, :3, 3] = handle_centers
            halves = torch.full((count, 1+len(centers), 3), .004, device=self.device, dtype=self.dtype)
            halves[:, 0] = (upper-lower).clamp_min(.008)/2
            enabled = torch.ones((len(runtime.collision.names), len(centers)+1), device=self.device, dtype=torch.int32)
            if not check_body:
                enabled[:, 0] = 0
            trial = c.get('experimental_handle_base_contact') is True
            if not c.get('check_handle_link_collision', True):
                enabled[:, 1:] = 0
            else:
                for index, name in enumerate(runtime.collision.names):
                    if ((name in ('link7', 'link8') and (contact or trial))
                            or (name == 'gripper_base' and trial and contact)):
                        enabled[index, 1:] = 0
            ignored_base_swing = extra if not c.get('check_gripper_base_swing_margin', True) else 0.
            robot_hits, camera_hits, table_hits, self_hits = runtime.query(
                frames, boxes, halves, enabled, camera_box, g['table']['normal'], offset, boundary,
                ignored_base_swing=ignored_base_swing)
            local_corners = self.tensor(housing.BOX_CORNERS)
            camera_vertices = local_corners[None]@camera_box[:, :3, :3].transpose(1, 2)+camera_box[:, None, :3, 3]
            camera_table = self.table_boxes(camera_vertices, normal, offset, boundary, .015)
            body_table = torch.zeros(count, device=self.device, dtype=torch.bool)
            if attached:
                initial = (initial_body@normal+offset).amin()
                clearance = min(float(initial), -.002)-.002
                checked_body = body.clone()
                center_shift = body.mean(1)-initial_body.mean(0)
                if c.get('pickup_support_surface') == 'table':
                    needs_sag = (center_shift[:, :2].norm(dim=1) <= .030) & ((center_shift@normal) >= c['maximum_sag_m']+.004)
                    checked_body[needs_sag, :, 2] -= c['maximum_sag_m']
                    clearances = torch.where(needs_sag, 0., clearance)
                elif 'table_return' in c:
                    checked_body[:, :, 2] -= c['maximum_sag_m']
                    clearances = 0.
                else:
                    clearances = clearance
                body_table = self.table_boxes(checked_body, normal, offset, boundary, clearances)
            values = [v.cpu().numpy() for v in (robot_hits, camera_hits, table_hits, self_hits, camera_table, body_table)]
            flanges = flange.cpu().numpy()
        samples = []
        robot_hits, camera_hits, table_hits, self_hits, camera_table, body_table = values
        names = runtime.collision.names
        for index in range(count):
            warn_camera_clearance = False
            warn_camera_overlap = False
            problems = ['机器人碰撞：table:'+name for j, name in enumerate(names) if table_hits[index, j]]
            problems += ['机器人碰撞：self:'+names[a]+':'+names[b]
                         for a, b in np.argwhere(self_hits[index]) if b > a]
            for j, name in enumerate(names):
                if robot_hits[index, j, 0]:
                    problems.append('袋身包络碰撞：'+name)
                if robot_hits[index, j, 1:].any():
                    problems.append('提手非夹持区域碰撞：'+name)
            if camera_table[index]:
                problems.append('机器人碰撞：camera:table')
            if check_body and camera_hits[index, 0]:
                problems.append('相机进入袋身净空包络')
            camera_handle_hits = camera_hits[index, 1:]
            if camera_handle_hits.any():
                overlap = bool((camera_handle_hits == 2).any())
                if c.get('warn_on_camera_handle_clearance', False):
                    warn_camera_overlap = overlap
                    warn_camera_clearance = not overlap
                elif not (trial and attached and contact):
                    problems.append('相机与提手模型重叠' if overlap else '相机与提手净空不足 8 mm')
            if body_table[index]:
                problems.append('带袋路径使袋身进入实际桌面范围')
            samples.append({'problems': problems, 'flange': flanges[index].tolist(),
                            'camera_handle_clearance_warning': warn_camera_clearance,
                            'camera_handle_overlap_warning': warn_camera_overlap})
        return {'backend': 'warp_bag_mesh_float64', 'pose_count': count, 'samples': samples,
                'geometry_seconds': time.monotonic()-started, 'handle_voxel_count': len(centers),
                'swept_fingers': swept, 'attached': attached}

    def observation_path_bag(self, request):
        """Original solid finger sweep against the bag task's bounded table."""
        torch=self.torch;started=time.monotonic();c=request['config']
        degrees=self.tensor(request['joint_path_deg']).reshape(-1,6)
        if not len(degrees) or not bool(torch.isfinite(degrees).all()):
            raise ValueError('观察路径必须是有限的非空六轴姿态')
        runtime=self.mesh_runtime(True,float(request['opening_m']))
        count=len(degrees)
        # The historical observation scene uses BoundedTable(c), whose plane
        # is z=0. Preserve it, rather than substituting the fitted bag plane.
        normal=self.tensor([0.,0.,1.]);offset=0.
        boundary=float(c['table_workspace']['rear_edge_x_m']-c['table_workspace']['edge_margin_m'])
        with torch.inference_mode():
            frames,flange=self.frames(degrees,0.)
            camera=flange@self.camera
            camera[:,:3,3]+=camera[:,:3,:3]@self.tensor(housing.CENTER_M)
            boxes=self.identity(count)[:,None]
            boxes[:,:,0,3]=10.
            halves=torch.full((count,1,3),.001,device=self.device,dtype=self.dtype)
            enabled=torch.zeros((len(runtime.collision.names),1),device=self.device,dtype=torch.int32)
            _,_,table,self_collision=runtime.query(frames,boxes,halves,enabled,camera,
                [0.,0.,1.],offset,boundary)
            corners=self.tensor(housing.BOX_CORNERS)
            camera_vertices=corners[None]@camera[:,:3,:3].transpose(1,2)+camera[:,None,:3,3]
            camera_table=self.table_boxes(camera_vertices,normal,offset,boundary,.015)
            table,self_collision,camera_table=[v.cpu().numpy() for v in (table,self_collision,camera_table)]
        names=runtime.collision.names;samples=[]
        for i in range(count):
            problems=['table:'+name for j,name in enumerate(names) if table[i,j]]
            problems+=['self:'+names[a]+':'+names[b] for a,b in np.argwhere(self_collision[i]) if b>a]
            if camera_table[i]:problems.append('camera:table')
            samples.append({'problems':problems})
        return {'backend':'warp_bag_home_sweep_float64','pose_count':count,'samples':samples,
                'geometry_seconds':time.monotonic()-started,'opening_m':float(request['opening_m'])}

    def contact_ik(self, request):
        """Batch the original contact-point/jaw-axis residual on CUDA."""
        from eye_in_hand_toolkit.planning_limits import MIN_PLANNED_J5_DEG, MAX_PLANNED_J5_DEG
        torch = self.torch
        started = time.monotonic()
        c = request['config']
        candidates = request['candidates']
        count = len(candidates)
        if not count:
            return {'candidates': [], 'ik_seconds': 0.}
        with torch.inference_mode():
            q = torch.deg2rad(self.tensor(request['joint_deg']).reshape(1, 6).repeat(count, 1))
            lower, upper = self.bounds[:, 0].clone()+np.radians(.7), self.bounds[:, 1].clone()-np.radians(.7)
            lower[4] = max(float(lower[4]), np.radians(MIN_PLANNED_J5_DEG))
            upper[4] = min(float(upper[4]), np.radians(c.get('approach_j5_max_deg', 50.)),
                           np.radians(MAX_PLANNED_J5_DEG))
            q = q.clamp(lower, upper)
            contacts = self.tensor([item['contact_surface_m'] for item in candidates])
            closing = self.tensor([np.asarray(item['T_base_contact'])[:3, 1] for item in candidates])
            closing = closing/closing.norm(dim=1, keepdim=True)
            local = self.tensor(c['tcp_m'])-self.tensor([0., 0., c['handle_insert_m']])
            for _ in range(120):
                pose, jacobian = self.flange(q, jacobian=True)
                offset = pose[:, :3, :3]@local
                axis = pose[:, :3, 1]
                error = torch.cat([(pose[:, :3, 3]+offset-contacts)*1000.,
                                    torch.linalg.cross(axis, closing)*5.], dim=1)
                angular = jacobian[:, 3:]
                point_j = (jacobian[:, :3]+torch.linalg.cross(angular.transpose(1, 2), offset[:, None], dim=2).transpose(1, 2))*1000.
                axis_j = torch.linalg.cross(angular.transpose(1, 2), axis[:, None], dim=2)
                closing_j = torch.linalg.cross(axis_j, closing[:, None], dim=2).transpose(1, 2)*5.
                matrix = torch.cat([point_j, closing_j], dim=1)
                normal = matrix.transpose(1, 2)@matrix+torch.eye(6, device=self.device, dtype=self.dtype)*.02
                step = torch.linalg.solve(normal, -(matrix.transpose(1, 2)@error[:, :, None]))[:, :, 0]
                step *= (.15/step.abs().amax(1).clamp_min(.15))[:, None]
                q = (q+step).clamp(lower, upper)
            pose = self.flange(q)
            point = pose[:, :3, 3]+pose[:, :3, :3]@local
            position_error = (point-contacts).norm(dim=1)*1000.
            angle = torch.rad2deg(torch.acos((pose[:, :3, 1]*closing).sum(1).abs().clamp(-1., 1.)))
            degrees, matrices, errors, angles = [v.cpu().numpy() for v in (torch.rad2deg(q), pose, position_error, angle)]
        return {'candidates': [{'index': i, 'success': bool(errors[i] <= .5 and angles[i] <= 60.),
                 'joint_deg': degrees[i].tolist(), 'T_base_flange': matrices[i].tolist(),
                 'position_error_mm': float(errors[i]), 'closing_axis_error_deg': float(angles[i])}
                for i in range(count)], 'ik_seconds': time.monotonic()-started, 'backend': self.backend}

    def lift_ik(self, request):
        """Solve an exact 40-mm (configured) vertical flange translation."""
        from eye_in_hand_toolkit.planning_limits import MIN_PLANNED_J5_DEG, MAX_PLANNED_J5_DEG
        torch = self.torch
        started = time.monotonic()
        with torch.inference_mode():
            q = torch.deg2rad(self.tensor(request['joint_deg']).reshape(1, 6))
            target = self.flange(q).clone()
            target[:, 2, 3] += float(request['config']['lift_m'])
            lower, upper = self.bounds[:, 0]+np.radians(.5), self.bounds[:, 1]-np.radians(.5)
            lower[4] = max(float(lower[4]), np.radians(MIN_PLANNED_J5_DEG))
            upper[4] = min(float(upper[4]), np.radians(MAX_PLANNED_J5_DEG),
                           np.radians(request['config'].get('approach_j5_max_deg', 50.)))
            weights = self.tensor([1., 1., 1., .1, .1, .1])
            for _ in range(160):
                pose, jacobian = self.flange(q, jacobian=True)
                rotation = target[:, :3, :3]@pose[:, :3, :3].transpose(1, 2)
                error = torch.cat([target[:, :3, 3]-pose[:, :3, 3], self.rotation_vector(rotation)], 1)
                weighted = jacobian*weights[None, :, None]
                normal = weighted.transpose(1, 2)@weighted+torch.eye(6, device=self.device, dtype=self.dtype)*1e-10
                step = torch.linalg.solve(normal, weighted.transpose(1, 2)@(error*weights)[:, :, None])[:, :, 0]
                step *= (.15/step.abs().amax(1).clamp_min(.15))[:, None]
                q = (q+step).clamp(lower, upper)
                if bool((error.abs().amax() < 1e-8)):
                    break
            pose = self.flange(q)
            position_error = float((target[:, :3, 3]-pose[:, :3, 3]).norm()*1000.)
            angle_error = float(torch.rad2deg(self.rotation_vector(target[:, :3, :3]@pose[:, :3, :3].transpose(1, 2)).norm()))
            if position_error > .5 or angle_error > .5:
                raise RuntimeError(f'袋子抬升 IK 未收敛：位置 {position_error:.3f} mm，方向 {angle_error:.3f}°')
            result = torch.rad2deg(q[0]).cpu().tolist()
        return {'lift_deg': result, 'position_error_mm': position_error, 'orientation_error_deg': angle_error,
                'ik_seconds': time.monotonic()-started, 'backend': self.backend}
