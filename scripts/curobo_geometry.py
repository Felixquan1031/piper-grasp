"""Calibrated CUDA kinematics, original-triangle queries and finger sweeps.

The optional FCL mode consumes the same transforms for explicit comparisons.
"""
from __future__ import annotations

import time
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import gemini305g_geometry as housing

from curobo_model import DESCRIPTION, dh_origins, urdf_origin
from bottle_obstacles import scene_obstacles,cylinder_pose,finger_sweep_meshes


class GpuBottleGeometry:
    def __init__(self, calibration, *, device='cuda'):
        import torch
        import trimesh
        from eye_in_hand_toolkit.jog_control import LIMITS_MDEG

        self.torch = torch
        self.device = torch.device(device)
        self.dtype = torch.float64
        self.backend = self.device.type + '_float64'
        self.calibration = calibration
        self.origins = [self.tensor(t) for t in dh_origins(calibration['robot_model'])]
        self.camera = self.tensor(calibration['T_gripper_camera'])
        self.zero = self.tensor(calibration['robot_model']['joint_zero_offsets_deg'])
        self.nominal_offset = self.tensor([0., -2., 2., 0., 0., 0.])
        self.bounds = torch.deg2rad(self.tensor(np.asarray(LIMITS_MDEG) / 1000))
        tree = ET.parse(DESCRIPTION / 'urdf/piper_description.urdf').getroot()
        self.joints = []
        for joint in tree.findall('joint'):
            axis = joint.find('axis')
            self.joints.append((
                joint.find('parent').get('link'), joint.find('child').get('link'),
                joint.get('name'), joint.get('type'), self.tensor(urdf_origin(joint)),
                self.tensor(np.fromstring(axis.get('xyz'), sep=' ')) if axis is not None else None))
        self.vertices = {}; self.mesh_assets = {}; self.mesh_collision = None; self.home_runtimes={}; self.neighbor_sweeps={}
        for link in tree.findall('link'):
            spec = link.find('collision/geometry/mesh')
            if spec is None:
                continue
            mesh = trimesh.load(DESCRIPTION / 'meshes' / Path(spec.get('filename')).name,
                                force='mesh', process=False)
            # Removing duplicate STL vertices preserves every plane minimum.
            self.vertices[link.get('name')] = self.tensor(np.unique(mesh.vertices, axis=0))
            self.mesh_assets[link.get('name')] = mesh
        self.camera_corners = self.tensor(housing.OPTICAL_CORNERS)

    def tensor(self, value):
        return self.torch.as_tensor(value, device=self.device, dtype=self.dtype)

    def observation_path(self,request):
        """Exact go_zero.make_home_scene policy, including solid finger sweeps."""
        import trimesh
        import warp as wp
        from gpu_mesh_collision import MeshCollision
        from curobo_model import SRDF
        wp.init()
        torch=self.torch;started=time.monotonic()
        opening=float(request['opening_m'])
        with torch.no_grad():
            if opening not in self.home_runtimes:
                meshes=dict(self.mesh_assets)
                zero=self.tensor(np.zeros((1,6)))
                closed,_=self.frames(zero,0.);opened,_=self.frames(zero,opening)
                for name in ('link7','link8'):
                    shift=(closed[name][0,:3,:3].T@(opened[name][0,:3,3]-closed[name][0,:3,3])).cpu().numpy()
                    vertices=np.asarray(meshes[name].vertices)
                    meshes[name]=trimesh.convex.convex_hull(np.vstack([vertices,vertices+shift]))
                ignore={frozenset([r.get('link1'),r.get('link2')])
                        for r in ET.parse(SRDF).getroot().findall('disable_collisions')}
                # This immutable preprocessing is done once per jaw calibration.
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
                    collision=MeshCollision(meshes,ignore,device=str(self.device),convex_links=('link7','link8'))
                vertices={name:self.tensor(np.unique(mesh.vertices,axis=0)) for name,mesh in meshes.items()}
                self.home_runtimes[opening]=(collision,vertices)
            collision,vertices=self.home_runtimes[opening]
            degrees=self.tensor(request['joint_path_deg']);frames,flange=self.frames(degrees,0.)
            minimum_z={name:((frames[name][:,2,:3]@v.T).amin(1)+frames[name][:,2,3]).cpu().numpy()
                       for name,v in vertices.items()}
            camera=flange@self.camera
            camera_z=((camera[:,2,:3]@self.camera_corners.T).amin(1)+camera[:,2,3]).cpu().numpy()
            hits=collision.self_collisions(frames).cpu().numpy()
        names=collision.names;samples=[]
        for index in range(len(degrees)):
            problems=['table:'+name for name in names if name!='base_link' and minimum_z[name][index]<.015]
            problems+=['self:'+a+':'+b for i,a in enumerate(names) for j,b in enumerate(names)
                       if j>i and hits[index,i,j]]
            if camera_z[index]<.015:problems.append('camera:table')
            samples.append({'problems':problems,'minimum_z':{name:float(minimum_z[name][index]) for name in names},
                            'camera_minimum_z':float(camera_z[index])})
        return {'backend':'warp_home_sweep_float64','pose_count':len(samples),'samples':samples,
                'geometry_seconds':time.monotonic()-started,'opening_m':opening}

    def identity(self, count):
        return self.torch.eye(4, device=self.device, dtype=self.dtype).repeat(count, 1, 1)

    def rotation(self, angle, axis=None):
        torch = self.torch
        out = self.identity(len(angle))
        if axis is None:
            cosine, sine = torch.cos(angle), torch.sin(angle)
            out[:, 0, 0] = cosine; out[:, 0, 1] = -sine
            out[:, 1, 0] = sine; out[:, 1, 1] = cosine
        else:
            x, y, z = axis.unbind()
            zero = x * 0
            skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).reshape(3, 3)
            cosine, sine = torch.cos(angle)[:, None, None], torch.sin(angle)[:, None, None]
            out[:, :3, :3] += sine * skew + (1 - cosine) * (skew @ skew)
        return out

    def flange(self, radians, *, jacobian=False):
        torch = self.torch
        current = self.identity(len(radians))
        axes, origins = [], []
        for index, origin in enumerate(self.origins):
            current = current @ origin
            if jacobian:
                axes.append(current[:, :3, 2]); origins.append(current[:, :3, 3])
            current = current @ self.rotation(radians[:, index])
        if not jacobian:
            return current
        axes = torch.stack(axes, dim=2)
        delta = current[:, :3, 3, None] - torch.stack(origins, dim=2)
        linear = torch.linalg.cross(axes, delta, dim=1)
        return current, torch.cat([linear, axes], dim=1)

    def frames(self, degrees, opening):
        torch = self.torch
        radians = torch.deg2rad(degrees)
        flange = self.flange(radians)
        nominal = torch.deg2rad(degrees + self.zero + self.nominal_offset)
        frames = {'base_link': self.identity(len(degrees))}
        widths = self.tensor(opening).expand(len(degrees))
        for parent, child, name, kind, origin, axis in self.joints:
            motion = self.identity(len(degrees))
            if kind == 'revolute':
                motion = self.rotation(nominal[:, int(name[5:]) - 1], axis)
            elif kind == 'prismatic':
                motion[:, :3, 3] = axis * widths[:, None] / 2 * (1 if name == 'joint7' else -1)
            frames[child] = frames[parent] @ origin @ motion
        offset = flange[:, :3, :3] @ self.tensor([0., .0027, 0.])
        for name in ('link7', 'link8'):
            frames[name][:, :3, 3] += offset
        return frames, flange

    def rotation_vector(self, rotation):
        """SO(3) logarithm through the largest quaternion component, including pi."""
        torch = self.torch
        r = rotation
        roots = torch.stack([1 + r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2],
            1 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2],
            1 - r[:, 0, 0] + r[:, 1, 1] - r[:, 2, 2],
            1 - r[:, 0, 0] - r[:, 1, 1] + r[:, 2, 2]], dim=1).clamp_min(0.).sqrt()
        candidates = torch.stack([
            torch.stack([roots[:, 0].square(), r[:, 2, 1] - r[:, 1, 2],
                         r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], dim=1),
            torch.stack([r[:, 2, 1] - r[:, 1, 2], roots[:, 1].square(),
                         r[:, 1, 0] + r[:, 0, 1], r[:, 0, 2] + r[:, 2, 0]], dim=1),
            torch.stack([r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] + r[:, 0, 1],
                         roots[:, 2].square(), r[:, 2, 1] + r[:, 1, 2]], dim=1),
            torch.stack([r[:, 1, 0] - r[:, 0, 1], r[:, 0, 2] + r[:, 2, 0],
                         r[:, 2, 1] + r[:, 1, 2], roots[:, 3].square()], dim=1)], dim=1)
        candidates = candidates / (2 * roots.clamp_min(1e-15)[..., None])
        quaternion = candidates[torch.arange(len(r), device=self.device), roots.argmax(dim=1)]
        quaternion = torch.where(quaternion[:, :1] < 0, -quaternion, quaternion)
        vector = quaternion[:, 1:]
        sine = torch.linalg.vector_norm(vector, dim=1)
        angle = 2 * torch.atan2(sine, quaternion[:, 0])
        factor = torch.where(sine > 1e-8, angle / sine.clamp_min(1e-15), torch.full_like(sine, 2.))
        return vector * factor[:, None]

    def evaluate(self, request):
        torch = self.torch
        started = time.monotonic()
        degrees = self.tensor(request['joint_path_deg']).reshape(-1, 6)
        if not len(degrees):
            raise ValueError('GPU geometry requires a non-empty joint path')
        if not bool(torch.isfinite(degrees).all()):
            raise ValueError('GPU geometry requires finite joint values')
        g = request['geometry']
        normal, offset = self.tensor(g['table']['normal']), float(g['table']['offset'])
        with torch.inference_mode():
            frames, flange = self.frames(degrees, request.get('opening_path_m',request['opening_m']))
            minimum_z = {}
            finger = torch.full((len(degrees),), float('inf'), device=self.device, dtype=self.dtype)
            for name, vertices in self.vertices.items():
                pose = frames[name]
                z = (pose[:, 2, :3] @ vertices.T).amin(dim=1) + pose[:, 2, 3]
                minimum_z[name] = z
                if name in ('link7', 'link8'):
                    observed = ((normal @ pose[:, :3, :3]) @ vertices.T).amin(dim=1)
                    observed += pose[:, :3, 3] @ normal + offset
                    finger = torch.minimum(finger, torch.minimum(observed, z - .015))
            camera = flange @ self.camera
            camera_z = (camera[:, 2, :3] @ self.camera_corners.T).amin(dim=1) + camera[:, 2, 3]
            output = {'finger_table_clearance_m': finger.cpu().tolist()}
            objects = None
            if request.get('attached') is not None:
                objects = flange @ self.tensor(request['attached'])
                alignment = (objects[:, :3, 2] @ normal).clamp(-1., 1.)
                bottom = objects[:, :3, 3] @ normal + offset
                top = bottom + float(g.get('collision_height_m', g['height_m'])) * alignment
                clearance = torch.minimum(bottom, top) - float(g['radius_m']) * torch.sqrt(
                    (1 - alignment.square()).clamp_min(0.))
                output.update(attached_clearance_m=clearance.cpu().tolist(),
                              attached_bottom_plane_m=bottom.cpu().tolist())
            mesh_data = None;neighbour_data=[]
            if request.get('mesh_collision'):
                if self.mesh_collision is None:
                    from gpu_mesh_collision import MeshCollision
                    from curobo_model import SRDF
                    ignore={frozenset([row.get('link1'),row.get('link2')])
                            for row in ET.parse(SRDF).getroot().findall('disable_collisions')}
                    import warp as wp
                    wp.init()
                    stream=wp.stream_from_torch(torch.cuda.current_stream(self.device))
                    with wp.ScopedStream(stream):
                        self.mesh_collision=MeshCollision(self.mesh_assets,ignore,device=str(self.device))
                height=float(g.get('collision_height_m',g['height_m']))
                if objects is not None:
                    cylinder=objects.clone();cylinder[:,:3,3]+=objects[:,:3,2]*height/2
                else:
                    axis=self.tensor(g['axis']);axis=axis/torch.linalg.vector_norm(axis)
                    x=torch.linalg.cross(self.tensor([0.,1.,0.]),axis);x=x/torch.linalg.vector_norm(x)
                    cylinder=self.identity(len(degrees))
                    cylinder[:,:3,:3]=torch.stack([x,torch.linalg.cross(axis,x),axis],dim=1)
                    cylinder[:,:3,3]=self.tensor(g['bottom_center_m'])+self.tensor(g['axis'])*height/2
                box=camera.clone();box[:,:3,3]+=camera[:,:3,:3]@self.tensor(housing.CENTER_M)
                radius=float(g['radius_m'])+float(request.get('radius_margin_m',g.get('planning_object_margin_m',.004)))
                distances,camera_distances,hits=self.mesh_collision.query(frames,cylinder,radius,height+.004,box)
                distances=torch.where(distances<=1e-10,-torch.ones_like(distances),distances)
                camera_distances=torch.where(camera_distances<=1e-10,-torch.ones_like(camera_distances),camera_distances)
                mesh_data=(distances.cpu().numpy(),camera_distances.cpu().numpy(),hits.cpu().numpy())
                margin=float(request.get('radius_margin_m',g.get('planning_object_margin_m',.004)))
                sweep=None
                if scene_obstacles(g) and g.get('neighbor_opening_sweep_m') is not None:
                    key=(float(request['opening_m']),*g['neighbor_opening_sweep_m'])
                    if key not in self.neighbor_sweeps:
                        from gpu_mesh_collision import MeshCollision
                        zero=self.tensor(np.zeros((1,6)))
                        lower,_=self.frames(zero,key[1]);upper,_=self.frames(zero,key[2]);anchor,_=self.frames(zero,key[0])
                        cpu=lambda rows:{name:value[0].cpu().numpy() for name,value in rows.items()}
                        hulls=finger_sweep_meshes(self.mesh_assets,cpu(lower),cpu(upper),cpu(anchor))
                        self.neighbor_sweeps[key]=MeshCollision(hulls,(),device=str(self.device),convex_links=tuple(hulls))
                    sweep=self.neighbor_sweeps[key]
                for obstacle in scene_obstacles(g):
                    pose,obstacle_height=cylinder_pose(obstacle)
                    obstacle_pose=self.tensor(pose).expand(len(degrees),4,4)
                    obstacle_radius=float(obstacle['radius_m'])+margin
                    distances,camera_distances=self.mesh_collision.object_distances(
                        frames,obstacle_pose,obstacle_radius,obstacle_height+.004,box)
                    if sweep is not None:
                        swept,_=sweep.object_distances(frames,obstacle_pose,obstacle_radius,obstacle_height+.004,box)
                        for index,name in enumerate(sweep.names):
                            column=self.mesh_collision.names.index(name)
                            distances[:,column]=torch.minimum(distances[:,column],swept[:,index])
                    distances=torch.where(distances<=1e-10,-torch.ones_like(distances),distances)
                    camera_distances=torch.where(camera_distances<=1e-10,-torch.ones_like(camera_distances),camera_distances)
                    carried=None
                    if objects is not None:
                        carried=self.mesh_collision.cylinder_distances(cylinder,float(g['radius_m']),height,
                            obstacle_pose,obstacle_radius,obstacle_height+.004)
                        carried=torch.where(carried<=1e-10,-torch.ones_like(carried),carried).cpu().numpy()
                    neighbour_data.append((obstacle['id'],distances.cpu().numpy(),
                                           camera_distances.cpu().numpy(),carried))
            # Copy whole batches, avoiding a CUDA synchronization per pose.
            cpu_frames = {name: frames[name].cpu().numpy() for name in self.vertices}
            cpu_z = {name: values.cpu().numpy() for name, values in minimum_z.items()}
            cpu_flange, cpu_camera = flange.cpu().numpy(), camera.cpu().numpy()
            cpu_camera_z = camera_z.cpu().numpy()
            cpu_objects = objects.cpu().numpy() if objects is not None else None
        samples = []
        for index in range(len(degrees)):
            sample = {
                'transforms': {name: values[index].tolist() for name, values in cpu_frames.items()},
                'minimum_z': {name: float(values[index]) for name, values in cpu_z.items()},
                'flange': cpu_flange[index].tolist(), 'camera': cpu_camera[index].tolist(),
                'camera_minimum_z': float(cpu_camera_z[index])}
            if cpu_objects is not None:
                sample['object'] = cpu_objects[index].tolist()
            if mesh_data is not None:
                distances,camera_distances,hits=mesh_data
                sample['mesh_collision']={
                    'can_distances':{name:float(distances[index,j]) for j,name in enumerate(self.mesh_assets)},
                    'camera_can_clearance_m':float(camera_distances[index]),
                    'self_collisions':[[self.mesh_collision.names[a],self.mesh_collision.names[b]]
                                       for a,b in np.argwhere(hits[index])],
                    'backend':'warp_mesh_float64'}
                if g.get('neighbor_opening_sweep_m') is not None:
                    sample['mesh_collision']['neighbor_opening_sweep_m']=g['neighbor_opening_sweep_m']
                if neighbour_data:
                    sample['mesh_collision']['obstacles']=[{
                        'id':name,'can_distances':{link:float(values[index,j]) for j,link in enumerate(self.mesh_assets)},
                        'camera_can_clearance_m':float(camera_values[index]),
                        'attached_clearance_m':None if carried is None else float(carried[index])}
                        for name,values,camera_values,carried in neighbour_data]
            samples.append(sample)
        output.update(samples=samples, backend=self.backend, pose_count=len(samples),
                      geometry_seconds=time.monotonic() - started,
                      scene_obstacle_ids=[obstacle['id'] for obstacle in scene_obstacles(g)])
        return output

    def solve_lift(self, request):
        """Seed-local damped Newton IK, in the existing exact calibrated model."""
        torch = self.torch
        started = time.monotonic()
        with torch.inference_mode():
            q = torch.deg2rad(self.tensor(request['joint_deg']).reshape(1, 6))
            if not bool(torch.isfinite(q).all()):
                raise ValueError('GPU lift IK requires finite joint values')
            start = self.flange(q)
            target = start.clone(); target[:, 2, 3] += float(request['config']['lift_m'])
            seed_margin = float(np.radians(.001))
            q = q.clamp(self.bounds[:, 0] + seed_margin, self.bounds[:, 1] - seed_margin)
            weights = self.tensor([1., 1., 1., .1, .1, .1])

            def residual(pose):
                rotation = target[:, :3, :3] @ pose[:, :3, :3].transpose(-1, -2)
                rotation_error = self.rotation_vector(rotation)
                return torch.cat([target[:, :3, 3] - pose[:, :3, 3], rotation_error], dim=1)

            iterations = 0
            for iterations in range(1, 161):
                pose, jacobian = self.flange(q, jacobian=True)
                error = residual(pose)
                if bool((torch.linalg.vector_norm(error[:, :3], dim=1) < 1e-8).all()
                        & (torch.linalg.vector_norm(error[:, 3:], dim=1) < 1e-8).all()):
                    break
                jacobian = jacobian * weights[None, :, None]
                weighted = error * weights
                normal = jacobian.transpose(-1, -2) @ jacobian
                normal += torch.eye(6, device=self.device, dtype=self.dtype) * 1e-10
                delta = torch.linalg.solve(normal, (jacobian.transpose(-1, -2) @ weighted[..., None]))[..., 0]
                scales = self.tensor([1., .5, .25, .125, .0625, 0.])[:, None]
                trials = (q + scales * delta).clamp(self.bounds[:, 0], self.bounds[:, 1])
                trial_error = residual(self.flange(trials)) * weights
                best = trial_error.square().sum(dim=1).argmin()
                updated = trials[best].unsqueeze(0)
                if bool((updated - q).abs().max() < 1e-12):
                    break
                q = updated
            error = residual(self.flange(q))
            position_mm = float(torch.linalg.vector_norm(error[0, :3]) * 1000)
            orientation_deg = float(torch.rad2deg(torch.linalg.vector_norm(error[0, 3:])))
            # These are the same acceptance tolerances as bottle_planning.solve_ik.
            if not np.isfinite([position_mm, orientation_deg]).all() or position_mm > .5 or orientation_deg > .5:
                raise RuntimeError('目标姿态不可达或 GPU 提起 IK 未收敛')
            g = request['geometry']
            axis = self.tensor(g['axis']); axis = axis / torch.linalg.vector_norm(axis)
            x = torch.linalg.cross(self.tensor([0., 1., 0.]), axis)
            x = x / torch.linalg.vector_norm(x)
            y = torch.linalg.cross(axis, x)
            object_pose = self.identity(1)
            object_pose[0, :3, :3] = torch.stack([x, y, axis], dim=1)
            object_pose[0, :3, 3] = self.tensor(g['bottom_center_m'])
            attached = torch.linalg.solve(start, object_pose)
            normal = self.tensor(g['table']['normal'])
            alignment = (axis @ normal).clamp(-1., 1.)
            bottom = object_pose[0, :3, 3] @ normal + float(g['table']['offset'])
            top = bottom + float(g.get('collision_height_m', g['height_m'])) * alignment
            initial_clearance = torch.minimum(bottom, top) - float(g['radius_m']) * torch.sqrt(
                (1 - alignment.square()).clamp_min(0.))
            output = {'lift_deg': torch.rad2deg(q[0]).cpu().tolist(),
                      'start_transform': start[0].cpu().tolist(), 'backend': self.backend,
                      'T_flange_object': attached[0].cpu().tolist(),
                      'initial_support_clearance_m': float(initial_clearance),
                      'position_error_mm': position_mm, 'orientation_error_deg': orientation_deg,
                      'iterations': iterations}
        output['ik_seconds'] = time.monotonic() - started
        return output

    def closure(self, request):
        """Original millimetre-spaced finger sweep, using CUDA narrow phase."""
        from gpu_collision_results import collision_result
        started=time.monotonic();g=request['geometry'];c=request['config']
        q=np.asarray(request['joint_deg'],float);maximum=float(c['actual_max_opening_m'])
        diameter=2*float(g['radius_m'])
        size_fits=(diameter<maximum if c.get('bottle_opening_policy')=='maximum_opening_checked_sweep'
                   else diameter<=maximum-float(c['opening_margin_m']))
        if not np.isfinite(diameter) or not .01<diameter or not size_fits:
            raise RuntimeError('瓶径和开口余量不能通过闭爪检查')
        def sweep(widths,margin):
            payload={**request,'action':'geometry','joint_path_deg':np.repeat(q[None],len(widths),axis=0).tolist(),
                'opening_m':maximum,'opening_path_m':np.asarray(widths).tolist(),
                'mesh_collision':True,'radius_margin_m':float(margin)}
            return self.evaluate(payload)
        prediction=None
        if g.get('bottle_opening_policy')=='maximum_opening_checked_sweep':
            widths=np.linspace(maximum,max(.010,diameter-.020),int(np.ceil((maximum-max(.010,diameter-.020))/.001))+1)
            values=sweep(widths,0.)
            # Same pad-insertion geometry as check_bottle_pad_insertion.
            torch=self.torch
            with torch.inference_mode():
                frames,flange=self.frames(self.tensor(q[None]),maximum)
                rotation=flange[0,:3,:3];translation=flange[0,:3,3]
                tcp=translation+rotation@self.tensor(c['tcp_m'])
                axis=self.tensor(g['axis']);axis=axis/torch.linalg.vector_norm(axis)
                bottom=self.tensor(g['bottom_center_m']);foot=bottom+axis*((tcp-bottom)@axis)
                local=(foot-translation)@rotation
                bounds=[]
                for name in ('link7','link8'):
                    pose=frames[name][0]
                    world=self.vertices[name]@pose[:3,:3].T+pose[:3,3]
                    z=((world-translation)@rotation)[:,2]
                    bounds.append((float(z.min()),float(z.max())))
                base=max(bound[0] for bound in bounds);tip=min(bound[1] for bound in bounds)
                insertion=tip-float(local[2]);required=float(c.get('minimum_pad_insertion_m',0.))
                if required>0 and (insertion<required or float(local[2])<base+required):
                    raise RuntimeError(f'瓶轴未进入双指有效夹持区：指尖内深度 {insertion*1000:.1f} mm，'
                                       f'至少需要 {required*1000:g} mm；拒绝浅抓')
                insertion_geometry={'bottle_axis_in_flange_m':local.cpu().tolist(),
                    'shared_finger_span_m':[base,tip],'pad_insertion_m':insertion,
                    'minimum_required_insertion_m':required,
                    'method':'measured_bottle_axis_and_both_finger_mesh_spans'}
            for width,sample in zip(widths,values['samples']):
                distances=sample['mesh_collision']['can_distances']
                if distances['link7']<0 and distances['link8']<0:
                    minimum_checked=max(.005,float(width)-float(request['compression_feedback_mm'])*maximum/
                                        (float(c['open_feedback_mm'])-float(c['closed_feedback_mm'])))
                    prediction={'contact_opening_m':float(width),'model_diameter_m':diameter,
                        'minimum_sweep_opening_m':minimum_checked,'maximum_sampling_step_m':.001,
                        'joint_deg':q.tolist(),'pad_insertion_geometry':insertion_geometry,
                        'method':'unexpanded_observed_bottle_and_both_finger_meshes',
                        'not_a_physical_contact_confirmation':True}
                    break
            if prediction is None:raise RuntimeError('最大开口抓取姿态无法预测双指实体接触，未闭爪')
        minimum=prediction['minimum_sweep_opening_m'] if prediction else diameter
        widths=np.linspace(maximum,minimum,int(np.ceil((maximum-minimum)/.001))+1)
        values=sweep(widths,c.get('planning_object_margin_m',.004));rows=[]
        for width,sample in zip(widths,values['samples']):
            result=collision_result(sample,camera_target_check_enabled=
                c.get('bottle_camera_clearance_check_enabled',True));problems=set(result['problems'])
            if problems-{'can:link7','can:link8'} or (not rows and problems):
                raise RuntimeError('闭爪扫掠碰撞检查未通过：'+', '.join(sorted(problems)))
            rows.append({'physical_opening_m':float(width),**result})
        if set(rows[-1]['problems'])!={'can:link7','can:link8'}:
            raise RuntimeError('该夹持位置不能由双指接触瓶身，未闭爪')
        return {'rows':rows,'prediction':prediction,'backend':'warp_mesh_float64',
                'camera_target_collision_check_enabled':c.get('bottle_camera_clearance_check_enabled',True),
                'closure_seconds':time.monotonic()-started,'opening_count':len(widths),
                'scene_obstacle_ids':[obstacle['id'] for obstacle in scene_obstacles(g)]}
