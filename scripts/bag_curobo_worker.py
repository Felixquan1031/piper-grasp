#!/usr/bin/env python3
"""Bag-only CUDA service; importing it never connects to CAN or a camera."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import time
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]

from curobo_worker import Planner
from eye_in_hand_toolkit.planning_limits import MIN_PLANNED_J5_DEG, MAX_PLANNED_J5_DEG


class BagPlanner(Planner):
    def prepare(self, request):
        import numpy as np
        import torch
        import trimesh
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import JointState
        from curobo._src.geom.types import SceneCfg, Cuboid, Mesh
        from curobo_model import make_robot_description, fit_robot_spheres, robot_config

        runtime_name=('bag_curobo_fast' if Path(sys.prefix).parent.name=='piper-curobo-fast-ab'
                      else 'bag_curobo')
        folder = ROOT/'runtime/grasp'/runtime_name
        c, g = request['config'], request['geometry']
        spec = make_robot_description(request['calibration'], c, folder)
        # Search within the commissioned J5 envelope rather than finding a
        # positive-wrist branch and discarding it after IK has finished.
        document = ET.parse(spec['urdf'])
        limit = document.getroot().find("joint[@name='joint5']/limit")
        j5_min = max(float(limit.get('lower')), float(np.radians(MIN_PLANNED_J5_DEG)))
        j5_max = min(float(limit.get('upper')), float(np.radians(c.get('approach_j5_max_deg', MAX_PLANNED_J5_DEG))),
                     float(np.radians(MAX_PLANNED_J5_DEG)))
        limit.set('lower', str(j5_min))
        limit.set('upper', str(j5_max))
        document.write(spec['urdf'], encoding='utf-8', xml_declaration=True)
        spec['signature'] += f':bag-j5:{j5_min}:{j5_max}'
        started = time.monotonic()
        if self.planner is None or self.signature != spec['signature']:
            if self.filter_solver is not None:
                self.filter_solver.destroy()
                self.filter_solver = None
            if self.planner is not None:
                self.planner.destroy()
            self.robot = robot_config(spec, fit_robot_spheres(spec, folder))
            cfg = MotionPlannerCfg.create(robot=self.robot,
                collision_cache={'cuboid': 2, 'mesh': 1}, max_goalset=40,
                position_tolerance=.0005, orientation_tolerance=float(np.radians(.5)),
                optimizer_collision_activation_distance=0., interpolation_dt=.04,
                enable_timeopt=True)
            self.planner = MotionPlanner(cfg)
            self.planner.warmup(enable_graph=False, num_warmup_iterations=1)
            self.signature = spec['signature']
            self.initialization_seconds = time.monotonic()-started
        else:
            self.initialization_seconds = 0.
        check_body = c.get('check_bag_body_robot_collision', True)
        cuboids = []
        if check_body:
            lower = np.asarray(g['body_lower_m'])-float(c['body_margin_m'])
            upper = np.asarray(g['body_upper_m'])+float(c['body_margin_m'])
            cuboids.append(Cuboid(name='bag_body', pose=[*((lower+upper)/2), 1., 0., 0., 0.],
                                  dims=np.maximum(upper-lower, .008).tolist()))
        normal, offset = np.asarray(g['table']['normal']), float(g['table']['offset'])
        boundary = c['table_workspace']['rear_edge_x_m']-c['table_workspace']['edge_margin_m']
        vertices = []
        for x in (boundary, 5.):
            for y in (-5., 5.):
                top = (.015-offset-normal[0]*x-normal[1]*y)/normal[2]
                vertices.extend([[x, y, -5.], [x, y, top]])
        mesh = trimesh.convex.convex_hull(np.asarray(vertices))
        table = Mesh(name='bag_table', pose=[0., 0., 0., 1., 0., 0., 0.],
                     vertices=np.asarray(mesh.vertices).tolist(), faces=np.asarray(mesh.faces).tolist())
        # The sphere-based optimizer proposes paths; original meshes, handle
        # voxels and the gravity-suspended bag validate every selected path.
        shape = tuple(normal.tolist())+(offset, float(boundary), check_body)
        if self.world_shape is not None and self.world_shape != shape:
            self.planner.clear_scene_cache()
        self.world_shape = shape
        self.planner.update_world(SceneCfg(cuboid=cuboids, mesh=[table]))
        poses = np.asarray(request['poses'], np.float32)
        state = JointState.from_position(torch.as_tensor(np.radians(request['joint_deg']),
            device='cuda', dtype=torch.float32).reshape(1, 6), joint_names=self.planner.joint_names)
        return self.planner, poses, state

    def plan(self, request):
        return super().plan({**request,'selection_policy':'paper_ik',
                             'plan_grasp_to_lift':True})

    def bag_geometry(self, request):
        from bag_curobo_geometry import GpuBagGeometry
        from curobo_model import DESCRIPTION, SRDF
        assets = [DESCRIPTION/'urdf/piper_description.urdf', SRDF,
                  *sorted((DESCRIPTION/'meshes').glob('*.STL')),
                  *sorted((DESCRIPTION/'meshes').glob('*.stl'))]
        signature = (json.dumps(request['calibration'], sort_keys=True),
                     tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in assets))
        if self.geometry_runtime is None or self.geometry_signature != signature:
            self.geometry_runtime = GpuBagGeometry(request['calibration'])
            self.geometry_signature = signature
        action = request['action']
        if action == 'bag_observation_path':
            return self.geometry_runtime.observation_path_bag(request)
        if action == 'bag_contact_ik':
            return self.geometry_runtime.contact_ik(request)
        if action == 'bag_lift_ik':
            return self.geometry_runtime.lift_ik(request)
        return self.geometry_runtime.evaluate_bag(request)


def main():
    planner = BagPlanner()
    for line in sys.stdin:
        request = json.loads(line)
        action = request.get('action', 'plan')
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if action.startswith('bag_'):
                    result = planner.bag_geometry(request)
                elif action == 'filter':
                    result = planner.filter(request)
                elif action == 'plan':
                    result = planner.plan(request)
                else:
                    raise ValueError('未知袋子 CUDA 请求：'+str(action))
            reply = {'ok': True, 'result': result}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            reply = {'ok': False, 'error': str(error)}
            if action in ('filter', 'plan'):
                if planner.filter_solver is not None:
                    planner.filter_solver.destroy()
                if planner.planner is not None:
                    planner.planner.destroy()
                planner = BagPlanner()
        print(json.dumps(reply), flush=True)


if __name__ == '__main__':
    main()
