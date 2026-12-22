#!/usr/bin/env python3
"""JSON-lines cuRobo worker. CUDA dependencies stay outside the robot venv."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from bottle_obstacles import scene_obstacles,cylinder_pose


class TargetContactScene:
    """Keep finger collision enabled against neighbours during grasp search."""
    def disable_link_collision(self,links):
        if getattr(self,'bottle_target_contact_only',False) and set(links)=={'link7','link8'}:
            self.scene_collision_checker.enable_obstacle('target',False)
        else:super().disable_link_collision(links)

    def enable_link_collision(self,links):
        if getattr(self,'bottle_target_contact_only',False) and set(links)=={'link7','link8'}:
            self.scene_collision_checker.enable_obstacle('target',True)
        else:super().enable_link_collision(links)


class Planner:
    def __init__(self):
        self.planner=None;self.filter_solver=None;self.signature=None
        self.initialization_seconds=0.;self.robot=None;self.world_shape=None
        self.geometry_runtime=None;self.geometry_signature=None
        self.scene_mesh_capacity=1

    def geometry(self,request):
        from curobo_geometry import GpuBottleGeometry
        from curobo_model import DESCRIPTION,SRDF
        assets=[DESCRIPTION/'urdf/piper_description.urdf',SRDF,
                *sorted((DESCRIPTION/'meshes').glob('*.STL')),
                *sorted((DESCRIPTION/'meshes').glob('*.stl'))]
        signature=(json.dumps(request['calibration'],sort_keys=True),
                   tuple((str(path),path.stat().st_mtime_ns,path.stat().st_size) for path in assets))
        if self.geometry_runtime is None or self.geometry_signature!=signature:
            self.geometry_runtime=GpuBottleGeometry(request['calibration'])
            self.geometry_signature=signature
        if request['action']=='lift_ik':return self.geometry_runtime.solve_lift(request)
        if request['action']=='closure':return self.geometry_runtime.closure(request)
        if request['action']=='observation_path':return self.geometry_runtime.observation_path(request)
        return self.geometry_runtime.evaluate(request)

    def initialize(self,calibration,config,required_meshes=1):
        import numpy as np
        from curobo.motion_planner import MotionPlanner,MotionPlannerCfg
        from curobo_model import make_robot_description,fit_robot_spheres,robot_config

        folder=ROOT/'runtime/grasp/curobo'
        spec=make_robot_description(calibration,config,folder)
        started=time.monotonic()
        if (self.planner is None or self.signature!=spec['signature']
                or required_meshes>self.scene_mesh_capacity):
            if self.filter_solver is not None:self.filter_solver.destroy();self.filter_solver=None
            if self.planner is not None:self.planner.destroy()
            spheres=fit_robot_spheres(spec,folder)
            self.robot=robot_config(spec,spheres)
            kinematics=self.robot['robot_cfg']['kinematics']
            kinematics['collision_link_names']=[*kinematics['collision_link_names'],'flange']
            kinematics['extra_collision_spheres']={'flange':32}
            kinematics['self_collision_buffer']['flange']=0.
            kinematics['self_collision_ignore']['flange']=list(spheres)
            self.scene_mesh_capacity=max(self.scene_mesh_capacity,required_meshes)
            cfg=MotionPlannerCfg.create(robot=self.robot,
                collision_cache={'cuboid':2,'mesh':self.scene_mesh_capacity},max_goalset=40,
                position_tolerance=.0005,orientation_tolerance=float(np.radians(.5)),
                optimizer_collision_activation_distance=0.,interpolation_dt=.04)
            class BottleMotionPlanner(TargetContactScene,MotionPlanner):pass
            self.planner=BottleMotionPlanner(cfg)
            self.world_shape=None
            self.planner.warmup(enable_graph=False,num_warmup_iterations=1)
            self.signature=spec['signature']
            self.initialization_seconds=time.monotonic()-started
        else:self.initialization_seconds=0.
        return self.planner

    def warmup(self,request):
        self.initialize(request['calibration'],request['config'])
        return {'backend':'curobo','initialization_seconds':self.initialization_seconds,
                'model_signature':self.signature}

    def prepare(self,request):
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation
        from curobo.types import JointState,GoalToolPose
        from curobo._src.geom.types import SceneCfg,Cuboid,Cylinder

        config=request['config'];g=request['geometry']
        obstacles=scene_obstacles(g);required_meshes=1+len(obstacles)
        p=self.initialize(request['calibration'],config,required_meshes)
        axis=np.asarray(g['axis'],float);axis/=np.linalg.norm(axis)
        height=float(g.get('collision_height_m',g['height_m']))+.004
        center=np.asarray(g['bottom_center_m'])+axis*float(g.get('collision_height_m',g['height_m']))/2
        rotation=Rotation.align_vectors([axis],[[0.,0.,1.]])[0]
        xyzw=rotation.as_quat();quaternion=[xyzw[3],*xyzw[:3]]
        cylinder=Cylinder(name='target',pose=[*center,*quaternion],height=height,
                          radius=float(g['radius_m'])+float(config.get('planning_object_margin_m',.004)))
        cylinders=[cylinder]
        for obstacle in obstacles:
            pose,obstacle_height=cylinder_pose(obstacle)
            xyzw=Rotation.from_matrix(pose[:3,:3]).as_quat()
            cylinders.append(Cylinder(name=obstacle['id'],pose=[*pose[:3,3],xyzw[3],*xyzw[:3]],
                # Fold the existing 2-mm distance test into the search world.
                height=obstacle_height+.004+2*.002,
                radius=float(obstacle['radius_m'])+float(config.get('planning_object_margin_m',.004))+.002))
        world=SceneCfg(cuboid=[Cuboid(name='table',pose=[0.,0.,-.985,1.,0.,0.,0.],dims=[2.,2.,2.])],
                       mesh=[item.get_mesh() for item in cylinders])
        shape=tuple((item.name,item.height,item.radius) for item in cylinders)
        # Mesh names are cached by cuRobo. A new bottle radius/height needs
        # fresh mesh data, while its pose can be updated without reloading IK.
        if self.world_shape is not None and self.world_shape!=shape:p.clear_scene_cache()
        self.world_shape=shape
        p.update_world(world)
        p.bottle_target_contact_only=bool(obstacles)
        poses=np.asarray(request['poses'],np.float32)
        state=JointState.from_position(torch.as_tensor(np.radians(request['joint_deg']),
            device='cuda',dtype=torch.float32).reshape(1,6),joint_names=p.joint_names)
        return p,poses,state

    @staticmethod
    def goals(poses,*,batched=False):
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation
        from curobo.types import GoalToolPose
        xyzw=Rotation.from_matrix(poses[:,:3,:3]).as_quat().astype(np.float32)
        shape=(-1,1,1,1) if batched else (1,1,1,-1)
        return GoalToolPose(tool_frames=['flange'],
            position=torch.as_tensor(poses[:,:3,3].copy(),device='cuda').reshape(*shape,3),
            quaternion=torch.as_tensor(xyzw[:,[3,0,1,2]].copy(),device='cuda').reshape(*shape,4))

    def filter(self,request):
        """Parallel per-pose IK, before confidence top-K discards useful grasps."""
        import numpy as np
        import torch
        from curobo.inverse_kinematics import InverseKinematics,InverseKinematicsCfg
        from curobo.types import JointState
        p,poses,state=self.prepare(request)
        started=time.monotonic()
        if self.filter_solver is None:
            cfg=InverseKinematicsCfg.create(robot=self.robot,
                optimizer_configs=['ik/lbfgs_ik.yml'],max_batch_size=40,num_seeds=32,
                position_tolerance=.0005,orientation_tolerance=float(np.radians(.5)),
                optimizer_collision_activation_distance=0.)
            self.filter_solver=InverseKinematics(cfg,p.scene_collision_checker)
        ik=self.filter_solver;rows=[]
        p.reset_seed();ik.reset_seed()
        for offset in range(0,len(poses),40):
            batch=poses[offset:offset+40];count=len(batch)
            # Keep all JointState fields at the captured batch size. The
            # upstream small-batch adapter does not pad its jerk tensor.
            if count<40:batch=np.concatenate([batch,np.repeat(batch[:1],40-count,axis=0)])
            start=JointState.from_position(state.position.repeat(40,1),joint_names=p.joint_names)
            kinematics=ik.kinematics.config.kinematics_config
            neighbours=scene_obstacles(request['geometry'])
            if neighbours:p.scene_collision_checker.enable_obstacle('target',False)
            else:
                for link in ('link7','link8'):kinematics.disable_link_spheres(link)
            try:
                grasp=ik.solve_pose(self.goals(batch,batched=True),current_state=start,return_seeds=1)
            finally:
                if neighbours:p.scene_collision_checker.enable_obstacle('target',True)
                else:
                    for link in ('link7','link8'):kinematics.enable_link_spheres(link)
            # The solver reuses its result buffers on the pregrasp solve.
            grasp_reachable=grasp.success[:count].reshape(count,-1).any(dim=1).cpu().tolist()
            grasp_position_error_mm=(grasp.position_error[:count,0]*1000).cpu().tolist()
            grasp_orientation_error_deg=torch.rad2deg(grasp.rotation_error[:count,0]).cpu().tolist()
            grasp_deg=torch.rad2deg(grasp.solution[:count,0]).cpu().tolist()
            pre=batch.copy()
            pre[:,:3,3]-=float(request['config']['pregrasp_distance_m'])*pre[:,:3,2]
            grasp_state=JointState.from_position(grasp.solution[:,0].clone(),joint_names=p.joint_names)
            approach=ik.solve_pose(self.goals(pre,batched=True),current_state=grasp_state,return_seeds=1)
            for i in range(count):
                rows.append({'index':offset+i,
                    'grasp_reachable':grasp_reachable[i],
                    'pregrasp_reachable':bool(approach.success[i].any()),
                    'grasp_position_error_mm':grasp_position_error_mm[i],
                    'grasp_orientation_error_deg':grasp_orientation_error_deg[i],
                    'pregrasp_deg':torch.rad2deg(approach.solution[i,0]).cpu().tolist(),
                    'grasp_deg':grasp_deg[i]})
        return {'backend':'curobo','phase':'candidate_reachability','candidate_count':len(poses),
            'initialization_seconds':self.initialization_seconds,
            'gpu_filter_seconds':time.monotonic()-started,'candidates':rows,
            'scene_obstacle_ids':[obj['id'] for obj in scene_obstacles(request['geometry'])]}

    def plan(self,request):
        import numpy as np
        p,poses,state=self.prepare(request)
        plan_started=time.monotonic()
        try:
            options=({'use_trajopt_for_goalset_selection':False}
                     if request.get('selection_policy')=='paper_ik' else {})
            result=p.plan_grasp(self.goals(poses),state,
                grasp_approach_axis='z',grasp_approach_offset=-float(request['config']['pregrasp_distance_m']),
                grasp_approach_in_tool_frame=True,plan_approach_to_grasp=True,
                plan_grasp_to_lift=request.get('plan_grasp_to_lift',False),
                grasp_lift_axis='z',grasp_lift_offset=float(request['config'].get('lift_m',0.)),
                grasp_lift_in_tool_frame=False,
                disable_collision_links=['link7','link8'],**options)
        finally:
            if scene_obstacles(request['geometry']):p.scene_collision_checker.enable_obstacle('target',True)
        report={'backend':'curobo','goal_count':len(poses),'status':str(result.status),
                'initialization_seconds':self.initialization_seconds,
                'gpu_planning_seconds':time.monotonic()-plan_started,
                'success':bool(result.success is not None and result.success.any()),
                'scene_obstacle_ids':[obj['id'] for obj in scene_obstacles(request['geometry'])],
                'contact_policy':'target_only' if scene_obstacles(request['geometry']) else 'original_link_contact'}
        if result.goalset_index is not None:
            report['goal_index']=int(result.goalset_index.reshape(-1)[0].item())
        if not report['success']:
            report['failure_stage']={
                'Goalset planning returned None.':'grasp_ik',
                'No grasp in goal set was reachable.':'goalset_trajectory',
                'Planning to approach pose failed.':'pregrasp_trajectory',
                'Planning to grasp pose failed.':'grasp_trajectory',
            }.get(str(result.status),'gpu_planning')
            return report
        def trajectory(name):
            values=getattr(result,name+'_interpolated_trajectory').position.detach().cpu().numpy().reshape(-1,6)
            last=getattr(result,name+'_interpolated_last_tstep')
            if last is not None:values=values[:int(last.reshape(-1)[0].item())+1]
            return np.degrees(values).tolist()
        report.update(pregrasp_trajectory_deg=trajectory('approach'),
                      grasp_trajectory_deg=trajectory('grasp'))
        if request.get('plan_grasp_to_lift',False):
            report['lift_trajectory_deg']=trajectory('lift')
        if request.get('selection_policy')=='paper_ik':
            report.update(
                timeopt_enabled=bool(p.config.trajopt_solver_config.enable_timeopt),
                pregrasp_sample_dt_s=float(result.approach_interpolated_trajectory.dt.reshape(-1)[0]),
                grasp_sample_dt_s=float(result.grasp_interpolated_trajectory.dt.reshape(-1)[0]))
            report['pregrasp_timeopt_duration_s']=report['pregrasp_sample_dt_s']*(len(report['pregrasp_trajectory_deg'])-1)
            report['grasp_timeopt_duration_s']=report['grasp_sample_dt_s']*(len(report['grasp_trajectory_deg'])-1)
            if request.get('plan_grasp_to_lift',False):
                report['lift_sample_dt_s']=float(result.lift_interpolated_trajectory.dt.reshape(-1)[0])
                report['lift_timeopt_duration_s']=report['lift_sample_dt_s']*(len(report['lift_trajectory_deg'])-1)
        return report

    def scene_transit(self,request):
        """Keep fixed joint endpoints while routing the moving assembly past bottles."""
        import numpy as np
        import torch
        from curobo.types import JointState
        p,_,state=self.prepare({**request,'poses':[]})
        goal=JointState.from_position(torch.as_tensor(np.radians(request['target_deg']),
            device='cuda',dtype=torch.float32).reshape(1,6),joint_names=p.joint_names)
        started=time.monotonic();attached=request.get('attached')
        try:
            p.scene_collision_checker.enable_obstacle('target',False)
            # Preserve the commissioned fixed-route table policy. This stage
            # adds bottle obstacles without reinstating the separate table gate.
            p.scene_collision_checker.enable_obstacle('table',False)
            if attached is not None:
                g=request['geometry'];height=float(g.get('collision_height_m',g['height_m']))
                z=np.linspace(0.,height,32);transform=np.asarray(attached,float)
                centers=np.c_[np.zeros((32,2)),z]@transform[:3,:3].T+transform[:3,3]
                radii=np.full(32,np.hypot(float(g['radius_m']),height/62))
                spheres=torch.as_tensor(np.c_[centers,radii],device='cuda',dtype=torch.float32)
                p.attachment_manager.update(spheres,state,link_name='flange')
            result=p.plan_cspace(goal,state)
            success=bool(result is not None and result.success.any())
            report={'backend':'curobo','success':success,
                'status':'planned' if success else 'no_neighbour_free_path',
                'scene_obstacle_ids':[row['id'] for row in scene_obstacles(request['geometry'])],
                'attached':attached is not None,'gpu_planning_seconds':time.monotonic()-started,
                'collision_scope':'neighbour_bottles_at_original_fixed_joint_endpoints'}
            if success:
                values=result.interpolated_trajectory.position.detach().cpu().numpy().reshape(-1,6)
                last=result.interpolated_last_tstep
                if last is not None:values=values[:int(last.reshape(-1)[0].item())+1]
                path=np.degrees(values);path[0]=request['joint_deg'];path[-1]=request['target_deg']
                report['trajectory_deg']=path.tolist()
            return report
        finally:
            if attached is not None:p.attachment_manager.detach(link_name='flange')
            p.scene_collision_checker.enable_obstacle('target',True)
            p.scene_collision_checker.enable_obstacle('table',True)


def main():
    planner=Planner()
    for line in sys.stdin:
        request=json.loads(line)
        try:
            # Libraries may print startup/kernel messages; stdout is IPC only.
            with contextlib.redirect_stdout(sys.stderr):
                action=request.get('action','plan')
                if action=='warmup':result=planner.warmup(request)
                elif action in ('geometry','lift_ik','closure','observation_path'):result=planner.geometry(request)
                elif action=='filter':result=planner.filter(request)
                elif action=='plan':result=planner.plan(request)
                elif action=='scene_transit':result=planner.scene_transit(request)
                else:raise ValueError('Unknown cuRobo action: '+str(action))
            reply={'ok':True,'result':result}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            reply={'ok':False,'error':str(error)}
            # An exception may interrupt upstream temporary collision/criteria
            # changes. Rebuild on the next request instead of reusing that state.
            if request.get('action') not in ('geometry','lift_ik','closure','observation_path'):
                if planner.filter_solver is not None:planner.filter_solver.destroy()
                if planner.planner is not None:planner.planner.destroy()
                planner=Planner()
        print(json.dumps(reply),flush=True)


if __name__=='__main__':main()
