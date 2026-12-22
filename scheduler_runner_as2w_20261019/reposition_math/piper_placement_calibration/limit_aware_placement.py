"""Offline-only placement target selection. No actuator or transport imports.

Prefer basket center. Near joint limits, search small inward offsets without
changing taught release height/orientation. Results are never execution-ready.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from offline_planar_calibration import predict,rz,frozen_kinematics

FOLDER=Path(__file__).resolve().parent


@dataclass(frozen=True)
class Policy:
    inner_length_m:float=.42
    inner_width_m:float=.28
    envelope_radius_m:float=.05
    envelope_measurement_confirmed:bool=False
    edge_margin_m:float=.02
    basket_long_axis_in_robot_deg:object=None
    max_offset_m:float=.06
    offset_step_m:float=.01
    inward_angle_candidates_deg:tuple=(0,-20,20,-40,40,-60,60,-80,80)
    hard_joint_margin_deg:float=3.
    near_limit_warning_deg:float=12.
    minimum_offset_improvement_deg:float=1.
    max_ik_seeds:int=4

    def __post_init__(self):
        fields=('inner_length_m','inner_width_m','envelope_radius_m','edge_margin_m','max_offset_m','offset_step_m',
                'hard_joint_margin_deg','near_limit_warning_deg','minimum_offset_improvement_deg')
        if any(type(getattr(self,k)) not in (int,float) or not math.isfinite(getattr(self,k)) or getattr(self,k)<=0 for k in fields):
            raise ValueError('Policy dimensions and margins must be positive finite numbers')
        if self.hard_joint_margin_deg>=self.near_limit_warning_deg:raise ValueError('Hard margin must be below the warning margin')
        if self.max_ik_seeds not in range(1,9):raise ValueError('Use 1 to 8 IK seeds')
        if type(self.envelope_measurement_confirmed) is not bool:raise ValueError('Envelope measurement status must be boolean')
        if self.basket_long_axis_in_robot_deg is not None and not math.isfinite(self.basket_long_axis_in_robot_deg):
            raise ValueError('Invalid basket orientation')
        if not self.inward_angle_candidates_deg or any(not math.isfinite(a) or abs(a)>90 for a in self.inward_angle_candidates_deg):
            raise ValueError('Search directions must remain in the inward half plane')
        if min(self.inner_length_m,self.inner_width_m)/2<=self.envelope_radius_m+self.edge_margin_m:
            raise ValueError('The assumed object/gripper envelope leaves no interior placement region')


def joint_margins(joints,limits):
    q=np.asarray(joints,float);bounds=np.asarray(limits,float)
    if q.shape!=(6,) or bounds.shape!=(6,2) or not np.isfinite(q).all() or not np.isfinite(bounds).all() or np.any(bounds[:,1]<=bounds[:,0]):
        raise ValueError('Invalid six-joint state or limits')
    return np.minimum(q-bounds[:,0],bounds[:,1]-q)


class TargetSelector:
    def __init__(self,model,policy,limits_deg,ik,fk):
        self.model=model;self.policy=policy;self.limits=np.asarray(limits_deg,float);self.ik=ik;self.fk=fk
        joint_margins(self.limits.mean(axis=1),self.limits)

    def center_prediction(self,robot_xy,robot_yaw):
        return predict(self.model,robot_xy,robot_yaw)

    def edge_clearance(self,offset_arm,yaw):
        delta=np.asarray(offset_arm,float);p=self.policy
        if delta.shape!=(2,) or not np.isfinite(delta).all():raise ValueError('Invalid planar basket offset')
        if p.basket_long_axis_in_robot_deg is None:
            # A circle inscribed in the short side is valid for any unknown
            # orientation of this rectangle about its confirmed center.
            return min(p.inner_length_m,p.inner_width_m)/2-np.linalg.norm(delta)-p.envelope_radius_m
        angle=self.model['planar_fit']['rotation_rad']+yaw+math.radians(p.basket_long_axis_in_robot_deg)
        local=rz(-angle)@delta
        return float(min(p.inner_length_m/2-abs(local[0]),p.inner_width_m/2-abs(local[1]))-p.envelope_radius_m)

    def offsets(self,center_xy,yaw):
        center=np.asarray(center_xy,float);radius=float(np.linalg.norm(center))
        if radius<1e-9:return
        p=self.policy;inward=-center/radius
        distances=list(np.arange(p.offset_step_m,p.max_offset_m+1e-10,p.offset_step_m))
        if not distances or distances[-1]<p.max_offset_m-1e-9:distances.append(p.max_offset_m)
        for distance in distances:
            ring=[]
            for angle in p.inward_angle_candidates_deg:
                delta=float(distance)*(rz(math.radians(angle))@inward)
                if np.linalg.norm(center+delta)>radius+1e-10:continue
                if self.edge_clearance(delta,yaw)<p.edge_margin_m-1e-10:continue
                ring.append(delta)
            if ring:yield ring

    def _target(self,center,offset):
        value=dict(center);transform=np.array(center['T_arm_base_flange'],float).copy();transform[:2,3]+=offset
        tcp=np.array(center['bottle_tcp_in_arm_base_m'],float).copy();tcp[:2]+=offset
        value.update(T_arm_base_flange=transform.tolist(),bottle_tcp_in_arm_base_m=tcp.tolist(),offset_arm_xy_m=np.asarray(offset).tolist(),offset_distance_m=float(np.linalg.norm(offset)))
        return value

    def _solutions(self,target,seeds,reference,stats):
        found=[];seen=set();wanted=np.array(target['T_arm_base_flange']);p=self.policy
        for seed in seeds:
            seed=np.asarray(seed,float)
            if seed.shape!=(6,) or not np.isfinite(seed).all():raise ValueError('Invalid IK seed')
            signature=tuple(np.round(seed,5))
            if signature in seen:continue
            seen.add(signature)
            if len(seen)>p.max_ik_seeds:break
            stats['ik_attempts']+=1
            try:q=np.asarray(self.ik(wanted,seed),float)
            except RuntimeError:continue
            if q.shape!=(6,) or not np.isfinite(q).all():continue
            margins=joint_margins(q,self.limits)
            if margins.min()<p.hard_joint_margin_deg-1e-9:continue
            # Verify each returned IK solution; never clip a target joint angle.
            actual=np.asarray(self.fk(q),float)
            if actual.shape!=(4,4) or not np.isfinite(actual).all():continue
            actual_tcp=actual[:3,3]+actual[:3,:3]@np.array(self.model['bottle_tcp_offset_in_flange_m'])
            error=float(np.linalg.norm(actual_tcp-target['bottle_tcp_in_arm_base_m']))
            angle=float(np.degrees(Rotation.from_matrix(wanted[:3,:3]@actual[:3,:3].T).magnitude()))
            if error>.001 or angle>.5:continue
            value={**target,'joint_deg':q.tolist(),'joint_margins_deg':margins.tolist(),
                'minimum_joint_margin_deg':float(margins.min()),'limiting_joint':int(margins.argmin())+1,
                'numerical_tcp_residual_m':error,'numerical_rotation_residual_deg':angle,
                'joint_travel_from_input_deg':float(np.linalg.norm(q-reference)),
                'nominal_edge_clearance_m':float(self.edge_clearance(target['offset_arm_xy_m'],target['robot_yaw_rad']))}
            found.append(value)
            if value['minimum_joint_margin_deg']>=p.near_limit_warning_deg:break
        return found

    def plan(self,robot_xy,robot_yaw,current_joint_deg=None):
        center=self.center_prediction(robot_xy,robot_yaw);center_target=self._target(center,np.zeros(2));p=self.policy
        poses=np.array(self.model['taught_robot_xy_m']);order=np.argsort(np.linalg.norm(poses-robot_xy,axis=1))
        seeds=[self.model['taught_joint_deg'][int(i)] for i in order]
        if current_joint_deg is not None:seeds.insert(0,current_joint_deg)
        reference=np.asarray(seeds[0],float);stats={'ik_attempts':0,'target_positions_tested':1}
        center_solutions=self._solutions(center_target,seeds,reference,stats)
        ranking=lambda c:(-c['minimum_joint_margin_deg'],c['joint_travel_from_input_deg'])
        center_best=min(center_solutions,key=ranking) if center_solutions else None
        result={'schema_version':1,'kind':'offline_limit_aware_basket_target','robot_xy_m':list(robot_xy),'robot_yaw_rad':robot_yaw,
            'basket_center_tcp_in_arm_base_m':center['bottle_tcp_in_arm_base_m'],'center_solution':center_best,
            'joint_warning_deg':p.near_limit_warning_deg,'hard_joint_margin_deg':p.hard_joint_margin_deg,
            'region_model':'eroded rectangle' if p.basket_long_axis_in_robot_deg is not None else 'short-side inscribed circle',
            'assumed_envelope_radius_m':p.envelope_radius_m,'edge_margin_m':p.edge_margin_m,
            'envelope_measurement_confirmed':p.envelope_measurement_confirmed,'can_execute':False,
            'field_accuracy_validated':False,'basket_collision_path_validated':False,
            'websocket_integration_enabled':False,'motion_commands_sent':False}
        def finish(status,selected):
            result.update(status=status,selected=selected,statistics=stats)
            if selected is not None:
                result['selected_target_radial_reduction_m']=float(np.linalg.norm(center['bottle_tcp_in_arm_base_m'][:2])-np.linalg.norm(selected['bottle_tcp_in_arm_base_m'][:2]))
            return result
        if center_best and center_best['minimum_joint_margin_deg']>=p.near_limit_warning_deg:
            return finish('center_preferred',center_best)
        alternatives=[]
        for ring in self.offsets(center['bottle_tcp_in_arm_base_m'][:2],center['robot_yaw_rad']):
            healthy=[]
            for offset in ring:
                stats['target_positions_tested']+=1;target=self._target(center,offset)
                candidate_seeds=([center_best['joint_deg']] if center_best else [])+seeds
                for solution in self._solutions(target,candidate_seeds,reference,stats):
                    alternatives.append(solution)
                    if solution['minimum_joint_margin_deg']>=p.near_limit_warning_deg:healthy.append(solution)
            if healthy:return finish('offset_for_joint_margin',min(healthy,key=ranking))
        if alternatives:
            best=min(alternatives,key=ranking)
            if center_best is None or best['minimum_joint_margin_deg']>=center_best['minimum_joint_margin_deg']+p.minimum_offset_improvement_deg:
                return finish('offset_improves_but_warning_remains',best)
        if center_best:return finish('center_with_joint_warning',center_best)
        return finish('no_feasible_candidate',None)


def load_offline_selector(policy=None):
    model=json.loads((FOLDER/'three-point-model-zero-reference.json').read_text(encoding='utf-8'))
    confirmation=json.loads((FOLDER/'basket-center-confirmation.json').read_text(encoding='utf-8'))
    if not confirmation.get('horizontal_taught_tcp_is_basket_center'):raise ValueError('Basket center has not been confirmed')
    for item in confirmation['taught_samples']:
        data=(FOLDER/item['file']).read_bytes()
        if hashlib.sha256(data).hexdigest()!=item['sha256']:raise ValueError('A taught center record changed')
        if model['source_files'].get(item['file'])!=item['sha256']:raise ValueError('Model and confirmed basket centers differ')
    if model['sample_ids']!=[p['sample_id'] for p in confirmation['taught_samples']]:raise ValueError('Model sample IDs differ from the confirmed centers')
    if policy is None:
        policy=Policy(**json.loads((FOLDER/'placement-policy.json').read_text(encoding='utf-8'))['policy'])
    previous=Path(json.loads((FOLDER.parent/'runtime/piper-dog-calibration-latest.json').read_text())['path'])
    env=frozen_kinematics(previous,model)
    ik=lambda transform,seed:env['solve_ik'](transform,seed,{'robot_model':model['arm_kinematic_model']})
    fk=lambda joints:env['model_pose'](joints,model['arm_kinematic_model'])
    return TargetSelector(model,policy,np.array(env['LIMITS_MDEG'])/1000,ik,fk)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--x',type=float,required=True);parser.add_argument('--y',type=float,required=True)
    parser.add_argument('--yaw-deg',type=float,required=True)
    parser.add_argument('--joints',type=float,nargs=6,help='Optional six joint feedback angles; this does not read hardware')
    parser.add_argument('--output',type=Path,help='Optional new JSON file under the previews folder')
    args=parser.parse_args()
    try:
        selector=load_offline_selector()
        result=selector.plan([args.x,args.y],math.radians(args.yaw_deg),args.joints)
    except ValueError as exc:
        result={'status':'unsupported_input_or_configuration','error':str(exc),'can_execute':False,
            'websocket_integration_enabled':False,'motion_commands_sent':False}
    if args.output:
        directory=FOLDER/'previews';directory.mkdir(exist_ok=True)
        output=args.output if args.output.is_absolute() else FOLDER/args.output
        output=output.resolve()
        if directory.resolve() not in output.parents:raise ValueError('Output must be inside piper_placement_calibration/previews')
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
