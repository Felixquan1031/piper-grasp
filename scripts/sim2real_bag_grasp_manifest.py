#!/usr/bin/env python3
"""Export candidate handle frames and offline IK diagnostics. Never opens hardware."""
from pathlib import Path
import argparse,json,sys
import numpy as np,yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from eye_in_hand_toolkit.joint_model import model_pose
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root;out=root/'isaac_assets';data=json.loads((out/'scene_parameters.json').read_text());cal=yaml.safe_load(Path('results/eye_in_hand.yaml').read_text());qcap=json.loads((root/'robot_clear_passive.json').read_text())['joint_deg'];Tbc=model_pose(qcap,cal['robot_model'])@np.array(cal['T_gripper_camera']);Tbt=Tbc@np.array(data['T_camera_table']);prior={'joint_deg':qcap,'T_base_camera_prior':Tbc.tolist(),'T_base_table_prior':Tbt.tolist(),'status':'FK/calibration prior only; capture and passive joint sample were stationary, no fresh absolute registration acceptance'};(root/'robot_registration_prior.json').write_text(json.dumps(prior,indent=2))
lo=np.array([-150,0,-170,-100,-70,-120.]);hi=np.array([124.2,180,0,100,70,120.]);tcp=np.eye(4);tcp[:3,3]=[0,.0027,.120];inverse_tcp=np.linalg.inv(tcp);rng=np.random.default_rng(442)
seeds=[np.array(qcap),np.array([0,60,-60,0,-30,0.]),np.array([0,35,-90,0,30,0.])]+[rng.uniform(lo+.01,hi-.01) for _ in range(6)]
def solve(target):
 goal=target@inverse_tcp
 def residual(q):
  current=model_pose(q,cal['robot_model']);return np.r_[(current[:3,3]-goal[:3,3])*200,Rotation.from_matrix(goal[:3,:3].T@current[:3,:3]).as_rotvec()*5]
 best=None
 for seed in seeds:
  fit=least_squares(residual,np.clip(seed,lo+.001,hi-.001),bounds=(lo,hi),max_nfev=160,ftol=1e-6,xtol=1e-6,gtol=1e-6);fk=model_pose(fit.x,cal['robot_model'])@tcp;pos=float(np.linalg.norm(fk[:3,3]-target[:3,3]));angle=float(np.degrees(Rotation.from_matrix(target[:3,:3].T@fk[:3,:3]).magnitude()));cost=pos+angle*.002
  if best is None or cost<best[0]:best=(cost,fit.x,pos,angle)
  if pos<.002 and angle<2:break
 return {'position_residual_mm':best[2]*1000,'orientation_residual_deg':best[3],'joint_deg':best[1].tolist(),'kinematic_candidate_found':best[2]<.003 and best[3]<3,'collision_checked':False}
result={'units':'m, rad; matrices use column vectors','robot_command_sent':False,'real_execution_authorized':False,'status':'Simulation candidate frames only. Re-detect live handles, collision-check and validate contact before any hardware action.','T_base_table_prior':Tbt.tolist(),'tool_tcp_translation_m':tcp[:3,3].tolist(),'objects':[]}
for o in data['objects']:
 Tbo=Tbt@np.array(o['T_table_object']);h=o['handles'][0];local=np.eye(4);local[:3,:3]=np.array([[-1,0,0],[0,0,1],[0,1,0.]]);local[:3,3]=h['grasp_center_local_m'];real=Tbo@local;pre=real.copy();pre[:3,3]-=real[:3,2]*.04
 yaw=np.arctan2(Tbo[1,0],Tbo[0,0]);trainobj=np.eye(4);trainobj[:3,:3]=Rotation.from_euler('z',yaw).as_matrix();trainobj[:3,3]=[.32,0,0];train=trainobj@local
 candidates=[]
 for spawn_x in [.32,.28,.24,.36]:
  trainobj[0,3]=spawn_x
  for flip in [False,True]:
   candidate=local.copy()
   if flip:candidate[:3,:3]=candidate[:3,:3]@np.diag([-1.,-1.,1.])
   diag=solve(trainobj@candidate);candidates.append((diag,candidate,spawn_x,flip))
   if diag['kinematic_candidate_found']:break
  if diag['kinematic_candidate_found']:break
 chosen=min(candidates,key=lambda t:(not t[0]['kinematic_candidate_found'],t[0]['position_residual_mm']+t[0]['orientation_residual_deg']*2));training_diag,local,spawn_x,flip=chosen;real=Tbo@local;pre=real.copy();pre[:3,3]-=real[:3,2]*.04
 item={'id':o['id'],'category':'takeout_bag','part':'handle_material','T_object_tcp_candidate':local.tolist(),'T_table_tcp_candidate':(np.array(o['T_table_object'])@local).tolist(),'T_base_tcp_PRIOR':real.tolist(),'T_base_pregrasp_PRIOR':pre.tolist(),'closing_axis_object':[0,0,1],'approach_axis_object':[0,1,0],'handle_width_m':h['strap_width_m'],'opening_width_m':h['inner_width_m'],'exposed_opening_height_m':h['inner_height_m'],'measured_layout_target_radius_m':float(np.linalg.norm(real[:3,3])),'training_spawn_base_m':[spawn_x,0,0],'jaw_symmetry_flipped':flip,'training_ik':training_diag,'measured_layout_ik':solve(real)};result['objects'].append(item);print(o['id'],'training',item['training_ik']['kinematic_candidate_found'],'measured',item['measured_layout_ik']['kinematic_candidate_found'],flush=True)
(out/'grasp_frames_SIMULATION_ONLY.json').write_text(json.dumps(result,indent=2))
