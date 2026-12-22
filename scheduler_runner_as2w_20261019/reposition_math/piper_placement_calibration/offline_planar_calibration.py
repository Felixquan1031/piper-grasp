"""Isolated, offline-only AS2W/PiPER planar placement calibration.

Reads taught records and frozen FK/IK source snapshots. This file has no robot
transport, WebSocket, CAN, actuator, service-management or camera imports.
"""
import ast
from datetime import datetime,timezone,timedelta
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation,Slerp

FOLDER=Path(__file__).resolve().parent
ROOT=FOLDER.parent
SHA=lambda data:hashlib.sha256(data).hexdigest()


def rz(angle):
    return np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])


def solve_xy(positions,headings,tcp_xy):
    p=np.asarray(positions,float);a=np.asarray(tcp_xy,float);theta=np.asarray(headings,float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or a.shape!=p.shape or theta.shape!=(len(p),):
        raise ValueError('At least three paired planar poses are required')
    if not all(np.isfinite(v).all() for v in (p,a,theta)):raise ValueError('Nonfinite taught pose')
    rotations=np.array([rz(t) for t in theta]);origin=p.mean(axis=0);centered=p-origin
    linear=np.c_[np.tile(np.eye(2),(len(p),1)),rotations.reshape(-1,2)]
    if np.linalg.matrix_rank(linear,tol=1e-9)<4:raise ValueError('Insufficient heading variation to identify receiving-point offset')
    projection=np.eye(2*len(p))-linear@np.linalg.pinv(linear)
    cosine=projection@centered.ravel()
    sine=projection@np.c_[-centered[:,1],centered[:,0]].ravel()
    observed=projection@a.ravel();correlation=np.array([observed@cosine,observed@sine])
    if np.linalg.norm(correlation)<1e-12:raise ValueError('Translation and heading changes cannot identify map-to-arm rotation')
    # The isotropic planar projection commutes with rotations: cosine and sine
    # have equal norms and zero inner product, giving the global angular fit.
    phi=float(math.atan2(correlation[1],correlation[0]));rotation=rz(phi)
    tu=np.linalg.lstsq(linear,(a-centered@rotation.T).ravel(),rcond=None)[0]
    translation=tu[:2]-rotation@origin;body_offset=rotation.T@tu[2:]
    predicted=p@rotation.T+translation+np.einsum('nij,j->ni',rotations,tu[2:])
    derivative=(np.c_[-centered[:,1],centered[:,0]]@rotation.T).ravel()
    jacobian=np.c_[derivative,linear];singular=np.linalg.svd(jacobian,compute_uv=False)
    if singular[-1]<1e-8:raise ValueError('Planar calibration is not identifiable from these poses')
    return {'rotation_rad':phi,'rotation_deg':math.degrees(phi),'R_arm_map_xy':rotation.tolist(),
        't_arm_map_xy_m':translation.tolist(),'tcp_offset_in_robot_reference_xy_m':body_offset.tolist(),
        'predicted_tcp_xy_m':predicted.tolist(),'xy_fit_residuals_m':np.linalg.norm(predicted-a,axis=1).tolist(),
        'xy_fit_rms_m':float(np.sqrt(np.mean(np.sum((predicted-a)**2,axis=1)))),
        'centered_jacobian_rank':int(np.linalg.matrix_rank(jacobian)),'centered_jacobian_singular_values':singular.tolist(),
        'centered_jacobian_condition':float(singular[0]/singular[-1])}


def wrap(angle):return math.atan2(math.sin(angle),math.cos(angle))


def fit_records(points):
    if len(points)!=3:raise ValueError('This calibration candidate uses exactly the three taught records')
    first=points[0]
    for p in points:
        if not p.get('operator_alignment_confirmed') or p['robot']['posture']!='standing':raise ValueError('Unconfirmed aligned standing pose')
        for k in ('device_id','frame_id','boot_id'):
            if p['robot'][k]!=first['robot'][k]:raise ValueError('Robot reference changed: '+k)
        for k in ('hostname','boot_id','model','calibration_sha256','model_source_sha256','bottle_tcp_offset_in_flange_m'):
            if p['arm'][k]!=first['arm'][k]:raise ValueError('Arm reference changed: '+k)
    if len({p['sample_id'] for p in points})!=3:raise ValueError('Repeated taught sample')
    positions=np.array([p['robot']['position_xy_m'] for p in points],float)
    yaw0=first['robot']['yaw_rad'];headings=np.array([yaw0+wrap(p['robot']['yaw_rad']-yaw0) for p in points])
    tcp=np.array([p['arm']['bottle_tcp_in_arm_base_m'] for p in points],float)
    delta=np.column_stack((positions[1]-positions[0],positions[2]-positions[0]))
    area=abs(float(np.linalg.det(delta)))/2
    if area<1e-5:raise ValueError('Three positions do not span a planar region')
    solved=solve_xy(positions,headings,tcp[:,:2]);height=float(np.mean(tcp[:,2]));pred=np.c_[solved['predicted_tcp_xy_m'],np.full(3,height)]
    transforms=np.array([p['arm']['T_arm_base_flange'] for p in points],float)
    tcp_offset=np.array(first['arm']['bottle_tcp_offset_in_flange_m'],float)
    for t,c in zip(transforms,tcp):
        if not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-7):raise ValueError('Invalid taught flange rotation')
        if not np.allclose(t[:3,3]+t[:3,:3]@tcp_offset,c,atol=1e-8):raise ValueError('Taught flange/TCP convention changed')
    order=np.argsort(headings)
    sensitivity=[]
    for i in range(3):
        for axis in range(2):
            for sign in (-1,1):
                perturbed=positions.copy();perturbed[i,axis]+=.01
                other=solve_xy(perturbed,headings,tcp[:,:2])
                sensitivity.append(math.degrees(wrap(other['rotation_rad']-solved['rotation_rad'])))
    return {'schema_version':1,'kind':'planar_station_and_fixed_receiving_offset_v1','status':'offline_candidate_solved',
        'sample_ids':[p['sample_id'] for p in points],'robot_device_id':first['robot']['device_id'],
        'robot_frame_id':first['robot']['frame_id'],'robot_boot_id':first['robot']['boot_id'],
        'arm_hostname':first['arm']['hostname'],'arm_kinematic_model':first['arm']['model'],
        'arm_calibration_sha256':first['arm']['calibration_sha256'],'arm_model_source_sha256':first['arm']['model_source_sha256'],
        'bottle_tcp_offset_in_flange_m':tcp_offset.tolist(),'planar_fit':solved,'nominal_tcp_height_in_arm_base_m':height,
        'orientation_by_robot_heading':{'headings_rad':headings[order].tolist(),'flange_rotations':transforms[order,:3,:3].tolist()},
        'taught_robot_xy_m':positions.tolist(),'taught_robot_headings_rad':headings.tolist(),
        'taught_joint_deg':[p['arm']['joint_deg'] for p in points],
        'fit_diagnostics':{'training_count':3,'independent_validation_count':0,'map_triangle_area_m2':area,
            'xyz_fit_residuals_m':np.linalg.norm(pred-tcp,axis=1).tolist(),
            'xyz_fit_rms_m':float(np.sqrt(np.mean(np.sum((pred-tcp)**2,axis=1)))),
            'tcp_height_span_m':float(np.ptp(tcp[:,2])),
            'rotation_sensitivity_to_one_robot_coordinate_plus_minus_1cm_deg':[min(sensitivity),max(sensitivity)],
            'sensitivity_is_not_measured_confidence_interval':True,'training_residual_is_not_field_accuracy':True},
        'assumptions':{'map_and_arm_horizontal_planes_are_parallel':True,'receiving_point_fixed_in_robot_reference':True,
            'standing_height_and_bottle_grip_match_teaching':True,'arm_base_and_map_reference_unchanged':True},
        'scope':{'preview_region':'inside the three taught map positions','posture':'standing',
            'heading_range_rad':[float(headings.min()),float(headings.max())],'allow_extrapolation':False,
            'map_height_to_arm_height_calibrated':False,'full_3d_extrinsics_calibrated':False},
        'automatic_release_enabled':False,'field_accuracy_validated':False,'transport_path_validated':False,
        'websocket_integration_enabled':False,'motion_commands_sent':False}


def predict(model,xy,yaw,*,heading_range_rad=None):
    p=np.asarray(xy,float);heading=float(yaw)
    if p.shape!=(2,) or not np.isfinite(p).all() or not math.isfinite(heading):raise ValueError('Invalid query pose')
    if 'taught_residuals_arm_xyz_m' in model:
        from piper_grasp_runner.placement_math import region_weights
        weights=np.array(region_weights(model,p.tolist())[0])
    else:
        triangle=np.array(model['taught_robot_xy_m']);matrix=np.column_stack((triangle[1]-triangle[0],triangle[2]-triangle[0]))
        uv=np.linalg.solve(matrix,p-triangle[0]);weights=np.array([1-uv.sum(),uv[0],uv[1]])
        if weights.min()< -1e-8:raise ValueError('Query lies outside the taught map triangle')
    orientations=model['orientation_by_robot_heading'];ys=np.array(orientations['headings_rad']);heading=ys[1]+wrap(heading-ys[1])
    low,high=(ys[0],ys[-1]) if heading_range_rad is None else heading_range_rad
    if not all(math.isfinite(v) for v in (low,high)) or low>high:raise ValueError('Invalid placement heading range')
    if heading<low-1e-9 or heading>high+1e-9:
        raise ValueError('Query heading lies outside '+('taught headings' if heading_range_rad is None else 'configured placement headings'))
    # Robot yaw determines the receiving point. Only the flange orientation
    # lookup holds its nearest taught endpoint outside the sampled yaw span.
    orientation_heading=float(np.clip(heading,ys[0],ys[-1]))
    fit=model['planar_fit'];rotation=np.array(fit['R_arm_map_xy'])
    tcp_xy=rotation@(p+rz(heading)@np.array(fit['tcp_offset_in_robot_reference_xy_m']))+fit['t_arm_map_xy_m']
    tcp=np.r_[tcp_xy,model['nominal_tcp_height_in_arm_base_m']]
    if 'taught_residuals_arm_xyz_m' in model:
        tcp+=weights@np.array(model['taught_residuals_arm_xyz_m'])
    r=Slerp(ys,Rotation.from_matrix(np.array(orientations['flange_rotations'])))([orientation_heading]).as_matrix()[0]
    flange=np.eye(4);flange[:3,:3]=r;flange[:3,3]=tcp-r@np.array(model['bottle_tcp_offset_in_flange_m'])
    return {'robot_xy_m':p.tolist(),'robot_yaw_rad':heading,'robot_yaw_deg':math.degrees(heading),
        'barycentric_weights':weights.tolist(),'bottle_tcp_in_arm_base_m':tcp.tolist(),'T_arm_base_flange':flange.tolist(),
        'is_preview':True,'motion_commands_sent':False}


def frozen_kinematics(out,model):
    folder=out/'ik-sources';joint=(folder/'joint_model.py').read_bytes();planning=(folder/'bottle_planning.py').read_bytes()
    assert SHA(joint)==model['arm_model_source_sha256']
    assert SHA((folder/'eye_in_hand.yaml').read_bytes())==model['arm_calibration_sha256']
    config=json.loads((folder/'config.json').read_bytes());assert config['tcp_m']==model['bottle_tcp_offset_in_flange_m']
    env={'np':np,'Rotation':Rotation,'least_squares':least_squares,'MODEL_KIND':'piper_dh_zero_offsets_v1'}
    jog=ast.parse((folder/'jog_control.py').read_bytes())
    assignment=next(n for n in jog.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LIMITS_MDEG' for t in n.targets))
    env['LIMITS_MDEG']=ast.literal_eval(assignment.value)
    for source,names in ((joint,{'forward_kinematics','model_pose'}),(planning,{'solve_ik'})):
        nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert {n.name for n in nodes}==names
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-calibration-kinematics','exec'),env)
    return env


def main():
    names=[f'point-{n:03d}.json' for n in (1,2,3)];raw={n:(FOLDER/n).read_bytes() for n in names}
    points=[json.loads(data) for data in raw.values()];model=fit_records(points)
    model['source_files']={n:SHA(data) for n,data in raw.items()}
    index_path=FOLDER/'calibration.json';index_before=index_path.read_bytes()
    out=Path(json.loads((ROOT/'runtime/piper-dog-calibration-latest.json').read_text())['path']);env=frozen_kinematics(out,model)
    triangle=np.array(model['taught_robot_xy_m']);headings=np.array(model['taught_robot_headings_rad']);queries=[]
    for i in range(5):
        for j in range(5-i):
            w=np.array([i,j,4-i-j])/4;queries.append((w@triangle,float(w@headings)))
    for yaw in headings:queries.append((triangle.mean(axis=0),float(yaw)))
    rows=[];failures=[]
    for xy,yaw in queries:
        target=predict(model,xy,yaw);distance=np.linalg.norm(triangle-xy,axis=1);seed=np.array(model['taught_joint_deg'][int(distance.argmin())])
        try:q=env['solve_ik'](np.array(target['T_arm_base_flange']),seed,{'robot_model':model['arm_kinematic_model']})
        except RuntimeError as exc:failures.append({**target,'ik_error':str(exc)});continue
        actual=env['model_pose'](q,model['arm_kinematic_model']);tcp=actual[:3,3]+actual[:3,:3]@np.array(model['bottle_tcp_offset_in_flange_m'])
        residual=float(np.linalg.norm(tcp-target['bottle_tcp_in_arm_base_m']))
        rows.append({**target,'joint_deg':q.tolist(),'numerical_tcp_residual_m':residual})
    preview={'schema_version':1,'kind':'three_point_planar_ik_previews','sample_ids':model['sample_ids'],
        'targets':rows,'failures':failures,'tested_count':len(queries),'solved_count':len(rows),
        'all_sampled_targets_solved':not failures,'numerical_residual_is_not_field_accuracy':True,
        'field_accuracy_validated':False,'transport_path_validated':False,'motion_commands_sent':False,
        'kinematics_source_mode':'frozen local snapshots of the existing calibrated FK and bottle IK; no hardware imports'}
    assert all((FOLDER/n).read_bytes()==data for n,data in raw.items()),'Taught records changed during computation'
    assert index_path.read_bytes()==index_before,'Calibration index changed during computation'
    now=datetime.now(timezone(timedelta(hours=8))).isoformat();model.update(solved_at=now,ik_preview_file='three-point-ik-preview.json')
    index=json.loads(index_before);index.update(status='three_point_planar_offline_candidate_solved',model_file='three-point-model.json',
        ik_preview_file='three-point-ik-preview.json',source_sample_ids=model['sample_ids'],solved_at=now,
        model_scope='Planar map-to-arm relation and fixed receiving-point offset; offline candidate only',
        websocket_integration_enabled=False,automatic_release_enabled=False,field_accuracy_validated=False)
    for name,value in (('three-point-model.json',model),('three-point-ik-preview.json',preview),('calibration.json',index)):
        path=FOLDER/name;temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(path)
    report={'third_robot_pose':points[2]['robot'],'third_joint_deg':points[2]['arm']['joint_deg'],
        'map_to_arm_rotation_deg':model['planar_fit']['rotation_deg'],'map_to_arm_translation_xy_m':model['planar_fit']['t_arm_map_xy_m'],
        'receiving_offset_in_robot_reference_xy_m':model['planar_fit']['tcp_offset_in_robot_reference_xy_m'],
        'fit_diagnostics':model['fit_diagnostics'],'ik_previews_solved':len(rows),'ik_previews_tested':len(queries),
        'websocket_integration_enabled':False,'motion_commands_sent':False}
    (out/'three-point-solve-acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
