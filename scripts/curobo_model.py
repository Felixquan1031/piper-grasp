"""Calibrated PiPER description for cuRobo; no hardware access."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import gemini305g_geometry as housing
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
DESCRIPTION=Path.home() / 'piper_ros_ws/src/piper_ros/src/piper_description'
SRDF=DESCRIPTION.parent/'piper_moveit/piper_with_gripper_moveit/config/piper.srdf'


def dh_origins(model):
    alpha=np.radians([0.,-90.,0.,90.,-90.,90.])
    theta=np.array([0.,-174.22,-100.78,0.,0.,0.])+model['joint_zero_offsets_deg']
    if model['dh_is_offset']:theta[1:3]+=[2.,-2.]
    a=np.array([0.,0.,285.03,-21.98,0.,0.])/1000
    d=np.array([123.,0.,0.,250.75,0.,91.])/1000
    origins=[]
    for i in range(6):
        t=np.eye(4)
        t[:3,:3]=Rotation.from_rotvec([alpha[i],0.,0.]).as_matrix()@Rotation.from_euler('z',theta[i],degrees=True).as_matrix()
        t[:3,3]=[a[i],-np.sin(alpha[i])*d[i],np.cos(alpha[i])*d[i]]
        origins.append(t)
    return origins


def urdf_origin(joint):
    origin=joint.find('origin');t=np.eye(4)
    if origin is not None:
        t[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
        t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
    return t


def make_robot_description(calibration,config,folder):
    """Write exact SDK modified-DH kinematics plus existing mesh descriptions."""
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
    nominal=ET.parse(DESCRIPTION/'urdf/piper_description.urdf').getroot()
    xml=ET.Element('robot',name='piper_calibrated')
    ET.SubElement(xml,'link',name='base_link')
    def joint(parent,child,name,transform,kind='fixed',limits=None):
        ET.SubElement(xml,'link',name=child)
        element=ET.SubElement(xml,'joint',name=name,type=kind)
        ET.SubElement(element,'parent',link=parent);ET.SubElement(element,'child',link=child)
        ET.SubElement(element,'origin',xyz=' '.join(map(str,transform[:3,3])),
                      rpy=' '.join(map(str,Rotation.from_matrix(transform[:3,:3]).as_euler('xyz'))))
        if limits is not None:
            ET.SubElement(element,'axis',xyz='0 0 1')
            ET.SubElement(element,'limit',lower=str(limits[0]),upper=str(limits[1]),effort='100',velocity=str(np.radians(180.)))
    dh={'base_link':np.eye(4)};current=np.eye(4)
    for i,t in enumerate(dh_origins(calibration['robot_model'])):
        name=f'link{i+1}';parent='base_link' if i==0 else f'link{i}'
        joint(parent,name,f'joint{i+1}',t,'revolute',np.radians(np.asarray(LIMITS_MDEG[i])/1000))
        current=current@t;dh[name]=current.copy()
    # Re-express the same collision meshes used by Scene in the exact DH frames.
    q=np.asarray(calibration['robot_model']['joint_zero_offsets_deg'])+[0.,-2.,2.,0.,0.,0.]
    transforms={'base_link':np.eye(4)}
    opening=float(config['actual_max_opening_m'])
    for element in nominal.findall('joint'):
        t=urdf_origin(element);motion=np.eye(4);name=element.get('name')
        if element.get('type')=='revolute':
            axis=np.fromstring(element.find('axis').get('xyz'),sep=' ')
            motion[:3,:3]=Rotation.from_rotvec(axis*np.radians(q[int(name[5:])-1])).as_matrix()
        elif element.get('type')=='prismatic':
            motion[:3,3]=np.fromstring(element.find('axis').get('xyz'),sep=' ')*opening/2*(1 if name=='joint7' else -1)
        transforms[element.find('child').get('link')]=transforms[element.find('parent').get('link')]@t@motion
    meshes={}
    for element in nominal.findall('link'):
        name=element.get('name');mesh=element.find('collision/geometry/mesh')
        if mesh is None or name=='base_link':continue
        pose=transforms[name].copy()
        if name not in dh:
            if name in ('link7','link8'):pose[:3,3]+=current[:3,:3]@np.array([0.,.0027,0.])
            local=np.linalg.inv(current)@pose
            joint('link6',name,f'fixed_{name}',local)
            local=urdf_origin(element.find('collision')) if element.find('collision/origin') is not None else np.eye(4)
        else:
            local=np.linalg.inv(dh[name])@pose
        collision_origin=element.find('collision/origin')
        if collision_origin is not None and name in dh:
            local=local@urdf_origin(element.find('collision'))
        meshes[name]={'file':str(DESCRIPTION/'meshes'/Path(mesh.get('filename')).name),
                      'transform':local.tolist()}
    camera=np.asarray(calibration['T_gripper_camera'],float).copy()
    camera[:3,3]+=camera[:3,:3]@np.asarray(housing.CENTER_M)
    joint('link6','wrist_camera','fixed_wrist_camera',camera)
    joint('link6','flange','fixed_flange',np.eye(4))
    path=folder/'piper_calibrated.urdf'
    ET.ElementTree(xml).write(path,encoding='utf-8',xml_declaration=True)
    ignore={}
    for pair in ET.parse(SRDF).getroot().findall('disable_collisions'):
        a,b=pair.get('link1'),pair.get('link2')
        if a in meshes and b in meshes:ignore.setdefault(a,[]).append(b)
    # Existing Scene checks the camera against table/target, not the arm.
    ignore['wrist_camera']=list(meshes)
    spec={'urdf':str(path),'meshes':meshes,'self_collision_ignore':ignore,
          'camera_dimensions_m':list(housing.SIZE_M),
          'default_joint_position':np.radians(config.get('observe_joint_deg',[0.]*6)).tolist()}
    mesh_signatures=[(item['file'],Path(item['file']).stat().st_mtime_ns,
                      Path(item['file']).stat().st_size) for item in meshes.values()]
    digest=hashlib.sha256(json.dumps({'calibration':calibration['robot_model'],
        'camera':calibration['T_gripper_camera'],'opening':opening,'spec':spec,
        'mesh_signatures':mesh_signatures},sort_keys=True).encode()).hexdigest()
    spec['signature']=digest
    (folder/'model_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    return spec


def fit_robot_spheres(spec,folder):
    """Use cuRobo's sphere fitter, caching the generated representation."""
    import trimesh
    from curobo.sphere_fit import fit_spheres_to_mesh,SphereFitType
    path=Path(folder)/'collision_spheres.json'
    if path.exists():
        cached=json.loads(path.read_text())
        if cached['signature']==spec['signature']:return cached['spheres']
    spheres={}
    for name,item in spec['meshes'].items():
        mesh=trimesh.load(item['file'],force='mesh',process=False)
        mesh.apply_transform(item['transform'])
        fit=fit_spheres_to_mesh(mesh,fit_type=SphereFitType.VOXEL)
        centers=np.asarray(fit.centers.cpu() if hasattr(fit.centers,'cpu') else fit.centers)
        radii=np.asarray(fit.radii.cpu() if hasattr(fit.radii,'cpu') else fit.radii)
        spheres[name]=[{'center':p.tolist(),'radius':float(r)} for p,r in zip(centers,radii)]
    mesh=trimesh.creation.box(extents=spec['camera_dimensions_m'])
    fit=fit_spheres_to_mesh(mesh,fit_type=SphereFitType.VOXEL)
    centers=np.asarray(fit.centers.cpu() if hasattr(fit.centers,'cpu') else fit.centers)
    radii=np.asarray(fit.radii.cpu() if hasattr(fit.radii,'cpu') else fit.radii)
    spheres['wrist_camera']=[{'center':p.tolist(),'radius':float(r)} for p,r in zip(centers,radii)]
    path.write_text(json.dumps({'signature':spec['signature'],'spheres':spheres},indent=2)+'\n')
    return spheres


def robot_config(spec,spheres):
    names=[f'joint{i+1}' for i in range(6)]
    return {'robot_cfg':{'kinematics':{
        'urdf_path':spec['urdf'],'base_link':'base_link','tool_frames':['flange'],
        'collision_link_names':list(spheres),'collision_spheres':spheres,
        'collision_sphere_buffer':0.,'self_collision_buffer':{name:0. for name in spheres},
        'self_collision_ignore':spec['self_collision_ignore'],
        'grasp_contact_link_names':['link7','link8'],
        'cspace':{'joint_names':names,'default_joint_position':spec['default_joint_position'],
                  'cspace_distance_weight':[1.]*6,'null_space_weight':[1.]*6,
                  'max_acceleration':10.,'max_jerk':500.,'position_limit_clip':0.}}}}
