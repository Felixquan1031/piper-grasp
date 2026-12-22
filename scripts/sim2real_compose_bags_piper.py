#!/usr/bin/env python3
"""Compose local PiPER preview stages without changing the user's existing project."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,Gf
from sim2real_export_usd import transform
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--project-scene',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=root/'isaac_assets';source=a.project_scene.resolve();original_hash=hashlib.sha256(source.read_bytes()).hexdigest();data=json.loads((out/'scene_parameters.json').read_text());prior=json.loads((root/'robot_registration_prior.json').read_text());base=Usd.Stage.Open(str(source));Tworldbase=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(base.GetPrimAtPath('/World/Piper'))).T
Tprior=Tworldbase@np.array(prior['T_base_table_prior']);yaw=np.arctan2(Tprior[1,0],Tprior[0,0]);Tdisplay=np.eye(4);Tdisplay[:3,:3]=[[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]];Tdisplay[:3,3]=Tprior[:3,3];Tdisplay[2,3]=.75
registration={'T_world_robot_base':Tworldbase.tolist(),'T_world_table_prior':Tprior.tolist(),'T_world_table_display':Tdisplay.tolist(),'alignment_status':'FK prior; display table normal snapped to existing horizontal table at z=0.75 m; not physical registration acceptance','original_project_scene':str(source),'original_project_sha256':original_hash,'active_training_bag':'CHAGEE','training_spawn_base_m':[.32,0,0],'layouts':{}}
for layout in ['measured','training']:
 stage=Usd.Stage.CreateNew(str(out/f'LOCAL_PIPER_{layout}.usda'));stage.GetRootLayer().subLayerPaths=[str(source)];UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z');stage.SetDefaultPrim(stage.GetPrimAtPath('/World'))
 for path in ['/World/Bottle','/World/defaultGroundPlane']+(['/World/Table'] if layout=='measured' else []):
  if stage.GetPrimAtPath(path):stage.OverridePrim(path).SetActive(False)
 group=UsdGeom.Xform.Define(stage,'/World/TakeoutBags');transform(group.GetPrim(),Tdisplay);positions=[]
 for o in data['objects']:
  T=np.array(o['T_table_object']);prim=stage.DefinePrim('/World/TakeoutBags/'+o['id'],'Xform');prim.GetReferences().AddReference(o['rigid_asset'])
  if layout=='training' and o['id']=='CHAGEE':
   spawn=(np.linalg.inv(Tdisplay)@Tworldbase@np.r_[[.32,0,0],1])[:3];spawn[2]=0;T[:3,3]=spawn
  elif layout=='training':
   staging={'KFC':[.25,-.17,.75],'GOODME':[.58,.15,.75],'FUFU':[.58,-.17,.75]}
   T[:3,3]=(np.linalg.inv(Tdisplay)@np.r_[staging[o['id']],1])[:3]
  transform(prim,T);worldobj=Tdisplay@T;positions.append({'id':o['id'],'bottom_world_m':worldobj[:3,3].tolist(),'bottom_base_m':(np.linalg.inv(Tworldbase)@worldobj)[:3,3].tolist()})
 patch=UsdGeom.Cube.Define(stage,'/World/TakeoutBags/TableSupportPatch');patch.CreateSizeAttr(1.);patch.AddTranslateOp().Set(Gf.Vec3d(.16,.19,-.015));patch.AddScaleOp().Set(Gf.Vec3d(.92,1.40,.030));patch.CreateDisplayColorAttr([(.55,.4,.25)]);UsdPhysics.CollisionAPI.Apply(patch.GetPrim());patch.GetPrim().SetCustomDataByKey('sim2real:status','Support plane only; footprint/thickness are scene construction values')
 if layout=='training':patch.GetPrim().SetActive(False)
 cam=UsdGeom.Camera.Define(stage,'/World/BagOverview');cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.15,-1.55,1.85),Gf.Vec3d(-.08,-.26,.94),Gf.Vec3d(0,0,1)).GetInverse());cam.CreateFocalLengthAttr(28.);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
 if layout=='training':cam.GetOrderedXformOps()[0].Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(1.15,-1.35,1.85),Gf.Vec3d(.22,0,1.0),Gf.Vec3d(0,0,1)).GetInverse())
 measured=UsdGeom.Camera.Define(stage,'/World/TakeoutBags/MeasuredCamera');pose=np.array(data['T_table_camera']);pose[:3,:3]=pose[:3,:3]@np.diag([1,-1,-1]);transform(measured.GetPrim(),pose);K=np.array(data['camera_matrix']);measured.CreateFocalLengthAttr(10.);measured.CreateHorizontalApertureAttr(float(10*848/K[0,0]));measured.CreateVerticalApertureAttr(float(10*530/K[1,1]));measured.CreateClippingRangeAttr(Gf.Vec2f(.02,100));measured.CreateFStopAttr(0.)
 stage.GetRootLayer().customLayerData={'cameraSettings':{'boundCamera':'/World/BagOverview'},'sim2real_layout':layout,'local_project_dependency':str(source),'physics_parameters':'UNIDENTIFIED placeholders'};stage.GetRootLayer().Save();registration['layouts'][layout]=positions
assert hashlib.sha256(source.read_bytes()).hexdigest()==original_hash
(out/'piper_registration_LOCAL.json').write_text(json.dumps(registration,indent=2));print(json.dumps(registration,indent=2))
