#!/usr/bin/env python3
"""Check USD dependencies, package only portable assets, then test a relocated extraction."""
from pathlib import Path
import argparse,json,hashlib,zipfile,tempfile
from pxr import Usd,UsdGeom,UsdUtils
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);a=p.parse_args();out=a.assets.resolve();data=json.loads((out/'scene_parameters.json').read_text());sha=hashlib.sha256((out/'scene_parameters.json').read_bytes()).hexdigest()
# The explicitly named entry point keeps the uncalibrated cloth model separate from the default rigid proxy.
(out/'scene_cloth_EXPERIMENTAL.usda').write_text('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n    subLayers = [@scene_cloth.usda@]\n)\n')
checks=[]
for name in ['scene_rigid.usda','scene_cloth_EXPERIMENTAL.usda']:
 stage=Usd.Stage.Open(str(out/name));assert UsdGeom.GetStageMetersPerUnit(stage)==1.;assert UsdGeom.GetStageUpAxis(stage)=='Z';layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(out/name));assert not unresolved,(name,unresolved)
 checks.append({'scene':name,'unresolved_dependencies':list(map(str,unresolved)),'layers':len(layers),'assets':len(assets)})
rigid=json.loads((out/'isaac_rigid_validation.json').read_text());assert rigid['parameters_sha256']==sha and rigid['all_checks_passed'], 'Rigid validation is missing or stale'
cloth=json.loads((out/'isaac_cloth_validation.json').read_text());assert cloth['parameters_sha256']==sha and cloth['all_checks_passed'], 'Cloth runtime validation is missing or stale'
pending=[o['id'] for o in data['objects'] if o['handle_height_source']!='user ruler']
audit={'parameters_sha256':sha,'portable_scene_dependencies':checks,'ruler_body_dimensions_complete':True,'pending_ruler_handle_heights':pending,'geometry_status':'draft pending handle-height clarification' if pending else 'ruler dimensions integrated; unobserved folds/twist remain estimates','rigid_runtime_checks_passed':True,'cloth_runtime_checks_passed':True,'cloth_matches_real_self_support':cloth['self_support_matches_real_observation'],'real_material_parameters_validated':False,'piper_robot_grasp_tested':False,'relocation_test_passed':False}
(out/'asset_validation.json').write_text(json.dumps(audit,indent=2))
fixed=['scene_rigid.usda','scene_cloth.usda','scene_cloth_EXPERIMENTAL.usda','scene_parameters.json','ruler_measurements.json','source_texture_quads.json','READ_ME_zh.txt','grasp_frames_SIMULATION_ONLY.json','topology_validation.json','isaac_rigid_validation.json','isaac_cloth_validation.json','asset_validation.json','isaac_geometry_current.png','isaac_rigid_lift.png','isaac_cloth_after_2s.png']
files=[out/n for n in fixed]+list((out/'assets').glob('*.usda'))+list((out/'assets').glob('*_mesh.npz'))+list((out/'textures').glob('*.png'))+list((out/'evidence').glob('*'))
def write_zip():
 with zipfile.ZipFile(out/'four_takeout_bags_isaac.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(files):z.write(f,f.relative_to(out))
write_zip()
with tempfile.TemporaryDirectory(prefix='bag_usd_relocation_') as directory:
 root=Path(directory)
 with zipfile.ZipFile(out/'four_takeout_bags_isaac.zip') as z:z.extractall(root)
 for name in ['scene_rigid.usda','scene_cloth_EXPERIMENTAL.usda']:
  stage=Usd.Stage.Open(str(root/name));assert stage;_,_,bad=UsdUtils.ComputeAllDependencies(str(root/name));assert not bad,(name,bad)
audit['relocation_test_passed']=True;(out/'asset_validation.json').write_text(json.dumps(audit,indent=2));write_zip();print(json.dumps(audit,indent=2));print('ZIP_BYTES',(out/'four_takeout_bags_isaac.zip').stat().st_size)
