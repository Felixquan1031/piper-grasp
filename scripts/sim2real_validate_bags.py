#!/usr/bin/env python3
"""Run native Isaac checks of bag loading, holes and contact-only proxy lifting.
The lift test uses independent kinematic jaw fixtures, not the PiPER robot/controller.
"""
from pathlib import Path
import argparse,json,sys,hashlib
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--assets',type=Path,required=True);p.add_argument('--mode',choices=['rigid','cloth'],default='rigid');p.add_argument('--gui',action='store_true');p.add_argument('--keep-open',action='store_true');a=p.parse_args();out=a.assets.resolve();mode=a.mode;sys.argv=sys.argv[:1]
for stale in [out/f'isaac_{mode}_failure.json',out/f'isaac_{mode}_validation.json']:stale.unlink(missing_ok=True)
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'width':1280 if a.gui else 848,'height':800 if a.gui else 530,'anti_aliasing':0,'renderer':'RaytracedLighting','extra_args':['--/app/useFabricSceneDelegate=0']})
try:
 import numpy as np
 from PIL import Image
 from scipy.spatial.transform import Rotation
 from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf,Vt,PhysxSchema
 import omni.usd,omni.physx,carb
 settings=carb.settings.get_settings();settings.set_bool('/physics/updateToUsd',True);settings.set_bool('/physics/updateParticlesToUsd',True);settings.set_bool('/physics/updateVelocitiesToUsd',True)
 from isaacsim.core.api import World
 from isaacsim.sensors.camera import Camera
 data=json.loads((out/'scene_parameters.json').read_text());ctx=omni.usd.get_context();ctx.open_stage(str(out/f'scene_{mode}.usda'))
 for _ in range(15):app.update()
 stage=ctx.get_stage();assert UsdGeom.GetStageMetersPerUnit(stage)==1. and UsdGeom.GetStageUpAxis(stage)=='Z'
 checks=[]
 for o in data['objects']:
  root=stage.GetPrimAtPath('/World/'+o['id']);assert root.IsValid();mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/World/'+o['id']+'/Surface'));pts=np.array(mesh.GetPointsAttr().Get());assert np.isfinite(pts).all();assert abs(pts[:,2].max()-o['total_height_m'])<.0015
  checks.append({'id':o['id'],'loaded':True,'finite_mesh':True,'height_m':float(pts[:,2].max()),'mesh_topology':o['mesh_topology']})
 world=World(stage_units_in_meters=1.,physics_dt=1/120.,rendering_dt=1/30.,physics_prim_path='/World/PhysicsScene',set_defaults=False,backend='torch' if mode=='cloth' else 'numpy',device='cuda:0' if mode=='cloth' else None)
 if mode=='cloth':
  world.get_physics_context().enable_gpu_dynamics(True);world.get_physics_context().set_broadphase_type('GPU')
  from isaacsim.core.prims import ClothPrim
  cloth_views={o['id']:world.scene.add(ClothPrim(prim_paths_expr='/World/'+o['id']+'/Surface',name='cloth_'+o['id'],reset_xform_properties=True)) for o in data['objects']}
 world.reset()
 cam=Camera(prim_path='/World/MeasuredCamera',resolution=(848,530),frequency=30);cam.initialize();pose=np.array(data['T_table_camera']);q=Rotation.from_matrix(pose[:3,:3]).as_quat();cam.set_world_pose(pose[:3,3],np.r_[q[3],q[:3]],camera_axes='ros');K=np.array(data['camera_matrix']);cam.set_focal_length(.0012304);cam.set_horizontal_aperture(.0012304*848/K[0,0]);cam.set_vertical_aperture(.0012304*530/K[1,1]);cam.set_lens_aperture(0.);cam.set_clipping_range(.02,20.);cam.set_opencv_pinhole_properties(cx=K[0,2],cy=K[1,2],fx=K[0,0],fy=K[1,1],pinhole=[0.]*8)
 # Lens model supplies cx/cy. Exported aperture offsets must not retain the previous focal scale.
 cam.prim.GetAttribute('horizontalApertureOffset').Set(0.);cam.prim.GetAttribute('verticalApertureOffset').Set(0.)
 cam.set_lens_distortion_model('pinhole')
 cam.set_focal_length(1.);cam.set_horizontal_aperture(848/K[0,0]);cam.set_vertical_aperture(530/K[1,1])
 cam.prim.GetAttribute('horizontalApertureOffset').Set(float(10*(424-K[0,2])/K[0,0]));cam.prim.GetAttribute('verticalApertureOffset').Set(float(10*(K[1,2]-265)/K[1,1]))
 expected=pose.copy();expected[:3,:3]=expected[:3,:3]@np.diag([1,-1,-1]);actual=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(cam.prim)).T
 print('CAMERA_ACTUAL '+json.dumps(actual.tolist())+' EXPECTED '+json.dumps(expected.tolist()),flush=True)
 if not np.allclose(actual,expected,atol=1e-5):
  x=UsdGeom.Xformable(cam.prim);x.ClearXformOpOrder();attr=cam.prim.GetAttribute('xformOp:transform');op=UsdGeom.XformOp(attr) if attr else x.AddTransformOp();op.Set(Gf.Matrix4d(*expected.T.reshape(-1).tolist()));x.SetXformOpOrder([op])
 (out/f'debug_{mode}_initial.usda').write_text(stage.Flatten().ExportToString())
 def render(name,steps=20):
  for _ in range(steps):world.step(render=True)
  rgb=cam.get_rgba();assert rgb is not None and rgb.shape[:2]==(530,848);Image.fromarray(rgb[:,:,:3].astype('uint8')).save(out/name)
 render(f'isaac_{mode}_initial.png',20)
 def bagpose(name):
  return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/'+name))).T
 if mode=='rigid':
  query=omni.physx.get_physx_scene_query_interface()
  def hits(o,local):
   T=bagpose(o['id']);start=(T@np.r_[np.array(local)+[0,-.24,0],1])[:3];direction=T[:3,:3]@np.array([0.,1,0]);found=[]
   def cb(hit):
    path=str(hit.rigid_body)
    if path.startswith('/World/'+o['id']):found.append(path)
    return True
   query.raycast_all(carb.Float3(*start),carb.Float3(*direction),.48,cb);return found
  for o,c in zip(data['objects'],checks):
   h=o['handles'][0];middle=[h['apex_x_m']*.5,0,o['body_height_m']+h['inner_height_m']*.5]
   tests=[hits(o,np.array(middle)+[dx,0,dz]) for dx in [-.005,0,.005] for dz in [-.005,0,.005]]
   material=hits(o,h['grasp_center_local_m']);c.update(opening_rays_tested=len(tests),opening_rays_clear=all(not t for t in tests),apex_material_ray_hit=bool(material))
  for _ in range(220):world.step(render=False)
  for o,c in zip(data['objects'],checks):
   T=bagpose(o['id']);initial=np.array(o['bottom_center_table_m']);c['settled_bottom_m']=T[:3,3].tolist();c['settling_horizontal_drift_mm']=float(np.linalg.norm(T[:2,3]-initial[:2])*1000);c['settling_tilt_deg']=float(np.degrees(np.arccos(np.clip(T[2,2],-1,1))));c['settling_passed']=bool(abs(T[2,3])<.006 and c['settling_tilt_deg']<3 and c['settling_horizontal_drift_mm']<8)
  # Dynamic force-limited jaws on prismatic guides. Bags have contact only: no attachment joint.
  jaws=[];anchors=[];initial_z={o['id']:float(bagpose(o['id'])[2,3]) for o in data['objects']}
  gripmat=UsdShade.Material.Define(stage,'/World/TestFixtures/GripContact');pm=UsdPhysics.MaterialAPI.Apply(gripmat.GetPrim());pm.CreateStaticFrictionAttr(.9);pm.CreateDynamicFrictionAttr(.8);pm.CreateRestitutionAttr(0.)
  for o in data['objects']:
   T=bagpose(o['id']);h=o['handles'][0];center=np.array(h['grasp_center_local_m']);rot=Rotation.from_matrix(T[:3,:3]).as_quat();qrot=Gf.Quatf(float(rot[3]),Gf.Vec3f(*rot[:3].tolist()));worldcenter=(T@np.r_[center,1])[:3]
   anchor=UsdGeom.Xform.Define(stage,f'/World/TestFixtures/{o["id"]}_Guide');anchorop=anchor.AddTranslateOp();anchorop.Set(Gf.Vec3d(*worldcenter.tolist()));anchor.AddOrientOp().Set(qrot);UsdPhysics.RigidBodyAPI.Apply(anchor.GetPrim()).CreateKinematicEnabledAttr(True);UsdPhysics.MassAPI.Apply(anchor.GetPrim()).CreateMassAttr(.1);anchors.append((worldcenter,anchorop))
   for side in [-1,1]:
    cube=UsdGeom.Cube.Define(stage,f'/World/TestFixtures/{o["id"]}_Jaw'+('A' if side<0 else 'B'));cube.CreateSizeAttr(1.);pos=worldcenter+T[:3,:3]@np.array([0,side*.022,0]);cube.AddTranslateOp().Set(Gf.Vec3d(*pos.tolist()));cube.AddOrientOp().Set(qrot);cube.AddScaleOp().Set(Gf.Vec3f(.035,.008,.022));cube.CreateDisplayColorAttr([(.12,.15,.20)]);UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim());UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(.05);UsdPhysics.CollisionAPI.Apply(cube.GetPrim());contact=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim());contact.CreateContactOffsetAttr(.0005);contact.CreateRestOffsetAttr(0.);UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(gripmat,materialPurpose='physics')
    joint=UsdPhysics.PrismaticJoint.Define(stage,str(cube.GetPath())+'_Drive');joint.CreateBody0Rel().SetTargets([anchor.GetPath()]);joint.CreateBody1Rel().SetTargets([cube.GetPath()]);joint.CreateAxisAttr('Y');joint.CreateLocalPos0Attr(Gf.Vec3f(0));joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateLocalRot0Attr(Gf.Quatf(1));joint.CreateLocalRot1Attr(Gf.Quatf(1));joint.CreateLowerLimitAttr(-.04 if side<0 else 0.);joint.CreateUpperLimitAttr(0. if side<0 else .04);drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear');drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(2000.);drive.CreateDampingAttr(12.);drive.CreateMaxForceAttr(4.);drive.CreateTargetPositionAttr(side*.022);drive.CreateTargetVelocityAttr(0.);jaws.append((side,drive))
  def move_jaws(gapcenter,lift):
   for side,drive in jaws:drive.GetTargetPositionAttr().Set(float(side*gapcenter))
   for center,op in anchors:op.Set(Gf.Vec3d(*(center+[0,0,lift]).tolist()))
  for _ in range(8):world.step(render=True)
  for i in range(120):move_jaws(.022*(1-(i+1)/120),0);world.step(render=i%4==0)
  for _ in range(60):world.step(render=False)
  for i in range(144):
   u=(i+1)/144;move_jaws(0,.12*(3*u*u-2*u*u*u));world.step(render=i%4==0)
  render('isaac_rigid_lift.png',16)
  for o,c in zip(data['objects'],checks):
   T=bagpose(o['id']);rise=float(T[2,3]-initial_z[o['id']]);c.update(contact_fixture_lift_m=rise,contact_fixture_lift_passed=rise>.07)
 else:
  for _ in range(220):world.step(render=False)
  for o,c in zip(data['objects'],checks):
   world_points=cloth_views[o['id']].get_world_positions().detach().cpu().numpy()[0];T=np.array(o['T_table_object']);pts=(world_points-T[:3,3])@T[:3,:3];initial=np.load(out/'assets'/f'{o["id"]}_mesh.npz')['points'];displacement=np.linalg.norm(pts-initial,axis=1);c.update(finite_after_2s=bool(np.isfinite(pts).all()),mesh_vertex_displacement_p95_m=float(np.percentile(displacement,95)),local_height_range_m=[float(pts[:,2].min()),float(pts[:,2].max())],cloth_stepping_exercised=bool(displacement.max()>.0001));np.save(out/'assets'/f'{o["id"]}_cloth_after_2s_world.npy',world_points)
  render('isaac_cloth_after_2s.png',8)
 result={'isaac_sim_version':'5.1.0','mode':mode,'parameters_sha256':hashlib.sha256((out/'scene_parameters.json').read_bytes()).hexdigest(),'usd_load_passed':True,'render_passed':True,'step_count':int(world.current_time_step_index),'real_physics_parameters_validated':False,'piper_robot_grasp_tested':False,'fixture_contact_test_only':mode=='rigid','fixture_jaw_dimensions_m':[.035,.008,.022] if mode=='rigid' else None,'fixture_drive_max_force_N_per_jaw':4. if mode=='rigid' else None,'bag_attachment_joint':False,'objects':checks}
 if mode=='cloth':
  result['self_support_matches_real_observation']=all(c['local_height_range_m'][1]>o['body_height_m']*.85 for o,c in zip(data['objects'],checks))
  result['acceptance']='Runtime test only; material identification required. Self-support differs from real upright bags.' if not result['self_support_matches_real_observation'] else 'Runtime test only; friction, load and compliance still unmeasured.'
 result['all_checks_passed']=all((c.get('opening_rays_clear',True) and c.get('apex_material_ray_hit',True) and c.get('settling_passed',True) and c.get('contact_fixture_lift_passed',True)) if mode=='rigid' else (c['finite_after_2s'] and c['cloth_stepping_exercised']) for c in checks)
 (out/f'isaac_{mode}_validation.json').write_text(json.dumps(result,indent=2));print('BAG_VALIDATION '+json.dumps(result),flush=True)
 if a.keep_open:
  world.stop()
  while app.is_running():app.update()
except Exception as exc:
 import traceback;traceback.print_exc();(out/f'isaac_{mode}_failure.json').write_text(json.dumps({'error':str(exc)},indent=2));print('BAG_VALIDATION_FAILED '+str(exc),flush=True)
finally:app.close()
