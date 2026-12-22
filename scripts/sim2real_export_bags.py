#!/usr/bin/env python3
"""Create hollow bag meshes, open ribbon handles and separate rigid/cloth USD assets.
Runs using Isaac Sim's Python with pxr/PhysxSchema; no hardware/control imports.
"""
from pathlib import Path
import argparse,json,collections
import numpy as np
from pxr import Gf,Sdf,Usd,UsdGeom,UsdLux,UsdPhysics,UsdShade,Vt,PhysxSchema
from sim2real_export_usd import material,transform

class Builder:
 def __init__(self): self.p=[];self.uv=[];self.f=[];self.groups=[];self.lookup={}
 def vertex(self,p,uv=(0,0)):
  key=tuple(np.round(p,7))
  if key in self.lookup:return self.lookup[key]
  i=len(self.p);self.lookup[key]=i;self.p.append(p);self.uv.append(uv);return i
 def grid(self,xyz,uv,group,flip=False):
  ids=np.array([[self.vertex(p,t) for p,t in zip(row,tex)] for row,tex in zip(xyz,uv)])
  for i in range(ids.shape[0]-1):
   for j in range(ids.shape[1]-1):
    a,b,c,d=int(ids[i,j]),int(ids[i,j+1]),int(ids[i+1,j+1]),int(ids[i+1,j])
    for face in [(a,b,c),(a,c,d)]:
     if len(set(face))==3:self.f.append(face[::-1] if flip else face);self.groups.append(group)
  return ids

def ribbon(o,h,step=.005):
 from scipy.interpolate import PchipInterpolator
 a=h['anchor_span_m']/2;w=h['strap_width_m'];H=o['body_height_m'];peak=h['outer_top_z_m']-w/2;acx=h.get('anchor_center_x_m',0.)
 if h.get('centerline_local_m'):
  control=np.array(h['centerline_local_m']);distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(control,axis=0),axis=1))];samples=np.linspace(0,distance[-1],max(24,int(distance[-1]/step)));centers=PchipInterpolator(distance,control,axis=0)(samples)
 else:
  rz=min(a,(peak-H)*.65);spring=peak-rz;left=np.c_[np.full(8,-a),np.linspace(H,spring,8)];theta=np.linspace(0,np.pi,26);arch=np.c_[-a*np.cos(theta),spring+rz*np.sin(theta)];right=np.c_[np.full(8,a),np.linspace(spring,H,8)];xz=np.vstack([left[:-1],arch,right[1:]])
  distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xz,axis=0),axis=1))];samples=np.linspace(0,distance[-1],max(16,int(distance[-1]/step)));xz=np.c_[np.interp(samples,distance,xz[:,0]),np.interp(samples,distance,xz[:,1])];weight=np.sin(np.pi*samples/samples[-1]);centers=np.c_[xz[:,0]+acx+(h['apex_x_m']-acx)*weight,h['anchor_y_m']+(h['apex_y_m']-h['anchor_y_m'])*weight,xz[:,1]]
 s=samples/samples[-1];tangent=np.gradient(centers,axis=0);tangent/=np.maximum(1e-10,np.linalg.norm(tangent,axis=1))[:,None];cross=np.c_[tangent[:,2],np.zeros(len(tangent)),-tangent[:,0]];cross/=np.maximum(1e-10,np.linalg.norm(cross,axis=1))[:,None]
 if h.get('twist_profile_s_deg'):
  profile=np.array(h['twist_profile_s_deg']);theta=np.radians(np.interp(s,profile[:,0],profile[:,1]));binormal=np.cross(tangent,cross);cross=cross*np.cos(theta)[:,None]+binormal*np.sin(theta)[:,None]
 across=np.linspace(-w/2,w/2,5);xyz=centers[:,None,:]+cross[:,None,:]*across[None,:,None]
 xyz[0,:,0]=acx-a+across;xyz[-1,:,0]=acx+a-across;xyz[[0,-1],:,1]=h['anchor_y_m'];xyz[[0,-1],:,2]=H
 uv=np.stack(np.meshgrid(np.linspace(0,1,5),s),-1);return xyz,uv,centers

def bagmesh(o):
 b=Builder();W,H,D=o['body_width_m'],o['body_height_m'],o['body_base_depth_m'];shift=o['front_panel_top_shift_m'];gap=o['body_top_gap_m'];shear=o.get('body_top_shift_x_m',0.)
 anchors=[]
 for h in o['handles']:
  for sign in [-1,1]:anchors.extend(h.get('anchor_center_x_m',shear)-shear+sign*h['anchor_span_m']/2+np.linspace(-h['strap_width_m']/2,h['strap_width_m']/2,5))
 xset=[x for x in np.linspace(-W/2,W/2,max(5,int(W/.006)+1)) if min(abs(x-np.array(anchors)))>.0015]
 xset.extend(anchors)
 xs=np.array(sorted(set(np.round(xset,8))));zs=np.linspace(0,H,max(5,int(H/.006)+1))
 xx,zz=np.meshgrid(xs,zs);front=-D/2+shift*zz/H;back=D/2+(-D+shift+gap)*zz/H
 uv=np.stack([xx/W+.5,zz/H],-1);xx=xx+shear*zz/H
 for group,yy in [('front',front),('back',back)]:b.grid(np.stack([xx,yy,zz],-1),uv,group,flip=group=='back')
 # Folded gussets: continuous seams, empty interior and no lid.
 ts=np.linspace(0,1,max(5,int(D/.006)+1));ts=np.unique(np.r_[ts,.5]);sidey=(-D/2+shift*zs/H)[:,None]*(1-ts)+(D/2+(-D+shift+gap)*zs/H)[:,None]*ts
 for sign in [-1,1]:
  sidez=np.broadcast_to(zs[:,None],sidey.shape);indent=np.minimum(.018,W*.12)*np.sin(np.pi*sidez/(2*H))*(1-abs(2*ts-1))
  sidex=sign*(W/2-indent)+shear*sidez/H;tex=np.stack(np.meshgrid(ts,zs/H),-1);b.grid(np.stack([sidex,sidey,sidez],-1),tex,'side',flip=sign==-1)
 # Bottom grid has the same side subdivision as both gussets.
 bx,by=np.meshgrid(xs,-D/2+D*ts);b.grid(np.stack([bx,by,np.zeros_like(bx)],-1),np.stack(np.meshgrid(xs/W+.5,ts),-1),'bottom',flip=True)
 ribbons=[]
 for h in o['handles']:
  xyz,uv,centers=ribbon(o,h);b.grid(xyz,uv,'handle');ribbons.append((xyz,centers))
 p=np.array(b.p,np.float32);faces=np.array(b.f,np.int32)
 # Verify connectivity and expected non-manifold-free open boundaries before authoring cloth.
 edges=collections.Counter(tuple(sorted((int(a),int(c)))) for tri in faces for a,c in zip(tri,np.roll(tri,-1)))
 adj=[set() for _ in p]
 for a,c in edges:adj[a].add(c);adj[c].add(a)
 seen=set();components=0
 for i in range(len(p)):
  if i in seen:continue
  components+=1;todo=[i];seen.add(i)
  while todo:
   for j in adj[todo.pop()]:
    if j not in seen:seen.add(j);todo.append(j)
 return b,ribbons,dict(vertices=len(p),triangles=len(faces),connected_components=components,nonmanifold_edges=sum(n>2 for n in edges.values()),boundary_edges=sum(n==1 for n in edges.values()))

def write_mesh(stage,path,b):
 m=UsdGeom.Mesh.Define(stage,path);p=np.array(b.p,np.float32);m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p));m.CreateFaceVertexCountsAttr([3]*len(b.f));m.CreateFaceVertexIndicesAttr(np.array(b.f).ravel().tolist());m.CreateSubdivisionSchemeAttr('none');m.CreateDoubleSidedAttr(True)
 m.CreateExtentAttr([Gf.Vec3f(*p.min(0).tolist()),Gf.Vec3f(*p.max(0).tolist())]);UsdGeom.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex').Set(Vt.Vec2fArray.FromNumpy(np.array(b.uv,np.float32)));return m

def prism(stage,path,quad,thickness=.0015):
 q=np.array(quad,float);normal=np.cross(q[1]-q[0],q[2]-q[0]);normal/=np.linalg.norm(normal);p=np.vstack([q-normal*thickness/2,q+normal*thickness/2]);m=UsdGeom.Mesh.Define(stage,path);m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)));m.CreateFaceVertexCountsAttr([4]*6);m.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7]);m.CreateVisibilityAttr('invisible');UsdPhysics.CollisionAPI.Apply(m.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull');api=PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim());api.CreateContactOffsetAttr(.001);api.CreateRestOffsetAttr(0.)

def setupstage(path):
 stage=Usd.Stage.CreateNew(str(path));UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.SetStageMetersPerUnit(stage,1.);UsdPhysics.SetStageKilogramsPerUnit(stage,1.);return stage

def make_asset(out,o,b,ribbons,mode):
 stage=setupstage(out/'assets'/f'{o["id"]}_{mode}.usda');root=UsdGeom.Xform.Define(stage,'/Bag');stage.SetDefaultPrim(root.GetPrim());root.GetPrim().SetCustomDataByKey('sim2real:status','Geometry estimate; empty bag; physics parameters UNIDENTIFIED');root.GetPrim().SetCustomDataByKey('sim2real:id',o['id'])
 looks=UsdGeom.Xform.Define(stage,'/Bag/Looks');base=material(stage,'/Bag/Looks/Base',tuple(o['base_color_srgb']),roughness=.88);front=material(stage,'/Bag/Looks/PhotoFront',texture=f'../textures/{o["id"]}_front.png',roughness=.88)
 m=write_mesh(stage,'/Bag/Surface',b);UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(base)
 for group in ['front','back','side','bottom','handle']:
  subset=UsdGeom.Subset.CreateGeomSubset(m,'Material_'+group,'face',[i for i,g in enumerate(b.groups) if g==group],'materialBind','partition');UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(front if group=='front' else base)
 if mode=='rigid':
  UsdPhysics.RigidBodyAPI.Apply(root.GetPrim());UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(.08);rb=PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim());rb.CreateSolverPositionIterationCountAttr(24);rb.CreateSolverVelocityIterationCountAttr(8);rb.CreateEnableCCDAttr(True)
  pm=UsdShade.Material.Define(stage,'/Bag/Looks/ContactPlaceholder');api=UsdPhysics.MaterialAPI.Apply(pm.GetPrim());api.CreateStaticFrictionAttr(.8);api.CreateDynamicFrictionAttr(.6);api.CreateRestitutionAttr(0.);UsdShade.MaterialBindingAPI.Apply(root.GetPrim()).Bind(pm,materialPurpose='physics')
  W,H,D=o['body_width_m'],o['body_height_m'],o['body_base_depth_m'];s=o['front_panel_top_shift_m'];gap=o['body_top_gap_m'];shear=o.get('body_top_shift_x_m',0.)
  p0=np.array([[-W/2,-D/2,0],[W/2,-D/2,0],[W/2+shear,-D/2+s,H],[-W/2+shear,-D/2+s,H]])
  p1=np.array([[-W/2,D/2,0],[W/2,D/2,0],[W/2+shear,-D/2+s+gap,H],[-W/2+shear,-D/2+s+gap,H]])
  for name,q in [('Front',p0),('Back',p1),('Bottom',[p0[0],p0[1],p1[1],p1[0]])]:prism(stage,'/Bag/Colliders/'+name,q)
  for side in [0,1]:
   for part in [0,1]:
    a=p0[[side,3-side]];c=p1[[side,3-side]];mid=(a+c)/2;mid[1,0]+=(-1 if side==1 else 1)*min(.018,W*.12)
    prism(stage,f'/Bag/Colliders/Gusset{side}_{part}',[a[0],mid[0],mid[1],a[1]] if part==0 else [mid[0],c[0],c[1],mid[1]])
  for hi,(xyz,_) in enumerate(ribbons):
   for j in range(len(xyz)-1):prism(stage,f'/Bag/Colliders/Handle{hi}/Segment{j:03d}',[xyz[j,0],xyz[j,-1],xyz[j+1,-1],xyz[j+1,0]],.001)
 else:
  # Native PhysX PBD cloth for the installed Isaac 5.1 / PhysX 107.3 runtime.
  system=PhysxSchema.PhysxParticleSystem.Define(stage,'/Bag/ParticleSystem');system.CreateContactOffsetAttr(.003);system.CreateRestOffsetAttr(.0015);system.CreateParticleContactOffsetAttr(.003);system.CreateSolidRestOffsetAttr(.0015);system.CreateSolverPositionIterationCountAttr(32);system.CreateEnableCCDAttr(True);system.CreateMaxVelocityAttr(2.)
  cloth=PhysxSchema.PhysxParticleClothAPI.Apply(m.GetPrim());auto=PhysxSchema.PhysxAutoParticleClothAPI.Apply(m.GetPrim());part=PhysxSchema.PhysxParticleAPI(m.GetPrim());part.CreateParticleSystemRel().SetTargets([system.GetPath()]);part.CreateSelfCollisionAttr(True);cloth.CreateSelfCollisionFilterAttr(True)
  for attr,val in [('SpringStretchStiffness',10000.),('SpringBendStiffness',200.),('SpringShearStiffness',100.),('SpringDamping',.2)]:getattr(auto,'Create'+attr+'Attr')().Set(val)
  UsdPhysics.MassAPI.Apply(m.GetPrim()).CreateMassAttr(.08)
  pm=UsdShade.Material.Define(stage,'/Bag/Looks/ClothContactPlaceholder');PhysxSchema.PhysxPBDMaterialAPI.Apply(pm.GetPrim()).CreateFrictionAttr(.6);UsdShade.MaterialBindingAPI.Apply(system.GetPrim()).Bind(pm,materialPurpose='physics')
  root.GetPrim().SetCustomDataByKey('sim2real:physics','EXPERIMENTAL PBD cloth; stiffness/mass/contact thickness placeholders; legacy API in installed 5.1')
 # Non-rendering grasp frame metadata; no hidden attachment to the bag or robot.
 for h in o['handles']:
  target=UsdGeom.Xform.Define(stage,'/Bag/GraspFrames/'+h['name']);target.AddTranslateOp().Set(Gf.Vec3d(*h['grasp_center_local_m']));target.GetPrim().SetCustomDataByKey('grasp:category','takeout_bag');target.GetPrim().SetCustomDataByKey('grasp:part','handle_material');target.GetPrim().SetCustomDataByKey('grasp:closing_axis','local Y, normal to handle ribbon near apex')
 stage.GetRootLayer().Save()

def make_scene(out,data,mode):
 stage=setupstage(out/f'scene_{mode}.usda');world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
 for o in data['objects']:
  prim=stage.DefinePrim('/World/'+o['id'],'Xform');prim.GetReferences().AddReference(f'assets/{o["id"]}_{mode}.usda');transform(prim,o['T_table_object'])
  if mode=='cloth':PhysxSchema.PhysxParticleSystem(stage.GetPrimAtPath('/World/'+o['id']+'/ParticleSystem')).CreateSimulationOwnerRel().SetTargets(['/World/PhysicsScene'])
 table=UsdGeom.Cube.Define(stage,'/World/TableSupportPatch');table.CreateSizeAttr(1.);table.AddTranslateOp().Set(Gf.Vec3d(.17,.29,-.015));table.AddScaleOp().Set(Gf.Vec3d(.85,1.05,.030));table.CreateDisplayColorAttr([(.54,.38,.22)]);UsdPhysics.CollisionAPI.Apply(table.GetPrim());table.GetPrim().SetCustomDataByKey('sim2real:status','Only table plane measured; patch footprint/thickness are construction aids')
 dome=UsdLux.DomeLight.Define(stage,'/World/Light');dome.CreateIntensityAttr(750.);physics=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');physics.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));physics.CreateGravityMagnitudeAttr(9.81);phys=PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim());phys.CreateTimeStepsPerSecondAttr(120);phys.CreateEnableCCDAttr(True);phys.CreateEnableGPUDynamicsAttr(mode=='cloth');phys.CreateBroadphaseTypeAttr('GPU' if mode=='cloth' else 'MBP')
 cam=UsdGeom.Camera.Define(stage,'/World/MeasuredCamera');pose=np.array(data['T_table_camera']);pose[:3,:3]=pose[:3,:3]@np.diag([1,-1,-1]);transform(cam.GetPrim(),pose);K=np.array(data['camera_matrix']);f=10.;cam.CreateFocalLengthAttr(f);cam.CreateHorizontalApertureAttr(f*848/K[0,0]);cam.CreateVerticalApertureAttr(f*530/K[1,1]);cam.CreateHorizontalApertureOffsetAttr(f*(424-K[0,2])/K[0,0]);cam.CreateVerticalApertureOffsetAttr(f*(K[1,2]-265)/K[1,1]);cam.CreateClippingRangeAttr(Gf.Vec2f(.02,20));cam.CreateFStopAttr(0.)
 stage.GetRootLayer().customLayerData={'cameraSettings':{'boundCamera':'/World/MeasuredCamera'},'sim2real_status':'geometry estimate; see scene_parameters.json'};stage.GetRootLayer().Save()

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root.resolve();out=root/'isaac_assets';(out/'assets').mkdir(parents=True,exist_ok=True);data=json.loads((root/'bag_parameters.json').read_text());audit=[]
 for o in data['objects']:
  b,ribbons,topology=bagmesh(o);assert topology['connected_components']==1,(o['id'],topology)
  assert topology['nonmanifold_edges']==0,(o['id'],topology)
  for mode in ['rigid','cloth']:make_asset(out,o,b,ribbons,mode)
  o['rigid_asset']=f'assets/{o["id"]}_rigid.usda';o['cloth_asset']=f'assets/{o["id"]}_cloth.usda';o['mesh_topology']=topology
  # Save vertices/indices for independent opening and connectivity checks.
  np.savez_compressed(out/'assets'/f'{o["id"]}_mesh.npz',points=np.array(b.p),triangles=np.array(b.f),groups=np.array(b.groups));audit.append(dict(id=o['id'],**topology))
 for mode in ['rigid','cloth']:make_scene(out,data,mode)
 (out/'scene_parameters.json').write_text(json.dumps(data,ensure_ascii=False,indent=2));(out/'topology_validation.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
