"""Offline-only IK and collision checks for the observed can. No CAN imports."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache

import fcl
import numpy as np
import gemini305g_geometry as housing
import trimesh
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from eye_in_hand_toolkit.joint_model import model_pose
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG

URDF_DIR = Path.home() / 'piper_ros_ws/src/piper_ros/src/piper_description'
SRDF = URDF_DIR.parent / 'piper_moveit/piper_with_gripper_moveit/config/piper.srdf'


def asset_signature():
    paths=[URDF_DIR/'urdf/piper_description.urdf',SRDF,*sorted((URDF_DIR/'meshes').glob('*.STL')),*sorted((URDF_DIR/'meshes').glob('*.stl'))]
    return tuple((str(p),p.stat().st_mtime_ns,p.stat().st_size) for p in paths)


@lru_cache(maxsize=2)
def load_robot_assets(signature):
    """Immutable mesh geometry only; poses and collision objects remain local."""
    tree=ET.parse(URDF_DIR/'urdf/piper_description.urdf').getroot()
    ignore=frozenset(frozenset([j.get('link1'),j.get('link2')]) for j in ET.parse(SRDF).getroot().findall('disable_collisions'))
    meshes,vertices={},{}
    for link in tree.findall('link'):
        spec=link.find('collision/geometry/mesh')
        if spec is None:continue
        mesh=trimesh.load(URDF_DIR/'meshes'/Path(spec.get('filename')).name,force='mesh',process=False)
        model=fcl.BVHModel();model.beginModel(len(mesh.vertices),len(mesh.faces))
        model.addSubModel(np.asarray(mesh.vertices,dtype=float),np.asarray(mesh.faces,dtype=np.int32));model.endModel()
        meshes[link.get('name')]=model
        vertices[link.get('name')]=np.asarray(mesh.vertices,dtype=float);vertices[link.get('name')].setflags(write=False)
    return tree,ignore,meshes,vertices


@lru_cache(maxsize=8)
def finger_sweep_models(signature,shifts):
    vertices=load_robot_assets(signature)[3];models={}
    for name,low,high in shifts:
        hull=trimesh.convex.convex_hull(np.vstack([vertices[name]+low,vertices[name]+high]))
        faces=np.column_stack([np.full(len(hull.faces),3),hull.faces]).reshape(-1)
        models[name]=fcl.Convex(hull.vertices,len(hull.faces),faces)
    return models


class Scene:
    def __init__(self, calibration, cylinder, opening=.070, can_center_z=.075, can_axis=None,
                 gripper_offset_m=None, can_height=.160, table_geometry=None,
                 check_can=True,can_radius_margin=.004,obstacles=(),attached_geometry=None,
                 neighbor_opening_sweep_m=None,camera_target_check_enabled=True):
        self.table_geometry = table_geometry
        self.camera_target_check_enabled = camera_target_check_enabled
        self.camera_obstacle_clearance_m = None
        self.cal = calibration
        self.opening = opening
        self.neighbor_opening_sweep_m=neighbor_opening_sweep_m
        self.neighbor_sweep_key=None;self.neighbor_sweep_objects={}
        self.gripper_offset_m = np.zeros(3) if gripper_offset_m is None else np.asarray(gripper_offset_m,dtype=float)
        self.tree,self.ignore,self.meshes,self.vertices=load_robot_assets(asset_signature())
        cx,cy,rad = cylinder
        # Observed top P95 152 mm; include 3 mm vertical and 4 mm radial margins.
        rotation = np.eye(3) if can_axis is None else Rotation.align_vectors([np.asarray(can_axis)/np.linalg.norm(can_axis)], [[0.,0.,1.]])[0].as_matrix()
        if not 0<=can_radius_margin<=.010:
            raise ValueError('物体径向碰撞余量必须在 0–10 mm')
        self.can=(fcl.CollisionObject(fcl.Cylinder(float(rad+can_radius_margin),float(can_height)),
                                     fcl.Transform(rotation,[cx,cy,can_center_z]))
                  if check_can else None)
        self.can_half_box=np.array([rad+can_radius_margin,rad+can_radius_margin,can_height/2])
        self.obstacles={}
        if obstacles:
            from bottle_obstacles import cylinder_pose
            for obstacle in obstacles:
                pose,height=cylinder_pose(obstacle)
                self.obstacles[obstacle['id']]=fcl.CollisionObject(
                    fcl.Cylinder(float(obstacle['radius_m'])+can_radius_margin,height+.004),
                    fcl.Transform(pose[:3,:3],pose[:3,3]))
        self.attached_can=None
        if attached_geometry is not None:
            self.attached_can=fcl.CollisionObject(fcl.Cylinder(
                float(attached_geometry['radius_m']),
                float(attached_geometry.get('collision_height_m',attached_geometry['height_m']))),
                fcl.Transform(rotation,[cx,cy,can_center_z]))
        self.table = fcl.CollisionObject(fcl.Halfspace(np.array([0.,0.,1.]),.015),fcl.Transform())
        # The hand-eye transform locates the left optical frame, not the housing.
        self.camera_dimensions_m = np.array(housing.SIZE_M)
        self.camera_center_camera_m = np.array(housing.CENTER_M)
        self.camera_radius = .065
        # Collision geometry is immutable. Reuse its lightweight FCL objects
        # and update only their transforms at each path sample; rebuilding all
        # robot meshes and the camera box hundreds of times dominated gbag
        # planning without changing any collision result.
        self.refresh_collision_objects()

    def refresh_collision_objects(self):
        self._path_bounds=None
        self.objects={name:fcl.CollisionObject(mesh,fcl.Transform())
                      for name,mesh in self.meshes.items()}
        self.camera_object=fcl.CollisionObject(
            fcl.Box(*self.camera_dimensions_m),fcl.Transform())

    def transforms(self,q):
        # Official URDF differs from SDK DH offset=0 by +2/-2 degrees at J2/J3.
        angles=np.array(q)+self.cal['robot_model']['joint_zero_offsets_deg']+np.array([0,-2,2,0,0,0])
        transforms={'base_link':np.eye(4)}
        for j in self.tree.findall('joint'):
            o=j.find('origin');t=np.eye(4)
            if o is not None:
                t[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
                t[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
            m=np.eye(4);name=j.get('name')
            if j.get('type')=='revolute':
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
                m[:3,:3]=Rotation.from_rotvec(axis*np.radians(angles[int(name[5:])-1])).as_matrix()
            elif j.get('type')=='prismatic':
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
                m[:3,3]=axis*self.opening/2*(1 if name=='joint7' else -1)
            transforms[j.find('child').get('link')]=transforms[j.find('parent').get('link')]@t@m
        offset=model_pose(q,self.cal['robot_model'])[:3,:3]@self.gripper_offset_m
        for name in ('link7','link8'):
            transforms[name][:3,3]+=offset
        return transforms

    def move_attached(self,center,axis):
        """A rigid attachment changes pose, never its dimensions or mesh."""
        rotation=Rotation.align_vectors([axis/np.linalg.norm(axis)],[[0.,0.,1.]])[0].as_matrix()
        transform=fcl.Transform(rotation,center)
        self.can.setTransform(transform)
        self.attached_can.setTransform(transform)

    def _separated(self,transforms):
        # The transformed local AABBs enclose the full collision meshes. A
        # separated axis proves clearance. Close or indeterminate pairs go
        # through the original mesh checks, including the 2 mm target margin.
        if self._path_bounds is None:
            local=[self.vertices[name] for name in self.objects]
            low=np.array([v.min(axis=0) for v in local])
            high=np.array([v.max(axis=0) for v in local])
            self._path_bounds=(high+low)*.5,(high-low)*.5
        middle,half=self._path_bounds
        poses=np.array([transforms[name] for name in self.objects])
        rotation=poses[:,:3,:3]
        centers=np.einsum('ijk,ik->ij',rotation,middle)+poses[:,:3,3]
        extent=np.einsum('ijk,ik->ij',np.abs(rotation),half)
        base_clear=centers[:,2]-extent[:,2]>.015001
        target_clear=np.zeros(len(centers),bool)
        if self.can is not None:
            size=np.abs(self.can.getRotation())@self.can_half_box
            gap=np.abs(centers-self.can.getTranslation())-extent-size
            target_clear=np.max(gap,axis=1)>.002001
        return base_clear,target_clear

    def check_path_pose(self,q,**kwargs):
        """For path gates which consume problems and camera clearance only."""
        return self.check(q,_path_only=True,**kwargs)

    def check(self,q,allowed_can_contacts=(),*,stop_on_first=False,kinematics=None,_path_only=False):
        """Check the full pose, or stop once a forbidden collision is proven.

        Early rejection reports one real collision and marks distance summaries
        incomplete. A passing pose still runs every original collision test.
        The default retains the complete diagnostics used by other callers.
        """
        camera_target_check=getattr(self,'camera_target_check_enabled',True)
        if (kinematics is not None and 'mesh_collision' in kinematics and self.table_geometry is None
                and (self.neighbor_opening_sweep_m is None or
                     kinematics['mesh_collision'].get('neighbor_opening_sweep_m')==list(self.neighbor_opening_sweep_m))):
            from gpu_collision_results import collision_result
            return collision_result(kinematics,allowed_can_contacts,stop_on_first=stop_on_first,
                                    camera_target_check_enabled=camera_target_check)
        def policy():
            return ({} if camera_target_check else {
                'camera_target_collision_check_enabled':False,
                'camera_obstacle_clearance_m':self.camera_obstacle_clearance_m})
        def rejected(problem,camera_clearance):
            return {'problems':[problem],'camera_can_clearance_m':float(camera_clearance),
                    'closest_arm_can_m':None,'closest_link':None,'checks_complete':False,**policy()}
        if stop_on_first:
            # Camera/bottle collisions reject many bottle candidates. Check
            # these before transforming every arm mesh or testing self pairs.
            camera_problems,dc=self._check_camera(q,stop_on_first=True,kinematics=kinematics)
            if camera_problems:return rejected(camera_problems[0],dc)
        t=(self.transforms(q) if kinematics is None else
           {name:np.asarray(pose,float) for name,pose in kinematics['transforms'].items()})
        sweep=self.neighbor_opening_sweep_m if self.obstacles else None
        if sweep is not None:
            key=(self.opening,*sweep)
            if key!=self.neighbor_sweep_key:
                anchor=self.transforms(np.zeros(6));opening=self.opening
                self.opening=float(sweep[0]);lower=self.transforms(np.zeros(6))
                self.opening=float(sweep[1]);upper=self.transforms(np.zeros(6));self.opening=opening
                shifts=tuple((name,tuple(anchor[name][:3,:3].T@(lower[name][:3,3]-anchor[name][:3,3])),
                                   tuple(anchor[name][:3,:3].T@(upper[name][:3,3]-anchor[name][:3,3])))
                             for name in ('link7','link8'))
                self.neighbor_sweep_objects={name:fcl.CollisionObject(model,fcl.Transform())
                    for name,model in finger_sweep_models(asset_signature(),shifts).items()}
                self.neighbor_sweep_key=key
            for name,obj in self.neighbor_sweep_objects.items():
                obj.setTransform(fcl.Transform(t[name][:3,:3],t[name][:3,3]))
        objects=self.objects
        for name,obj in objects.items():
            obj.setTransform(fcl.Transform(t[name][:3,:3],t[name][:3,3]))
        problems=[];min_can=(999,None)
        if _path_only:
            base_clear,target_clear=self._separated(t)
        for i,(name,obj) in enumerate(objects.items()):
            if name!='base_link' and not (_path_only and self.table_geometry is None
                                         and kinematics is None and base_clear[i]):
                if kinematics is not None and self.table_geometry is None:
                    table_hit=kinematics['minimum_z'][name]<.015
                else:
                    world_vertices=(self.vertices[name]@t[name][:3,:3].T+t[name][:3,3])
                    table_hit=(self.table_geometry.collides_vertices(
                                   world_vertices,collision_object=obj)
                               if self.table_geometry is not None
                               else np.min(world_vertices[:,2]) < .015)
                if table_hit:
                    if stop_on_first:return rejected('table:'+name,dc)
                    problems.append('table:'+name)
            if self.can is not None and not (_path_only and
                                             (name in allowed_can_contacts or target_clear[i])):
                dist=fcl.distance(obj,self.can)
                if name not in allowed_can_contacts:
                    if dist<min_can[0]:min_can=(dist,name)
                    if dist<.002:
                        if stop_on_first:return rejected('can:'+name,dc)
                        problems.append('can:'+name)
            # Contact exemptions apply only to the selected target cylinder.
            for obstacle_id,obstacle in self.obstacles.items():
                neighbour_object=self.neighbor_sweep_objects.get(name,obj) if sweep is not None else obj
                dist=fcl.distance(neighbour_object,obstacle)
                if dist<min_can[0]:min_can=(dist,name)
                if dist<.002:
                    problem='obstacle:'+obstacle_id+':'+name
                    if stop_on_first:return rejected(problem,dc)
                    problems.append(problem)
        if self.attached_can is not None:
            for obstacle_id,obstacle in self.obstacles.items():
                if fcl.distance(self.attached_can,obstacle)<.002:
                    problem='attached:obstacle:'+obstacle_id
                    if stop_on_first:return rejected(problem,dc)
                    problems.append(problem)
        names=list(objects)
        for i,a in enumerate(names):
            for b in names[i+1:]:
                if frozenset([a,b]) in self.ignore:continue
                if fcl.collide(objects[a],objects[b]):
                    if stop_on_first:return rejected('self:'+a+':'+b,dc)
                    problems.append('self:'+a+':'+b)
        if not stop_on_first:
            camera_problems,dc=self._check_camera(q,kinematics=kinematics)
            problems.extend(camera_problems)
        return {'problems':problems,'camera_can_clearance_m':float(dc),
                'closest_arm_can_m':None if _path_only else float(min_can[0]),
                'closest_link':None if _path_only else min_can[1],**policy()}

    def _check_camera(self,q,*,stop_on_first=False,kinematics=None):
        problems=[]
        self.camera_obstacle_clearance_m=None
        tc=(model_pose(q,self.cal['robot_model'])@np.array(self.cal['T_gripper_camera'])
            if kinematics is None else np.asarray(kinematics['camera'],float))
        camera_center=tc[:3,3]+tc[:3,:3]@self.camera_center_camera_m
        cam=self.camera_object
        cam.setTransform(fcl.Transform(tc[:3,:3],camera_center))
        dc=float('inf') if self.can is None else fcl.distance(cam,self.can)
        if getattr(self,'camera_target_check_enabled',True) and dc<.003:
            problems.append('camera:can')
            if stop_on_first:return problems,dc
        for obstacle_id,obstacle in self.obstacles.items():
            distance=fcl.distance(cam,obstacle);dc=min(dc,distance)
            self.camera_obstacle_clearance_m=(distance if self.camera_obstacle_clearance_m is None
                                              else min(self.camera_obstacle_clearance_m,distance))
            if distance<.003:
                problems.append('camera:obstacle:'+obstacle_id)
                if stop_on_first:return problems,dc
        if kinematics is not None and self.table_geometry is None:
            camera_table_hit=kinematics['camera_minimum_z']<.015
        else:
            half=self.camera_dimensions_m/2
            corners=np.array([[x,y,z] for x in (-half[0],half[0])
                              for y in (-half[1],half[1]) for z in (-half[2],half[2])])
            camera_vertices=corners@tc[:3,:3].T+camera_center
            camera_min_z=float(np.min(camera_vertices,axis=0)[2])
            camera_table_hit=(self.table_geometry.collides_vertices(
                                  camera_vertices,collision_object=cam)
                              if self.table_geometry is not None else camera_min_z < .015)
        if camera_table_hit:problems.append('camera:table')
        return problems,dc


def main():
    out=ROOT/'results/grasp_attempt_20260911'
    cal=yaml.safe_load((ROOT/'results/eye_in_hand.yaml').read_text())
    obs=json.loads((out/'baseline_geometry.json').read_text());q=np.array(obs['joint_deg'])
    cylinder=obs['cylinder_xyr_m'];scene=Scene(cal,cylinder)
    tcp=np.array([0.,0.,.135]) # Planning reference 10 mm behind the SDK nominal tip.
    g=model_pose(q,cal['robot_model']);start_p=g[:3,3]+g[:3,:3]@tcp
    start_pitch=np.arcsin(-g[2,2]);end_pitch=np.radians(25)
    active=np.array([0,1,2,4])
    fixed=q.copy() # Lock J4/J6 to prevent wrist roll and cable winding near a singularity.
    pre=np.array([cylinder[0]-.085,cylinder[1],.160]);contact=np.array([cylinder[0],cylinder[1],.145])
    low=np.array([a for a,b in LIMITS_MDEG])/1000;high=np.array([b for a,b in LIMITS_MDEG])/1000
    rows=[]
    for phase,start,end,count in [('preapproach',start_p,pre,32),('approach',pre,contact,20)]:
        for i in range(1,count+1):
            s=i/count;p=start+(end-start)*s
            desired_pitch=start_pitch+(end_pitch-start_pitch)*s if phase=='preapproach' else end_pitch
            def fun(v):
                full=fixed.copy();full[active]=v
                h=model_pose(full,cal['robot_model']);tip=h[:3,3]+h[:3,:3]@tcp
                return np.r_[(tip-p)*1000,(np.arcsin(-h[2,2])-desired_pitch)*100]
            fit=least_squares(fun,q[active],bounds=(low[active],high[active]),max_nfev=180,xtol=1e-10,gtol=1e-10,ftol=1e-10)
            if np.linalg.norm(fit.fun)> .05:
                raise RuntimeError(f'IK residual {np.linalg.norm(fit.fun)} at {phase} {i}')
            next_q=fixed.copy();next_q[active]=fit.x
            delta=next_q-q
            for f in np.linspace(0,1,max(2,int(np.ceil(max(abs(delta))/.5))+1))[1:]:
                w=q+f*delta;check=scene.check(w)
                rows.append({'phase':phase,'joint_deg':w.tolist(),'collision':check})
                if check['problems']:
                    report={'status':'collision_check_failed','rows':rows,'nominal_only':True,'camera_envelope_radius_m':scene.camera_radius,'tcp_reference_m':tcp.tolist(),'source_observation':obs}
                    (out/'approach_plan.json').write_text(json.dumps(report,indent=2))
                    print(json.dumps({'status':report['status'],'index':len(rows),'check':check,'q':w.tolist()},indent=2));return
            q=next_q
    report={'status':'offline_collision_checks_passed','rows':rows,'nominal_only':True,'not_motion_authorization':True,'tcp_reference_m':tcp.tolist(),'camera_envelope_radius_m':scene.camera_radius,'source_observation':obs}
    (out/'approach_plan.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'status':report['status'],'waypoints':len(rows),'final_q':q.tolist(),'minimum_camera_clearance_mm':min(x['collision']['camera_can_clearance_m'] for x in rows)*1000,'last':rows[-1]},indent=2))


if __name__=='__main__':main()
