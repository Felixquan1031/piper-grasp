"""CUDA handoff preserves the bottle's original path and contact decisions."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'examples/piper_samples')]
import bottle_pick as pick
import common
import curobo_bridge as bridge
from plan_bottle_approach import Scene


@pytest.mark.parametrize('profile',['endpoint','synchronized','staged'])
@pytest.mark.parametrize('dip',[False,True])
def test_gpu_lift_uses_batched_heights_and_retains_downward_path_rejection(monkeypatch,profile,dip):
    q=np.array([0.,20.,-60.,0.,-20.,0.]);target=q+[0.,-5.,0.,0.,0.,0.]
    g={'radius_m':.028,'height_m':.17,'table':{}}
    checked=[];batches=[]
    class Backend:
        mesh_collision=False
        def lift_ik(self,start,geometry,cancel):
            cancel()
            return {'lift_deg':target.tolist(),'T_flange_object':np.eye(4).tolist(),
                    'initial_support_clearance_m':.001,'ik_seconds':.01}
        def kinematics(self,path,geometry,opening,*,attached,cancel):
            cancel();path=np.asarray(path);batches.append(path.copy())
            progress=(q[1]-path[:,1])/5
            heights=.001+.04*progress
            if dip:heights[len(heights)//2]=-.004
            return {'attached_clearance_m':heights.tolist(),
                    'samples':[{'fixture_joint':pose.tolist()} for pose in path]}
    def collision(path,*args,**kwargs):
        assert kwargs['stop_on_first'] and kwargs['opening']==.056
        assert len(kwargs['kinematics'])==len(path)
        checked.extend(np.asarray(path))
    monkeypatch.setattr(pick,'robot_collision',collision)
    for name in ('solve_ik','model_pose','attached_bottle_table_clearance'):
        monkeypatch.setattr(pick,name,lambda *a:pytest.fail('CPU numerical geometry was called'))
    c={**pick.load_config(pick.CONFIG),'bottle_motion_profile':profile}
    if dip:
        with pytest.raises(RuntimeError,match='瓶底|单调'):
            pick.plan_guarded_lift(q,g,c,geometry_backend=Backend())
        assert checked==[]
    else:
        route=pick.plan_guarded_lift(q,g,c,geometry_backend=Backend())
        assert route['geometry_backend']=='cuda_float64'
        assert route['mesh_collision_backend']=='FCL'
        np.testing.assert_allclose(route['lift_deg'],target)
        assert batches and checked
        assert max(np.max(abs(np.diff(batch,axis=0))) for batch in batches)<=.25


def test_gpu_geometry_keeps_exact_mesh_contact_queries_and_avoids_cpu_fk(monkeypatch):
    fixture=json.loads((ROOT/'tests/fixtures/bottle_grasp_precheck_20261010.json').read_text())
    q=np.asarray(fixture['target_deg']);g=fixture['geometry'];opening=fixture['opening_m']
    bottom=np.asarray(g['bottom_center_m']);axis=np.asarray(g['axis'])
    height=g.get('collision_height_m',g['height_m']);center=bottom+axis*height/2
    scene=Scene(pick.guard.CAL,[*center[:2],g['radius_m']],opening=opening,
        can_center_z=center[2],can_axis=axis,can_height=height+.004,gripper_offset_m=[0.,.0027,0.])
    frames=scene.transforms(q);camera=pick.model_pose(q,pick.guard.CAL['robot_model'])@np.asarray(pick.guard.CAL['T_gripper_camera'])
    camera_center=camera[:3,3]+camera[:3,:3]@scene.camera_center_camera_m
    half=scene.camera_dimensions_m/2
    corners=np.array([[x,y,z] for x in (-half[0],half[0]) for y in (-half[1],half[1]) for z in (-half[2],half[2])])
    sample={'transforms':{name:pose.tolist() for name,pose in frames.items()},
        'minimum_z':{name:float((scene.vertices[name]@frames[name][:3,:3].T+frames[name][:3,3])[:,2].min())
                     for name in scene.objects},'camera':camera.tolist(),
        'camera_minimum_z':float((corners@camera[:3,:3].T+camera_center)[:,2].min())}
    for allowed in ((),('link7','link8')):
        expected=scene.check(q,allowed_can_contacts=allowed)
        monkeypatch.setattr(scene,'transforms',lambda *a:pytest.fail('CPU FK was called'))
        actual=scene.check(q,allowed_can_contacts=allowed,kinematics=sample)
        assert actual==expected
        monkeypatch.undo()


def test_attached_path_uses_gpu_object_pose_and_retains_bottom_plane_check(monkeypatch):
    class FakeScene:
        def __init__(self,*args,**kwargs):pass
        def check(self,q,allowed_can_contacts=(),**kwargs):
            assert allowed_can_contacts==('link7','link8')
            assert kwargs['kinematics'] is sample
            return {'problems':[]}
    monkeypatch.setattr(common,'Scene',FakeScene)
    g={'bottom_center_m':[.4,0.,0.],'axis':[0.,0.,1.],
       'radius_m':.025,'height_m':.17,'table':{'normal':[0.,0.,1.],'offset':0.}}
    object_pose=np.eye(4);object_pose[:3,3]=[.4,0.,.03]
    sample={'object':object_pose.tolist()}
    common.robot_collision([np.zeros(6)],g,attached=np.eye(4),kinematics=[sample])
    object_pose[2,3]=-.003;sample={'object':object_pose.tolist()}
    with pytest.raises(RuntimeError,match='瓶底穿过桌面'):
        common.robot_collision([np.zeros(6)],g,attached=np.eye(4),kinematics=[sample])


def test_geometry_requests_share_client_and_keep_planning_deadline(monkeypatch,tmp_path):
    clock=SimpleNamespace(now=10.);calls=[]
    monkeypatch.setattr(bridge.time,'monotonic',lambda:clock.now)
    client=bridge.CuroboClient(tmp_path)
    def send(request,cancel,deadline):
        cancel();calls.append((request,deadline))
        return {'pose_count':1,'geometry_seconds':.001,'samples':[{}],
                'ik_seconds':.002,'position_error_mm':.0001,'orientation_error_deg':.0001}
    monkeypatch.setattr(client,'send',send)
    backend=bridge.GpuGeometryBackend(client,{'calibration':'fixture'},{'lift_m':.04},timeout_s=120)
    backend.planning_deadline=12.
    backend.kinematics([np.zeros(6)],{},.07)
    backend.lift_ik(np.zeros(6),{})
    assert [call[0]['action'] for call in calls]==['geometry','lift_ik']
    assert all(deadline==12. for _,deadline in calls)
    assert backend.report()['pose_count']==1
    assert backend.report()['exact_mesh_contacts']=='FCL'


def test_cancelled_geometry_request_does_not_start_gpu_work(monkeypatch,tmp_path):
    client=bridge.CuroboClient(tmp_path)
    monkeypatch.setattr(client,'geometry',lambda *a:pytest.fail('GPU request started after cancellation'))
    backend=bridge.GpuGeometryBackend(client,{},{} )
    def cancel():raise pick.StopRequested('cancel fixture')
    with pytest.raises(pick.StopRequested):backend.kinematics([np.zeros(6)],{},.07,cancel=cancel)


@pytest.mark.parametrize('dip',[False,True])
def test_gpu_approach_uses_whole_curve_and_keeps_original_table_threshold(monkeypatch,dip):
    from test_bottle_planning_budget import planning_fixture
    clock,g,c=planning_fixture(monkeypatch)
    defaults=pick.load_config(pick.CONFIG)
    c.update(placement=defaults['placement'],bottle_transfer=defaults['bottle_transfer'])
    q=np.array([0.,30.,-60.,0.,-50.,0.]);middle=q.copy();middle[0]=5.
    route={'profile':'curobo','waypoints':[{'name':'grasp','joint_deg':q.tolist(),
        'trajectory_deg':[q.tolist(),middle.tolist(),q.tolist()]}]}
    row={'T_base_flange':np.eye(4),'pitch_deg':55.,'yaw_deg':0.,
         'gpu_solution':{'pregrasp_deg':q,'grasp_deg':q,'approach_route':route}}
    called=[]
    class Backend:
        mesh_collision=False
        def kinematics(self,path,geometry,opening,*,cancel):
            cancel();called.append(np.asarray(path))
            return {'samples':[{} for pose in path],
                    'finger_table_clearance_m':[.019 if dip and pose[0]>4 else .1 for pose in path]}
    backend=Backend()
    def lift(*args,**kwargs):
        assert kwargs['geometry_backend'] is backend
        return {'lift_deg':q.tolist(),'T_flange_object':np.eye(4).tolist()}
    monkeypatch.setattr(pick,'plan_guarded_lift',lift)
    monkeypatch.setattr(pick,'finger_table_clearance',lambda *a:pytest.fail('CPU path clearances were called'))
    if dip:
        with pytest.raises(pick.PlanningFailure) as error:
            pick.plan_pick(q,{**g,'table':{}},c,candidate_provider=lambda *a,**kw:[row],geometry_backend=backend)
        assert '现有 20 mm' in error.value.planning_report['rejected_candidates'][0]['reason']
    else:
        result=pick.plan_pick(q,{**g,'table':{}},c,candidate_provider=lambda *a,**kw:[row],geometry_backend=backend)
        assert result['approach_route']['minimum_finger_table_clearance_m']==.1
    assert clock.ik_calls==0
    assert len(called)==1 and any(np.array_equal(pose,middle) for pose in called[0])


def test_execution_recomputes_gpu_lift_from_actual_grasp_without_duplicate_cpu_ik(monkeypatch,tmp_path):
    actual=np.array([5.,30.,-60.,0.,-50.,0.]);backend=SimpleNamespace(mesh_collision=False);seen=[]
    arm=SimpleNamespace(run=tmp_path,gpu_geometry_backend=backend,cancel_check=lambda:None)
    monkeypatch.setattr(pick,'check_closure_geometry',lambda q,*a:seen.append(('closure',q.copy())) or [])
    def lift(q,g,c,cancel,*,geometry_backend):
        assert geometry_backend is backend
        seen.append(('lift',q.copy()))
        return {'lift_deg':actual.tolist()}
    def stop_before_close(*args):raise pick.StopRequested('fixture: no hardware command')
    monkeypatch.setattr(pick,'plan_guarded_lift',lift)
    monkeypatch.setattr(pick,'close_bottle_continuous',stop_before_close)
    for name in ('solve_ik','model_pose'):
        monkeypatch.setattr(pick,name,lambda *a:pytest.fail('duplicate CPU IK/FK was called'))
    with pytest.raises(pick.StopRequested):
        pick.execute_grasp(arm,{},actual,{},pick.load_config(pick.CONFIG),continuous=True)
    assert [name for name,_ in seen]==['closure','lift']
    assert all(np.array_equal(q,actual) for _,q in seen)
