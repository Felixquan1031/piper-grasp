"""Calibrated GPU model and trajectory handoff, using CPU-only test doubles."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'examples/piper_samples')]
import bottle_pick as pick
import bottle_controller as controller
import curobo_bridge as bridge
from curobo_model import make_robot_description,urdf_origin
from eye_in_hand_toolkit.joint_model import model_pose


def test_generated_urdf_matches_calibrated_sdk_for_varied_joint_states(tmp_path):
    spec=make_robot_description(pick.guard.CAL,pick.load_config(pick.CONFIG),tmp_path)
    joints=[row for row in ET.parse(spec['urdf']).getroot().findall('joint') if row.get('type')=='revolute']
    q=np.random.default_rng(1).uniform([-100,5,-150,-60,-65,-100],[100,140,-5,60,65,100],(32,6))
    for pose,expected in zip(q,model_pose(q,pick.guard.CAL['robot_model'])):
        t=np.eye(4)
        for joint,angle in zip(joints,pose):
            motion=np.eye(4);motion[:3,:3]=Rotation.from_euler('z',angle,degrees=True).as_matrix()
            t=t@urdf_origin(joint)@motion
        np.testing.assert_allclose(t,expected,atol=1e-10)
    assert spec['self_collision_ignore']['wrist_camera']==list(spec['meshes'])


def test_collision_mesh_frames_follow_the_existing_scene(tmp_path):
    spec=make_robot_description(pick.guard.CAL,pick.load_config(pick.CONFIG),tmp_path)
    joints=ET.parse(spec['urdf']).getroot().findall('joint')
    scene=pick.Scene(pick.guard.CAL,[10.,10.,.01],gripper_offset_m=[0.,.0027,0.])
    for q in np.random.default_rng(0).uniform([-100,5,-150,-60,-65,-100],[100,140,-5,60,65,100],(32,6)):
        frames={'base_link':np.eye(4)}
        for joint in joints:
            motion=np.eye(4)
            if joint.get('type')=='revolute':
                index=int(joint.get('name')[5:])-1
                motion[:3,:3]=Rotation.from_euler('z',q[index],degrees=True).as_matrix()
            frames[joint.find('child').get('link')]=frames[joint.find('parent').get('link')]@urdf_origin(joint)@motion
        expected=scene.transforms(q)
        for name,mesh in spec['meshes'].items():
            actual=frames[name]@np.asarray(mesh['transform'])
            # The official URDF has sub-mm geometric differences from SDK DH.
            assert np.linalg.norm(actual[:3,3]-expected[name][:3,3])<.00025
            assert Rotation.from_matrix(actual[:3,:3]@expected[name][:3,:3].T).magnitude()<np.radians(.02)


def test_failed_selected_pregrasp_keeps_other_goals_in_the_batch(monkeypatch,tmp_path):
    batches=[]
    candidates=[{'T_base_flange':np.eye(4),'proposal':{'score':score,'model_index':i}}
                for i,score in enumerate((.9,.8))]
    class Client:
        def __init__(self,*args):pass
        def close(self):pass
        def filter(self,q,g,c,rows,*args):
            (tmp_path/'curobo').mkdir(exist_ok=True)
            return {'candidates':[{'index':i,'grasp_reachable':True,'pregrasp_reachable':True,
                    'pregrasp_deg':[0.]*6,'grasp_deg':[1.]*6} for i in range(len(rows))],
                    'initialization_seconds':0.,'gpu_filter_seconds':.01}
        def plan(self,q,g,c,rows,*args):
            (tmp_path/'curobo').mkdir(exist_ok=True)
            batches.append([row['proposal']['model_index'] for row in rows])
            if len(batches)==1:return {'success':False,'goal_index':0}
            return {'success':True,'goal_index':0,'pregrasp_trajectory_deg':[[0.]*6,[1.]*6],
                    'grasp_trajectory_deg':[[1.]*6,[2.]*6]}
    monkeypatch.setattr(bridge,'CuroboClient',Client)
    monkeypatch.setattr(pick,'robot_collision',lambda *a,**kw:None)
    def plan(*args,**kwargs):
        selected=kwargs['candidate_provider']({},None)[0]
        assert selected['proposal']['model_index']==1
        assert selected['gpu_solution']['grasp_deg']==[2.]*6
        return {}
    monkeypatch.setattr(pick,'plan_pick',plan)
    result=bridge.plan_pick_gpu(np.zeros(6),{},pick.load_config(pick.CONFIG),candidates,tmp_path)
    assert batches==[[0,1],[1]]
    assert result['motion_planner']['backend']=='curobo'


def test_topk_is_applied_after_reachability_and_existing_endpoint_checks(monkeypatch,tmp_path):
    candidates=[{'T_base_flange':np.eye(4),'proposal':{'score':1.-i/10,'model_index':i}}
                for i in range(4)]
    received=[]
    class Client:
        def __init__(self,*args):pass
        def close(self):pass
        def filter(self,q,g,c,rows,*args):
            (tmp_path/'curobo').mkdir(exist_ok=True)
            assert len(rows)==4  # High scores cannot consume the top-K first.
            return {'candidates':[{'index':i,'grasp_reachable':i!=0,'pregrasp_reachable':i!=1,
                    'pregrasp_deg':[float(i)]*6,'grasp_deg':[float(i)]*6} for i in range(4)],
                    'initialization_seconds':0.,'gpu_filter_seconds':.01}
        def plan(self,q,g,c,rows,*args):
            received.extend(row['proposal']['model_index'] for row in rows)
            return {'success':True,'goal_index':0,'pregrasp_trajectory_deg':[[0.]*6,[1.]*6],
                    'grasp_trajectory_deg':[[1.]*6,[2.]*6]}
    def collision(poses,*args,**kwargs):
        if poses[0][0]==2.:raise RuntimeError('fixture exact-mesh collision')
    monkeypatch.setattr(bridge,'CuroboClient',Client)
    monkeypatch.setattr(pick,'robot_collision',collision)
    monkeypatch.setattr(pick,'plan_pick',lambda *a,**kw:{})
    result=bridge.plan_pick_gpu(np.zeros(6),{},pick.load_config(pick.CONFIG),candidates,tmp_path,topk=1)
    assert received==[3]
    selection=result['motion_planner']['candidate_selection']
    assert selection['gpu_reachable_candidates']==2
    assert selection['endpoint_feasible_candidates']==1
    assert 'exact-mesh' in selection['endpoint_rejections'][0]['reason']


def test_failed_goalset_retries_individually_reachable_candidates(monkeypatch,tmp_path):
    batches=[]
    class Client:
        def __init__(self,*args):pass
        def close(self):pass
        def filter(self,q,g,c,rows,*args):
            (tmp_path/'curobo').mkdir(exist_ok=True)
            return {'candidates':[{'index':i,'grasp_reachable':True,'pregrasp_reachable':True,
                    'pregrasp_deg':[0.]*6,'grasp_deg':[1.]*6} for i in range(len(rows))],
                    'initialization_seconds':0.,'gpu_filter_seconds':.01}
        def plan(self,q,g,c,rows,*args):
            indices=[row['proposal']['model_index'] for row in rows];batches.append(indices)
            if indices in ([0,1],[0]):return {'success':False,'failure_stage':'grasp_ik'}
            return {'success':True,'goal_index':0,'pregrasp_trajectory_deg':[[0.]*6,[1.]*6],
                    'grasp_trajectory_deg':[[1.]*6,[2.]*6]}
    monkeypatch.setattr(bridge,'CuroboClient',Client)
    monkeypatch.setattr(pick,'robot_collision',lambda *a,**kw:None)
    monkeypatch.setattr(pick,'plan_pick',lambda *a,**kw:{})
    rows=[{'T_base_flange':np.eye(4),'proposal':{'score':.9-i/10,'model_index':i}} for i in range(2)]
    bridge.plan_pick_gpu(np.zeros(6),{},pick.load_config(pick.CONFIG),rows,tmp_path)
    assert batches==[[0,1],[0],[1]]


def test_unreachable_candidates_report_ik_failure_without_claiming_cpu_rejection(monkeypatch,tmp_path):
    class Client:
        def __init__(self,*args):pass
        def close(self):pass
        def filter(self,*args):
            (tmp_path/'curobo').mkdir(exist_ok=True)
            return {'candidates':[{'index':0,'grasp_reachable':False,'pregrasp_reachable':False}],
                    'initialization_seconds':0.,'gpu_filter_seconds':.01}
        def plan(self,*args):raise AssertionError('No trajectory planning for unreachable goals')
    monkeypatch.setattr(bridge,'CuroboClient',Client)
    rows=[{'T_base_flange':np.eye(4),'proposal':{'score':.9}}]
    with pytest.raises(pick.PlanningFailure,match='逆解') as error:
        bridge.plan_pick_gpu(np.zeros(6),{},pick.load_config(pick.CONFIG),rows,tmp_path)
    assert error.value.planning_report['rejections']==[]
    assert error.value.planning_report['batches']==[]


def test_selected_gpu_solution_skips_serial_pregrasp_and_grasp_ik(monkeypatch):
    from test_bottle_planning_budget import planning_fixture
    clock,g,c=planning_fixture(monkeypatch)
    q=np.array([0.,30.,-60.,0.,-50.,0.])
    route={'profile':'curobo','waypoints':[
        {'name':name,'joint_deg':q.tolist(),'trajectory_deg':[q.tolist(),q.tolist()]}
        for name in ('pregrasp','grasp')]}
    candidate={'T_base_flange':np.eye(4),'pitch_deg':55.,'yaw_deg':0.,
               'gpu_solution':{'pregrasp_deg':q,'grasp_deg':q,'approach_route':route}}
    monkeypatch.setattr(pick,'bottle_approach_scene',lambda *args:object())
    monkeypatch.setattr(pick,'finger_table_clearance',lambda *args:.1)
    result=pick.plan_pick(q,{**g,'table':{}},c,candidate_provider=lambda *args,**kwargs:[candidate])
    assert clock.ik_calls==1  # The retained, original lift IK only.
    assert result['approach_route']['profile']=='curobo'
    assert result['approach_route']['waypoints'][0]['trajectory_deg']==[q.tolist(),q.tolist()]


def test_gpu_curve_is_transmitted_without_straight_line_substitution(monkeypatch,tmp_path):
    from test_bottle_end_only_motion import virtual_arm
    arm,clock=virtual_arm(monkeypatch,tmp_path,frozen=True)
    start=clock.q.copy();middle=start+[0.,15.,0.,0.,0.,0.];end=start+[10.,0.,0.,0.,0.,0.]
    controller.stream_bottle_fixed_time(arm,end,trajectory=[start,middle,end])
    commands=np.asarray([point for _,point in clock.commands])
    assert commands[:,1].max()>24.9  # A straight line would keep J2 at 10 degrees.
    np.testing.assert_allclose(commands[-1],end)
    rows=[json.loads(line) for line in (tmp_path/'joint_stream.jsonl').read_text().splitlines()]
    assert all(not row['intermediate_geometry_checks'] and not row['intermediate_tracking_guard'] for row in rows)
    assert all(row['command_period_s']==.04 for row in rows)
    assert arm.active_segment is None and not arm.endpoint_motion_active


def test_resampling_checks_the_entire_curve_without_cutting_corners():
    points=np.array([[0.]*6,[0.,2.,0.,0.,0.,0.],[2.,0.,0.,0.,0.,0.]])
    dense=bridge.dense_joint_path(points)
    assert np.max(abs(np.diff(dense,axis=0)))<=.5
    assert any(np.array_equal(row,points[1]) for row in dense)


def test_selected_gpu_curve_keeps_existing_table_clearance(monkeypatch):
    from test_bottle_planning_budget import planning_fixture
    _,g,c=planning_fixture(monkeypatch)
    q=np.array([0.,30.,-60.,0.,-50.,0.])
    middle=q.copy();middle[0]=5.
    route={'profile':'curobo','waypoints':[{'name':'grasp','joint_deg':q.tolist(),
        'trajectory_deg':[q.tolist(),middle.tolist(),q.tolist()]}]}
    row={'T_base_flange':np.eye(4),'pitch_deg':55.,'yaw_deg':0.,
         'gpu_solution':{'pregrasp_deg':q,'grasp_deg':q,'approach_route':route}}
    monkeypatch.setattr(pick,'bottle_approach_scene',lambda *args:object())
    monkeypatch.setattr(pick,'finger_table_clearance',lambda scene,pose,table:.019 if pose[0]>4 else .1)
    with pytest.raises(pick.PlanningFailure) as error:
        pick.plan_pick(q,{**g,'table':{}},c,candidate_provider=lambda *args,**kwargs:[row])
    assert '现有 20 mm' in error.value.planning_report['rejected_candidates'][0]['reason']
