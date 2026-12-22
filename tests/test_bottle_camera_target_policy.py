"""A task switch exempts the target camera pair, including CUDA and margins."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import bottle_pick as pick
import common
from gpu_collision_results import collision_result
from plan_bottle_approach import Scene
from test_gpu_collision_flow import sample
from test_bottle_planning_budget import search_fixture


def test_live_config_disables_target_camera_guard_and_demands_deeper_insertion():
    c=pick.load_config(pick.CONFIG)
    assert c['bottle_camera_clearance_check_enabled'] is False
    assert c['grasp_standoff_m']==0.
    assert c['minimum_pad_insertion_m']==.015


@pytest.mark.parametrize('value',[0,1,'false',None])
def test_camera_policy_requires_an_explicit_boolean(tmp_path,value):
    config=json.loads(pick.CONFIG.read_text())
    config['bottle_camera_clearance_check_enabled']=value
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='布尔值'):pick.load_config(path)


@pytest.mark.parametrize('early',[False,True])
def test_cuda_switch_ignores_camera_target_overlap_only(early):
    value=sample(camera=-1.)
    assert 'camera:can' in collision_result(value,('link7','link8'),stop_on_first=early)['problems']
    result=collision_result(value,('link7','link8'),stop_on_first=early,camera_target_check_enabled=False)
    assert result['problems']==[] and result['camera_can_clearance_m']==-1.
    assert result['camera_target_collision_check_enabled'] is False


@pytest.mark.parametrize('kind',['table','arm','self','neighbour'])
def test_cuda_switch_retains_other_collisions(kind):
    value=sample(camera=-1.)
    if kind=='table':value['camera_minimum_z']=.001
    if kind=='arm':value['mesh_collision']['can_distances']['link1']=.001
    if kind=='self':value['mesh_collision']['self_collisions']=[['link1','link3']]
    if kind=='neighbour':value['mesh_collision']['obstacles']=[{
        'id':'other','camera_can_clearance_m':.001,'can_distances':{},'attached_clearance_m':None}]
    result=collision_result(value,('link7','link8'),camera_target_check_enabled=False)
    expected={'table':'camera:table','arm':'can:link1','self':'self:link1:link3',
              'neighbour':'camera:obstacle:other'}[kind]
    assert result['problems']==[expected]


@pytest.mark.parametrize('enabled',[True,False])
def test_cpu_camera_model_obeys_target_pair_switch(enabled):
    scene=Scene(pick.guard.CAL,[0.,0.,.03],can_center_z=.3,can_height=.1,
        camera_target_check_enabled=enabled)
    camera=np.eye(4);camera[2,3]=.3
    problems,distance=scene._check_camera(np.zeros(6),kinematics={
        'camera':camera.tolist(),'camera_minimum_z':.2})
    assert ('camera:can' in problems) is enabled and distance<.003


def test_robot_path_uses_geometry_policy_for_cuda_samples():
    value=sample(camera=-1.,fingers=.01)
    with pytest.raises(RuntimeError,match='camera:can'):
        common.robot_collision([np.zeros(6)],{},kinematics=[value])
    common.robot_collision([np.zeros(6)],{'camera_target_collision_check_enabled':False},
        kinematics=[value])


def test_disabled_target_margin_is_not_used_to_reject_a_complete_plan(monkeypatch):
    clock,q,g,c=search_fixture(monkeypatch,[50.])
    c['bottle_camera_clearance_check_enabled']=False
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *args:[{
        'camera_can_clearance_m':-1.,'camera_obstacle_clearance_m':None}])
    plan=pick.plan_pick(q,g,c)
    assert plan['candidate_index']==1
    assert plan['camera_target_collision_check_enabled'] is False
    assert plan['camera_clearance_m']==-1.


def test_neighbour_stopping_margin_remains_when_target_guard_is_disabled(monkeypatch):
    _,q,g,c=search_fixture(monkeypatch,[50.])
    c['bottle_camera_clearance_check_enabled']=False
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *args:[{
        'camera_can_clearance_m':-1.,'camera_obstacle_clearance_m':.0074}])
    with pytest.raises(pick.PlanningFailure) as caught:pick.plan_pick(q,g,c)
    assert '邻近障碍物' in caught.value.planning_report['rejected_candidates'][0]['reason']


def test_this_recorded_slip_pose_no_longer_meets_insertion_requirement():
    run=ROOT/'results/user_samples/20261103_183553_bottle'
    if not (run/'geometry.json').exists():pytest.skip('recorded failure unavailable')
    g=json.loads((run/'geometry.json').read_text())
    q=json.loads((run/'grasp_motion.json').read_text())['actual_deg']
    with pytest.raises(RuntimeError,match='拒绝浅抓'):
        pick.predict_two_pad_contact_opening(np.asarray(q),g,pick.load_config(pick.CONFIG))
