"""GPU mesh selection keeps the existing contact policy and explicit rollback."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src'),str(ROOT/'examples/piper_samples')]
import bottle_pick as pick
import common
from gpu_collision_results import collision_result


def sample(*,camera=.01,fingers=-1.,arm=.02,self_collision=False):
    return {'minimum_z':{'base_link':0.,'link1':.1,'link7':.1,'link8':.1},
        'camera_minimum_z':.1,'mesh_collision':{
            'camera_can_clearance_m':camera,
            'can_distances':{'base_link':.5,'link1':arm,'link7':fingers,'link8':fingers},
            'self_collisions':[['base_link','link7']] if self_collision else []}}


def test_intended_finger_contact_does_not_ignore_camera_arm_or_self_contacts():
    assert collision_result(sample())['problems']==['can:link7','can:link8']
    allowed=('link7','link8')
    assert collision_result(sample(),allowed)['problems']==[]
    assert collision_result(sample(camera=.002),allowed)['problems']==['camera:can']
    assert collision_result(sample(arm=.001),allowed)['problems']==['can:link1']
    assert collision_result(sample(self_collision=True),allowed)['problems']==['self:base_link:link7']
    assert collision_result(sample(),allowed)['closest_link']=='link1'


def test_original_camera_first_short_circuit_still_reports_incomplete_metrics():
    result=collision_result(sample(camera=.002,arm=.001),stop_on_first=True)
    assert result['problems']==['camera:can']
    assert result['checks_complete'] is False and result['closest_arm_can_m'] is None


def test_gpu_path_checks_consume_cuda_results_without_instantiating_fcl_scene(monkeypatch):
    monkeypatch.setattr(common,'Scene',lambda *a,**kw:pytest.fail('FCL scene instantiated in GPU collision path'))
    q=np.zeros((2,6));clear=sample(fingers=.003)
    common.robot_collision(q,kinematics=[clear,clear])
    bad=sample(camera=.002,fingers=.003)
    with pytest.raises(RuntimeError,match='camera:can'):
        common.robot_collision(q,kinematics=[clear,bad])


def test_gpu_closure_delegates_original_compression_value_and_returns_new_contact_prediction(monkeypatch):
    prediction={'contact_opening_m':.05};rows=[{'physical_opening_m':.07,'problems':[]}]
    class Backend:
        def closure(self,q,g,compression,cancel):
            cancel();assert compression==pick.MAX_DIAMETER_COMPRESSION_FEEDBACK_MM
            return {'rows':rows,'prediction':prediction}
    monkeypatch.setattr(pick,'Scene',lambda *a,**kw:pytest.fail('CPU closure scene instantiated'))
    g={};result=pick.check_closure_geometry(np.zeros(6),g,{},geometry_backend=Backend())
    assert result is rows and g['grasp_contact_geometry'] is prediction


def test_live_endpoint_gpu_query_preserves_scenes_existing_four_mm_radius_margin(monkeypatch,tmp_path):
    from test_bottle_end_only_motion import virtual_arm
    arm,clock=virtual_arm(monkeypatch,tmp_path,frozen=False)
    arm.approach_opening=84.4;seen=[]
    class Backend:
        mesh_collision=True
        def kinematics(self,path,g,opening,*,cancel):
            cancel();seen.append(g['planning_object_margin_m'])
            return {'finger_table_clearance_m':[.1]*len(path),'samples':[sample() for _ in path]}
    arm.gpu_geometry_backend=Backend()
    class Scene:
        def __init__(self,*args,**kwargs):pass
        def check(self,q,allowed_can_contacts=(),*,kinematics):
            return collision_result(kinematics,allowed_can_contacts)
    monkeypatch.setattr(pick,'Scene',Scene)
    monkeypatch.setattr(pick,'finger_table_clearance',lambda *a:pytest.fail('CPU clearance query called'))
    g={'bottom_center_m':[.4,0.,0.],'axis':[0.,0.,1.],'height_m':.17,
       'radius_m':.025,'table':{'normal':[0.,0.,1.],'offset':0.},'planning_object_margin_m':.003}
    pick.approach_bottle(arm,{},clock.q.copy(),clock.q+[1.,0.,0.,0.,0.,0.],g,.07,'grasp')
    assert seen[0]==.003 and seen[-1]==.004
