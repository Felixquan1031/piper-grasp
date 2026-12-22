"""Collision short circuiting must preserve rejection and contact semantics."""
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import common
import plan_bottle_approach as collision


def instrumented_scene(monkeypatch,problem=None,*,finger_contacts=False):
    """Controlled geometry isolates each rejection without connecting hardware."""
    scene=collision.Scene.__new__(collision.Scene);events=[]
    scene.cal={'robot_model':{},'T_gripper_camera':np.eye(4)}
    scene.camera_center_camera_m=np.zeros(3)
    scene.camera_dimensions_m=np.array([.048,.048,.046])
    scene.can=object();scene.table_geometry=None;scene.ignore=frozenset()
    scene.obstacles={};scene.attached_can=None;scene.neighbor_opening_sweep_m=None
    names=('link7','link8') if finger_contacts else ('link1','link2')
    scene.objects={name:SimpleNamespace(setTransform=lambda t:None) for name in names}
    scene.camera_object=SimpleNamespace(setTransform=lambda t:None)
    scene.vertices={name:np.asarray(list(itertools.product((-.005,.005),repeat=3)))
                    for name in names}
    transforms={name:np.eye(4) for name in names}
    for transform in transforms.values():transform[2,3]=.5
    if problem=='table:link1':transforms['link1'][2,3]=0.
    def transform(q):events.append('arm_transforms');return transforms
    scene.transforms=transform
    pose=np.eye(4);pose[2,3]=0. if problem=='camera:table' else .5
    monkeypatch.setattr(collision,'model_pose',lambda *args:pose)
    def distance(obj,can):
        name=('camera' if obj is scene.camera_object else
              next(name for name,value in scene.objects.items() if value is obj))
        events.append('distance:'+name)
        return 0. if problem==name+':can' or problem=='can:'+name or (
            finger_contacts and name in names) else .1
    def collide(a,b):
        events.append('self_pair')
        return int(problem=='self:link1:link2')
    monkeypatch.setattr(collision.fcl,'distance',distance)
    monkeypatch.setattr(collision.fcl,'collide',collide)
    return scene,events


@pytest.mark.parametrize('problem',['camera:can','camera:table','table:link1',
                                    'can:link1','self:link1:link2'])
def test_every_forbidden_collision_is_rejected_with_incomplete_distances(monkeypatch,problem):
    scene,events=instrumented_scene(monkeypatch,problem)
    complete=scene.check(np.zeros(6));events.clear()
    early=scene.check(np.zeros(6),stop_on_first=True)
    assert problem in complete['problems'] and early['problems']==[problem]
    assert early['checks_complete'] is False
    assert early['closest_arm_can_m'] is None and early['closest_link'] is None
    if problem.startswith('camera:'):
        assert events==['distance:camera']  # No arm mesh or self-pair checks.
    elif problem=='table:link1':
        assert events==['distance:camera','arm_transforms']
    elif problem=='can:link1':
        assert events==['distance:camera','arm_transforms','distance:link1']


def test_passing_pose_keeps_all_original_checks_and_distance_results(monkeypatch):
    scene,events=instrumented_scene(monkeypatch)
    complete=scene.check(np.zeros(6));original_events=sorted(events);events.clear()
    early=scene.check(np.zeros(6),stop_on_first=True)
    assert early==complete and early['problems']==[]
    assert sorted(events)==original_events


def test_allowed_finger_contact_does_not_hide_a_forbidden_other_finger(monkeypatch):
    scene,events=instrumented_scene(monkeypatch,finger_contacts=True)
    q=np.zeros(6)
    complete=scene.check(q,allowed_can_contacts=('link7',))
    early=scene.check(q,allowed_can_contacts=('link7',),stop_on_first=True)
    assert complete['problems']==early['problems']==['can:link8']
    assert scene.check(q,allowed_can_contacts=('link7','link8'),stop_on_first=True)==(
        scene.check(q,allowed_can_contacts=('link7','link8')))


@pytest.mark.parametrize('allowed',[(),('link7','link8')])
def test_recorded_grasp_path_has_identical_acceptance_and_passing_metrics(allowed):
    recorded=json.loads((ROOT/'tests/fixtures/bottle_grasp_precheck_20261010.json').read_text())
    g=recorded['geometry'];bottom=np.asarray(g['bottom_center_m']);axis=np.asarray(g['axis'])
    height=g.get('collision_height_m',g['height_m']);center=bottom+axis*height/2
    scene=collision.Scene(common.guard.CAL,[*center[:2],g['radius_m']],
        opening=recorded['opening_m'],can_center_z=center[2],can_axis=axis,
        can_height=height+.004,gripper_offset_m=[0,.0027,0],
        can_radius_margin=g.get('planning_object_margin_m',.004))
    accepted=0;rejected=0
    for q in np.linspace(recorded['start_deg'],recorded['target_deg'],13):
        complete=scene.check(q,allowed_can_contacts=allowed)
        early=scene.check(q,allowed_can_contacts=allowed,stop_on_first=True)
        assert bool(early['problems'])==bool(complete['problems'])
        if complete['problems']:
            rejected+=1
            assert set(early['problems'])<=set(complete['problems'])
        else:
            accepted+=1
            assert early==complete
    assert accepted
    if not allowed:assert rejected


@pytest.mark.parametrize('stop_on_first',[False,True])
def test_path_still_checks_each_sample_until_the_first_failure(monkeypatch,stop_on_first):
    checked=[]
    class Scene:
        def __init__(self,*args,**kwargs):pass
        def check(self,q,allowed_can_contacts=(),**kwargs):
            assert kwargs==({'stop_on_first':True} if stop_on_first else {})
            checked.append(q[0])
            return {'problems':['camera:can'] if q[0]==2 else []}
    monkeypatch.setattr(common,'Scene',Scene)
    with pytest.raises(RuntimeError,match='camera:can'):
        common.robot_collision(np.c_[np.arange(4),np.zeros((4,5))],
                               stop_on_first=stop_on_first)
    assert checked==[0,1,2]
