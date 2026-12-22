"""Explicit held-handle policy, cancellation and unlimited planning; no CAN."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag
from gbag_geometry_worker import GeometryWorker


def scene_fixture(monkeypatch,enabled=True,link='gripper_base',obstacle='handle'):
    scene=gbag.BagScene.__new__(gbag.BagScene)
    scene.g={'grasp_j1_deg':0,'table':{'normal':[0,0,1],'offset':0}}
    scene.c={'experimental_handle_base_contact':enabled,'tcp_m':[0,0,.12],
             'body_margin_m':.01,'swing_margin_m':.02,'maximum_sag_m':.015,
             'hang_settle_deg':30}
    scene.grasp=np.eye(4);scene.body=np.array([[2,2,1],[3,3,2]])
    scene.body_center=scene.body.mean(0);scene.anchor=np.array([2,2,3])
    scene.handles=np.array([[2,2,3]])
    scene.allhandles_mesh=scene.fingerhandles_mesh='handle'
    scene.soft_contact_evidence={'samples':0,'examples':[]}
    scene.table=SimpleNamespace(collides_vertices=lambda *a,**kw:False)
    scene.scene=SimpleNamespace(meshes={link:link},
        transforms=lambda q:{link:np.eye(4)},check=lambda q:{'problems':[]},
        camera_center_camera_m=np.zeros(3),camera_dimensions_m=[.1,.1,.1])
    monkeypatch.setattr(gbag,'model_pose',lambda *a:np.eye(4))
    monkeypatch.setattr(gbag.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(gbag.fcl,'Transform',lambda *a:None)
    monkeypatch.setattr(gbag.fcl,'Box',lambda *a:'body')
    monkeypatch.setattr(gbag.fcl,'CollisionObject',lambda mesh,*a:mesh)
    monkeypatch.setattr(gbag.fcl,'distance',lambda obj,other:
        0. if (obj==link and other==obstacle) else 1.)
    return scene


@pytest.mark.parametrize('enabled,attached,contact',[
    (False,True,True),(False,False,True),(True,True,False),(True,False,False)])
def test_handle_base_contact_requires_explicit_held_contact(monkeypatch,enabled,attached,contact):
    scene=scene_fixture(monkeypatch,enabled)
    with pytest.raises(RuntimeError,match='提手非夹持区域'):
        scene.check(np.zeros(6),0.,attached=attached,contact=contact)


def test_held_handle_base_contact_is_recorded(monkeypatch):
    scene=scene_fixture(monkeypatch)
    scene.check(np.zeros(6),0.,attached=True,contact=True)
    assert scene.soft_contact_evidence['samples']==1
    assert scene.soft_contact_evidence['examples'][0]['physical_contact_verified'] is False


def test_handle_base_contact_during_closure_is_recorded(monkeypatch):
    scene=scene_fixture(monkeypatch)
    scene.check(np.zeros(6),0.,attached=False,contact=True)
    assert scene.soft_contact_evidence['samples']==1
    assert scene.soft_contact_evidence['examples'][0]['attached'] is False


@pytest.mark.parametrize('link',['link7','link8'])
def test_trial_allows_flexible_handle_to_brush_distal_fingers(monkeypatch,link):
    scene=scene_fixture(monkeypatch,link=link)
    scene.check(np.zeros(6),0.,attached=False,contact=False)


def test_normal_mode_keeps_unintended_finger_contact_blocked(monkeypatch):
    scene=scene_fixture(monkeypatch,enabled=False,link='link7')
    with pytest.raises(RuntimeError,match='提手非夹持区域'):
        scene.check(np.zeros(6),0.,attached=False,contact=False)


def test_held_handle_camera_contact_is_recorded(monkeypatch):
    scene=scene_fixture(monkeypatch,link='link6')
    monkeypatch.setattr(gbag.fcl,'distance',lambda obj,other:
        0. if (obj=='.camera' and other=='handle') else 1.)
    monkeypatch.setattr(gbag.fcl,'CollisionObject',lambda mesh,*a:
        '.camera' if mesh=='.camera_box' else mesh)
    monkeypatch.setattr(gbag.fcl,'Box',lambda *a:'.camera_box')
    scene.check(np.zeros(6),0.,attached=True,contact=True)
    assert scene.soft_contact_evidence['samples']==1
    assert scene.soft_contact_evidence['examples'][0]['link']=='camera'


def test_unheld_handle_camera_contact_stays_blocked(monkeypatch):
    scene=scene_fixture(monkeypatch,link='link6')
    monkeypatch.setattr(gbag.fcl,'distance',lambda obj,other:
        0. if (obj=='.camera' and other=='handle') else 1.)
    monkeypatch.setattr(gbag.fcl,'CollisionObject',lambda mesh,*a:
        '.camera' if mesh=='.camera_box' else mesh)
    monkeypatch.setattr(gbag.fcl,'Box',lambda *a:'.camera_box')
    with pytest.raises(RuntimeError,match='相机与提手'):
        scene.check(np.zeros(6),0.,attached=False,contact=True)


@pytest.mark.parametrize('link,obstacle,message',[
    ('link6','handle','提手非夹持区域'),('gripper_base','body','袋身包络')])
def test_trial_keeps_other_collisions_blocked(monkeypatch,link,obstacle,message):
    scene=scene_fixture(monkeypatch,link=link,obstacle=obstacle)
    with pytest.raises(RuntimeError,match=message):
        scene.check(np.zeros(6),0.,attached=True,contact=True)


def test_unlimited_planner_finishes_finite_candidates_even_past_300_seconds(monkeypatch):
    clock=[0.];monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(gbag,'require_waypoints_clear',lambda c:None)
    monkeypatch.setattr(gbag,'configured_waypoints',lambda c:(np.zeros(6),None))
    def reject(*a):
        clock[0]+=100.
        raise RuntimeError('test invalid contact')
    monkeypatch.setattr(gbag,'require_detected_contact_on_pad',reject)
    c={'tcp_m':[0,0,.12],'handle_insert_m':.006}
    g={'pixel':[1,1],'T_base_contact':np.eye(4).tolist()}
    with pytest.raises(gbag.BagPlanningFailure) as error:
        gbag.plan_pick(np.zeros(6),g,c,timeout_s=None)
    assert error.value.planning_report['status']=='no_feasible_path'
    assert error.value.planning_report['candidate_count']==30
    assert clock[0]==3000.


def test_transfer_propagates_stop_without_searching_another_detour():
    def stop(*a,**kw):raise gbag.StopRequested('operator stop')
    scene=SimpleNamespace(path=stop)
    with pytest.raises(gbag.StopRequested,match='operator stop'):
        gbag.plan_transfer_path(scene,np.zeros(6),np.zeros(6))


def test_unlimited_worker_wait_accepts_progress_past_old_deadline(monkeypatch):
    clock=[0.];monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    replies=iter([{'progress':{'message':'working'}}]*4+[{'ok':True,'value':'finished'}])
    def poll(delay):clock[0]+=100;return True
    worker=GeometryWorker.__new__(GeometryWorker)
    worker.cancel=lambda:None
    worker.cancelled=SimpleNamespace(set=lambda:None)
    worker.connection=SimpleNamespace(poll=poll,recv=lambda:next(replies))
    worker.process=SimpleNamespace(is_alive=lambda:True)
    assert worker._receive(None)=='finished'
    assert clock[0]==500


def test_unlimited_worker_wait_still_rejects_unresponsive_process(monkeypatch):
    clock=[0.];monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    def poll(delay):clock[0]+=151;return False
    cancelled=[]
    worker=GeometryWorker.__new__(GeometryWorker)
    worker.cancel=lambda:None
    worker.cancelled=SimpleNamespace(set=lambda:cancelled.append(True))
    worker.connection=SimpleNamespace(poll=poll)
    worker.process=SimpleNamespace(is_alive=lambda:True)
    with pytest.raises(TimeoutError,match='响应超时'):worker._receive(None)
    assert cancelled==[True]
