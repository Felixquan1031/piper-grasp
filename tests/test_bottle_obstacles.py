"""Independent neighbour models and target-only contact exemptions; no devices."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import bottle_obstacles as obstacles
import bottle_perception as perception
import guarded_can_approach as guard
from curobo_bridge import verify_scene_response
from curobo_worker import TargetContactScene
from gpu_collision_results import collision_result
from plan_bottle_approach import Scene
import bottle_pick as pick


def cylinder(name='bottle_1',bottom=(.4,0.,0.),radius=.03,height=.17):
    return {'id':name,'bottom_center_m':list(bottom),'axis':[0.,0.,1.],
            'radius_m':radius,'height_m':height,'collision_height_m':height}


@pytest.mark.parametrize('arguments,configured,expected',[
    ([],None,False),([],False,False),([],True,True),
    (['--scene-obstacles'],False,True),(['--no-scene-obstacles'],True,False)])
def test_bottle_neighbours_are_off_unless_explicitly_enabled(monkeypatch,capsys,arguments,configured,expected):
    config=pick.load_config(pick.CONFIG)
    assert config['bottle_scene_obstacles'] is False
    if configured is None:config.pop('bottle_scene_obstacles')
    else:config['bottle_scene_obstacles']=configured
    monkeypatch.setattr(pick,'load_config',lambda path:config)
    monkeypatch.setattr(pick,'waypoint_report',lambda c:{'neighbours':c.get('bottle_scene_obstacles',False)})
    monkeypatch.setattr(pick,'CameraSource',lambda:pytest.fail('argument check started a camera'))
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--check-waypoints',*arguments])
    pick.main()
    assert json.loads(capsys.readouterr().out)['neighbours'] is expected


@pytest.mark.parametrize('enabled',[None,False,True])
def test_multi_bottle_recognition_skips_neighbour_fits_by_default(monkeypatch,tmp_path,enabled):
    from test_nearest_bottle_selection import scene
    frame,objects,masks=scene();mask_path=tmp_path/'masks.npz';np.savez(mask_path,**masks)
    client=SimpleNamespace(analyze=lambda *args:{'objects':objects,'masks_path':str(mask_path)})
    config=pick.load_config(pick.CONFIG);config['verified_bottle_height_m']=None
    if enabled is None:config.pop('bottle_scene_obstacles')
    else:config['bottle_scene_obstacles']=enabled
    monkeypatch.setattr(pick,'save_frame',lambda *args:None)
    monkeypatch.setattr(pick,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(pick.guard,'camera',lambda q:np.eye(4))
    def measure(*args,**kwargs):
        return {'objects':[{**cylinder(),'table':{'normal':[0.,0.,1.],'offset':0.}}],'rejected':[]}
    monkeypatch.setattr(pick,'measure_scene',measure)
    builds=[]
    def build(*args,**kwargs):
        assert enabled is True
        builds.append(args)
        return {'obstacles':[cylinder()],'build_seconds':.01}
    monkeypatch.setattr(pick,'build_bottle_obstacles',build)
    geometry=pick.recognize(frame,tmp_path,client,config,None,threading.Event())
    assert geometry['target_selection']['selected_id']=='2'
    assert geometry['scene_obstacles_enabled'] is (enabled is True)
    assert len(builds)==int(enabled is True)
    assert len(obstacles.scene_obstacles(geometry))==int(enabled is True)
    assert (tmp_path/'scene_obstacles.json').exists() is (enabled is True)
    assert geometry['radius_m']==.03 and geometry['fits_gripper']
    assert geometry['planning_object_margin_m']==config['planning_object_margin_m']


def test_disabled_policy_drops_historical_neighbours_without_altering_target_or_source():
    target={**cylinder('target'),'table':{'normal':[0.,0.,1.],'offset':0.},
            'scene_obstacles_enabled':True,'scene_obstacles':[cylinder()],
            'neighbor_opening_sweep_m':[0.,.07],'scene_obstacle_build_seconds':.01}
    result=obstacles.apply_scene_obstacle_policy(target,{})
    assert result['scene_obstacles_enabled'] is False
    for field in ('scene_obstacles','neighbor_opening_sweep_m','scene_obstacle_build_seconds'):
        assert field not in result and field in target
    for field in ('bottom_center_m','axis','radius_m','height_m','collision_height_m','table'):
        assert result[field]==target[field]
    assert target['scene_obstacles_enabled'] is True
    assert obstacles.apply_scene_obstacle_policy(target,{'bottle_scene_obstacles':True})==target


def test_builds_each_non_target_instance_with_shared_table_and_no_target_workspace_cut(monkeypatch,tmp_path):
    from test_nearest_bottle_selection import scene
    frame,objects,masks=scene();mask_path=tmp_path/'masks.npz';np.savez(mask_path,**masks)
    table={'normal':[0.,0.,1.],'offset':0.};calls=[]
    def measure(f,transform,detections,*,object_mask,measured_table,filter_workspace):
        assert measured_table==table and not filter_workspace
        np.testing.assert_array_equal(object_mask,masks['bottle_1'])
        calls.append(detections)
        return {'objects':[cylinder()], 'rejected':[]}
    monkeypatch.setattr(perception,'measure_scene',measure)
    report=obstacles.build_bottle_obstacles(frame,objects,mask_path,'bottle_2',{'table':table},transform=np.eye(4))
    assert len(calls)==1 and report['obstacle_count']==1
    model=report['obstacles'][0]
    assert model['detection_id']=='1' and model['model_source']=='verified_rgbd_cylinder'
    assert model['mask_key']=='bottle_1' and model['radius_m']==.03


def test_occluded_bottle_still_has_a_measured_envelope_instead_of_disappearing(monkeypatch,tmp_path):
    from test_nearest_bottle_selection import scene
    frame,objects,masks=scene();mask_path=tmp_path/'masks.npz';np.savez(mask_path,**masks)
    monkeypatch.setattr(perception,'measure_scene',lambda *a,**kw:{'objects':[],'rejected':['occluded top']})
    report=obstacles.build_bottle_obstacles(frame,objects,mask_path,'bottle_2',
        {'table':{'normal':[0.,0.,1.],'offset':0.}},transform=np.eye(4))
    model=report['obstacles'][0]
    assert model['model_source']=='observed_depth_cylinder_envelope'
    assert not model['hidden_geometry_reconstructed'] and model['measured_points']>0
    points,pixels=perception.cloud_from_frame(frame,np.eye(4),stride=1)
    pixels=pixels.astype(int);points=points[masks['bottle_1'][pixels[:,1],pixels[:,0]]]
    bottom=np.asarray(model['bottom_center_m'])
    assert np.linalg.norm((points-bottom)[:,:2],axis=1).max()<=model['radius_m']+1e-12
    assert (points-bottom)[:,2].max()<=model['height_m']+1e-12


def test_neighbor_without_measured_depth_cannot_be_silently_dropped(monkeypatch,tmp_path):
    from test_nearest_bottle_selection import scene
    frame,objects,masks=scene();frame['depth'][masks['bottle_1']]=0.
    mask_path=tmp_path/'masks.npz';np.savez(mask_path,**masks)
    monkeypatch.setattr(perception,'measure_scene',lambda *a,**kw:{'objects':[],'rejected':[]})
    with pytest.raises(RuntimeError,match='邻瓶缺少'):
        obstacles.build_bottle_obstacles(frame,objects,mask_path,'bottle_2',
            {'table':{'normal':[0.,0.,1.],'offset':0.}},transform=np.eye(4))


def test_scene_flag_can_restore_single_object_geometry():
    g={'scene_obstacles':[cylinder()]}
    assert len(obstacles.scene_obstacles(g))==1
    g['scene_obstacles_enabled']=False
    assert obstacles.scene_obstacles(g)==[]


def test_parallel_opening_only_sweeps_neighbours_before_final_descent():
    g={'scene_obstacles':[cylinder()]}
    assert obstacles.approach_geometry(g,'pregrasp',.07)['neighbor_opening_sweep_m']==[0.,.07]
    assert obstacles.approach_geometry(g,'prepare',.07)['neighbor_opening_sweep_m']==[0.,.07]
    assert obstacles.approach_geometry(g,'grasp',.07) is g
    assert obstacles.approach_geometry(g,'grasp_step_1',.07) is g
    g['parallel_opening']=False
    assert obstacles.approach_geometry(g,'pregrasp',.07) is g


@pytest.mark.parametrize('opening',[0.,.07])
def test_opening_sweep_detects_a_bottle_between_both_clear_finger_endpoints(opening):
    q=np.zeros(6);base=Scene(guard.CAL,[10.,10.,.01],opening=.035,check_can=False)
    frame=base.transforms(q)['link7'];v=base.vertices['link7']
    center=(v.min(0)+v.max(0))/2@frame[:3,:3].T+frame[:3,3]
    neighbour=cylinder(bottom=center-[0,0,.001],radius=.0005,height=.002)
    scene=Scene(guard.CAL,[10.,10.,.01],opening=opening,check_can=False,
                can_radius_margin=0.,obstacles=[neighbour])
    assert 'obstacle:bottle_1:link7' not in scene.check(q)['problems']
    scene.neighbor_opening_sweep_m=[0.,.07]
    assert 'obstacle:bottle_1:link7' in scene.check(q)['problems']
    scene.neighbor_opening_sweep_m=None
    assert 'obstacle:bottle_1:link7' not in scene.check(q)['problems']


def test_fcl_finger_contacts_are_only_exempt_for_the_selected_target():
    q=np.zeros(6);base=Scene(guard.CAL,[10.,10.,.01],check_can=False)
    pose=base.transforms(q)['link7']
    middle=base.vertices['link7'].mean(axis=0)@pose[:3,:3].T+pose[:3,3]
    neighbour=cylinder(bottom=middle-[0,0,.05],height=.1)
    scene=Scene(guard.CAL,[10.,10.,.01],check_can=False,obstacles=[neighbour])
    result=scene.check(q,allowed_can_contacts=('link7','link8'))
    assert 'obstacle:bottle_1:link7' in result['problems']


def test_fcl_camera_checks_include_neighbours_in_original_clearance_summary():
    q=np.zeros(6);base=Scene(guard.CAL,[10.,10.,.01],check_can=False)
    pose=guard.camera(q);center=pose[:3,3]+pose[:3,:3]@base.camera_center_camera_m
    neighbour=cylinder(bottom=center-[0,0,.05],height=.1)
    scene=Scene(guard.CAL,[10.,10.,.01],check_can=False,obstacles=[neighbour])
    result=scene.check(q,allowed_can_contacts=('link7','link8'))
    assert 'camera:obstacle:bottle_1' in result['problems']
    assert result['camera_can_clearance_m']<.003


@pytest.mark.parametrize('clearance,hit',[(.001999,True),(.002001,False)])
def test_carried_bottle_uses_physical_radius_and_original_neighbour_margin(clearance,hit):
    neighbour=cylinder(bottom=(1.,0.,0.),height=.1)
    x=1.+.03+.004+.02+clearance
    held=cylinder(bottom=(x,0.,0.),radius=.02,height=.1)
    scene=Scene(guard.CAL,[x,0.,.02],can_center_z=.05,can_height=.104,
                obstacles=[neighbour],attached_geometry=held)
    result=scene.check(np.zeros(6),allowed_can_contacts=('link7','link8'))
    assert ('attached:obstacle:bottle_1' in result['problems']) is hit


@pytest.mark.parametrize('part',['link7','link8','link1','camera','attached'])
def test_cuda_contact_exemption_does_not_apply_to_neighbours(part):
    from test_gpu_collision_flow import sample
    value=sample()
    neighbour={'id':'bottle_1','can_distances':{'link7':.01,'link8':.01,'link1':.01},
               'camera_can_clearance_m':.02,'attached_clearance_m':None}
    if part=='camera':neighbour['camera_can_clearance_m']=.002
    elif part=='attached':neighbour['attached_clearance_m']=.001
    else:neighbour['can_distances'][part]=-.1
    value['mesh_collision']['obstacles']=[neighbour]
    result=collision_result(value,('link7','link8'))
    expected=('camera:obstacle:bottle_1' if part=='camera' else
              'attached:obstacle:bottle_1' if part=='attached' else 'obstacle:bottle_1:'+part)
    assert result['problems']==[expected]


def test_cuda_camera_stopping_clearance_is_minimum_over_target_and_neighbours():
    from test_gpu_collision_flow import sample
    value=sample(camera=.02)
    value['mesh_collision']['obstacles']=[{'id':'bottle_1','can_distances':{},
        'camera_can_clearance_m':.006,'attached_clearance_m':None}]
    result=collision_result(value,('link7','link8'))
    assert result['camera_can_clearance_m']==.006 and not result['problems']


@pytest.mark.parametrize('reply',[{}, {'scene_obstacle_ids':[]},{'scene_obstacle_ids':['other']}])
def test_old_resident_worker_must_not_silently_ignore_new_scene(reply):
    request={'action':'geometry','geometry':{'scene_obstacles':[cylinder()]}}
    with pytest.raises(RuntimeError,match='未加载本轮邻瓶障碍模型'):verify_scene_response(request,reply)
    verify_scene_response(request,{'scene_obstacle_ids':['bottle_1']})


@pytest.mark.parametrize('dense',[False,True])
def test_upstream_grasp_contact_disables_only_target_not_fingers_in_clutter(dense):
    calls=[]
    class Base:
        def disable_link_collision(self,links):calls.append(('disable_links',links))
        def enable_link_collision(self,links):calls.append(('enable_links',links))
    class Planner(TargetContactScene,Base):pass
    planner=Planner();planner.bottle_target_contact_only=dense
    planner.scene_collision_checker=SimpleNamespace(enable_obstacle=lambda *args:calls.append(args))
    planner.disable_link_collision(['link7','link8']);planner.enable_link_collision(['link7','link8'])
    assert calls==([('target',False),('target',True)] if dense else
                   [('disable_links',['link7','link8']),('enable_links',['link7','link8'])])
