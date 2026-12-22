"""Known-target depth coverage and lazy multi-bottle planning, entirely offline."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'examples/piper_samples')]
import bottle_perception as perception
import bottle_pick as pick
from bottle_target_selection import BottleSelectionError
from test_nearest_bottle_selection import scene


@pytest.mark.parametrize('partial',[False,True])
def test_masked_target_keeps_its_complete_cloud_outside_old_y_crop(monkeypatch,partial):
    n=200;points=np.c_[np.full(n,.3),np.linspace(-.4,-.34,n) if partial else np.full(n,-.4),np.full(n,.1)]
    uv=np.c_[np.arange(n)+10,np.full(n,10)]
    frame={'depth':np.ones((30,240)),'depth_consensus_m':np.ones((30,240)),
           'timestamp_s':100.}
    mask=np.ones(frame['depth'].shape,bool)
    monkeypatch.setattr(perception,'cloud_from_frame',lambda *args:(points,uv))
    monkeypatch.setattr(perception,'fit_table',lambda *args:{'normal':[0,0,1],'offset':0.})
    seen=[]
    def fit(p,table,minimum_points):
        seen.append(p.copy())
        return {'radius_m':.025,'height_m':.17,'axis':[0,0,1],
                'bottom_center_m':[.3,-.4,0.],'body_rms_mm':.1}
    monkeypatch.setattr(perception,'fit_bottle',fit)
    monkeypatch.setattr(perception,'refine_silhouette',lambda f,t,p,g,*a,**kw:(g,{}))
    measured=perception.measure_scene(frame,np.eye(4),object_mask=mask)
    assert len(measured['objects'])==1 and measured['point_count']==n
    np.testing.assert_array_equal(seen[0],points)
    assert measured['mask_filter']['workspace_filter_applied'] is False
    if not partial:
        with pytest.raises(perception.BottleGeometryError) as caught:
            perception.measure_scene(frame,np.eye(4),object_mask=mask,filter_workspace=True)
        assert caught.value.reason_code=='target_outside_sampling_workspace'
        assert caught.value.diagnostics['mask_filter']['raw_target_depth_points']==n
        assert caught.value.diagnostics['mask_filter']['target_above_table_points']==n
        assert not caught.value.retryable
    with pytest.raises(perception.BottleGeometryError):
        perception.measure_scene(frame,np.eye(4))  # Unmasked search keeps its crop.


@pytest.mark.parametrize('name',['20261025_135836_bottle','20261025_181559_bottle'])
def test_recorded_zero_point_failure_now_reaches_original_cylinder_checks(name):
    run=ROOT/'results/user_samples'/name
    if not (run/'observed.npz').exists():pytest.skip('local RGB-D recording unavailable')
    selection=json.loads((run/'target_selection.json').read_text())
    network=json.loads((run/'network/network.json').read_text())
    obj=next(obj for obj in network['objects'] if obj['mask_key']==selection['selected_mask_key'])
    with np.load(run/'observed.npz') as archive:frame={key:archive[key].copy() for key in archive.files}
    with np.load(run/'network/masks.npz') as archive:mask=archive[obj['mask_key']].copy()
    config=pick.load_config(pick.CONFIG);options={}
    if config.get('verified_bottle_height_m') is not None:
        height=config['verified_bottle_height_m'];uncertainty=config['verified_bottle_height_uncertainty_m']
        options['verified_height_bounds_m']=[height-uncertainty,height+uncertainty]
    measured=perception.measure_scene(frame,pick.guard.camera(frame['joint_deg']),
        [{'bbox':obj['bbox'],'confidence':obj['score']}],object_mask=mask,**options)
    assert len(measured['objects'])==1,measured['rejected']
    assert measured['point_count']>800
    assert measured['mask_filter']['workspace_filter_applied'] is False
    assert measured['objects'][0]['bottom_center_m'][1]<-.35


def target_fixture(monkeypatch,tmp_path,*,pixel=None,failure=None):
    frame,objects,masks=scene();network_calls=[];measured=[]
    path=tmp_path/'masks.npz';np.savez(path,**masks)
    def analyze(*args):
        network_calls.append(1)
        return {'objects':objects,'masks_path':str(path)}
    client=SimpleNamespace(analyze=analyze)
    extra=[{key:np.copy(value) for key,value in frame.items()} for _ in range(2)]
    search=pick.BottleTargetSearch();stop=threading.Event()
    monkeypatch.setattr(pick,'save_frame',lambda *args:None)
    monkeypatch.setattr(pick,'publish',lambda *args,**kwargs:None)
    def measure(f,run,c,obj,mask,observations,cancel,metrics,**kwargs):
        cancel();measured.append(obj['id'])
        assert len(observations)==3
        assert obj['scene_context']['objects']==objects  # Rejected targets remain obstacles.
        np.testing.assert_array_equal(mask,masks[obj['mask_key']])
        if failure is not None:failure(obj)
        return {'target_id':obj['id'],'scene_obstacles':[{'id':'other_'+obj['id']}]}
    monkeypatch.setattr(pick,'measure_bottle_target',measure)
    def recognize(cancel=None):
        return pick.recognize(frame,tmp_path,client,{'bottle_scene_obstacles':True},pixel,stop,cancel_check=cancel,
                              extra_frames=extra,target_search=search)
    return SimpleNamespace(frame=frame,objects=objects,masks=masks,search=search,
        network_calls=network_calls,measured=measured,recognize=recognize,stop=stop)


@pytest.mark.parametrize('phase',['geometry','gripper_opening'])
def test_nearest_target_rejection_reuses_network_and_same_consensus_frames(monkeypatch,tmp_path,phase):
    def reject(obj):
        if obj['id']=='2':raise pick.BottleTargetRejected('fixture target rejected','fixture',phase)
    f=target_fixture(monkeypatch,tmp_path,failure=reject)
    g=f.recognize()
    assert g['target_id']=='1' and f.measured==['2','1'] and len(f.network_calls)==1
    report=json.loads((tmp_path/'target_selection.json').read_text())
    assert report['attempts'][0]['phase']==phase and report['selected_id']=='1'
    assert (tmp_path/'target_attempts/target_001/target_selection.json').exists()


def test_oversize_target_has_specific_rejection_type(monkeypatch,tmp_path):
    f=target_fixture(monkeypatch,tmp_path)
    config=pick.load_config(pick.CONFIG)
    geometry={'radius_m':.0383,'height_m':.17,'height_estimation':{}}
    config['verified_bottle_height_m']=None
    with pytest.raises(pick.BottleTargetRejected) as caught:
        pick.finish_bottle_recognition(f.frame,geometry,tmp_path,config,f.objects[1],
            f.masks['bottle_2'],{'objects':[geometry]})
    assert caught.value.reason_code=='target_exceeds_gripper_opening'
    assert caught.value.phase=='gripper_opening'


def test_pixel_target_is_locked_after_geometry_failure(monkeypatch,tmp_path):
    def reject(obj):raise pick.BottleTargetRejected('pixel target too wide','size','gripper_opening')
    f=target_fixture(monkeypatch,tmp_path,pixel=[100,50],failure=reject)
    with pytest.raises(pick.BottleTargetRejected,match='too wide'):f.recognize()
    assert f.measured==['2']
    assert json.loads((tmp_path/'target_selection.json').read_text())['policy']=='pixel'


@pytest.mark.parametrize('status',['no_feasible_path','no_body_candidates','no_feasible_gpu_path'])
def test_full_path_rejection_advances_with_one_budget_and_one_network_result(monkeypatch,tmp_path,status):
    f=target_fixture(monkeypatch,tmp_path);g=f.recognize();planned=[]
    def planner(geometry,remaining,cancel):
        cancel();planned.append((geometry['target_id'],remaining))
        if geometry['target_id']=='2':raise pick.PlanningFailure('fixture path blocked',{'status':status})
        return {'approach_route':{'waypoints':[]}}
    selected,plan=pick.plan_bottle_targets(g,f.frame,tmp_path,f.search,planner,f.recognize,
                                         timeout_s=30.)
    assert selected['target_id']=='1' and [row[0] for row in planned]==['2','1']
    assert 0<planned[1][1]<=planned[0][1]<=30.
    assert f.measured==['2','1'] and len(f.network_calls)==1
    assert plan['target_selection']['status']=='planned'
    assert plan['target_selection']['attempts'][0]['phase']=='planning'
    assert (tmp_path/'target_attempts/target_001/planning_failure.json').exists()


@pytest.mark.parametrize('error',[pick.PlanningFailure('timeout',{'status':'timeout'}),
    pick.PlanningFailure('unknown worker error',{'status':'worker_error'}),
    pick.StopRequested('STOP'),RuntimeError('CAN driver fault')])
def test_stops_deadlines_and_device_errors_never_switch_targets(monkeypatch,tmp_path,error):
    f=target_fixture(monkeypatch,tmp_path);g=f.recognize()
    def planner(*args):raise error
    with pytest.raises(type(error)) as caught:
        pick.plan_bottle_targets(g,f.frame,tmp_path,f.search,planner,f.recognize,timeout_s=30.)
    assert caught.value is error
    assert f.measured==['2'] and len(f.network_calls)==1


def test_pixel_target_is_locked_after_path_failure(monkeypatch,tmp_path):
    f=target_fixture(monkeypatch,tmp_path,pixel=[100,50]);g=f.recognize()
    error=pick.PlanningFailure('unreachable',{'status':'no_feasible_path'})
    def planner(*args):raise error
    with pytest.raises(pick.PlanningFailure) as caught:
        pick.plan_bottle_targets(g,f.frame,tmp_path,f.search,planner,f.recognize,timeout_s=30.)
    assert caught.value is error and f.measured==['2']


def test_all_targets_rejected_keeps_every_reason_and_never_repeats_inference(monkeypatch,tmp_path):
    def reject(obj):raise pick.BottleTargetRejected('bad target '+obj['id'],'size','gripper_opening')
    f=target_fixture(monkeypatch,tmp_path,failure=reject)
    with pytest.raises(BottleSelectionError,match='均未通过') as caught:f.recognize()
    assert len(caught.value.selection_report['attempts'])==2
    assert f.measured==['2','1'] and len(f.network_calls)==1


def test_all_paths_rejected_reports_both_targets_without_repeating_inference(monkeypatch,tmp_path):
    f=target_fixture(monkeypatch,tmp_path);g=f.recognize()
    def planner(geometry,*args):
        raise pick.PlanningFailure('blocked '+geometry['target_id'],{'status':'no_feasible_path'})
    with pytest.raises(pick.PlanningFailure,match='均未通过') as caught:
        pick.plan_bottle_targets(g,f.frame,tmp_path,f.search,planner,f.recognize,timeout_s=30.)
    assert caught.value.planning_report['status']=='no_feasible_target'
    assert len(caught.value.planning_report['target_selection']['attempts'])==2
    assert 'blocked 1' in str(caught.value) and 'blocked 2' in str(caught.value)
    assert len(f.network_calls)==1


def test_unknown_geometry_failure_never_switches_targets(monkeypatch,tmp_path):
    error=RuntimeError('geometry worker disconnected')
    def fail(obj):raise error
    f=target_fixture(monkeypatch,tmp_path,failure=fail)
    with pytest.raises(RuntimeError) as caught:f.recognize()
    assert caught.value is error and f.measured==['2']


def test_cancellation_during_geometry_does_not_try_another_target(monkeypatch,tmp_path):
    def stop(obj):raise pick.StopRequested('STOP')
    f=target_fixture(monkeypatch,tmp_path,failure=stop)
    with pytest.raises(pick.StopRequested):f.recognize()
    assert f.measured==['2']


def test_target_retry_deadline_includes_additional_geometry(monkeypatch,tmp_path):
    f=target_fixture(monkeypatch,tmp_path);g=f.recognize()
    clock=SimpleNamespace(t=0.);budgets=[]
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    def planner(geometry,remaining,cancel):
        budgets.append(remaining)
        if geometry['target_id']=='2':
            clock.t+=7.
            raise pick.PlanningFailure('unreachable',{'status':'no_feasible_path'})
        return {}
    def reselect(cancel):
        clock.t+=1.
        return f.recognize(cancel)
    pick.plan_bottle_targets(g,f.frame,tmp_path,f.search,planner,reselect,timeout_s=10.)
    assert budgets==[10.,2.]


def test_changed_observation_cannot_reuse_old_instance_identities(monkeypatch,tmp_path):
    f=target_fixture(monkeypatch,tmp_path);f.recognize()
    assert f.search.advance()
    new_frame={**f.frame,'joint_deg':f.frame['joint_deg']+[1,0,0,0,0,0]}
    assert not f.search.matches(new_frame)
    f.frame['joint_deg'][0]=1.
    assert not f.search.matches(f.frame)
