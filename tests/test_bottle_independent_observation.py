"""Independent second-position recognition and planning; no hardware access."""
import json
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick
from test_bottle_active_perception_flow import recovery_fixture


TARGET=[-31.054,41.055,-52.400,-2.133,12.847,2.257]


def independent_fixture(monkeypatch,tmp_path,case='single'):
    f=recovery_fixture(monkeypatch,tmp_path,case)
    f.config['bottle_active_perception']['observation_joint_deg']=TARGET
    f.config['bottle_table_roi_px']=[0,0,8,8]
    def forbidden(*args,**kwargs):
        pytest.fail('independent observation called cross-view association/fusion')
    module=sys.modules['bottle_multiview']
    for name in ('make_evidence','associate_views','select_associated_bottle','fuse_views'):
        monkeypatch.setattr(module,name,forbidden)
    return f


def test_second_position_starts_a_new_search_without_old_pixels_masks_or_depth(monkeypatch,tmp_path):
    f=independent_fixture(monkeypatch,tmp_path)
    original=pick.recognize
    calls=[]
    def recognize(frame,run,client,config,pixel,stop,**kwargs):
        if frame is not f.frame:
            search=kwargs['target_search']
            assert search.view_reference is None and search.independent_observation_used
            assert pixel is None and 'bottle_table_roi_px' not in config
            assert kwargs['extra_frames']==[]
            # Position 2 may select a different physical instance.
            f.network['objects'][0]['id']='new_instance_at_position_2'
            calls.append(search)
        return original(frame,run,client,config,pixel,stop,**kwargs)
    monkeypatch.setattr(pick,'recognize',recognize)
    parent=pick.BottleTargetSearch()
    geometry,frame,q=f.run(target_search=parent)
    assert len(calls)==1 and parent.matches(frame)
    assert parent.view_reference is None and parent.independent_observation_used
    assert parent.report('checking')['policy']=='nearest'
    assert parent.current()[0]['id']=='new_instance_at_position_2'
    assert parent.observations==[frame]
    np.testing.assert_allclose(q,TARGET)
    assert not f.fused and len(f.moves)==1
    report=json.loads((tmp_path/'active_perception.json').read_text())
    assert report['method']=='independent_single_view'
    assert report['extra_views_used']==1


@pytest.mark.parametrize('failure_kind',['missing','geometry','selection','mask_quality'])
def test_target_failures_at_position_one_start_position_two(monkeypatch,tmp_path,failure_kind):
    f=independent_fixture(monkeypatch,tmp_path)
    original=pick.recognize
    errors={'missing':pick.NoBottleDetected('not detected'),
        'geometry':pick.BottleGeometryFailure({'objects':[],'rejected':[{
            'reason':'unsupported target dimensions','retryable':False}]},f.frame,f.mask,{}),
        'selection':pick.BottleSelectionError('no usable target',{}),
        'mask_quality':pick.BottleTargetRejected('poor mask','target_mask_quality')}
    def recognize(frame,*args,**kwargs):
        if frame is f.frame:
            f.calls.append(frame)
            raise errors[failure_kind]
        return original(frame,*args,**kwargs)
    monkeypatch.setattr(pick,'recognize',recognize)
    geometry,frame,q=f.run()
    assert geometry['accepted']=='single' and frame is not f.frame
    assert f.planned==['observation_2'] and len(f.moves)==1


@pytest.mark.parametrize('case',['fuse','fatal_geometry'])
def test_second_geometry_failure_stops_without_cross_view_fusion_or_more_motion(monkeypatch,tmp_path,case):
    f=independent_fixture(monkeypatch,tmp_path,case)
    with pytest.raises(pick.BottleGeometryFailure):f.run()
    assert f.planned==['observation_2'] and len(f.moves)==1 and f.fused==[]
    report=json.loads((tmp_path/'active_perception.json').read_text())
    assert report['status']=='stopped' and report['views'][0]['status']=='rejected'
    assert report['failure_stage']=='second_observation_recognition'


def test_failed_second_observation_replaces_stale_parent_artifacts(monkeypatch,tmp_path):
    f=independent_fixture(monkeypatch,tmp_path,'fuse')
    (tmp_path/'geometry.json').write_text('{"old":true}')
    (tmp_path/'observed_consensus_01.npz').write_bytes(b'old first-view depth')
    (tmp_path/'network').mkdir()
    (tmp_path/'network/old_mask.npz').write_bytes(b'old mask')
    original=pick.recognize
    def recognize(frame,run,*args,**kwargs):
        if frame is not f.frame:
            (run/'measurement.json').write_text('{"second_view_rejected":true}')
        return original(frame,run,*args,**kwargs)
    monkeypatch.setattr(pick,'recognize',recognize)
    with pytest.raises(pick.BottleGeometryFailure):f.run()
    assert not (tmp_path/'geometry.json').exists()
    assert not (tmp_path/'observed_consensus_01.npz').exists()
    assert not (tmp_path/'network/old_mask.npz').exists()
    assert json.loads((tmp_path/'measurement.json').read_text())['second_view_rejected']
    assert (tmp_path/'active_views/00_initial/geometry.json').exists()
    assert (tmp_path/'active_views/00_initial/observed_consensus_01.npz').exists()


@pytest.mark.parametrize('status',['no_feasible_path','no_body_candidates','no_feasible_gpu_path','no_feasible_target'])
def test_unusable_first_path_replans_from_second_frame_and_joints(monkeypatch,tmp_path,status):
    f=independent_fixture(monkeypatch,tmp_path)
    search=pick.BottleTargetSearch()
    search.initialize(f.frame,f.network,[],f.config,None)
    f.calls.append(f.frame)  # First-position recognition has already completed.
    calls=[]
    def planner(geometry,frame,q,config,remaining,cancel):
        cancel();calls.append((frame,np.asarray(q).copy(),remaining))
        if frame is f.frame:
            raise pick.PlanningFailure('unreachable first view',{'status':status})
        assert search.matches(frame) and search.view_reference is None
        assert search.observations==[frame] and 'bottle_table_roi_px' not in config
        np.testing.assert_allclose(q,TARGET)
        return {'source':'second_position'}
    geometry,plan,frame,q=pick.plan_bottle_observations(f.arm,{},f.frame,f.frame['joint_deg'],
        tmp_path,None,f.config,None,threading.Event(),search,planner,execute=True,timeout_s=120.)
    assert len(calls)==2 and calls[0][0] is f.frame and calls[1][0] is frame
    assert plan['source']=='second_position' and geometry['accepted']=='single'
    assert len(f.moves)==1 and search.independent_observation_used
    np.testing.assert_allclose(q,TARGET)


@pytest.mark.parametrize('error',[pick.PlanningFailure('deadline',{'status':'timeout'}),
    pick.PlanningFailure('GPU worker failed',{'status':'worker_error'}),
    pick.StopRequested('STOP'),RuntimeError('CAN fault')])
def test_stop_deadline_and_device_errors_do_not_start_position_two(monkeypatch,tmp_path,error):
    f=independent_fixture(monkeypatch,tmp_path)
    search=pick.BottleTargetSearch()
    def planner(*args):raise error
    with pytest.raises(type(error)) as caught:
        pick.plan_bottle_observations(f.arm,{},f.frame,f.frame['joint_deg'],tmp_path,None,
            f.config,None,threading.Event(),search,planner,execute=True,timeout_s=120.)
    assert caught.value is error and not f.moves and not f.planned


@pytest.mark.parametrize('execute,pixel',[(False,None),(True,[3,3])])
def test_preview_and_explicit_pixel_never_move_on_path_failure(monkeypatch,tmp_path,execute,pixel):
    f=independent_fixture(monkeypatch,tmp_path)
    search=pick.BottleTargetSearch()
    def planner(*args):raise pick.PlanningFailure('unreachable',{'status':'no_feasible_path'})
    with pytest.raises(pick.PlanningFailure):
        pick.plan_bottle_observations(f.arm,{},f.frame,f.frame['joint_deg'],tmp_path,None,
            f.config,pixel,threading.Event(),search,planner,execute=execute,timeout_s=120.)
    assert not f.moves


def test_second_path_failure_is_terminal_and_does_not_repeat_the_second_move(monkeypatch,tmp_path):
    f=independent_fixture(monkeypatch,tmp_path)
    search=pick.BottleTargetSearch()
    geometry,frame,q=f.run(target_search=search)
    def planner(*args):raise pick.PlanningFailure('second view blocked',{'status':'no_feasible_path'})
    with pytest.raises(pick.PlanningFailure,match='second view blocked'):
        pick.plan_bottle_observations(f.arm,geometry,frame,q,tmp_path,None,f.config,None,
            threading.Event(),search,planner,execute=True,timeout_s=120.)
    assert len(f.moves)==1 and f.planned==['observation_2']
