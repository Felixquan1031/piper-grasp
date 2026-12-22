"""Replay the 2026-11-03 geometry/recovery failure; never access hardware."""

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


def recorded_target(name,target_id):
    run=ROOT/'results/user_samples'/name
    if not (run/'observed.npz').is_file():
        pytest.skip('recorded RGB-D fixture unavailable')
    with np.load(run/'observed.npz',allow_pickle=False) as archive:
        frame={key:archive[key].copy() for key in archive.files}
    network=json.loads((run/'network/network.json').read_text())
    network['masks_path']=str(run/'network/masks.npz')
    target=next(obj for obj in network['objects'] if str(obj['id'])==target_id)
    with np.load(network['masks_path'],allow_pickle=False) as archive:
        mask=archive[target['mask_key']].copy()
    return frame,network,target,mask


def measure(frame,target,mask):
    return perception.measure_scene(frame,pick.guard.camera(frame['joint_deg']),
        [{'bbox':target['bbox'],'confidence':target['score']}],object_mask=mask,
        require_body_coverage=False,require_fit_quality=False,
        verified_height_bounds_m=[.160,.180])


def test_depth_component_bounds_do_not_crop_the_recorded_rgb_silhouette():
    frame,_,target,mask=recorded_target('20261103_174142_bottle','2')
    result=measure(frame,target,mask)
    failure=result['rejected'][0]
    assert failure['reason_code']=='silhouette_depth_inconsistent'
    diagnostics=failure['diagnostics']
    mask_rows=np.flatnonzero(mask.any(axis=1))
    assert diagnostics['rgb_row_bounds_px']==[int(mask_rows[0]),int(mask_rows[-1])]
    assert diagnostics['depth_component_bbox_px'][3]<diagnostics['rgb_row_bounds_px'][1]
    # The remaining measured RGB/depth discrepancy must still reject the fit.
    assert not result['objects'] and diagnostics['silhouette_rms_mm']>1.8


def test_recorded_geometry_failures_request_independent_second_view_after_first_view_exhausted(monkeypatch,tmp_path):
    frame,network,target,_=recorded_target('20261103_174142_bottle','2')
    client=SimpleNamespace(analyze=lambda *args:network,analyze_bottle=lambda *args:network)
    config=pick.load_config(pick.CONFIG)
    search=pick.BottleTargetSearch()
    calls=[]
    monkeypatch.setattr(pick,'publish',lambda *args,**kwargs:None)

    def recover(arm,error,run,client,config,stop,**kwargs):
        calls.append(error)
        assert isinstance(error,pick.BottleSelectionError)
        assert kwargs['target_search'] is search and search.index==1
        assert kwargs['observation_frame'] is frame
        assert [row['id'] for row in error.selection_report['attempts']]==['2','1']
        assert config['bottle_active_perception']['observation_joint_deg']==[
            -31.054,41.055,-52.400,-2.133,12.847,2.257]
        return {'offline_observation_requested':True},frame,frame['joint_deg']

    monkeypatch.setattr(pick,'recover_bottle_geometry',recover)
    result=pick.recognize_with_view_retry(SimpleNamespace(),frame,frame['joint_deg'],tmp_path,
        client,config,None,threading.Event(),execute=True,target_search=search)
    assert result[0]['offline_observation_requested'] and len(calls)==1
    assert not search.recover_geometry_before_next_target
    assert '深度碎片不在同一瓶体柱形包络内' in str(calls[0])


def test_sparse_recorded_axis_is_uncertain_instead_of_proven_unsupported():
    frame,_,target,mask=recorded_target('20261103_174142_bottle','1')
    result=measure(frame,target,mask)
    failure=result['rejected'][0]
    assert not result['objects']
    assert failure['reason_code']=='body_fit_uncertain' and failure['retryable']
    assert failure['diagnostics']['axis_evidence_sufficient'] is False
    assert failure['diagnostics']['body_points']==47
    assert failure['diagnostics']['axis_tilt_deg']>failure['diagnostics']['maximum_axis_tilt_deg']
    assert perception.geometry_observation_retryable(result['rejected'])


@pytest.mark.parametrize('name,target_id',[
    ('20261103_174056_bottle','2'),('20261103_171142_bottle','2')])
def test_previously_successful_recordings_still_pass(name,target_id):
    frame,_,target,mask=recorded_target(name,target_id)
    result=measure(frame,target,mask)
    assert len(result['objects'])==1,result['rejected']
    geometry=result['objects'][0]
    assert geometry['silhouette_rms_mm']<=1.8
    assert geometry['grip_band_evidence']
