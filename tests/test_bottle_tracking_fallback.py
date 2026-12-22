"""Sparse SIFT recovery with independent strict RGB-D acceptance."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick as pick


def recorded_pair():
    r=ROOT/'results/user_samples/20260912_173504_bottle'
    if not (r/'pregrasp_view_025.npz').exists():pytest.skip('local RGB-D regression fixture not installed')
    frames=[]
    for i in (24,25):
        with np.load(r/f'pregrasp_view_{i:03}.npz',allow_pickle=False) as z:frames.append({k:z[k].copy() for k in z.files})
    g=json.loads((r/'geometry.json').read_text())
    row=json.loads((r/'pregrasp_visual_progress.json').read_text())['steps'][-1]['vision']
    bounds=np.rint(row['feature_bounds_px']).astype(int)
    g['reference_roi']=[int(bounds[0]),int(bounds[1]),int(bounds[2]+1),int(bounds[3]+1)]
    pick.refresh_approach_mask(frames[0],frames[0]['joint_deg'],g)
    return *frames,g


def test_actual_sparse_transition_passes_with_strict_tracking():
    before,after,g=recorded_pair()
    with pytest.raises(pick.guard.VisualFeatureError) as error:
        pick.guard.vision_check(before,after,after['joint_deg'],g['reference_roi'],feature_contrast=.01)
    assert error.value.vision_evidence['stage']=='SIFT 几何筛选后'
    assert error.value.vision_evidence['matched_points']==11
    result=pick.verify_object(before,after,after['joint_deg'],g,allow_tracking=True)
    assert result['tracking_method']=='optical_flow' and result['matched_points']>=20
    assert result['median_error_mm']<=2.5 and result['p90_error_mm']<=8 and result['passed']
    pick.refresh_approach_mask(after,after['joint_deg'],g)


def test_tracking_does_not_fill_missing_depth():
    before,after,g=recorded_pair();after['depth_consensus_m'][:]=0
    with pytest.raises(pick.guard.VisualFeatureError,match='深度筛选后'):
        pick.guard.optical_flow_check(before,after,after['joint_deg'],g['reference_roi'])


def test_tracking_still_rejects_inconsistent_target_depth():
    before,after,g=recorded_pair()
    after['depth_consensus_m'][after['depth_consensus_m']>0]+=.01
    with pytest.raises(pick.ObjectConsistencyError):
        pick.verify_object(before,after,after['joint_deg'],g,allow_tracking=True)


def test_tracking_cannot_bridge_a_large_joint_move():
    with pytest.raises(RuntimeError,match='相邻 2°'):
        pick.guard.optical_flow_check({'joint_deg':np.zeros(6)}, {},[0,5,0,0,0,0],[0,0,10,10])


@pytest.mark.parametrize('failure',['metric','geometry','disabled'])
def test_fallback_is_not_used_to_override_failed_consistency(monkeypatch,failure):
    def sift(*a,**kw):
        if failure=='geometry':raise RuntimeError('Can feature geometry inconsistent')
        if failure=='disabled':raise pick.guard.VisualFeatureError('SIFT 几何筛选后',11,12)
        return {'passed':True,'median_error_mm':2.75,'p90_error_mm':3.48,'matched_points':73}
    monkeypatch.setattr(pick.guard,'vision_check',sift)
    def forbidden(*a):pytest.fail('fallback must not run')
    monkeypatch.setattr(pick.guard,'optical_flow_check',forbidden)
    with pytest.raises(RuntimeError):
        pick.verify_object({}, {},np.zeros(6),{'reference_roi':[0,0,20,20]},allow_tracking=failure!='disabled')
