"""Reject mixed-surface depth patches, without trimming motion residuals."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick


@pytest.mark.parametrize('mixed',[False,True])
def test_depth_discontinuity_is_rejected_before_motion_comparison(monkeypatch,mixed):
    guard=pick.guard
    monkeypatch.setattr(guard,'camera',lambda q:np.eye(4))
    depth=np.full((30,30),.12)
    if mixed:depth[8:10,8:13]=.16
    else:depth[8:10,8:13]=.123
    xyz=guard.points_base([[10,10]],depth,np.zeros(6),.05,max_patch_span_m=.01)
    assert bool(np.isfinite(xyz).all()) is not mixed
    # Legacy callers without this visual-only filter remain unchanged.
    assert np.isfinite(guard.points_base([[10,10]],depth,np.zeros(6),.05)).all()


def pair():
    r=Path(__file__).resolve().parents[1]/'results/user_samples/20260912_193008_bottle'
    if not (r/'grasp_view_003.npz').exists():pytest.skip('local RGB-D fixture missing')
    def load(n):
        with np.load(r/(n+'.npz'),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    before=load('grasp_view_002');after=load('grasp_view_003')
    g=json.loads((r/'geometry.json').read_text());pick.upper_object_mask(before,before['joint_deg'],g)
    return before,after,g


def test_recorded_rim_edges_no_longer_produce_false_large_motion():
    before,after,g=pair()
    result=pick.verify_object(before,after,after['joint_deg'],g,allow_tracking=True)
    assert result['passed'] and result['tracking_method']=='sift'
    assert result['depth_filter']['input_points']==16
    assert result['depth_filter']['rejected_points']==2
    assert result['matched_points']==14
    assert result['median_error_mm']<.5 and result['p90_error_mm']<1.
    assert result['limits_mm']=={'median':2.5,'p90':8}


def test_uniform_depth_displacement_remains_a_motion_failure():
    before,after,g=pair()
    after['depth'][after['depth']>0]+=.02
    with pytest.raises(pick.ObjectConsistencyError) as got:
        pick.verify_object(before,after,after['joint_deg'],g,allow_tracking=True)
    assert got.value.vision_evidence['median_error_mm']>15


def test_too_few_clean_patches_never_certify_target():
    before,after,g=pair()
    y,x=np.indices(after['depth'].shape)
    after['depth']=np.where((x+y)%2,.1,.14)
    with pytest.raises(pick.guard.VisualFeatureError) as got:
        pick.guard.vision_check(before,after,after['joint_deg'],g['reference_roi'],feature_contrast=.01)
    assert got.value.vision_evidence['matched_points']==0
    assert got.value.vision_evidence['depth_filter']['rejected_points']==16
