"""Foreground association after metric target verification; no hardware."""
import json
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick
import common


def scene(monkeypatch,second_size=14,roi=None):
    mask=np.zeros((120,220),bool)
    mask[10:90,10:90]=True
    mask[15:15+second_size,110:110+second_size]=True
    y,x=np.where(mask);uv=np.c_[x,y]
    points=np.c_[np.zeros(len(x)),np.zeros(len(x)),np.full(len(x),.1)]
    monkeypatch.setattr(pick,'masked_cloud',lambda *a:(points,uv,1.))
    monkeypatch.setattr(pick.guard,'camera',lambda *a:np.eye(4))
    frame={'depth':np.ones(mask.shape),'depth_consensus_m':np.ones(mask.shape)}
    g={'axis':[0,0,1],'bottom_center_m':[0,0,0],'height_m':.15,'radius_m':.028,
       'reference_roi':roi or [0,0,220,120]}
    return frame,g


def test_small_depth_island_does_not_erase_dominant_target(monkeypatch):
    f,g=scene(monkeypatch)
    report=pick.refresh_approach_mask(f,np.zeros(6),g)
    assert len(report['components'])==2 and report['dominant_overlap_fraction']>.95
    assert f['can_mask'][30,30] and not f['can_mask'][20,115]
    assert g['reference_roi']==[11,11,89,89]


def test_comparable_foregrounds_remain_ambiguous(monkeypatch):
    f,g=scene(monkeypatch,second_size=60)
    with pytest.raises(pick.ObjectAssociationError) as got:pick.refresh_approach_mask(f,np.zeros(6),g)
    assert len(got.value.association_evidence['components'])==2
    assert 'can_mask' not in f and g['reference_roi']==[0,0,220,120]


def test_large_unassociated_blob_cannot_win_by_global_area(monkeypatch):
    f,g=scene(monkeypatch,second_size=30,roi=[110,15,140,45])
    report=pick.refresh_approach_mask(f,np.zeros(6),g)
    assert report['dominant_overlap_fraction']==1.
    assert f['can_mask'][20,120] and not f['can_mask'][30,30]


def test_tiny_overlap_does_not_authorize_whole_component(monkeypatch):
    f,g=scene(monkeypatch,roi=[80,80,86,86])
    with pytest.raises(pick.ObjectAssociationError) as got:pick.refresh_approach_mask(f,np.zeros(6),g)
    assert got.value.association_evidence['total_overlap_px']==36


def test_recorded_depth_split_now_associates_after_visual_check():
    r=Path(__file__).resolve().parents[1]/'results/user_samples/20260912_192408_bottle'
    if not (r/'pregrasp_view_030.npz').exists():pytest.skip('local RGB-D fixture missing')
    def load(name):
        with np.load(r/(name+'.npz'),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    g=json.loads((r/'geometry.json').read_text())
    events=[json.loads(l) for l in (r/'events.jsonl').read_text().splitlines()]
    bounds=np.rint([e for e in events if e['phase']=='approach_verified'][-1]['vision']['feature_bounds_px']).astype(int)
    g['reference_roi']=[*bounds[:2],*(bounds[2:]+1)]
    before=load('pregrasp_view_029');pick.refresh_approach_mask(before,before['joint_deg'],g)
    after=load('pregrasp_view_030')
    vision=pick.verify_object(before,after,after['joint_deg'],g,allow_tracking=True)
    report=pick.refresh_approach_mask(after,after['joint_deg'],g)
    assert vision['passed'] and vision['matched_points']>=20
    assert len(report['components'])==2 and report['dominant_overlap_fraction']>.98
    assert report['components'][0]['overlap_px']>10000
