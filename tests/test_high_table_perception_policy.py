"""High-table perception tests using synthetic RGB-D data only."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_high_table_start as ht


def test_compare_each_distinct_group_once(monkeypatch):
    calls=[]
    gate=dict(bottle_capture=dict(max_image_motion_median_px=.5,max_image_motion_p90_px=.9))
    def flow(first,current):
        calls.append((first.item(),current.item()))
        return dict(median_px=.3,p90_px=1. if current.item()==4 else .6)
    monkeypatch.setattr(ht.bp,'stationary_image_check',flow)
    frames=[dict(color=np.array([i])) for i in (1,2,3,3)]
    ht.check_capture_motion(frames,gate)
    assert calls==[(1,2),(1,3)]
    frames[-1]['color'][0]=4
    with pytest.raises(RuntimeError,match='静止图像'):
        ht.check_capture_motion(frames,gate)
    assert calls[-1]==(1,4)


def test_high_table_uses_configured_opening_policy():
    config=dict(actual_max_opening_m=.070,opening_margin_m=.012,
                bottle_opening_policy='maximum_opening_checked_sweep')
    bottle=dict(radius_m=.02925)
    ht.check_opening(bottle,config)
    assert bottle['required_opening_m']==ht.LOW
    with pytest.raises(RuntimeError,match='开度不足'):
        ht.check_opening(dict(radius_m=ht.LOW/2),config)
    with pytest.raises(RuntimeError,match='开度不足'):
        ht.check_opening(bottle,dict(config,bottle_opening_policy='diameter_plus_margin'))


@pytest.fixture
def edge(monkeypatch):
    monkeypatch.setattr(ht.bp.guard,'camera',lambda q:np.eye(4))
    g=dict(bottom_center_m=[0.,0.,.2],axis=[0.,0.,1.],radius_m=.027,collision_height_m=.18)
    points=np.tile([.04,0.,.28],(12,1))
    frame=dict(camera_matrix=np.array([[700.,0,424],[0,700.,265],[0,0,1.]]),
               distortion=np.zeros(5),joint_deg=np.zeros(6),
               color=np.full((530,848,3),225,np.uint8),depth=np.zeros((530,848)))
    frame['depth'][263:268,522:527]=.48
    return g,dict(points=points,vertices=points),frame


def resolve(tmp_path,g,part,frames,**kwargs):
    ht.resolve_components(tmp_path,g,dict(surface_components=[part]),frames,np.eye(3),
                          np.zeros(3),**kwargs)
    return json.loads((tmp_path/'surface_review.json').read_text())[0]


def test_projection_reused_only_for_a_confirmed_match(monkeypatch,tmp_path,edge):
    g,part,fr=edge
    key=ht.component_key(part)
    for single,reviewed in [(False,{key}),(True,set())]:
        assert resolve(tmp_path,g,part,[fr]*3,single=single,reviewed=reviewed)['category']=='separate_solid'
        assert len(g['surface_components'])==1
    calls=[]
    def camera(q):
        calls.append(q)
        return np.eye(4)
    monkeypatch.setattr(ht.bp.guard,'camera',camera)
    result=resolve(tmp_path,g,part,[fr]*3,single=True,reviewed={key})
    assert result['category']=='operator_verified_white_background'
    assert len(calls)==3
    assert result['median_background_fraction']==[1.,1.,1.]
    assert not g['surface_components']


def test_reviewed_speck_still_needs_valid_depth(tmp_path,edge):
    g,part,fr=edge
    part.update(reviewed_edge=True)
    part['points'][:]=[.035,0.,.34]
    for depth in (0.,np.nan,.34):
        fr['depth'][:]=depth
        result=resolve(tmp_path,g,part,[fr]*3,single=True)
        assert result['category']=='separate_solid'
    fr['depth'][:]=0
    fr['depth'][263:268,494:499]=.5
    assert resolve(tmp_path,g,part,[fr]*3,single=True)['category']=='reviewed_bottle_edge_speck'


def test_raw_edge_rejects_incomplete_groups_and_persistent_returns(tmp_path,edge):
    g,part,fr=edge
    key=ht.component_key(part)
    frames=[dict(fr,_depth_series=[fr['depth']]*11) for _ in range(3)]
    def run():
        return resolve(tmp_path,g,part,frames,single=True,reviewed={key})
    assert run()['category']=='operator_verified_white_background'
    frames[0]['_depth_series'].pop()
    assert run()['category']=='separate_solid'
    blank=np.zeros_like(fr['depth'])
    frames[0]['_depth_series']=[blank]*11
    assert run()['category']=='separate_solid'
    obstacle=fr['depth'].copy()
    obstacle[264,524]=.27
    for frame in frames[:2]:
        frame['_depth_series']=[obstacle]*6+[fr['depth']]*5
    result=run()
    assert result['category']=='separate_solid'
    assert result['repeated_groups']>0
    with pytest.raises(RuntimeError,match='缺少独立'):
        resolve(tmp_path,g,part,frames[:2],single=True,reviewed={key})
