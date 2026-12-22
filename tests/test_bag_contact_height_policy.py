"""Bag contacts retain measured geometry regardless of body-top height; no devices."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import bag_pick
import gbag


def scene(contact_gaps):
    shape=(100,100*len(contact_gaps))
    depth=np.full(shape,.9)
    body=np.zeros(shape,bool);body[45:90,15:shape[1]-15]=True
    depth[body]=.46
    whole=body.copy();masks={};parts=[]
    for index,gap in enumerate(contact_gaps):
        offset=100*index
        handle=np.zeros(shape,bool)
        handle[10:16,30+offset:70+offset]=True
        handle[16:45,30+offset:38+offset]=True
        handle[16:45,62+offset:70+offset]=True
        depth[handle]=.46-gap
        whole|=handle
        key='handle_'+str(index);masks[key]=handle
        parts.append({'kind':'handle_material','mask_key':key,'score':.99,
                      'mask_score':.99,'bbox':[30+offset,10,70+offset,45]})
    masks['bag']=whole
    obj={'id':'1','category':'takeout_bag','frame_complete':True,
         'bbox':[15,10,shape[1]-15,90],'mask_key':'bag','mask_score':.99,'parts':parts}
    frame={'color':np.zeros((*shape,3),np.uint8),'depth':depth,
           'camera_matrix':np.array([[500.,0.,shape[1]/2],[0.,500.,50.],[0.,0.,1.]]),
           'distortion':np.zeros(5),'joint_deg':np.zeros(6),'timestamp_s':1.}
    return frame,{'objects':[obj]},masks


def measure(module,monkeypatch,gaps):
    transform=np.diag([1.,-1.,-1.,1.]);transform[:3,3]=[.4,0.,.8]
    monkeypatch.setattr(module.guard,'camera',lambda q:transform)
    frame,network,masks=scene(gaps)
    return module.measure_handle(frame,network,masks,None,module.load_config(module.CONFIG))[0]


@pytest.mark.parametrize('module',[bag_pick,gbag],ids=['bag_pick','gbag'])
@pytest.mark.parametrize('gap',[-.020,0.,.014,.015,.020])
def test_body_top_gap_is_diagnostic_and_does_not_block_contact(module,monkeypatch,gap):
    geometry=measure(module,monkeypatch,[gap])
    assert geometry['contact_surface_m'][2]-geometry['body_upper_m'][2]==pytest.approx(gap)
    assert geometry['handle_body_separation']['contact_above_body_m']==pytest.approx(gap)
    assert geometry['handle_body_separation']['contact_height_check_enabled'] is False
    assert geometry['grasp_candidates']


@pytest.mark.parametrize('module',[bag_pick,gbag],ids=['bag_pick','gbag'])
def test_candidate_pool_keeps_lower_contacts_when_high_contact_also_exists(module,monkeypatch):
    geometry=measure(module,monkeypatch,[.040,.010])
    assert geometry['contact_surface_m'][2]-geometry['body_upper_m'][2]==pytest.approx(.040)
    assert {row['mask_key'] for row in geometry['grasp_candidates']}=={'handle_0','handle_1'}
    assert any(row['contact_surface_m'][2]<geometry['body_upper_m'][2]+.015
               for row in geometry['grasp_candidates'])


def test_handle_half_uses_the_measured_cloud_height():
    low = {'contact_surface_m': [.4, 0., .27], 'pixel': [20, 5]}
    high = {'contact_surface_m': [.4, 0., .32], 'pixel': [20, 90]}
    geometry = {'handle_points_m': [[.4, 0., .20], [.4, 0., .40]]}
    midpoint, upper, lower = bag_pick.group_candidates_by_handle_height(
        geometry, [low, high], lambda item: item['contact_surface_m'])
    assert midpoint == pytest.approx(.30)
    assert upper == [high]
    assert lower == [low]
