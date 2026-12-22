"""Partial bag visibility uses local measured straps, without device access."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import bag_pick as bag


def detected_bag(complete=False):
    return {'id':'1','category':'takeout_bag','bbox':[15,0,85,89],
            'mask_key':'bag','mask_score':.99,'frame_complete':complete,'parts':[]}


def test_cropped_bag_remains_a_target():
    obj=detected_bag()
    assert bag.select_bag([obj],None,(100,100)) is obj


def test_cropped_target_is_not_ignored_in_favour_of_a_different_complete_bag():
    first=detected_bag();second={**detected_bag(True),'id':'2','bbox':[90,0,150,89]}
    with pytest.raises(RuntimeError,match='多只外卖袋'):
        bag.select_bag([first,second],None,(100,160))
    assert bag.select_bag([first,second],[40,40],(100,160)) is first


def test_ambiguous_detection_is_reported_as_classification_instead_of_cropping():
    obj={**detected_bag(),'category':'ambiguous'}
    with pytest.raises(RuntimeError,match='检测类别不明确') as error:
        bag.select_bag([obj],None,(100,100))
    assert '完整入画' not in str(error.value)


@pytest.mark.parametrize('side',['top','bottom','left','right'])
def test_cropped_strap_uses_visible_interior_for_original_contour_radius(side):
    mask=np.zeros((120,120),bool)
    if side=='top':mask[:100,50:62]=True
    if side=='bottom':mask[20:,50:62]=True
    if side=='left':mask[50:62,:100]=True
    if side=='right':mask[50:62,20:]=True
    points=bag.handle_pixels({'depth':np.full(mask.shape,.4)},mask)
    assert points
    radius=bag.HANDLE_CONTOUR_RADIUS_PX
    for x,y in points:
        assert {'top':y>=radius,'bottom':y<120-radius,
                'left':x>=radius,'right':x<120-radius}[side]


def test_complete_handle_near_edge_keeps_original_sampling_region():
    mask=np.zeros((100,100),bool);mask[2:45,30:40]=True
    assert bag.handle_sampling_region(mask).all()
    assert bag.handle_pixels({'depth':np.full(mask.shape,.4)},mask,[35,5])==[[35,5]]


def test_cropped_explicit_pixel_has_no_silent_fallback():
    mask=np.zeros((100,100),bool);mask[:80,30:40]=True
    assert bag.handle_pixels({'depth':np.full(mask.shape,.4)},mask,[35,5])==[]
    assert bag.handle_pixels({'depth':np.full(mask.shape,.4)},mask,[35,40])==[[35,40]]


def test_candidate_offsets_do_not_return_to_cut_image_boundary(monkeypatch):
    mask=np.zeros((100,100),bool);mask[:80,40:70]=True
    seen=[]
    monkeypatch.setattr(bag,'handle_pixels',lambda *args:[[55,25]])
    def surface(frame,mask,T,category,score,xy):
        seen.append(xy)
        if xy==[55,25]:raise RuntimeError('try neighbouring measured patch')
        return {'pixel':xy}
    monkeypatch.setattr(bag,'surface_candidate',surface)
    candidates,_=bag.measured_handle_candidates({},mask,np.eye(4),.99)
    assert candidates and len(seen)>1
    assert all(y>=bag.HANDLE_CONTOUR_RADIUS_PX for x,y in seen)


@pytest.mark.parametrize('crop',['crown','bottom'])
def test_partial_rgbd_view_measures_real_strap_and_body_to_support_plane(monkeypatch,crop):
    shape=(100,100);depth=np.full(shape,.9,np.float32)
    body=np.zeros(shape,bool);body[45:90,15:85]=True;depth[body]=.46
    handle=np.zeros(shape,bool)
    handle[10:16,30:70]=True;handle[16:45,30:38]=True;handle[16:45,62:70]=True
    if crop=='crown':
        handle[:16,30:38]=True;handle[:16,62:70]=True
        handle[10:16,38:62]=False
    depth[handle]=.38
    raw_handle=np.zeros(shape,bool);raw_handle[0 if crop=='crown' else 10:45,30:70]=True
    masks={'bag':body|raw_handle,'handle':raw_handle}
    obj=detected_bag();obj['parts']=[{'kind':'handle_material','bbox':[30,0 if crop=='crown' else 10,70,45],
                                   'mask_key':'handle','mask_score':.99,'score':.99}]
    if crop=='bottom':
        depth=depth[:75];masks={key:value[:75] for key,value in masks.items()};obj['bbox'][3]=74
    frame={'depth':depth,'joint_deg':np.zeros(6),'timestamp_s':np.array(1.),
           'camera_matrix':np.array([[500.,0.,50.],[0.,500.,50.],[0.,0.,1.]]),
           'distortion':np.zeros(5)}
    transform=np.diag([1.,-1.,-1.,1.]);transform[:3,3]=[.4,0.,.8]
    monkeypatch.setattr(bag.guard,'camera',lambda q:transform)
    config=bag.load_config(bag.CONFIG)
    g,mask=bag.measure_handle(frame,{'objects':[obj]},copy.deepcopy(masks),None,config)
    assert len(g['grasp_candidates'])>0
    assert g['bag_visibility']['frame_complete'] is False
    assert g['bag_visibility']['full_silhouette_required'] is False
    assert g['visible_strap_width_m']>=.004
    if crop=='crown':
        assert all(item['pixel'][1]>=bag.HANDLE_CONTOUR_RADIUS_PX for item in g['grasp_candidates'])
    assert g['body_lower_m'][2]<g['body_upper_m'][2]
    assert all(point[2]>.4 for point in g['handle_points_m'])
    assert not mask[20:40,45:55].any()
