"""Regression checks for the recorded mask/geometry failure; no hardware access."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick
import bottle_perception
from visualization import depth_image,draw_detection,Viewer


def test_recognition_passes_selected_sam_mask_to_geometry(monkeypatch,tmp_path):
    mask=np.zeros((60,80),bool);mask[10:55,20:50]=True
    masks=tmp_path/'masks.npz';np.savez(masks,target=mask)
    obj={'category':'bottle','bbox':[20,10,50,55],'mask_key':'target','mask_score':.99,'score':.4}
    client=SimpleNamespace(analyze=lambda *args:{'objects':[obj],'masks_path':str(masks)})
    captured={}
    def measure(*args,object_mask):
        captured['mask']=object_mask
        return {'objects':[],'rejected':[{'reason':'test cap rejection'}]}
    monkeypatch.setattr(bottle_pick,'measure_scene',measure)
    monkeypatch.setattr(bottle_pick,'save_frame',lambda *args:None)
    monkeypatch.setattr(bottle_pick.guard,'camera',lambda q:np.eye(4))
    frame={'color':np.zeros((60,80,3),np.uint8),'joint_deg':np.zeros(6)}
    with pytest.raises(RuntimeError,match='test cap rejection'):
        bottle_pick.recognize(frame,tmp_path,client,{},None,threading.Event())
    assert np.array_equal(captured['mask'],mask)
    assert (tmp_path/'detection.png').exists()  # Available even when geometry fails.


@pytest.mark.parametrize('n,masked,stable,minimum',[
    (200,160,100,112),  # Plenty of background cannot replace target depth.
    (120,100,79,80),    # A high retention ratio cannot bypass the absolute floor.
    (220,200,139,140),  # Just below 70%, despite having more than 80 points.
])
def test_geometry_filters_mask_and_temporally_unstable_pixels(monkeypatch,n,masked,stable,minimum):
    points=np.c_[np.full(n,.3),np.zeros(n),np.full(n,.1)]
    uv=np.c_[np.arange(n),np.zeros(n,dtype=int)]
    frame={'depth':np.ones((1,n)),'depth_consensus_m':np.ones((1,n))}
    frame['depth_consensus_m'][0,stable:]=0
    mask=np.zeros((1,n),bool);mask[0,:masked]=True
    monkeypatch.setattr(bottle_perception,'cloud_from_frame',lambda *args:(points,uv))
    monkeypatch.setattr(bottle_perception,'fit_table',lambda p:{'normal':[0,0,1],'offset':0})
    monkeypatch.setattr(bottle_perception,'fit_bottle',
                        lambda *args:pytest.fail('insufficient depth reached cylinder fitting'))
    with pytest.raises(bottle_perception.BottleGeometryError,match='没有可靠') as caught:
        bottle_perception.measure_scene(frame,np.eye(4),object_mask=mask)
    assert caught.value.reason_code=='target_depth_insufficient'
    assert caught.value.diagnostics['minimum_points']==minimum
    assert caught.value.diagnostics['mask_filter']['target_stable_points']==stable
    with pytest.raises(ValueError,match='尺寸'):
        bottle_perception.measure_scene(frame,np.eye(4),object_mask=np.ones((2,2),bool))


def test_saved_nonplanar_lid_uses_independent_rim_measurement():
    run=ROOT/'results/user_samples/20260912_134409_bottle'
    if not (run/'observed.npz').exists():pytest.skip('local recorded RGB-D fixture not installed')
    with np.load(run/'observed.npz') as z:frame={k:z[k] for k in z.files}
    network=json.loads((run/'network/network.json').read_text());obj=network['objects'][0]
    with np.load(run/'network/masks.npz') as z:mask=z[obj['mask_key']]
    result=bottle_perception.measure_scene(frame,bottle_pick.guard.camera(frame['joint_deg']),
        [{'bbox':obj['bbox'],'confidence':obj['score']}],object_mask=mask)
    assert len(result['objects'])==1 and result['rejected']==[]
    stats=result['mask_filter'];assert 150<stats['target_stable_points']<stats['target_mask_points']<stats['workspace_points']
    g=result['objects'][0];d=g['silhouette_diagnostics']
    assert d['silhouette_rms_mm']<1.5 and d['depth_agreement_fraction']>.95
    assert g['cap_scatter_mm']>3  # Old planar-lid assumption still does not fit.
    top=g['height_estimation'];assert top['method']=='rgb_round_rim_with_depth_support'
    assert .145<g['height_m']<.156 and top['rim_rms_mm']<1.5
    assert top['depth_points']>=30 and g['collision_height_m']>g['height_m']


def test_depth_display_marks_missing_measurements_black():
    depth=np.array([[0,np.nan,.2,.7,1.3]])
    picture=depth_image(depth)
    assert picture.shape==(1,5,3)
    assert not picture[0,[0,1,4]].any()
    assert picture[0,2:4].any() and not np.array_equal(picture[0,2],picture[0,3])


def test_headless_viewer_never_spawns(monkeypatch,tmp_path):
    monkeypatch.setattr('subprocess.Popen',lambda *a,**kw:pytest.fail('unexpected viewer process'))
    viewer=Viewer(tmp_path,threading.Event(),enabled=False)
    viewer.start();viewer.finish()
    assert not (tmp_path/'viewer_ready.json').exists()
