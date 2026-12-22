"""Measured texture ranks poses without granting permission to move."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick
import grasp_visibility as visibility


def feature_model(monkeypatch):
    monkeypatch.setattr(visibility.guard,'CAL',{'T_gripper_camera':np.eye(4).tolist()})
    monkeypatch.setattr(visibility.guard,'K',np.array([[100.,0,100],[0,100.,100],[0,0,1]]))
    monkeypatch.setattr(visibility.guard,'D',np.zeros(5))
    y,x=np.mgrid[-.2:.21:.1,-.2:.21:.1]
    points=np.c_[x.ravel(),y.ravel(),np.full(x.size,.5)]
    return {'points':points,'normals':np.tile([0.,0.,-1.],(len(points),1)),
            'shape':(200,200),'initial_camera_axis':np.array([0,0,1.])}


def test_in_frame_back_surface_is_not_counted_as_visible(monkeypatch):
    model=feature_model(monkeypatch)
    front=np.eye(4);back=np.diag([-1.,1.,-1.,1.]);back[2,3]=1
    assert visibility.visibility_at(model,front)['predicted_visible_points']==25
    assert visibility.visibility_at(model,back)['predicted_visible_points']==0
    front[0,3]=3
    assert visibility.visibility_at(model,front)['predicted_visible_points']==0


def test_ranking_prefers_retained_texture_not_original_pitch_order(monkeypatch):
    model=feature_model(monkeypatch)
    monkeypatch.setattr(visibility,'reference_features',lambda *a:(model,{'status':'enabled'}))
    hidden=np.diag([-1.,1.,-1.,1.]);hidden[2,3]=1
    candidates=[{'T_base_flange':hidden,'pitch_deg':55},{'T_base_flange':np.eye(4),'pitch_deg':25}]
    ranked,report=visibility.rank_candidates(candidates,{}, {},{'grasp_standoff_m':0.})
    assert ranked[0]['pitch_deg']==25
    assert ranked[0]['visibility_prediction']['minimum_predicted_visible_points']==25
    assert ranked[1]['visibility_prediction']['minimum_predicted_visible_points']==0
    assert ranked[0]['visibility_prediction']['prediction_only'] is True
    assert candidates[0]['pitch_deg']==55  # Do not mutate the source candidates.


def test_missing_measured_depth_does_not_manufacture_visibility():
    model,report=visibility.reference_features({}, {})
    assert model is None and report['status']=='unavailable'
