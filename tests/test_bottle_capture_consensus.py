import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick as pick


def frame(span=0,motion=(.2,.4),q=None):
    return {
        'joint_span_mdeg':np.array([0,0,0,0,0,span],float),
        'capture_image_motion_px':np.array(motion,float),
        'joint_deg':np.zeros(6) if q is None else np.asarray(q,float),
    }


def geometry(radius=.028,axis=(0.,0.,1.),bottom=(.4,0.,0.),height=.17):
    return {'radius_m':radius,'axis':list(axis),'bottom_center_m':list(bottom),
            'height_m':height,'body_rms_mm':1.0}


def test_bottle_capture_rejects_borderline_motion():
    assert pick.validate_bottle_capture_frame(frame(),{},require_metadata=True)['status']=='accepted'
    with pytest.raises(pick.BottleCaptureUnstableError) as error:
        pick.validate_bottle_capture_frame(frame(span=321),{},require_metadata=True)
    assert 'j6_span' in error.value.report['violations']
    with pytest.raises(pick.BottleCaptureUnstableError) as error:
        pick.validate_bottle_capture_frame(frame(motion=(.51,.91)),{},require_metadata=True)
    assert set(error.value.report['violations'])=={'image_median','image_p90'}


def test_same_view_geometry_consensus_accepts_small_variation():
    report=pick.bottle_geometry_consensus([
        geometry(radius=.02800,bottom=(.4,0.,0.)),
        geometry(radius=.02845,bottom=(.4005,.0003,.0002)),
    ],{})
    assert report['frame_count']==2
    assert report['radius_spread_mm']==pytest.approx(.45)


def test_same_view_geometry_consensus_rejects_inconsistent_radius():
    with pytest.raises(pick.BottleGeometryError,match='多帧瓶身几何不一致'):
        pick.bottle_geometry_consensus([
            geometry(radius=.02800),geometry(radius=.02920)
        ],{})


def test_capture_observation_set_retries_until_two_stable_frames(tmp_path):
    q=np.zeros(6)
    bad=frame(span=399,motion=(.4,1.1),q=q)
    good1=frame(q=q);good2=frame(q=q)
    frames=iter([(good1,q.copy()),(good2,q.copy())])
    arm=SimpleNamespace(run=tmp_path,cancel_check=lambda:None,wait=lambda _:None,
                        capture=lambda:next(frames))
    primary,extra,actual,report=pick.capture_bottle_observation_set(
        arm,bad,q,{'bottle_capture':{'stability_gate_enabled':True}},SimpleNamespace(is_set=lambda:False))
    assert primary is good1 and len(extra)==1
    assert actual.tolist()==q.tolist()
    assert report['required_frames']==report['accepted_frames']==2
    assert report['attempts'][0]['violations']==['j6_span','image_p90']
