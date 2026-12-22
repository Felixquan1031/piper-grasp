import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from grasp_depth import depth_support


def test_intermittent_near_outlier_is_not_a_surface():
    frames=[{'depth':np.array([[d]])} for d in [.07,.3,.071,.3,0.]]
    result=depth_support(frames)
    assert result['depth_consensus_m'][0,0]==0
    assert result['depth_support_count'][0,0]<4


def test_real_near_obstacle_is_retained_with_four_independent_measurements():
    frames=[{'depth':np.array([[d]])} for d in [.070,.071,.069,.070,0.]]
    result=depth_support(frames)
    assert result['depth_consensus_m'][0,0]==pytest.approx(.070)
    assert result['depth_support_count'][0,0]==4


def test_depth_holes_and_invalid_values_are_not_filled():
    frames=[{'depth':np.array([[v,.3,.7]])} for v in [0.,np.nan,np.inf,-.1,2.]]
    result=depth_support(frames)
    assert result['depth_consensus_m'][0,0]==0
    assert np.allclose(result['depth_consensus_m'][0,1:],[.3,.7])
    assert result['depth_support_count'][0,0]==0
