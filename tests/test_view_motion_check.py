import sys
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from view_motion_check import check_view_motion


@pytest.fixture
def recorded_pair():
    directory=ROOT/'results/desktop_grasp/view_20260912_123811_70e75b'
    if not (directory/'after.npz').exists():pytest.skip('local commissioning recording not present')
    pair=[]
    for name in ('before','after'):
        with np.load(directory/(name+'.npz')) as data:pair.append({k:data[k] for k in data.files})
    return pair


def test_real_motion_agrees_with_independent_image_depth(recorded_pair):
    a,b=recorded_pair
    result=check_view_motion(a,b,b['joint_deg'])
    assert result['passed'] and result['matched_points']>=20


def test_unchanged_image_cannot_validate_changed_joint_feedback(recorded_pair):
    a,b=recorded_pair
    with pytest.raises(RuntimeError):check_view_motion(a,a,b['joint_deg'])


def test_movement_with_wrong_joint_feedback_is_rejected(recorded_pair):
    a,b=recorded_pair
    with pytest.raises(RuntimeError):check_view_motion(a,b,a['joint_deg'])


def test_blank_scene_cannot_be_called_verified(recorded_pair):
    a,b=recorded_pair
    blank={**a,'color':np.zeros_like(a['color'])}
    with pytest.raises(RuntimeError):check_view_motion(blank,b,b['joint_deg'])
