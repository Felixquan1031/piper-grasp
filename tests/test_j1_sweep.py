"""The separately authorized 30-degree command cannot become general motion."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from j1_sweep_test import sweep_target
from joint_response_probe import check_corridor,plan_probe


def test_thirty_degree_target_changes_only_j1():
    q=np.array([0.,0,0,0,-9.567,0]);target=sweep_target(q)
    assert np.allclose(target,[30,0,0,0,-9.567,0])
    for p in np.linspace(q,target,121):check_corridor(p,q,target,1)
    for bad in ([30.21,0,0,0,-9.567,0],[10,.21,0,0,-9.567,0]):
        with pytest.raises((ValueError,RuntimeError)):check_corridor(bad,q,target,1)


@pytest.mark.parametrize('q',[[30,0,0,0,-9.567,0],[0,1,0,0,-9.567,0],[0,0,0,0,-41,0]])
def test_sweep_cannot_repeat_or_start_from_unchecked_pose(q):
    with pytest.raises(RuntimeError):sweep_target(q)


def test_large_path_rejects_reverse_or_other_joint_before_depth_access():
    q=np.array([0.,0,0,0,-9.567,0])
    for target in (q+[0,30,0,0,0,0],q+[-30,0,0,0,0,0],q+[30,.1,0,0,0,0]):
        with pytest.raises(RuntimeError):plan_probe({'joint_deg':q},target,j1_sweep=True)
