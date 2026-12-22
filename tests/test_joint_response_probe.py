"""Offline checks: no robot or camera connection."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from joint_response_probe import probe_target, check_corridor, JointResponseProbe
from grasp_ipc import validate_request


@pytest.mark.parametrize('joint',[1,2,3,4,6])
def test_one_joint_only_and_nominal_limit_direction(joint):
    q=np.array([0.,0,0,0,-9.567,0]);target=probe_target(q,joint)
    change=target-q
    assert np.count_nonzero(change)==1
    assert change[joint-1]==(-.4 if joint==3 else .4)
    check_corridor(target,q,target,joint)
    bad=target.copy();bad[4]+=.21
    with pytest.raises(RuntimeError):check_corridor(bad,q,target,joint)
    bad=target.copy();bad[joint-1]+=(-.201 if joint==3 else .201)
    with pytest.raises(RuntimeError):check_corridor(bad,q,target,joint)


@pytest.mark.parametrize('joint',[None,True,0,5,7,'1',float('nan')])
def test_invalid_selector_rejected_before_connection(joint):
    controller=JointResponseProbe.__new__(JointResponseProbe)
    with pytest.raises(ValueError):controller.execute(joint)
    with pytest.raises(ValueError):
        validate_request({'action':'joint_probe','joint':joint,'time':1.,'instance':'i'},'i',False,now=1.)


def test_probe_cannot_start_in_unverified_general_pose():
    with pytest.raises(RuntimeError):probe_target([0,30,-30,0,-10,0],1)


@pytest.mark.parametrize('amount',[0,-5,5.1,True,float('nan')])
def test_large_or_invalid_amplitude_blocked(amount):
    with pytest.raises(ValueError):probe_target([0]*6,1,amount)


def test_larger_test_keeps_other_axes_and_validates_full_corridor():
    q=np.array([0.,0,0,0,-9.567,0]);target=probe_target(q,1,5.)
    assert np.allclose(target,[5,0,0,0,-9.567,0])
    for p in np.linspace(q,target,51):check_corridor(p,q,target,1)
    with pytest.raises(RuntimeError):check_corridor([5.21,0,0,0,-9.567,0],q,target,1)


def test_full_observation_tilt_has_no_artificial_twenty_degree_endpoint():
    from joint_response_probe import plan_probe
    frame={'joint_deg':np.zeros(6)}
    target=np.array([0,0,0,0,-40.,0])
    # Passing travel/axis gates must still demand actual five-frame depth.
    with pytest.raises(RuntimeError,match='五帧深度'):
        plan_probe(frame,target,observation_reposition=True)
    with pytest.raises(RuntimeError,match='总行程'):
        plan_probe(frame,target)
    with pytest.raises(RuntimeError,match='总行程'):
        plan_probe(frame,np.array([0,0,0,0,-41.,0]),observation_reposition=True)
