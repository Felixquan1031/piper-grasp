"""No hardware: constrain the viewing corridor independently of grasp paths."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from observation_tilt import check_view_region,plan_view_tilt,ObservationTilt,check_empty_closed_gripper,execution_waypoints
from grasp_ipc import validate_request


def test_view_region_is_not_a_general_motion_bypass():
    for value in (0,-1,-30,-40):check_view_region([0,0,0,0,value,0])
    for q in ([1,0,0,0,0,0],[0,1,0,0,0,0],[0,0,0,0,2,0],[0,0,0,0,-41,0],[0,0,0,0,0,float('nan')]):
        with pytest.raises((RuntimeError,ValueError)):check_view_region(q)


@pytest.mark.parametrize('amount',[0,-1,2.1,float('nan'),True])
def test_large_reverse_invalid_steps_rejected_before_scene_or_camera(amount):
    with pytest.raises(ValueError):plan_view_tilt({},amount)
    with pytest.raises(ValueError):validate_request({'instance':'i','time':1.,'action':'view_tilt','degrees':amount},'i',False,now=1.)


def test_live_corridor_rejects_other_joint_drift_and_overshoot():
    controller=ObservationTilt.__new__(ObservationTilt);controller.start_q=np.zeros(6);controller.end_j5=-1.
    controller.check_pose([0,0,0,0,-.5,0])
    for q in ([.22,0,0,0,-.5,0],[0,0,0,0,-1.3,0]):
        with pytest.raises(RuntimeError):controller.check_pose(q)


def test_closed_gripper_measured_zero_offset_is_bounded():
    check_empty_closed_gripper({'enabled':True,'opening_mm':-.6})
    for width in (-1.1,2.1,20,float('nan')):
        with pytest.raises(RuntimeError):check_empty_closed_gripper({'enabled':True,'opening_mm':width})
    with pytest.raises(RuntimeError):check_empty_closed_gripper({'enabled':False,'opening_mm':0})


@pytest.mark.parametrize('amount',[0,.2,.5,1,2,float('nan'),True])
def test_response_probe_cannot_expand_or_change_its_single_step(amount):
    controller=ObservationTilt.__new__(ObservationTilt)
    with pytest.raises(ValueError):controller.execute(amount,single_segment_probe=True)
    with pytest.raises(ValueError):validate_request({'action':'view_probe','instance':'i','time':1.,'degrees':amount},'i',False,now=1.)


def test_motion_spacing_does_not_accumulate_subthreshold_tail_or_change_other_joints():
    path=np.zeros((11,6));path[:,4]=np.linspace(-.399,-2.399,11)
    commands=execution_waypoints(path)
    assert len(commands)==6 and np.allclose(np.diff(commands[:,4]),-.4)
    assert np.max(abs(np.diff(commands,axis=0)))<.45
    with pytest.raises(ValueError):execution_waypoints(path[:6])
    path[-1,0]=.1
    with pytest.raises(ValueError):execution_waypoints(path)
