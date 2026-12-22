import numpy as np
import pytest

from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
from eye_in_hand_toolkit.joycon_teleop import TeleopFeedbackError, bound_pose_step, orientation_distance_deg
from eye_in_hand_toolkit.piper_teleop_ik import PiperTeleopIK


@pytest.mark.parametrize('joints', [[0]*6, [0,2,-4,0,2,0],
                                   [35.26,.093,-5.404,-67.39,21.964,65.354], [0,20,-40,0,20,0]])
def test_transform_matches_official_dh_zero_model(joints):
    sdk = pytest.importorskip('piper_sdk')
    expected = np.array(sdk.C_PiperForwardKinematics(dh_is_offset=0).CalFK(np.deg2rad(joints).tolist())[-1])
    expected[:3] /= 1000
    actual = PiperTeleopIK().pose(joints)
    np.testing.assert_allclose(actual[:3], expected[:3], atol=1e-12)
    assert orientation_distance_deg(actual[3:], expected[3:]) < 1e-7


@pytest.mark.parametrize('axis', range(6))
@pytest.mark.parametrize('sign', [-1, 1])
def test_fault_pose_steps_preserve_joint_branch_and_bounds(axis, sign):
    joints = np.array([35.26,.093,-5.404,-67.39,21.964,65.354])
    solver = PiperTeleopIK()
    target = solver.pose(joints)
    target[axis] += sign * (.003 if axis < 3 else 2)
    step = solver.solve_step(joints, target)
    assert step is not None
    bounds = np.array(LIMITS_MDEG) / 1000
    assert np.all(step.joints_deg >= bounds[:,0])
    assert np.all(step.joints_deg <= bounds[:,1])
    assert np.max(np.abs(step.joints_deg-joints)) <= .500000001
    assert step.position_error_m <= .00003
    assert step.orientation_error_deg <= .015


def test_unreachable_target_below_zero_pose_does_not_produce_negative_joints():
    solver = PiperTeleopIK()
    target = solver.pose(np.zeros(6))
    target[2] -= .003
    assert solver.solve_step(np.zeros(6), target) is None


def test_exact_current_pose_never_generates_a_joint_command():
    solver = PiperTeleopIK()
    current = np.array([0,2,-4,0,2,0])
    assert solver.solve_step(current, solver.pose(current)) is None


def test_mismatched_robot_model_is_detected_before_solving():
    solver = PiperTeleopIK()
    current = np.array([0,2,-4,0,2,0])
    correct = solver.pose(current)
    solver.check_feedback(current, correct)
    wrong = correct.copy(); wrong[2] += .01
    with pytest.raises(RuntimeError, match='模型与末端反馈不一致'):
        solver.check_feedback(current, wrong)


def test_repeated_feedback_steps_reach_an_upward_goal_without_branch_jumps():
    solver = PiperTeleopIK()
    current = np.array([0,2,-4,0,2,0.])
    goal = solver.pose(current); goal[2] += .02
    for _ in range(80):
        actual = solver.pose(current)
        if np.linalg.norm(actual[:3]-goal[:3]) < .00005:
            break
        target = bound_pose_step(actual, goal, .003, 2)
        step = solver.solve_step(current, target)
        assert step is not None
        assert np.max(np.abs(step.joints_deg-current)) <= .500000001
        current = step.joints_deg
    final = solver.pose(current)
    assert np.linalg.norm(final[:3]-goal[:3]) < .00005
    assert orientation_distance_deg(final[3:], goal[3:]) < .02


def test_small_negative_feedback_uses_a_valid_seed_and_only_in_range_commands():
    solver = PiperTeleopIK()
    current = np.array([0, -.039, -4, 0, 2, 0.])
    solver.check_feedback(current, solver.pose(current))
    target = solver.pose(current + [0, .2, 0, 0, 0, 0])
    step = solver.solve_step(current, target)
    assert step is not None
    assert step.joints_deg[1] >= 0
    assert np.max(np.abs(step.joints_deg - current)) <= .500000001
    assert current[1] == -.039


def test_large_negative_feedback_is_rejected_before_solving():
    solver = PiperTeleopIK()
    current = np.array([0, -.101, -4, 0, 2, 0.])
    with pytest.raises(TeleopFeedbackError, match='反馈.*0.1°'):
        solver.solve_step(current, solver.pose(current))


def test_no_command_when_the_allowed_step_cannot_reach_the_nominal_range():
    solver = PiperTeleopIK(max_joint_step_deg=.01)
    current = np.array([0, -.039, -4, 0, 2, 0.])
    target = solver.pose(current + [0, .2, 0, 0, 0, 0])
    assert solver.solve_step(current, target) is None
