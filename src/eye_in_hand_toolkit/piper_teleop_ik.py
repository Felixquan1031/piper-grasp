"""Local, continuous joint-space steps for PiPER DH=0 endpoint teleoperation.

No hardware access. The modified DH parameters match the official SDK's
dh_is_offset=0 model, verified against this arm's encoder/endpoint feedback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .jog_control import LIMITS_MDEG, check_targets
from .joycon_teleop import TeleopFeedbackError, check_joint_feedback, euler_near_reference, orientation_distance_deg


@dataclass(frozen=True)
class JointIKStep:
    joints_deg: np.ndarray
    fraction: float
    position_error_m: float
    orientation_error_deg: float


class PiperTeleopIK:
    def __init__(self, max_joint_step_deg: float = 0.5):
        if not np.isfinite(max_joint_step_deg) or not 0 < max_joint_step_deg <= 1:
            raise ValueError('max_joint_step_deg must be within (0, 1]')
        self.max_joint_step_deg = float(max_joint_step_deg)
        self.limits_deg = np.asarray(LIMITS_MDEG, dtype=float) / 1000
        self.alpha = np.array([0, -math.pi/2, 0, math.pi/2, -math.pi/2, math.pi/2])
        self.a = np.array([0, 0, .28503, -.02198, 0, 0])
        self.d = np.array([.123, 0, 0, .25075, 0, .091])
        self.theta = np.deg2rad([0, -174.22, -100.78, 0, 0, 0])

    def transform(self, joints_deg) -> np.ndarray:
        q = np.asarray(joints_deg, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('expected six finite joint angles')
        result = np.eye(4)
        for theta, alpha, a, d in zip(np.deg2rad(q) + self.theta, self.alpha, self.a, self.d):
            ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
            result = result @ np.array([[ct, -st, 0, a],
                                        [st*ca, ct*ca, -sa, -sa*d],
                                        [st*sa, ct*sa, ca, ca*d], [0, 0, 0, 1]])
        return result

    def pose(self, joints_deg, reference_rpy=None) -> np.ndarray:
        matrix = self.transform(joints_deg)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Gimbal lock detected.*', category=UserWarning)
            angles = Rotation.from_matrix(matrix[:3, :3]).as_euler('xyz', degrees=True)
        if reference_rpy is not None:
            angles = euler_near_reference(angles, reference_rpy)
        return np.r_[matrix[:3, 3], angles]

    def check_feedback(self, joints_deg, feedback_pose) -> None:
        check_joint_feedback(joints_deg)
        model = self.pose(joints_deg)
        feedback = np.asarray(feedback_pose, dtype=float)
        # The firmware/SDK Euler conversion snaps pitch to 90 degrees near
        # gimbal lock. Compare physical rotations with that precision in mind.
        if (np.linalg.norm(model[:3] - feedback[:3]) > .001
                or orientation_distance_deg(model[3:], feedback[3:]) > 1):
            raise TeleopFeedbackError('关节模型与末端反馈不一致，不能使用本机 DH=0 遥操逆解')

    def solve_step(self, actual_joints_deg, target_pose) -> JointIKStep | None:
        current = check_joint_feedback(actual_joints_deg)
        target = np.asarray(target_pose, dtype=float)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError('expected a finite endpoint pose')
        initial = self.transform(current)
        initial_rotation = Rotation.from_matrix(initial[:3, :3])
        final_rotation = Rotation.from_euler('xyz', target[3:], degrees=True)
        delta_rotation = (initial_rotation.inv() * final_rotation).as_rotvec()
        delta_position = target[:3] - initial[:3, 3]
        lower = np.maximum(self.limits_deg[:, 0], current - self.max_joint_step_deg)
        upper = np.minimum(self.limits_deg[:, 1], current + self.max_joint_step_deg)
        if np.any(lower >= upper):
            return None
        seed = np.clip(current, lower, upper)

        for fraction in (2.0 ** -index for index in range(9)):
            goal_position = initial[:3, 3] + delta_position * fraction
            goal_rotation = initial_rotation * Rotation.from_rotvec(delta_rotation * fraction)

            def residual(q):
                matrix = self.transform(q)
                rotation_error = (goal_rotation.inv() * Rotation.from_matrix(matrix[:3, :3])).as_rotvec()
                return np.r_[matrix[:3, 3] - goal_position, rotation_error * .1]

            fit = least_squares(residual, seed, bounds=(lower, upper), max_nfev=30,
                                xtol=1e-10, ftol=1e-10, gtol=1e-14)
            command = np.rint(fit.x * 1000) / 1000
            check_targets(command * 1000)
            reached = self.transform(command)
            position_error = float(np.linalg.norm(reached[:3, 3] - goal_position))
            rotation_error = float(np.rad2deg((goal_rotation.inv() * Rotation.from_matrix(reached[:3, :3])).magnitude()))
            position_tolerance = min(.00003, np.linalg.norm(delta_position) * fraction * .1 + .000005)
            angle_tolerance = min(.015, np.rad2deg(np.linalg.norm(delta_rotation)) * fraction * .1 + .003)
            if (position_error <= position_tolerance and rotation_error <= angle_tolerance
                    and np.max(np.abs(command-current)) <= self.max_joint_step_deg + 1e-9
                    and np.max(np.abs(command-current)) >= .001):
                return JointIKStep(command, fraction, position_error, rotation_error)
        return None
