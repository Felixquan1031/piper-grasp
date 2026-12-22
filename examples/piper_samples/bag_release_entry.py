"""High transfer to the current bag release point, followed by a checked descent."""
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from eye_in_hand_toolkit.planning_limits import PlannedJ5LimitError, require_planned_j5
from motion_transitions import JointRoute, prepare_route


def transfer_scene_config(config):
    side = config['bag_transfer'].get('table_side_edge_y_m')
    if side is None:
        return config
    return {**config, 'table_workspace': {**config['table_workspace'], 'side_edge_y_m': side}}


def plan_release_entry(start, prefix, lift_clock, path1, release, config, geometry, grasp, cancel,
                       *, lift_scene=None):
    from bag_pick import CAMERA_HANDLE_WARNINGS, BagScene, StopRequested, guard, model_pose, solve_ik
    from bag_graspgenx_bridge import GpuBagScene

    scene = BagScene(geometry, transfer_scene_config(config), grasp).swept(release_sliding_contact=True)
    tool = np.asarray(config['tcp_m'])
    model = guard.CAL['robot_model']

    def tcp(pose):
        return pose[..., :3, 3] + pose[..., :3, :3] @ tool

    def pose_at(point, rotation):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = point - rotation @ tool
        return pose

    release_pose = model_pose(release, model)
    destination = tcp(release_pose)
    lifted = tcp(model_pose(prefix[-1] if len(prefix) else start, model))
    bearing = np.arctan2(destination[1], destination[0])
    path1_index = len(prefix)

    def check_cpu(q):
        cancel()
        try:
            scene.check(q, 0., attached=True, contact=True)
        except RuntimeError as error:
            error.collision_joint_deg = q.tolist()
            raise

    gpu = isinstance(lift_scene, GpuBagScene)
    checked_scene = lift_scene if gpu else scene
    table_check = check_cpu if scene.table.side_limit < 5. else None
    for name, q in (('路径1', path1), ('本单放置点', release)):
        try:
            if gpu:
                lift_scene.validate([q], 0., attached=True, contact=True,
                                    check_calibrated_table_side=table_check)
            else:
                check_cpu(q)
        except StopRequested:
            raise
        except RuntimeError as error:
            raise RuntimeError(f'{name}未通过带袋检查：{error}') from error

    def certify(route, above_index, height):
        samples = list(route.samples())
        indices = np.array([index for index, _ in samples])
        joints = np.array([joint for _, joint in samples])
        require_planned_j5(joints, '带袋转运')
        points = tcp(model_pose(joints, model))
        crossing = (indices > path1_index) & (indices <= above_index)
        descending = indices > above_index
        lateral = np.linalg.norm(points[:, :2] - destination[:2], axis=1)
        violations = np.flatnonzero((crossing & (points[:, 2] < height - .008))
                                    | (descending & (lateral > .030)))
        if len(violations):
            index = violations[0]
            error = RuntimeError('转运未保持中间高度' if crossing[index] else '下降段偏离放置点上方')
            error.collision_joint_deg = joints[index].tolist()
            raise error
        before = checked_scene.soft_contact_evidence.copy()
        if gpu:
            # Only table-only hits need repeating against the measured side edge.
            lift_scene.validate(joints, 0., attached=True, contact=True,
                                check_calibrated_table_side=table_check)
        else:
            for q in joints[::10]:
                check_cpu(q)
            for index, q in enumerate(joints):
                if index % 10:
                    check_cpu(q)
        counts = {key: checked_scene.soft_contact_evidence.get(key, 0) - before.get(key, 0)
                  for key in CAMERA_HANDLE_WARNINGS}
        return {'samples_checked': len(samples), **counts,
                'minimum_crossing_tcp_z_m': float(points[crossing, 2].min()),
                'maximum_descent_xy_error_m': float(lateral[descending].max())}

    ik_failures = Counter()
    route_failures = Counter()
    for extra_lift in (.08, .05, .02):
        height = max(lifted[2] + extra_lift, destination[2] + .15)
        for pitch_deg, yaw_deg in ((0, 0), (-20, 0), (20, 0), (0, -15), (0, 15), (-40, 0), (40, 0)):
            pitch, yaw = np.radians(pitch_deg), bearing + np.radians(yaw_deg)
            approach = np.array([np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), np.sin(pitch)])
            jaw = release_pose[:3, 1] - approach * (approach @ release_pose[:3, 1])
            if np.linalg.norm(jaw) < .1:
                continue
            jaw /= np.linalg.norm(jaw)
            rotation = np.column_stack((np.cross(jaw, approach), jaw, approach))
            orientations = Slerp([0., 1.], Rotation.from_matrix([release_pose[:3, :3], rotation]))
            entry = [release]
            try:
                # Solve upward from the fixed release joint branch, then reverse it.
                for progress in (.2, .4, .6, .8, 1.):
                    cancel()
                    point = destination + [0., 0., (height - destination[2]) * progress]
                    q = solve_ik(pose_at(point, orientations(progress).as_matrix()), entry[-1], guard.CAL)
                    require_planned_j5([q], '放置点上方进路')
                    if np.max(abs(q-entry[-1])) > 45.:
                        raise RuntimeError('放置下降段逆解分支跳变')
                    entry.append(q)
            except StopRequested:
                raise
            except (RuntimeError, ValueError) as error:
                ik_failures[str(error)] += 1
                continue

            turn = path1.copy()
            turn[0] = entry[-1][0]
            for transfer in ([path1], [path1, turn]):
                targets = [*prefix, *transfer, *reversed(entry)]
                speeds = ([config['lift_speed_percent']]*len(prefix)
                          + [config['transfer_speed_percent']]*(len(transfer)+1)
                          + [config['release_speed_percent']]*(len(entry)-1))
                velocities = [2.*speed for speed in speeds]
                above_index = path1_index + len(transfer)
                durations = None
                if lift_clock is not None:
                    durations = JointRoute(np.vstack([start, targets]), velocities).durations
                    durations[:path1_index] = np.diff(lift_clock)

                evidence = {}
                def check_route(route):
                    evidence.update(certify(route, above_index, height))

                try:
                    route = prepare_route(start, targets, velocities, cancel=cancel,
                                          check_route=check_route, durations=durations)
                except StopRequested:
                    raise
                except PlannedJ5LimitError as error:
                    route_failures[str(error)] += 1
                    continue
                except RuntimeError as error:
                    if not hasattr(error, 'collision_joint_deg'):
                        raise
                    route_failures[str(error)] += 1
                    continue
                return route, speeds, scene, {
                    'policy': 'high_transfer_then_descent', 'geometry_checked': True,
                    'above_release_index': above_index, 'above_release_tcp_m': tcp(model_pose(entry[-1], model)).tolist(),
                    'release_tcp_m': destination.tolist(), 'side_table_limit_y_m': scene.table.side_limit,
                    **evidence}
    failures = route_failures or ik_failures
    reasons = '，'.join(f'{reason}（{count}条）' for reason, count in failures.most_common(3))
    raise RuntimeError('无可通过校验的抓袋高位转运及下降路径：' + (reasons or '未找到可达的上方姿态'))
