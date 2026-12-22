"""Retimed bag approach curves; all geometry is checked before motion."""
import numpy as np

from motion_transitions import prepare_route
from eye_in_hand_toolkit.planning_limits import MIN_PLANNED_J5_DEG


def _path_indices(points, tolerance):
    """Keep bends in the GPU path and certify any interpolation afterwards."""
    if tolerance is None:
        return list(range(len(points)))
    keep = {0, len(points)-1}
    pending = [(0, len(points)-1)]
    while pending:
        a, b = pending.pop()
        delta = points[b]-points[a]
        fraction = np.clip((points[a:b+1]-points[a])@delta/max(delta@delta, 1e-12), 0., 1.)
        errors = np.max(abs(points[a:b+1]-(points[a]+fraction[:, None]*delta)), axis=1)
        middle = a+int(np.argmax(errors))
        if errors.max() > tolerance and a < middle < b:
            keep.add(middle)
            pending.extend([(a, middle), (middle, b)])
    return sorted(keep)


def validate_samples(scene, rows, opening, *, attached=False, contact=False):
    """Use the GPU's batch interface, keeping CPU scenes as a compatibility path."""
    rows = np.asarray(rows, float)
    if not len(rows):
        return
    if hasattr(scene, 'validate'):
        scene.validate(rows, opening, attached=attached, contact=contact)
    else:
        for q in rows:
            scene.check(q, opening, attached=attached, contact=contact)


def build_approach_route(start, plan, config, scene, timing, cancel):
    """Join the pregrasp and grasp with C2 motion and phase-correct geometry."""
    maximum_velocity=np.asarray(config.get('bag_approach_joint_velocity_limit_deg_s',18.),float)
    if maximum_velocity.ndim==0:maximum_velocity=np.repeat(maximum_velocity,6)
    if (maximum_velocity.shape!=(6,) or not np.isfinite(maximum_velocity).all()
            or np.any(maximum_velocity<=0)):
        raise ValueError('抓袋接近的六轴指令速度上限必须为正有限度/秒')
    paths = []
    clocks = []
    for name in ('pregrasp', 'grasp'):
        path = np.asarray(plan[name+'_trajectory_deg'], float).copy()
        path[0] = start if not paths else paths[-1][-1]
        path[-1] = np.asarray(plan[name+'_deg'], float)
        # Repeated optimizer samples have no length; retain a stationary leg
        # only when the entire stage is stationary.
        retained = np.r_[True, np.max(abs(np.diff(path, axis=0)), axis=1) > 1e-8]
        if plan.get('timeopt_enabled'):
            clocks.append(np.asarray(plan[name+'_trajectory_time_s'],float)[retained])
        path = path[retained]
        if len(path) == 1:
            path = np.repeat(path, 2, axis=0)
            if plan.get('timeopt_enabled'):
                clocks[-1] = np.array([0., plan[name+'_trajectory_time_s'][-1]])
        paths.append(path)

    def build(tolerance):
        points, durations, velocities = [paths[0][0]], [], []
        landmarks = {}
        for phase_index, (name, path) in enumerate(zip(('pregrasp', 'grasp'), paths)):
            indices = _path_indices(path, tolerance)
            along = np.r_[0., np.cumsum(np.max(abs(np.diff(path, axis=0)), axis=1))]
            length = float(along[-1])
            duration = max(.04, timing['segments'][name]['duration_s'])
            weights = np.diff(along[indices])
            if length < 1e-8:
                weights = np.ones(len(weights))
            if plan.get('timeopt_enabled'):
                durations.extend(np.diff(clocks[phase_index][indices]))
            else:
                durations.extend(np.maximum(.01, duration*weights/max(weights.sum(), 1e-12)))
            velocities.extend([np.minimum(maximum_velocity,max(1.,1.875*length/duration))]*len(weights))
            points.extend(path[indices[1:]])
            landmarks[name] = len(points)-2

        def check(route):
            groups = {False: [], True: []}
            for index, q in route.samples():
                cancel()
                if not MIN_PLANNED_J5_DEG-1e-9 <= q[4] <= config['approach_j5_max_deg']+1e-9:
                    raise RuntimeError('接近路径 J5 超过已验证范围')
                groups[index > landmarks['pregrasp']].append(q)
            for contact, rows in groups.items():
                cancel()
                validate_samples(scene, rows, config['actual_max_opening_m'], contact=contact)

        route = prepare_route(start, points[1:], velocities, cancel=cancel,
                              check_route=check, durations=durations)
        return route, landmarks

    try:
        route, landmarks = build(.05)
    except RuntimeError as error:
        if not hasattr(error, 'collision_joint_deg'):
            raise
        # If neither the simplified curve nor its straight legs are clear,
        # retain every GPU detour vertex and certify that curve as well.
        route, landmarks = build(None)
        timing['original_path_fallback_reason'] = str(error)
    timing.update(continuous_passage=True, intermediate_settling_required=False,
                  planned_trajectory_s=route.duration, waypoint_count=len(route.points)-1,
                  curve_blended=route.blend)
    if plan.get('timeopt_enabled'):
        timing['timeopt_execution_scale'] = route.duration/timing['timeopt_trajectory_s']
    previous = 0.
    for name in ('pregrasp', 'grasp'):
        end = float(route.times[landmarks[name]+1])
        timing['segments'][name]['duration_s'] = end-previous
        previous = end
    return route, landmarks
