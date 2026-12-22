"""Bounded joint-space detours using the bag's original collision checker."""
from __future__ import annotations

import time
import numpy as np


class _SearchTimeout(Exception):
    pass


def repair_pregrasp_path(start, goal, scene, opening, bounds, *, cancel=lambda: None,
                         timeout_s=2., seed=0, max_iterations=160):
    """Repair a proposed approach; never change its grasp or contact policy."""
    start, goal, bounds = np.asarray(start, float), np.asarray(goal, float), np.asarray(bounds, float)
    if (start.shape != (6,) or goal.shape != (6,) or bounds.shape != (6, 2)
            or not np.isfinite([*start, *goal, *bounds.ravel(), timeout_s]).all()
            or timeout_s <= 0 or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError('提手绕行搜索需要有限六轴起终点、关节范围和正时限')
    started = time.monotonic()
    deadline = started+timeout_s
    report = {'backend': 'bidirectional_rrt_original_bag_geometry', 'edge_checks': 0,
              'iterations': 0, 'success': False, 'budget_s': float(timeout_s)}

    def edge_free(a, b):
        cancel()
        if time.monotonic() >= deadline:
            raise _SearchTimeout()
        report['edge_checks'] += 1
        try:
            scene.path(a, b, opening, cancel)
        except RuntimeError as error:
            # Driver/IPC/cancellation errors are never geometric rejections.
            if not hasattr(error, 'collision_joint_deg'):
                raise
            return False
        return True

    rng = np.random.default_rng(seed)
    lower = np.maximum(bounds[:, 0], np.minimum(start, goal)-35.)
    upper = np.minimum(bounds[:, 1], np.maximum(start, goal)+35.)
    trees = [([start.copy()], [-1]), ([goal.copy()], [-1])]

    def extend(tree, target):
        nodes, parents = tree
        index = int(np.argmin(np.linalg.norm(np.asarray(nodes)-target, axis=1)))
        delta = target-nodes[index]
        scale = min(1., 12./max(float(np.max(abs(delta))), 1e-12))
        point = nodes[index]+scale*delta
        if not edge_free(nodes[index], point):
            return None, False
        nodes.append(point); parents.append(index)
        return len(nodes)-1, scale == 1.

    def branch(tree, index):
        points = []
        while index >= 0:
            points.append(tree[0][index]); index = tree[1][index]
        return points[::-1]

    found = None
    try:
        for iteration in range(max_iterations):
            report['iterations'] = iteration+1
            a, b = iteration % 2, 1-iteration % 2
            if rng.random() < .15:
                sample = trees[b][0][0]
            elif iteration and iteration % 5 == 0:
                sample = rng.uniform(bounds[:, 0], bounds[:, 1])
            else:
                sample = rng.uniform(lower, upper)
            i, _ = extend(trees[a], sample)
            if i is None:
                continue
            while True:
                j, connected = extend(trees[b], trees[a][0][i])
                if j is None:
                    break
                if connected:
                    halves = {a: branch(trees[a], i), b: branch(trees[b], j)}
                    found = np.asarray(halves[0]+halves[1][-2::-1])
                    break
            if found is not None:
                break
        if found is not None:
            shortened = [found[0]]; i = 0
            while i < len(found)-1:
                for j in range(len(found)-1, i, -1):
                    if edge_free(found[i], found[j]):
                        shortened.append(found[j]); i = j; break
            found = np.asarray(shortened)
            # Only adopt rounded corners after every replacement edge passes.
            for _ in range(2):
                rounded = np.vstack([found[0], np.stack([
                    .75*found[:-1]+.25*found[1:],
                    .25*found[:-1]+.75*found[1:]], axis=1).reshape(-1, 6), found[-1]])
                if all(edge_free(a, b) for a, b in zip(rounded[:-1], rounded[1:])):
                    found = rounded
                else:
                    break
    except _SearchTimeout:
        # Optional shortcut/smoothing timeout does not invalidate a connected path.
        pass
    report['elapsed_s'] = time.monotonic()-started
    report['success'] = found is not None
    if found is not None:
        report['waypoint_count'] = len(found)
    return found, report
