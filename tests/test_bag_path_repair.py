"""Exact-geometry approach detours; no camera, CUDA device or CAN connection."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from bag_path_repair import repair_pregrasp_path
from curobo_bridge import dense_joint_path


class Wall:
    def __init__(self, *, sealed=False, fault=None):
        self.sealed, self.fault, self.checked = sealed, fault, []

    def path(self, start, goal, opening, cancel):
        cancel()
        if self.fault:
            raise self.fault
        path = dense_joint_path([start, goal], spacing=.1)
        self.checked.append(path)
        hits = ((path[:, 0] > 1.) & (path[:, 0] < 3.) &
                ((abs(path[:, 3]) < .6) | self.sealed))
        if hits.any():
            error = RuntimeError('提手非夹持区域碰撞：link8')
            error.collision_joint_deg = path[np.flatnonzero(hits)[0]].tolist()
            raise error


def setup():
    start = np.zeros(6); goal = start.copy(); goal[0] = 4.
    bounds = np.array([[-.1, 4.1], [-.1, .1], [-.1, .1], [-3., 3.], [-.1, .1], [-.1, .1]])
    return start, goal, bounds


def test_detour_preserves_endpoints_and_checks_every_returned_edge():
    start, goal, bounds = setup(); scene = Wall()
    path, report = repair_pregrasp_path(start, goal, scene, .07, bounds)
    assert report['success'] and report['edge_checks'] > 1
    np.testing.assert_allclose(path[0], start)
    np.testing.assert_allclose(path[-1], goal)
    assert np.all(path >= bounds[:, 0]) and np.all(path <= bounds[:, 1])
    assert np.max(abs(path[:, 3])) > .6
    for a, b in zip(path[:-1], path[1:]):
        scene.path(a, b, .07, lambda: None)


def test_no_route_is_reported_without_returning_an_unchecked_path():
    start, goal, bounds = setup()
    path, report = repair_pregrasp_path(start, goal, Wall(sealed=True), .07, bounds, max_iterations=12)
    assert path is None and not report['success'] and report['iterations'] == 12


@pytest.mark.parametrize('error', [RuntimeError('CAN unavailable'), ValueError('driver protection')])
def test_control_and_worker_errors_are_never_treated_as_collisions(error):
    start, goal, bounds = setup()
    with pytest.raises(type(error), match=str(error)):
        repair_pregrasp_path(start, goal, Wall(fault=error), .07, bounds)


def test_cancel_stops_before_geometry_query():
    start, goal, bounds = setup(); scene = Wall()
    def stop():
        raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        repair_pregrasp_path(start, goal, scene, .07, bounds, cancel=stop)
    assert not scene.checked


def test_search_honours_time_budget(monkeypatch):
    import bag_path_repair
    clock = iter([0., .1, .2, .3, .4, .5])
    monkeypatch.setattr(bag_path_repair.time, 'monotonic', lambda: next(clock))
    start, goal, bounds = setup()
    path, report = repair_pregrasp_path(start, goal, Wall(sealed=True), .07, bounds, timeout_s=.15)
    assert path is None and not report['success'] and report['edge_checks'] <= 1
