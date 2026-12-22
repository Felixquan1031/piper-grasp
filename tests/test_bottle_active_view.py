"""Offline planning tests: explicit visual switches, retained model checks."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import bottle_active_view as active


def frame(depth=.8):
    return {'depth_consensus_m': np.full((100, 100), depth),
            'camera_matrix': np.array([[100., 0, 50], [0, 100., 50], [0, 0, 1]]),
            'distortion': np.zeros(5), 'joint_deg': np.zeros(6)}


@pytest.mark.parametrize('key,value', [
    ('max_extra_views', 3), ('max_extra_views', 1.2),
    ('lateral_offset_m', .009), ('lateral_offset_m', .051),
    ('max_camera_displacement_m', .061), ('joint_limit_margin_deg', .49),
    ('max_joint_displacement_deg', 10.01), ('speed_percent', 19),
    ('speed_percent', True), ('speed_percent', 2.5),
    ('total_budget_s', True), ('actual_max_opening_m', .085),
    ('total_budget_s', float('nan')), ('enabled', 'yes'),
    ('anchor_joint_deg', [0, 1]), ('anchor_camera_position_m', [0, float('nan'), 0]),
    ('min_target_visible_fraction', 0), ('min_target_visible_fraction', 1.01),
    ('min_target_visible_fraction', float('nan')), ('min_target_visible_fraction', True),
    ('target_visibility_check_enabled', 0), ('target_visibility_check_enabled', 'false'),
    ('target_visibility_check_enabled', None), ('swept_visibility_check_enabled', 0),
    ('swept_visibility_check_enabled', 'false'), ('swept_visibility_check_enabled', None),
])
def test_settings_reject_unsafe_values(key, value):
    with pytest.raises(ValueError):
        active.validate_settings({key: value})


def test_settings_accept_parent_profile_and_anchor():
    actual = active.validate_settings({'enabled': True, 'max_extra_views': 2,
                                      'lateral_offset_m': .03, 'total_budget_s': 60,
                                      'speed_percent': 18,
                                      'anchor_camera_x_base': [1., 0., 0.]})
    assert actual['max_camera_displacement_m'] == .06
    assert isinstance(actual['speed_percent'], int)
    assert actual['anchor_camera_x_base'] == [1., 0., 0.]
    assert actual['min_target_visible_fraction'] == .90


def projected_visibility_guard(monkeypatch, visible_count, problems=()):
    """Exercise real projection/guard logic with no robot assets or devices."""
    guard = active._ViewGuard.__new__(active._ViewGuard)
    guard.settings = active.validate_settings({})
    guard.cancel = lambda: None
    guard.calibration = {}
    guard.observation_target = np.zeros(6)
    guard.anchor = np.zeros(3)
    guard.camera0 = np.eye(4)
    guard.target_points = np.tile([0., 0., 1.], (100, 1))
    # These points still lie within the image, but project to u=7, inside the
    # retained 8px edge margin. They must count against the 90% requirement.
    guard.target_points[visible_count:, 0] = -.43
    guard.free = SimpleNamespace(K=frame()['camera_matrix'], width=100, height=100)
    guard.scene = SimpleNamespace(check=lambda q: {'problems': list(problems)},
                                  objects={}, transforms=lambda q: {})
    guard.boxes = {}
    guard.check_count = 0
    monkeypatch.setattr(active, 'camera_pose', lambda q, cal: np.eye(4))
    return guard


@pytest.mark.parametrize('visible_count', [89, 90, 95, 100])
def test_target_visibility_accepts_ninety_percent_including_boundary(monkeypatch, visible_count):
    guard = projected_visibility_guard(monkeypatch, visible_count)
    q = [0., 10., -10., 0., 0., 0.]
    if visible_count >= 90:
        result = guard(q)
        assert result['observed_target_fraction_in_view'] == visible_count/100
        assert result['minimum_target_fraction_in_view'] == .90
    else:
        with pytest.raises(active.ViewPlanningFailure) as raised:
            guard(q)
        assert raised.value.report['category'] == 'target_visibility'
        assert raised.value.report['target_points_in_view'] == 89
        assert raised.value.report['target_points_total'] == 100
        assert raised.value.report['minimum_target_fraction_in_view'] == .90


def test_ninety_percent_visibility_still_runs_model_collision_check(monkeypatch):
    guard = projected_visibility_guard(monkeypatch, 90, problems=['table:link7'])
    with pytest.raises(active.ViewPlanningFailure) as raised:
        guard([0., 10., -10., 0., 0., 0.])
    assert raised.value.report['category'] == 'model_collision'
    assert raised.value.report['problems'] == ['table:link7']


@pytest.mark.parametrize('enabled',[True,False])
def test_target_visibility_switch_controls_rejection(monkeypatch,enabled):
    guard=projected_visibility_guard(monkeypatch,0)
    guard.settings['target_visibility_check_enabled']=enabled
    if enabled:
        with pytest.raises(active.ViewPlanningFailure) as raised:
            guard([0.,10.,-10.,0.,0.,0.])
        assert raised.value.report['category']=='target_visibility'
    else:
        # No projection is needed with the check disabled, including when the
        # proposed camera puts an old point at zero camera depth.
        guard.target_points[:,2]=0.
        result=guard([0.,10.,-10.,0.,0.,0.])
        assert result['target_visibility_check_enabled'] is False
        assert result['observed_target_fraction_in_view'] is None
        assert result['minimum_target_fraction_in_view'] is None


@pytest.mark.parametrize('enabled',[True,False])
def test_swept_visibility_switch_controls_camera_and_link_certificate(monkeypatch,enabled):
    guard=projected_visibility_guard(monkeypatch,100)
    guard.settings['swept_visibility_check_enabled']=enabled
    moved=np.eye(4);moved[0,3]=.001
    monkeypatch.setattr(active,'camera_pose',lambda q,cal:moved)
    guard.camera_box=(np.zeros((1,3)),.004)
    guard.boxes={'link7':(np.zeros((1,3)),.004)}
    guard.transforms0={'link7':np.eye(4)}
    guard.scene.transforms=lambda q:{'link7':moved}
    calls=[]
    def check_cells(world,radius,name):
        calls.append(name)
        raise active.ViewPlanningFailure('sweep outside view',{'category':'outside_fov'})
    guard.free.check_cells=check_cells
    if enabled:
        with pytest.raises(active.ViewPlanningFailure) as raised:
            guard([0.,10.,-10.,0.,0.,0.])
        assert raised.value.report['category']=='outside_fov' and calls==['camera']
    else:
        result=guard([0.,10.,-10.,0.,0.,0.])
        assert result['swept_visibility_check_enabled'] is False and calls==[]


@pytest.mark.parametrize('problem',['table','joint','camera_robot'])
def test_disabled_visual_checks_preserve_model_and_joint_rejections(monkeypatch,problem):
    guard=projected_visibility_guard(monkeypatch,0)
    guard.settings.update(target_visibility_check_enabled=False,
                          swept_visibility_check_enabled=False)
    q=[0.,10.,-10.,0.,0.,0.]
    if problem=='table':guard.scene.check=lambda q:{'problems':['table:link7']}
    if problem=='joint':q[1]=-10.
    if problem=='camera_robot':
        guard.scene.camera_object=object();guard.scene.objects={'link6':object()}
        monkeypatch.setattr(active.fcl,'distance',lambda *args:.001)
    with pytest.raises(active.ViewPlanningFailure) as raised:guard(q)
    expected={'table':'model_collision','joint':'joint_limit','camera_robot':'camera_robot_collision'}
    assert raised.value.report['category']==expected[problem]
    assert raised.value.report['scope']['target_visibility_check_enabled'] is False
    assert raised.value.report['scope']['swept_visibility_check_enabled'] is False


def test_disabled_visual_checks_do_not_skip_stop_requests(monkeypatch):
    guard=projected_visibility_guard(monkeypatch,0)
    guard.settings.update(target_visibility_check_enabled=False,
                          swept_visibility_check_enabled=False)
    def stop():raise RuntimeError('STOP')
    guard.cancel=stop
    with pytest.raises(RuntimeError,match='STOP'):guard([0.,10.,-10.,0.,0.,0.])


@pytest.mark.parametrize('collision',[False,True])
def test_independent_taught_view_requires_no_old_target_but_retains_model_checks(monkeypatch,collision):
    guard=projected_visibility_guard(monkeypatch,0)
    guard.track_target=False
    guard.target_points=np.empty((0,3))
    guard.settings['swept_visibility_check_enabled']=False
    guard.observation_target=np.array([0.,10.,-10.,0.,0.,0.])
    if collision:
        guard.scene.check=lambda q:{'problems':['table:link7']}
        with pytest.raises(active.ViewPlanningFailure) as raised:
            guard(guard.observation_target)
        assert raised.value.report['category']=='model_collision'
        assert raised.value.report['scope']['target_tracking_required'] is False
    else:
        report=guard(guard.observation_target)
        assert report['target_tracking_required'] is False
        assert report['target_visibility_check_applied'] is False
        assert report['observed_target_fraction_in_view'] is None


@pytest.mark.parametrize('target', [
    [0, 1], [0, 0, 0, 0, float('nan'), 0], [0, 0, 0, 0, 71, 0],
    [True, 10, -10, 0, 0, 0],
])
def test_second_observation_pose_requires_valid_six_axis_angles(target):
    with pytest.raises(ValueError):
        active.validate_settings({'observation_joint_deg': target})


def test_valid_depth_in_front_of_surface_is_free():
    certificate = active._DepthFreeSpace(frame(), np.eye(4))
    certificate.check_cells([[0., 0., .30]], .004, 'test_link')


@pytest.mark.parametrize('point,category', [
    ([0, 0, -.02], 'unobserved_swept_volume'),
    ([0, 0, .01], 'unobserved_swept_volume'),
    ([.5, 0, .2], 'outside_fov'),
    ([0, 0, .80], 'observed_obstacle_or_occlusion'),
    ([0, 0, .90], 'observed_obstacle_or_occlusion'),
])
def test_blind_space_and_obstacle_are_not_free(point, category):
    certificate = active._DepthFreeSpace(frame(), np.eye(4))
    with pytest.raises(active.ViewPlanningFailure) as raised:
        certificate.check_cells([point], .004, 'camera')
    assert raised.value.report['category'] == category


def test_single_depth_hole_blocks_entire_covered_cell():
    view = frame()
    view['depth_consensus_m'][50, 50] = 0
    certificate = active._DepthFreeSpace(view, np.eye(4))
    with pytest.raises(active.ViewPlanningFailure) as raised:
        certificate.check_cells([[0, 0, .30]], .004, 'link')
    assert raised.value.report['category'] == 'unknown_depth'


def test_no_raw_depth_fallback():
    view = frame()
    view['depth'] = view.pop('depth_consensus_m')
    with pytest.raises(active.ViewPlanningFailure) as raised:
        active._DepthFreeSpace(view, np.eye(4))
    assert raised.value.report['category'] == 'missing_stable_depth'


def test_covered_boxes_include_interior_not_just_vertices():
    points, radius = active._cover_box([0, 0, 0], [.016, .016, .016])
    assert points.shape == (8, 3)
    assert np.isclose(radius, np.sqrt(3) * .004)
    assert set(np.unique(points)) == {.004, .012}


def test_interval_corners_include_asynchronous_joint_combinations():
    a = np.zeros(6)
    b = np.array([1, -2, 0, 0, 0, 0.])
    corners = list(active._interval_corners(a, b))
    assert len(corners) == 4
    assert any(np.array_equal(x, [1, 0, 0, 0, 0, 0]) for x in corners)
    assert any(np.array_equal(x, [0, -2, 0, 0, 0, 0]) for x in corners)


def fake_planning(monkeypatch, fail=None):
    calls = []

    class Guard:
        check_count = 0

        def __call__(self, q):
            self.check_count += 1
            calls.append(np.asarray(q).copy())
            if fail:
                raise fail

    def pose(q, calibration):
        out = np.eye(4)
        out[:3, 3] = np.asarray(q[:3]) / 1000
        return out

    def solve(target, previous, calibration):
        q = previous.copy()
        q[:3] = target[:3, 3] * 1000
        return q

    monkeypatch.setattr(active, 'make_view_guard', lambda *args, **kwargs: Guard())
    monkeypatch.setattr(active, 'camera_pose', pose)
    monkeypatch.setattr(active, 'solve_ik', solve)
    return calls


def test_left_and_right_targets_are_relative_to_original_anchor(monkeypatch):
    fake_planning(monkeypatch)
    view = frame()
    calibration = {'T_gripper_camera': np.eye(4).tolist()}
    settings = {'anchor_camera_position_m': [0., 0., 0.],
                'anchor_camera_x_base': [1., 0., 0.]}
    left = active.plan_lateral_view(view, np.ones((100, 100)), 'left', calibration, settings)
    view['joint_deg'] = np.array(left['target_deg'])
    right = active.plan_lateral_view(view, np.ones((100, 100)), 'right', calibration, settings)
    assert left['target_camera_position_m'] == [-.03, 0., 0.]
    assert right['target_camera_position_m'] == [.03, 0., 0.]
    assert len(right['path_deg']) > len(left['path_deg'])
    path = np.asarray([right['start_deg'], *right['path_deg']])
    assert np.max(abs(np.diff(path, axis=0))) <= 2. + 1e-12


def test_target_does_not_lower_camera_to_original_anchor_height(monkeypatch):
    fake_planning(monkeypatch)
    view = frame()
    view['joint_deg'][2] = 5.
    result = active.plan_lateral_view(
        view, np.ones((100, 100)), 'left', {'T_gripper_camera': np.eye(4)},
        {'anchor_camera_position_m': [0, 0, 0], 'anchor_camera_x_base': [1, 0, 0]})
    assert result['target_camera_position_m'][2] == .005


def test_checks_entire_actual_command_box_not_only_sample_boxes(monkeypatch):
    calls = fake_planning(monkeypatch)
    result = active.plan_lateral_view(
        frame(), np.ones((100, 100)), 'right', {'T_gripper_camera': np.eye(4)},
        {'anchor_camera_x_base': [1., 1., 0.]})
    endpoint = result['path_deg'][0]
    assert endpoint[0] > .5
    assert any(np.isclose(q[0], endpoint[0]) and np.isclose(q[1], 0.) for q in calls)
    assert any(np.isclose(q[1], endpoint[1]) and np.isclose(q[0], 0.) for q in calls)


def test_cancel_is_not_relabelled_as_blocked_side(monkeypatch):
    fake_planning(monkeypatch)
    class Cancelled(RuntimeError):
        pass
    def cancel():
        raise Cancelled('operator stop')
    with pytest.raises(Cancelled):
        active.plan_lateral_view(frame(), np.ones((100, 100)), 'left',
                                 {'T_gripper_camera': np.eye(4)}, {}, cancel)


def test_unexpected_guard_or_ik_failure_is_not_relabelled(monkeypatch):
    fake_planning(monkeypatch, RuntimeError('device read failed'))
    with pytest.raises(RuntimeError, match='device read failed') as error:
        active.plan_lateral_view(frame(), np.ones((100, 100)), 'left',
                                 {'T_gripper_camera': np.eye(4)}, {})
    assert not isinstance(error.value, active.ViewPlanningFailure)


def test_blocked_side_retains_machine_readable_scope(monkeypatch):
    fake_planning(monkeypatch, active.ViewPlanningFailure(
        'camera blind region', {'category': 'unobserved_swept_volume'}))
    with pytest.raises(active.ViewPlanningFailure) as error:
        active.plan_lateral_view(frame(), np.ones((100, 100)), 'left',
                                 {'T_gripper_camera': np.eye(4)}, {})
    assert error.value.report['category'] == 'unobserved_swept_volume'
    assert 'blind_region_policy' in error.value.report['scope']


def test_taught_view_plans_exact_endpoint_with_shared_six_axis_progress(monkeypatch):
    calls = fake_planning(monkeypatch)
    view = frame()
    target = np.array([-27.651, 64.594, -24.246, 7.803, -49.024, .335])
    result = active.plan_observation_view(view, None, {},
                                          {'observation_joint_deg': target})
    np.testing.assert_allclose(result['path_deg'], [target])
    assert result['interpolation'] == 'six_joint_shared_progress'
    for q in calls:
        fractions = q / target
        np.testing.assert_allclose(fractions, np.full(6, fractions[0]), atol=1e-12)
    path = np.asarray(calls[1:])  # First preflight checks the destination.
    assert np.max(abs(np.diff(path, axis=0))) <= .5 + 1e-12


def test_taught_endpoint_does_not_bypass_free_space_failure(monkeypatch):
    fake_planning(monkeypatch, active.ViewPlanningFailure(
        'camera blind region', {'category': 'unobserved_swept_volume'}))
    target = [-27.651, 64.594, -24.246, 7.803, -49.024, .335]
    with pytest.raises(active.ViewPlanningFailure) as raised:
        active.plan_observation_view(frame(), None, {}, {'observation_joint_deg': target})
    assert raised.value.report['category'] == 'unobserved_swept_volume'
    assert raised.value.report['observation_joint_deg'] == target
