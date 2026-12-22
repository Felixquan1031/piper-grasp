"""Bottle-only lateral/taught observation planning. No hardware imports or motion.

Target visibility and RGB-D swept-space certification have separate switches.
The default certificate accepts only space in front of valid measured surfaces.
Disabling it leaves unknown space unverified; model collision and joint checks
continue to run. This module never commands hardware.
"""
import itertools
import time

import cv2
import fcl
import numpy as np

from bottle_perception import cloud_from_frame, fit_table
from bottle_planning import solve_ik
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG
from eye_in_hand_toolkit.joint_model import model_pose
from plan_bottle_approach import Scene


DEFAULTS = {
    'enabled': True,
    'max_extra_views': 2,
    'lateral_offset_m': .030,
    'max_camera_displacement_m': .060,
    'max_joint_displacement_deg': 10.,
    'min_target_visible_fraction': .90,
    'target_visibility_check_enabled': True,
    'swept_visibility_check_enabled': True,
    'joint_limit_margin_deg': .5,
    'total_budget_s': 60.,
    'speed_percent': 18,
    'actual_max_opening_m': .070,
}
SCOPE = {
    'collision_model': 'URDF links, gripper, calibrated camera enclosure, measured table',
    'depth_policy': 'all observed objects; no fitted bottle radius; unknown space rejected',
    'blind_region_policy': 'no implicit free box or camera-rear exemption',
    'limitations': 'RGB-D resolution and calibration do not prove thin wires, transparent '
                   'objects or unmodelled camera mounts are absent',
    'commissioning_required_if_blocked': '未验证侧视走廊，需示教并验证或提供外部场景地图',
}


def planning_scope(settings,*,target_tracking_required=True):
    scope = {**SCOPE, 'target_visibility_check_enabled': settings['target_visibility_check_enabled'],
             'target_tracking_required': target_tracking_required,
             'target_visibility_check_applied': bool(target_tracking_required and settings['target_visibility_check_enabled']),
             'swept_visibility_check_enabled': settings['swept_visibility_check_enabled']}
    if not settings['swept_visibility_check_enabled']:
        scope.update(depth_policy='RGB-D swept free-space certification disabled by configuration',
                     blind_region_policy='camera and robot swept visibility unchecked; unknown space unverified')
    return scope


class ViewPlanningFailure(RuntimeError):
    """Expected unsafe/unobservable side; cancellation and device errors differ."""
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = {'status': 'active_view_blocked', 'reason': message,
                       'scope': dict(SCOPE), **(report or {})}


def _blocked(reason, **details):
    raise ViewPlanningFailure(reason, details)


def validate_settings(settings):
    """Bound recovery, travel and speed independently of permissive config input."""
    value = {**DEFAULTS, **dict(settings or {})}
    if not isinstance(value['enabled'], bool):
        raise ValueError('主动观察 enabled 必须为布尔值')
    for key in ('target_visibility_check_enabled', 'swept_visibility_check_enabled'):
        if not isinstance(value[key], bool):
            raise ValueError(f'主动观察 {key} 必须为布尔值')
    for key, low, high in (
            ('lateral_offset_m', .010, .050),
            ('max_camera_displacement_m', .010, .060),
            ('max_joint_displacement_deg', .1, 10.),
            ('joint_limit_margin_deg', .5, 5.),
            ('total_budget_s', 1., 120.),
            ('actual_max_opening_m', .020, .070)):
        if isinstance(value[key], (bool, np.bool_)):
            raise ValueError(f'主动观察 {key} 不能为布尔值')
        v = float(value[key])
        if not np.isfinite(v) or not low <= v <= high:
            raise ValueError(f'主动观察 {key} 必须在 [{low}, {high}]')
        value[key] = v
    visible_fraction = value['min_target_visible_fraction']
    if (isinstance(visible_fraction, (bool, np.bool_))
            or not np.isfinite(float(visible_fraction))
            or not 0 < float(visible_fraction) <= 1):
        raise ValueError('补拍目标最小入画比例必须大于0且不超过1')
    value['min_target_visible_fraction'] = float(visible_fraction)
    speed = value['speed_percent']
    if (isinstance(speed, (bool, np.bool_)) or not np.isfinite(float(speed))
            or int(speed) != speed or not 1 <= speed <= 18):
        raise ValueError('主动观察 speed_percent 必须为 1–18 的整数')
    value['speed_percent'] = int(speed)
    if value['lateral_offset_m'] > value['max_camera_displacement_m']:
        raise ValueError('主动观察横移量超过总位移上限')
    count = value['max_extra_views']
    if isinstance(count, (bool, np.bool_)) or int(count) != count or not 0 <= count <= 2:
        raise ValueError('主动观察最多允许两个额外视角')
    value['max_extra_views'] = int(count)
    for key, size in (('anchor_camera_position_m', 3),
                      ('anchor_camera_x_base', 3), ('anchor_joint_deg', 6),
                      ('observation_joint_deg', 6)):
        if key in value:
            if key == 'observation_joint_deg' and any(
                    isinstance(v, (bool, np.bool_)) for v in np.asarray(value[key], dtype=object).flat):
                raise ValueError('第二观测位必须为六个有限的角度值')
            a = np.asarray(value[key], float)
            if a.shape != (size,) or not np.isfinite(a).all():
                raise ValueError(f'主动观察 {key} 格式无效')
            if key == 'observation_joint_deg':
                bounds = np.asarray(LIMITS_MDEG, float) / 1000
                margin = value['joint_limit_margin_deg']
                if np.any(a < bounds[:, 0] + margin) or np.any(a > bounds[:, 1] - margin):
                    raise ValueError('第二观测位超出关节允许范围')
            value[key] = a.tolist()
    return value


def camera_pose(q, calibration):
    return model_pose(q, calibration['robot_model']) @ np.asarray(
        calibration['T_gripper_camera'], float)


class _MeasuredTable:
    def __init__(self, table):
        self.normal = np.asarray(table['normal'], float)
        self.offset = float(table['offset'])

    def collides_vertices(self, points, collision_object=None):
        return bool(np.min(np.asarray(points) @ self.normal + self.offset) < .015)


def _cover_box(low, high, spacing=.008):
    """Cover a whole model box, not only a sparse set of mesh vertices.

    Each returned centre represents its entire grid cell, enclosed by radius.
    A box includes air around a non-convex mesh; rejecting that air is conservative.
    """
    low, high = np.asarray(low, float), np.asarray(high, float)
    count = np.maximum(1, np.ceil((high - low) / spacing).astype(int))
    width = (high - low) / count
    axes = [lo + (np.arange(n) + .5) * step
            for lo, n, step in zip(low, count, width)]
    centres = np.array(list(itertools.product(*axes)), float)
    return centres, float(np.linalg.norm(width) / 2)


class _DepthFreeSpace:
    """Conservative rectified ray-space certificate using stable depth only."""
    def __init__(self, frame, T_base_camera):
        if 'depth_consensus_m' not in frame:
            _blocked('侧视规划缺少稳定深度，不能将原始单帧或盲区当作自由空间',
                     category='missing_stable_depth')
        raw = np.asarray(frame['depth_consensus_m'], float)
        self.K = np.asarray(frame['camera_matrix'], float)
        distortion = np.asarray(frame.get('distortion', np.zeros(5)), float)
        if (raw.ndim != 2 or self.K.shape != (3, 3)
                or not np.isfinite(self.K).all()
                or not np.isfinite(distortion).all()
                or self.K[0, 0] <= 0 or self.K[1, 1] <= 0):
            raise ValueError('主动观察相机内参或稳定深度格式无效')
        self.height, self.width = raw.shape
        # Rectify conservatively: all four source neighbours must be valid;
        # use their nearest surface, never interpolate across a depth hole.
        map_x, map_y = cv2.initUndistortRectifyMap(
            self.K, distortion, None, self.K, (self.width, self.height), cv2.CV_32FC1)
        x, y = np.floor(map_x).astype(int), np.floor(map_y).astype(int)
        inside = (x >= 0) & (x + 1 < self.width) & (y >= 0) & (y + 1 < self.height)
        x = np.clip(x, 0, self.width - 2)
        y = np.clip(y, 0, self.height - 2)
        valid_raw = np.where(np.isfinite(raw) & (raw > .05) & (raw < 1.2), raw, 0.)
        depth = np.minimum.reduce([valid_raw[y, x], valid_raw[y + 1, x],
                                   valid_raw[y, x + 1], valid_raw[y + 1, x + 1]])
        self.depth = np.where(inside, depth, 0.)
        self.T_camera_base = np.linalg.inv(T_base_camera)

    def check_cells(self, world, radius, name, clearance=.008):
        p = (np.asarray(world) @ self.T_camera_base[:3, :3].T
             + self.T_camera_base[:3, 3])
        radius = float(radius) + clearance
        if np.any(p[:, 2] - radius <= .05):
            _blocked(f'{name} 扫掠进入相机后方或近距盲区；未验证侧视走廊，'
                     '需示教并验证或提供外部场景地图',
                     category='unobserved_swept_volume', link=name,
                     minimum_camera_z_m=float(np.min(p[:, 2] - radius)))
        for x, y, z in p:
            # The enclosing cube projects to an enclosing rectangle in the
            # rectified camera. Check *every* covered pixel, including holes.
            xs = [(x + dx) / (z + dz) for dx in (-radius, radius)
                  for dz in (-radius, radius)]
            ys = [(y + dy) / (z + dz) for dy in (-radius, radius)
                  for dz in (-radius, radius)]
            u0 = int(np.floor(min(xs) * self.K[0, 0] + self.K[0, 2])) - 2
            u1 = int(np.ceil(max(xs) * self.K[0, 0] + self.K[0, 2])) + 2
            v0 = int(np.floor(min(ys) * self.K[1, 1] + self.K[1, 2])) - 2
            v1 = int(np.ceil(max(ys) * self.K[1, 1] + self.K[1, 2])) + 2
            if u0 < 0 or v0 < 0 or u1 >= self.width or v1 >= self.height:
                _blocked(f'{name} 扫掠超出有效视野；未验证侧视走廊，需示教并验证或提供外部场景地图',
                         category='outside_fov', link=name)
            patch = self.depth[v0:v1 + 1, u0:u1 + 1]
            if np.any(patch <= .05):
                _blocked(f'{name} 扫掠区域存在无效深度，不能证明可以通过',
                         category='unknown_depth', link=name)
            if np.min(patch) <= z + radius:
                _blocked(f'{name} 扫掠接近已观测物体或进入其后方遮挡区',
                         category='observed_obstacle_or_occlusion', link=name,
                         observed_depth_m=float(np.min(patch)),
                         required_depth_m=float(z + radius))


class _ViewGuard:
    def __init__(self, frame, mask, calibration, settings, cancel,
                 observation_target_deg=None):
        self.settings = validate_settings(settings)
        self.cancel = cancel
        self.cancel()
        self.calibration = calibration
        self.q0 = np.asarray(frame['joint_deg'], float)
        if self.q0.shape != (6,) or not np.isfinite(self.q0).all():
            raise ValueError('主动观察需要采图时的六个实测关节角')
        self.observation_target = (None if observation_target_deg is None else np.asarray(
            validate_settings({**self.settings, 'observation_joint_deg':
                               observation_target_deg})['observation_joint_deg'], float))
        self.camera0 = camera_pose(self.q0, calibration)
        self.anchor = np.asarray(self.settings.get(
            'anchor_camera_position_m', self.camera0[:3, 3]), float)
        self.anchor_q = np.asarray(self.settings.get('anchor_joint_deg', self.q0), float)
        self.free = _DepthFreeSpace(frame, self.camera0)
        self.track_target = mask is not None
        if not self.track_target and self.observation_target is None:
            _blocked('自动侧视需要已检测的目标掩膜', category='target_mask')
        if self.track_target:
            mask = np.asarray(mask, bool)
            if mask.shape != self.free.depth.shape or np.count_nonzero(mask) < 30:
                _blocked('主动观察缺少唯一目标掩膜，不能安全维持目标跟踪', category='target_mask')
        measured = {**frame, 'depth': frame['depth_consensus_m']}
        points, uv = cloud_from_frame(measured, self.camera0, stride=2)
        selected = (mask[uv[:, 1].astype(int), uv[:, 0].astype(int)]
                    if self.track_target else np.zeros(len(points), dtype=bool))
        self.target_points = points[selected]
        if self.track_target and len(self.target_points) < 30:
            _blocked('主动观察目标有效深度不足，无法确定安全观察方向', category='target_depth')
        try:
            self.table = fit_table(points[~selected])
        except RuntimeError as error:
            _blocked('侧视前桌面平面无法可靠验证：' + str(error), category='table_geometry')
        self.cancel()
        self.scene = Scene(calibration, [10., 10., .01],
                           opening=self.settings['actual_max_opening_m'],
                           gripper_offset_m=[0., .0027, 0.], check_can=False,
                           table_geometry=_MeasuredTable(self.table))
        self.transforms0 = self.scene.transforms(self.q0)
        self.boxes = {name: _cover_box(np.min(v, axis=0), np.max(v, axis=0))
                      for name, v in self.scene.vertices.items() if name != 'base_link'}
        half = self.scene.camera_dimensions_m / 2
        centre = self.scene.camera_center_camera_m
        self.camera_box = _cover_box(centre - half, centre + half)
        self.check_count = 0

    def __call__(self, q):
        try:
            return self._check(q)
        except ViewPlanningFailure as error:
            error.report['scope'] = planning_scope(self.settings,
                target_tracking_required=getattr(self,'track_target',True))
            raise

    def _check(self, q):
        self.cancel()
        q = np.asarray(q, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('主动观察关节反馈无效')
        bounds = np.asarray(LIMITS_MDEG, float) / 1000
        margin = self.settings['joint_limit_margin_deg']
        if np.any(q < bounds[:, 0] + margin) or np.any(q > bounds[:, 1] - margin):
            _blocked('侧视关节接近或超出名义限位', category='joint_limit', joint_deg=q.tolist())
        if (self.observation_target is None and
                np.max(abs(q - self.anchor_q)) > self.settings['max_joint_displacement_deg']):
            _blocked('侧视累计关节变化超过上限', category='joint_displacement')
        cam = camera_pose(q, self.calibration)
        distance = float(np.linalg.norm(cam[:3, 3] - self.anchor))
        if (self.observation_target is None and
                distance > self.settings['max_camera_displacement_m'] + 1e-6):
            _blocked('侧视相机累计位移超过上限', category='camera_displacement')
        # A local lateral translation cannot descend (apart from IK tolerance).
        # A taught endpoint has its own checked six-axis route and may descend.
        if self.observation_target is None and cam[2, 3] < self.camera0[2, 3] - .0005:
            _blocked('侧视相机高度下降', category='camera_descends')
        visible_fraction = minimum_visible_fraction = None
        if self.settings['target_visibility_check_enabled'] and getattr(self, 'track_target', True):
            target_camera = (self.target_points - cam[:3, 3]) @ cam[:3, :3]
            if np.any(target_camera[:, 2] <= .05):
                _blocked('侧视后目标进入近距盲区', category='target_visibility')
            projected = target_camera[:, :2] / target_camera[:, 2, None]
            u = projected[:, 0] * self.free.K[0, 0] + self.free.K[0, 2]
            v = projected[:, 1] * self.free.K[1, 1] + self.free.K[1, 2]
            visible = ((u >= 8) & (u < self.free.width - 8)
                       & (v >= 8) & (v < self.free.height - 8))
            visible_fraction = float(np.mean(visible))
            minimum_visible_fraction = self.settings['min_target_visible_fraction']
            if visible_fraction < minimum_visible_fraction:
                _blocked(f'补拍目标预测入画 {int(visible.sum())}/{len(visible)} 点'
                         f'（{visible_fraction:.2%}），低于要求 {minimum_visible_fraction:.0%}',
                         category='target_visibility',
                         observed_target_fraction_in_view=visible_fraction,
                         minimum_target_fraction_in_view=minimum_visible_fraction,
                         target_points_in_view=int(visible.sum()),
                         target_points_total=len(visible))
        problems = self.scene.check(q)['problems']
        if problems:
            _blocked('侧视路径模型碰撞：' + ', '.join(problems),
                     category='model_collision', problems=problems)
        # The camera's rigid mounting overlaps gripper_base in the URDF.
        # No other robot link receives an implicit contact exemption.
        for name, obj in self.scene.objects.items():
            if name == 'gripper_base':
                continue
            if fcl.distance(self.scene.camera_object, obj) < .003:
                _blocked('侧视相机接近机械臂：' + name,
                         category='camera_robot_collision', link=name)
        if self.settings['swept_visibility_check_enabled']:
            transforms = self.scene.transforms(q)
            if not np.allclose(cam, self.camera0, atol=1e-10, rtol=0):
                points, radius = self.camera_box
                self.free.check_cells(points @ cam[:3, :3].T + cam[:3, 3], radius, 'camera')
            for name, (points, radius) in self.boxes.items():
                t = transforms[name]
                if np.allclose(t, self.transforms0[name], atol=1e-10, rtol=0):
                    continue
                self.free.check_cells(points @ t[:3, :3].T + t[:3, 3], radius, name)
        self.check_count += 1
        return {'camera_displacement_m': distance, 'joint_deg': q.tolist(),
                'target_tracking_required': getattr(self, 'track_target', True),
                'target_visibility_check_applied': bool(self.settings['target_visibility_check_enabled']
                                                       and getattr(self,'track_target',True)),
                'observed_target_fraction_in_view': visible_fraction,
                'minimum_target_fraction_in_view': minimum_visible_fraction,
                'target_visibility_check_enabled': self.settings['target_visibility_check_enabled'],
                'swept_visibility_check_enabled': self.settings['swept_visibility_check_enabled']}


def make_view_guard(frame, mask, calibration, settings, cancel=lambda: None, *,
                    observation_target_deg=None):
    """Return a callable check(q) based on the current fresh RGB-D capture.

    Callers must also retain their communication, force and cancellation guards;
    this geometry guard neither authorizes hardware movement nor catches them.
    """
    return _ViewGuard(frame, mask, calibration, settings, cancel, observation_target_deg)


def plan_observation_view(frame, mask, calibration, settings, cancel=lambda: None):
    """Check a user-taught six-axis observation endpoint without moving hardware.

    Local lateral-view travel bounds do not describe a taught endpoint. Joint
    limits and model collisions still apply; target visibility and observed
    free-space checks obey their switches. Teaching the endpoint alone does not
    certify its corridor.
    All six axes share the same interpolation fraction; no joint leads alone.
    A None mask starts an independent observation at the taught endpoint: scene
    depth/table/model checks remain, without requiring a target in the old view.
    """
    settings = validate_settings(settings)
    if 'observation_joint_deg' not in settings:
        raise ValueError('缺少第二观测位 observation_joint_deg')
    if not settings['enabled'] or settings['max_extra_views'] == 0:
        _blocked('主动补拍已禁用', category='disabled')
    started = time.monotonic()
    target = np.asarray(settings['observation_joint_deg'], float)
    start = np.asarray(frame['joint_deg'], float)
    if start.shape != (6,) or not np.isfinite(start).all():
        raise ValueError('第二观测位规划需要采图时的六个实测关节角')
    if np.max(abs(target - start)) <= .35:
        _blocked('已经位于第二观测位，重复采图不能提供新的观察角度',
                 category='already_at_view')

    def checkpoint():
        cancel()
        if time.monotonic() - started > settings['total_budget_s']:
            _blocked('第二观测位规划达到时间预算', category='planning_timeout')

    guard = make_view_guard(frame, mask, calibration, settings, checkpoint,
                            observation_target_deg=target)
    samples = max(1, int(np.ceil(np.max(abs(target - start)) / .5)))
    try:
        # Reject an unusable destination before checking the complete corridor.
        guard(target)
        for q in np.linspace(start, target, samples + 1):
            checkpoint()
            guard(q)
    except ViewPlanningFailure as error:
        error.report.update(observation_joint_deg=target.tolist(),
                            interpolation='six_joint_shared_progress',
                            scope=planning_scope(settings,target_tracking_required=mask is not None))
        raise
    camera_start, camera_target = camera_pose(start, calibration), camera_pose(target, calibration)
    return {'status': 'observation_view_planned', 'side': 'observation_2',
            'target_tracking_required': mask is not None,
            'start_deg': start.tolist(), 'target_deg': target.tolist(),
            'observation_target_deg': target.tolist(), 'path_deg': [target.tolist()],
            'target_camera_position_m': camera_target[:3, 3].tolist(),
            'camera_displacement_m': float(np.linalg.norm(
                camera_target[:3, 3] - camera_start[:3, 3])),
            'interpolation': 'six_joint_shared_progress',
            'checked_configurations': guard.check_count,
            'speed_percent': settings['speed_percent'],
            'scope': planning_scope(settings,target_tracking_required=mask is not None),
            'elapsed_s': time.monotonic() - started}


def _interval_corners(a, b):
    active = np.flatnonzero(abs(b - a) > 1e-9)
    for choose in itertools.product((0, 1), repeat=len(active)):
        q = a.copy()
        for index, end in zip(active, choose):
            q[index] = (a, b)[end][index]
        yield q


def plan_lateral_view(frame, mask, side, calibration, settings, cancel=lambda: None):
    """Plan a <=50 mm camera-local horizontal side view without moving hardware.

    Both sides are relative to the same original camera anchor. Holding camera
    orientation preserves approximate gaze; this is not a fixed J1/J5 shortcut.
    All waypoints, <=0.5-degree samples and asynchronous joint-box corners must
    pass before an executor receives any motion target.
    """
    settings = validate_settings(settings)
    if side not in ('left', 'right'):
        raise ValueError('side 必须为 left 或 right')
    if not settings['enabled'] or settings['max_extra_views'] == 0:
        _blocked('主动侧视已禁用', category='disabled', side=side)
    started = time.monotonic()

    def checkpoint():
        cancel()  # Cancellation is never converted into an ordinary rejected side.
        if time.monotonic() - started > settings['total_budget_s']:
            _blocked('侧视规划达到时间预算', category='planning_timeout', side=side)

    guard = make_view_guard(frame, mask, calibration, settings, checkpoint)
    q0 = np.asarray(frame['joint_deg'], float)
    cam0 = camera_pose(q0, calibration)
    anchor = np.asarray(settings.get('anchor_camera_position_m', cam0[:3, 3]), float)
    direction = np.asarray(settings.get('anchor_camera_x_base', cam0[:3, 0]), float).copy()
    direction[2] = 0.
    if np.linalg.norm(direction) < .25:
        _blocked('相机横轴接近竖直，无法定义稳定的水平侧视方向', category='lateral_direction')
    direction /= np.linalg.norm(direction)
    destination = anchor + (-1 if side == 'left' else 1) * settings['lateral_offset_m'] * direction
    destination[2] = max(cam0[2, 3], anchor[2])
    if np.linalg.norm(destination - cam0[:3, 3]) < .002:
        _blocked('相机已经位于该侧视位置', category='already_at_view', side=side)
    inverse_hand_eye = np.linalg.inv(np.asarray(calibration['T_gripper_camera'], float))
    # Solve a Cartesian translation in <=5 mm increments before limiting joint
    # command increments to 2 degrees. No lower observation position is used.
    count = max(1, int(np.ceil(np.linalg.norm(destination - cam0[:3, 3]) / .005)))
    path, previous = [], q0.copy()
    guard(q0)
    for fraction in np.linspace(0., 1., count + 1)[1:]:
        checkpoint()
        target_camera = cam0.copy()
        target_camera[:3, 3] += fraction * (destination - cam0[:3, 3])
        try:
            solution = solve_ik(target_camera @ inverse_hand_eye, previous, calibration)
        except RuntimeError as error:
            # solve_ik is a pure numerical function, with no cancellation or
            # device calls. Only its documented infeasibility is a skipped side.
            if str(error) != '目标姿态不可达或 IK 未收敛':
                raise
            _blocked('侧视 IK 不可达或未收敛', category='ik', side=side)
        segments = max(1, int(np.ceil(np.max(abs(solution - previous)) / 2.)))
        origin = previous.copy()
        for end in np.linspace(origin, solution, segments + 1)[1:]:
            # The controller receives the whole <=2-degree endpoint, not each
            # inspection sample. Check the entire asynchronous command box:
            # one axis may reach its endpoint before any other axis moves.
            for corner in _interval_corners(previous, end):
                checkpoint()
                guard(corner)
            samples = max(1, int(np.ceil(np.max(abs(end - previous)) / .5)))
            before = previous.copy()
            for after in np.linspace(previous, end, samples + 1)[1:]:
                checkpoint()
                for corner in _interval_corners(before, after):
                    guard(corner)
                before = after
            path.append(end.tolist())
            previous = end.copy()
    final_camera = camera_pose(previous, calibration)
    return {'status': 'lateral_view_planned', 'side': side,
            'path_deg': path, 'target_deg': previous.tolist(),
            'start_deg': q0.tolist(), 'anchor_camera_position_m': anchor.tolist(),
            'anchor_camera_x_base': direction.tolist(),
            'target_camera_position_m': destination.tolist(),
            'actual_camera_position_m': final_camera[:3, 3].tolist(),
            'camera_displacement_m': float(np.linalg.norm(final_camera[:3, 3] - anchor)),
            'checked_configurations': guard.check_count,
            'speed_percent': settings['speed_percent'], 'scope': planning_scope(settings),
            'elapsed_s': time.monotonic() - started}
