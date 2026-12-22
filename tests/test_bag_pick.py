"""Bag migration checks; no camera or CAN connection."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / 'examples/piper_samples'
sys.path.insert(0, str(SAMPLES))
import bag_pick as bag


def test_observation_route_and_copied_placement():
    c = bag.load_config(bag.CONFIG)
    first = [0., 0., -50.09, 0., 38.021, 0.]
    assert bag.configured_observation(c).tolist() == first
    assert bag.configured_observation(c, second=True).tolist() == [2.594, 2.182, -63.202, -0.683, 45.826, 3.384]
    route = bag.plan_observation_reposition(np.zeros(6), c)
    assert route['target_deg'] == first
    assert len(route['path_deg']) == 102
    path1 = [23.953, 22.369, -84.697, -3.786, 21.068, -2.225]
    for key in ('approach_joint_deg', 'retreat_joint_deg'):
        assert c['placement'][key] == path1
    assert c['placement']['release_joint_deg'] == [88.449, 116.163, -132.634, -.592, 19.054, 18.258]
    assert np.allclose(c['release_joint_rad'], np.radians(c['placement']['release_joint_deg']))
    assert c['lift_m'] == .04
    assert c['close_effort_mNm'] <= 200
    report = bag.waypoint_report(c)
    assert report['status'] == 'fixed_targets_valid'
    assert report['motion_commanded'] is False


@pytest.mark.parametrize('startup_effort',[-.236,.236,-.265,.265,-.266,.266,-.350,.350,-.351,.351])
@pytest.mark.parametrize('peak_samples',[1,3])
def test_direct_close_accepts_one_peak_but_stops_on_three_new_overload_samples(
        monkeypatch,tmp_path,startup_effort,peak_samples):
    c=bag.load_config(bag.CONFIG)
    elapsed=0.;commands=[]
    monkeypatch.setattr(bag.time,'monotonic',lambda:elapsed)
    trace=[(84.6,.049),(83.7,-.129)]+[(80.5,startup_effort)]*peak_samples+[(.7,-.100)]
    class Arm:
        run=tmp_path
        touched_grip=False
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            opening,effort=trace[min(round(elapsed/.05),len(trace)-1)]
            return {'opening_mm':opening,'effort_nm':effort,'enabled':True,
                    'timestamp_s':100.+elapsed,'status_code':64}
        def GripperCtrl(self,*args):commands.append(args)
        def cancel_check(self):pass
        def event(self,*args,**kwargs):pass
        def wait(self,duration):
            nonlocal elapsed
            elapsed+=duration
    arm=Arm();arm.robot=arm
    if peak_samples>=3 and abs(startup_effort)>c['force_limit_nm']:
        with pytest.raises(RuntimeError,match='触发保护'):
            bag.close_handle_direct(arm,np.zeros(6),{'visible_strap_width_m':.020},c)
        failure=json.loads((tmp_path/'gripper_close_failure.json').read_text())
        assert failure['sustained_force_limit_nm']==.265
        assert failure['instant_force_limit_nm']==.350
        assert failure['required_consecutive_samples']==3
        assert not (tmp_path/'contact.json').exists()
    else:
        assert bag.close_handle_direct(arm,np.zeros(6),{'visible_strap_width_m':.020},c)==.7
        assert commands==[(700,150,1,0)]
        assert c['hold_effort_mNm']==150
        assert c['bag_transfer']['hold_effort_mNm']==250
        assert json.loads((tmp_path/'contact.json').read_text())['command_effort_mNm']==150
        assert (tmp_path/'contact.json').exists()


@pytest.mark.parametrize('angles', [[0, 0, 0, 0, -36], [0, 0, 0, 0, np.nan, 0],
                                  [0, 0, 0, 0, -90, 0]])
def test_invalid_observation_rejected(angles):
    with pytest.raises(ValueError):
        bag.configured_observation({'observe_joint_deg': angles})


def test_automatic_observation_requires_zero():
    with pytest.raises(RuntimeError, match='六轴零位'):
        bag.plan_observation_reposition(np.array([5., 0, 0, 0, 0, 0]),
                                       bag.load_config(bag.CONFIG))


@pytest.mark.parametrize('target,reason', [([1, 2], '六个有限'), ([0, -5, -50, 0, 40, 0], '关节 2'),
    ([0, 2, -50, 0, 51, 0], 'J5'), (None, '不同姿态')])
def test_fixed_second_view_configuration_checks_taught_pose(tmp_path,target,reason):
    config=bag.load_config(bag.CONFIG)
    config['second_observe_joint_deg']=None
    assert bag.configured_observation(config,second=True) is None
    config['second_observe_joint_deg']=config['observe_joint_deg'] if target is None else target
    path=tmp_path/'bag.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match=reason):bag.load_config(path)


def test_handle_link_collision_switch_requires_a_boolean(tmp_path):
    config = bag.load_config(bag.CONFIG)
    assert config['check_handle_link_collision'] is False
    config['check_handle_link_collision'] = 'false'
    path = tmp_path/'bag.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='check_handle_link_collision'):
        bag.load_config(path)


def test_bottle_detection_is_not_a_bag():
    with pytest.raises(RuntimeError, match='唯一外卖袋'):
        bag.select_bag([{'category': 'bottle'}], None, (24, 24))


def test_recognition_without_handle_stops_before_geometry_planning(monkeypatch, tmp_path):
    frame = {'color': np.zeros((24, 24, 3), np.uint8),
             'depth': np.ones((24, 24), np.uint16),
             'joint_deg': np.array([0., 0., 0., 0., -36., 0.]),
             'timestamp_s': np.array(1.)}
    mask = np.ones((24, 24), bool)
    path = tmp_path / 'masks.npz'
    np.savez(path, bag=mask)
    network = {'objects': [{'category': 'takeout_bag', 'frame_complete': True,
                            'id': '1', 'bbox': [0, 0, 23, 23], 'mask_key': 'bag',
                            'mask_score': .99, 'parts': []}], 'masks_path': str(path)}
    calls = []

    class Client:
        def analyze(self, *args):
            calls.append('bag_and_handles')
            return network

        def analyze_bottle(self, *args):
            pytest.fail('袋子任务不得调用瓶子专用检测')

    monkeypatch.setattr(bag.guard, 'camera', lambda q: np.eye(4))
    monkeypatch.setattr(bag, 'masked_cloud', lambda *args: (np.zeros((100, 3)), None, .99))
    monkeypatch.setattr(bag, 'publish', lambda *args, **kwargs: None)
    monkeypatch.setattr(bag, 'draw_detection', lambda image, *args: image)
    with pytest.raises(bag.BagRecognitionFailure, match='没有提手实体检测'):
        bag.recognize(frame,tmp_path,Client(),
                      {**bag.load_config(bag.CONFIG),'bag_perception':'whole-bag'},None,lambda:None)
    assert calls == ['bag_and_handles']
    assert not (tmp_path / 'geometry.json').exists()
    assert not (tmp_path / 'plan.json').exists()


def test_handle_hole_cannot_be_selected(monkeypatch):
    mask = np.zeros((24, 24), bool)
    mask[5:19, 5:8] = True
    whole = np.ones((24, 24), bool)
    network = {'objects': [{'category': 'takeout_bag', 'id': '1',
        'bbox': [0, 0, 23, 23], 'mask_key': 'bag', 'mask_score': .99,
        'parts': [{'kind': 'handle_material', 'bbox': [5, 5, 8, 19],
                   'mask_key': 'handle', 'score': .99, 'mask_score': .99}]}]}
    frame = {'depth': np.ones((24, 24)), 'joint_deg': [0, 0, 0, 0, -36, 0]}
    monkeypatch.setattr(bag.guard, 'camera', lambda q: np.eye(4))
    monkeypatch.setattr(bag, 'masked_cloud', lambda *args: (np.zeros((100, 3)), None, .99))
    with pytest.raises(RuntimeError, match='指定点不在提手上'):
        bag.measure_handle(frame, network, {'bag': whole, 'handle': mask}, [12, 12],
                           bag.load_config(bag.CONFIG))


def test_geometry_worker_uses_bag_policy(monkeypatch):
    import bag_geometry_worker as worker
    c = bag.load_config(bag.CONFIG)
    calls = []
    monkeypatch.setattr(bag, 'plan_pick', lambda q, g, c, **kw:
                        calls.append(bag.configured_observation(c).tolist()) or {'status': 'planned'})

    class Connection:
        def __init__(self):
            self.operations = iter([('plan', (np.zeros(6), {'target': 'handle'}, c), {}),
                                    ('close', (), {})])
            self.replies = []
        def recv(self): return next(self.operations)
        def send(self, reply): self.replies.append(reply)
        def close(self): pass

    class Cancelled:
        def is_set(self): return False

    connection = Connection()
    worker._serve(connection, Cancelled())
    assert calls == [c['observe_joint_deg']]
    assert connection.replies[-1]['value']['geometry'] == {'target': 'handle'}


@pytest.mark.parametrize('blocked_stage,j5', [
    (None, -36.), (None, 50.), (None, -50.),
    ('pregrasp', -36.), ('grasp', -36.), ('lift', -36.),
])
def test_pick_planning_checks_only_approach_closure_and_lift(monkeypatch, blocked_stage, j5):
    c = bag.load_config(bag.CONFIG)
    assert c['approach_j5_max_deg'] == 50.
    candidate = {'pixel': [5, 5], 'contact_surface_m': [.4, 0, .3],
                 'T_base_contact': np.eye(4).tolist()}
    q = np.array([0., 20., -20., 0., j5, 0.])
    paths, checks = [], []
    fixed = bag.configured_waypoints(c)

    class Scene:
        soft_contact_evidence = {}
        def __init__(self, *args): pass
        def swept(self, **kwargs): return self
        def check(self, target, *args, **kwargs):
            assert not any(np.allclose(target, point) for point in fixed)
            checks.append(kwargs)
        def path(self, start, target, *args, **kwargs):
            assert not any(np.allclose(target, point) for point in fixed)
            paths.append(kwargs)

    monkeypatch.setattr(bag, 'BagScene', Scene)
    variant = (candidate, 'relative', 0, 0, False, 'local_strap_frame', None,
               0., .006, 'nominal_contact_center', None, None)
    variants = [variant]
    solutions = [q.copy() for _ in range(3)]
    if blocked_stage is not None:
        solutions[('pregrasp', 'grasp', 'lift').index(blocked_stage)][4] = 50.001
        variants.append(variant)
        solutions.extend(q.copy() for _ in range(3))
    solution_iterator = iter(solutions)
    monkeypatch.setattr(bag, 'ordered_grasp_variants', lambda *args: variants)
    monkeypatch.setattr(bag, 'handle_approach_pose', lambda *args: np.eye(4))
    monkeypatch.setattr(bag, 'position_grasp_flange', lambda *args: np.eye(4))
    monkeypatch.setattr(bag, 'require_diagonal_handle_opening', lambda *args: .03)
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad', lambda *args: None)
    monkeypatch.setattr(bag, 'solve_ik', lambda *args: next(solution_iterator))
    monkeypatch.setattr(bag, 'plan_transfer_path', lambda *args: pytest.fail('不得搜索转运路径'))
    monkeypatch.setattr(bag, 'plan_fixed_release', lambda *args: pytest.fail('不得规划释放路径'))
    plan = bag.plan_pick(q, dict(candidate), c)
    assert len(checks) == 30  # Full opening sweeps at observation and pinch.
    assert len(paths) == 3  # Approach, insertion and lift.
    assert paths[-1]['attached'] is True
    assert plan['planning_scope'] == ['approach', 'closure', 'lift']
    assert plan['post_lift_path_planned'] is False
    assert plan['post_lift_geometry_checked'] is False
    assert plan['transfer_waypoints_deg'] == []
    assert plan['approach_j5_max_deg'] == 50.
    rejected = plan['candidate_rejection_details']
    assert len(rejected) == (0 if blocked_stage is None else 1)
    if rejected:
        assert rejected[0]['stage'] == 'approach_joint_envelope'
        assert rejected[0]['error'] == 'J5 超出抓袋规划范围 -50° 至 +50°'


def fixed_arm(tmp_path, bad_endpoint=False):
    class Arm:
        run = tmp_path
        speed = 18
        motion_guard = 'original_motion'
        pose_guard = 'original_pose'
        def __init__(self):
            self.q = np.zeros(6)
            self.opening = .7
            self.hold_effort = 150
            self.touched_arm = False
            self.robot = self
            self.actions = []
        def cancel_check(self): pass
        def wait(self, seconds): pass
        def event(self, *args, **kwargs): pass
        def state(self, **kwargs):
            return {'joints_mdeg': np.rint(self.q * 1000).astype(int).tolist()}
        def grip(self):
            return {'opening_mm': self.opening, 'effort_nm': 0., 'enabled': True}
        def GripperCtrl(self, target, effort, code, zero):
            assert (code,zero)==(1,0)
            self.opening=target/1000
            self.hold_effort=effort
            self.actions.append(('hold',target/1000,effort))
        def MotionCtrl_2(self,*command):
            self.actions.append(('motion_ctrl',*command))
        def JointCtrl(self,*command):
            self.q=np.asarray(command,float)/1000
            self.actions.append(('open_loop_joint',self.q.tolist()))
        def go(self, target, holding=None, **kwargs):
            assert self.pose_guard is None
            assert kwargs['retry_stopped_short'] is False
            if holding is not None:assert self.hold_effort==250
            if self.motion_guard is not None:
                for fraction in (0.,.5,1.):
                    self.motion_guard(self.q+(np.asarray(target)-self.q)*fraction)
            self.q = np.asarray(target, float).copy()
            if bad_endpoint: self.q[0] += 1.
            self.actions.append(('move', np.asarray(target).tolist(), holding))
        def open_empty(self, target, **kwargs):
            self.actions.append(('open', target))
            self.opening = target
            return target
    return Arm()


@pytest.fixture
def reverse_return(monkeypatch):
    import bag_return_path
    def execute(arm,plan,config):
        target=np.asarray(plan['target_deg'])
        assert np.allclose(plan['joint_path_deg'][0],arm.q)
        arm.actions.append(('reverse_path',target.tolist()))
        arm.go(target,retry_stopped_short=False)
        return {'status':'path1_reached','profile':plan['profile']}
    monkeypatch.setattr(bag_return_path,'execute_reverse_return',execute)


def test_post_lift_fixed_sequence_and_guard_restoration(monkeypatch, tmp_path, reverse_return):
    import bottle_resume_release as home
    c = bag.load_config(bag.CONFIG)
    arm = fixed_arm(tmp_path)
    def close_empty(arm, config, *, home_verified=False):
        assert home_verified
        arm.actions.append(('close_empty', config['closed_feedback_mm']))
        arm.opening = config['closed_feedback_mm']
        return {'opening_mm': arm.opening}
    monkeypatch.setattr(home, 'close_empty_at_home', close_empty)
    monkeypatch.setattr(bag, 'publish', lambda *args, **kwargs: None)
    result = bag.finish_fixed_waypoints(arm, .7, c, {'status': 'lift_checked'})
    p1, p2 = [x.tolist() for x in bag.configured_waypoints(c)]
    assert arm.actions == [('hold',0.,250), ('move', p1, .7), ('move', p2, .7),
                           ('open', c['open_feedback_mm']), ('reverse_path',p1), ('move', p1, None),
                           ('move', [0.] * 6, None), ('close_empty', c['closed_feedback_mm'])]
    assert result['post_lift_geometry_checked'] is False
    assert result['sequence'] == ['grasp', 'lift', 'image_1', 'image_2', 'open',
                                  'return_image_1','home',
                                  'close_empty_gripper']
    assert result['placement_return']['status']=='path1_reached'
    outbound=json.loads((tmp_path/'placement_outbound_path.json').read_text())
    returning=json.loads((tmp_path/'placement_return_plan.json').read_text())
    assert returning['joint_path_deg']==[sample['joint_deg'] for sample in reversed(outbound['samples'])]
    assert returning['profile']=='reverse_recorded_placement_feedback'
    assert arm.motion_guard == 'original_motion' and arm.pose_guard == 'original_pose'


def test_failed_fixed_endpoint_stops_before_release(tmp_path):
    arm = fixed_arm(tmp_path, bad_endpoint=True)
    c = bag.load_config(bag.CONFIG)
    with pytest.raises(RuntimeError, match='未到位'):
        bag.finish_fixed_waypoints(arm, .7, c, {})
    assert len(arm.actions) == 3
    assert arm.actions[0] == ('hold',0.,250)
    assert arm.actions[1][0] == 'move'
    assert arm.actions[2][0] == 'move'
    assert not (tmp_path / 'release_completed.json').exists()
    assert arm.motion_guard == 'original_motion' and arm.pose_guard == 'original_pose'


def test_inaccurate_path1_continues_and_reverses_to_actual_departure(monkeypatch, tmp_path, reverse_return):
    config = bag.load_config(bag.CONFIG)
    config['bag_transfer']['close_gripper_after_home'] = False
    path1, _ = bag.configured_waypoints(config)
    actual_path1 = path1 + [1., 0., 0., 0., 0., 0.]
    arm = fixed_arm(tmp_path)
    original = arm.go

    def go(target, **kwargs):
        original(target, **kwargs)
        if np.array_equal(target, path1):
            assert arm.endpoint_position_check is False
            arm.q = actual_path1.copy()

    arm.go = go
    monkeypatch.setattr(bag, 'publish', lambda *args, **kwargs: None)
    result = bag.finish_fixed_waypoints(arm, .7, config, {})
    plan = json.loads((tmp_path / 'placement_return_plan.json').read_text())
    assert plan['target_deg'] == actual_path1.tolist()
    assert plan['joint_path_deg'][-1] == actual_path1.tolist()
    assert plan['path1_position_accuracy_checked'] is False
    assert ('reverse_path', actual_path1.tolist()) in arm.actions
    assert result['home']['status'] == 'zero_reached'
    assert arm.q == pytest.approx(np.zeros(6))
    assert arm.endpoint_position_check is True


def test_missing_placement_feedback_stops_before_release_and_home(tmp_path):
    arm=fixed_arm(tmp_path)
    original=arm.go
    def without_trace(target,**kwargs):
        previous=arm.motion_guard
        arm.motion_guard=None
        try:return original(target,**kwargs)
        finally:arm.motion_guard=previous
    arm.go=without_trace
    with pytest.raises(RuntimeError,match='反馈轨迹不足'):
        bag.finish_fixed_waypoints(arm,.7,bag.load_config(bag.CONFIG),{})
    assert [action[0] for action in arm.actions]==['hold','move','move']
    assert not (tmp_path/'release_completed.json').exists()
    assert not (tmp_path/'result.json').exists()
    assert arm.motion_guard=='original_motion'


def test_failed_reverse_return_does_not_fall_back_to_direct_path1_or_home(monkeypatch,tmp_path):
    import bag_return_path
    arm=fixed_arm(tmp_path)
    def failed_return(*args):
        raise RuntimeError('reverse tracking fault')
    monkeypatch.setattr(bag_return_path,'execute_reverse_return',failed_return)
    with pytest.raises(RuntimeError,match='reverse tracking fault'):
        bag.finish_fixed_waypoints(arm,.7,bag.load_config(bag.CONFIG),{})
    assert [action[0] for action in arm.actions]==['hold','move','move','open']
    assert (tmp_path/'release_completed.json').exists()
    assert not (tmp_path/'home_result.json').exists()
    assert not (tmp_path/'result.json').exists()
    assert arm.motion_guard=='original_motion'


def test_lift_with_two_mm_position_error_continues_through_fixed_sequence(monkeypatch, tmp_path, reverse_return):
    import bottle_resume_release as home
    c = bag.load_config(bag.CONFIG)
    arm = fixed_arm(tmp_path)
    initial = np.array([0., 20., -20., 0., -36., 0.])
    arm.q = initial.copy()
    target = initial.copy(); target[1] += 4.
    poses = []
    def pose(q, model):
        poses.append(np.asarray(q).copy())
        result = np.eye(4); result[2, 3] = q[1] * .01
        return result
    def lift(arm, scene, target, opening, width, attached, contact):
        assert arm.speed == c['lift_speed_percent']
        assert arm.hold_effort==150
        arm.q = np.asarray(target).copy(); arm.q[1] -= .2
        # 0.2 degrees is inside the joint arrival tolerance, but represents
        # 2 mm of vertical error here, as in the recorded failed lift.
        assert (arm.q[1] - initial[1]) * .01 == pytest.approx(.038)
        arm.actions.append(('lift', np.asarray(target).tolist(), width))
    def close_empty(arm, config, *, home_verified=False):
        assert home_verified
        arm.actions.append(('close_empty', config['closed_feedback_mm']))
        arm.opening = config['closed_feedback_mm']
        return {'opening_mm': arm.opening}
    class Scene:
        def swept(self, **kwargs): return self
    monkeypatch.setattr(bag, 'model_pose', pose)
    monkeypatch.setattr(bag, 'move_checked', lift)
    monkeypatch.setattr(bag, 'capture_lift_reference',
                        lambda *args: pytest.fail('不得重新采图复核抬升'))
    monkeypatch.setattr(bag, 'verify_lift',
                        lambda *args: pytest.fail('不得重新识别复核抬升'))
    monkeypatch.setattr(home, 'close_empty_at_home', close_empty)
    monkeypatch.setattr(bag, 'publish', lambda *args, **kwargs: None)
    original_finish = bag.finish_fixed_waypoints
    def finish(*args, attachment, lift_scene):
        assert attachment[0]['grasp_j1_deg'] == initial[0]
        return original_finish(*args)
    monkeypatch.setattr(bag, 'finish_fixed_waypoints', finish)
    result = bag.finish_after_close(arm, {}, None, {}, {'lift_deg': [target.tolist()]},
                                    c, None, initial, .7, Scene())
    p1, p2 = [x.tolist() for x in bag.configured_waypoints(c)]
    assert arm.actions == [('lift', target.tolist(), .7), ('hold',0.,250), ('move', p1, .7),
                           ('move', p2, .7), ('open', c['open_feedback_mm']),
                           ('reverse_path',p1),
                           ('move', p1, None), ('move', [0.] * 6, None),
                           ('close_empty', c['closed_feedback_mm'])]
    assert len(poses) == 1
    assert result['lift']['status'] == 'lift_position_check_skipped'
    assert result['lift']['position_verified'] is False
    assert not (tmp_path / 'lift_check_failure.json').exists()


@pytest.mark.parametrize('fixed_endpoint', [True, False])
def test_real_bag_controller_accepts_and_forwards_endpoint_policy(monkeypatch, fixed_endpoint):
    import gbag_motion
    arm = object.__new__(bag.BagController)
    arm.config = bag.load_config(bag.CONFIG)
    arm.active_segment = 'previous_segment'
    arm.endpoint_motion_active = False
    calls = []
    arm.require_fresh_feedback_after_pause = lambda holding=None: calls.append(('fresh', holding))
    target = np.array([0., 20., -20., 0., -36., 0.])
    def parent_go(self, target, holding=None, *, retry_stopped_short=True):
        calls.append(('endpoint', holding, retry_stopped_short))
        return 'arrived'
    def stream(self, target, holding=None, **kwargs):
        assert kwargs == {'tracking_pause_deg': 2., 'tracking_resume_deg': 1.}
        calls.append(('stream', holding))
    monkeypatch.setattr(bag.Controller, 'go', parent_go)
    monkeypatch.setattr(gbag_motion, 'stream_to_landmark', stream)
    if fixed_endpoint:
        value = arm.go(target, holding=.7, retry_stopped_short=False)
        assert calls == [('fresh', .7), ('endpoint', .7, False)]
    else:
        value = arm.go(target, holding=.7)
        assert calls == [('fresh', .7), ('stream', .7), ('endpoint', .7, True)]
    assert value == 'arrived'
    assert arm.active_segment == 'previous_segment'
    assert arm.endpoint_motion_active is False


def test_real_bag_controller_restores_state_on_failed_fixed_move(monkeypatch):
    arm = object.__new__(bag.BagController)
    arm.active_segment = 'previous_segment'
    arm.endpoint_motion_active = False
    arm.require_fresh_feedback_after_pause = lambda **kwargs: None
    def fail_move(*args, **kwargs):
        raise RuntimeError('反馈故障')
    monkeypatch.setattr(bag.Controller, 'go', fail_move)
    with pytest.raises(RuntimeError, match='反馈故障'):
        arm.go(np.zeros(6), holding=.7, retry_stopped_short=False)
    assert arm.active_segment == 'previous_segment'
    assert arm.endpoint_motion_active is False


@pytest.mark.parametrize('frozen', [False, True])
def test_two_degree_bag_pause_accepts_small_lag_but_stops_stalled_joint(monkeypatch, tmp_path, frozen):
    import gbag_motion as motion
    clock = [0.]
    monkeypatch.setattr(motion.time, 'monotonic', lambda: clock[0])
    events = []
    class Arm:
        run = tmp_path
        speed = 5
        active_segment = None
        touched_arm = False
        def __init__(self):
            self.q = np.array([0., 10., -20., 0., 0., 0.])
            self.robot = self
        def state(self, **kwargs):
            return {'joints_mdeg': np.rint(self.q * 1000).astype(int).tolist()}
        def cancel_check(self): pass
        def MotionCtrl_2(self, *args): pass
        def JointCtrl(self, *values):
            if not frozen:
                self.q = np.asarray(values, float) / 1000
                self.q[4] = max(0., self.q[4] - 1.6)
        def event(self, phase, *args, **kwargs): events.append(phase)
        def wait(self, dt): clock[0] += dt
    arm = Arm()
    target = np.array([0., 10., -20., 0., 10., 0.])
    pause = bag.load_config(bag.CONFIG)['tracking_pause_deg']
    resume = bag.load_config(bag.CONFIG)['tracking_resume_deg']
    if frozen:
        with pytest.raises(RuntimeError, match='关节 5 跟随停滞'):
            motion.stream_to_landmark(arm, target, tracking_pause_deg=pause,
                                      tracking_resume_deg=resume)
        report = json.loads((tmp_path / 'joint_stream_tracking_failure.json').read_text())
        assert report['maximum_allowed_deg'] == 2.
        assert report['resume_limits_deg'] == [1.] * 6
        assert report['stall_seconds'] >= 3.
        assert 2. < report['tracking_error_deg'][4] <= 2.1
    else:
        motion.stream_to_landmark(arm, target, tracking_pause_deg=pause,
                                  tracking_resume_deg=resume)
        assert 'tracking_wait' not in events
        assert not (tmp_path / 'joint_stream_tracking_failure.json').exists()


@pytest.mark.parametrize('opening,accepted', [(-1.1, True), (-2., True), (-2.001, False),
                                            (86., True), (86.001, False)])
def test_bag_observation_feedback_range(monkeypatch, tmp_path, opening, accepted):
    from types import SimpleNamespace
    import bottle_pick as shared
    clock = [0.]
    monkeypatch.setattr(shared.time, 'time', lambda: 100. + clock[0])
    monkeypatch.setattr(shared.time, 'monotonic', lambda: clock[0])
    arm = SimpleNamespace(cancel_check=lambda: None, state=lambda: None,
        grip=lambda: {'opening_mm': opening, 'effort_nm': .016,
                      'timestamp_s': 100. + clock[0], 'enabled': True, 'status_code': 64},
        wait=lambda dt: clock.__setitem__(0, clock[0] + dt))
    kwargs = {'minimum_opening_mm': -2., 'closed_preload_limit_nm': .30,
              'closed_preload_max_opening_mm': 1.7}
    if accepted:
        report = shared.observation_gripper(arm, tmp_path, 'bag', **kwargs)
        assert report['minimum_opening_mm'] == -2.
        assert report['opening_mm'] == opening
        assert len(report['samples']) == 10
    else:
        with pytest.raises(RuntimeError, match='开口超出本机范围 -2–86 mm'):
            shared.observation_gripper(arm, tmp_path, 'bag', **kwargs)
    if opening == -1.1:
        report = shared.observation_gripper(arm, tmp_path, 'bottle_default')
        assert report['opening_mm'] == opening


@pytest.mark.parametrize('recheck,shifted', [(False, False), (False, True), (True, False)])
def test_execution_can_skip_target_depth_recheck_and_uses_live_joint_start(
        monkeypatch, tmp_path, recheck, shifted):
    c = bag.load_config(bag.CONFIG)
    c['recheck_target_before_grasp'] = recheck
    calls = []
    initial = np.array([0., 20., -20., 0., -36., 0.])
    actual_start = initial + ([.4, 0, 0, 0, 0, 0] if shifted else np.zeros(6))
    class Arm:
        run = tmp_path
        speed = 18
        require_open = True
        def __init__(self):
            self.robot = self
            self.q = actual_start.copy()
        def require_fresh_feedback_after_pause(self):
            calls.append('fresh_feedback')
            return self.state()
        def state(self): return {'joints_mdeg': np.rint(self.q * 1000).astype(int).tolist()}
        def cancel_check(self): pass
        def grip(self): return {'opening_mm': 1., 'enabled': True}
        def GripperCtrl(self, *args):
            assert args == (round(c['open_feedback_mm'] * 1000), 150, 1, 0)
            calls.append('open')
        def event(self, *args, **kwargs): pass
        def open_empty(self, *args, **kwargs): pytest.fail('不得等待全开或停稳反馈')
        def wait(self, *args): pytest.fail('张爪后应直接开始接近')
        def capture(self): pytest.fail('关闭复核时不得重新采图')
    class Scene:
        def __init__(self, *args): pass
        def check(self, q, *args, **kwargs):
            if 'open' not in calls:
                np.testing.assert_allclose(q, actual_start)
            calls.append('scene_check')
    def recheck_target(*args):
        calls.append('recheck')
        raise RuntimeError('目标的新深度不足，请重新识别')
    def move(arm, scene, target, *args, **kwargs):
        assert arm.require_open is False
        calls.append('move')
        arm.q = np.asarray(target, float)
    def close(*args):
        calls.append('close')
        return .7
    def finish(*args):
        calls.append('finish')
        return {'status': 'finished'}
    monkeypatch.setattr(bag, 'capture_target_recheck', recheck_target)
    monkeypatch.setattr(bag, 'BagScene', Scene)
    monkeypatch.setattr(bag, 'move_checked', move)
    monkeypatch.setattr(bag, 'close_handle_direct', close)
    monkeypatch.setattr(bag, 'finish_after_close', finish)
    plan = {'T_base_grasp_flange': np.eye(4).tolist(),
            'pregrasp_deg': initial.tolist(), 'grasp_deg': initial.tolist()}
    arm = Arm()
    if recheck:
        with pytest.raises(RuntimeError, match='新深度不足'):
            bag.execute(arm, {}, None, {'source_joint_deg': initial}, plan, c, None, 'grasp')
        assert calls == ['recheck']
    else:
        result = bag.execute(arm, {}, None, {'source_joint_deg': initial}, plan, c, None, 'grasp')
        assert result == {'status': 'finished'}
        assert 'recheck' not in calls
        assert [x for x in calls if x != 'scene_check'] == [
            'fresh_feedback', 'open', 'move', 'move', 'close', 'finish']
        assert json.loads((tmp_path / 'target_recheck.json').read_text())['status'] == 'skipped'
        opening = json.loads((tmp_path / 'gripper_open_command.json').read_text())
        assert opening['status'] == 'commanded' and opening['opening_position_verified'] is False


def test_open_before_approach_keeps_gripper_enable_check(tmp_path):
    class Arm:
        run = tmp_path
        def cancel_check(self): pass
        def grip(self): return {'opening_mm': 1., 'enabled': False}
    with pytest.raises(RuntimeError, match='夹爪失能'):
        bag.open_before_approach(Arm(), bag.load_config(bag.CONFIG))
    assert not (tmp_path / 'gripper_open_command.json').exists()


def capture_controller(monkeypatch, tmp_path, state_results, capture_results):
    """Use the real capture/recovery gateway with fake read-only feedback."""
    clock = [0.]
    monkeypatch.setattr(bag.time, 'monotonic', lambda: clock[0])
    arm = object.__new__(bag.BagController)
    arm.run = tmp_path
    calls = []
    events = []
    state_queue = list(state_results)
    capture_queue = list(capture_results)
    def state(**kwargs):
        calls.append('state')
        value = state_queue.pop(0) if len(state_queue) > 1 else state_queue[0]
        if isinstance(value, Exception): raise value
        return value
    def capture(self):
        calls.append('capture')
        value = capture_queue.pop(0) if len(capture_queue) > 1 else capture_queue[0]
        if isinstance(value, Exception): raise value
        return value
    arm.state = state
    arm.cancel_check = lambda: None
    arm.wait = lambda dt: clock.__setitem__(0, clock[0] + dt)
    arm.event = lambda phase, *args, **kwargs: events.append((phase, kwargs))
    # No robot object is provided; a recovery cannot send control commands.
    monkeypatch.setattr(bag.Controller, 'capture', capture)
    return arm, clock, calls, events


def test_capture_waits_for_fresh_initial_can_before_reading_images(monkeypatch, tmp_path):
    stale = ValueError('反馈未更新或已过期，请检查 CAN')
    fresh = {'timestamps': [100., 100., 100.]}
    frame = {'accepted': True}
    arm, clock, calls, events = capture_controller(
        monkeypatch, tmp_path, [stale, stale, fresh], [(frame, [0.] * 6)])
    assert arm.capture() == (frame, [0.] * 6)
    assert calls == ['state', 'state', 'state', 'capture']
    assert clock[0] == pytest.approx(.04)
    report = json.loads((tmp_path / 'can_feedback_refresh.json').read_text())
    assert report['status'] == 'fresh' and report['attempts'] == 3
    assert report['maximum_feedback_age_s'] == .3
    assert report['motion_commanded'] is False


def test_capture_restarts_full_window_after_mid_capture_stale_feedback(monkeypatch, tmp_path):
    stale = ValueError('反馈未更新或已过期，请检查 CAN')
    arm, _, calls, events = capture_controller(monkeypatch, tmp_path,
        [{'timestamps': [100.] * 3}], [stale, ({'accepted': True}, [0.] * 6)])
    assert arm.capture() == ({'accepted': True}, [0.] * 6)
    assert calls == ['state', 'capture', 'state', 'capture']
    assert len(events) == 1 and events[0][0] == 'capture_feedback_retry'
    assert events[0][1]['motion_commanded'] is False
    assert events[0][1]['maximum_feedback_age_s'] == .3


def test_capture_persistent_stale_can_times_out_without_accepting_images(monkeypatch, tmp_path):
    stale = ValueError('反馈未更新或已过期，请检查 CAN')
    arm, clock, calls, _ = capture_controller(monkeypatch, tmp_path, [stale], [('unused', None)])
    with pytest.raises(RuntimeError, match='收到新的 CAN 反馈'):
        arm.capture()
    assert 'capture' not in calls
    assert 1.2 <= clock[0] < 1.23
    report = json.loads((tmp_path / 'can_feedback_refresh.json').read_text())
    assert report['status'] == 'timeout' and report['maximum_feedback_age_s'] == .3


@pytest.mark.parametrize('during_capture', [False, True])
def test_capture_does_not_retry_controller_faults(monkeypatch, tmp_path, during_capture):
    fault = ValueError('主控制器报告异常，停止调整并检查状态')
    state = {'timestamps': [100.] * 3}
    arm, _, calls, events = capture_controller(monkeypatch, tmp_path,
        [state if during_capture else fault], [fault])
    with pytest.raises(ValueError, match='主控制器报告异常'):
        arm.capture()
    assert calls == (['state', 'capture'] if during_capture else ['state'])
    assert events == []


def test_capture_stale_window_retries_are_bounded(monkeypatch, tmp_path):
    stale = ValueError('反馈未更新或已过期，请检查 CAN')
    arm, _, calls, events = capture_controller(monkeypatch, tmp_path,
        [{'timestamps': [100.] * 3}], [stale])
    with pytest.raises(ValueError, match='反馈未更新或已过期'):
        arm.capture()
    assert calls.count('capture') == 3 and calls.count('state') == 3
    assert len(events) == 2


@pytest.mark.parametrize('first_status', ['planned', 'no_feasible_path', 'no_feasible_handle_grasp',
                                         'planning_timeout', 'start_opening_collision'])
def test_candidate_planning_retries_only_an_exhausted_search(first_status):
    config = bag.load_config(bag.CONFIG)
    calls = []

    def plan_once(q, g, c, timeout):
        calls.append(c)
        if len(calls) == 1 and first_status != 'planned':
            raise bag.BagPlanningFailure('first attempt', {'status': first_status})
        return {'status': 'planned'}

    planner = bag.BagCandidatePlanning(plan_once, 120.)
    if first_status in ('planning_timeout', 'start_opening_collision'):
        with pytest.raises(bag.BagPlanningFailure, match='first attempt') as failure:
            planner.plan([0.] * 6, {}, config)
        assert len(failure.value.planning_report['candidate_rounds']) == 1
    else:
        plan = planner.plan([0.] * 6, {}, config)
        assert plan['winning_candidate_round'] == (1 if first_status == 'planned' else 2)
        assert [row['round'] for row in plan['candidate_rounds']] == list(range(1, len(calls) + 1))
    assert calls[0] is config
    if len(calls) == 2:
        assert calls[1]['planning_max_grasp_candidates'] > config['planning_max_grasp_candidates']
        assert calls[1]['planning_local_orientation_fallbacks'] > config['planning_local_orientation_fallbacks']
        assert calls[1]['base_frame_approach_rotations'] == config['second_round_base_approach_rotations']
        assert calls[1]['base_frame_grasp_adjustments_m'] == config['second_round_base_grasp_adjustments_m']
        assert calls[1]['approach_j5_max_deg'] == config['approach_j5_max_deg']


def test_candidate_planning_respects_timeout_after_exhaustion(monkeypatch):
    clock = iter([4., 6.])
    monkeypatch.setattr(bag.time, 'monotonic', lambda: next(clock))

    def plan_once(q, g, c, timeout):
        assert timeout == 2.
        raise bag.BagPlanningFailure('first attempt', {'status': 'no_feasible_path'})

    planner = bag.BagCandidatePlanning(plan_once, 2.)
    with pytest.raises(bag.BagPlanningFailure, match='未启动第二轮') as failure:
        planner.plan([0.] * 6, {}, {})
    assert failure.value.planning_report['status'] == 'planning_timeout'
    assert len(failure.value.planning_report['candidate_rounds']) == 1
