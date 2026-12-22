"""Bottle release continuation tests. Never connect CAN or a camera."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples/piper_samples'))
import bottle_resume_release as resume

START = np.array([21.413, 98.222, -67.476, -44.032, -58.083, 33.092])
RELEASE = np.array([-149.3, 114.305, -112.758, 1.547, 22.976, 0])
CONFIG = {'bottle_transfer': {'fold_j2_deg': 40, 'fold_j3_deg': -120},
          'actual_max_opening_m': .070, 'open_feedback_mm': 85.4}


def test_only_one_axis_per_leg_and_clockwise_only_after_folding():
    nodes = resume.transfer_nodes(START, RELEASE, CONFIG)
    previous = START
    for node in nodes:
        target = np.asarray(node['joint_deg'])
        assert np.count_nonzero(abs(target - previous) > 1e-8) == 1
        if node['axis'] == 0:
            assert previous[1:3] == pytest.approx([40, -120])
            assert target[0] < previous[0]
        else:
            assert target[0] == previous[0]
        previous = target
    assert previous == pytest.approx(RELEASE)


def test_wrong_direction_and_invalid_fold_rejected():
    wrong = RELEASE.copy(); wrong[0] = 30
    with pytest.raises(RuntimeError, match='顺时针'):
        resume.transfer_nodes(START, wrong, CONFIG)
    with pytest.raises(ValueError, match='内收'):
        resume.transfer_nodes(START, RELEASE, {
            **CONFIG, 'bottle_transfer': {'fold_j2_deg': 90, 'fold_j3_deg': -120}})


@pytest.mark.parametrize('profile', ['legacy', 'low_v2'])
@pytest.mark.parametrize('span', [180., 180.09666778984456, 181.])
def test_j1_span_allows_at_most_one_extra_degree_without_changing_poses(profile, span):
    config = CONFIG if profile == 'legacy' else resume.bottle.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    start = START.copy(); start[0] = RELEASE[0] + span
    original = start.copy()
    nodes = resume.transfer_nodes(start, RELEASE, config)
    turn = next(row for row in nodes if row['name'] == 'clockwise_turn')
    assert turn['joint_deg'][0] == RELEASE[0]
    assert nodes[-1]['joint_deg'] == pytest.approx(RELEASE)
    np.testing.assert_array_equal(start, original)


@pytest.mark.parametrize('span', [181.001, 182.])
def test_j1_span_above_allowance_reports_actual_travel(span):
    start = START.copy(); start[0] = RELEASE[0] + span
    with pytest.raises(RuntimeError, match=f'J1 行程 {span:.6f}°.*181°.*临时余量 1°'):
        resume.transfer_nodes(start, RELEASE, CONFIG)


@pytest.mark.parametrize('span', [182.022656, 183.])
def test_bottle_config_can_allow_bounded_three_degree_j1_excess(span):
    config = {**CONFIG, 'bottle_transfer': {
        **CONFIG['bottle_transfer'], 'j1_span_allowance_deg': 3.}}
    start = START.copy(); start[0] = RELEASE[0] + span
    nodes = resume.transfer_nodes(start, RELEASE, config)
    assert next(row for row in nodes if row['name'] == 'clockwise_turn')['joint_deg'][0] == RELEASE[0]


def test_bottle_configured_j1_allowance_does_not_accept_more_than_three_degrees():
    config = {**CONFIG, 'bottle_transfer': {
        **CONFIG['bottle_transfer'], 'j1_span_allowance_deg': 3.}}
    start = START.copy(); start[0] = RELEASE[0] + 183.001
    with pytest.raises(RuntimeError, match=r'J1 行程 183\.001000°.*183°.*临时余量 3°'):
        resume.transfer_nodes(start, RELEASE, config)


@pytest.mark.parametrize('allowance', [True, -.001, 3.001, float('nan')])
def test_bottle_configured_j1_allowance_is_strictly_bounded(allowance):
    config = {**CONFIG, 'bottle_transfer': {
        **CONFIG['bottle_transfer'], 'j1_span_allowance_deg': allowance}}
    with pytest.raises(ValueError, match='0–3°'):
        resume.transfer_nodes(START, RELEASE, config)


@pytest.mark.parametrize('reverse_delta', [0., .1, 1.])
def test_j1_allowance_never_permits_reverse_or_stationary_transfer(reverse_delta):
    release = RELEASE.copy(); release[0] = START[0] + reverse_delta
    with pytest.raises(RuntimeError, match='顺时针'):
        resume.transfer_nodes(START, release, CONFIG)


def test_j1_span_allowance_does_not_relax_joint_limits():
    start = START.copy(); start[0] = 30.
    release = RELEASE.copy(); release[0] = -150.5  # Only 180.5° travel, but illegal endpoint.
    with pytest.raises(ValueError, match='名义范围'):
        resume.transfer_nodes(start, release, CONFIG)


def test_j1_span_allowance_still_requires_full_collision_check(monkeypatch):
    start = START.copy(); start[0] = 30.79666778984454
    checked = []
    def reject(q, *args):
        checked.append(np.asarray(q).copy())
        raise RuntimeError('simulated transfer collision')
    monkeypatch.setattr(resume, 'check_transfer_pose', reject)
    with pytest.raises(RuntimeError, match='simulated transfer collision'):
        resume.plan_transfer(start, RELEASE, {}, np.eye(4), CONFIG)
    np.testing.assert_array_equal(checked[0], start)


@pytest.mark.parametrize('change', ['pose', 'width', 'force', 'disabled', 'nan'])
def test_resume_rejects_changed_held_state(change):
    source = {'joint_deg': START, 'result': {'gripper': {'opening_mm': 61.4}}}
    grip = {'opening_mm': 61.4, 'effort_nm': -.528, 'enabled': True}
    q = START.copy()
    if change == 'pose': q[1] += 1
    if change == 'width': grip['opening_mm'] = 70
    if change == 'force': grip['effort_nm'] = -.7
    if change == 'disabled': grip['enabled'] = False
    if change == 'nan': grip['effort_nm'] = float('nan')
    with pytest.raises(RuntimeError): resume.verify_held(source, q, grip)


def test_exact_held_feedback_accepted():
    assert resume.verify_held({'joint_deg': START, 'result': {'gripper': {'opening_mm': 61.4}}},
        START, {'opening_mm': 61.4, 'effort_nm': -.528, 'enabled': True}) == 61.4


def test_source_claim_is_atomic_and_not_overwritten(tmp_path):
    resume.claim_source(tmp_path, tmp_path / 'first')
    with pytest.raises(FileExistsError): resume.claim_source(tmp_path, tmp_path / 'second')
    assert json.loads((tmp_path / resume.CLAIM).read_text())['run'].endswith('/first')


class FakeArm:
    def __init__(self, run, stop_on=None):
        self.run = run
        self.motion_guard = self.pose_guard = None
        self.q = START.copy()
        self.commands = []
        self.stop_on = stop_on

    def state(self, holding=None):
        return {'joints_mdeg': np.rint(self.q * 1000).astype(int).tolist()}

    def grip(self):
        return {'opening_mm': 61.4, 'effort_nm': -.528, 'enabled': True,
                'timestamp_s': time.time(), 'status_code': 64}

    def cancel_check(self): pass
    def event(self, *args, **kwargs): pass

    def go(self, q, holding=None, *, retry_stopped_short=True):
        assert holding == 61.4
        assert self.motion_guard is None and self.pose_guard is not None
        assert retry_stopped_short is False
        if len(self.commands) == self.stop_on:
            raise RuntimeError('simulated motion failure')
        self.q = np.asarray(q)
        self.pose_guard(self.q)
        self.commands.append(('joint', self.q.tolist()))

    def open_empty(self, target, **kwargs):
        assert self.q == pytest.approx(RELEASE)
        assert kwargs['initial_effort_limit_nm'] is None
        assert kwargs['effort_mNm'] == 100
        self.commands.append(('open', target))
        return target


def test_no_regrasp_or_home_and_release_only_after_arrival(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, 'check_pose', lambda *args: .04)
    arm = FakeArm(tmp_path)
    plan = {'waypoints': resume.transfer_nodes(START, RELEASE, CONFIG), 'release_deg': RELEASE.tolist()}
    result = resume.transfer_and_release(arm, plan, 61.4, {}, np.eye(4), CONFIG)
    assert [cmd[0] for cmd in arm.commands] == ['joint'] * 8 + ['open']
    assert result['status'] == 'bottle_fixed_basket_release_completed'
    assert not result['automatic_home'] and not result['automatic_retreat']
    assert not result['physical_release_visually_verified']
    assert arm.motion_guard is None and arm.pose_guard is None


def test_motion_failure_does_not_open(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, 'check_pose', lambda *args: .04)
    arm = FakeArm(tmp_path, stop_on=3)
    plan = {'waypoints': resume.transfer_nodes(START, RELEASE, CONFIG), 'release_deg': RELEASE.tolist()}
    with pytest.raises(RuntimeError, match='simulated'):
        resume.transfer_and_release(arm, plan, 61.4, {}, np.eye(4), CONFIG)
    assert all(cmd[0] != 'open' for cmd in arm.commands)
    assert arm.motion_guard is None and arm.pose_guard is None


def test_final_pose_error_does_not_open(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, 'check_pose', lambda *args: .04)
    arm = FakeArm(tmp_path)
    nodes = resume.transfer_nodes(START, RELEASE, CONFIG)
    nodes[-1]['joint_deg'][2] -= 1
    plan = {'waypoints': nodes, 'release_deg': RELEASE.tolist()}
    with pytest.raises(RuntimeError, match='未到标定'):
        resume.transfer_and_release(arm, plan, 61.4, {}, np.eye(4), CONFIG)
    assert all(cmd[0] != 'open' for cmd in arm.commands)


def test_execute_requires_operator_confirmation_before_loading(monkeypatch):
    monkeypatch.setattr(resume, 'load_source', lambda *_: pytest.fail('must not read/execute'))
    with pytest.raises(SystemExit): resume.main(['--source-run', 'unused', '--execute'])


def test_recorded_lift_transfer_has_no_model_collision():
    path = ROOT / 'results/user_samples/20260922_165047_bottle'
    if not (path / 'result.json').exists(): pytest.skip('recorded lift not installed')
    result = json.loads((path / 'result.json').read_text())
    lift = json.loads((path / 'lift_plan.json').read_text())
    geometry_source = Path(json.loads((path / 'resume_validation.json').read_text())['source_run'])
    geometry = json.loads((geometry_source / 'geometry.json').read_text())
    plan = resume.plan_transfer(np.asarray(result['state']['joints_mdeg']) / 1000,
        RELEASE, geometry, np.asarray(lift['T_flange_object']), CONFIG)
    assert plan['minimum_support_clearance_m'] > .025
    assert plan['j1_delta_deg'] == pytest.approx(-170.713)
    assert plan['samples_checked'] > 800
    assert 'takeout_bag' in plan['unmodelled_obstacles']


@pytest.mark.parametrize('change', ['already_used', 'released', 'error', 'short_lift', 'pose', 'transform'])
def test_source_rejects_unsafe_or_replayed_history(tmp_path, monkeypatch, change):
    monkeypatch.setattr(resume.common, 'ROOT', tmp_path)
    source = tmp_path / 'results/user_samples/lift'
    geometry_source = tmp_path / 'results/user_samples/grasp'
    source.mkdir(parents=True); geometry_source.mkdir()
    (geometry_source / 'geometry.json').write_text('{}')
    result = {'status': 'bottle_pick_verified', 'automatic_release': False,
              'model_lift_mm': [0, 0, 40], 'state': {'joints_mdeg': (START * 1000).tolist()}}
    lift = {'lift_deg': START.tolist(), 'T_flange_object': np.eye(4).tolist()}
    if change == 'already_used': (source / resume.CLAIM).write_text('{}')
    if change == 'released': result['automatic_release'] = True
    if change == 'error': (source / 'ERROR.json').write_text('{}')
    if change == 'short_lift': result['model_lift_mm'][2] = 10
    if change == 'pose': lift['lift_deg'][1] -= 1
    if change == 'transform': lift['T_flange_object'][0][0] = 3
    for name, value in [('result', result), ('lift_plan', lift),
                        ('contact', {'status': 'post_contact_centering_seated'}),
                        ('resume_validation', {'source_run': str(geometry_source)})]:
        (source / f'{name}.json').write_text(json.dumps(value))
    with pytest.raises((ValueError, RuntimeError)):
        resume.load_source(source)


def test_low_route_folds_only_after_wrist_and_preserves_fixed_release():
    config = resume.bottle.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    nodes = resume.transfer_nodes(START, RELEASE, config)
    assert nodes[0]['joint_deg'][1] == 80
    assert nodes[1]['axis'] == 4
    turn = next(row for row in nodes if row['name'] == 'clockwise_turn')
    assert turn['joint_deg'] == pytest.approx([-149.3, 40, -45, 0, 45, 0])
    previous = START
    for node in nodes[:-1]:
        q = np.asarray(node['joint_deg'])
        assert np.count_nonzero(abs(q - previous) > 1e-8) <= 1
        previous = q
    finish = nodes[-1]
    assert finish['name'] == 'basket_release_direct'
    assert finish['coordinated'] and finish['axis'] is None
    assert finish['execution_profile'] == 'single_endpoint_then_check'
    assert 'tracking_pause_deg' not in finish
    assert finish['joint_deg'] == pytest.approx(RELEASE)


def test_coordinated_release_sends_only_endpoint(tmp_path,monkeypatch):
    config=resume.bottle.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    nodes=resume.transfer_nodes(START,RELEASE,config)
    monkeypatch.setattr(resume,'check_transfer_pose',lambda *args:.04)
    monkeypatch.setattr('gbag_motion.stream_to_landmark',
                        lambda *a,**kw:pytest.fail('must not stream intermediate goals'))
    arm=FakeArm(tmp_path)
    result=resume.transfer_and_release(arm,{'waypoints':nodes,'release_deg':RELEASE.tolist()},
                                       61.4,{},np.eye(4),config)
    assert result['status']=='bottle_fixed_basket_release_completed'
    commands=[q for kind,q in arm.commands if kind=='joint']
    assert len(commands)==len(nodes)
    assert commands[-1]==pytest.approx(RELEASE)


@pytest.mark.parametrize('value', [0, 37, True, 5.5])
def test_home_speed_is_a_bounded_integer(value):
    with pytest.raises(ValueError, match='回零.*速度'):
        resume.configured_home_speed({'bottle_transfer': {'home_speed_percent': value}})


@pytest.mark.parametrize('home_speed', [10, 18, 36])
def test_execute_home_uses_faster_empty_tool_speed_and_restores_transfer_speed(tmp_path, monkeypatch, home_speed):
    monkeypatch.setattr(resume.common, 'robot_collision', lambda *args, **kwargs: None)
    sent_speeds = []

    class Arm:
        speed = 5
        def __init__(self):
            self.run = tmp_path
            self.q = RELEASE.copy()
            self.motion_guard = self.pose_guard = None
        def state(self):
            return {'joints_mdeg': np.rint(self.q * 1000).astype(int).tolist()}
        def grip(self):
            return {'opening_mm': 85.4, 'effort_nm': .04, 'enabled': True}
        def cancel_check(self): pass
        def event(self, *args, **kwargs): pass
        def go(self, target, *, retry_stopped_short=True):
            assert self.motion_guard is None and retry_stopped_short is False
            sent_speeds.append(self.speed)
            self.q = np.asarray(target, float)
            self.pose_guard(self.q)

    retreat = RELEASE.copy(); retreat[1] += 1
    plan = {'waypoints': [
        {'name': 'retreat_raise', 'coordinated': True, 'joint_deg': retreat.tolist()},
        {'name': 'direct_home', 'coordinated': True, 'joint_deg': [0.] * 6}],
        'stationary_object': None, 'retreat_raise_m': .08,
        'speed_percent': home_speed}
    config = {'open_feedback_mm': 85.4, 'actual_max_opening_m': .07,
              'bottle_transfer': {'close_gripper_after_home': False,
                                  'home_speed_percent': home_speed}}
    arm = Arm()
    result = resume.execute_home(arm, plan, config)
    assert sent_speeds == [home_speed, home_speed]
    assert arm.speed == 5
    assert result['speed_percent'] == home_speed


def test_coordinated_empty_retreat_and_home_send_only_endpoints(tmp_path,monkeypatch):
    monkeypatch.setattr(resume.common,'robot_collision',lambda *args,**kwargs:None)
    sent=[]
    monkeypatch.setattr('gbag_motion.stream_to_landmark',
                        lambda *a,**kw:pytest.fail('must not stream intermediate goals'))
    class Arm:
        run=tmp_path
        def __init__(self):self.q=RELEASE.copy();self.motion_guard=self.pose_guard=None
        def state(self):return {'joints_mdeg':np.rint(self.q*1000).astype(int).tolist()}
        def grip(self):return {'opening_mm':85.4,'effort_nm':.04,'enabled':True}
        def cancel_check(self):pass
        def event(self,*args,**kwargs):pass
        def go(self,target,*,retry_stopped_short=True):
            assert self.motion_guard is None and retry_stopped_short is False
            self.q=np.asarray(target,float);sent.append(self.q.copy());self.pose_guard(self.q)
    retreat=RELEASE.copy();retreat[1]+=1
    nodes=[{'name':'retreat_raise','coordinated':True,'joint_deg':retreat.tolist()},
           {'name':'direct_home','coordinated':True,'joint_deg':[0.]*6}]
    result=resume.execute_home(Arm(),{'waypoints':nodes,'stationary_object':None,
                               'retreat_raise_m':.08},
                               {'open_feedback_mm':85.4,'actual_max_opening_m':.07,
                                'bottle_transfer':{'close_gripper_after_home':False}})
    assert len(sent)==2
    assert sent[0]==pytest.approx(retreat) and sent[1]==pytest.approx([0.]*6)
    assert result['status']=='zero_reached' and result['gripper_kept_open']


def test_height_guard_rejects_high_fallback(monkeypatch):
    monkeypatch.setattr(resume, 'check_pose', lambda *a: .1)
    monkeypatch.setattr(resume, 'bottle_top_z', lambda *a: .7)
    config = resume.bottle.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    with pytest.raises(RuntimeError, match='低位高度上限'):
        resume.check_transfer_pose(START, {}, np.eye(4), config)


def test_release_then_home_and_no_home_on_incomplete_open(tmp_path, monkeypatch):
    monkeypatch.setattr(resume, 'check_transfer_pose', lambda *args: .04)
    monkeypatch.setattr(resume.common, 'robot_collision', lambda *args, **kwargs: None)
    q, home_nodes, append = resume.node_builder(RELEASE)
    for axis in range(6): append(f'fake_zero_j{axis+1}', axis, 0)
    home = {'waypoints': home_nodes, 'stationary_object': None, 'retreat_raise_m': .08}
    monkeypatch.setattr(resume, 'plan_home', lambda *args: home)
    config = {**CONFIG, 'bottle_transfer': {**CONFIG['bottle_transfer'], 'return_home_after_release': True}}
    class Arm(FakeArm):
        opened = False
        good_open = True
        def grip(self):
            return {'opening_mm': 84.4 if self.opened and self.good_open else 61.4,
                    'effort_nm': .04 if self.opened else -.528, 'enabled': True,
                    'timestamp_s': time.time(), 'status_code': 64}
        def open_empty(self, target, **kw):
            self.opened = True
            return super().open_empty(target, **kw)
        def go(self, q, holding=None, *, retry_stopped_short=True):
            if holding is not None:
                return super().go(q, holding, retry_stopped_short=retry_stopped_short)
            assert self.opened
            assert self.motion_guard is None and retry_stopped_short is False
            self.q = np.asarray(q)
            self.pose_guard(self.q)
            self.commands.append(('home', self.q.tolist()))
    plan = {'waypoints': resume.transfer_nodes(START, RELEASE, config),
            'release_deg': RELEASE.tolist(), 'home_plan': home}
    arm = Arm(tmp_path)
    result = resume.transfer_and_release(arm, plan, 61.4, {}, np.eye(4), config)
    assert [row[0] for row in arm.commands] == ['joint'] * 8 + ['open'] + ['home'] * 6
    assert result['automatic_home'] and result['homing']['status'] == 'zero_reached'
    assert result['state']['joints_mdeg'] == [0] * 6
    arm = Arm(tmp_path); arm.good_open = False
    with pytest.raises(RuntimeError, match='未保持张开'):
        resume.transfer_and_release(arm, plan, 61.4, {}, np.eye(4), config)
    assert all(row[0] != 'home' for row in arm.commands)


def test_new_low_transfer_and_static_object_return_are_model_clear():
    root = ROOT / 'results/user_samples'
    if not (root / '20260922_165047_bottle/lift_plan.json').exists():
        pytest.skip('recorded lift not installed')
    geometry = resume.read_json(root / '20260922_155829_bottle/geometry.json')
    attached = np.asarray(resume.read_json(root / '20260922_165047_bottle/lift_plan.json')['T_flange_object'])
    config = resume.bottle.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    plan = resume.plan_transfer(START, RELEASE, geometry, attached, config)
    assert .40 < plan['maximum_bottle_top_z_m'] < .43
    assert plan['minimum_support_clearance_m'] > .024
    assert plan['automatic_home'] and plan['automatic_retreat']
    home = plan['home_plan']
    assert not home['object_attached_after_release']
    assert home['profile'] == 'raise_then_direct_home'
    assert [row['name'] for row in home['waypoints']] == ['retreat_raise', 'direct_home']
    assert all(row['coordinated'] for row in home['waypoints'])
    assert home['waypoints'][-1]['joint_deg'] == pytest.approx([0] * 6)
    assert home['waypoints'][0]['joint_deg'] == pytest.approx(home['retreat_joint_deg'])
    start_pose = resume.bottle.model_pose(RELEASE, resume.common.guard.CAL['robot_model'])
    retreat_pose = resume.bottle.model_pose(home['retreat_joint_deg'], resume.common.guard.CAL['robot_model'])
    assert retreat_pose[:3, 3] - start_pose[:3, 3] == pytest.approx([0, 0, .08], abs=5e-4)


@pytest.mark.parametrize('feedback_effort',[.12,.36,-.36])
@pytest.mark.parametrize('home_verified,j5_during_close_mdeg',[(False,0),(False,652),(True,652)])
def test_empty_gripper_closes_after_joint_zero(tmp_path, monkeypatch, feedback_effort,
                                              home_verified, j5_during_close_mdeg):
    clock = {'stamp': 1., 'opening': 84.4, 'commands': []}
    class Robot:
        def GripperCtrl(self, target, effort, enable, set_zero):
            clock['commands'].append((target, effort, enable, set_zero))
            clock['opening'] = target / 1000
    class Arm:
        run = tmp_path
        robot = Robot()
        touched_grip = False
        def state(self):
            j5 = j5_during_close_mdeg if home_verified or clock['commands'] else 0
            return {'joints_mdeg': [0, 0, 0, 0, j5, 0]}
        def grip(self):
            clock['stamp'] += .05
            return {'opening_mm': clock['opening'], 'effort_nm': feedback_effort,
                    'enabled': True, 'timestamp_s': clock['stamp'], 'status_code': 64}
        def event(self, *args, **kwargs): pass
        def cancel_check(self): pass
        def wait(self, seconds): pass
    monkeypatch.setattr(resume.time, 'monotonic', lambda: clock['stamp'])
    result = resume.close_empty_at_home(Arm(), {
        'closed_feedback_mm': -.6, 'close_effort_mNm': 200}, home_verified=home_verified)
    assert result['settled_feedback_mm'] == pytest.approx(-.6)
    assert clock['commands'] == [(-600, 200, 1, 0)]
    rows = [json.loads(line) for line in (tmp_path / 'gripper_home.jsonl').read_text().splitlines()]
    assert all(row['effort_nm'] == feedback_effort for row in rows)
    assert rows[-1]['joints_mdeg'][4] == j5_during_close_mdeg


def test_empty_gripper_never_closes_before_joint_zero(tmp_path):
    class Arm:
        run = tmp_path
        touched_grip = False
        robot = type('Robot', (), {'GripperCtrl': lambda *args: pytest.fail('home not verified')})()
        def state(self): return {'joints_mdeg': [0, 0, -400, 0, 0, 0]}
        def grip(self):
            return {'opening_mm': 84.4, 'effort_nm': .02, 'enabled': True,
                    'timestamp_s': 1., 'status_code': 64}
        def event(self, *args, **kwargs): pass
        def cancel_check(self): pass
        def wait(self, seconds): pass
    with pytest.raises(RuntimeError, match='离开零位'):
        resume.close_empty_at_home(Arm(), {
            'closed_feedback_mm': -.6, 'close_effort_mNm': 200})


def test_normal_bottle_executor_uses_same_low_transfer_helper(tmp_path, monkeypatch):
    from types import SimpleNamespace
    seen = []
    monkeypatch.setattr(resume.bottle, 'model_pose', lambda *a: np.eye(4))
    monkeypatch.setattr(resume.bottle, 'object_transform', lambda *a: np.eye(4))
    monkeypatch.setattr(resume, 'plan_transfer', lambda *a: seen.append('plan') or {'profile': 'low_v2'})
    def execute(arm, plan, *args):
        seen.append(('execute', arm.speed, plan))
        return {'automatic_home': True}
    monkeypatch.setattr(resume, 'transfer_and_release', execute)
    arm = SimpleNamespace(speed=10, run=tmp_path, cancel_check=lambda: None)
    config = resume.bottle.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    result = resume.bottle.transfer_behind_and_release(arm, START, START, 61.4,
                 {}, config, {'release_deg': RELEASE.tolist()})
    assert seen == ['plan', ('execute', 18, {'profile': 'low_v2'})]
    assert result['automatic_home'] and arm.speed == 10
