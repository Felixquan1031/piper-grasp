"""The optional bag backend must retain the commissioned pickup policy."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'examples/piper_samples'), str(ROOT/'scripts')]
import bag_pick as bag
import bag_graspgenx_pick as optimized
from bag_graspgenx_bridge import GpuBagScene, associate_handle_candidates, plan_bag_gpu
from bag_graspgenx_bridge import BagCuroboClient


def test_default_bag_curobo_uses_fast_lab_and_separate_service(monkeypatch,tmp_path):
    options=optimized.parser().parse_args([])
    assert options.curobo_lab==Path.home()/'piper-curobo-fast-ab'
    assert options.candidate_source=='geometry'
    calls=[]
    class Worker:
        def __init__(self,name,command):calls.append((name,command))
        def request(self,*args,**kwargs):return {'ok':True,'result':{},'_worker':{'requests':1}}
    monkeypatch.setattr('persistent_worker_client.PersistentJsonWorker',Worker)
    client=BagCuroboClient(tmp_path,options.curobo_lab)
    client.send({},lambda:None,time.monotonic()+10)
    assert calls[0][0]=='bag_curobo_fast'
    assert calls[0][1]==[str(options.curobo_lab/'.venv/bin/python'),
                         str(ROOT/'scripts/bag_curobo_worker.py')]


def test_gpu_profile_preserves_observation_transfer_and_bag_torque():
    c = bag.load_config(bag.CONFIG)
    options = optimized.parser().parse_args(['--approach-speed-factor', '1.0', '--gripper-close-mode', 'fast'])
    result = optimized.configure(c, options)
    for key, value in c.items():
        assert result[key] == value
    assert c['close_effort_mNm'] == c['hold_effort_mNm'] == 150
    assert result['bag_transfer']['hold_effort_mNm'] == 250
    assert result['bag_approach_speed_factor'] == 1.
    assert result['bag_approach_duration_s'] == 7.
    assert result['bag_close_motion'] == 'fast'
    assert result['bag_candidate_source'] == 'geometry'
    assert result['bag_planning_backend'] == 'handle_geometry_curobo'


def test_geometry_candidate_source_never_calls_graspgenx(monkeypatch,tmp_path):
    options=optimized.parser().parse_args(['--candidate-source','geometry'])
    worker=optimized.OptimizedGeometryWorker(options,lambda:None)
    worker.run=tmp_path
    worker.backend=object()
    candidates=[{'proposal':{'generator':'handle_geometry'}}]
    generated=[]
    def geometry(*args):
        generated.append(True)
        return candidates,{'source':'detected_handle_geometry'}
    monkeypatch.setattr(optimized,'generate_bag_geometry_candidates',geometry)
    monkeypatch.setattr(optimized,'generate_bag_candidates',
        lambda *args,**kwargs:pytest.fail('GraspGenX candidate generation must not run'))
    def plan(q,g,c,rows,run,backend,**kwargs):
        assert rows is candidates and backend is worker.backend
        return {'planning_scope':['approach','closure','lift']}
    monkeypatch.setattr(optimized,'plan_bag_gpu',plan)
    result=worker.plan(np.zeros(6),{},bag.load_config(bag.CONFIG),120)
    assert generated==[True]
    assert result['candidate_generation_report']['source']=='detected_handle_geometry'
    assert 'graspgenx_report' not in result


class ClosingArm:
    def __init__(self, folder, *, blocked=False, effort=None, cancel_at=None):
        self.run = folder
        self.elapsed = 0.
        self.commands = []
        self.robot = self
        self.blocked = blocked
        self.effort = effort or (lambda t: -.1)
        self.cancel_at = cancel_at
    def state(self):
        if self.cancel_at is not None and self.elapsed >= self.cancel_at:
            raise bag.StopRequested('test stop')
        return {'joints_mdeg': [0]*6}
    def grip(self):
        # The real jaws lag the target. Even at the end of the fast curve,
        # acceptance must wait until the physical feedback has closed.
        opening = 84.6 if self.blocked else (max(.7, 84.6-45.*max(0., self.elapsed-.35)))
        return {'opening_mm': opening, 'effort_nm': self.effort(self.elapsed),
                'enabled': True, 'status_code': 64, 'timestamp_s': 100.+self.elapsed}
    def GripperCtrl(self, *args):
        self.commands.append((self.elapsed, args))
    def wait(self, seconds):
        self.elapsed += seconds
    def event(self, *args, **kw):
        pass


def run_close(monkeypatch, tmp_path, **kw):
    arm = ClosingArm(tmp_path, **kw)
    monkeypatch.setattr(optimized.time, 'monotonic', lambda: arm.elapsed)
    c = bag.load_config(bag.CONFIG)
    width = optimized.close_handle_fast(arm, np.zeros(6), {'visible_strap_width_m': .014}, c)
    return arm, width


def test_fast_close_waits_for_actual_jaws_and_preserves_150_mnm(monkeypatch, tmp_path):
    arm, width = run_close(monkeypatch, tmp_path)
    assert width <= .9
    assert arm.elapsed >= 2.2
    commands = [args[0] for _, args in arm.commands]
    assert commands[0] == 84100
    assert commands[-1] == 700
    assert all(a >= b >= 700 for a, b in zip(commands, commands[1:]))
    assert all(args[1:] == (150, 1, 0) for _, args in arm.commands)
    contact = json.loads((tmp_path/'contact.json').read_text())
    assert contact['close_motion'] == 'fast'
    assert contact['command_effort_mNm'] == 150
    assert not contact['grasp_verified']


def test_fast_close_blocked_open_jaws_never_accept(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match='未开始提升'):
        run_close(monkeypatch, tmp_path, blocked=True)
    assert not (tmp_path/'contact.json').exists()


@pytest.mark.parametrize('effort', [lambda t: -.36, lambda t: -.28 if t > .5 else -.1])
def test_fast_close_retains_instant_and_sustained_force_rules(monkeypatch, tmp_path, effort):
    with pytest.raises(RuntimeError, match='触发保护'):
        run_close(monkeypatch, tmp_path, effort=effort)
    assert not (tmp_path/'contact.json').exists()
    assert json.loads((tmp_path/'gripper_close_failure.json').read_text())['lift_started'] is False


def test_fast_close_tolerates_one_buffered_effort_peak(monkeypatch, tmp_path):
    arm, _ = run_close(monkeypatch, tmp_path, effort=lambda t: -.36 if .5 <= t < .52 else -.1)
    assert arm.elapsed > 2.


def test_fast_close_cancel_stops_before_contact(monkeypatch, tmp_path):
    with pytest.raises(bag.StopRequested):
        run_close(monkeypatch, tmp_path, cancel_at=.5)
    assert not (tmp_path/'contact.json').exists()


def test_gpu_scene_samples_full_half_degree_path_and_reports_collision():
    class Backend:
        def request(self, action, g, c, **values):
            assert action == 'bag_geometry'
            points = np.asarray(values['joint_path_deg'])
            assert np.max(abs(np.diff(points, axis=0))) <= .5+1e-9
            return {'samples': [{'problems': ['袋身包络碰撞：link3'] if row[0] > 1. else []}
                                for row in points]}
    scene = GpuBagScene(Backend(), {}, {})
    with pytest.raises(RuntimeError, match='袋身包络碰撞') as error:
        scene.path(np.array([0., 10., -20., 0., 0., 0.]),
                   np.array([2., 10., -20., 0., 0., 0.]), .07)
    assert error.value.collision_joint_deg[0] == 1.5
    assert error.value.path_fraction == .75


@pytest.mark.parametrize('other_collision',[False,True])
def test_gpu_transfer_rechecks_only_table_only_hits_on_the_measured_side(other_collision):
    checks=[]
    def request(*args, **kwargs):
        problems=['带袋路径使袋身进入实际桌面范围']
        if other_collision:
            problems.append('提手非夹持区域碰撞：gripper_base')
        return {'samples':[{'problems':problems, 'camera_handle_overlap_warning':True}]}
    scene=GpuBagScene(SimpleNamespace(request=request),{}, {})
    if other_collision:
        with pytest.raises(RuntimeError,match='提手非夹持区域碰撞'):
            scene.validate([[0.]*6],0.,attached=True,contact=True,
                           check_calibrated_table_side=checks.append)
        assert not checks
        assert 'camera_handle_overlap_warning_samples' not in scene.soft_contact_evidence
    else:
        scene.validate([[0.]*6],0.,attached=True,contact=True,
                       check_calibrated_table_side=checks.append)
        assert len(checks)==1
        assert scene.soft_contact_evidence['camera_handle_overlap_warning_samples']==1


def test_model_cannot_grasp_bag_body_instead_of_measured_handle(monkeypatch):
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad',
                        lambda item, pose: (_ for _ in ()).throw(RuntimeError('outside pad')))
    rows, rejected = associate_handle_candidates(
        [{'T_base_flange': np.eye(4), 'proposal': {'generator': 'graspgenx'}}],
        {'grasp_candidates': [{'contact_surface_m': [.4, 0., .3]}]}, {})
    assert rows == []
    assert len(rejected) == 1


@pytest.mark.parametrize('arguments', [
    ['--approach-speed-factor', 'nan'], ['--approach-speed-factor', '1.1'],
    ['--graspgenx-num-grasps', '0'], ['--graspgenx-threshold', '-.1'],
    ['--observe-duration', '1.9'], ['--observe-duration', 'nan'], ['--observe-duration', '31'],
    ['--approach-duration', '1.9'], ['--approach-duration', 'nan'],
    ['--approach-duration', '-1'], ['--approach-duration', '61'],
    ['--replay-run', '/unused', '--execute'],
])
def test_invalid_gpu_options_reject_before_hardware(monkeypatch, arguments):
    monkeypatch.setattr(bag, 'main', lambda *a, **kw: pytest.fail('must not enter hardware workflow'))
    with pytest.raises(SystemExit):
        optimized.main(arguments)


def test_original_entry_does_not_enable_gpu_without_runtime_adapter(monkeypatch):
    # Checking waypoints returns before opening cameras and retains the
    # original config. It must not construct the optional model services.
    monkeypatch.setattr(bag, 'waypoint_report', lambda c: {'status': 'fixed_targets_valid'})
    monkeypatch.setattr(sys, 'argv', ['bag_pick.py', '--check-waypoints'])
    assert bag.main() == 0


def planning_backend(*, intermediate_j5=0.):
    q = np.array([0., 20., -20., 0., 0., 0.])
    class Client:
        filtered = []
        def filter(self, start, g, c, candidates, *args):
            self.filtered.append(len(candidates))
            return {'candidates': [{'index': i, 'grasp_reachable': True, 'pregrasp_reachable': True,
                     'pregrasp_deg': q.tolist(), 'grasp_deg': q.tolist()} for i in range(len(candidates))],
                     'gpu_filter_seconds': 0., 'initialization_seconds': 0.}
        def plan(self, *args):
            middle = q.copy()
            middle[4] = intermediate_j5
            return {'success': True, 'goal_index': 0,
                    'pregrasp_trajectory_deg': [q.tolist(), q.tolist()],
                    'grasp_trajectory_deg': [q.tolist(), middle.tolist(), q.tolist()],
                    'lift_trajectory_deg': [q.tolist(), q.tolist()],
                    'timeopt_enabled': True,
                    'pregrasp_sample_dt_s': .04, 'grasp_sample_dt_s': .04,
                    'lift_sample_dt_s': .04, 'lift_timeopt_duration_s': .04}
    class Backend:
        client = Client()
        planning_deadline = None
        def cancel(self):
            pass
        def request(self, action, g, c, **values):
            if action == 'bag_lift_ik':
                return {'lift_deg': q.tolist()}
            return {'samples': [{'problems': []} for _ in values['joint_path_deg']]}
        def report(self):
            return {'backend': 'test_cuda'}
    return Backend(), q


def proposal(index):
    return {'T_base_flange': np.eye(4), 'handle_candidate': {'contact_surface_m': [.4, 0., .3]},
            'proposal': {'generator': 'graspgenx', 'model_index': index, 'score': 1.-index/1000}}


@pytest.mark.parametrize('winner', [1, 4, 3, 2, 0])
def test_gpu_exhausts_higher_contacts_before_planning_lower_ones(monkeypatch, tmp_path, winner):
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad', lambda *args: None)
    backend, q = planning_backend()
    points = {'handle_points_m': [[.4, 0., .20], [.4, 0., .40]]}
    rows = [proposal(index) for index in range(5)]
    for row, height in zip(rows, [.25, .36, .29, .33, .36]):
        row['handle_candidate']['contact_surface_m'][2] = height
    attempted = []
    original_plan = backend.client.plan

    def solve(start, g, c, candidates, *args):
        indices = [row['proposal']['model_index'] for row in candidates]
        attempted.append(indices)
        if indices != [winner]:
            return {'success': False, 'status': 'no_path'}
        return original_plan(start, g, c, candidates, *args)

    backend.client.plan = solve
    plan = plan_bag_gpu(q, points, bag.load_config(bag.CONFIG), rows, tmp_path, backend, topk=1)
    order = [1, 4, 3, 2, 0]
    assert attempted == [[index] for index in order[:order.index(winner)+1]]
    assert backend.client.filtered == ([3] if winner in (1, 4, 3) else [3, 2])
    assert plan['grasp_contact_half'] == ('upper' if winner in (1, 4, 3) else 'lower')
    assert plan['grasp_generator']['model_index'] == winner


def test_success_stops_before_filtering_more_same_height_candidates(monkeypatch, tmp_path):
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad', lambda *args: None)
    backend, q = planning_backend()
    plan = plan_bag_gpu(q, {}, bag.load_config(bag.CONFIG), [proposal(i) for i in range(500)],
                        tmp_path, backend, topk=50)
    assert backend.client.filtered == [400]
    assert plan['candidate_selection']['unevaluated_lower_score_candidates'] == 100
    assert plan['grasp_generator']['model_index'] == 0
    assert plan['post_lift_path_planned'] is False
    assert plan['planning_scope'] == ['approach', 'closure', 'lift']
    assert backend.planning_deadline is None


def test_first_executable_batch_returns_before_gathering_fifty_endpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad', lambda *args: None)
    backend, q = planning_backend()
    original = backend.client.filter
    def filter_one(*args):
        result = original(*args)
        for row in result['candidates'][1:]:
            row['grasp_reachable'] = False
        return result
    backend.client.filter = filter_one
    plan = plan_bag_gpu(q, {}, bag.load_config(bag.CONFIG), [proposal(i) for i in range(800)],
                        tmp_path, backend, topk=50)
    assert backend.client.filtered == [400]
    assert plan['candidate_selection']['planning_candidates'] == 1
    assert plan['candidate_selection']['unevaluated_lower_score_candidates'] == 400


def test_failed_first_batch_continues_to_later_candidates(monkeypatch, tmp_path):
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad', lambda *args: None)
    backend, q = planning_backend()
    original_filter, original_plan = backend.client.filter, backend.client.plan
    def filter_one(*args):
        result = original_filter(*args)
        for row in result['candidates'][1:]:
            row['grasp_reachable'] = False
        return result
    def fail_first(start, g, c, rows, *args):
        result = original_plan(start, g, c, rows, *args)
        if rows[0]['proposal']['model_index'] == 0:
            result['grasp_trajectory_deg'][1][4] = 51.
        return result
    backend.client.filter, backend.client.plan = filter_one, fail_first
    plan = plan_bag_gpu(q, {}, bag.load_config(bag.CONFIG), [proposal(i) for i in range(401)],
                        tmp_path, backend, topk=50)
    assert backend.client.filtered == [400, 1]
    assert plan['grasp_generator']['model_index'] == 400


def test_global_opening_collision_stops_before_repeating_candidate_search(monkeypatch, tmp_path):
    backend, q = planning_backend()
    def collide(*args, **kw):
        return {'samples': [{'problems': ['提手非夹持区域碰撞：link8']} for _ in kw['joint_path_deg']]}
    backend.request = collide
    with pytest.raises(bag.BagPlanningFailure) as failure:
        plan_bag_gpu(q, {}, bag.load_config(bag.CONFIG), [proposal(0)], tmp_path, backend)
    assert failure.value.planning_report['failure_stage'] == 'start_opening'
    assert not backend.client.filtered


@pytest.mark.parametrize('failure', ['collision', 'worker'])
def test_approach_repair_only_handles_geometry_and_keeps_original_endpoint(monkeypatch, tmp_path, failure):
    import bag_graspgenx_bridge as bridge
    import bag_path_repair
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad', lambda *args: None)
    backend, q = planning_backend()
    original = bridge.GpuBagScene.validate
    failed, repaired = [], []
    def validate(self, points, opening, **kw):
        if not failed and kw.get('opening_path') is None and not kw.get('contact') and not kw.get('attached'):
            failed.append(True)
            error = RuntimeError('blocked handle' if failure == 'collision' else 'worker unavailable')
            if failure == 'collision':
                error.collision_joint_deg = q.tolist()
            raise error
        return original(self, points, opening, **kw)
    def repair(start, goal, *args, **kw):
        repaired.append((np.asarray(start), np.asarray(goal)))
        return np.array([start, goal]), {'success': True, 'elapsed_s': .01}
    monkeypatch.setattr(bridge.GpuBagScene, 'validate', validate)
    monkeypatch.setattr(bag_path_repair, 'repair_pregrasp_path', repair)
    if failure == 'worker':
        with pytest.raises(bag.BagPlanningFailure):
            plan_bag_gpu(q, {}, bag.load_config(bag.CONFIG), [proposal(0)], tmp_path, backend)
        assert not repaired
    else:
        plan = plan_bag_gpu(q, {}, bag.load_config(bag.CONFIG), [proposal(0)], tmp_path, backend)
        assert len(repaired) == 1 and plan['pregrasp_path_repair']['success']
        np.testing.assert_allclose(repaired[0][0], q)
        np.testing.assert_allclose(repaired[0][1], plan['pregrasp_deg'])
        np.testing.assert_allclose(plan['grasp_deg'], q)
        assert plan['gpu_planning_attempts'] == 1


def test_gpu_candidate_rejected_when_intermediate_j5_exceeds_user_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(bag, 'require_detected_contact_on_pad', lambda *args: None)
    backend, q = planning_backend(intermediate_j5=50.01)
    with pytest.raises(bag.BagPlanningFailure) as error:
        plan_bag_gpu(q, {}, bag.load_config(bag.CONFIG), [proposal(0)], tmp_path, backend)
    assert 'J5' in error.value.planning_report['candidate_rejection_details'][-1]['error']
    assert error.value.planning_report['motion_commanded'] is False


@pytest.mark.parametrize('close_fails', [False, True])
def test_gpu_execution_lifts_only_after_successful_bag_close(monkeypatch, tmp_path, close_fails):
    import bottle_controller
    events = []
    q = np.array([0., 20., -20., 0., 0., 0.])
    config = optimized.configure(bag.load_config(bag.CONFIG),
        optimized.parser().parse_args(['--gripper-close-mode', 'fast']))
    config['smooth_motion_transitions'] = False  # Retained two-stop adapter contract.
    class Scene(GpuBagScene):
        def __init__(self):
            pass
        def validate(self, *args, **kw):
            pass
        def check(self, *args, **kw):
            events.append('endpoint')
    class Worker:
        def scene(self, *args):
            return Scene()
    class Arm:
        run = tmp_path
        speed = 18
        pose_guard = motion_guard = None
        def state(self):
            return {'joints_mdeg': np.rint(q*1000).astype(int).tolist()}
        def require_fresh_feedback_after_pause(self):
            return self.state()
        def cancel_check(self):
            pass
        def go(self, target, **kw):
            assert kw == {'retry_stopped_short': False}
            events.append('arrival')
        def event(self, *args, **kw):
            pass
        def start_approach_opening(self, config):
            bag.open_before_approach(self, config)
        def cancel_approach_opening(self):
            pass
    def close(*args):
        events.append('close')
        assert args[-1]['close_effort_mNm'] == 150
        if close_fails:
            raise RuntimeError('jaws still open')
        return .7
    monkeypatch.setattr(bag, 'open_before_approach', lambda *a: events.append('open'))
    monkeypatch.setattr(bottle_controller, 'stream_bottle_fixed_time',
                        lambda *a, **kw: events.append('stream'))
    monkeypatch.setattr(optimized, 'close_handle_fast', close)
    monkeypatch.setattr(bag, 'finish_after_close', lambda *a: events.append('lift'))
    plan = {'T_base_grasp_flange': np.eye(4).tolist(), 'pregrasp_deg': q.tolist(),
            'grasp_deg': q.tolist(), 'pregrasp_trajectory_deg': [q.tolist(), q.tolist()],
            'grasp_trajectory_deg': [q.tolist(), q.tolist()]}
    if close_fails:
        with pytest.raises(RuntimeError, match='still open'):
            optimized.execute_gpu(Arm(), {}, None, {'source_joint_deg': q.tolist()},
                                  plan, config, None, 'grasp', Worker())
        assert 'lift' not in events
    else:
        optimized.execute_gpu(Arm(), {}, None, {'source_joint_deg': q.tolist()},
                              plan, config, None, 'grasp', Worker())
        assert events[-2:] == ['close', 'lift']
    assert events.count('stream') == events.count('arrival') == 2
