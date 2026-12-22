"""Handoff lifecycle mocks; no runner network, SSH, camera SDK or robot writes."""
import asyncio
import importlib.util
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'scheduler_runner_as2w_20261019'


@pytest.fixture
def handoff(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    monkeypatch.setitem(sys.modules, 'aiohttp', SimpleNamespace(ClientTimeout=lambda **kwargs: None))
    spec = importlib.util.spec_from_file_location('handoff_under_test', HERE / 'handoff_waiting_bag.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def lifecycle(monkeypatch, handoff):
    events = []
    pose = {'device_id': 'as2w', 'boot_id': 'boot', 'agent_instance_id': 'agent'}
    job = {'job_id': 'job', 'request_id': 'request', 'action': 'grasp_bag',
           'deferred_placement': {'recipient_device_id': 'as2w', 'boot_id': 'boot',
                                  'agent_instance_id': 'agent'}}

    class Capture:
        directory = Path('/synthetic/episode')

        def __init__(self, *, action='grasp_bag'):
            self.action = action

        def start(self):
            events.append('record_start')

        def finish(self, reason, normal=False):
            events.append(('record_finish', normal))
            return {'status': 'completed' if normal else 'incomplete', 'sample_count': 20}

    async def grasp(*args, recording=None, action='grasp_bag'):
        assert recording is not None
        assert recording.action == action == job['action']
        events.append('grasp')
        return job

    async def release(*args):
        events.append('handoff')

    async def home(*args):
        events.append('home')

    monkeypatch.setattr(handoff, 'DualCameraCapture', Capture)
    monkeypatch.setattr(handoff, 'read_live_pose', lambda: {'pose': pose})
    monkeypatch.setattr(handoff, 'runner_credentials', lambda: ('token', Path('/mock/cert')))
    monkeypatch.setattr(handoff, 'start_or_resume_grasp', grasp)
    monkeypatch.setattr(handoff, 'run_handoff', release)
    monkeypatch.setattr(handoff, 'wait_for_home', home)
    return events, job


@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
def test_normal_command_records_before_grasp_and_stops_only_after_home(handoff, lifecycle, action):
    events, job = lifecycle
    job['action'] = action
    assert handoff.main([], action=action) == 0
    assert events == ['record_start', 'grasp', 'handoff', 'home', ('record_finish', True)]


def test_held_bottle_ends_capture_without_handoff_or_home(handoff, lifecycle):
    events, job = lifecycle
    job.update(action='grasp_bottle', state='holding_at_transition')
    assert handoff.main([], action='grasp_bottle') == 0
    assert events == ['record_start', 'grasp', ('record_finish', False)]


def test_preflight_failure_never_submits_grasp(monkeypatch, handoff, lifecycle):
    events, _ = lifecycle

    def fail(self):
        events.append('record_start_failed')
        raise RuntimeError('camera unavailable')

    monkeypatch.setattr(handoff.DualCameraCapture, 'start', fail)
    with pytest.raises(RuntimeError, match='camera unavailable'):
        handoff.main([])
    assert events == ['record_start_failed', ('record_finish', False)]


@pytest.mark.parametrize('error', [RuntimeError('planning failed'), KeyboardInterrupt()])
def test_error_or_interrupt_finalizes_without_cancelling_robot(monkeypatch, handoff, lifecycle, error):
    events, _ = lifecycle

    async def fail(*args):
        raise error

    monkeypatch.setattr(handoff, 'run_handoff', fail)
    with pytest.raises(type(error)):
        handoff.main([])
    assert events == ['record_start', 'grasp', ('record_finish', False)]


def test_pose_only_does_not_start_recording_or_touch_runner(handoff, lifecycle, monkeypatch):
    events, _ = lifecycle
    monkeypatch.setattr(handoff, 'runner_credentials', lambda: pytest.fail('Must not inspect runner'))
    assert handoff.main(['--pose-only']) == 0
    assert not events


@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
def test_record_check_does_not_read_dog_or_start_arm(handoff, lifecycle, monkeypatch, action):
    events, _ = lifecycle
    monkeypatch.setattr(handoff, 'read_live_pose', lambda: pytest.fail('Must not SSH to dog'))
    monkeypatch.setattr(handoff.time, 'sleep', lambda *_: None)
    assert handoff.main(['--record-check'], action=action) == 0
    assert events == ['record_start', ('record_finish', False)]


@pytest.mark.parametrize('resumed', [False, True])
@pytest.mark.parametrize('action,hold', [('grasp_bag', False), ('grasp_bottle', False), ('grasp_bottle', True)])
def test_recording_binds_to_accepted_or_resumed_job_before_status_poll(monkeypatch, handoff, resumed, action, hold):
    order = []
    pose = {'boot_id': 'boot', 'agent_instance_id': 'agent'}
    deferred = {'recipient_device_id': 'as2w', **pose}
    job = {'job_id': 'job', 'request_id': 'existing-request', 'action': action,
           'state': 'running', 'deferred_placement': deferred}

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class Socket:
        async def send_json(self, message):
            order.append(message['type'])
            if message['type'] == 'run':
                assert message['action'] == action
                job['request_id'] = message['request_id']

        async def close(self):
            order.append('close')

    async def open_ws(*args):
        return Socket(), {'supports_deferred_placement': True, 'supports_dog_reposition': True,
                          'calibrated_placement_profile_id': 'profile',
                          'health': {'ready': True, 'active_job_id': 'job' if resumed else None}}

    async def receive(ws, wanted, **kwargs):
        if wanted == 'accepted':
            return {'job_id': 'job', 'request_id': job['request_id']}
        if hold:
            assert order.count('status') == 1
            return {**job, 'state': 'holding_at_transition', 'phase': 'holding_at_transition',
                    'grasp_verified': True}
        return {**job, 'phase': 'waiting_for_recipient', 'grasp_verified': True}

    def bind(bound, **kwargs):
        order.append('bind')
        assert bound['job_id'] == 'job'
        assert bound['action'] == action
        assert kwargs['resumed'] is resumed

    monkeypatch.setattr(handoff.aiohttp, 'ClientSession', lambda **kwargs: Session(), raising=False)
    monkeypatch.setattr(handoff, 'tls_context', lambda *_: None)
    monkeypatch.setattr(handoff, 'open_runner_ws', open_ws)
    monkeypatch.setattr(handoff, 'receive_type', receive)
    monkeypatch.setattr(handoff, 'journal_job', lambda *_: job)
    recorder = SimpleNamespace(ensure_running=lambda: order.append('capture_alive'), bind=bind)
    result = asyncio.run(handoff.start_or_resume_grasp(
        {'pose': pose}, 'token', Path('/cert'), recorder, action=action))
    assert result['job_id'] == 'job'
    assert order.index('bind') < order.index('status')
    assert ('run' in order) is not resumed


@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
def test_wait_for_home_does_not_end_at_handoff_ack_or_initial_zero(monkeypatch, handoff, tmp_path, action):
    run = tmp_path / 'results/user_samples/test_run'
    run.mkdir(parents=True)
    result = {'status': 'bag_pick_transfer_release_verified', 'home': {'status': 'zero_reached'}}
    if action == 'grasp_bottle':
        result = {'status': 'bottle_pick_transfer_release_verified', 'transfer_release': {
            'status': 'bottle_fixed_basket_release_completed', 'homing': {'status': 'zero_reached'},
            'placement_return': {'status': 'path1_reached'}}}
    (run / 'result.json').write_text(json.dumps(result))
    job = {'job_id': 'job', 'request_id': 'request', 'action': action}
    states = iter([{**job, 'state': 'running', 'phase': 'transfer'},
                   {**job, 'state': 'running', 'phase': 'home'},
                   {**job, 'state': 'succeeded', 'phase': 'succeeded', 'run_dir': str(run)}])
    sleeps = []

    async def sleep(*args):
        sleeps.append(True)

    monkeypatch.setattr(handoff, 'ROOT', tmp_path)
    monkeypatch.setattr(handoff, 'journal_job', lambda *_: next(states))
    monkeypatch.setattr(handoff.asyncio, 'sleep', sleep)
    asyncio.run(handoff.wait_for_home(job))
    assert len(sleeps) == 2


@pytest.mark.parametrize('current', [
    {'job_id': 'job', 'request_id': 'other', 'state': 'succeeded'},
    {'job_id': 'job', 'request_id': 'request', 'state': 'failed'},
    {'job_id': 'job', 'request_id': 'request', 'state': 'interrupted_needs_operator_recovery'},
])
def test_wait_for_home_rejects_wrong_request_and_terminal_failure(monkeypatch, handoff, current):
    monkeypatch.setattr(handoff, 'journal_job', lambda *_: current)
    with pytest.raises(RuntimeError):
        asyncio.run(handoff.wait_for_home({'job_id': 'job', 'request_id': 'request'}))


@pytest.fixture(params=['grasp_bag', 'grasp_bottle'])
def capture_process(monkeypatch, handoff, tmp_path, request):
    module = sys.modules['dual_camera_capture']
    capture = module.DualCameraCapture(tmp_path, action=request.param)
    calls = []

    class Process:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            stopped = (capture.directory / 'stop.json').exists()
            metadata = {'status': 'incomplete' if stopped else 'completed', 'sample_count': 20}
            module.write_json(capture.directory / 'episode.json', metadata)
            self.returncode = 2 if stopped else 0
            return self.returncode

        def terminate(self):
            pytest.fail('Responsive recorder must not be forcibly terminated')

    def launch(command, **kwargs):
        calls.append(command)
        assert command[2].endswith('scripts/record_dual_camera_episode.py')
        assert command[command.index('--action') + 1] == capture.action
        assert kwargs['start_new_session']
        module.write_json(capture.directory / 'ready.json', {'ready': True})
        return Process()

    monkeypatch.setattr(module.subprocess, 'Popen', launch)
    yield capture, calls
    capture.finish('test cleanup')


def test_capture_binding_and_normal_finish_do_not_write_stop_request(capture_process):
    capture, calls = capture_process
    capture.start()
    capture.bind({'job_id': 'job', 'request_id': 'request'}, resumed=True)
    binding = json.loads((capture.directory / 'binding.json').read_text())
    assert binding['resumed_existing_job'] is True
    assert binding['trajectory_coverage'] == 'partial_resume'
    assert binding['job_id'] == 'job'
    assert binding['action'] == capture.action
    assert '_' + capture.action.removeprefix('grasp_') + '_' in capture.directory.name
    assert capture.finish(normal=True)['status'] == 'completed'
    assert not (capture.directory / 'stop.json').exists()
    assert len(calls) == 1


def test_second_capture_cannot_start_a_duplicate_sidecar(capture_process, handoff):
    capture, calls = capture_process
    capture.start()
    other_action = 'grasp_bottle' if capture.action == 'grasp_bag' else 'grasp_bag'
    other = handoff.DualCameraCapture(capture.root, action=other_action)
    with pytest.raises(RuntimeError, match='已有抓取双相机采集'):
        other.start()
    assert len(calls) == 1
    assert capture.finish('caller interrupted')['status'] == 'incomplete'
    assert (capture.directory / 'stop.json').is_file()


@pytest.mark.parametrize('j5,basket_j5', [(-50., None), (-50.001, None), (50., None), (57.423, None),
                                        (50., 50.), (50., -50.001)])
@pytest.mark.parametrize('action', ['grasp_bag', 'grasp_bottle'])
def test_handoff_rejects_old_over_limit_plan_before_recipient_ready(monkeypatch, handoff, j5, basket_j5, action):
    sent = []
    pose = {'device_id': 'as2w', 'frame_id': 'as2w_map', 'boot_id': 'boot',
            'agent_instance_id': 'agent', 'x': 0., 'y': 0., 'yaw_rad': 0.}
    deferred = {'ticket_id': 'ticket', 'profile_id': 'profile', 'recipient_device_id': 'as2w',
                'boot_id': 'boot', 'agent_instance_id': 'agent'}
    job = {'job_id': 'job', 'request_id': 'request', 'action': action,
           'state': 'running', 'phase': 'waiting_for_placement' if action=='grasp_bag' else 'waiting_for_recipient',
           'grasp_verified': True,
           'deferred_placement': deferred}

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class Socket:
        async def send_json(self, message):
            sent.append(message['type'])
            if message['type'] == 'plan_placement':
                assert message['action'] == action

        async def close(self):
            pass

    async def open_ws(*args):
        return Socket(), {'supports_deferred_placement': True, 'supports_dog_reposition': True}

    async def receive(ws, wanted, **kwargs):
        if wanted == 'status':
            return job
        if wanted == 'placement_plan_ready':
            payload = {'object_kind': action.removeprefix('grasp_'), 'profile_id': 'profile',
                       'robot_pose': pose, 'release_joint_deg': [10., 20., -40., 0., j5, 0.]}
            if basket_j5 is not None:
                payload['basket_entry_exit'] = {'joint_path_deg': [[10., 20., -40., 0., basket_j5, 0.]]}
            return {'type': wanted, 'plan': {'payload': payload}}
        return {'job_id': 'job', 'request_id': 'request'}

    monkeypatch.setattr(handoff.aiohttp, 'ClientSession', lambda **kwargs: Session(), raising=False)
    monkeypatch.setattr(handoff, 'tls_context', lambda *_: None)
    monkeypatch.setattr(handoff, 'open_runner_ws', open_ws)
    monkeypatch.setattr(handoff, 'receive_type', receive)
    report = {'pose': pose, 'pose_age_s': 0., 'fit_age_s': 0., 'calibration_confirmed': True}
    if abs(j5) > 50. or (basket_j5 is not None and abs(basket_j5) > 50.):
        with pytest.raises(ValueError, match='J5'):
            asyncio.run(handoff.run_handoff(job, report, 'token', Path('/cert')))
        assert 'recipient_ready' not in sent
    else:
        asyncio.run(handoff.run_handoff(job, report, 'token', Path('/cert')))
        assert 'recipient_ready' in sent


def test_bottle_entry_point_delegates_to_shared_cli_with_bottle_action(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, 'handoff_waiting_bag', SimpleNamespace(
        cli=lambda **kwargs: calls.append(kwargs) or 0))
    with pytest.raises(SystemExit) as raised:
        runpy.run_path(str(HERE / 'handoff_waiting_bottle.py'), run_name='__main__')
    assert raised.value.code == 0
    assert calls == [{'action': 'grasp_bottle'}]


def test_capture_cannot_bind_to_the_other_object_kind(capture_process):
    capture, _ = capture_process
    capture.start()
    other_action = 'grasp_bottle' if capture.action == 'grasp_bag' else 'grasp_bag'
    with pytest.raises(ValueError, match='类型'):
        capture.bind({'job_id': 'job', 'request_id': 'request', 'action': other_action})
    assert not (capture.directory / 'binding.json').exists()
