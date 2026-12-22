"""Verify the operator's exact Tool command using a harmless fake executable."""

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import AsyncMock, patch
import uuid

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scheduler_runner_as2w_20261019 import queue_runner
from scheduler_runner_as2w_20261019.queue_runner import QueueRunner
from scheduler_runner_as2w_20261019.runner import Runner, action_argv, is_action_process, placement_reference
from eye_in_hand_toolkit.planning_limits import require_planned_j5


PARAMS = {"headless": True, "speed_percent": 18, "planning_timeout_s": 120}
OPERATOR_ARGS = ["--execute", "--auto-observe", "--planning-timeout", "120",
                 "--speed", "18", "--approach-speed-factor", "1.0",
                 "--gripper-close-mode", "fast", "--no-view"]
BAG_OPERATOR_ARGS = ["--execute", "--auto-observe", "--candidate-source", "geometry",
                     "--planning-timeout", "120", "--speed", "18",
                     "--observe-duration", "2", "--approach-duration", "7",
                     "--approach-speed-factor", "1.0", "--gripper-close-mode", "fast", "--no-view"]
COMMANDS = [("grasp_bottle", "graspgenx-pick", OPERATOR_ARGS),
            ("grasp_bag", "graspgenx-bag-pick", BAG_OPERATOR_ARGS)]


def fake_project(directory):
    project = Path(directory) / "project with spaces"
    for name in (".venv/bin/python", "examples/piper_samples/bottle_pick.py",
                 "examples/piper_samples/bag_pick.py", "examples/piper_samples/bag_graspgenx_pick.py",
                 "examples/piper_samples/0"):
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    body = textwrap.dedent('''\
        #!/usr/bin/env python3
        import json
        import sys
        from pathlib import Path
        project = Path.cwd()
        (project / 'cli_call.json').write_text(json.dumps({'args': sys.argv[1:], 'cwd': str(project)}))
        task = 'bag' if Path(sys.argv[0]).name == 'graspgenx-bag-pick' else 'bottle'
        run = project / ('results/user_samples/offline_' + task)
        run.mkdir(parents=True)
        result = {'status': task + '_pick_transfer_release_verified'}
        if task == 'bag':
            result['warnings'] = [{'code': 'CAMERA_HANDLE_CLEARANCE', 'sample_count': 2}]
        (run / 'result.json').write_text(json.dumps(result))
        print('GBAG3_EVENT ' + json.dumps({'event': 'run_directory', 'path': str(run)}), flush=True)
        ''')
    for name in ("graspgenx-pick", "graspgenx-bag-pick"):
        entry = project / name
        entry.write_text(body)
        entry.chmod(0o700)
    return project


def test_held_bottle_finishes_without_delivery(tmp_path):
    async def hold(_runner, job, _argv):
        (tmp_path / 'result.json').write_text(json.dumps(dict(
            status='bottle_held_at_transition', automatic_release=False, automatic_home=False)))
        job.update(run_dir=str(tmp_path), exit_code=0)

    async def check():
        runner = QueueRunner(ROOT, tmp_path / 'store', 'offline', executor=hold, hardware_check=False)
        job = dict(job_id='hold', request_id='hold', action='grasp_bottle',
                   deferred_placement={'ticket_id': 'test'}, cancel_requested=False,
                   recipient_released=False, grasp_verified=False)
        runner.jobs['hold'] = job
        runner.active = 'hold'
        await runner.execute(job, [])
        assert job['state'] == job['phase'] == 'holding_at_transition'
        assert job['grasp_verified'] and not job['recipient_released']
        assert 'placement_verification' not in job
        assert runner.active is None
    asyncio.run(check())


@pytest.mark.parametrize('target_j5,replan_succeeds', [(55.6, True), (-55.6, True), (55.6, False)])
def test_deferred_bag_replans_before_authorizing_transfer(tmp_path, monkeypatch, target_j5, replan_succeeds):
    async def check():
        runner = QueueRunner(ROOT, tmp_path, 'offline', hardware_check=False)
        recipient = dict(ticket_id='ticket', recipient_device_id='as2w', profile_id='profile',
                         boot_id='boot', agent_instance_id='agent')
        job = dict(job_id='job', request_id='request', action='grasp_bag', deferred_placement=recipient,
                   state='running', phase='lifting', grasp_verified=False)
        runner.jobs['job'] = job
        runner.requests['request'] = 'job'
        runner.active = 'job'
        target = dict(profile_id='profile', robot_pose=dict(device_id='as2w', boot_id='boot',
                      agent_instance_id='agent'), release_joint_deg=[0., 20., -40., 0., target_j5, 0.])
        message = dict(version=1, type='recipient_ready', request_id='request', ticket_id='ticket', placement=target)
        safe = {**target, 'release_joint_deg': [0., 20., -40., 0., 42., 0.]}
        control = tmp_path / 'recipient.json'

        def validate(value, action):
            require_planned_j5([value['release_joint_deg']])
            return value

        async def replan(request):
            assert not control.exists() and job['grasp_verified']
            assert request['pose'] == target['robot_pose']
            if not replan_succeeds:
                return {'type': 'placement_unreachable', 'message': '没有合格的放置解'}
            return {'type': 'placement_plan_ready', 'plan': {'payload': safe}}

        def write_config(project, store, job_id, action, placement):
            path = store / 'config.json'
            path.write_text(json.dumps(placement))
            return path

        monkeypatch.setattr(queue_runner, 'validate_payload', validate)
        monkeypatch.setattr(queue_runner, 'build_config', write_config)
        monkeypatch.setattr(runner, 'worker_plan', replan)
        with pytest.raises(ValueError, match='尚未进入放置确认'):
            await runner.recipient_ready(message)
        assert not control.exists() and not job['grasp_verified']
        job['phase']='waiting_for_placement'
        await runner.emit(dict(job_id='job',type='progress',phase='waiting_for_placement'))
        assert job['grasp_verified']
        if not replan_succeeds:
            with pytest.raises(ValueError, match='重规划失败'):
                await runner.recipient_ready(message)
            assert not control.exists() and not job.get('recipient_released')
            return
        assert (await runner.recipient_ready(message))['duplicate'] is False
        assert control.is_file() and job['placement'] == safe
        assert job['grasp_verified']
        assert (await runner.recipient_ready(message))['duplicate'] is True

    asyncio.run(check())


class GraspLaunchTest(unittest.TestCase):
    def test_actions_use_exact_operator_arguments(self):
        for action, entry, args in COMMANDS:
            with self.subTest(action=action):
                self.assertEqual(action_argv(ROOT, action, PARAMS), ["./" + entry, *args])

    def test_actual_subprocess_uses_exact_operator_command_and_cwd_once(self):
        async def check(action, entry, args):
            with tempfile.TemporaryDirectory() as directory:
                project = fake_project(directory)
                store = Path(directory) / "store"
                runner = Runner(project, store, "offline-token", hardware_check=False)
                request = {"version": 1, "type": "run", "request_id": str(uuid.uuid4()),
                           "action": action, "params": dict(PARAMS)}
                accepted = await runner.run(request)
                await runner.task
                saved = json.loads((store / "jobs.json").read_text())["jobs"][0]
                self.assertEqual(saved["state"], "succeeded")
                self.assertEqual(saved["execution_argv"], ["./" + entry, *args])
                self.assertEqual(saved["execution_cwd"], str(project))
                warnings = [{"code": "CAMERA_HANDLE_CLEARANCE", "sample_count": 2}] if action == "grasp_bag" else []
                self.assertEqual(saved.get("warnings", []), warnings)
                call_file = project / "cli_call.json"
                call = json.loads(call_file.read_text())
                self.assertEqual(call, {"args": args, "cwd": str(project)})
                first_write = call_file.stat().st_mtime_ns
                retry = await runner.run(request)
                self.assertEqual(retry["job_id"], accepted["job_id"])
                self.assertTrue(retry["duplicate"])
                self.assertEqual(call_file.stat().st_mtime_ns, first_write)

        for action, entry, args in COMMANDS:
            with self.subTest(action=action):
                asyncio.run(check(action, entry, args))

    def test_deferred_recipient_job_keeps_its_separate_adapter(self):
        async def check(action):
            with tempfile.TemporaryDirectory() as directory:
                project = fake_project(directory)
                runner = QueueRunner(project, Path(directory) / "store", "offline-token", hardware_check=False)
                recipient = {"ticket_id": "offline-ticket", "recipient_device_id": "as2w",
                             "profile_id": placement_reference()["profile_id"],
                             "boot_id": "offline-boot", "agent_instance_id": "offline-agent"}
                request = {"version": 1, "type": "run", "request_id": str(uuid.uuid4()),
                           "action": action, "params": {**PARAMS, "deferred_placement": recipient}}
                with patch.object(runner, "execute", new=AsyncMock()) as execute:
                    await runner.run(request)
                    await runner.task
                    argv = execute.call_args.args[1]
                self.assertEqual(Path(argv[1]).name, "deferred_grasp.py")
                script = "bottle_pick.py" if action == "grasp_bottle" else "bag_pick.py"
                self.assertEqual(argv[argv.index("--script") + 1], str(project / "examples/piper_samples" / script))
                self.assertIn("--control", argv)

        for action, _, _ in COMMANDS:
            with self.subTest(action=action):
                asyncio.run(check(action))

    def test_direct_entry_must_exist_and_be_executable(self):
        for action, name, _ in COMMANDS:
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                project = fake_project(directory)
                runner = Runner(project, Path(directory) / "store", "offline-token", hardware_check=False)
                entry = project / name
                entry.chmod(0o600)
                self.assertFalse(runner.preflight(action)["ready"])
                entry.chmod(0o700)
                self.assertTrue(runner.preflight(action)["ready"])
                entry.unlink()
                self.assertFalse(runner.preflight(action)["ready"])

    def test_shell_entry_is_detected_as_an_existing_controller(self):
        for _, entry, _ in COMMANDS:
            with self.subTest(entry=entry):
                self.assertTrue(is_action_process(ROOT, ["bash", "./" + entry, "--execute"], ROOT))
                self.assertFalse(is_action_process(ROOT, ["bash", "./" + entry, "--execute"], "/tmp"))
        self.assertTrue(is_action_process(ROOT,
            ["python", "examples/piper_samples/bag_graspgenx_pick.py", "--execute"], ROOT))


if __name__ == "__main__":
    unittest.main()
