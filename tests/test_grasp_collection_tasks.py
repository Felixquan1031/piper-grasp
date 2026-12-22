"""Task/result contracts and deferred bottle configuration without hardware."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from eye_in_hand_toolkit.grasp_tasks import completed_grasp_home, grasp_task

ROOT = Path(__file__).resolve().parents[1]


def test_collection_only_accepts_known_grasp_actions():
    assert grasp_task('grasp_bottle')['object_kind'] == 'bottle'
    with pytest.raises(ValueError):
        grasp_task('grasp_unknown')


@pytest.mark.parametrize('value', [None, [], 'bad', {}, {'transfer_release': []},
                                  {'transfer_release': {'placement_return': []}}])
def test_incomplete_or_malformed_bottle_results_never_confirm_home(value):
    if isinstance(value, dict):
        value = {'status': 'bottle_pick_transfer_release_verified', **value}
    assert completed_grasp_home(value, 'grasp_bottle') is None


@pytest.mark.parametrize('stop_at_transition', [True, False])
def test_deferred_bottle_handoff_enables_reverse_only_after_recipient_ready(monkeypatch, stop_at_transition):
    monkeypatch.syspath_prepend(str(ROOT / 'scheduler_runner_as2w_20261019'))
    spec = importlib.util.spec_from_file_location(
        'deferred_under_test', ROOT / 'scheduler_runner_as2w_20261019/deferred_grasp.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    config = {'bottle_transfer': {'profile': 'fixed_waypoints', 'speed_percent': 18}}
    if stop_at_transition:
        config['bottle_transfer']['stop_at_observation_transition'] = True

    def wait(arm, width, settings, control):
        assert 'return_via_placement_trace' not in settings['bottle_transfer']
        calls.append('recipient_ready')

    def original(arm, width, settings, *args, **kwargs):
        assert settings['bottle_transfer'].get('return_via_placement_trace', False) is not stop_at_transition
        assert settings['bottle_transfer']['speed_percent'] == 18
        calls.append('transfer')
        return 'result'

    release = SimpleNamespace(fixed_transfer_and_release=original)
    monkeypatch.setitem(sys.modules, 'bottle_resume_release', release)
    monkeypatch.setattr(module, 'wait_for_recipient', wait)
    module.install_boundary('grasp_bottle', None, '/mock/control')
    assert release.fixed_transfer_and_release(None, 61.4, config) == 'result'
    assert calls == (['transfer'] if stop_at_transition else ['recipient_ready', 'transfer'])
