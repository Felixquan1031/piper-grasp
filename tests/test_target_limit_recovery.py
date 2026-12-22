from copy import deepcopy
from types import SimpleNamespace

import pytest

from eye_in_hand_toolkit.target_limit_recovery import (
    apply_current_hold, apply_zero_hold, plan_current_hold, plan_zero_hold,
)


def state():
    return {"timestamps": [100.0] * 3, "mode": 1, "move_mode": 0, "teach_status": 0,
            "motion_status": 0, "arm_status": 4, "error_code": 0, "joints_mdeg": [0] * 6,
            "motors": [{"enabled": True, "fault": False} for _ in range(6)]}


@pytest.mark.parametrize("problem", ["stale", "other_fault", "joint_error", "disabled", "motor_fault",
                                     "moving", "wrong_pose", "out_of_range", "teaching", "unstable"])
def test_recovery_plan_rejects_every_condition_outside_the_diagnosed_trip(problem):
    samples = [state() for _ in range(4)]
    sample = samples[-1]
    if problem == "stale": sample["timestamps"][0] = 99
    elif problem == "other_fault": sample["arm_status"] = 7
    elif problem == "joint_error": sample["error_code"] = 1
    elif problem == "disabled": sample["motors"][0]["enabled"] = False
    elif problem == "motor_fault": sample["motors"][0]["fault"] = True
    elif problem == "moving": sample["motion_status"] = 1
    elif problem == "wrong_pose": sample["joints_mdeg"][0] = 1000
    elif problem == "out_of_range": sample["joints_mdeg"][1] = -100
    elif problem == "teaching": sample["teach_status"] = 1
    elif problem == "unstable": sample["joints_mdeg"][0] = 150
    with pytest.raises((ValueError, RuntimeError)):
        plan_zero_hold(samples, now=100.0)


def test_recovery_uses_only_the_current_joint_hold_and_leaves_paused():
    current = state()
    calls = []

    class Robot:
        def MotionCtrl_1(self, *args):
            calls.append(("track", args))

        def JointCtrl(self, *args):
            assert args == (0,) * 6
            calls.append(("hold", args))

        def MotionCtrl_2(self, *args):
            assert args == (1, 1, 5, 0)
            calls.append(("mode", args))
            current.update(arm_status=0, move_mode=1)

    result = apply_zero_hold(Robot(), plan_zero_hold([deepcopy(current) for _ in range(4)], now=100),
                             lambda: deepcopy(current), clock=SimpleNamespace(time=lambda: 100, monotonic=lambda: 100))
    assert result["arm_status"] == 0
    assert calls == [("track", (0, 1, 0)), ("track", (0, 3, 0)), ("hold", (0,) * 6),
                     ("mode", (1, 1, 5, 0)), ("hold", (0,) * 6), ("track", (0, 1, 0))]


def test_failed_hold_recovery_times_out_and_never_resets_or_enables():
    elapsed = [100.0]
    calls = []
    robot = SimpleNamespace(
        MotionCtrl_1=lambda *args: calls.append(("track", args)),
        JointCtrl=lambda *args: calls.append(("hold", args)),
        MotionCtrl_2=lambda *args: calls.append(("mode", args)),
    )
    clock = SimpleNamespace(time=lambda: elapsed[0], monotonic=lambda: elapsed[0],
                            sleep=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds))

    def feedback():
        value = state()
        value["timestamps"] = [elapsed[0]] * 3
        return value

    with pytest.raises(RuntimeError, match="不自动复位"):
        apply_zero_hold(robot, (0,) * 6, feedback, clock=clock, timeout_s=0.05)
    assert calls[-1] == ("track", (0, 1, 0))
    assert all(name in ("track", "hold", "mode") for name, _ in calls)


def test_changed_pose_aborts_before_any_recovery_write():
    initial = state()
    initial["joints_mdeg"][0] = 150
    with pytest.raises(RuntimeError, match="已变化"):
        apply_zero_hold(object(), (0,) * 6, lambda: initial, clock=SimpleNamespace(time=lambda: 100))


def current_samples():
    samples = [state() for _ in range(4)]
    for i, value in enumerate(samples):
        value['joints_mdeg'] = [35260, 93, -5404, -67390, 21964, 65354]
        value['motion_status'] = 1
        value['timestamps'] = [99.82 + i*.06] * 3
    return samples


def test_stationary_nonzero_rejected_target_can_be_replaced_by_its_actual_joint_hold():
    samples = current_samples()
    hold = plan_current_hold(samples, now=100)
    assert hold == tuple(samples[-1]['joints_mdeg'])
    current = deepcopy(samples[-1])
    calls = []

    def mode(*args):
        calls.append(('mode', args))
        current.update(arm_status=0, move_mode=1)

    robot = SimpleNamespace(MotionCtrl_1=lambda *args: calls.append(('track', args)),
                            JointCtrl=lambda *args: calls.append(('hold', args)), MotionCtrl_2=mode)
    after = apply_current_hold(robot, hold, lambda: deepcopy(current),
                               clock=SimpleNamespace(time=lambda: 100, monotonic=lambda: 100))
    assert after['arm_status'] == 0
    assert all(args == hold for name, args in calls if name == 'hold')
    assert calls[-1] == ('track', (0, 1, 0))
    assert ('track', (0, 2, 0)) not in calls, 'never resume the rejected plan'


@pytest.mark.parametrize('problem', ['unstable', 'same_cached_frame', 'collision', 'out_of_range'])
def test_current_hold_rejects_unproven_or_faulted_states(problem):
    samples = current_samples()
    if problem == 'unstable': samples[-1]['joints_mdeg'][0] += 60
    elif problem == 'same_cached_frame':
        for value in samples: value['timestamps'] = [100]*3
    elif problem == 'collision': samples[-1]['arm_status'] = 7
    elif problem == 'out_of_range': samples[-1]['joints_mdeg'][1] = -1
    with pytest.raises((ValueError, RuntimeError)):
        plan_current_hold(samples, now=100)
