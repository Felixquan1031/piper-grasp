from copy import deepcopy
import pytest
from eye_in_hand_toolkit.jog_control import (
    check_feedback_health, check_targets, jog_target, recovery_target,
)


def good_state():
    return {"timestamps": [100, 100, 100], "mode": 1, "arm_status": 0, "error_code": 0,
            "motors": [{"enabled": True, "fault": False} for _ in range(6)],
            "joints_mdeg": [5000, 23000, -32000, 17000, -15000, 22000]}


def test_jog_preserves_every_unselected_joint_exactly():
    state = good_state()
    original = deepcopy(state)
    assert jog_target(state, 3, 1.5, now=100.1) == [5000, 23000, -32000, 18500, -15000, 22000]
    assert state == original


@pytest.mark.parametrize("problem", ["stale", "mode", "fault", "disabled", "arm_error", "too_large", "limit"])
def test_unsafe_jog_rejected(problem):
    s = good_state()
    delta = 1
    if problem == "stale": s["timestamps"][0] = 99
    elif problem == "mode": s["mode"] = 2
    elif problem == "fault": s["motors"][4]["fault"] = True
    elif problem == "disabled": s["motors"][2]["enabled"] = False
    elif problem == "arm_error": s["arm_status"] = 7
    elif problem == "too_large": delta = 3
    elif problem == "limit": s["joints_mdeg"][0] = 150000
    with pytest.raises(ValueError): jog_target(s, 0, delta, now=100.1)


@pytest.mark.parametrize("index,value", [(1, -22989), (2, 4250), (3, 100001)])
def test_out_of_range_unselected_joint_blocks_all_targets(index, value):
    s = good_state()
    s["joints_mdeg"][index] = value
    with pytest.raises(ValueError):
        jog_target(s, 0, 1, now=100.1)
    with pytest.raises(ValueError):
        check_targets(s["joints_mdeg"])


def test_recovery_allows_only_bounded_known_safe_target():
    s = good_state()
    s["joints_mdeg"][1:3] = [-23000, 4200]
    target = [5000, 0, 0, 17000, -15000, 22000]
    assert recovery_target(s, target, now=100.1) == target
    target[1] = 10000
    with pytest.raises(ValueError, match="30°"):
        recovery_target(s, target, now=100.1)


def test_recovery_rejects_disabled_or_out_of_range_destination():
    s = good_state()
    s["motors"][0]["enabled"] = False
    with pytest.raises(ValueError, match="尚未全部使能"):
        recovery_target(s, s["joints_mdeg"], now=100.1)
    s = good_state()
    target = list(s["joints_mdeg"]); target[2] = 1000
    with pytest.raises(ValueError, match="超出名义范围"):
        recovery_target(s, target, now=100.1)


def test_healthy_feedback_can_be_checked_before_entering_can_mode():
    s = good_state()
    s["mode"] = 2
    check_feedback_health(s, now=100.1)
    with pytest.raises(ValueError, match="Slave 待机"):
        jog_target(s, 0, 1, now=100.1)


def test_standby_slave_accepts_valid_first_jog_target():
    s = good_state()
    s["mode"] = 0
    assert jog_target(s, 0, 1, now=100.1) == [6000, 23000, -32000, 17000, -15000, 22000]


@pytest.mark.parametrize("problem", ["stale", "fault", "arm_error"])
def test_mode_switch_health_check_rejects_bad_feedback(problem):
    s = good_state()
    s["mode"] = 2
    if problem == "stale":
        s["timestamps"][0] = 99
    elif problem == "fault":
        s["motors"][4]["fault"] = True
    elif problem == "arm_error":
        s["arm_status"] = 7
    with pytest.raises(ValueError):
        check_feedback_health(s, now=100.1)


def test_motor_fault_reports_specific_protection_reason():
    s=good_state();s['motors'][4].update(
        fault=True,fault_reasons=['collision_status','driver_error_status'])
    with pytest.raises(ValueError,match='关节 5（碰撞保护、驱动错误）'):
        check_feedback_health(s,now=100.1)
