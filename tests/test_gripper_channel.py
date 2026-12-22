"""Run with simulated clocks, frames and motor transports only."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/piper_samples"))
import high_table_gpu as gpu
import bottle_high_table_start as task
import bottle_pick as pick
from test_open_view import simulate
from test_bottle_torque_grasp import fixture
from piper_gripper import State, channel, Close, Open
from piper_gripper.motion import monitor_motion
from piper_gripper.transfer import TransferGripMonitor


def view(monkeypatch, path, width):
    arm, clock, joints, sends, c = simulate(monkeypatch, path, width)
    clock.q = np.rint(gpu.VIEW * 1000).astype(int)
    c.update(prepare_empty_gripper=True, prepare_open_view=False)
    return arm, clock, joints, sends, c


@pytest.mark.parametrize("width,changed", [(0.4, True), (43.0, True), (76.8, False), (84.5, False)])
def test_open_is_idempotent(monkeypatch, tmp_path, width, changed):
    arm, clock, joints, sends, c = view(monkeypatch, tmp_path, width)
    bus = channel(arm)
    seen = []
    unsubscribe = bus.subscribe(lambda s: seen.append(s.state))
    assert gpu.prepare_empty(arm, c, gpu.VIEW, lambda q: None) == changed
    assert bool(sends) == changed
    n = len(sends)
    assert not gpu.prepare_empty(arm, c, gpu.VIEW, lambda q: None)
    assert len(sends) == n and not joints
    assert bus.opening["opening_m"] <= 0.070
    assert seen[-1] == State.OPEN
    retained = []
    bus.subscribe(retained.append)
    assert retained[-1].state == State.OPEN
    unsubscribe()
    assert json.loads((tmp_path / "gripper_status.jsonl").read_text().splitlines()[-1])["state"] == "open"


def test_stable_rebound_opens_once(monkeypatch, tmp_path):
    arm, clock, joints, sends, c = view(monkeypatch, tmp_path, 77.0)
    wait = arm.wait

    def rebound(dt):
        wait(dt)
        if not sends:
            clock.opening = 74.0

    arm.wait = rebound
    assert gpu.prepare_empty(arm, c, gpu.VIEW, lambda q: None)
    assert not joints and sends
    assert json.loads((tmp_path / "view_retry_gripper_opened.json").read_text())["corrections"] == 1


def test_no_automatic_release_or_observe_drive(monkeypatch, tmp_path):
    arm, clock, joints, sends, c = view(monkeypatch, tmp_path, 42.0)
    arm.bottle_hold_command = {"target_feedback_mm": 41.25}
    bus = channel(arm)
    with pytest.raises(RuntimeError, match="持瓶"):
        bus.publish(Open(c, lambda: None))
    arm.arm_only_observation = True
    with pytest.raises(RuntimeError, match="六轴"):
        bus.commands.publish(Close(c))
    assert not sends and not joints


def test_first_spike_clears_then_true_contact(monkeypatch, tmp_path):
    arm, clock, c = fixture(monkeypatch, tmp_path, force=lambda t: 0.51 if t.t == 0.0 or t.commands else 0.02)
    bus = channel(arm)
    seen = []
    bus.subscribe(lambda msg: seen.append(msg.state))
    w, record = bus.commands.publish(Close(c))
    assert record["step"] >= 1 and w == 68.0
    assert record["trigger_sample"]["timestamp_s"] > record["first_close_command_s"]
    assert seen == [State.UNKNOWN, State.CLOSING, State.GRASPED]
    assert [x[2] for x in clock.commands] == [620, 500]


def test_initial_preload_not_a_grasp(monkeypatch, tmp_path):
    arm, clock, c = fixture(monkeypatch, tmp_path, force=lambda _: 0.51, opening=lambda _: 84.5)
    with pytest.raises(RuntimeError, match="已有持续负载"):
        pick.close_bottle_by_torque(arm, c, continuous=True)
    assert channel(arm).status.state == State.FAULT
    assert not clock.commands and not (tmp_path / "contact.json").exists()


def test_closed_empty_is_distinct_from_grasped(monkeypatch, tmp_path):
    arm, clock, c = fixture(monkeypatch, tmp_path, force=lambda _: 0, opening=lambda _: -0.6)
    channel(arm).publish(Close(c, empty_at_home=True, home_verified=True))
    assert channel(arm).status.state == State.CLOSED
    assert not clock.commands and not (tmp_path / "contact.json").exists()


def test_transfer_reuses_same_sample_without_reopening(monkeypatch, tmp_path):
    arm, clock, c = fixture(monkeypatch, tmp_path, force=lambda _: 0.0)
    arm.holding_opening_tolerance_mm = 2.0
    arm.bottle_hold_command = dict(target_feedback_mm=67.25)
    original = arm.grip
    reads = []

    def read():
        reads.append(clock.t)
        return original()

    arm.grip = read
    monitor = TransferGripMonitor(arm, 68.0)
    for _ in range(11):
        state = arm.state()
        monitor_motion(arm, state, False, 68.0, (84.0, 86.0))
        assert monitor.check(np.zeros(6), "return", state=state)
        arm.wait(0.02)
    assert len(reads) == 11 and not clock.commands
    assert channel(arm).status.state == State.UNCERTAIN


def test_single_retry_rebuilds_scene(monkeypatch, tmp_path):
    arm, clock, joints, sends, c = view(monkeypatch, tmp_path, 76.8)
    q = task.LOOK.copy()
    clock.q = np.rint(q * 1000).astype(int)
    c["prepared_opening"] = dict(opening_m=0.063)
    first, second = dict(joint_deg=q), dict(joint_deg=q, recaptured=True)
    arm.capture = lambda: (first, q)
    monkeypatch.setattr(task, "view_plan", lambda *args: (lambda x: None, q, {}))
    calls = []

    def localize(path, frames, config):
        calls.append(frames[-1])
        if len(calls) == 1:
            raise task.OpeningTooNarrow(0.066)
        return {"radius_m": 0.033}, []

    monkeypatch.setattr(task, "localize", localize)
    monkeypatch.setattr(task, "capture_scene", lambda *args: [second])
    client = SimpleNamespace(analyze_bottle=lambda *a, **kw: calls.append("detect"))
    ref, _, _ = task.localize_for_pick(arm, c, [first], True, client)
    assert ref is second and calls == [first, "detect", second] and sends and not joints
    assert c["prepared_opening"]["opening_m"] > 0.066


@pytest.mark.parametrize("execute,diameter", [(False, 0.066), (True, 0.070)])
def test_preview_or_impossible_fit_never_actuates(monkeypatch, tmp_path, execute, diameter):
    arm, clock, joints, sends, c = view(monkeypatch, tmp_path, 76.8)
    c["prepared_opening"] = dict(opening_m=0.063)

    def cannot_fit(*a):
        raise task.OpeningTooNarrow(diameter)

    monkeypatch.setattr(task, "localize", cannot_fit)
    with pytest.raises(task.OpeningTooNarrow):
        task.localize_for_pick(arm, c, [{}], execute, object())
    assert not sends and not joints


def test_sdk_ownership():
    root = Path(__file__).resolve().parents[1]
    for tree in ("examples/piper_samples", "scripts", "src/eye_in_hand_toolkit"):
        for p in (root / tree).rglob("*.py"):
            s = p.read_text()
            for token in (".GripperCtrl(", ".GetArmGripperMsgs(", ".grip()", "jaw_sdk.command("):
                assert token not in s, (str(p), token)
