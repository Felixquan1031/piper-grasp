"""Only mock cameras and CAN; never connect devices in these workflow checks."""
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/piper_samples"))
import bottle_pick as pick


@pytest.mark.parametrize("args", [
    ["--record-act-approach"],
    ["--execute", "--record-act-approach", "--stage", "approach"],
    ["--execute", "--record-act-approach", "--resume-run", "unused"],
    ["--execute", "--record-act-approach", "--resume-approach-run", "unused"],
    ["--execute", "--record-act-approach", "--check-waypoints"],
])
def test_invalid_collection_modes_fail_before_hardware(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["bottle_pick.py", *args])
    monkeypatch.setattr(pick, "CameraSource", lambda: pytest.fail("must not create camera"))
    with pytest.raises(SystemExit) as error:
        pick.main()
    assert error.value.code == 2


@pytest.mark.parametrize("failure", [None, "approach", "closure_or_transfer", "record_cleanup"])
@pytest.mark.parametrize('parallel',[False,True])
def test_capture_starts_after_open_stops_before_close_and_rejects_failures(monkeypatch, tmp_path, failure, parallel):
    stages = []
    q = np.zeros(6)
    frame = {"color": np.zeros((530, 848, 3), np.uint8)}
    recorder = SimpleNamespace(finalized=False, stopped=False)
    def stop():
        if not recorder.stopped:
            stages.append("record_stop")
            recorder.stopped = True
    def finish(success, reason="", evidence=None):
        stop()
        recorder.finalized = True
        recorder.success = bool(success)
        recorder.evidence = evidence
        stages.append("record_finish")
        if failure == "record_cleanup": raise OSError("fixture metadata write failed")
        return {"grasp_verified": bool(success), "sample_count": 80, "rejection_reason": reason}
    recorder.stop, recorder.finish = stop, finish
    class Camera:
        def __init__(self):
            self.quit = threading.Event()
            self.thread = None
        def start(self): pass
        def health(self): pass
    class Arm:
        def __init__(self, *args, **kwargs): self.run = tmp_path
        @contextlib.contextmanager
        def connection(self):
            try:
                yield
            finally:
                assert recorder.finalized, "CAN must remain connected until reader cleanup"
        def capture(self): return frame, q.copy()
        def cancel_check(self): pass
        def state(self): return {"joints_mdeg": [0] * 6}
        def open_empty(self, *args, **kwargs):
            stages.append("open")
            return 84.
        def start_approach_opening(self,target,on_open=None):
            self.approach_opening=None;self.on_open=on_open
            stages.append('open_start')
        def finish_approach_opening(self):
            if self.approach_opening is None:
                stages.append('open');self.approach_opening=84.
                self.on_open()
        def cancel_approach_opening(self):pass
    def start(arm, config):
        assert stages[-1] == "open" and arm.approach_opening == 84.
        stages.append("record_start")
        return recorder
    def approach(*args):
        assert not recorder.stopped
        stages.append(args[-1])
        if parallel:args[0].finish_approach_opening()
        if failure in ("approach","record_cleanup"): raise RuntimeError("fixture approach failed")
        return frame, q.copy()
    def grasp(*args):
        assert recorder.stopped, "closure cannot be part of approach training"
        stages.append("close_lift_transfer")
        if failure == "closure_or_transfer": raise RuntimeError("fixture grasp failed")
        (tmp_path / "contact.json").write_text(json.dumps({
            "status": "torque_threshold_grasped", "confirmed_abs_effort_nm": .6}))
        return {"status": "bottle_pick_transfer_release_verified"}
    def fail(*args):
        # Original failure hold must run before any recording disk writes.
        stages.append("motion_failure")
    config = copy.deepcopy(pick.load_config(pick.CONFIG))
    config.update(grasp_table_contact_reviewed=True, smooth_motion_transitions=False,
                  placement={"release_joint_deg": [0.] * 6})
    monkeypatch.setattr(pick, "load_config", lambda path: config)
    monkeypatch.setattr(pick, "CameraSource", Camera)
    monkeypatch.setattr(pick, "Controller", Arm)
    monkeypatch.setattr(pick, "VisionClient", lambda: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(pick, "Viewer", lambda *a: SimpleNamespace(start=lambda: None, finish=lambda: None))
    monkeypatch.setattr(pick, "context", lambda *a: (threading.Event(), tmp_path))
    for name in ("require_desktop_closed", "check_calibration", "save_frame", "publish"):
        monkeypatch.setattr(pick, name, lambda *a, **kw: None)
    monkeypatch.setattr(pick, "recognize_with_view_retry", lambda *a, **kw: ({}, frame, q.copy()))
    monkeypatch.setattr(pick, "plan_pick", lambda *a, **kw: {"prepare_required": True,
        "prepare_deg": q.tolist(), "approach_route": {"waypoints": [
            {"name": n, "joint_deg": q.tolist()} for n in ("pregrasp", "grasp")]}})
    monkeypatch.setattr(pick, "start_act_approach_recording", start)
    monkeypatch.setattr(pick, "approach_bottle", approach)
    monkeypatch.setattr(pick, "execute_grasp", grasp)
    monkeypatch.setattr(pick, "fail", fail)
    monkeypatch.setattr(sys, "argv", ["bottle_pick.py", "--execute", "--record-act-approach", "--no-view",
                                    *([] if parallel else ['--no-parallel-open'])])
    if failure:
        with pytest.raises(RuntimeError, match="fixture"):
            pick.main()
        assert recorder.success is False and recorder.finalized
        tail = (["motion_failure", "record_stop", "record_finish"]
                if failure in ("approach","record_cleanup") else ["motion_failure", "record_finish"])
        assert stages[-len(tail):] == tail
    else:
        pick.main()
        assert recorder.success and recorder.evidence["contact_confirmed"]
        prefix=(['open_start','prepare','open','record_start'] if parallel else
                ['open','record_start','prepare'])
        assert stages == [*prefix, "pregrasp", "grasp",
                          "record_stop", "close_lift_transfer", "record_finish"]


def test_bottle_adapter_forwards_collection_flag_only_to_pick(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("act_tool", ROOT / "tools/pick_and_place/pick_and_place.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    task = tool.resolve_task("table", "basket", "bottle")
    task["cycle"]["record_act_approach"] = True
    task_config, runner = tool.build_bottle_files(task, tmp_path)
    value = json.loads(task_config.read_text())
    value['grasp_table_contact_reviewed'] = True  # mocked hardware only
    task_config.write_text(json.dumps(value))
    spec = importlib.util.spec_from_file_location("act_cycle", ROOT / "tools/pick_and_place/bottle_cycle.py")
    cycle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cycle)
    monkeypatch.setattr(cycle, "PROJECT_ROOT", tmp_path)
    commands = []
    monkeypatch.setattr(cycle, "run", lambda command: commands.append(command) or 0)
    cycle.main(["--execute", "--config", str(runner)])
    assert len(commands) == 2
    assert "--record-act-approach" not in commands[0]
    assert "--record-act-approach" in commands[1]
    for args in (["table", "basket", "bottle", "--check", "--record-act-approach"],
                 ["table", "basket", "takeout_bag", "--execute", "--record-act-approach"]):
        with pytest.raises(SystemExit) as error:
            tool.main(args)
        assert error.value.code == 2
    with pytest.raises(SystemExit):
        cycle.main(["--check", "--config", str(runner)])
