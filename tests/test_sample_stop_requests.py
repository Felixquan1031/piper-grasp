"""Stop provenance and responsive offline planning; no hardware commands."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import common
import bottle_pick as pick
from visualization import request_stop


def test_closing_after_stop_preserves_original_source(tmp_path):
    assert request_stop(tmp_path,'escape_key')
    first=json.loads((tmp_path/'STOP').read_text())
    request_stop(tmp_path,'window_close')
    assert json.loads((tmp_path/'STOP').read_text())==first
    assert first['source']=='escape_key'
    history=[json.loads(line) for line in (tmp_path/'stop_requests.jsonl').read_text().splitlines()]
    assert [r['source'] for r in history]==['escape_key','window_close']


def test_close_after_completion_does_not_create_stop(tmp_path):
    (tmp_path/'view.json').write_text('{"finished": true}')
    assert not request_stop(tmp_path,'window_close')
    assert not (tmp_path/'STOP').exists()


@pytest.mark.parametrize('source,label',[('escape_key','Esc 键'),('stop_button','停止动作按钮'),('q_key','Q 键')])
def test_stop_file_is_honored_with_source(tmp_path,source,label):
    request_stop(tmp_path,source)
    arm=common.Controller(common.NoCamera(),threading.Event(),tmp_path)
    with pytest.raises(common.StopRequested,match=label):arm.cancel_check()
    assert (tmp_path/'STOP').exists()  # Never delete or bypass a stop request.


def test_cancel_is_not_wrapped_as_a_gripper_fault(tmp_path):
    error=common.StopRequested('收到 Esc 键停止请求')
    def cancel():raise error
    arm=SimpleNamespace(cancel_check=cancel)
    with pytest.raises(common.StopRequested) as got:pick.observation_gripper(arm,tmp_path,'test')
    assert got.value is error and '夹爪反馈' not in str(got.value)
    assert json.loads((tmp_path/'view_retry_gripper_test.json').read_text())['status']=='stopped_by_request'


def test_planning_stops_between_opening_checks():
    path=ROOT/'results/user_samples/20260912_171430_bottle/view_retry_before.npz'
    if not path.exists():pytest.skip('local RGB-D regression fixture not installed')
    with np.load(path,allow_pickle=False) as z:frame={k:z[k] for k in z.files}
    reports=[];stopped=False
    def progress(done,total,elapsed):
        nonlocal stopped
        reports.append((done,total))
        if done==1:stopped=True
    def cancel():
        if stopped:raise common.StopRequested('planner stop test')
    target=np.asarray(frame['joint_deg']).copy();target[4]-=20
    with pytest.raises(common.StopRequested,match='planner stop test'):
        pick.plan_probe(frame,target,observation_reposition=True,
                        gripper_openings_m=np.linspace(0,.070,15),cancel=cancel,progress=progress)
    assert reports==[(0,1215),(1,1215)]


@pytest.mark.parametrize('stop_at',[1,2])
def test_direct_view_target_honors_stop(stop_at):
    calls=0
    def cancel():
        nonlocal calls
        calls+=1
        if calls==stop_at:raise common.StopRequested('direct tilt stop test')
    with pytest.raises(common.StopRequested,match='direct tilt stop test'):
        pick.plan_detection_view_raise({'joint_deg':[0,0,0,0,0,0]},cancel=cancel)
    assert calls==stop_at
