"""No tests in this module connect to CAN or instantiate a camera pipeline."""
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import grasp_engine as engine
from grasp_camera import validate_frame
from grasp_ipc import validate_request, write_json, read_status, submit
from observe_can_servo import observe, apply_cap_mask
from local_can_servo import proposal
from local_can_servo import clearance_recovery_allowed
from paper_can_lift_test import background_flow
import guarded_can_approach as guard


def reference():
    with np.load(ROOT / 'assets/grasp/reference.npz') as z:
        return {k: z[k].copy() for k in z.files}


def test_margin_recovery_only_moves_outward_without_other_collision():
    def c(mm, problems):
        return {'closest_arm_can_m': mm/1000, 'problems': problems}
    good=[c(1.8,['can:link7']),c(1.9,['can:link7']),c(2.8,[])]
    assert clearance_recovery_allowed(good,'lateral_alignment')
    assert not clearance_recovery_allowed(good,'approach')
    for bad in ([c(.8,['can:link7']),c(2.8,[])],
                [good[0],c(1.7,['can:link7']),good[-1]],
                [good[0],c(2.8,['self:link4:link6'])],
                [good[0],c(-1,['can:link7']),good[-1]],
                [good[0],c(1.99,['can:link7'])]):
        assert not clearance_recovery_allowed(bad,'lateral_alignment')


def test_recorded_off_center_can_gets_bounded_lateral_recovery():
    geometry=json.loads((ROOT/'results/desktop_grasp/recenter_20260911/initial.json').read_text())
    q=np.array(geometry['joint_deg'])
    path,report=proposal(q,geometry)
    assert report['phase']=='lateral_alignment' and report['clearance_recovery']
    assert report['final_arm_clearance_mm']>3.5
    assert np.max(abs(np.diff(path,axis=0)))<=.2
    for z in path:
        engine.check_profile(z,geometry)


def test_desktop_command_expiration_and_no_queueing():
    request = {'instance': 'new', 'time': 100., 'action': 'grasp', 'observation_id': 'fresh'}
    validate_request(request, 'new', False, now=101)
    for instance, busy, now in [('old', False, 101), ('new', True, 101), ('new', False, 111), ('new', False, 99)]:
        with pytest.raises(ValueError):
            validate_request(request, instance, busy, now)
    with pytest.raises(ValueError):
        validate_request({**request, 'observation_id': None}, 'new', False, 101)


def test_mailbox_is_bound_to_live_instance(tmp_path):
    with pytest.raises(FileNotFoundError):
        submit('inspect', tmp_path)
    write_json(tmp_path / 'status.json', {'instance': 'window', 'heartbeat': time.time(), 'busy': False})
    ident = submit('inspect', tmp_path, cap=[430, 250])
    content = json.loads((tmp_path / 'requests' / (ident + '.json')).read_text())
    assert content['instance'] == 'window' and content['cap'] == [430, 250]
    submit('stop', tmp_path)
    assert (tmp_path / 'STOP.json').exists()
    write_json(tmp_path / 'status.json', {'instance': 'window', 'heartbeat': 1, 'busy': False})
    with pytest.raises(RuntimeError):
        read_status(tmp_path)


def test_camera_rejects_stale_wrong_intrinsics_and_other_device():
    f = reference()
    f['timestamp_s'] = np.array(time.time())
    meta = {'device': {'serial': engine.PROFILE['camera_serial']}}
    validate_frame(f, meta)
    with pytest.raises(RuntimeError):
        validate_frame(f, {'device': {'serial': 'another-camera'}})
    with pytest.raises(RuntimeError):
        validate_frame({**f, 'timestamp_s': 1}, meta)
    with pytest.raises(RuntimeError):
        validate_frame({**f, 'distortion': f['distortion'][:5]}, meta)
    bad = f['camera_matrix'].copy(); bad[0, 0] += 1
    with pytest.raises(RuntimeError):
        validate_frame({**f, 'camera_matrix': bad}, meta)


def test_workspace_and_loaded_gripper_interlocks():
    q = reference()['joint_deg']
    engine.check_profile(q)
    for bad in ([0] * 6, [np.nan] * 6, [90] * 6):
        with pytest.raises(RuntimeError):
            engine.check_profile(bad)
    with pytest.raises(RuntimeError):
        engine.check_profile(q, {'top_center_m': [.5, .02, .15], 'axis': [0, 0, 1]})
    engine.check_opening({'opening_mm': 85.4})
    with pytest.raises(RuntimeError):
        engine.check_opening({'opening_mm': 71.4})


def test_contact_requires_stable_width_and_effort():
    good = [{'opening_mm': 71.4, 'effort_nm': -.103, 'enabled': True} for _ in range(12)]
    good[-1]['opening_mm'] = 71.2
    assert engine.stable_contact(good, 70.5)
    assert not engine.stable_contact(good[:5], 70.5)
    assert not engine.stable_contact([{**x, 'effort_nm': 0} for x in good], 70.5)
    assert not engine.stable_contact([{**x, 'enabled': False} for x in good], 70.5)
    assert not engine.stable_contact(good, 71.4)


def test_saved_scene_reidentification_and_new_plan():
    f = reference()
    e = engine.Engine(None, threading.Event(), lambda _: None)
    seed = e.seed(f, f['joint_deg'], None)
    geometry = observe(f, f['joint_deg'], seed)
    expected = json.loads((ROOT / 'assets/grasp/reference_geometry.json').read_text())
    assert np.linalg.norm(np.array(geometry['top_center_m']) - expected['top_center_m']) < .001
    assert geometry['depth_consensus_fraction'] > .85
    path, report = proposal(f['joint_deg'], geometry)
    assert report['remaining_mm'] > 50
    assert np.max(abs(np.diff(path, axis=0))) <= .2
    assert report['camera_clearance_mm'] > 3


def test_recorded_lift_requires_background_and_measured_motion():
    p = ROOT / 'results/grasp_paper_20260911'
    result = json.loads((p / 'lift_test.json').read_text())
    recorded = json.loads((p / 'grasp_result.json').read_text())
    assert engine.lift_passes(result['camera_relative_can'], result['background_flow'], recorded['model_tcp_displacement_mm'])
    assert not engine.lift_passes(result['camera_relative_can'], {'points': 91, 'median_flow_px': .2}, [0, 0, 5])
    assert not engine.lift_passes(result['camera_relative_can'], result['background_flow'], [0, 0, 0])
    assert not engine.lift_passes(result['camera_relative_can'], result['background_flow'], [5, 0, 5])


def test_near_view_switch_uses_visible_surface_and_checks_lid(tmp_path):
    p = ROOT / 'results/grasp_paper_20260911/servo'
    e = engine.Engine(None, threading.Event(), lambda _: None)
    e.run = tmp_path
    with np.load(p / 'before_035.npz') as z:
        before = {k: z[k].copy() for k in z.files}
    with np.load(p / 'after_035.npz') as z:
        after = {k: z[k].copy() for k in z.files}
    geometry = json.loads((p / 'proposal_035.json').read_text())['geometry']
    assert e.body_is_cropped(geometry, after['joint_deg'])
    newer = e.update_geometry(after, after['joint_deg'], geometry, before)
    assert newer['pose_source'] == 'anchored_rgbd_features'
    assert newer['tracking_report']['centered_median_mm'] < 1


def test_near_view_replay_reaches_final_pose_with_new_profile(tmp_path):
    p = ROOT / 'results/grasp_paper_20260911/servo'
    e = engine.Engine(None, threading.Event(), lambda _: None)
    e.run = tmp_path
    geometry = json.loads((p / 'proposal_035.json').read_text())['geometry']
    geometry['minimum_depth_m'] = engine.PROFILE['minimum_depth_m']
    with np.load(p / 'before_035.npz') as z:
        before = {k: z[k].copy() for k in z.files}
    before['minimum_depth_m'] = engine.PROFILE['minimum_depth_m']
    for index in range(35, 52):
        with np.load(p / f'after_{index:03d}.npz') as z:
            after = {k: z[k].copy() for k in z.files}
        after['minimum_depth_m'] = engine.PROFILE['minimum_depth_m']
        geometry = e.update_geometry(after, after['joint_deg'], geometry, before)
        geometry = e.anchor(f'anchor_{index:03d}', after, geometry)
        assert geometry['tracking_report']['matched_points'] >= 12
        assert geometry['tracking_report']['centered_median_mm'] < 1
        before = after


def test_stop_discards_a_previously_queued_grasp(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / 'ui'))
    import grasp_desktop as desktop
    monkeypatch.setattr(desktop, 'RUNTIME', tmp_path)
    app = desktop.Desktop.__new__(desktop.Desktop)
    app.stop_event = threading.Event()
    app.instance = 'test'; app.busy = False; app.closing = False; app.offline = False
    app.engine = SimpleNamespace(observation={'used': False})
    app.write_log = lambda _: None
    calls = []
    app.start_job = lambda r: calls.append(r)
    write_json(tmp_path / 'requests/queued.json', {'id': 'queued', 'time': time.time(),
               'action': 'grasp', 'instance': 'test', 'observation_id': 'observation'})
    app.stop()
    app.poll_mailbox()
    assert not calls
    assert app.engine.observation['used']
    assert '停止前' in json.loads((tmp_path / 'responses/queued.json').read_text())['error']


def test_stale_or_used_observation_never_connects_hardware():
    e = engine.Engine(None, threading.Event(), lambda _: None,
                      robot_factory=lambda: pytest.fail('Must not open CAN'))
    for ob in [None, {'id': 'x', 'time': 1, 'used': False}, {'id': 'x', 'time': time.time(), 'used': True}]:
        e.observation = ob
        with pytest.raises(RuntimeError):
            e.grasp('x')


def test_stop_prevents_motion_and_keeps_axes_enabled():
    calls = []
    fake = SimpleNamespace(MotionCtrl_2=lambda *a: calls.append(('mode', a)),
                           JointCtrl=lambda *a: calls.append(('joint', a)))
    stop = threading.Event(); stop.set()
    e = engine.Engine(None, stop, lambda _: None)
    e.robot = fake
    with pytest.raises(RuntimeError, match='已停止'):
        e.move(np.array([[2, 55, -34, 0, -21, -3], [2.1, 55, -34, 0, -21, -3]]))
    assert calls == []


def test_passive_connection_requests_no_init_or_motion(monkeypatch):
    calls = []
    robot = SimpleNamespace(ConnectPort=lambda **kw: calls.append(('connect', kw)),
                            DisconnectPort=lambda: calls.append(('disconnect', {})))
    e = engine.Engine(None, threading.Event(), lambda _: None, robot_factory=lambda: robot)
    monkeypatch.setattr(e, 'wait', lambda _: None)
    with e.connection():
        pass
    assert calls == [('connect', {'piper_init': False}), ('disconnect', {})]


def test_verified_calibration_is_unchanged():
    engine.check_calibration()


def test_capture_waits_for_fresh_frames_without_counting_duplicates(monkeypatch):
    timestamps = iter([1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5])
    def frame():
        t = next(timestamps)
        return {'timestamp_s': np.array(t), 'depth': np.full((2, 2), t, dtype=float), 'color': np.zeros((2,2,3), np.uint8)}
    e = engine.Engine(SimpleNamespace(frame=frame), threading.Event(), lambda _: None)
    e.timing=__import__('grasp_timing').policy('verified')
    monkeypatch.setattr(e, 'state', lambda: {'joints_mdeg': [0]*6})
    monkeypatch.setattr(e, 'wait', lambda _: None)
    monkeypatch.setattr(engine, 'stationary_image_check', lambda *_: {'median_px': 0, 'p90_px': 0})
    f, q = e.capture()
    assert float(f['timestamp_s']) == 5
    assert np.all(f['depth'] == 3)  # Five unique frames, not repeated copies.


def test_preparation_corridor_does_not_widen_grasp_profile():
    from grasp_prepare import corridor_check, TARGET
    start = np.array([0, 16.686, 0, 2.018, -34.34, -3.249])
    corridor_check(start, start)
    corridor_check((start + TARGET) / 2, start)
    with pytest.raises(RuntimeError):
        corridor_check((start + TARGET) / 2 + [5, 0, 0, 0, 0, 0], start)
    with pytest.raises(RuntimeError):
        engine.check_profile(start)
    engine.check_profile(TARGET)


def test_measured_j6_noise_is_distinguished_from_drift():
    data = json.loads((ROOT / 'results/desktop_grasp/setup_20260911/stability.json').read_text())
    a = np.array([s['joint_mdeg'] for s in data['samples']])
    assert engine.joint_window_stable(a)
    assert engine.joint_window_stable(a, np.median(a, axis=0))
    other_joint = a.copy(); other_joint[-1, 1] += 150
    assert not engine.joint_window_stable(other_joint)
    drifting = np.tile(a[0], (60, 1)); drifting[30:, 5] += 150
    assert not engine.joint_window_stable(drifting)
    assert not engine.joint_window_stable(a, np.median(a, axis=0) + 500)


def test_measured_stationary_wrist_noise_keeps_raw_limits():
    p = ROOT / 'results/desktop_grasp/prepare_20260911_210538_33d37e/capture_unstable.json'
    a = np.array(json.loads(p.read_text())['samples_mdeg'])
    assert engine.joint_window_stable(a)
    bad = a.copy(); bad[-1, 3] = int(bad[:, 3].min()) + 151
    assert not engine.joint_window_stable(bad)


def test_capture_image_check_rejects_camera_movement():
    f = reference()['color']
    assert engine.stationary_image_check(f, f)['median_px'] < .01
    shifted = __import__('cv2').warpAffine(f, np.float32([[1,0,4],[0,1,0]]), (848,530))
    with pytest.raises(RuntimeError, match='图像发生移动'):
        engine.stationary_image_check(f, shifted)


def test_capture_waits_in_place_for_settling_but_propagates_faults(monkeypatch):
    e = engine.Engine(None, threading.Event(), lambda _: None)
    responses = iter([RuntimeError('采图时机械臂未保持静止'), ('accepted', 'pose')])
    def capture():
        value = next(responses)
        if isinstance(value, Exception): raise value
        return value
    monkeypatch.setattr(e, '_capture_once', capture)
    monkeypatch.setattr(e, 'wait', lambda _: None)
    assert e.capture() == ('accepted', 'pose')
    monkeypatch.setattr(e, '_capture_once', lambda: (_ for _ in ()).throw(RuntimeError('驱动故障')))
    with pytest.raises(RuntimeError, match='驱动故障'):
        e.capture()
