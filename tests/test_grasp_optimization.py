"""Offline regression tests. No camera pipeline or CAN connection is opened."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import grasp_engine as engine
from bottle_perception import fit_bottle,measure_scene,BottleDetector
from bottle_planning import save_location,load_location,place_flange
from grasp_camera import ReplayCamera
from grasp_ipc import validate_request
from plan_bottle_approach import Scene,load_robot_assets
import guarded_can_approach as guard


def replay():
    with np.load(ROOT/'assets/grasp/reference.npz') as z:return {k:z[k].copy() for k in z.files}


def capture_fixture(monkeypatch,position=lambda t:0,frame_period=.1):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(engine.time,'time',lambda:100+clock.t)
    monkeypatch.setattr(engine.time,'monotonic',lambda:clock.t)
    frame=replay()
    def camera():
        return {**frame,'timestamp_s':np.array(100+np.floor(clock.t/frame_period)*frame_period)}
    e=engine.Engine(SimpleNamespace(frame=camera),threading.Event(),lambda _:None)
    e.state=lambda:{'joints_mdeg':[position(clock.t),0,0,0,0,0]}
    e.wait=lambda dt:setattr(clock,'t',clock.t+dt)
    return e,clock


@pytest.mark.parametrize('frame_period',[.1,1/30,1/60])
def test_adaptive_capture_finishes_early_with_five_unique_frames(monkeypatch,frame_period):
    e,clock=capture_fixture(monkeypatch,frame_period=frame_period)
    f,q=e.capture()
    assert .75<=float(f['capture_elapsed_s'])<1.1
    assert np.all(q==0)


def test_adaptive_capture_never_accepts_moving_feedback(monkeypatch):
    e,clock=capture_fixture(monkeypatch,lambda t:1000*min(t,1.))
    f,q=e.capture()
    assert clock.t>=1.65
    assert q[0]==1.


def test_adaptive_capture_falls_back_for_slow_distinct_frames(monkeypatch):
    e,clock=capture_fixture(monkeypatch,frame_period=.25)
    f,q=e.capture()
    assert clock.t>=3.
    assert float(f['capture_elapsed_s'])<4.


def test_adaptive_capture_cannot_ignore_visual_motion(monkeypatch):
    e,clock=capture_fixture(monkeypatch)
    def motion(*_):raise RuntimeError('采图期间图像发生移动')
    monkeypatch.setattr(engine,'stationary_image_check',motion)
    with pytest.raises(RuntimeError,match='未保持静止'):e._capture_once()


def test_cached_robot_assets_preserve_collision_results_and_scene_isolation():
    load_robot_assets.cache_clear()
    q=replay()['joint_deg']
    a=Scene(guard.CAL,[.435,.02,.025]);first=a.check(q)
    b=Scene(guard.CAL,[.435,.02,.08]);b.check(q)
    c=Scene(guard.CAL,[.435,.02,.025]);assert c.check(q)==first==a.check(q)
    assert load_robot_assets.cache_info().hits>=2


@pytest.mark.parametrize('radius,height',[(.018,.13),(.025,.16),(.030,.22),(.04,.27)])
def test_unknown_bottle_radius_not_a_fixed_can_constant(radius,height):
    rng=np.random.default_rng(8);theta=rng.uniform(.25,np.pi-.25,1500);z=rng.uniform(.02,height,1500)
    p=np.c_[.43+radius*np.cos(theta),.02+radius*np.sin(theta),z+.015]+rng.normal(0,.00025,(1500,3))
    g=fit_bottle(p,{'normal':[0,0,1],'offset':-.015})
    assert abs(g['radius_m']-radius)<.001
    assert g['fits_gripper']==(2*g['radius_m']+.020<=.070)


def test_geometry_requires_nonempty_reliable_depth():
    f=replay();f['depth']=np.zeros_like(f['depth'])
    with pytest.raises(RuntimeError):measure_scene(f,guard.camera(f['joint_deg']))


def test_rgbd_replay_measures_new_radius_and_refuses_inconsistent_view():
    f=replay();r=measure_scene(f,guard.camera(f['joint_deg']))
    assert len(r['objects'])==1
    assert abs(r['objects'][0]['radius_m']-.024708)<.001
    with np.load(ROOT/'results/desktop_grasp/20260911_211914_4b4d139e/observed.npz') as z:other={k:z[k].copy() for k in z.files}
    bad=measure_scene(other,guard.camera(other['joint_deg']))
    assert not bad['objects']
    assert any('轮廓' in x['reason'] for x in bad['rejected'])


def test_place_transform_preserves_object_attachment_across_different_heights():
    for h in [.10,.22,.30]:
        flange=np.eye(4);flange[:3,:3]=Rotation.from_euler('xyz',[.3,.7,-.2]).as_matrix();flange[:3,3]=[.4,.02,h]
        obj=np.eye(4);obj[:3,3]=[.43,.02,.015]
        location={'position_m':[.42,.10,.015],'normal':[0,0,1]}
        target,attachment=place_flange(flange,obj,location)
        restored=target@attachment
        assert np.allclose(restored[:3,3],location['position_m'])
        assert np.allclose(restored[:3,2],[0,0,1])


def test_saved_place_invalidates_changed_calibration_and_bad_values(tmp_path):
    p=tmp_path/'places.json'
    save_location('放置点1',[.43,.12,.015],[0,0,1],p)
    assert load_location('放置点1',p)['transport_validated'] is False
    with pytest.raises(ValueError):save_location('bad',[np.nan,0,0],[0,0,1],p)
    data=json.loads(p.read_text());data['locations']['放置点1']['calibration_sha256']='old';p.write_text(json.dumps(data))
    with pytest.raises(RuntimeError,match='标定'):load_location('放置点1',p)


def test_replay_source_is_explicitly_offline_and_never_refreshes_timestamp():
    c=ReplayCamera(ROOT/'assets/grasp/reference.npz');c.start()
    assert c.thread is None and '离线' in c.source
    assert float(c.frame()['timestamp_s'])==float(replay()['timestamp_s'])


def test_new_requests_cannot_smuggle_speed_or_unspecified_place():
    base={'instance':'x','time':100.,'action':'bottles'}
    validate_request(base,'x',False,101)
    with pytest.raises(ValueError):validate_request({**base,'timing':'unsafe'},'x',False,101)
    with pytest.raises(ValueError):validate_request({**base,'action':'save_place'},'x',False,101)


def test_installed_detector_inference_runs_without_gpu_or_download():
    detections=BottleDetector().detect(replay()['color'])
    assert isinstance(detections,list)
