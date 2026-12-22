"""User-run samples: exercise dry-run and motion constraints without hardware."""
import contextlib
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
import go_zero
import bottle_pick


def test_segment_respects_nominal_limits_and_spacing():
    path=common.segment([0,0,0,0,-10,0],[30,0,0,0,-10,0])
    assert np.max(abs(np.diff(path,axis=0)))<=.5+1e-12
    for bad in ([151,0,0,0,0,0],[0,-1,0,0,0,0],[float('nan')]*6):
        with pytest.raises(ValueError):common.segment([0]*6,bad)


def test_corridor_rejects_uncommanded_axis_motion():
    a=np.zeros(6);b=np.array([30.,0,0,0,0,0])
    common.corridor(np.array([15.,0,0,0,0,0]),a,b)
    with pytest.raises(RuntimeError):common.corridor(np.array([15.,2,0,0,0,0]),a,b)


def test_bad_gripper_or_lift_configuration_is_rejected(tmp_path):
    original=json.loads(bottle_pick.CONFIG.read_text())
    for key,value in [('actual_max_opening_m',.10),('close_effort_mNm',500),('lift_m',.1),('opening_margin_m',0)]:
        p=tmp_path/'config.json';p.write_text(json.dumps({**original,key:value}))
        with pytest.raises(ValueError):bottle_pick.load_config(p)


@pytest.mark.parametrize('args,expected_speed,executes,via_waypoint,closes',[
    ([],18,False,True,False), (['--execute'],18,True,True,False),
    (['--execute','--speed','5'],5,True,True,False),
    (['--execute','--direct'],18,True,False,False),
    (['--execute','--direct','--close-gripper-after-zero'],18,True,False,True),
])
def test_zero_speed_and_explicit_execution(monkeypatch,tmp_path,args,expected_speed,executes,via_waypoint,closes):
    calls=[]
    class Fake:
        def __init__(self,camera,stop,run,speed,**kw):
            assert speed==expected_speed
        @contextlib.contextmanager
        def connection(self):yield
        def state(self):return {'joints_mdeg':[0,0,0,0,-10000,0]}
        def cancel_check(self):pass
        def home(self,gripper,via_waypoint=True,gripper_after_zero=False):
            calls.append('motion_and_gripper')
            assert via_waypoint is expected_via_waypoint
            assert gripper_after_zero is closes
            assert gripper['zero_definition']==('full_close' if closes else 'full_open')
            assert gripper['target_feedback_mm']==(-.6 if closes else 85.4)
            return gripper
    expected_via_waypoint=via_waypoint
    monkeypatch.setattr(go_zero,'HomingController',Fake)
    monkeypatch.setattr(go_zero,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(go_zero,'check_calibration',lambda:None)
    monkeypatch.setattr(go_zero,'context',lambda _: (threading.Event(),tmp_path))
    monkeypatch.setattr(go_zero,'check_home_path',lambda *a,**kw:None)
    monkeypatch.setattr(sys,'argv',['go_zero.py',*args])
    go_zero.main()
    assert calls==(['motion_and_gripper'] if executes else [])
    plan=json.loads((tmp_path/'plan.json').read_text())
    assert plan['speed_profile']['speed_percent']==expected_speed
    assert plan['speed_profile']['joint_speed_scale_from_5_percent']==expected_speed/5
    assert plan['mode']==('waypoint_then_zero' if via_waypoint else 'direct_zero')


def test_home_speed_matches_recorded_j1_cruise_not_average_with_stops():
    rows=[json.loads(row) for row in (ROOT/go_zero.REFERENCE_RUN/'feedback.jsonl').read_text().splitlines()]
    moving=[row for row in rows if 5<=row['joint_deg'][0]<=25]
    measured=np.polyfit([row['elapsed_s'] for row in moving],[row['joint_deg'][0] for row in moving],1)[0]
    assert measured==pytest.approx(go_zero.REFERENCE_J1_DEG_S)
    plan=go_zero.speed_plan(go_zero.HOMING_PERCENT)
    assert plan['speed_percent']==18
    assert plan['joint_speed_scale_from_previous']==1
    assert plan['requested_j1_deg_s']==30
    assert plan['estimated_j1_cruise_deg_s']==pytest.approx(30.6530983228)
    assert abs(measured*18/5-30)<abs(measured*17/5-30)


def test_yaml_task_speed_range_is_available_for_homing(tmp_path):
    args=(common.NoCamera(),threading.Event(),tmp_path)
    assert common.Controller(*args).speed==5
    assert go_zero.HomingController(*args).speed==18
    for bad in (11,18,100,2.5,True):
        with pytest.raises(ValueError):common.Controller(*args,speed=bad)
    assert go_zero.HomingController(*args,speed=30).speed==30
    for bad in (0,31,100,float('nan'),True):
        with pytest.raises(ValueError):go_zero.HomingController(*args,speed=bad)
    arm=go_zero.HomingController(*args)
    for target in ([1,0,0,0,0,0],[0]*5,[float('nan')]*6):
        with pytest.raises(ValueError):arm.go(target)


def test_homing_uses_same_higher_percentage_for_every_segment_and_retry(monkeypatch,tmp_path):
    # The first endpoint is ignored once; the identical retry must keep 18%.
    clock=SimpleNamespace(t=0.,q=[4000,2000,-1000,0,0,0])
    monkeypatch.setattr(common.time,'monotonic',lambda:clock.t)
    monkeypatch.setattr(common.time,'time',lambda:100+clock.t)
    arm=go_zero.HomingController(common.NoCamera(),threading.Event(),tmp_path,motion='step')
    calls=[];commands=[]
    def command(*target):
        commands.append(target)
        if len(commands)>1:clock.q=list(target)
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:calls.append(a),JointCtrl=command)
    arm.wait=lambda dt:setattr(clock,'t',clock.t+dt)
    def state(**kw):
        arm.cancel_check();arm.check_pose(np.array(clock.q)/1000)
        return {'joints_mdeg':clock.q,'timestamps':[100+clock.t]*3}
    arm.state=state;arm.event=lambda *a,**kw:None
    arm.go([0]*6)
    assert commands==[(0,0,0,0,0,0)]*2
    assert calls==[(1,1,18,0)]*2
    assert clock.q==[0]*6


def test_homing_stop_prevents_mode_or_joint_command(tmp_path):
    stop=threading.Event();stop.set()
    arm=go_zero.HomingController(common.NoCamera(),stop,tmp_path)
    calls=[]
    arm.robot=SimpleNamespace(MotionCtrl_2=lambda *a:calls.append(a),JointCtrl=lambda *a:calls.append(a))
    arm.state=lambda **kw:{'joints_mdeg':[1000,0,0,0,0,0]}
    with pytest.raises(RuntimeError):arm.go([0]*6)
    assert not calls


def test_stop_prevents_first_joint_command(tmp_path):
    stop=threading.Event();stop.set();controller=common.Controller(common.NoCamera(),stop,tmp_path)
    calls=[];controller.robot=SimpleNamespace(MotionCtrl_2=lambda *a:calls.append(a),JointCtrl=lambda *a:calls.append(a))
    controller.state=lambda **kw:{'joints_mdeg':[0]*6}
    with pytest.raises(RuntimeError):controller.go(np.array([1.,0,0,0,0,0]))
    assert calls==[]


def test_bottle_default_preview_does_not_move_or_open(monkeypatch,tmp_path):
    calls=[];frame={'joint_deg':np.zeros(6),'color':np.zeros((530,848,3),np.uint8)}
    class Camera:
        def __init__(self):self.quit=threading.Event();self.thread=None
        def start(self):pass
        def health(self):pass
    class Fake:
        def __init__(self,*a,**kw):pass
        @contextlib.contextmanager
        def connection(self):yield
        def cancel_check(self):pass
        def capture(self):return frame,np.zeros(6)
        def open_empty(self,*a):calls.append('gripper')
        def go(self,*a):calls.append('motion')
    monkeypatch.setattr(bottle_pick,'Controller',Fake)
    monkeypatch.setattr(bottle_pick,'CameraSource',Camera)
    monkeypatch.setattr(bottle_pick,'VisionClient',lambda:SimpleNamespace(close=lambda:None))
    monkeypatch.setattr(bottle_pick,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(bottle_pick,'check_calibration',lambda:None)
    monkeypatch.setattr(bottle_pick,'context',lambda _: (threading.Event(),tmp_path))
    monkeypatch.setattr(bottle_pick,'save_frame',lambda *a:None)
    monkeypatch.setattr(bottle_pick,'recognize',lambda *a,**kw:{})
    monkeypatch.setattr(bottle_pick,'plan_pick',lambda *a,**kw:{
        'experimental':True,'pregrasp_deg':[0.]*6,'grasp_deg':[0.]*6})
    monkeypatch.setattr(bottle_pick,'plan_approach_waypoints',lambda *a,**kw:{'waypoints':[]})
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--auto-observe','--no-view'])
    bottle_pick.main();assert calls==[] and (tmp_path/'plan.json').exists()


def test_bottle_direct_execute_requires_parameterized_placement(monkeypatch):
    """A missing placement must fail before any camera or CAN startup."""
    config = bottle_pick.load_config(bottle_pick.CONFIG)
    config.pop('placement', None)
    monkeypatch.setattr(bottle_pick, 'load_config', lambda _: config)
    def hardware_forbidden(*args, **kwargs):
        pytest.fail('missing placement must be rejected before hardware startup')
    for name in ('CameraSource', 'VisionClient', 'Controller'):
        monkeypatch.setattr(bottle_pick, name, hardware_forbidden)
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--execute','--no-view'])
    with pytest.raises(RuntimeError,match=r'不能隐式把 J1 再加 150°.*pick-and-place'):
        bottle_pick.main()
