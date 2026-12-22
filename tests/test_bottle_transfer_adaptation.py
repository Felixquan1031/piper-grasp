"""Reproduce the 173542 low-transfer failure without any device connection."""
import contextlib
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick as pick
import bottle_resume_release as transfer
from eye_in_hand_toolkit.jog_control import LIMITS_MDEG

START=np.array([28.66778708134219,93.57408519771451,-59.07517650777284,
                .22783484309986518,-54.766039577623914,.6328202322439233])
ATTACHED=np.array([
    [-.31908357528159687,-.13816420740011856,-.937601367201974,.08907212988418772],
    [-.4845182089786039,.8740362506085595,.036093459106844354,-.0007288786151502576],
    [.8145107593848464,.4658017651486826,-.34583368608435466,.16485420017801378],
    [0,0,0,1]])


def legacy_preparation_config():
    config=pick.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    config['bottle_transfer'].pop('minimum_prepare_j2_deg',None)
    config['bottle_transfer']['prepare_j2_candidates_deg']=[80,78,76,74,72,70]
    return config


def test_fixed_80_degree_wrist_turn_reproduces_table_penetration():
    path=ROOT/'results/user_samples/20260922_173542_bottle/geometry.json'
    if not path.exists():pytest.skip('recorded geometry not installed')
    geometry=json.loads(path.read_text());config=pick.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    # This historical low_v2 regression must not depend on today's user-edited
    # fixed release waypoint (which may be on the other side of J1).
    release=np.array([-148.069,149.,-134.824,-1.961,29.111,13.121])
    nodes=transfer.transfer_nodes(START,release,config)
    with pytest.raises(transfer.TransferPlanningFailure) as caught:
        transfer.check_route_envelope(START,nodes,geometry,ATTACHED,config,.020,lambda:None)
    assert caught.value.transfer_report['waypoint']=='prepare_wrist'
    assert caught.value.transfer_report['minimum_support_clearance_mm']==pytest.approx(-12.8527,abs=.01)


def test_search_is_bounded_preserves_config_and_fully_checks_selected_route(monkeypatch):
    config=legacy_preparation_config();original=copy.deepcopy(config);attempts=[]
    monkeypatch.setattr(transfer,'transfer_nodes',lambda *a:[])
    def envelope(*args):
        value=args[4]['bottle_transfer']['prepare_j2_deg'];attempts.append(('envelope',value))
        if value>74:raise transfer.TransferPlanningFailure('insufficient clearance',{'waypoint':'prepare_wrist'})
    def full(*args):
        value=args[4]['bottle_transfer']['prepare_j2_deg'];attempts.append(('mesh_and_home',value))
        if value==74:raise RuntimeError('simulated camera collision')
        return {'all_paths_checked':True}
    monkeypatch.setattr(transfer,'check_route_envelope',envelope)
    monkeypatch.setattr(transfer,'_plan_transfer_variant',full)
    result=transfer.plan_transfer(START,transfer.calibrated_release(),{},ATTACHED,config)
    assert result['preparation_search']['selected_j2_deg']==72
    assert not result['preparation_search']['high_route_fallback']
    assert [row[1] for row in attempts if row[0]=='mesh_and_home']==[74,72]
    assert config==original


def test_all_candidates_reject_without_high_route_fallback(monkeypatch):
    config=legacy_preparation_config()
    monkeypatch.setattr(transfer,'transfer_nodes',lambda *a:[])
    def reject(*args):raise transfer.TransferPlanningFailure('too low',{'waypoint':'prepare_wrist'})
    monkeypatch.setattr(transfer,'check_route_envelope',reject)
    monkeypatch.setattr(transfer,'_plan_transfer_variant',lambda *a:pytest.fail('unsafe route reached full planner'))
    with pytest.raises(transfer.TransferPlanningFailure) as caught:
        transfer.plan_transfer(START,transfer.calibrated_release(),{},ATTACHED,config)
    report=caught.value.transfer_report
    assert [row['prepare_j2_deg'] for row in report['attempts']]==[80,78,76,74,72,70]
    assert report['high_route_fallback'] is False


@pytest.mark.parametrize('kind',['stop','foreign_budget'])
def test_cancellation_and_caller_budget_are_never_swallowed(monkeypatch,kind):
    class ForeignBudgetFailure(RuntimeError):planning_report={'status':'timeout'}
    error=transfer.common.StopRequested('stop') if kind=='stop' else ForeignBudgetFailure('timeout')
    calls=[]
    monkeypatch.setattr(transfer,'transfer_nodes',lambda *a:[])
    def stop(*args):calls.append(1);raise error
    monkeypatch.setattr(transfer,'check_route_envelope',stop)
    with pytest.raises(type(error)):
        transfer.plan_transfer(START,transfer.calibrated_release(),{},ATTACHED,pick.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json"))
    assert len(calls)==1


@pytest.mark.parametrize('values',[[80,86],[80,68],[80,80],[78,76],[80,float('nan')]])
def test_preparation_search_rejects_invalid_ranges(values):
    config=legacy_preparation_config();config['bottle_transfer']['prepare_j2_candidates_deg']=values
    with pytest.raises(ValueError):transfer.preparation_candidates(config)


def test_legacy_effective_config_gets_same_safe_default_search():
    config=legacy_preparation_config()
    del config['bottle_transfer']['prepare_j2_candidates_deg']
    del config['bottle_transfer']['preparation_support_clearance_m']
    values,margin=transfer.preparation_candidates(config)
    assert values.tolist()==[80,78,76,74,72,70] and margin==.020


def test_retry_at_observation_sends_no_home_or_repeat_observation_motion(tmp_path,monkeypatch):
    config=pick.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json");q=np.asarray(config['observe_joint_deg'])
    route=pick.plan_configured_observation(q,config)
    assert route['already_at_observation'] and not route['motion_commanded']
    class Arm:
        @contextlib.contextmanager
        def connection(self):yield
        def state(self):return {'joints_mdeg':np.rint(q*1000).astype(int).tolist()}
        def go(self,*a,**kw):pytest.fail('retry must not move')
    monkeypatch.setattr(transfer.common,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(transfer.common,'check_calibration',lambda:None)
    monkeypatch.setattr(transfer.common,'context',lambda name:(None,tmp_path))
    monkeypatch.setattr(transfer.bottle,'Controller',lambda *a:Arm())
    # The production observation pose is allowed to change independently of
    # this historical fixture; test the current configured pose for the
    # no-repeat observation guard.
    q=np.asarray(pick.load_config(pick.CONFIG)['observe_joint_deg'])
    assert transfer.home_only(SimpleNamespace(config=pick.CONFIG,execute=True,speed=5))==0
    result=json.loads((tmp_path/'result.json').read_text())
    assert not result['motion_commanded'] and result['status']=='already_at_configured_observation'
    with pytest.raises(RuntimeError,match='零位启动'):
        pick.plan_configured_observation(q+[2,0,0,0,0,0],config)


def test_failed_scene_now_passes_full_grasp_approach_transfer_release_and_home():
    source=ROOT/'results/user_samples/20260922_173542_bottle'
    config_path=ROOT/'results/pick_and_place/20260922_173541_table_basket_bottle/effective_task_config.json'
    if not (source/'observed.npz').exists() or not config_path.exists():
        pytest.skip('recorded failure scene not installed')
    config=pick.load_config(config_path);geometry=json.loads((source/'geometry.json').read_text())
    with np.load(source/'observed.npz') as data:frame={key:data[key] for key in data.files}
    plan=pick.plan_pick(frame['joint_deg'],geometry,config,reference=frame,timeout_s=120)
    approach=pick.plan_approach_waypoints(frame['joint_deg'],plan['pregrasp_deg'],
                                      plan['grasp_deg'],geometry,config)
    route=plan['placement']['transfer_route']
    assert approach['waypoints'] and .070<=plan['grasp_location']['height_m']<=.100
    assert plan['camera_clearance_m']>=.0075
    assert route['preparation_search']['selected_j2_deg'] in {80,78,76,74,72,70}
    assert route['minimum_support_clearance_m']>.024
    assert .40<route['maximum_bottle_top_z_m']<config['bottle_transfer']['maximum_bottle_top_z_m']
    assert route['automatic_home'] and route['automatic_retreat']
    assert route['home_plan']['waypoints'][-1]['joint_deg']==pytest.approx([0]*6)


def test_111207_near_j5_limit_trace_uses_nominal_boundary_without_extra_margin():
    source=ROOT/'results/user_samples/20260923_111207_bottle'
    if not (source/'observed.npz').exists():
        pytest.skip('recorded J5 boundary scene not installed')
    geometry,old_plan,frame,error=pick.load_approach_resume_evidence(source)
    config=pick.resume_placement_config(pick.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json"),old_plan)
    # Replay the historical grasp profile, not the new 32-mm maximum-opening
    # grasp. The saved stopped pose belongs to the old 12-mm grasp geometry.
    config.update(grasp_standoff_m=.012,align_grasp_to_bottle_axis=False,
                  minimum_pad_insertion_m=0.,pregrasp_distance_m=.060)
    plan=pick.plan_pick(frame['joint_deg'],geometry,config,reference=frame,timeout_s=120)
    stopped=np.array([32.615,87.708,-38.441,0.,-69.439,.521])
    approach=pick.plan_approach_waypoints(stopped,plan['pregrasp_deg'],
                                          plan['grasp_deg'],geometry,config)
    poses=np.asarray([plan['pregrasp_deg'],plan['grasp_deg']])
    j5_lower_margin=np.min(poses[:,4]-np.asarray(LIMITS_MDEG,float)[4,0]/1000)
    route=plan['placement']['transfer_route']
    assert approach['waypoints']
    assert approach['profile']=='direct'
    assert [row['name'] for row in approach['waypoints']]==[
        'wrist_orientation','pregrasp','grasp']
    assert error['error'].startswith('关节 5')
    assert 'approach_joint_limit_margin_deg' not in plan
    assert j5_lower_margin>0.
    assert approach['minimum_finger_table_clearance_m']>.050
    assert approach['waypoints'][0]['joint_deg'][4]==pytest.approx(-70.0)
    assert plan['camera_clearance_m']>=.0075
    assert route['minimum_support_clearance_m']>.010
    assert route['automatic_home'] and route['automatic_retreat']


def test_approach_resume_requires_old_pregrasp_open_jaws_and_live_bottle(monkeypatch):
    anchor=np.array([30.,80.,-40.,0.,-60.,0.])
    old_plan={'pregrasp_deg':anchor.tolist()}
    frame={'depth':np.zeros((10,10))}
    monkeypatch.setattr(pick,'upper_object_mask',
                        lambda current,q,g:current.update(can_mask=np.ones((10,10),np.uint8)))
    gripper={'enabled':True,'opening_mm':84.4,'effort_nm':.03}
    result=pick.verify_approach_resume_state(frame,anchor+.1,gripper,{},old_plan)
    assert result['live_upper_bottle_depth_pixels']==100
    with pytest.raises(RuntimeError,match='0.5°'):
        pick.verify_approach_resume_state(frame,anchor+[0,0,0,0,.6,0],gripper,{},old_plan)
    with pytest.raises(RuntimeError,match='无负载张开'):
        pick.verify_approach_resume_state(frame,anchor,{**gripper,'effort_nm':.3},{},old_plan)
