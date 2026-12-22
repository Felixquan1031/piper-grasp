"""Bounded planning, diagnostics and cancellation without device access."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick


def staged_config():
    """Keep legacy route unit tests explicit after the production default switched to sync."""
    return {**pick.load_config(pick.CONFIG), 'bottle_motion_profile': 'staged',
            'bottle_camera_clearance_check_enabled':True}


def planning_fixture(monkeypatch,case='slow'):
    clock=SimpleNamespace(t=0.,ik_calls=0,collision_calls=0)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    candidates=[{'T_base_flange':np.eye(4),'pitch_deg':v,'yaw_deg':0.} for v in (55,45,35)]
    monkeypatch.setattr(pick,'grasp_candidates',lambda *a,**kw:candidates)
    def ik(target,start,cal):
        clock.ik_calls+=1;clock.t+=3.
        if case=='reject':raise RuntimeError('IK 未收敛')
        return np.array([0.,30.,-60.,0.,-50.,0.])
    def collision(*a,cancel,**kw):
        clock.collision_calls+=1;cancel();clock.t+=.5
        if case=='stop':raise pick.StopRequested('test planning stop')
        cancel()
    monkeypatch.setattr(pick,'solve_ik',ik)
    monkeypatch.setattr(pick,'robot_collision',collision)
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *a:[])
    monkeypatch.setattr(pick,'object_transform',lambda *a:np.eye(4))
    monkeypatch.setattr(pick,'rank_middle_candidates',lambda rows,*a:(rows,{'status':'disabled'}))
    monkeypatch.setattr(pick,'plan_approach_waypoints',lambda *a:{'waypoints':[{'name':'grasp','joint_deg':[0.,30.,-60.,0.,-50.,0.]}]})
    monkeypatch.setattr(pick,'plan_guarded_lift',lambda *a:{'lift_deg':[0.,30.,-60.,0.,-50.,0.],
                                                           'T_flange_object':np.eye(4).tolist()})
    config={**pick.load_config(pick.CONFIG),'placement':None,'place_j1_delta_deg':100.,
            'preferred_grasp_pitch_deg':55.,'grasp_standoff_m':.008,
            'bottle_camera_clearance_check_enabled':True}
    config['bottle_transfer']={**config['bottle_transfer'],'profile':'legacy'}
    return clock,{'grip_center_m':[.4,0,.1],'radius_m':.025},config


def test_default_budget_allows_a_valid_plan_taking_more_than_eight_seconds(monkeypatch):
    clock,g,c=planning_fixture(monkeypatch);progress=[]
    plan=pick.plan_pick(np.zeros(6),g,c,progress=progress.append)
    assert 8<plan['planning_seconds']<30 and plan['planning_budget_s']==30
    assert plan['candidate_index']==1 and clock.collision_calls==4
    assert not plan['prepare_required']
    assert progress[-1]['status']=='planned'


def test_plan_returns_checked_contact_opening_without_mutating_input_geometry(monkeypatch):
    _,g,c=planning_fixture(monkeypatch)
    prediction={'contact_opening_m':.057,'minimum_sweep_opening_m':.047}
    def closure(q,geometry,*args):
        geometry['grasp_contact_geometry']=prediction
        return []
    monkeypatch.setattr(pick,'check_closure_geometry',closure)
    plan=pick.plan_pick(np.zeros(6),g,c)
    assert plan['grasp_contact_geometry']==prediction
    assert 'grasp_contact_geometry' not in g


@pytest.mark.parametrize('clutter',[False,True])
@pytest.mark.parametrize('stop_at_transition',[False,True])
def test_fixed_point_grasp_plan_stops_after_lift_without_transfer_release_or_home_checks(monkeypatch,clutter,stop_at_transition):
    import bottle_resume_release as release
    clock,g,c=planning_fixture(monkeypatch)
    defaults=pick.load_config(pick.CONFIG)
    c.update(placement=defaults['placement'],bottle_transfer=defaults['bottle_transfer'])
    c['bottle_transfer']['stop_at_observation_transition']=stop_at_transition
    if clutter:g['scene_obstacles']=[{'id':'bottle_1'}]
    for name in ('plan_transfer','plan_home','check_transfer_pose'):
        monkeypatch.setattr(release,name,lambda *a,**kw:pytest.fail('post-lift planner invoked'))
    progress=[]
    plan=pick.plan_pick(np.zeros(6),g,c,progress=progress.append)
    assert clock.collision_calls==3 and clock.ik_calls==3
    assert plan['planning_scope']=='approach_grasp_40mm_lift_only'
    assert plan['placement']['post_lift_path_planned'] is False
    assert 'neighbour_cycle' not in plan['placement']
    assert plan['placement']['transfer_route'] is None
    if stop_at_transition:
        assert plan['placement']['transition_deg']==defaults['observe_joint_deg']
        assert plan['place_deg'] is None and plan['placement']['automatic_release'] is False
    else:
        assert plan['placement']['approach_deg']==defaults['placement']['approach_joint_deg']
        assert plan['place_deg']==defaults['placement']['release_joint_deg']
    assert progress[-1]['phase']=='带瓶提起路径'


def test_timeout_is_not_swallowed_as_a_candidate_rejection(monkeypatch):
    clock,g,c=planning_fixture(monkeypatch)
    with pytest.raises(pick.PlanningFailure) as error:pick.plan_pick(np.zeros(6),g,c,timeout_s=8)
    report=error.value.planning_report
    assert report['status']=='timeout' and report['candidate_index']==1
    assert report['phase']=='接近路径' and report['rejected_candidates']==[]
    assert report['motion_commanded'] is False and report['elapsed_s']>8
    assert clock.ik_calls==3  # No retry of other candidates after the deadline.


def test_stop_inside_candidate_immediately_leaves_planner(monkeypatch):
    clock,g,c=planning_fixture(monkeypatch,'stop')
    with pytest.raises(pick.StopRequested):pick.plan_pick(np.zeros(6),g,c)
    assert clock.collision_calls==1 and clock.ik_calls==2


def test_exhausted_candidates_report_concrete_rejection_reasons(monkeypatch):
    _,g,c=planning_fixture(monkeypatch,'reject')
    with pytest.raises(pick.PlanningFailure) as error:pick.plan_pick(np.zeros(6),g,c)
    report=error.value.planning_report
    assert report['status']=='no_feasible_path' and len(report['rejected_candidates'])==3
    assert all(r['phase']=='逆运动学' and r['reason']=='IK 未收敛' for r in report['rejected_candidates'])


def test_unsafe_executable_approach_rejects_candidate_and_searches_next(monkeypatch):
    _,g,c=planning_fixture(monkeypatch);attempts=[]
    route={'profile':'direct','waypoints':[{'name':'grasp','joint_deg':[0.,30.,-60.,0.,-50.,0.]}]}
    def approach(*a):
        attempts.append(1)
        if len(attempts)==1:raise RuntimeError('pregrasp 异步关节包络碰撞：can:link8')
        return route
    monkeypatch.setattr(pick,'plan_approach_waypoints',approach)
    plan=pick.plan_pick(np.zeros(6),g,c)
    assert len(attempts)==2 and plan['candidate_index']==2
    assert plan['approach_route'] is route
    assert plan['candidate_rejections'][-1]['phase']=='接近路径'


def test_approach_budget_exhaustion_is_not_retried_as_collision(monkeypatch):
    _,g,c=planning_fixture(monkeypatch);attempts=[]
    error=pick.PlanningFailure('budget exhausted',{'status':'timeout'})
    def approach(*a):attempts.append(1);raise error
    monkeypatch.setattr(pick,'plan_approach_waypoints',approach)
    with pytest.raises(pick.PlanningFailure) as caught:pick.plan_pick(np.zeros(6),g,c)
    assert caught.value is error and len(attempts)==1


def search_fixture(monkeypatch,costs,reject_ik=()):
    clock,g,c=planning_fixture(monkeypatch)
    clock.evaluated=[];clock.endpoint_checks=[]
    candidates=[]
    for index in range(len(costs)):
        pose=np.eye(4);pose[0,3]=(index+1)/1000
        candidates.append({'T_base_flange':pose,'pitch_deg':55.,'yaw_deg':0.})
    monkeypatch.setattr(pick,'grasp_candidates',lambda *a,**kw:candidates)
    def ik(target,start,cal):
        clock.ik_calls+=1;clock.t+=.001
        index=round(target[0,3]*1000)
        if target[2,3]<-.06:
            clock.evaluated.append(index)
            if index in reject_ik:raise RuntimeError('IK 未收敛')
        return np.array([costs[index-1],30.,-60.,0.,-50.,0.])
    monkeypatch.setattr(pick,'solve_ik',ik)
    def collision(path,*a,cancel,**kw):
        cancel();clock.collision_calls+=1
        if isinstance(path,list) and len(path)==2:clock.endpoint_checks.append(list(clock.evaluated))
    monkeypatch.setattr(pick,'robot_collision',collision)
    return clock,np.array([0.,30.,-60.,0.,-50.,0.]),g,c


def test_first_complete_candidate_returns_without_solving_four_more_or_global_ik(monkeypatch):
    clock,q,g,c=search_fixture(monkeypatch,[50.]*99+[1.])
    plan=pick.plan_pick(q,g,c)
    assert clock.evaluated==[1]
    assert clock.ik_calls==3  # One pregrasp/grasp pair, then the selected lift.
    assert clock.endpoint_checks==[[1]]
    assert plan['candidate_index']==1 and plan['candidate_count']==100
    search=plan['candidate_search']
    assert search['policy']==search['stop_reason']=='first_fully_feasible'
    assert search['evaluated_candidates']==1 and search['unevaluated_candidates']==99
    assert search['endpoint_check_attempts']==search['endpoint_feasible_candidates']==1
    assert search['stopped_early'] is True and search['full_path_attempts']==1
    assert [e['outcome'] for e in search['evaluations']]==['planned']


def test_later_shorter_candidate_does_not_delay_first_fully_feasible_path(monkeypatch):
    clock,q,g,c=search_fixture(monkeypatch,[50.,1.])
    plan=pick.plan_pick(q,g,c)
    assert clock.evaluated==[1]
    assert plan['candidate_index']==1 and plan['joint_travel_deg']==50.


def test_ik_rejections_are_skipped_until_first_fully_feasible_candidate(monkeypatch):
    clock,q,g,c=search_fixture(monkeypatch,[50.]*10,reject_ik=(1,2,4,5,6,7))
    plan=pick.plan_pick(q,g,c)
    assert clock.evaluated==[1,2,3]
    assert plan['candidate_index']==3
    assert plan['candidate_search']['endpoint_check_attempts']==1
    assert plan['candidate_search']['full_path_attempts']==1
    assert len(plan['candidate_rejections'])==2


def test_endpoint_collision_is_rejected_before_next_ik_or_full_path(monkeypatch):
    clock,q,g,c=search_fixture(monkeypatch,[50.+i for i in range(30)])
    collision=pick.robot_collision
    attempts=[]
    def endpoint(path,*a,**kw):
        if isinstance(path,list) and len(path)==2:
            attempts.append(list(clock.evaluated))
            if len(attempts)==1:raise RuntimeError('camera:can')
        collision(path,*a,**kw)
    monkeypatch.setattr(pick,'robot_collision',endpoint)
    plan=pick.plan_pick(q,g,c)
    assert attempts==[[1],[1,2]]
    assert clock.evaluated==[1,2]
    assert clock.ik_calls==5  # No lift IK or complete path for the first endpoint.
    assert plan['candidate_index']==2
    assert plan['candidate_search']['endpoint_check_attempts']==2
    assert plan['candidate_search']['full_path_attempts']==1
    assert plan['candidate_search']['unevaluated_candidates']==28
    assert plan['candidate_rejections'][-1]['index']==1
    assert plan['candidate_rejections'][-1]['phase']=='端点碰撞'


@pytest.mark.parametrize('failure',['pad_insertion','camera_clearance'])
def test_closure_rejection_precedes_full_path_and_reuses_accepted_geometry(monkeypatch,failure):
    clock,q,g,c=search_fixture(monkeypatch,[50.,40.])
    closures=[];full_checks=[];accepted=[{'camera_can_clearance_m':.009}]
    def closure(*args):
        closures.append(list(clock.evaluated))
        if len(closures)==1:
            if failure=='pad_insertion':raise RuntimeError('瓶轴未进入双指有效夹持区')
            return [{'camera_can_clearance_m':.0074}]
        return accepted
    monkeypatch.setattr(pick,'check_closure_geometry',closure)
    monkeypatch.setattr(pick,'plan_approach_waypoints',lambda *args:full_checks.append(list(clock.evaluated)) or {})
    plan=pick.plan_pick(q,g,c)
    assert clock.evaluated==[1,2] and plan['candidate_index']==2
    assert closures==[[1],[1,2]] and full_checks==[[1,2]]
    assert clock.ik_calls==5
    assert plan['closure_geometry'] is accepted
    assert plan['candidate_rejections'][0]['phase']=='双指夹持位置'
    assert plan['candidate_search']['endpoint_check_attempts']==2
    assert plan['candidate_search']['endpoint_feasible_candidates']==1
    assert plan['candidate_search']['full_path_attempts']==1
    assert plan['candidate_search']['stop_reason']=='first_fully_feasible'
    assert plan['candidate_search']['stopped_early'] is False


def test_failed_full_path_moves_to_next_candidate_without_repeating_ik(monkeypatch):
    clock,q,g,c=search_fixture(monkeypatch,[50.,40.,30.])
    attempts=[]
    def approach(*args):
        attempts.append(list(clock.evaluated))
        if len(attempts)==1:raise RuntimeError('approach path blocked')
        return {'waypoints':[]}
    monkeypatch.setattr(pick,'plan_approach_waypoints',approach)
    plan=pick.plan_pick(q,g,c)
    assert attempts==[[1],[1,2]] and clock.evaluated==[1,2]
    assert clock.ik_calls==6
    assert plan['candidate_search']['endpoint_feasible_candidates']==2
    assert plan['candidate_search']['full_path_attempts']==2
    assert plan['candidate_search']['selected_candidate_index']==2
    assert plan['candidate_rejections'][0]['phase']=='接近路径'


def test_search_keeps_all_candidates_eligible_and_reports_endpoint_failures(monkeypatch):
    clock,q,g,c=search_fixture(monkeypatch,[50.]*130)
    attempts=[]
    def collision(*a,**kw):
        attempts.append(len(clock.evaluated));raise RuntimeError('camera:can')
    monkeypatch.setattr(pick,'robot_collision',collision)
    with pytest.raises(pick.PlanningFailure) as got:pick.plan_pick(q,g,c)
    assert clock.evaluated==list(range(1,131))
    assert len(attempts)==130
    search=got.value.planning_report['candidate_search']
    assert search['endpoint_check_attempts']==130
    assert search['full_path_attempts']==0
    assert search['stop_reason']=='candidates_exhausted'
    assert all(r['reason']=='camera:can' for r in got.value.planning_report['rejected_candidates'])


@pytest.mark.parametrize('error',[pick.StopRequested('operator stop'),
                                  pick.PlanningFailure('budget exhausted',{'status':'timeout'})])
def test_endpoint_closure_stop_or_timeout_is_not_retried_as_rejection(monkeypatch,error):
    clock,q,g,c=search_fixture(monkeypatch,[50.]*10)
    def closure(*args):raise error
    monkeypatch.setattr(pick,'check_closure_geometry',closure)
    with pytest.raises(type(error)) as caught:pick.plan_pick(q,g,c)
    assert caught.value is error
    assert clock.evaluated==[1] and clock.ik_calls==2


def test_staged_approach_propagates_budget_without_trying_other_profiles(monkeypatch):
    monkeypatch.setattr(pick,'Scene',lambda *a,**kw:None)
    calls=[];error=pick.PlanningFailure('budget exhausted',{'status':'timeout'})
    def cancel():calls.append(1);raise error
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.17,'radius_m':.028,'table':{}}
    with pytest.raises(pick.PlanningFailure) as caught:
        start=np.array([0.,30.,-60.,0.,-50.,0.])
        pick.plan_approach_waypoints(start,start+[1,1,-1,1,1,1],start+[2,2,-2,2,2,2],
                                    g,staged_config(),cancel)
    assert caught.value is error and len(calls)==1


def test_orientation_before_descent_avoids_unsafe_prefix_without_relaxing_guard(monkeypatch):
    checks=[]
    class Scene:
        def __init__(self,*a,**kw):assert kw['can_radius_margin']>=.004
        def check(self,q,allowed_can_contacts=(),*,stop_on_first=False):
            assert stop_on_first
            checks.append(np.asarray(q).copy())
            # Descending before J4 is aligned intersects the bottle.
            return {'problems':['can:link8'] if q[1]>40 and q[3]<15 else []}
    monkeypatch.setattr(pick,'Scene',Scene)
    monkeypatch.setattr(pick,'finger_table_clearance',lambda *a:.06)
    start=np.array([0.,30.,-60.,0.,-50.,0.])
    pre=np.array([10.,50.,-80.,20.,-50.,10.]);grasp=pre+[0,1,-1,0,0,0]
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.17,'radius_m':.028,'table':{}}
    route=pick.plan_approach_waypoints(start,pre,grasp,g,staged_config())
    assert route['profile']=='aligned_direct'
    assert [r['name'] for r in route['waypoints']]==[
        'wrist_orientation','align_before_descent','pregrasp','grasp']
    assert checks and len(route['rejected_smoother_profiles'])==1
    assert route['minimum_required_clearance_m']==.020


def test_final_grasp_has_one_endpoint_even_when_joint_box_would_require_split(monkeypatch):
    checked=[]
    class Scene:
        def __init__(self,*a,**kw):pass
        def check(self,q,**kw):checked.append(np.asarray(q).copy());return {'problems':[]}
    monkeypatch.setattr(pick,'Scene',Scene)
    def clearance(scene,q,table):
        # Unsafe worst-case joint combination, off the nominal descent.
        return .0166 if q[1]>99 and q[2]>-57 else .08
    monkeypatch.setattr(pick,'finger_table_clearance',clearance)
    start=np.array([0.,30.,-60.,0.,-50.,0.])
    pre=np.array([0.,90.,-56.,0.,-50.,0.]);grasp=np.array([0.,100.,-70.,0.,-50.,0.])
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.17,'radius_m':.028,'table':{}}
    route=pick.plan_approach_waypoints(start,pre,grasp,g,staged_config())
    names=[row['name'] for row in route['waypoints']]
    assert names==['wrist_orientation','pregrasp','grasp']
    assert route['grasp_intermediate_targets']==0 and not route['grasp_async_envelope_checked']
    assert route['waypoints'][-1]['execution_profile']=='single_endpoint_then_check'
    assert route['waypoints'][-1]['joint_deg']==grasp.tolist()
    assert checked


def test_unsafe_nominal_grasp_path_is_rejected_without_split_fallback(monkeypatch):
    monkeypatch.setattr(pick,'Scene',lambda *a,**kw:SimpleNamespace(check=lambda *a,**kw:{'problems':[]}))
    monkeypatch.setattr(pick,'finger_table_clearance',
        lambda scene,q,table:.019 if 94<q[1]<97 and q[2]<-60 else .08)
    start=np.array([0.,30.,-60.,0.,-50.,0.])
    pre=np.array([0.,90.,-56.,0.,-50.,0.]);grasp=np.array([0.,100.,-70.,0.,-50.,0.])
    g={'bottom_center_m':[.4,0,0],'axis':[0,0,1],'height_m':.17,'radius_m':.028,'table':{}}
    with pytest.raises(RuntimeError,match='grasp 的名义插值路径离桌'):
        pick.plan_approach_waypoints(start,pre,grasp,g,staged_config())


@pytest.mark.parametrize('budget',[0,121,float('nan')])
def test_invalid_planning_budgets_are_rejected_before_work(budget):
    with pytest.raises(ValueError):pick.plan_pick(np.zeros(6),{}, {},timeout_s=budget)
