"""Middle preference changes ranking, never collision/contact acceptance."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick
from grasp_preference import rank_middle_candidates


CONFIG={'tcp_m':[0,0,0],'grasp_standoff_m':0.,
        'grasp_height_fraction':[.70,.85],'preferred_grasp_height_fraction':.775,
        'grasp_height_range_m':None,'place_j1_delta_deg':20.}
GEOMETRY={'bottom_center_m':[0,0,0],'axis':[0,0,1],'height_m':.2}


def candidate(height,label):
    pose=np.eye(4);pose[2,3]=height
    return {'T_base_flange':pose,'label':label}


def mock_paths(monkeypatch):
    monkeypatch.setattr(pick,'plan_approach_waypoints',lambda *a:{'waypoints':[]})
    monkeypatch.setattr(pick,'plan_guarded_lift',lambda q,*a:{
        'lift_deg':np.asarray(q).tolist(),'T_flange_object':np.eye(4).tolist()})


def test_middle_precedes_high_texture_top_and_retains_visibility_ties():
    candidates=[candidate(.157,'visible_preferred'),candidate(.155,'exact_preferred'),candidate(.100,'other')]
    ranked,report=rank_middle_candidates(candidates,GEOMETRY,CONFIG)
    assert [c['label'] for c in ranked]==['visible_preferred','exact_preferred','other']
    assert report['middle_candidates']==2
    assert 'grasp_location' not in candidates[0]


def test_ranking_uses_axis_and_actual_standoff_tcp():
    g={**GEOMETRY,'axis':[1,0,0],'bottom_center_m':[.4,0,.1]}
    pose=np.eye(4);pose[:3,:3]=[[0,0,1],[1,0,0],[0,1,0]];pose[:3,3]=[.52,0,.1]
    ranked,_=rank_middle_candidates([{'T_base_flange':pose}],g,{**CONFIG,'grasp_standoff_m':.02})
    assert ranked[0]['grasp_location']['height_fraction']==pytest.approx(.5)
    np.testing.assert_allclose(ranked[0]['grasp_location']['tcp_m'],[.5,0,.1])


@pytest.mark.parametrize('reject_body',[False,True])
def test_planner_stays_in_requested_body_range_even_after_collision(monkeypatch,reject_body):
    mock_paths(monkeypatch)
    candidates=[candidate(.196,'top'),candidate(.1,'middle'),candidate(.16,'body_80')];calls=[]
    monkeypatch.setattr(pick,'grasp_candidates',lambda *a,**kw:candidates)
    monkeypatch.setattr(pick,'rank_visible_candidates',lambda *a,**kw:(candidates,{'status':'enabled'}))
    monkeypatch.setattr(pick,'solve_ik',lambda *a:np.array([0.,30.,-60.,0.,-50.,0.]))
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *a:[])
    monkeypatch.setattr(pick,'object_transform',lambda *a:np.eye(4))
    def collision(*a,**kw):
        calls.append(1)
        if reject_body and len(calls)==1:raise RuntimeError('camera:can')
    monkeypatch.setattr(pick,'robot_collision',collision)
    config={**pick.load_config(pick.CONFIG),**CONFIG}
    g={**GEOMETRY,'radius_m':.025,'grip_center_m':[0,0,.1]}
    if reject_body:
        with pytest.raises(pick.PlanningFailure,match='70%–85%') as got:
            pick.plan_pick(np.zeros(6),g,config,reference={})
        assert len(calls)==1
        assert got.value.planning_report['rejected_candidates'][0]['grasp_location']['height_fraction']==pytest.approx(.8)
    else:
        plan=pick.plan_pick(np.zeros(6),g,config,reference={})
        assert plan['grasp_location']['height_fraction']==pytest.approx(.8)
        assert plan['candidate_count']==1 and not plan['candidate_rejections']
        assert plan['grasp_location_policy']['allowed_body_band_fraction']==[.7,.85]


@pytest.mark.parametrize('fraction,allowed',[(.699,False),(.7,True),(.8,True),(.85,True),(.851,False)])
def test_body_range_uses_actual_tcp_after_standoff(fraction,allowed):
    # Nominal pose is 10 percentage points higher; filtering it would reject
    # a valid 90% TCP and accept an invalid 79.9% one.
    pose=candidate(.2*fraction+.02,'body')
    ranked,_=rank_middle_candidates([pose],GEOMETRY,{**CONFIG,'grasp_standoff_m':.02})
    assert ranked[0]['grasp_location']['height_fraction']==pytest.approx(fraction)
    assert ranked[0]['grasp_location']['in_allowed_body_band'] is allowed


@pytest.mark.parametrize('reject_first',[False,True])
def test_first_complete_route_follows_existing_preference_order_without_wrist_prepare(monkeypatch,reject_first):
    mock_paths(monkeypatch)
    candidates=[candidate(.15,'long'),candidate(.16,'short')];seen=[]
    monkeypatch.setattr(pick,'grasp_candidates',lambda *a,**kw:candidates)
    enriched=[{**c,'grasp_location':{'height_fraction':f,'in_allowed_body_band':True}}
              for c,f in zip(candidates,(.75,.80))]
    monkeypatch.setattr(pick,'rank_middle_candidates',lambda *a,**kw:(enriched,{
        'status':'enabled','preferred_fraction':.775,'allowed_body_band_fraction':[.7,.85]}))
    # Preserve the existing height/visibility order even when a later route
    # could be shorter. Only rejection advances to the next candidate.
    targets={.09:55.,.15:60.,.10:10.,.16:11.,.19:12.,.20:12.}
    monkeypatch.setattr(pick,'solve_ik',lambda target,*a:np.array([
        targets[round(float(target[2,3]),2)],30.,-60.,0.,-50.,0.]))
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *a:[])
    monkeypatch.setattr(pick,'object_transform',lambda *a:np.eye(4))
    def collision(path,*args,**kw):
        seen.append(np.asarray(path))
        if reject_first and len(seen)==1:raise RuntimeError('first endpoint blocked')
    monkeypatch.setattr(pick,'robot_collision',collision)
    plan=pick.plan_pick(np.array([0.,30.,-60.,0.,-50.,0.]),
                        {**GEOMETRY,'radius_m':.025,'grip_center_m':[0,0,.1]},
                        {**pick.load_config(pick.CONFIG),**CONFIG})
    assert plan['candidate_index']==(2 if reject_first else 1)
    assert plan['joint_travel_deg']==(11 if reject_first else 60)
    assert plan['prepare_required'] is False
    np.testing.assert_array_equal(plan['prepare_deg'],plan['initial_deg'])
    assert seen[0][:,0].tolist()==[55.,60.]


@pytest.mark.parametrize('reject_preferred',[False,True])
def test_pitch15_precedes_height_and_visibility_and_retains_fallback(monkeypatch,reject_preferred):
    mock_paths(monkeypatch)
    zero={**candidate(.155,'zero'),'pitch_deg':0.}
    five={**candidate(.157,'five'),'pitch_deg':5.}
    high={**candidate(.165,'fifteen_high'),'pitch_deg':15.}
    low={**candidate(.145,'fifteen_low'),'pitch_deg':15.}
    # Visibility and preferred height both put other angles ahead of 15 deg.
    monkeypatch.setattr(pick,'grasp_candidates',lambda *a,**kw:[low,zero,high,five])
    monkeypatch.setattr(pick,'rank_visible_candidates',
                        lambda *a,**kw:([zero,five,high,low],{'status':'enabled'}))
    monkeypatch.setattr(pick,'solve_ik',lambda pose,*a:np.array([
        pose[2,3]*100,30.,-60.,0.,-50.,0.]))
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *a:[])
    monkeypatch.setattr(pick,'object_transform',lambda *a:np.eye(4))
    seen=[]
    def collision(path,*a,**kw):
        if isinstance(path,list):
            height=round(float(path[-1][0]),2);seen.append(height)
            if reject_preferred and height in (16.5,14.5):
                raise RuntimeError('15 degree endpoint blocked')
    monkeypatch.setattr(pick,'robot_collision',collision)
    plan=pick.plan_pick(np.zeros(6),
        {**GEOMETRY,'radius_m':.025,'grip_center_m':[0,0,.15]},
        {**pick.load_config(pick.CONFIG),**CONFIG,'preferred_grasp_pitch_deg':15.},
        reference={})
    assert seen==([16.5,14.5,15.5] if reject_preferred else [16.5])
    assert plan['grasp_pitch_deg']==(0. if reject_preferred else 15.)
    assert plan['candidate_count']==4
    assert plan['candidate_index']==(3 if reject_preferred else 1)
