"""Regression coverage for the fresh tilted high-table path. No hardware access."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_high_table_start as fresh
import bottle_pick as bp


def test_fresh_speed_is_per_run():
    orig=bp.load_config(bp.CONFIG)
    transfer=orig['bottle_transfer']['speed_percent']
    cfg=fresh.configuration(orig,13)
    assert cfg['bottle_transfer']['speed_percent']==13
    assert cfg['lift_speed_percent']==9
    assert cfg['bottle_active_perception']['speed_percent']==9
    assert cfg['bottle_transfer']['stop_at_observation_transition'] is True
    for key in ('bottle_capture','bottle_fit_quality_check_enabled','bottle_body_coverage_check_enabled',
                'bottle_scene_obstacles','bottle_camera_clearance_check_enabled',
                'bottle_motion_checks','bottle_motion_profile','bottle_close_motion','smooth_motion_transitions'):
        assert cfg[key]==orig[key]
    assert cfg['lift_m']==.04
    assert orig['bottle_transfer']['speed_percent']==transfer
    fast=fresh.configuration(orig,18,return_speed=28)
    assert fast['bottle_transfer']['speed_percent']==28
    assert fast['lift_speed_percent']==9
    assert fast['bottle_active_perception']['speed_percent']==9
    assert fresh.configuration(orig,18)['bottle_transfer']['speed_percent']==18
    assert orig['bottle_transfer']['speed_percent']==transfer
    for bad in (19,30,0,True):
        with pytest.raises(RuntimeError):
            fresh.configuration(orig,bad)
    for bad in (29,30,0,True):
        with pytest.raises(RuntimeError):
            fresh.configuration(orig,18,return_speed=bad)


def test_observation_envelope():
    volume=fresh.ViewVolume.__new__(fresh.ViewVolume)
    volume.nearest=np.inf
    volume.front=-.41
    assert not volume.collides_vertices(np.array([[0,-.37,.27]]))
    assert volume.collides_vertices(np.array([[0,-.4,.27]]))
    assert volume.collides_vertices(np.array([[0,-.32,.01]]))
    assert volume.collides_vertices(np.array([[np.nan,-.37,.27]]))


def test_loaded_or_unexpected_start_refused():
    grip=dict(enabled=True,opening_mm=61.5,effort_nm=.04)
    fresh.unloaded(fresh.LOOK,grip,fresh.LOOK)
    for bad in [dict(enabled=False),dict(effort_nm=.5),dict(opening_mm=np.nan)]:
        with pytest.raises(RuntimeError):
            fresh.unloaded(fresh.LOOK,dict(grip,**bad),fresh.LOOK)
    with pytest.raises(RuntimeError):
        fresh.unloaded(fresh.VIEW,grip,fresh.LOOK)


def test_no_actuation_in_preview(monkeypatch,tmp_path):
    from types import SimpleNamespace
    arm=SimpleNamespace(run=tmp_path,event=lambda *a:None,cancel_check=lambda:None)
    monkeypatch.setattr(fresh,'localize',lambda *a:({},[]))
    monkeypatch.setattr(fresh,'plan_pick',lambda *a:({},None))
    monkeypatch.setattr(fresh,'view_plan',lambda *a:(None,None,None))
    fresh.pick(arm,{},[{}],False,30)


def test_battery_monitor_needs_no_attitude_data():
    from bottle_base_state import check_report
    check_report(dict(stamp=1.,soc=59),1.1)
    check_report(dict(stamp=1.,soc=59,yaw_10s_deg=3,tilt_delta_deg=2),1.1)


def test_high_pixel_count_preserves_obstacle_geometry():
    mask=np.zeros((50,50),np.uint8)
    mask[5:35:2,4:32:2]=1
    depth=np.full(mask.shape,.085)
    intrinsics=np.array([[410.,0.,22.],[0.,410.,22.],[0.,0.,1.]])
    sample=(mask,depth,np.eye(4),intrinsics,np.zeros(5),np.array([0.,0.,1.]),0.)
    surface=fresh.check_surface([sample]*3)
    assert surface['repeated_high_pixels']==210
    assert surface['modeled_components']==1
    assert len(surface['surface_components'][0]['vertices'])==6*210


def test_stationary_start_filters_isolated_noise_but_rejects_motion():
    from types import SimpleNamespace
    from itertools import count
    ticks=count()
    def sample(holding=None):
        i=next(ticks)
        return dict(timestamps=[i],joints_mdeg=[0]*5+[205 if i==0 else 0])
    arm=SimpleNamespace(state=sample,wait=lambda t:None)
    assert np.allclose(fresh.stationary_start(arm,np.zeros(6)),0)
    arm.state=lambda holding=None:dict(timestamps=[1],joints_mdeg=[0]*5+[320])
    with pytest.raises(RuntimeError):
        fresh.stationary_start(arm,np.zeros(6))


def test_lift_direction_uses_only_verified_high_table():
    config={'lift_m':.040}
    assert np.array_equal(bp.planned_lift_displacement({},config),[0.,0.,.040])
    normal=np.array([.19,.14,np.sqrt(1-.19**2-.14**2)])
    g=dict(lift_along_table_normal=True,surface_groups_verified=3,table={'normal':normal})
    assert np.allclose(bp.planned_lift_displacement(g,config),normal*.040)
    with pytest.raises(RuntimeError):
        bp.planned_lift_displacement(dict(g,surface_groups_verified=2),config)
    for bad in ([0,0,0],[1,0,0],[0,0,-1],[0,0,np.nan],[0,.1,1.]):
        with pytest.raises(RuntimeError):
            bp.planned_lift_displacement(dict(g,table={'normal':bad}),config)


def test_white_edge_exemption_requires_empty_scene_and_positive_background(monkeypatch,tmp_path):
    monkeypatch.setattr(bp.guard,'camera',lambda q:np.eye(4))
    fr=dict(joint_deg=np.zeros(6),camera_matrix=np.array([[500.,0.,425.],[0.,500.,250.],[0.,0.,1.]]),
            distortion=np.zeros(5),depth=np.zeros((530,848)),color=np.full((530,848,3),245,np.uint8))
    cloud=np.array([[.035,0.,.30]]*18)
    src=dict(surface_components=[dict(points=cloud,vertices=cloud)])
    def keep(confirmed):
        g=dict(axis=[0.,0.,1.],bottom_center_m=[0.,0.,.2],radius_m=.027,collision_height_m=.18)
        fresh.resolve_components(tmp_path,g,src,[fr]*3,np.eye(3),np.zeros(3),single=confirmed)
        return len(g['surface_components'])
    assert keep(False)==1 and keep(True)==1
    fr['depth'][248:253,481:486]=.55
    assert keep(False)==1 and keep(True)==0
    fr['depth'][:]=.3
    assert keep(True)==1
    fr['depth'][:]=0
    fr['depth'][248:253,481:486]=.55
    fr['color'][:]=0
    assert keep(True)==1


def test_cap_relaxation_requires_three_consistent_views(monkeypatch):
    from types import SimpleNamespace
    import bottle_high_table_geometry as geo
    fr=dict(joint_deg=np.zeros(6),bbox=np.array([390.,116.,547.,211.]))
    g=dict(height_m=.1774,surface_groups_verified=3)
    monkeypatch.setattr(geo.bp.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(geo.bp,'object_transform',lambda g:np.eye(4))
    monkeypatch.setattr(geo,'cap_box',lambda fr:fr['bbox'])
    fit=SimpleNamespace(success=True,x=np.array([.0184,.1549,.17005]),fun=np.array([-12.16,.5,-11.32,0.]))
    monkeypatch.setattr(geo,'least_squares',lambda *a,**kw:fit)
    checked=[]
    monkeypatch.setattr(geo,'verify_cap',lambda *args:checked.append(1))
    with pytest.raises(RuntimeError):
        geo.fit_cap(fr,fr['joint_deg'],g)
    assert np.allclose(geo.fit_cap(fr,fr['joint_deg'],g,groups=[fr]*3),fit.x)
    assert len(checked)==4
    with pytest.raises(RuntimeError):
        geo.fit_cap(fr,fr['joint_deg'],g,groups=[fr,fr,dict(fr,bbox=fr['bbox']+5)])
    with pytest.raises(RuntimeError):
        geo.fit_cap(fr,fr['joint_deg'],dict(g,height_m=.180),groups=[fr]*3)
    fit.fun[0]=-15
    with pytest.raises(RuntimeError):
        geo.fit_cap(fr,fr['joint_deg'],g,groups=[fr]*3)


def test_review_bound_to_exact_depth_samples(tmp_path):
    import hashlib,json
    points=np.arange(27).reshape(-1,3)
    data={'source':tmp_path.name,'classification':'bottle_edge_speck',
          'points_sha256':hashlib.sha256(points.astype('<f8').tobytes()).hexdigest()}
    (tmp_path/'reviewed_depth_component.json').write_text(json.dumps(data))
    g=dict(surface_components=[dict(points=points+1),dict(points=points)])
    fresh.mark_reviewed_component(tmp_path,g)
    assert not g['surface_components'][0].get('reviewed_edge')
    assert g['surface_components'][1]['reviewed_edge']
    with pytest.raises(RuntimeError):
        fresh.mark_reviewed_component(tmp_path,dict(surface_components=[dict(points=points+.001)]))


@pytest.mark.parametrize('recovery', [False,True])
def test_view_feedback_uses_scene_in_both_directions(monkeypatch,recovery):
    # Reuse the real collision meshes with an empty depth foreground.
    def init(self,frame,recovering,*,obstacles):
        self.front=-.39
        self.nearest=np.inf
        self.edge={}
        self.near_points=[]
    monkeypatch.setattr(fresh.ViewVolume,'__init__',init)
    q=fresh.VIEW.copy()
    goal=None
    if recovery:
        q=fresh.LOOK.copy()
        q[5]+=1.
        goal=fresh.LOOK.copy()
    cfg=fresh.configuration(bp.load_config(bp.CONFIG),5)
    check,target,_=fresh.view_plan(dict(joint_deg=q),cfg,lambda:None,recovery=goal)
    actual=(q+target)/2
    actual[3]+=.6
    check(actual)
    # The same offset must still be evaluated against the measured table.
    monkeypatch.setattr(fresh.ViewVolume,'collides_vertices',lambda *args,**kwargs:True)
    with pytest.raises(RuntimeError,match='扫掠'):
        check(actual)
