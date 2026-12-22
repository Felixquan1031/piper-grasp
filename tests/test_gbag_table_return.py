"""Offline tabletop-return policy and release fail-closed regression tests."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag
import gbag_table_return as task


def config():
    return gbag.load_config(Path(gbag.__file__).with_name('gbag3_config.json'))


def test_reference_is_table_pickup_not_old_release():
    c=config()
    assert np.allclose(c['table_return']['body_center_xy_m'],[.40616760154,-.05053855566])
    assert c['visual_lift_verification'] is False
    assert all(c[k]==20 for k in c if k.endswith('speed_percent'))
    seed=c['table_return']['orientation_seed_deg']
    assert seed[0]>-150
    assert gbag.configured_waypoints(c)[1] is None
    assert 'release_joint_rad' not in c


def test_release_height_comes_from_current_bag_and_every_leg_is_checked():
    c=config()
    qgrasp=np.array([-146.5,135.95,-134.5,-38.2,41.2,-68.])
    grasp=gbag.model_pose(qgrasp,gbag.guard.CAL['robot_model'])
    tcp=grasp[:3,3]+grasp[:3,:3]@c['tcp_m']
    targets=[]
    for bag_height in (.32,.34):
        g={'grasp_j1_deg':qgrasp[0], 'contact_surface_m':tcp.tolist(),
           'body_lower_m':(tcp+[-.08,-.1,-bag_height]).tolist(),
           'body_upper_m':(tcp+[.08,.1,-.11]).tolist(),
           'body_center_m':(tcp+[0.,0.,-.23]).tolist(), 'table':c['table_plane']}
        class Scene:
            def __init__(self):self.g=g;self.grasp=grasp;self.legs=[]
            def swept(self,**kwargs):
                assert kwargs=={'release_sliding_contact':True}
                return self
            def path(self,a,b,opening,cancel,**kwargs):
                assert kwargs=={'attached':True,'contact':True}
                self.legs.append((np.asarray(a),np.asarray(b)))
        scene=Scene()
        start=gbag.configured_waypoints(c)[0]
        plan=task.plan(start,scene,c,lambda:None)
        assert len(scene.legs)==5
        assert np.allclose(scene.legs[-1][0],plan['target_deg'])
        assert np.allclose(scene.legs[-1][1],plan['retreat_deg'])
        assert np.allclose(scene.legs[0][0],start)
        for a,b in zip(scene.legs,scene.legs[1:]):assert np.allclose(a[1],b[0])
        assert plan['landmarks']==['raise_clearance','turn_above_table',
                                   'above_table','lower_to_table']
        proof=plan['execution_path_proof']
        assert proof['status']=='full_attached_bag_sweep_checked'
        assert np.allclose(proof['start_deg'],start)
        assert np.allclose(proof['waypoints_deg'],plan['waypoints_deg'])
        assert proof['attached'] is True and proof['contact'] is True
        departure=plan['departure_clearance']
        assert departure['policy'] in ('raised_staged_posture','staged_posture_fallback')
        if departure['policy']=='raised_staged_posture':
            assert departure['actual_tcp_raise_m']>=.003
        # The large base rotation happens only after the raised posture has
        # changed J2--J6; never recreate the old qstart -> J1-only turn.
        assert np.isclose(scene.legs[1][0][0],start[0])
        assert not np.allclose(scene.legs[1][0][1:],start[1:])
        assert not np.isclose(scene.legs[1][1][0],start[0])
        assert plan['placement']['xy_error_m']<.002
        assert abs(plan['placement']['worst_case_sag_clearance_m']-.004)<.001
        pose=gbag.model_pose(plan['target_deg'],gbag.guard.CAL['robot_model'])
        targets.append(pose[:3,3]+pose[:3,:3]@c['tcp_m'])
    assert abs(targets[1][2]-targets[0][2]-.02)<.001


def test_calibrated_release_is_used_and_missing_optional_poses_are_derived():
    c=config();qgrasp=np.array([-146.5,135.95,-134.5,-38.2,41.2,-68.])
    grasp=gbag.model_pose(qgrasp,gbag.guard.CAL['robot_model'])
    tcp=grasp[:3,3]+grasp[:3,:3]@c['tcp_m']
    g={'grasp_j1_deg':qgrasp[0], 'contact_surface_m':tcp.tolist(),
       'body_lower_m':(tcp+[-.08,-.1,-.32]).tolist(),
       'body_upper_m':(tcp+[.08,.1,-.11]).tolist(),
       'body_center_m':(tcp+[0.,0.,-.23]).tolist(),'table':c['table_plane']}
    class Scene:
        def __init__(self):self.g=g;self.grasp=grasp;self.legs=[]
        def swept(self,**kwargs):return self
        def path(self,a,b,opening,cancel,**kwargs):
            self.legs.append((np.asarray(a),np.asarray(b)))
    start=gbag.configured_waypoints(c)[0]
    first=task.plan(start,Scene(),c,lambda:None)
    c['table_return']['release_joint_deg']=first['target_deg']
    c['table_return']['approach_joint_deg']=None
    c['table_return']['retreat_joint_deg']=None
    second=task.plan(start,Scene(),c,lambda:None)
    assert np.allclose(second['target_deg'],first['target_deg'])
    assert second['release_source']=='calibrated_joint_deg'
    assert second['placement_verification']=='calibrated_joint_endpoint'
    assert second['approach_source']=='dynamic_from_release_and_live_bag_geometry'
    assert second['retreat_source']=='reuse_approach'
    assert np.allclose(second['retreat_deg'],second['approach_deg'])


def test_fixed_calibrated_release_does_not_infer_destination_table_height(monkeypatch):
    c=config();qgrasp=np.array([-146.5,135.95,-134.5,-38.2,41.2,-68.])
    grasp=gbag.model_pose(qgrasp,gbag.guard.CAL['robot_model'])
    tcp=grasp[:3,3]+grasp[:3,:3]@c['tcp_m']
    g={'grasp_j1_deg':qgrasp[0], 'contact_surface_m':tcp.tolist(),
       'body_lower_m':(tcp+[-.08,-.1,-.32]).tolist(),
       'body_upper_m':(tcp+[.08,.1,-.11]).tolist(),
       'body_center_m':(tcp+[0.,0.,-.23]).tolist(),'table':c['table_plane']}
    class Scene:
        def __init__(self):self.g=g;self.grasp=grasp
        def swept(self,**kwargs):return self
        def path(self,*args,**kwargs):pass
    start=gbag.configured_waypoints(c)[0]
    baseline=task.plan(start,Scene(),c,lambda:None)
    spec=c['table_return']
    spec['release_joint_deg']=baseline['target_deg']
    spec['approach_joint_deg']=baseline['approach_deg']
    spec['retreat_joint_deg']=baseline['retreat_deg']
    spec['release_joint_policy']='fixed_joint'
    monkeypatch.setattr(task,'require_release_position',
                        lambda *args:pytest.fail('fixed waypoint must not infer a support plane'))
    fixed=task.plan(start,Scene(),c,lambda:None)
    assert fixed['placement_verification']=='calibrated_joint_endpoint'
    assert fixed['placement']['verification']=='calibrated_joint_endpoint'


def test_calibrated_release_seed_is_adjusted_for_current_bag_geometry():
    c=config();qgrasp=np.array([-146.5,135.95,-134.5,-38.2,41.2,-68.])
    grasp=gbag.model_pose(qgrasp,gbag.guard.CAL['robot_model'])
    tcp=grasp[:3,3]+grasp[:3,:3]@c['tcp_m']
    g={'grasp_j1_deg':qgrasp[0], 'contact_surface_m':tcp.tolist(),
       'body_lower_m':(tcp+[-.08,-.1,-.32]).tolist(),
       'body_upper_m':(tcp+[.08,.1,-.11]).tolist(),
       'body_center_m':(tcp+[0.,0.,-.23]).tolist(),'table':c['table_plane']}
    class Scene:
        def __init__(self):self.g=g;self.grasp=grasp
        def swept(self,**kwargs):return self
        def path(self,*args,**kwargs):pass
    start=gbag.configured_waypoints(c)[0]
    baseline=task.plan(start,Scene(),c,lambda:None)
    # This intentionally is not a valid release for the synthetic bag.  Under
    # live geometry policy it is an IK seed, not an absolute release command.
    calibrated=np.asarray(baseline['target_deg'])+[0.,1.,-1.,0.,0.,0.]
    c['table_return']['release_joint_deg']=calibrated.tolist()
    c['table_return']['release_joint_policy']='calibrated_seed_live_geometry'
    adjusted=task.plan(start,Scene(),c,lambda:None)
    assert not np.allclose(adjusted['target_deg'],calibrated)
    assert adjusted['release_source']=='calibrated_seed_adjusted_to_live_bag_geometry'
    assert adjusted['placement']['xy_error_m']<.002
    assert abs(adjusted['placement']['worst_case_sag_clearance_m']-.004)<.001


def test_live_geometry_release_policy_requires_a_calibrated_seed():
    c=config()
    c['table_return']['release_joint_policy']='calibrated_seed_live_geometry'
    with pytest.raises(ValueError,match='关节种子'):
        task.validate(c)


def test_user_may_disable_lift_proof_for_supervised_open_loop_pickup():
    c=config();c['visual_lift_verification']=False
    assert task.validate(c) is c['table_return']


def test_longer_table_return_planning_budget_does_not_change_motion_guards(monkeypatch):
    c=config()
    def preflight(config):raise RuntimeError('preflight reached')
    monkeypatch.setattr(gbag,'require_waypoints_clear',preflight)
    with pytest.raises(RuntimeError,match='preflight reached'):
        gbag.plan_pick(np.zeros(6),{},c,timeout_s=300)
    for value in (301,float('nan'),float('inf'),0):
        with pytest.raises(ValueError,match='规划预算'):
            gbag.plan_pick(np.zeros(6),{},c,timeout_s=value)
    c.pop('table_return')
    with pytest.raises(ValueError,match='120'):
        gbag.plan_pick(np.zeros(6),{},c,timeout_s=121)


def test_rear_pickup_height_cannot_relax_front_table_collision(monkeypatch):
    c=config();q=np.array([-150.,63.885,-107.544,0.,0.,0.])
    pose=gbag.model_pose(q,gbag.guard.CAL['robot_model'])
    g={'grasp_j1_deg':q[0],'contact_surface_m':[-.4,-.2,0.],
       'body_lower_m':[-.5,-.3,-.4],'body_upper_m':[-.3,-.1,-.1],
       'body_center_m':[-.4,-.2,-.25],'handle_points_m':np.empty((0,3)), 'table':c['table_plane']}
    scene=gbag.BagScene(g,c,pose)
    scene.scene.meshes={}
    monkeypatch.setattr(scene.scene,'check',lambda q:{'problems':[]})
    monkeypatch.setattr(gbag.fcl,'distance',lambda *args:1.)
    seen=[]
    class Table:
        def collides_vertices(self,body,clearance_m):
            seen.append((body,clearance_m));return True
    scene.table=Table()
    with pytest.raises(RuntimeError,match='实际桌面'):
        scene.check(q,0.,attached=True,contact=True)
    assert seen[0][1]==0.
    assert np.isclose(seen[0][0][:,2].min(),-.4-c['maximum_sag_m'])


@pytest.mark.parametrize('xy,height',[(.02,.004),(.001,-.003),(.001,.08),(float('nan'),.004)])
def test_release_rejects_bad_xy_or_height(xy,height):
    with pytest.raises(RuntimeError,match='未松爪'):
        task.require_release_position({'xy_error_m':xy,'model_bottom_clearance_m':height+.015,
                                       'worst_case_sag_clearance_m':height},config())


def test_dynamic_route_dispatched_instead_of_fixed_release(monkeypatch):
    sentinel=object();seen=[]
    monkeypatch.setattr(task,'plan',lambda *args:seen.append(args) or sentinel)
    c=config()
    assert gbag.plan_fixed_release(np.zeros(6),None,c) is sentinel
    assert seen[0][2] is c


@pytest.mark.parametrize('bad_arrival',[False,True])
def test_release_only_after_all_waypoints_and_position_check(monkeypatch,tmp_path,bad_arrival):
    c=config();calls=[]
    targets=[[float(i)]*6 for i in (1,2,3,4)]
    class Arm:
        run=tmp_path;speed=7
        q=np.zeros(6)
        def event(self,*args):pass
        def state(self,**kwargs):return {'joints_mdeg':(self.q*1000).tolist()}
        def grip(self):return {}
        def open_empty(self,*args,**kwargs):calls.append('open');return 85.4
        def capture(self):raise RuntimeError('test no camera')
    class Scene:
        def swept(self,**kwargs):return self
        def check(self,*args,**kwargs):calls.append('sweep')
    def move(arm,scene,target,*args):
        expected=(c['release_speed_percent'] if target==targets[-1]
                  else c['transfer_speed_percent'])
        assert arm.speed==expected
        calls.append(target)
        arm.q=np.asarray(target)+(1. if bad_arrival else 0.)
    monkeypatch.setattr(gbag,'move_checked',move)
    monkeypatch.setattr(gbag,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(task,'placement_evidence',lambda *args:{'xy_error_m':0.,
        'model_bottom_clearance_m':.019,'worst_case_sag_clearance_m':.004})
    plan={'release_tilt':{'target_deg':targets[-1],'waypoints_deg':targets,
                         'landmarks':['raise_clearance','turn_above_table',
                                      'above_table','lower_to_table'],
                         'reference_run':'record'}}
    if bad_arrival:
        with pytest.raises(RuntimeError,match='未松爪'):
            task.finish(Arm(),{},c,plan,.7,Scene(),np.eye(4))
        assert 'open' not in calls
    else:
        result=task.finish(Arm(),{},c,plan,.7,Scene(),np.eye(4))
        assert calls==targets+['sweep','open']
        assert result['released'] is True
        assert result['physical_release_visually_verified'] is False
        assert json.loads((tmp_path/'result.json').read_text())['released'] is True


def test_execution_reuses_planning_sweep_when_live_route_matches(monkeypatch,tmp_path):
    c=config();targets=np.asarray([[float(i)]*6 for i in (1,2,3,4)])
    start=np.zeros(6);grasp=np.eye(4);endpoint_checks=[];events=[]
    class Arm:
        run=tmp_path;speed=20;pose_guard=None;q=start+0.05
        def event(self,*args,**kwargs):events.append((args,kwargs))
        def state(self,**kwargs):return {'joints_mdeg':(self.q*1000).tolist()}
        def go(self,target,holding=None):
            self.q=np.asarray(target)
            if self.pose_guard is not None:self.pose_guard(self.q)
        def grip(self):return {}
        def open_empty(self,*args,**kwargs):return 85.4
        def capture(self):raise RuntimeError('test no camera')
    class Scene:
        def __init__(self):self.grasp=grasp
        def swept(self,**kwargs):return self
        def path(self,*args,**kwargs):raise AssertionError('certified path must not be swept twice')
        def check(self,q,*args,**kwargs):endpoint_checks.append(np.asarray(q).copy())
    scene=Scene()
    release={'target_deg':targets[-1].tolist(),'waypoints_deg':targets.tolist(),
             'landmarks':['raise','turn','above','lower'],'reference_run':'record'}
    release['execution_path_proof']=task.route_proof(start,targets,scene,c)
    plan={'release_tilt':release}
    monkeypatch.setattr(gbag,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(task,'placement_evidence',lambda *args:{'xy_error_m':0.,
        'model_bottom_clearance_m':.019,'worst_case_sag_clearance_m':.004})
    result=task.finish(Arm(),{},c,plan,.7,scene,grasp)
    assert result['return_path_execution']==['prevalidated_route']*4
    assert len(endpoint_checks)==9  # before and after each leg, plus release check
    assert sum(args[0]=='return_path_reused' for args,_ in events)==4


def test_execution_opens_at_calibrated_endpoint_without_surface_inference(monkeypatch,tmp_path):
    c=config();targets=np.asarray([[float(i)]*6 for i in (1,2,3,4)]);opened=[]
    class Arm:
        run=tmp_path;speed=20;q=np.zeros(6)
        def event(self,*args,**kwargs):pass
        def state(self,**kwargs):return {'joints_mdeg':(self.q*1000).tolist()}
        def grip(self):return {}
        def open_empty(self,*args,**kwargs):opened.append(True);return 85.4
        def capture(self):raise RuntimeError('test no camera')
    class Scene:
        def swept(self,**kwargs):return self
        def check(self,*args,**kwargs):pass
    def move(arm,scene,target,*args,**kwargs):arm.q=np.asarray(target)
    monkeypatch.setattr(gbag,'move_checked',move)
    monkeypatch.setattr(gbag,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(task,'placement_evidence',lambda *args:{'xy_error_m':9.,
        'model_bottom_clearance_m':-1.,'worst_case_sag_clearance_m':-1.})
    monkeypatch.setattr(task,'require_release_position',
                        lambda *args:pytest.fail('calibrated endpoint must open directly'))
    release={'target_deg':targets[-1].tolist(),'waypoints_deg':targets.tolist(),
             'landmarks':['raise_clearance','turn_above_table',
                          'above_table','lower_to_table'],
             'reference_run':'calibrated','placement_verification':'calibrated_joint_endpoint'}
    result=task.finish(Arm(),{},c,{'release_tilt':release},.7,Scene(),np.eye(4))
    assert opened==[True] and result['released'] is True
    assert result['placement']['verification']=='calibrated_joint_endpoint'


def test_release_then_executes_planned_dynamic_retreat(monkeypatch,tmp_path):
    c=config();targets=np.asarray([[float(i)]*6 for i in (1,2,3,4)])
    retreat=np.full(6,5.);calls=[]
    class Arm:
        run=tmp_path;speed=20;q=np.zeros(6)
        def event(self,*args,**kwargs):calls.append(args[0])
        def state(self,**kwargs):return {'joints_mdeg':(self.q*1000).tolist()}
        def grip(self):return {}
        def open_empty(self,*args,**kwargs):calls.append('open_command');return 85.4
        def capture(self):raise RuntimeError('test no camera')
    class Scene:
        def swept(self,**kwargs):return self
        def check(self,*args,**kwargs):pass
    def move(arm,scene,target,*args,**kwargs):
        arm.q=np.asarray(target);calls.append(('move',arm.q.tolist(),arm.speed))
    monkeypatch.setattr(gbag,'move_checked',move)
    monkeypatch.setattr(gbag,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(task,'placement_evidence',lambda *args:{'xy_error_m':0.,
        'model_bottom_clearance_m':.019,'worst_case_sag_clearance_m':.004})
    release={'target_deg':targets[-1].tolist(),'waypoints_deg':targets.tolist(),
             'landmarks':['raise','turn','above','lower'],'reference_run':'record',
             'approach_deg':retreat.tolist(),'retreat_deg':retreat.tolist(),
             'approach_source':'dynamic_from_release_and_live_bag_geometry',
             'retreat_source':'reuse_approach'}
    result=task.finish(Arm(),{},c,{'release_tilt':release},.7,Scene(),np.eye(4))
    assert calls[-1]==('move',retreat.tolist(),c['retreat_speed_percent'])
    assert result['sequence'][-2:]==['open','retreat']
    assert result['pose_sources']['retreat']=='reuse_approach'


def test_execution_falls_back_to_full_sweep_when_live_start_deviates(monkeypatch):
    target=np.ones(6);proof={'live_start_tolerance_deg':.3};calls=[]
    class Arm:
        pose_guard=None
        def state(self,**kwargs):return {'joints_mdeg':[400.]*6}
        def event(self,*args,**kwargs):calls.append('recheck')
    monkeypatch.setattr(gbag,'move_checked',lambda *args,**kwargs:calls.append('full'))
    assert task.move_return_leg(Arm(),object(),target,.7,np.zeros(6),proof,0)=='full_sweep'
    assert calls==['recheck','full']
