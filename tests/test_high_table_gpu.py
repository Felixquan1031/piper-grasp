"""Tests for live high table GPU mode. No camera, CAN or external planner."""
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as bp
import high_table_gpu as link
import gbag_motion as motion


def test_curve_preserves_endpoints_and_checks_continuity():
    q = np.zeros(6)
    wp = dict(name='pregrasp', trajectory_deg=np.array([q, q+1, q+2]), joint_deg=q+2)
    assert link.checked_curve(wp,q,q,True).shape == (3,6)
    for i in range(3):
        changed = wp['trajectory_deg'].copy()
        changed[i,1] += 6.2 if i==1 else 1.2
        with pytest.raises(RuntimeError):
            link.checked_curve(dict(wp,trajectory_deg=changed),q,q,True)


def test_no_native_plan_accepted():
    with pytest.raises(RuntimeError,match='非 GPU'):
        link.validate(dict(motion_planner=dict(backend='native')),{}, {},[],{},False,None)


def test_peer_closure():
    a,b=socket.socketpair()
    with a,b:
        b.sendall(b'\x00\x00\x00\x09abc')
        b.shutdown(socket.SHUT_WR)
        with pytest.raises(RuntimeError, match='中断'):
            link.receive(a,lambda:None)


def test_gpu_path_cannot_be_replaced_with_endpoint():
    arm=SimpleNamespace(bottle_motion_checks='endpoint_only',state=lambda **k:{})
    with pytest.raises(ValueError,match='仅检查终点'):
        bp.stream_bottle_approach(arm,np.zeros(6),joint_path_deg=np.zeros((2,6)))


@pytest.mark.parametrize('args', [
    ['--high-table','--prepare-empty-gripper','--execute'],
    ['--high-table','--stage','observe','--auto-observe','--speed','9'],
    ['--high-table','--stage','observe','--auto-observe','--speed','5','--grasp-generator','graspgenx'],
    ['--high-table','--stage','grasp','--execute','--auto-observe','--motion-planner','curobo','--grasp-generator','graspgenx'],
])
def test_invalid_options_stop_before_access(tmp_path,monkeypatch,args):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(tmp_path/'s'))
        monkeypatch.setattr(sys,'argv',['bottle_pick','--high-table-gpu-socket',str(tmp_path/'s'),*args])
        monkeypatch.setattr(bp,'require_desktop_closed',lambda:pytest.fail('reached hardware setup'))
        with pytest.raises(SystemExit) as ex:
            bp.main()
        assert ex.value.code==2


def test_polyline_is_followed_and_final_ack_is_separate(tmp_path,monkeypatch):
    clock=[0.]
    monkeypatch.setattr(motion.time,'monotonic',lambda:clock[0])
    class Arm:
        run=tmp_path
        speed=9
        touched_arm=False
        active_segment=None
        def __init__(self):
            self.robot=self
            self.pos=np.array([0,10000,-20000,0,0,0])
            self.moves=[]
        def state(self,**kw):
            return dict(joints_mdeg=self.pos.tolist(),timestamps=3*[1+clock[0]])
        def cancel_check(self):pass
        def MotionCtrl_2(self,*a):pass
        def JointCtrl(self,*q):
            self.pos=np.array(q)
            self.moves.append(q)
        def event(self,phase,*a,**kw):
            if phase=='streaming':
                assert kw['path_profile']=='recorded_joint_polyline'
                assert kw['intermediate_tracking_guard']
        def wait(self,dt):clock[0]+=dt
    arm=Arm()
    q=arm.pos/1000
    path=np.array([q, q+[1.,0,0,0,.25,0],q+[2.,0,0,0,0,0]])
    bp.stream_bottle_approach(arm,path[-1],holding=85.,joint_path_deg=path)
    assert np.max(np.array(arm.moves)[:,4])>230
    assert np.allclose(arm.pos,path[-1]*1000)


@pytest.mark.parametrize('j3,allowed', [(1,True),(2,False),(301,False)])
def test_zero_view_feedback_is_never_a_command(monkeypatch,tmp_path,j3,allowed):
    from test_bottle_synchronized_motion import virtual_arm
    arm,clock=virtual_arm(monkeypatch,tmp_path)
    arm.speed=5
    clock.q=np.array([18,27,j3,0,0,0])/1000
    clock.goal=clock.q.copy()
    def run():
        bp.go_bottle_observation(arm,link.VIEW,checked_zero_start=True)
    if not allowed:
        with pytest.raises((RuntimeError,ValueError)):
            run()
        assert not clock.commands
        return
    run()
    assert np.max(abs(clock.commands[0]))==0
    assert np.allclose(clock.commands[-1],link.VIEW)
    for q in clock.commands:
        bp.check_targets(np.rint(q*1000).astype(int).tolist())
    with pytest.raises(ValueError):
        bp.check_targets([18,27,1,0,0,0])


def test_view_arrival_reference_needs_no_imu(tmp_path,monkeypatch):
    import json
    import bottle_high_table_start as ht
    origin=tmp_path/'view'
    origin.mkdir()
    p=origin/'view_arrival.json'
    monkeypatch.setattr(link,'boot_id',lambda:'current')
    monkeypatch.setattr(ht,'read_frame',lambda path:dict(joint_deg=link.VIEW,timestamp_s=link.time.time()))
    monkeypatch.setattr(ht,'ViewVolume',lambda frame:SimpleNamespace(edge={'near_y_m':-.5}))
    arm=SimpleNamespace(run=tmp_path)
    c=dict(prepare_empty_gripper=True)
    for boot in ['old','current']:
        p.write_text(json.dumps(dict(boot_id=boot,capture_deg=link.VIEW.tolist())))
        if boot=='old':
            with pytest.raises(RuntimeError):
                link.confirm_view_reference(arm,c,p)
        else:
            link.confirm_view_reference(arm,c,p)
            assert c['view_edge_reference']==-.5


def test_look_correction_is_wrist_only_with_measured_start():
    import bottle_high_table_start as ht
    q=np.array([-81.325,44.843,-63.731,3.093,9.557,-9.48])
    goal=link.look_goal(q)
    assert np.array_equal(q[:5],goal[:5]) and goal[5]==ht.LOOK[5]
    for i,offset in [(0,.2),(5,.35)]:
        moved=q.copy()
        moved[i]+=offset
        with pytest.raises(RuntimeError):link.look_goal(moved)
    with pytest.raises(RuntimeError):
        link.check_open_stop(q,dict(enabled=True,effort_nm=.3,opening_mm=83.5))
    with pytest.raises(RuntimeError):
        link.check_open_stop(q,dict(enabled=True,effort_nm=.1,opening_mm=82.5))

@pytest.mark.parametrize("tilt_degrees",[1.,6.])
def test_measured_normals_remain_independent_of_other_surface(tilt_degrees):
    import bottle_high_table_start as ht
    rng=np.random.default_rng(91)
    xy=rng.uniform([-.18,-.63],[.18,-.42],size=(3000,2))
    slope=np.tan(np.radians(tilt_degrees))
    z=.155+xy[:,1]*slope+rng.normal(0,.0015,len(xy))
    z[::7]+=.04
    cloud=np.column_stack([xy,z])
    plane=ht.robust_plane(cloud,ht.estimate_plane(cloud))
    assert abs(plane['tilt_deg']-tilt_degrees)<.15
    assert plane['inlier_fraction']>=.30 and plane['rms_mm']<=2.

def test_reviewed_edge_requires_background_and_consistent_color(monkeypatch):
    import bottle_high_table_start as ht
    monkeypatch.setattr(ht.bp.guard,'camera',lambda q:np.eye(4))
    g=dict(bottom_center_m=[0.,0.,.20],axis=[0.,0.,1.],radius_m=.027)
    cloud=np.tile([.04,0.,.28],(12,1))
    f=dict(camera_matrix=np.array([[700.,0,424],[0,700.,265],[0,0,1.]]),
           distortion=np.zeros(5),joint_deg=np.zeros(6),
           color=np.full((530,848,3),222,np.uint8),depth=np.full((530,848),.5))
    assert ht.reviewed_white_edge(cloud,g,[f]*3)
    assert not ht.reviewed_white_edge(cloud,g,[f]*2)
    for depth in [np.zeros((530,848)),np.full((530,848),.28)]:
        assert not ht.reviewed_white_edge(cloud,g,[f,dict(f,depth=depth),f])
    f['depth'][265,524]=.27
    assert not ht.reviewed_white_edge(cloud,g,[f]*3)
    f['depth'][265,524]=.5
    f['color'][263:267,521:525,1]=0
    assert not ht.reviewed_white_edge(cloud,g,[f]*3)


def test_single_batch_artifact_needs_full_median_and_nonrepeating_background(monkeypatch):
    import bottle_high_table_start as ht
    monkeypatch.setattr(ht.bp.guard,'camera',lambda q:np.eye(4))
    g=dict(bottom_center_m=[0.,0.,.20],axis=[0.,0.,1.],radius_m=.027)
    cloud=np.tile([.04,0.,.28],(12,1))
    f=dict(camera_matrix=np.array([[700.,0,424],[0,700.,265],[0,0,1.]]),
           distortion=np.zeros(5),joint_deg=np.zeros(6),
           color=np.full((530,848,3),222,np.uint8),depth=np.full((530,848),.5))
    transient=dict(f,depth=f['depth'].copy())
    transient['depth'][261:265,520:524]=.28
    assert ht.reviewed_white_edge(cloud,g,[transient,f,f,f])
    assert not ht.reviewed_white_edge(cloud,g,[transient,f,f])
    assert not ht.reviewed_white_edge(cloud,g,[transient,transient,f,f])
    assert not ht.reviewed_white_edge(cloud,g,[transient,f,f,transient])
    repeated=dict(f,depth=f['depth'].copy())
    repeated['depth'][261,521]=.28
    assert not ht.reviewed_white_edge(cloud,g,[transient,repeated,f,f])
    transient['depth'][265,524]=.28
    assert not ht.reviewed_white_edge(cloud,g,[transient,f,f,f])


def test_raw_edge_support_needs_three_batches_and_rejects_persistent_points():
    import bottle_high_table_start as ht
    z=np.full(12,.13)
    batches=[(np.full((11,81,12),.25),z) for _ in range(3)]
    for r,_ in batches:
        r[::2]=0
    assert ht.background_series(batches,{})
    assert not ht.background_series(batches[:2],{})
    for r,_ in batches[:2]:
        r[:6,13,2]=.128
    assert not ht.background_series(batches,{})
    assert not ht.background_series([(np.zeros_like(r),z)]*3,{})
    r=np.full((11,81,12),.25)
    r[:,40,:]=0
    assert not ht.background_series([(r,z)]*3,{})


def test_stop_bias_only_for_coherent_shift_before_refitting():
    import bottle_high_table_start as ht
    p=dict(passed=True,matched_points=100,median_error_mm=4.,p90_error_mm=4.6,
           centered_median_mm=.4,centered_p90_mm=.9,median_bias_xyz_mm=[0.,2.,3.5])
    with pytest.raises(RuntimeError):ht.check_stop_registration([p]*4)
    assert ht.check_stop_registration([dict(p,median_error_mm=1.,p90_error_mm=2.)]*4) is None
    assert np.allclose(ht.check_stop_registration([p]*4,refit=True),[0.,.002,.0035])
    for bad in (dict(p,passed=False),dict(p,matched_points=45),dict(p,centered_p90_mm=1.6),
                dict(p,median_bias_xyz_mm=[0.,3.,4.])):
        with pytest.raises(RuntimeError):ht.check_stop_registration([p,p,p,bad],refit=True)


def test_held_refresh_restarts_only_a_stale_stationary_window(monkeypatch):
    import bottle_high_table as high
    from bottle_controller import GRIPPER_STALE
    from types import SimpleNamespace
    arm=SimpleNamespace(cancel_check=lambda:None,wait=lambda x:None)
    calls=[]
    def read(*args):
        calls.append(1)
        if len(calls)==1:raise RuntimeError(GRIPPER_STALE)
        return 'complete second window'
    monkeypatch.setattr(high,'hold_window',read)
    assert high.fresh_hold(arm,62.,None)=='complete second window'
    assert len(calls)==2
    def fault(*args):
        calls.append(1)
        raise RuntimeError('夹爪驱动故障')
    monkeypatch.setattr(high,'hold_window',fault)
    with pytest.raises(RuntimeError,match='夹爪驱动故障'):high.fresh_hold(arm,62.,None)
    assert len(calls)==3


def test_return_review_binds_one_low_component_only():
    import bottle_high_table_start as ht
    p=dict(points=[[.04,0,.04],[.041,0,.04],[.04,0,.041]])
    g=dict(bottom_center_m=[0.,0.,0.],axis=[0.,0.,1.],radius_m=.027,
           surface_groups_verified=3,surface_components=[p])
    key=ht.component_key(p)
    assert ht.reviewed_return_index(g,key)==0
    with pytest.raises(RuntimeError):ht.reviewed_return_index(g,'missing')
    with pytest.raises(RuntimeError):ht.reviewed_return_index(dict(g,surface_components=[p,p]),key)
    p['points'][0][2]=.065
    with pytest.raises(RuntimeError):ht.reviewed_return_index(g,ht.component_key(p))


def test_aligned_resume_requires_explicit_review(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,'argv',['bottle_pick','--high-table','--grasp-generator','graspgenx',
                         '--motion-planner','curobo','--resume-at-grasp',str(tmp_path),'--speed','9','--execute'])
    monkeypatch.setattr(bp,'require_desktop_closed',lambda:pytest.fail('reached hardware setup'))
    with pytest.raises(SystemExit) as ex:
        bp.main()
    assert ex.value.code==2


def test_near_resume_requires_explicit_review(tmp_path,monkeypatch):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(tmp_path/'s'))
        monkeypatch.setattr(sys,'argv',['bottle_pick','--high-table','--high-table-gpu-socket',str(tmp_path/'s'),
                           '--grasp-generator','graspgenx','--motion-planner','curobo','--resume-at-pregrasp',
                           str(tmp_path),'--speed','9','--execute'])
        monkeypatch.setattr(bp,'require_desktop_closed',lambda:pytest.fail('reached hardware setup'))
        with pytest.raises(SystemExit) as ex:
            bp.main()
        assert ex.value.code==2



def test_gpu_curve_follows_points_not_straight_chord():
    start=np.zeros(6)
    goal=np.array([3.,0.,0.,0.,0.,0.])
    path=np.linspace(start,goal,3)
    wp=dict(name='pregrasp',trajectory_deg=path,joint_deg=goal)
    path[1,3]=.65
    np.testing.assert_array_equal(link.checked_curve(wp,start,start,False),path)
    path[1,3]=bp.PATH_TOLERANCE_DEG+.001
    np.testing.assert_array_equal(link.checked_curve(wp,start,start,False),path)
    path[1,3]=6.
    with pytest.raises(RuntimeError,match='采样不连续'):
        link.checked_curve(wp,start,start,False)


def test_shifted_start_must_preserve_path_continuity():
    path=np.array([[0.,0.,0.,0.,0.,0.],[1.,0.,0.,.92,0.,0.],[4.,0.,0.,0.,0.,0.]])
    link._check_stream_shape(path)
    path[0,3]=-.2
    link._check_stream_shape(path)
    path[0,3]=-5.
    with pytest.raises(RuntimeError,match='采样不连续'):
        link._check_stream_shape(path)
