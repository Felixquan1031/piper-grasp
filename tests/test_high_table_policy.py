"""One-run approach verification and measured clearances. No hardware access."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples/piper_samples'))
import bottle_high_table_geometry as geo
import high_table_gpu as link
import bottle_high_table as high
import bottle_pick as bp


def test_collision_sentinel_is_not_a_measured_penetration_depth():
    assert geo.gap_text(-1.) == '模型相交'
    assert geo.gap_text(.004957) == '4.957 mm'
    assert geo.gap_text(np.nan) == '距离无效'


def reviewed_plan(monkeypatch, execution=True):
    calls = []
    q = np.zeros(6)
    path = np.array([q, q+1, q+2, q+4])
    wp = dict(name='pregrasp', joint_deg=q+4, trajectory_deg=path)
    plan = dict(initial_deg=q, pregrasp_deg=q+4, lift_deg=q, prepare_required=False,
                placement=dict(automatic_release=False, transition_deg=geo.VIEW),
                motion_planner=dict(backend='curobo'), grasp_proposal=dict(generator='graspgenx'),
                approach_route=dict(profile='curobo', waypoints=[wp, dict(name='grasp')]))
    def segment(phase, a, b, *, cancel, empty_opening, via=None, omit_shared_end=False):
        assert omit_shared_end == (via is None)
        calls.append((phase, float(a[0]), float(b[0]), empty_opening))
        if via is not None:
            assert via.tolist() == [(q+2).tolist()]
        return dict(samples=3 if via is None else 6, min_arm_to_patch_mm=11.-a[0])
    c = dict(actual_max_opening_m=.070, planning_object_margin_m=.004)
    scene = SimpleNamespace(g={'radius_m':.03}, c=c, outward_pregrasp=False,
                            camera_requirement=.0075, segment=segment,
                            table=SimpleNamespace(n=np.eye(3), d=np.zeros(3), front=-.4))
    monkeypatch.setattr(link, 'Check', lambda *args: scene)
    monkeypatch.setattr(link, 'fixed_placement', lambda c: plan['placement'])
    monkeypatch.setattr(link, 'fixed_transfer_route', lambda *args: dict(
        waypoints=[{}], target_deg=geo.VIEW, automatic_home=False,
        automatic_retreat=False, automatic_release=False))
    _, reports = link.validate(plan, {'joint_deg':q}, scene.g, [], c, False, lambda:None,
                               for_execution=execution)
    assert [r['samples'] for r in reports] == [9, 9]
    assert len(calls) == 4
    calls.clear()
    return scene, wp, calls


@pytest.mark.parametrize('delta', [0., .1])
def test_live_start_rechecks_only_affected_edges_once(monkeypatch, delta):
    scene, wp, calls = reviewed_plan(monkeypatch)
    q = np.full(6, delta)
    path, reports = link.recheck(scene, wp, q, lambda:None)
    assert np.array_equal(path[0], q)
    assert np.array_equal(path[1:], wp['trajectory_deg'][1:])
    assert calls == ([('pregrasp', delta, 1., width) for width in (.069,.070)] if delta else [])
    for report in reports:
        assert report['reused_samples'] == (6 if delta else 9)
        assert report['min_arm_to_patch_mm'] == 10.
    with pytest.raises(RuntimeError):
        link.recheck(scene, wp, q, lambda:None)


@pytest.mark.parametrize('change', ['path','target','cam','edge','plane','g','width','start',
                                   'shape','host','insert','invalid'])
def test_recheck_rejects_mismatch(monkeypatch, change):
    scene, wp, calls = reviewed_plan(monkeypatch, execution=change!='host')
    start = np.zeros(6)
    if change == 'path': wp['trajectory_deg'][2, 2] += .0001
    if change == 'target': wp['joint_deg'][0] += .0001
    if change == 'cam': scene.camera_requirement += .001
    if change == 'edge': scene.table.front += .005
    if change == 'plane': scene.table.d[1] -= .001
    if change == 'g': scene.g['radius_m'] += .0001
    if change == 'width': scene.c['actual_max_opening_m'] -= .001
    if change == 'start': start[0] = .3
    if change == 'shape': start = np.zeros(1)
    if change == 'insert': wp['name'] = 'grasp'
    if change == 'invalid': start[1] = np.nan
    with pytest.raises(RuntimeError):
        link.recheck(scene, wp, start, lambda:None)
    assert not calls


def test_reuse_still_checks_cancel(monkeypatch):
    scene, wp, calls = reviewed_plan(monkeypatch)
    def stop():
        raise InterruptedError()
    with pytest.raises(InterruptedError):
        link.recheck(scene, wp, np.zeros(6), stop)
    assert not calls


def test_polyline_keeps_interior_collision_and_checks_shared_knots_once():
    scene = object.__new__(geo.Check)
    scene.table = SimpleNamespace(reset=lambda:None, over=np.inf, floor=np.inf)
    scene.g, scene.c = {}, dict(actual_max_opening_m=.07)
    visits = []
    def pose(q, *args, fixed=None):
        visits.append(q[0])
        if q[0] == .75:
            raise RuntimeError('interior collision')
        return .02, None
    scene.pose = pose
    q = np.zeros(6)
    step = np.eye(6)[0]
    with pytest.raises(RuntimeError, match='interior collision'):
        scene.segment('pregrasp', q, q+step, via=[q+.5*step], empty_opening=.069)
    assert visits == [0., .25, .5, .75]


@pytest.mark.parametrize('phase,review,attached,padded,raw,arm,passes', [
    ('lift', True, True, 4., 8., 10., True),
    ('return', True, True, 4.97, 8.97, 10., True),
    ('hold', True, True, 4.94, 8.94, 10., True),
    ('lift', True, True, 3.99, 9., 10., False),
    ('lift', True, True, 4.94, 7.99, 10., False),
    ('lift', True, True, 5., 9., 9.99, False),
    ('lift', False, True, 4.94, 8.94, 10., False),
    ('grasp', True, False, 4.94, 8.94, 10., False),
    ('close', True, False, 4.94, 8.94, 10., False),
    ('hold', True, False, 4.94, 8.94, 10., False),
    ('return', False, True, 5., 9., 10., True),
])
def test_review_dual_distances_only_while_carrying(monkeypatch, phase, review, attached,
                                                    padded, raw, arm, passes):
    scene = object.__new__(geo.Check)
    scene.patches, scene.patch_keys = [object()], ['measured']
    scene.held_bottle = SimpleNamespace(setTransform=lambda t:None)
    scene.legacy_lift_index, scene.patch_physical = None, np.inf
    scene.reviewed_low = {0} if review else set()
    monkeypatch.setattr(geo.fcl, 'distance',
                        lambda obj,p: (raw if obj is scene.held_bottle else padded)/1000.)
    args = (SimpleNamespace(can=object()), phase, [0]*6, arm/1000., attached, object())
    if passes:
        scene.check_patches(*args)
    else:
        with pytest.raises(RuntimeError, match='凸起余量不足.*关节'):
            scene.check_patches(*args)


@pytest.mark.parametrize('case', ['pass', 'collision', 'drift', 'preview'])
def test_measured_grasp_checked_once_before_closing(monkeypatch, tmp_path, case):
    events = []
    q = np.zeros(6)
    c, g = bp.load_config(bp.CONFIG), dict(radius_m=.029)
    arm = SimpleNamespace(run=tmp_path, speed=9, cancel_check=lambda:None,
        camera_source=SimpleNamespace(frame=lambda:None),
        state=lambda **kw:dict(joints_mdeg=[0]*6),
        table_task=None)
    closure = [dict(checked=True)]
    lift = dict(lift_deg=q.tolist(), T_flange_object=np.eye(4).tolist())
    before = object()
    def audit(actual, closed, route, cancel):
        assert closed is closure and route is lift and np.array_equal(actual,q)
        events.append('mesh')
        if case=='collision':
            raise RuntimeError('collision')
        return []
    def verify(*args):
        events.append('verify')
        return before, q+(.2 if case=='drift' else 0.), {}
    def close(*args):
        assert np.array_equal(args[1],q)
        events.append('close')
        return 62., {}
    def execute(*args):
        assert args[1] is before and args[-1] is lift
        events.append('lift')
        return {}, {}, np.array([0.,0.,.04]), []
    scene = SimpleNamespace(g=g,c=c,check_loaded_route=audit,
                            loaded=lambda *args:(lift,events.append('preview') or []))
    monkeypatch.setattr(high, 'verify_stationary', verify)
    monkeypatch.setattr(bp, 'check_closure_geometry', lambda *args:events.append('sweep') or closure)
    monkeypatch.setattr(bp, 'plan_guarded_lift', lambda *args:events.append('plan') or lift)
    monkeypatch.setattr(bp, 'close_bottle_continuous', close)
    monkeypatch.setattr(bp, 'lift_bottle_direct', execute)
    monkeypatch.setattr(bp, 'transfer_behind_and_release',
                        lambda *a,**kw:dict(status='bottle_held_at_transition'))
    monkeypatch.setattr(bp, 'publish', lambda *a,**kw:None)
    monkeypatch.setattr(bp, 'save_frame', lambda *a,**kw:None)
    def run():
        high.finish_aligned(arm,c,dict(geometry=g,cap_dims=[1,2]),q,dict(placement={}),scene,case!='preview')
    if case in ('collision','drift'):
        with pytest.raises(RuntimeError, match='collision|闭爪前关节位置变化'):
            run()
        assert 'close' not in events and 'lift' not in events
    elif case=='preview':
        run()
        assert events == ['preview','verify']
    else:
        run()
        assert events == ['sweep','plan','mesh','verify','close','lift']


def test_gpu_seam_and_final_point_are_each_checked_once_per_opening():
    scene=object.__new__(geo.Check)
    scene.table=SimpleNamespace(reset=lambda:None,over=np.inf,floor=np.inf)
    scene.g,scene.c={},dict(actual_max_opening_m=.07)
    scene.outward_pregrasp=False
    visits=[]
    def pose(q,phase,width,*args,fixed):
        visits.append((width,float(q[0])))
        return .02,None
    scene.pose=pose
    path=np.zeros((4,6))
    path[:,0]=[0,.5,.75,1.]
    link._approach_checks(scene,'pregrasp',path,lambda:None)
    assert visits==[(width,point) for width in [.069,.07] for point in [0,.25,.5,.75,1.]]


def test_unchanged_patch_distance_cached_only_without_attachment(monkeypatch):
    scene=object.__new__(geo.Check)
    scene.patches,scene.patch_keys=[object()],['one']
    scene.reviewed_low=set()
    scene.legacy_lift_index=None
    calls=[]
    monkeypatch.setattr(geo.fcl,'distance',lambda *a:calls.append(1) or .02)
    fixed={}
    for moving in [False,False,True,True]:
        scene.check_patches(SimpleNamespace(can=object()),'lift' if moving else 'grasp',
                            [0]*6,.01,moving,None,fixed=fixed)
    assert len(calls)==3
