"""Regression tests for the file-only high-table comparison. No hardware or GPU."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import go2_offline_compare as replay


def test_kinematics_preserves_measured_lift(monkeypatch):
    b = replay.bp
    q = np.zeros(6)
    model = replay.ReplayGeometry(None, {'robot_model': {}}, {'lift_m': .04})
    monkeypatch.setattr(b, 'model_pose', lambda *_: np.eye(4))
    monkeypatch.setattr(b, 'object_transform', lambda _: np.eye(4))
    monkeypatch.setattr(b, 'attached_bottle_table_clearance', lambda *_: 0.)
    targets = []
    monkeypatch.setattr(b, 'solve_ik', lambda t, *_: targets.append(t[:3, 3]) or q)
    normal = np.array([.2, 0, np.sqrt(.96)])
    geom = dict(lift_along_table_normal=True, surface_groups_verified=3, table={'normal': normal})
    model.lift_ik(q, geom)
    model.lift_ik(q, {})
    np.testing.assert_allclose(targets, [normal * .04, [0., 0., .04]])
    with pytest.raises(RuntimeError):
        model.lift_ik(q, dict(geom, surface_groups_verified=1))


def test_local_selection_preserves_original_ids_and_strict_limits(tmp_path, monkeypatch):
    def candidate(i, a, b):
        return dict(index=i, pregrasp_reachable=True, grasp_reachable=True,
                    pregrasp_deg=[a]*6, grasp_deg=[b]*6)
    rows = [candidate(0, 10, 11), candidate(1, 8, 18), candidate(2, 9.9, 17)]
    monkeypatch.setattr(replay.cu.CuroboClient, 'filter', lambda *args: {'candidates': rows})
    picked = replay.LocalClient(tmp_path).filter(np.zeros(6), {}, {}, [], {}, None, 0)
    assert [r['index'] for r in picked['candidates']] == [2]
    assert replay.read(tmp_path / 'curobo/before_local_filter.json')['candidates'] == rows


def test_audit_checks_interior_points_and_skips_unobserved_grasp(monkeypatch):
    # Replay and production must agree on the actual controller envelope.
    link=replay.high_table_gpu
    visits=[]
    class FakeScene:
        def segment(self, phase, a, b, *, empty_opening, cancel, via=None, omit_shared_end=False):
            assert omit_shared_end == (via is None)
            visits.append((phase, b[0], empty_opening))
            return {'samples':2}
    scene=FakeScene()
    scene.c={'actual_max_opening_m':.07}
    monkeypatch.setattr(link,'Check',lambda *_:scene)
    monkeypatch.setattr(link,'fixed_transfer_route',lambda *_:dict(
        waypoints=[{}],target_deg=link.VIEW,automatic_home=False,automatic_retreat=False,
        automatic_release=False))
    q=np.zeros(6)
    path=np.array([q,q+3,q+4])
    plan=dict(prepare_required=False,initial_deg=q,pregrasp_deg=q+4,
              motion_planner={'backend':'curobo'},grasp_proposal={'generator':'graspgenx'},
              placement=dict(automatic_release=False,transition_deg=link.VIEW),lift_deg=q,
              approach_route={'profile':'curobo','waypoints':[
                  dict(name='pregrasp',joint_deg=q+4,trajectory_deg=path),dict(name='grasp')]})
    replay.audit(plan,{'joint_deg':q},{},scene.c,[],False,[])
    assert {w for name,x,w in visits if x==3}=={.069,.07}
    assert all(name=='pregrasp' for name,x,w in visits)
    path[1]=q+11
    with pytest.raises(RuntimeError,match='采样不连续'):
        replay.audit(plan,{'joint_deg':q},{},scene.c,[],False,[])


def test_retry_excludes_only_the_failed_pose(tmp_path, monkeypatch):
    received = []
    def accepted(*args, exclude):
        received.append(list(exclude))
        return {'status': 'passed'}
    monkeypatch.setattr(replay, 'gpu', accepted)
    replay.write_json(tmp_path/'rescore/candidate.json', {'grasp_proposal':dict(model_index=14,symmetric_roll=True)})
    results = list(replay.retry('200148', tmp_path, {'stopped_at':'high_table_audit'}))
    assert received == [[(14, True)]] and results == [{'status':'passed'}]
    assert not list(replay.retry('200148', tmp_path, {'stopped_at':'inference'}))



def test_two_commands_use_current_view_without_a_journal():
    import go2_bottle_once as once
    observe=once.command('/offline','observe')
    grasp=once.command('/offline','grasp')
    assert '--arm-only-view' in observe and '--prepare-empty-gripper' not in observe
    assert '--prepare-empty-gripper' in grasp and '--gpu-view-reference' not in grasp
    assert '--high-table-look-lift-speed' not in observe
    for args,stage,speed in ((observe,'observe','7'),(grasp,'grasp','15')):
        assert args[args.index('--stage')+1]==stage
        assert args[args.index('--speed')+1]==speed
        assert args[args.index('--grasp-generator')+1]=='graspgenx'
        assert args[args.index('--motion-planner')+1]=='curobo'
    approach = int(grasp[grasp.index('--speed')+1])
    returning = int(grasp[grasp.index('--high-table-return-speed')+1])
    secondary = int(grasp[grasp.index('--high-table-look-lift-speed')+1])
    original = replay.bp.load_config(replay.bp.CONFIG)
    config = replay.ht.configuration(original, approach, return_speed=returning,
                                     look_lift_speed=secondary)
    assert config['bottle_transfer']['speed_percent'] == 15
    assert config['lift_speed_percent'] == 13
    assert config['bottle_active_perception']['speed_percent'] == 13
    assert original['lift_speed_percent'] == 9
    assert original['bottle_active_perception']['speed_percent'] == 9


@pytest.mark.parametrize('secondary', [0, 16, True, 12.5])
def test_look_lift_speed_respects_current_joint_speed(secondary):
    with pytest.raises(RuntimeError, match='补拍和抬升'):
        replay.ht.configuration(replay.bp.load_config(replay.bp.CONFIG), 15,
                                look_lift_speed=secondary)


def test_view_ranking_retains_every_gpu_candidate_including_large_joint_changes(monkeypatch,tmp_path):
    import go2_gpu_host as host
    indices=[dict(index=i,pregrasp_deg=np.full(6,30.)) for i in range(4)]
    candidates=[dict(pitch_deg=v) for v in (15.,0.,0.,5.)]
    monkeypatch.setattr(host.cu.CuroboClient,'filter',lambda *args:dict(candidates=indices))
    result=host.ViewPreference(tmp_path).filter(None,{},dict(preferred_grasp_pitch_deg=0.),
                                               candidates,None,None,None)
    assert [v['index'] for v in result['candidates']]==[1,2,3,0]
