"""Optional file-only regression on the 2026-12-14 GraspGenX/cuRobo logs."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples/piper_samples'))
import bottle_pick as bp
import bottle_high_table_start as ht
import high_table_gpu as link
from bottle_high_table_geometry import (Check, component_key, near_table_rows,
                                         read_frame, small_low_patch)


def recorded(tag):
    for folder in (ROOT/'results/go2_gpu_link/jetson'/tag,
                   ROOT/'results/user_samples'/f'20261214_{tag}_bottle'):
        if folder.is_dir():
            return folder
    pytest.skip(f'未存档 {tag}，无法回放')


def read(path):
    return json.loads(path.read_text())


def confirmed_scene():
    folder = recorded('143631')
    assert read(folder/'secondary/single_bottle_review.json')['operator_confirmed'] is True
    assert (folder/'secondary/reviewed_edges.json').exists()
    g = read(folder/'geometry.json')
    g['reviewed_low_patches'] = [component_key(p) for p in g['surface_components']
                                 if small_low_patch(g,p)]
    assert len(g['reviewed_low_patches']) >= 2
    return g


@pytest.fixture
def recorded_housing(monkeypatch):
    """Reproduce distances logged under the former collision geometry only."""
    import gemini305g_geometry as housing
    monkeypatch.setattr(housing, 'CENTER_M', (0., 0., -.018))
    monkeypatch.setattr(housing, 'SIZE_M', (.048, .048, .046))


@pytest.mark.parametrize('near', [False, True])
def test_previously_commanded_curves_and_clearances(near, recorded_housing):
    run = recorded('143631' if near else '141739')
    folder = run if near else run/'primary'
    stage = 'near' if near else 'primary'
    frame = read_frame((run/'secondary' if near else run)/'observed.npz')
    plan = read(folder/'plan.json')
    g = confirmed_scene() if near else read(folder/'geometry.json')
    rows = [g] if near else read(run/'measured.json')['frames']
    c = ht.ht.config_for_resume(bp.load_config(bp.CONFIG))
    scene, checks = link.validate(plan,frame,g,rows,c,near,lambda:None,for_execution=True)
    reference = read(folder/'high_table_audit.json')['checks']
    assert len(checks) == len(reference)
    for now, old in zip(checks, reference):
        assert now['phase'] == old['phase']
        for k, v in old.items():
            if k.startswith('min_'):
                assert now[k] == pytest.approx(v, abs=.001)
    for wp in plan['approach_route']['waypoints'][:2 if near else 1]:
        actual = read(run/f"gpu_{stage}_{wp['name']}.json")
        path, rows = link.recheck(scene,wp,np.array(actual['trajectory_deg'][0]),lambda:None)
        assert np.array_equal(path,actual['trajectory_deg'])
        assert all(row['reused_samples'] > 0 for row in rows)


def test_recorded_close_lift_and_return(recorded_housing):
    g = confirmed_scene()
    c = ht.ht.config_for_resume(bp.load_config(bp.CONFIG))
    scene = Check(g,c,near_table_rows(g))
    evidence = read(recorded('144308')/'lift_plan.json')
    lift, report = scene.loaded(evidence['start_deg'])
    assert np.allclose(lift['lift_deg'],evidence['lift_deg'],rtol=0,atol=.001)
    assert [r['phase'] for r in report] == ['close','lift','return']
    assert 4 <= report[-1]['min_padded_bottle_to_patch_mm'] < 5
    attachment = np.array(evidence['T_flange_object'])
    count = 0
    for tag, phase in (('144308','lift'),('144547','lift'),('144807','return')):
        for line in (recorded(tag)/'joint_stream.jsonl').read_text().splitlines():
            q = np.array(json.loads(line)['actual_mdeg'])/1000
            scene.pose(q, phase, 2*g['radius_m'], attachment)
            count += 1
    assert count == 459


def test_current_camera_rejects_old_grasp_and_accepts_replanned_route():
    run = recorded('143631')
    frame = read_frame(run/'secondary/observed.npz')
    g = confirmed_scene()
    c = ht.ht.config_for_resume(bp.load_config(bp.CONFIG))
    with pytest.raises(RuntimeError, match='相机与瓶身余量不足'):
        link.validate(read(run/'plan.json'),frame,g,[],c,True,lambda:None)
    # Saved cuRobo output using the new housing and the same GraspGenX proposals.
    plan = read(ROOT/'tests/fixtures/go2_143631_replan.json')
    _, checks = link.validate(plan,frame,g,[],c,True,lambda:None)
    assert {r['phase'] for r in checks} == {'pregrasp','grasp','close','lift','return'}
    assert min(r['min_camera_to_padded_bottle_mm'] for r in checks) == pytest.approx(8.265,abs=.002)


def test_current_camera_replays_original_view_to_pregrasp():
    run = recorded('141739')
    frame = read_frame(run/'observed.npz')
    c = ht.ht.config_for_resume(bp.load_config(bp.CONFIG))
    _, checks = link.validate(read(run/'primary/plan.json'),frame,read(run/'primary/geometry.json'),
                              read(run/'measured.json')['frames'],c,False,lambda:None)
    assert min(r['min_camera_to_padded_bottle_mm'] for r in checks) == pytest.approx(64.646,abs=.002)


def test_last_near_scene_is_obstructed_at_the_finger_not_camera():
    from bottle_high_table_geometry import ArmPatchClearanceError, LOW
    run = recorded('174123')
    g = read(run/'secondary/secondary.json')['geometry']
    q = read_frame(run/'secondary/observed.npz')['joint_deg']
    c = ht.ht.config_for_resume(bp.load_config(bp.CONFIG))
    scene = Check(g,c,near_table_rows(g))
    with pytest.raises(ArmPatchClearanceError,match=r'7\.870 mm.*link7.*点集 6') as ex:
        scene.pose(q,'pregrasp',LOW)
    np.testing.assert_array_equal(ex.value.q,q)
    assert scene.scene._check_camera(q)[1] > c['planning_camera_clearance_m']
