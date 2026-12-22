"""Offline validation for the precise coordinated-release interruption."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_resume_after_transfer_corridor as continuation
import bottle_resume_release as release
import bottle_pick as bottle


def recorded():
    path=ROOT/'results/user_samples/20260923_135029_bottle'
    if not (path/'ERROR.json').exists():pytest.skip('recorded transfer-corridor fixture unavailable')
    return continuation.load_source(path)


def test_recorded_stop_retains_fixed_release_and_replans_only_remaining_leg():
    source=recorded();config=bottle.load_config(ROOT / "tests/fixtures/bottle_low_v2_config.json")
    plan=continuation.plan_resume(source,source['stopped_deg'],config)
    assert plan['release_deg']==pytest.approx([-149.3,114.305,-112.758,1.547,22.976,0.])
    assert [row['name'] for row in plan['waypoints']]==['basket_release_direct']
    assert plan['waypoints'][0]['execution_profile']=='single_endpoint_then_check'
    assert plan['minimum_support_clearance_m']>.010
    assert [row['name'] for row in plan['home_plan']['waypoints']]==[
        'retreat_raise','direct_home']


def test_recorded_held_feedback_and_small_recorded_stop_pose_are_accepted():
    source=recorded()
    grip={'opening_mm':source['expected_opening_mm'],'effort_nm':-.504,'enabled':True}
    assert continuation.verify_live(source,source['stopped_deg'],grip)==pytest.approx(64.2)
    with pytest.raises(RuntimeError,match='0.4°'):
        continuation.verify_live(source,source['stopped_deg']+[0,.5,0,0,0,0],grip)
    with pytest.raises(RuntimeError,match='夹持反馈'):
        continuation.verify_live(source,source['stopped_deg'],{**grip,'effort_nm':-.1})


@pytest.mark.parametrize('stop_at_transition', [True, False])
def test_fixed_resume_uses_current_image_points_without_replanning_old_route(monkeypatch,stop_at_transition):
    source=recorded();config=bottle.load_config(bottle.CONFIG)
    config['bottle_transfer']['stop_at_observation_transition']=stop_at_transition
    monkeypatch.setattr(release,'check_transfer_pose',lambda *a,**kw:pytest.fail('old release route planned'))
    monkeypatch.setattr(release.common,'segment',lambda *a,**kw:pytest.fail('fixed release path sampled'))
    route=continuation.plan_resume(source,source['stopped_deg'],config)
    assert route['waypoints'][0]['joint_deg']==config['observe_joint_deg']
    if stop_at_transition:
        assert len(route['waypoints'])==1
        assert 'release_deg' not in route and 'home_plan' not in route
    else:
        assert route['waypoints'][1]['joint_deg']==config['placement']['approach_joint_deg']
        assert route['release_deg']==config['placement']['release_joint_deg']
        assert route['release_deg']!=source['release_deg'].tolist()
    assert route['samples_checked']==0 and not route['post_lift_path_planned']
    assert route['hold_contact'] is source['contact']


def test_source_is_not_a_missing_release_pose_failure():
    source=recorded()
    assert source['transfer_plan']['waypoints'][-1]['joint_deg']==pytest.approx(
        source['release_deg'])
    assert source['transfer_plan']['waypoints'][-2]['name']=='clockwise_turn'
    assert np.max(abs(source['stopped_deg']-source['turn_deg']))<.4
