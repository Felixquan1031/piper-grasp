"""gbag3 offline policy checks; never connect to camera or CAN."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT=Path(__file__).resolve().parents[1]
SAMPLES=ROOT/'examples/piper_samples'
sys.path.insert(0,str(SAMPLES))
import gbag


def config():
    return gbag.load_config(SAMPLES/'gbag3_config.json')


def test_gbag3_cli_reports_new_view_exact_target_and_table_return():
    result=subprocess.run([str(ROOT/'gbag3'),'--check-waypoints'],cwd=ROOT,
                          text=True,capture_output=True,timeout=30,check=True)
    report=json.loads(result.stdout)
    assert report['status']=='endpoints_clear'
    assert report['waypoints'][0]['joint_deg']==[-149.3,38.524,-41.311,-4.021,4.231,0.]
    assert np.allclose(report['waypoints'][0]['source_joint_rad'],np.radians(
        [-149.3,38.524,-41.311,-4.021,4.231,0.]))
    assert report['waypoints'][1]['joint_deg']==[-149.3,65.,-100.,0.,0.,0.]
    assert report['release_after_transfer'] is True
    assert report['order']==['observe','grasp','lift','target','raise_clearance','turn_above_table',
                             'above_table','lower_to_table','open','retreat']
    assert report['dynamic_release_requires_live_bag_geometry'] is True
    assert report['table_return']['reference_run']=='20260917_101549_gbag2'
    assert report['observation_route']['status']=='clear'
    assert report['observation_route']['sample_count']==300


def test_all_gbag3_arm_motion_speeds_are_twenty_percent():
    c=config()
    assert [c[key] for key in ('observe_speed_percent','approach_speed_percent',
            'lift_speed_percent','transfer_speed_percent','release_speed_percent')]==[20]*5
    assert c['lift_depth_valid_fraction']==.50
    assert c['approach_j5_max_deg']==55.
    assert c['extended_approach_orientations_deg'][0]==[78.,-58.]
    assert len(gbag.configured_base_approach_rotations(c))==1
    assert gbag.configured_base_grasp_adjustments(c)==[
        (0.,.006,'nominal_contact_center'),
        (.008,.004,'configured_palm_clearance'),
        (-.008,.004,'configured_palm_clearance'),
        (.008,.002,'configured_palm_clearance'),
        (-.008,.002,'configured_palm_clearance')]


@pytest.mark.parametrize('orientations',[[[81,0]],[[0,61]],[[20,10]],
    [[float('nan'),0]],[['bad',0]],'bad'])
def test_extended_approach_orientation_config_is_bounded(tmp_path,orientations):
    c=config();c['extended_approach_orientations_deg']=orientations
    path=tmp_path/'config.json';path.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='扩展提手姿态'):
        gbag.load_config(path)


def test_terminal_cycle_runs_place_before_existing_zero_entry():
    script=SAMPLES/'外卖袋抓取放置回零.sh'
    subprocess.run(['bash','-n',str(script)],check=True)
    text=script.read_text()
    assert 'set -euo pipefail' in text
    assert 'gbag3-cycle" --execute' in text


def test_new_observation_route_is_checked_only_from_zero():
    c=config();plan=gbag.plan_observation_reposition(np.zeros(6),c)
    assert plan['target_deg']==[-149.3,38.524,-41.311,-4.021,4.231,0.]
    assert plan['path_deg'][0]==[0.]*6
    assert plan['path_deg'][-1]==plan['target_deg']
    assert plan['checked_opening_envelope_m']==[0.,.07]
    with pytest.raises(RuntimeError,match='六轴零位'):
        gbag.plan_observation_reposition(np.array([1.,0,0,0,0,0]),c)


def test_j5_faulting_pregrasp_is_rejected_but_replanned_route_is_allowed():
    c=config()
    failed=np.zeros((3,6));failed[:,4]=[65.545,55.143,57.55]
    with pytest.raises(RuntimeError,match='55°'):
        gbag.require_approach_joint_envelope(failed,c)
    replacement=np.zeros((3,6));replacement[:,4]=[49.646,41.793,43.918]
    assert gbag.require_approach_joint_envelope(replacement,c)==55.


def test_finish_at_target_keeps_gripper_closed(monkeypatch,tmp_path):
    c=config();c['hold_seconds']=0;c.pop('table_return');c['release_after_transfer']=False
    calls=[]
    class Arm:
        run=tmp_path;speed=20
        def __init__(self):self.q=np.zeros(6)
        def event(self,*args,**kwargs):pass
        def state(self,**kwargs):
            calls.append(('state',kwargs));return {'joints_mdeg':(self.q*1000).tolist()}
        def grip(self):return {'opening_mm':.7,'effort_nm':.1,'enabled':True}
        def cancel_check(self):pass
        def wait(self,*args):pass
        def open_empty(self,*args,**kwargs):pytest.fail('新流程到位后不得张爪')
    class Scene:
        def swept(self,**kwargs):return self
    def pose(q,*args):
        result=np.eye(4);result[2,3]=np.asarray(q)[1]*.02
        return result
    def move(arm,scene,target,*args,**kwargs):
        arm.q=np.asarray(target,float);calls.append(('move',arm.q.tolist()))
    monkeypatch.setattr(gbag,'model_pose',pose)
    monkeypatch.setattr(gbag,'move_checked',move)
    monkeypatch.setattr(gbag,'verify_lift',lambda *args:{'status':'bag_lift_observed'})
    monkeypatch.setattr(gbag,'publish',lambda *args,**kwargs:None)
    detour=[-100.,80.,-90.,-40.,20.,-30.]
    plan={'lift_deg':[[0.,1.75,0.,0.,0.,0.]],
          'transfer_waypoints_deg':[detour],
          'place_deg':[-150.,63.885,-107.544,0.,0.,0.]}
    result=gbag.finish_after_close(Arm(),{},None,{},plan,c,None,np.zeros(6),.7,Scene())
    assert result['status']=='gbag_target_reached_holding'
    assert result['released'] is False
    assert result['sequence']==['grasp','lift','target','hold']
    assert [row[1] for row in calls if row[0]=='move']==[
        plan['lift_deg'][0],detour,plan['place_deg']]
    assert json.loads((tmp_path/'result.json').read_text())['released'] is False
