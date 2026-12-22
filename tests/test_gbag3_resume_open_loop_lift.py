import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag3_resume_open_loop_lift as task


def test_stable_direct_hold_is_state_check_not_visual_grasp_proof():
    class Arm:
        def __init__(self):self.index=0
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            row={'opening_mm':.8,'effort_nm':.10,'enabled':True,'status_code':64,
                 'timestamp_s':100+self.index*.05}
            self.index+=1;return row
        def wait(self,*args):pass
    c={'closed_feedback_mm':-.6,'force_limit_nm':.22,
       'close_instant_force_limit_nm':.35,'close_force_trip_samples':3}
    width,rows=task.stable_held_gripper(Arm(),np.zeros(6),.8,c)
    assert width==pytest.approx(.8) and len(rows)==10


@pytest.mark.parametrize('joint,opening,effort',[(.4,.8,.1),(0,2.,.1),(0,.8,.36)])
def test_open_loop_resume_rejects_changed_or_unsafe_hold(joint,opening,effort):
    class Arm:
        def state(self):return {'joints_mdeg':[joint*1000]*6}
        def grip(self):return {'opening_mm':opening,'effort_nm':effort,'enabled':True,
                               'status_code':64,'timestamp_s':100.}
        def wait(self,*args):pass
    c={'closed_feedback_mm':-.6,'force_limit_nm':.22,
       'close_instant_force_limit_nm':.35,'close_force_trip_samples':3}
    with pytest.raises(RuntimeError):task.stable_held_gripper(Arm(),np.zeros(6),.8,c)


def test_source_must_be_exact_first_lift_stop_and_all_remaining_legs_are_rechecked(
        monkeypatch,tmp_path):
    monkeypatch.setattr(task.common,'ROOT',tmp_path)
    source=tmp_path/'results/user_samples/source';source.mkdir(parents=True)
    (source/'ERROR.json').write_text(json.dumps({'error':task.LIFT_FAILURE,
        'vision':{'stage':'lift_candidate_verification'}}))
    (source/'stop_hold.json').write_text(json.dumps({
        'arm_hold_sent':True,'gripper_hold_sent':True}))
    (source/'contact.json').write_text(json.dumps({
        'status':'direct_close_settled','opening_feedback_mm':.8}))
    plan={'lift_deg':[[0]*6,[1]*6],'transfer_waypoints_deg':[[2]*6],
          'place_deg':[3]*6,'release_tilt':{'waypoints_deg':[[4]*6,[5]*6]}}
    (source/'plan.json').write_text(json.dumps(plan));(source/'geometry.json').write_text('{}')
    np.savez(source/'before_lift.npz',joint_deg=np.zeros(6))
    np.savez(source/'lifted.npz',joint_deg=np.zeros(6))
    monkeypatch.setattr(task.gbag,'model_pose',lambda *args:np.eye(4))
    paths=[]
    class Scene:
        def __init__(self,*args):pass
        def swept(self,**kwargs):return self
        def path(self,a,b,opening,cancel,**kwargs):paths.append(np.asarray(b).tolist())
    monkeypatch.setattr(task.gbag,'BagScene',Scene)
    _,_,_,_,_,_,remaining=task.load_source(source,{})
    assert remaining==[[1.]*6]
    assert paths==[[1.]*6,[2.]*6,[3.]*6,[4.]*6,[5.]*6]
    (source/'resume_open_loop_lift_claim.json').write_text('{}')
    with pytest.raises(RuntimeError,match='禁止重放'):task.load_source(source,{})
