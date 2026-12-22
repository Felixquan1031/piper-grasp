import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag
import gbag3_trial_lift as task


def test_trial_target_is_only_twenty_mm_and_preserves_orientation():
    q=np.array([-145.253,130.95,-124.315,-43.494,46.398,-59.918])
    target,start=task.trial_target(q,{})
    finish=gbag.model_pose(target,gbag.guard.CAL['robot_model'])
    assert np.allclose(task.require_trial_arrival(start,finish),[0,0,.02],atol=.0001)
    assert np.max(abs(target-q))<5


@pytest.mark.parametrize('delta', [[0,0,.04],[.002,0,.02],[0,0,-.02]])
def test_trial_rejects_extra_lift_or_sideways_motion(delta):
    finish=np.eye(4);finish[:3,3]=delta
    with pytest.raises(RuntimeError):task.require_trial_arrival(np.eye(4),finish)


def test_source_pose_prevents_repeated_lift():
    with pytest.raises(RuntimeError,match='重复'):
        task.require_source_pose(np.ones(6),{'grasp_deg':[0]*6})


@pytest.mark.parametrize('opening,effort,enabled',[(22,.15,True),(20,.23,True),(20,.01,True),(20,.15,False)])
def test_slip_force_and_enable_guards(opening,effort,enabled):
    with pytest.raises(RuntimeError):
        task.require_grip({'opening_mm':opening,'effort_nm':effort,'enabled':enabled},20)


def test_inward_soft_strap_compression_allowed():
    task.require_grip({'opening_mm':20.5,'effort_nm':-.15,'enabled':True},22.7)


def test_stability_uses_encoder_units_without_relaxing_200um_limit():
    rows=[{'opening_mm':22.9 if i%2 else 23.1,'timestamp_s':10+i*.05,
           'effort_nm':-.15} for i in range(10)]
    c={'contact_min_nm':.09,'contact_max_nm':.18}
    assert task.grip_window_stable(rows,c)
    rows[-1]['opening_mm']=23.101
    assert not task.grip_window_stable(rows,c)


def test_execute_can_only_make_one_lift_and_wait_for_operator(monkeypatch,tmp_path):
    q=np.array([-145.253,130.95,-124.315,-43.494,46.398,-59.918])
    now=[0.];moves=[];checks=[]
    monkeypatch.setattr(task.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(task.common,'save_frame',lambda *args:None)
    class Arm:
        run=tmp_path
        def __init__(self):self.q=q.copy();self.trial_opening=None
        def capture(self):return {},self.q.copy()
        def state(self,**kwargs):return {'joints_mdeg':self.q*1000}
        def grip(self):return {'enabled':True,'opening_mm':20.5,'effort_nm':-.15,'timestamp_s':10+now[0]}
        def wait(self,t):now[0]+=t
        def event(self,*args):pass
        def cancel_check(self):pass
    class Scene:
        def swept(self,**kwargs):return self
        def path(self,*args,**kwargs):checks.append(kwargs)
    class Worker:
        def scene(self,*args):return Scene()
    def move(arm,scene,target,*args):moves.append(target);arm.q=np.asarray(target)
    monkeypatch.setattr(gbag,'move_checked',move)
    result=task.run_trial(Arm(),Worker(),{'contact_min_nm':.09,'contact_max_nm':.18},
                          {},{'grasp_deg':q}, {'final_feedback_mm':22.7},True,tmp_path/'claim.json')
    assert len(moves)==1
    assert checks==[{'attached':False,'contact':True},{'attached':True,'contact':True}]
    assert result['operator_confirmation_required'] is True
    assert result['bag_motion_verified'] is False
    assert result['transferred'] is False
    assert result['released'] is False
    assert (tmp_path/'claim.json').exists()
