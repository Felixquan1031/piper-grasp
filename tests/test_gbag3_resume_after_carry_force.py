import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag3_resume_after_carry_force as task


def test_closest_leg_finds_middle_of_certified_segment():
    nodes=np.array([[0.,0,0,0,0,0],[1.,1,0,0,0,0],[11.,1,0,0,0,0]])
    index,fraction,projected=task.closest_leg([3.,1.1,0,0,0,0],nodes,.2)
    assert index==1 and fraction==pytest.approx(.2)
    assert np.allclose(projected,[3.,1,0,0,0,0])
    with pytest.raises(RuntimeError,match='不在.*路径'):
        task.closest_leg([3.,2.,0,0,0,0],nodes,.2)


def test_stable_hold_ignores_effort_but_keeps_closed_driver_feedback(monkeypatch):
    clock=[0.]
    monkeypatch.setattr(task.time,'monotonic',lambda:clock[0])
    class Arm:
        def __init__(self):self.index=0
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            row={'opening_mm':.7,'effort_nm':-9.,'enabled':True,
                 'status_code':64,'timestamp_s':100+self.index*.05}
            self.index+=1;return row
        def wait(self,seconds):clock[0]+=seconds
    q,width,rows=task.stable_hold(Arm(),{
        'closed_feedback_mm':-.6},4.5)
    assert np.allclose(q,0) and width==pytest.approx(.7) and len(rows)==10


@pytest.mark.parametrize('opening,enabled,status',[(6.,True,64),(.7,False,64),(.7,True,65)])
def test_stable_hold_rejects_open_or_faulted_gripper(monkeypatch,opening,enabled,status):
    clock=[0.]
    monkeypatch.setattr(task.time,'monotonic',lambda:clock[0])
    class Arm:
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):return {'opening_mm':opening,'effort_nm':0.,'enabled':enabled,
                               'status_code':status,'timestamp_s':100.}
        def wait(self,seconds):clock[0]+=seconds
    with pytest.raises(RuntimeError,match='夹爪'):
        task.stable_hold(Arm(),{'closed_feedback_mm':-.6},4.5)
