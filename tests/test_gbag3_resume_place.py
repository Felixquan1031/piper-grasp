import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag3_resume_place as task


def trial():
    return {'status':'trial_lift_complete_awaiting_operator', 'released':False,
            'transferred':False, 'actual_joint_deg':[0.]*6,
            'gripper':{'opening_mm':13.5}}


def test_valid_confirmable_trial_pose():
    task.require_trial_state(np.zeros(6),trial(),
        {'enabled':True,'opening_mm':13.5,'effort_nm':-.15})


def test_single_nonhard_effort_peak_uses_window_not_one_sample():
    task.require_trial_state(np.zeros(6),trial(),
        {'enabled':True,'opening_mm':13.5,'effort_nm':-.328})
    with pytest.raises(RuntimeError,match='硬上限'):
        task.require_trial_state(np.zeros(6),trial(),
            {'enabled':True,'opening_mm':13.5,'effort_nm':-.351})


@pytest.mark.parametrize('change', ['moved','released','transferred','incomplete','slip'])
def test_stale_or_unheld_trial_cannot_resume(change):
    record=trial();q=np.zeros(6)
    grip={'enabled':True,'opening_mm':13.5,'effort_nm':-.15}
    if change=='moved':q[0]=1.
    elif change=='incomplete':record['status']='trial_path_checked'
    elif change=='slip':grip['opening_mm']=16.
    else:record[change]=True
    with pytest.raises(RuntimeError):task.require_trial_state(q,record,grip)


def test_no_motion_without_operator_confirmation(tmp_path):
    with pytest.raises(RuntimeError,match='操作者确认'):
        task.run_resume(None,None,{}, {},trial(),' ',True,tmp_path/'claim')


def test_resume_plans_complete_carry_before_release(monkeypatch):
    calls=[]
    class Scene:
        def __init__(self,*args):pass
        def swept(self,**kwargs):return self
        def path(self,*args,**kwargs):calls.append(('carry_path',kwargs))
    monkeypatch.setattr(task.gbag,'BagScene',Scene)
    monkeypatch.setattr(task.gbag,'configured_waypoints',lambda c:[np.ones(6),None])
    monkeypatch.setattr(task.tabletop,'plan',lambda *args:calls.append(('release',{})) or {'target_deg':[2.]*6})
    result=task.plan_resume(np.zeros(6),{}, {},np.eye(4))
    assert calls==[('carry_path',{'attached':True,'contact':True}),('release',{})]
    assert result['repeat_trial_lift'] is False
    assert result['speed_percent']==20


def test_collision_failure_never_plans_release(monkeypatch):
    class Scene:
        def __init__(self,*args):pass
        def swept(self,**kwargs):return self
        def path(self,*args,**kwargs):raise RuntimeError('collision')
    monkeypatch.setattr(task.gbag,'BagScene',Scene)
    monkeypatch.setattr(task.gbag,'configured_waypoints',lambda c:[np.ones(6),None])
    monkeypatch.setattr(task.tabletop,'plan',lambda *args:pytest.fail('collision must block continuation'))
    with pytest.raises(RuntimeError,match='collision'):task.plan_resume(np.zeros(6),{}, {},np.eye(4))
