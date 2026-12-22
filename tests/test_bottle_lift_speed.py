"""The bottle lift speed is scoped to lifting; no device access."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick


def test_default_bottle_lift_speed_is_nine_percent():
    assert pick.configured_lift_speed({})==9
    assert pick.load_config(pick.CONFIG)['lift_speed_percent']==9


@pytest.mark.parametrize('speed',[0,19,True,9.0,'9',None])
def test_invalid_lift_speed_is_rejected(speed):
    with pytest.raises(ValueError,match='水瓶抬升速度'):
        pick.configured_lift_speed({'lift_speed_percent':speed})


@pytest.mark.parametrize('previous_speed',[18,5])
@pytest.mark.parametrize('lift_failure',[False,True])
def test_grasp_cycle_slows_only_lift_and_restores_speed_on_failure(
        monkeypatch,tmp_path,previous_speed,lift_failure):
    stages=[];q=np.zeros(6)
    arm=SimpleNamespace(run=tmp_path,speed=previous_speed,cancel_check=lambda:None,
                        state=lambda **kw:{'joints_mdeg':[0]*6},grip=lambda:{})
    monkeypatch.setattr(pick,'check_closure_geometry',lambda *a,**kw:[])
    monkeypatch.setattr(pick,'model_pose',lambda *a:np.eye(4))
    monkeypatch.setattr(pick,'object_transform',lambda *a:np.eye(4))
    monkeypatch.setattr(pick,'solve_ik',lambda *a:q.copy())
    monkeypatch.setattr(pick,'plan_guarded_lift',lambda *a,**kw:{'lift_deg':q.tolist()})
    monkeypatch.setattr(pick,'publish',lambda *a,**kw:None)
    def close(*args):
        stages.append(('close',arm.speed));return 62.,{}
    def lift(*args):
        stages.append(('lift',arm.speed))
        if lift_failure:raise RuntimeError('lift failed')
        return {},{},np.array([0.,0.,.04]),[]
    def transfer(*args,**kwargs):
        stages.append(('transfer',arm.speed));return {'completed':True}
    monkeypatch.setattr(pick,'close_bottle_continuous',close)
    monkeypatch.setattr(pick,'lift_bottle_direct',lift)
    monkeypatch.setattr(pick,'transfer_behind_and_release',transfer)
    config=pick.load_config(pick.CONFIG)
    if lift_failure:
        with pytest.raises(RuntimeError,match='lift failed'):
            pick.execute_grasp(arm,{},q,{'radius_m':.028},config,continuous=True,transfer_release=True)
    else:
        pick.execute_grasp(arm,{},q,{'radius_m':.028},config,continuous=True,transfer_release=True)
    expected=[('close',previous_speed),('lift',min(previous_speed,9))]
    if not lift_failure:expected.append(('transfer',previous_speed))
    assert stages==expected
    assert arm.speed==previous_speed


@pytest.mark.parametrize('fails',[False,True])
def test_direct_lift_skips_endpoint_settle_and_restores_setting(monkeypatch,tmp_path,fails):
    q=np.zeros(6)
    target=np.array([40.,0.,0.,0.,0.,0.])
    def pose(joints,*args):
        value=np.eye(4);value[2,3]=np.asarray(joints)[0]/1000
        return value
    monkeypatch.setattr(pick,'model_pose',pose)
    arm=SimpleNamespace(run=tmp_path,pose_guard=None,motion_guard=None,
        endpoint_settle_check=True,cancel_check=lambda:None,event=lambda *a,**kw:None,
        state=lambda **kw:{'joints_mdeg':np.rint(q*1000).astype(int).tolist()})
    def go(joints,**kwargs):
        assert arm.endpoint_settle_check is False
        assert kwargs['retry_stopped_short'] is False
        if fails:raise RuntimeError('motion failed')
        q[:]=joints
    arm.go=go
    route={'T_flange_object':np.eye(4).tolist(),
           'waypoints':[{'name':'endpoint_lift','joint_deg':target.tolist(),
                         'minimum_support_clearance_m':0.}],
           'lift_deg':target.tolist()}
    config={'bottle_motion_profile':'endpoint','lift_m':.04}
    if fails:
        with pytest.raises(RuntimeError,match='motion failed'):
            pick.lift_bottle_direct(arm,None,np.zeros(6),67.,{},config,route)
    else:
        pick.lift_bottle_direct(arm,None,np.zeros(6),67.,{},config,route)
    assert arm.endpoint_settle_check is True
    assert arm.pose_guard is None and arm.motion_guard is None
