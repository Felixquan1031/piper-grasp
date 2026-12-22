"""Failed empty grasp reset and stationary zero gate, without device access."""
import contextlib
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_resume_release as reset


def zero_arm(monkeypatch,case='valid'):
    clock=SimpleNamespace(t=0.)
    monkeypatch.setattr(reset.time,'monotonic',lambda:clock.t)
    def state():
        q=[0,-20,20,0,0,0]
        if case=='not_zero':q[3]=400
        return {'joints_mdeg':q,'motion_status':int(case=='moving'),
                'timestamps':[100. if case=='stale' else 100.+clock.t]*3}
    return SimpleNamespace(state=state,cancel_check=lambda:None,
        wait=lambda dt:setattr(clock,'t',clock.t+dt)),clock


def test_zero_check_requires_fresh_stationary_window_and_tolerates_small_encoder_boundary(monkeypatch):
    arm,clock=zero_arm(monkeypatch)
    q=reset.verify_stationary_zero(arm)
    assert q.tolist()==[0,-.02,.02,0,0,0]
    assert .4<=clock.t<1.


@pytest.mark.parametrize('case',['not_zero','moving','stale'])
def test_bad_zero_state_never_passes(monkeypatch,case):
    arm,_=zero_arm(monkeypatch,case)
    with pytest.raises(RuntimeError):reset.verify_stationary_zero(arm)


def recorded_source():
    path=ROOT/'results/user_samples/20260930_160220_bottle'
    if not (path/'gripper_close_failure.json').exists():pytest.skip('recorded failed close unavailable')
    return reset.load_failed_close_reset(path)


def test_recorded_failed_close_has_complete_checked_reverse_and_zero_path():
    source=recorded_source();q=np.array(source['motion']['actual_deg'])
    plan=reset.plan_failed_close_reset(q,source['failure']['last_feedback'],source,
                                      reset.bottle.load_config(reset.bottle.CONFIG))
    assert len(plan['waypoints'])==10
    assert plan['waypoints'][-1]['joint_deg']==[0]*6
    assert plan['minimum_reverse_finger_table_clearance_m']>=.040
    assert plan['stationary_object']['planning_object_margin_m']>=.004
    assert plan['motion_commanded'] is False


@pytest.mark.parametrize('change',['pose','opening','force','disabled'])
def test_reset_rejects_changed_or_loaded_grasp_state(change):
    source=recorded_source();q=np.array(source['motion']['actual_deg'])
    grip=copy.deepcopy(source['failure']['last_feedback'])
    if change=='pose':q[1]+=1.
    if change=='opening':grip['opening_mm']+=2.
    if change=='force':grip['effort_nm']=.23
    if change=='disabled':grip['enabled']=False
    with pytest.raises(RuntimeError):reset.verify_failed_close_reset_state(q,grip,source)


@pytest.mark.parametrize('change',['contact','lift','centering'])
def test_source_that_may_hold_bottle_cannot_be_reset_as_empty(tmp_path,monkeypatch,change):
    original=recorded_source()
    monkeypatch.setattr(reset.bottle,'load_resume_evidence',lambda path:(
        original['geometry'],original['plan'],original['motion'],original['failure'],{}))
    commands=[{'phase':'continuous_closing','effort_mNm':200}]
    if change=='contact':(tmp_path/'contact.json').write_text('{}')
    if change=='lift':(tmp_path/'lift_plan.json').write_text('{}')
    if change=='centering':commands.append({'phase':'centering_close','effort_mNm':620})
    (tmp_path/'gripper_close_commands.jsonl').write_text('\n'.join(json.dumps(row) for row in commands))
    with pytest.raises(RuntimeError):reset.load_failed_close_reset(tmp_path)


def test_require_zero_does_not_move_from_observation(tmp_path,monkeypatch):
    q=reset.bottle.load_config(reset.bottle.CONFIG)['observe_joint_deg']
    class Arm:
        @contextlib.contextmanager
        def connection(self):yield
        def state(self):return {'joints_mdeg':np.rint(np.array(q)*1000).tolist()}
        def go(self,*a,**kw):pytest.fail('zero gate must not move')
        def open_empty(self,*a):pytest.fail('zero gate must not actuate gripper')
    monkeypatch.setattr(reset.common,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(reset.common,'check_calibration',lambda:None)
    monkeypatch.setattr(reset.common,'context',lambda name:(None,tmp_path))
    monkeypatch.setattr(reset.bottle,'Controller',lambda *a:Arm())
    failures=[];monkeypatch.setattr(reset.common,'fail',lambda arm,error:failures.append(str(error)))
    result=reset.home_only(SimpleNamespace(config=reset.bottle.CONFIG,execute=True,speed=5,
                                           require_zero_start=True))
    assert result==1 and '不在零位' in failures[0]


def test_reset_rejects_stale_feedback():
    grip=dict(opening_mm=55.8,effort_nm=-.15,enabled=True,timestamp_s=reset.time.time()-1)
    arm=SimpleNamespace(state=lambda:dict(joints_mdeg=[0]*6),grip=lambda:grip)
    with pytest.raises(RuntimeError,match='夹爪反馈过期'):
        reset.common.motion_gripper_feedback(arm)


def test_failed_reset_opens_before_motion_and_claims_source_only_once(tmp_path,monkeypatch):
    source=recorded_source();source['source']=tmp_path
    q=np.array(source['motion']['actual_deg']);steps=[]
    class Arm:
        @contextlib.contextmanager
        def connection(self):yield
        def state(self):return {'joints_mdeg':np.rint(q*1000).tolist()}
        def grip(self):
            return dict(source['failure']['last_feedback'],timestamp_s=reset.time.time())
        def cancel_check(self):pass
        def event(self,*a):pass
        def open_empty(self,*a,**kw):
            assert kw['initial_effort_limit_nm'] is None
            steps.append('open')
    monkeypatch.setattr(reset.common,'require_desktop_closed',lambda:None)
    monkeypatch.setattr(reset.common,'check_calibration',lambda:None)
    monkeypatch.setattr(reset.common,'context',lambda name:(None,tmp_path))
    monkeypatch.setattr(reset.bottle,'Controller',lambda *a:Arm())
    monkeypatch.setattr(reset,'load_failed_close_reset',lambda *a:source)
    monkeypatch.setattr(reset,'plan_failed_close_reset',lambda *a:{'motion_commanded':False})
    def execute(*a):
        assert steps==['open']
        steps.append('home');return {'status':'zero_reached'}
    monkeypatch.setattr(reset,'execute_home',execute)
    failures=[];monkeypatch.setattr(reset.common,'fail',lambda arm,error:failures.append(str(error)))
    args=SimpleNamespace(config=reset.bottle.CONFIG,execute=True,speed=5,
                         failed_close_run=tmp_path,confirm_bottle_on_table=True)
    assert reset.home_only(args)==0 and steps==['open','home']
    assert (tmp_path/'bottle_reset_claim.json').is_file()
    assert reset.home_only(args)==1 and '不重放旧退出路线' in failures[-1]
    assert steps==['open','home']


@pytest.mark.parametrize('args',[
    ['--require-zero-start'],['--failed-close-run','unused'],
    ['--home-only','--failed-close-run','unused'],
    ['--home-only','--require-zero-start','--failed-close-run','unused','--confirm-bottle-on-table']])
def test_reset_cli_rejects_ambiguous_authority_before_connecting(monkeypatch,args):
    monkeypatch.setattr(reset,'home_only',lambda *a:pytest.fail('bad arguments must not connect'))
    with pytest.raises(SystemExit):reset.main(args)
