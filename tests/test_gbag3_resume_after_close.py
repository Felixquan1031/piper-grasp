import sys
import json
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag3_resume_after_close as task
import gbag3_resume_after_lift


def config():
    return {'grasp_target_feedback_mm':.7,'force_limit_nm':.22,
            'contact_min_nm':.09,'contact_max_nm':.18,
            'minimum_contact_feedback_mm':1.,'close_mode':'direct',
            'close_instant_force_limit_nm':.35,'close_force_trip_samples':3}


def test_live_contact_window_must_match_source_pose_and_width():
    class Arm:
        def __init__(self):self.index=0
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            result={'opening_mm':5.9,'effort_nm':-.15,'enabled':True,
                    'status_code':64,'timestamp_s':100+self.index*.05}
            self.index+=1;return result
        def wait(self,*args):pass
    width,rows=task.stable_live_contact(Arm(),np.zeros(6),config(),5.8)
    assert width==pytest.approx(5.9) and len(rows)==10


@pytest.mark.parametrize('fault',['joint','opening','force'])
def test_live_contact_rejects_changed_grasp_state(fault):
    class Arm:
        def state(self):return {'joints_mdeg':[400 if fault=='joint' else 0]*6}
        def grip(self):return {'opening_mm':7. if fault=='opening' else 5.9,
            'effort_nm':-.23 if fault=='force' else -.15,'enabled':True,
            'status_code':64,'timestamp_s':100.}
        def wait(self,*args):pass
    with pytest.raises(RuntimeError):
        task.stable_live_contact(Arm(),np.zeros(6),config(),5.8,timeout_s=.01)


def test_recover_transient_close_accepts_single_spike_and_rejects_sustained(tmp_path):
    source=tmp_path/'source';source.mkdir()
    c={**config(),'closed_feedback_mm':-.6,'opening_margin_m':.012,
       'actual_max_opening_m':.07,'open_feedback_mm':85.4}
    rows=[]
    for index,effort in enumerate([.08,-.14,-.10,-.251]):
        rows.append({'target_feedback_mm':.7,'opening_mm':[84.,60.,10.6,10.][index],
            'effort_nm':effort,'enabled':True,'status_code':64,'timestamp_s':100+index*.05})
    (source/'gripper_direct_close.jsonl').write_text(
        ''.join(json.dumps(row)+'\n' for row in rows))
    (source/'gripper_close_failure.json').write_text(json.dumps({
        'error':'直接闭合驱动失能或力矩硬上限触发','last_feedback':rows[-1],
        'target_feedback_mm':.7,'lift_started':False}))
    (source/'stop_hold.json').write_text(json.dumps({'gripper_hold_sent':True}))
    recovered=task.recover_transient_close(source,c,{'visible_strap_width_m':.038})
    assert recovered['status']=='direct_close_transient_recovery'
    assert recovered['opening_feedback_mm']==10.
    rows[1]['effort_nm']=rows[2]['effort_nm']=rows[3]['effort_nm']=-.23
    (source/'gripper_direct_close.jsonl').write_text(
        ''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(RuntimeError,match='持续力矩超限'):
        task.recover_transient_close(source,c,{'visible_strap_width_m':.038})


def test_precontact_instant_spike_requires_fresh_close_not_lift(tmp_path):
    source=tmp_path/'source';source.mkdir()
    c={**config(),'closed_feedback_mm':-.6,'opening_margin_m':.012,
       'actual_max_opening_m':.07,'open_feedback_mm':85.4}
    rows=[]
    for index,(opening,effort) in enumerate([
            (85.2,-.05),(84.1,-.13),(80.5,-.10),(74.,-.12),(66.5,-.15),(56.1,-.399)]):
        rows.append({'target_feedback_mm':.7,'opening_mm':opening,
            'effort_nm':effort,'enabled':True,'status_code':64,
            'timestamp_s':100+index*.05})
    (source/'gripper_direct_close.jsonl').write_text(
        ''.join(json.dumps(row)+'\n' for row in rows))
    (source/'gripper_close_failure.json').write_text(json.dumps({
        'error':'直接闭合力矩 -0.399 N·m 触发保护（持续上限 0.220，瞬时上限 0.350 N·m）',
        'last_feedback':rows[-1],'target_feedback_mm':.7,'lift_started':False}))
    (source/'stop_hold.json').write_text(json.dumps({'gripper_hold_sent':True}))
    recovered=task.recover_transient_close(
        source,c,{'visible_strap_width_m':.0184761067})
    assert recovered['status']=='direct_close_precontact_interrupted'
    assert recovered['close_required'] is True
    assert recovered['opening_feedback_mm']==56.1
    rows[-1]['opening_mm']=30.
    (source/'gripper_direct_close.jsonl').write_text(
        ''.join(json.dumps(row)+'\n' for row in rows))
    (source/'gripper_close_failure.json').write_text(json.dumps({
        'error':'直接闭合力矩 -0.399 N·m 触发保护（持续上限 0.220，瞬时上限 0.350 N·m）',
        'last_feedback':rows[-1],'target_feedback_mm':.7,'lift_started':False}))
    with pytest.raises(RuntimeError,match='瞬时硬上限'):
        task.recover_transient_close(source,c,{'visible_strap_width_m':.0184761067})


def test_resume_ready_does_not_claim_or_move(monkeypatch,tmp_path):
    source=tmp_path/'source';source.mkdir()
    class Arm:
        run=tmp_path/'run'
        def capture(self):return {},np.zeros(6)
    Arm.run.mkdir()
    monkeypatch.setattr(task.common,'save_frame',lambda *args:None)
    monkeypatch.setattr(task,'stable_live_contact',
        lambda *args,**kwargs:(5.9,[{'opening_mm':5.9}]))
    plan={'grasp_deg':[0.]*6}
    result=task.run_resume(Arm(),None,None,config(),source,plan,{},
                           {'status':'direct_close_settled','opening_feedback_mm':5.8},False)
    assert result['status']=='resume_ready' and result['motion_commanded'] is False
    assert not (source/'resume_after_close_claim.json').exists()


def test_precontact_resume_completes_staged_close_before_claim_and_lift(
        monkeypatch,tmp_path):
    source=tmp_path/'source';source.mkdir()
    run=tmp_path/'run';run.mkdir();order=[]
    class Arm:
        def __init__(self):self.run=run
        def capture(self):return {},np.zeros(6)
    class Worker:
        def scene(self,*args):order.append('scene');return object()
    monkeypatch.setattr(task.common,'save_frame',lambda *args:None)
    monkeypatch.setattr(task,'stable_live_contact',
        lambda *args,**kwargs:(55.8,[{'opening_mm':55.8}]))
    def close(*args):
        assert not (source/'resume_after_close_claim.json').exists()
        order.append('close');return 5.9
    monkeypatch.setattr(task.gbag,'close_handle_direct',close)
    def finish(*args):
        assert (source/'resume_after_close_claim.json').exists()
        assert args[8]==5.9
        order.append('finish');return {'status':'done'}
    monkeypatch.setattr(task.gbag,'finish_after_close',finish)
    plan={'grasp_deg':[0.]*6,'T_base_grasp_flange':np.eye(4).tolist()}
    contact={'status':'direct_close_precontact_interrupted','opening_feedback_mm':56.1}
    result=task.run_resume(Arm(),Worker(),None,config(),source,plan,{},contact,True)
    assert result['status']=='done'
    assert order==['close','scene','finish']
    assert json.loads((run/'resumed_close.json').read_text())['close_completed'] is True


def test_existing_claim_routes_to_lift_resume_before_loading_close_source(
        monkeypatch,tmp_path):
    root=tmp_path/'project';source=root/'results/user_samples/source'
    lift_run=root/'results/user_samples/lift';source.mkdir(parents=True);lift_run.mkdir()
    (source/'resume_after_close_claim.json').write_text(json.dumps({'run':str(lift_run)}))
    calls=[]
    monkeypatch.setattr(task.common,'ROOT',root)
    monkeypatch.setattr(task,'load_source',lambda *args:pytest.fail(
        'claimed runs must not be loaded as a fresh close resume'))
    monkeypatch.setattr(gbag3_resume_after_lift,'main',lambda argv:calls.append(argv) or {
        'status':'carry_resume_ready'})
    result=task.main(['--source-run',str(source),'--execute'])
    assert result=={'status':'carry_resume_ready'}
    assert calls==[['--source-run',str(source.resolve()),'--lift-run',str(lift_run.resolve()),
                    '--execute']]


def test_existing_claim_cannot_route_outside_results(monkeypatch,tmp_path):
    root=tmp_path/'project';source=root/'results/user_samples/source';source.mkdir(parents=True)
    outside=tmp_path/'outside';outside.mkdir()
    claim=source/'resume_after_close_claim.json'
    claim.write_text(json.dumps({'run':str(outside)}))
    monkeypatch.setattr(task.common,'ROOT',root)
    with pytest.raises(RuntimeError,match='结果目录之外'):
        task.claimed_lift_run(source,claim)
