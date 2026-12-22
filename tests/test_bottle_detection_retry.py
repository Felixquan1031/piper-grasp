"""One-shot detection recovery with fake feedback; never opens hardware."""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick


def fixture(monkeypatch,tmp_path,case='success'):
    clock=SimpleNamespace(t=0.)
    q=np.array([0.,0.,0.,0.,-20.,0.]);target=q.copy();target[4]-=20
    if case=='outside_region':q[1]=20
    calls=[];moves=[];captures=[]
    frame={'color':np.zeros((4,4,3),np.uint8),'joint_deg':q.copy(),'timestamp_s':100.}
    def capture():
        actual=target.copy() if moves else q.copy()
        if case=='not_arrived' and moves:actual[4]+=.3
        after={**frame,'joint_deg':actual,'capture_id':len(captures)+1,'timestamp_s':100+clock.t}
        captures.append(after);return after,actual
    def recognize(f,run,*args):
        calls.append(f)
        if len(calls)==1:
            (run/'detection.png').write_bytes(b'first detection')
            (run/'network').mkdir();(run/'network'/'network.json').write_text('[]')
            if case=='geometry':raise RuntimeError('瓶体几何未通过')
            if case=='network':raise RuntimeError('视觉网络超时')
            if case=='multiple':raise RuntimeError('检出 2 个瓶子')
            if case!='first_success':raise pick.NoBottleDetected('未检出瓶子')
        if case=='still_missing':raise pick.NoBottleDetected('再次未检出瓶子')
        return {'from_capture':f.get('capture_id',0)}
    def plan(f,**kwargs):
        assert f is captures[0]
        if case=='invalid_target':raise RuntimeError('目标超出观察边界')
        return {'path_deg':[q.tolist(),target.tolist()]}
    def state(**kwargs):
        actual=target.copy() if moves else q.copy()
        if case=='shifted':actual[0]+=.3
        return {'joints_mdeg':(actual*1000).tolist()}
    def cancel():
        if case=='stop':raise RuntimeError('STOP')
    arm=SimpleNamespace(event=lambda *a:None,cancel_check=cancel,capture=capture,
        grip=lambda:{'opening_mm':60 if case=='loaded' else 85.,'enabled':True,
                     'effort_nm':.1 if case=='loaded' else .02,'timestamp_s':100+clock.t,'status_code':64},
        wait=lambda dt:setattr(clock,'t',clock.t+dt),
        state=state,go=lambda t,holding:moves.append((t.copy(),holding)))
    monkeypatch.setattr(pick,'go_bottle_observation',
                        lambda arm,target,holding=None:arm.go(target,holding))
    monkeypatch.setattr(pick,'recognize',recognize)
    monkeypatch.setattr(pick,'plan_detection_view_raise',plan)
    monkeypatch.setattr(pick,'stationary_image_check',lambda *a:None)
    monkeypatch.setattr(pick,'save_frame',lambda *a:None)
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    return arm,frame,q,calls,moves,captures


@pytest.mark.parametrize('case,opening',[('success',85.),('loaded',60.)])
def test_one_miss_raises_view_and_uses_new_frame_and_pose(monkeypatch,tmp_path,case,opening):
    arm,frame,q,calls,moves,captures=fixture(monkeypatch,tmp_path,case)
    g,after,actual=pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,{},None,threading.Event(),execute=True)
    assert len(calls)==2 and len(moves)==1
    np.testing.assert_allclose(moves[0][0]-q,[0,0,0,0,-20,0])
    assert moves[0][1]==opening and actual[4]==-40
    assert after is captures[-1] and calls[-1] is after and g['from_capture']==2
    assert (tmp_path/'recognition_first'/'detection.png').read_bytes()==b'first detection'
    assert (tmp_path/'recognition_first'/'network'/'network.json').exists()
    assert json.loads((tmp_path/'view_retry.json').read_text())['status']=='detected'


@pytest.mark.parametrize('execute,pixel',[(False,None),(True,[420,220])])
def test_preview_and_pixel_selection_never_move_for_a_miss(monkeypatch,tmp_path,execute,pixel):
    arm,frame,q,calls,moves,captures=fixture(monkeypatch,tmp_path)
    with pytest.raises(pick.NoBottleDetected):
        pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,{},pixel,threading.Event(),execute=execute)
    assert len(calls)==1 and not moves and not captures


@pytest.mark.parametrize('case',['geometry','network','multiple','invalid_target','shifted','outside_region','stop'])
def test_other_failures_do_not_trigger_a_motion_or_second_detection(monkeypatch,tmp_path,case):
    arm,frame,q,calls,moves,_=fixture(monkeypatch,tmp_path,case)
    with pytest.raises(RuntimeError):
        pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,{},None,threading.Event(),execute=True)
    assert len(calls)==1 and not moves


@pytest.mark.parametrize('case,count',[('still_missing',2),('not_arrived',1)])
def test_second_failure_never_causes_another_raise(monkeypatch,tmp_path,case,count):
    arm,frame,q,calls,moves,_=fixture(monkeypatch,tmp_path,case)
    with pytest.raises(RuntimeError):
        pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,{},None,threading.Event(),execute=True)
    assert len(moves)==1 and len(calls)==count
    assert json.loads((tmp_path/'view_retry.json').read_text())['status']=='stopped'


def test_first_success_does_not_move(monkeypatch,tmp_path):
    arm,frame,q,calls,moves,captures=fixture(monkeypatch,tmp_path,'first_success')
    g,after,actual=pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,{},None,threading.Event(),execute=True)
    assert len(calls)==1 and not moves and not captures and after is frame and actual is q


def test_geometry_recovery_after_semantic_tilt_shares_extra_view_budget(monkeypatch,tmp_path):
    arm,frame,q,calls,moves,captures=fixture(monkeypatch,tmp_path)
    initial_recognize=pick.recognize
    def recognize(f,*args):
        if not calls:return initial_recognize(f,*args)
        measurement={'objects':[],'rejected':[{'reason':'depth insufficient','retryable':True}]}
        raise pick.BottleGeometryFailure(measurement,f,np.ones((4,4)),{'bbox':[0,0,3,3]})
    recovered=[]
    def recover(arm,error,run,client,c,stop):
        recovered.append(c['bottle_active_perception']['max_extra_views'])
        assert error.frame is captures[-1]
        return {'from_recovery':True},error.frame,error.frame['joint_deg']
    monkeypatch.setattr(pick,'recognize',recognize)
    monkeypatch.setattr(pick,'recover_bottle_geometry',recover)
    config={'bottle_active_perception':{'enabled':True,'max_extra_views':2}}
    g,after,actual=pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,config,None,
                                                threading.Event(),execute=True)
    assert g['from_recovery'] and recovered==[1] and len(moves)==1
    assert config['bottle_active_perception']['max_extra_views']==2


def test_actual_recognition_classifies_only_semantic_zero_as_retryable(monkeypatch,tmp_path):
    monkeypatch.setattr(pick,'save_frame',lambda *a:None)
    monkeypatch.setattr(pick,'draw_detection',lambda image,*a:image)
    frame={'color':np.zeros((4,4,3),np.uint8)}
    for objects in ([],[{'category':'box'}]):
        client=SimpleNamespace(analyze=lambda *a:{'objects':objects,'masks_path':'unused'})
        with pytest.raises(pick.NoBottleDetected):pick.recognize(frame,tmp_path,client,{},None,threading.Event())
    bottle={'category':'bottle','bbox':[0,0,2,2]}
    masks=tmp_path/'masks.npz';np.savez(masks)
    for objects,pixel in (([bottle,bottle],None),([bottle],[3,3])):
        client=SimpleNamespace(analyze=lambda *a:{'objects':objects,'masks_path':str(masks)})
        with pytest.raises(RuntimeError) as error:pick.recognize(frame,tmp_path,client,
            {'bottle_target_selection':'single'},pixel,threading.Event())
        assert not isinstance(error.value,pick.NoBottleDetected)


def test_bottle_recognition_uses_dedicated_detector_instead_of_mixed_categories(monkeypatch,tmp_path):
    monkeypatch.setattr(pick,'save_frame',lambda *a:None)
    monkeypatch.setattr(pick,'draw_detection',lambda image,*a:image)
    calls=[]
    def mixed(*args):
        pytest.fail('bottle task used the mixed package/bag prompt')
    def dedicated(*args):
        calls.append(args)
        return {'objects':[],'masks_path':'unused'}
    client=SimpleNamespace(analyze=mixed,analyze_bottle=dedicated)
    with pytest.raises(pick.NoBottleDetected):
        pick.recognize({'color':np.zeros((4,4,3),np.uint8)},tmp_path,client,{},None,
                       threading.Event())
    assert len(calls)==1


def test_fixed_nonzero_observation_preserves_semantic_error_without_legacy_tilt(monkeypatch,tmp_path):
    q=np.array([30.034,59.970,-74.977,0.,30.005,0.])
    frame={'joint_deg':q.copy()}
    def missing(*args):raise pick.NoBottleDetected('未检出瓶子，请让目标完整入画')
    def forbidden(*args,**kwargs):pytest.fail('nonzero view attempted a legacy tilt or recapture')
    monkeypatch.setattr(pick,'recognize',missing)
    monkeypatch.setattr(pick,'plan_detection_view_raise',forbidden)
    arm=SimpleNamespace(capture=forbidden,go=forbidden,event=forbidden)
    with pytest.raises(pick.NoBottleDetected,match='未检出瓶子'):
        pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,
            {'observe_joint_deg':q.tolist()},None,threading.Event(),execute=True)
    report=json.loads((tmp_path/'view_retry.json').read_text())
    assert report['status']=='not_applicable' and report['motion_commanded'] is False
    assert report['original_error'].startswith('未检出瓶子')


def test_twenty_degree_planner_needs_no_scene_or_opening_scan(monkeypatch):
    frame={'joint_deg':np.array([0.,0.,0.,0.,-20.,0.])}
    def probe(*args,**kwargs):
        pytest.fail('direct observation tilt must not run the scene scan')
    monkeypatch.setattr(pick,'plan_probe',probe)
    plan=pick.plan_detection_view_raise(frame)
    assert plan['amount_deg']==20. and plan['path_deg'][-1]==[0,0,0,0,-40,0]
    assert len(plan['path_deg'])==2 and not plan['scene_collision_checked']
    assert not plan['gripper_commands'] and not plan['background_matching_required']


@pytest.mark.parametrize('j5',[-20.5,-30.,-40.])
def test_twenty_degree_retry_stops_before_planning_if_it_would_cross_boundary(monkeypatch,j5):
    calls=[];monkeypatch.setattr(pick,'plan_probe',lambda *a,**kw:calls.append(1))
    with pytest.raises(RuntimeError,match='观察边界'):
        pick.plan_detection_view_raise({'joint_deg':[0,0,0,0,j5,0]})
    assert not calls


def test_twenty_degree_retry_rejects_pose_outside_observation_region():
    with pytest.raises(RuntimeError,match='零位附近'):
        pick.plan_detection_view_raise({'joint_deg':[0,5,0,0,-20,0]})


def test_textureless_raise_redetects_without_background_matching(monkeypatch,tmp_path):
    import view_motion_check
    planner=pick.plan_detection_view_raise
    arm,frame,q,calls,moves,captures=fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(pick,'plan_detection_view_raise',planner)
    def forbidden(*args,**kwargs):
        pytest.fail('direct retry must not depend on table features or scene scanning')
    monkeypatch.setattr(view_motion_check,'check_view_motion',forbidden)
    monkeypatch.setattr(pick,'plan_probe',forbidden)
    g,after,actual=pick.recognize_with_view_retry(arm,frame,q,tmp_path,None,{},None,threading.Event(),execute=True)
    assert len(calls)==2 and len(moves)==1 and g['from_capture']==2
    assert not after['color'].any()  # Textureless frames must reach re-detection.
    report=json.loads((tmp_path/'view_retry.json').read_text())
    assert report['status']=='detected' and not report['background_matching_required']


@pytest.mark.parametrize('opening',[-.6,35.,79.9,85.])
def test_stable_intermediate_opening_is_read_only_and_accepted(monkeypatch,tmp_path,opening):
    clock=SimpleNamespace(t=0.,n=0)
    # Measured empty gripper: mostly low effort, with occasional 0.097 Nm
    # feedback noise. One sample must not be treated as a sustained load.
    efforts=[.070,.078,.085,.097,.070,.082,.073,.080,.081,.075]
    def grip():
        i=clock.n;clock.n+=1
        return {'opening_mm':opening,'effort_nm':-efforts[i%10],
                'timestamp_s':100+clock.t,'enabled':True,'status_code':64}
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    # No robot or motion methods are available to this read-only check.
    arm=SimpleNamespace(cancel_check=lambda:None,state=lambda:None,grip=grip,
                        wait=lambda dt:setattr(clock,'t',clock.t+dt))
    result=pick.observation_gripper(arm,tmp_path,'test')
    assert result['opening_mm']==opening and len(result['samples'])==10
    assert clock.t>=.4 and result['p90_abs_effort_nm']<.09


@pytest.mark.parametrize('opening',[.7,20.,84.7])
@pytest.mark.parametrize('effort',[-.4,.4])
def test_observation_legacy_preload_options_do_not_add_load_limit(monkeypatch,tmp_path,opening,effort):
    clock=SimpleNamespace(t=0.,n=0)
    def grip():
        clock.n+=1
        return {'opening_mm':opening,'effort_nm':effort,'timestamp_s':100+clock.t,
                'enabled':True,'status_code':64}
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    arm=SimpleNamespace(cancel_check=lambda:None,state=lambda:None,grip=grip,
                        wait=lambda dt:setattr(clock,'t',clock.t+dt))
    result=pick.observation_gripper(arm,tmp_path,'gbag_observe',
        closed_preload_limit_nm=.30,closed_preload_max_opening_mm=1.7)
    assert result['status']=='stable_feedback' and len(result['samples'])==10
    assert result['opening_mm']==opening and .4<=clock.t<.6
    assert result['peak_abs_effort_nm']==abs(effort)
    assert result['median_abs_effort_nm']==abs(effort)
    assert result['effort_check_enabled'] is False
    assert result['immediate_effort_limit_nm'] is None


@pytest.mark.parametrize('case,reason',[
    ('disabled','未使能'),('fault','驱动故障'),('stale','过期'),('opening','开口超出'),
    ('drift','停稳窗口'),('nan','无效数值'),('effort_nan','无效数值')])
def test_observation_gripper_still_rejects_unsafe_feedback(monkeypatch,tmp_path,case,reason):
    clock=SimpleNamespace(t=0.,n=0)
    def grip():
        clock.n+=1
        return {'opening_mm':(87 if case=='opening' else float('nan') if case=='nan' else
                              79.9+clock.n*.1 if case=='drift' else 79.9),
                'effort_nm':float('nan') if case=='effort_nan' else .07,
                'timestamp_s':100 if case=='stale' else 100+clock.t,
                'enabled':case!='disabled','status_code':65 if case=='fault' else 64}
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    arm=SimpleNamespace(cancel_check=lambda:None,state=lambda:None,grip=grip,
                        wait=lambda dt:setattr(clock,'t',clock.t+dt))
    with pytest.raises(RuntimeError,match=reason):pick.observation_gripper(arm,tmp_path,'test')
    failure=json.loads((tmp_path/'view_retry_gripper_test.json').read_text())
    assert failure['status']=='stopped' and 'opening_mm' in failure['last_feedback']


@pytest.mark.parametrize('case',['transient','sustained','repeated','stop','stale_after_peak'])
def test_observation_torque_is_telemetry_without_delaying_ready_window(monkeypatch,tmp_path,case):
    clock=SimpleNamespace(t=0.,n=0)
    initial=[.031,.043,.26]
    def grip():
        i=clock.n;clock.n+=1
        effort=initial[i] if i<3 else (.26 if case=='sustained' or (case=='repeated' and i%5==0) else .03)
        stamp=100.1 if case=='stale_after_peak' and i>=3 else 100+clock.t
        return {'opening_mm':84.7,'effort_nm':effort,'timestamp_s':stamp,'enabled':True,'status_code':64}
    def cancel():
        if case=='stop' and clock.t>=.2:raise pick.StopRequested('STOP')
    monkeypatch.setattr(pick.time,'time',lambda:100+clock.t)
    monkeypatch.setattr(pick.time,'monotonic',lambda:clock.t)
    # This observation check must remain read-only, regardless of effort.
    arm=SimpleNamespace(cancel_check=cancel,state=lambda:None,grip=grip,
                        wait=lambda dt:setattr(clock,'t',clock.t+dt))
    if case in ('transient','sustained','repeated'):
        report=pick.observation_gripper(arm,tmp_path,'peak')
        assert clock.n==10 and .4<=clock.t<.6
        assert report['status']=='stable_feedback'
        assert report['peak_abs_effort_nm']==.26
        assert report['observed_samples'][2]['effort_nm']==.26
        assert report['effort_check_enabled'] is False
    else:
        reason='STOP' if case=='stop' else '过期'
        with pytest.raises(RuntimeError,match=reason):pick.observation_gripper(arm,tmp_path,'peak')
        assert clock.t<=2.05
        report=json.loads((tmp_path/'view_retry_gripper_peak.json').read_text())
        assert report['status']==('stopped_by_request' if case=='stop' else 'stopped')
