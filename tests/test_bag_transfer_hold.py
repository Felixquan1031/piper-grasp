"""Post-lift transport hold; fake CAN only."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bag_pick as bag


def arm_fixture(tmp_path,*,opening=.8):
    commands=[]
    feedback={'enabled':True,'status_code':64,'opening_mm':opening,'effort_nm':-.086}
    arm=SimpleNamespace(run=tmp_path,feedback=feedback,touched_grip=False,
        grip=lambda:feedback,state=lambda **kw:{'joints_mdeg':[0]*6},
        cancel_check=lambda:None,event=lambda *a,**kw:None,
        robot=SimpleNamespace(GripperCtrl=lambda *args:commands.append(args)))
    return arm,commands


def test_post_lift_hold_uses_configured_250_mnm_and_bounded_inward_preload(tmp_path):
    config=bag.load_config(bag.CONFIG)
    arm,commands=arm_fixture(tmp_path)
    result=bag.prepare_transfer_hold(arm,.85,config)
    assert commands==[(0,250,1,0)]
    assert arm.touched_grip
    assert config['close_effort_mNm']==config['hold_effort_mNm']==150
    assert result['previous_close_effort_mNm']==150
    assert result['phase']=='after_lift_before_image_1'
    assert result['keep_until']=='image_2_release'
    assert result['extra_stability_wait_s']==0.
    assert json.loads((tmp_path/'transfer_hold.json').read_text())==result


def test_guarded_grasp_preload_is_bounded_relative_to_measured_opening(tmp_path):
    config={**bag.load_config(bag.CONFIG),'close_mode':'guarded'}
    arm,commands=arm_fixture(tmp_path,opening=12.5)
    result=bag.prepare_transfer_hold(arm,12.6,config)
    assert commands==[(11750,250,1,0)]
    assert result['initial_gripper']['opening_mm']-result['target_feedback_mm']==.75


def test_failed_lift_never_starts_transport_hold(monkeypatch,tmp_path):
    arm,commands=arm_fixture(tmp_path)
    arm.speed=18
    config=bag.load_config(bag.CONFIG)
    scene=SimpleNamespace(swept=lambda **kw:None)
    monkeypatch.setattr(bag,'model_pose',lambda *args:bag.np.eye(4))
    def lift(*args):raise RuntimeError('lift failed')
    monkeypatch.setattr(bag,'move_checked',lift)
    with pytest.raises(RuntimeError,match='lift failed'):
        bag.finish_after_close(arm,{},None,{}, {'lift_deg':[[0]*6]},
                               config,None,[0]*6,.8,scene)
    assert commands==[]
    assert not (tmp_path/'transfer_hold.json').exists()


@pytest.mark.parametrize('opening',[-1.1,-.6,.1,.5])
def test_zero_offset_feedback_never_produces_negative_close_command(tmp_path,opening):
    arm,commands=arm_fixture(tmp_path,opening=opening)
    bag.prepare_transfer_hold(arm,.7,bag.load_config(bag.CONFIG))
    assert commands==[(0,250,1,0)]


@pytest.mark.parametrize('fault',['disabled','drive','nonfinite','CAN','stop'])
def test_invalid_feedback_or_cancel_never_sends_a_stronger_hold(tmp_path,fault):
    arm,commands=arm_fixture(tmp_path)
    if fault=='disabled':arm.feedback['enabled']=False
    elif fault=='drive':arm.feedback['status_code']=65
    elif fault=='nonfinite':arm.feedback['opening_mm']=float('nan')
    elif fault=='CAN':
        def state(**kw):raise ValueError('反馈未更新或已过期，请检查 CAN')
        arm.state=state
    else:
        def cancel():raise bag.StopRequested('已停止')
        arm.cancel_check=cancel
    with pytest.raises((ValueError,RuntimeError)):
        bag.prepare_transfer_hold(arm,.7,bag.load_config(bag.CONFIG))
    assert commands==[]
    assert not (tmp_path/'transfer_hold.json').exists()


@pytest.mark.parametrize('field,value',[
    ('hold_effort_mNm',149),('hold_effort_mNm',301),('hold_effort_mNm',True),
    ('hold_effort_mNm',250.5),('hold_preload_feedback_mm',-1.),
    ('hold_preload_feedback_mm',1.1),('hold_preload_feedback_mm',float('nan')),
])
def test_invalid_transport_settings_fail_during_config_load(tmp_path,field,value):
    config=json.loads(bag.CONFIG.read_text())
    config['bag_transfer'][field]=value
    path=tmp_path/'invalid.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='袋子转运'):
        bag.load_config(path)
