"""Offline commissioning and geometry tests; no robot/camera is opened."""
import copy
import json
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from multiclass_grasp import surface_candidate,placement_target,resolve_selection,MultiClass,frame_digest
from multiclass_trial import validate_trial
from multiclass_vision_worker import category
from bottle_planning import calibration_digest
from grasp_ipc import validate_request


def thin_handle():
    shape=(120,160);y,x=np.mgrid[:shape[0],:shape[1]]
    radius=np.hypot(x-80,y-60);mask=(radius>23)&(radius<32)
    depth=np.full(shape,.9);depth[mask]=.4
    frame={'color':np.zeros((*shape,3),np.uint8),'depth':depth,'camera_matrix':np.array([[300.,0,80],[0,300,60],[0,0,1]]),
           'distortion':np.zeros(8),'joint_deg':np.zeros(6),'timestamp_s':np.array(100.)}
    return frame,mask


def test_handle_hole_is_never_a_grasp_point():
    f,mask=thin_handle()
    with pytest.raises(RuntimeError,match='实体'):surface_candidate(f,mask,np.eye(4),'takeout_bag',.95,[80,60])
    proposal=surface_candidate(f,mask,np.eye(4),'takeout_bag',.95)
    x,y=proposal['pixel'];assert mask[y,x]
    assert abs(proposal['contact_surface_m'][2]-.4)<1e-8
    assert proposal['opening_m'] is None and proposal['executable'] is False


@pytest.mark.parametrize('bad_depth',[0.,float('nan'),1.5])
def test_handle_missing_depth_cannot_use_background(bad_depth):
    f,mask=thin_handle();f['depth'][mask]=bad_depth
    with pytest.raises(RuntimeError):surface_candidate(f,mask,np.eye(4),'takeout_bag',.95)


def test_material_mask_must_be_confident_and_have_interior():
    f,mask=thin_handle()
    with pytest.raises(RuntimeError):surface_candidate(f,mask,np.eye(4),'package',.4)
    mask[:]=False;mask[30,20:100]=True
    with pytest.raises(RuntimeError):surface_candidate(f,mask,np.eye(4),'takeout_bag',.95)


@pytest.mark.parametrize('height,radius',[(.12,.02),(.3,.04)])
def test_variable_place_position_and_orientation_use_support_geometry(height,radius):
    for point in ([.4,.1,.015],[.5,-.12,.018]):
        upright=placement_target(point,[0,0,1],[0,1,0],'upright',height,radius)
        horizontal=placement_target(point,[0,0,1],[0,0,1],'horizontal',height,radius)
        assert np.allclose(upright[:2,3],point[:2]) and upright[2,3]==pytest.approx(point[2]+height/2)
        assert horizontal[2,3]==pytest.approx(point[2]+radius)
        assert abs(horizontal[2,2])<1e-8 and np.linalg.det(horizontal[:3,:3])==pytest.approx(1.)


def test_slope_support_and_invalid_pose():
    normal=np.array([.05,0,1.]);normal/=np.linalg.norm(normal)
    p=np.array([.4,.02,.015]);t=placement_target(p,normal,[0,0,1],'horizontal',.2,.025)
    assert (t[:3,3]-p)@normal==pytest.approx(.025)
    with pytest.raises(ValueError):placement_target(p,normal,[0,0,1],'unknown',.2,.025)


def test_multiple_objects_require_selection_and_category_is_not_forced():
    objects=[{'id':'1','category':'bottle','bbox':[0,0,50,50]},{'id':'2','category':'package','bbox':[70,0,100,50]}]
    assert resolve_selection(objects,None,'auto') is None
    assert resolve_selection(objects,[80,20],'auto')['id']=='2'
    assert resolve_selection(objects,[80,20],'bottle') is None
    assert category('water bottle')=='bottle'
    assert category('takeout bag')=='takeout_bag'
    assert category('snack packet')=='package'
    assert category('bottle snack')=='ambiguous'
    objects[1]['bbox']=[10,10,45,45]
    assert resolve_selection(objects,[25,25],'auto') is None
    assert resolve_selection(objects,[25,25],'bottle')['id']=='1'


def current_observation():
    return {'accepted':True,'used':False,'report':{'observation_id':'id','offline':False,'time':100.,'frame_timestamp_s':100.,
            'calibration_sha256':calibration_digest(),'candidate':{'part':'提手'},'plan':{'path_deg':[]},'reasons':[]}}


def test_trial_requires_live_recent_correct_unused_evidence():
    current=current_observation();validate_trial(current,'id',now=102)
    for key,val in [('accepted',False),('used',True)]:
        invalid=copy.deepcopy(current);invalid[key]=val
        with pytest.raises(RuntimeError):validate_trial(invalid,'id',now=102)
    for key,val in [('offline',True),('frame_timestamp_s',1),('calibration_sha256','changed'),('candidate',None),('reasons',['missing depth'])]:
        invalid=copy.deepcopy(current);invalid['report'][key]=val
        with pytest.raises(RuntimeError):validate_trial(invalid,'id',now=102)
    with pytest.raises(RuntimeError):validate_trial(current,'other',now=102)
    with pytest.raises(RuntimeError):validate_trial(current,'id',now=150)


def test_feedback_does_not_authorize_replay_or_consumed_motion(tmp_path):
    pipeline=MultiClass(client=object());pipeline.current=current_observation()
    pipeline.current['report'].update(run=str(tmp_path),frame_sha256='hash',offline=True)
    result=pipeline.feedback('id',True,'提手实体正确')
    assert result['correct'] and (tmp_path/'visual_feedback.json').exists()
    with pytest.raises(RuntimeError):validate_trial(pipeline.current,'id',now=102)
    with pytest.raises(RuntimeError):pipeline.feedback('old',True)


def test_ipc_rejects_bad_pixels_and_unknown_strategy():
    base={'instance':'x','time':100.,'action':'tri_inspect'}
    validate_request(base,'x',False,now=101)
    for extra in ({'category':'box'},{'place_mode':'flip'},{'cap':[848,10]},{'place_pixel':[20,float('nan')]},{'cap':[True,30]},{'action':'tri_step'}):
        with pytest.raises(ValueError):validate_request({**base,**extra},'x',False,now=101)


def test_frame_digest_binds_actual_depth_and_position():
    f,_=thin_handle();first=frame_digest(f);f['depth'][50,80]=.33
    assert first!=frame_digest(f)


def test_target_change_cannot_hide_behind_stationary_background():
    from multiclass_trial import check_target_unchanged
    frame,mask=thin_handle()
    frame['color']=np.random.default_rng(3).integers(0,255,frame['color'].shape,dtype=np.uint8)
    assert check_target_unchanged(frame,frame,mask)['points']>=8
    fresh=copy.deepcopy(frame);fresh['depth'][mask]+=.02
    with pytest.raises(RuntimeError,match='深度变化'):check_target_unchanged(frame,fresh,mask)
    fresh=copy.deepcopy(frame);fresh['depth'][mask]=0
    with pytest.raises(RuntimeError,match='深度不足'):check_target_unchanged(frame,fresh,mask)
    fresh=copy.deepcopy(frame);fresh['color']=np.roll(fresh['color'],6,axis=1)
    with pytest.raises(RuntimeError):check_target_unchanged(frame,fresh,mask)


@pytest.mark.parametrize('scenario',['pass','joint_changed','expired_during_collision'])
def test_trial_consumes_observation_and_checks_before_motion(monkeypatch,tmp_path,scenario):
    import contextlib
    import threading
    import multiclass_trial as trial
    frame,mask=thin_handle();clock=[102.]
    current=current_observation();current['frame']=frame;current['masks']={'object':mask}
    current['report'].update(run=str(tmp_path),selection='1',objects=[{'id':'1','mask_key':'object'}],table={})
    calls=[]
    class SimulatedTrial(trial.NoncontactTrial):
        @contextlib.contextmanager
        def connection(self):
            calls.append('connect_mock');yield
        def capture(self):
            q=np.zeros(6)
            if scenario=='joint_changed':q[0]=.3
            return frame,q
        def grip(self):return {'opening_mm':85}
        def move(self,path,open_required=False):
            assert open_required;calls.append('move_mock')
        def hold_after_stop(self):calls.append('hold_mock')
    monkeypatch.setattr(trial.time,'time',lambda:clock[0])
    monkeypatch.setattr(trial,'check_calibration',lambda:None)
    monkeypatch.setattr(trial,'stationary_image_check',lambda *a:None)
    monkeypatch.setattr(trial,'check_target_unchanged',lambda *a:{'points':12})
    monkeypatch.setattr(trial,'noncontact_plan',lambda *a:{'path_deg':[np.zeros(6).tolist()],'distance_m':.001})
    def collision(*args):
        calls.append('collision_mock')
        if scenario=='expired_during_collision':clock[0]=161.
    monkeypatch.setattr(trial,'check_trial_collision',collision)
    monkeypatch.setattr(trial.guard,'vision_check',lambda *a:{'median_error_mm':.2,'p90_error_mm':.5})
    engine=SimulatedTrial(None,threading.Event(),lambda e:None)
    if scenario=='pass':
        result=engine.run_trial(current,'id')
        assert result['gripper_commanded'] is False
        assert calls==['connect_mock','collision_mock','move_mock']
        assert (tmp_path/'noncontact_result.json').exists()
    else:
        with pytest.raises(RuntimeError):engine.run_trial(current,'id')
        assert 'move_mock' not in calls and 'hold_mock' in calls
    assert current['used']
    with pytest.raises(RuntimeError):engine.run_trial(current,'id')
