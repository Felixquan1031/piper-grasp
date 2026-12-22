import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag3_resume_after_lift as task


def config():
    return {'grasp_target_feedback_mm':.7,'force_limit_nm':.22,
            'contact_min_nm':.09,'contact_max_nm':.18,
            'minimum_contact_feedback_mm':1.}


def test_lift_endpoint_requires_stable_held_contact():
    class Arm:
        def __init__(self):self.index=0
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            result={'opening_mm':5.9,'effort_nm':-.15,'enabled':True,
                    'status_code':64,'timestamp_s':100+self.index*.05}
            self.index+=1;return result
        def wait(self,*args):pass
    width,rows=task.stable_grip(Arm(),np.zeros(6),5.9,config())
    assert width==pytest.approx(5.9) and len(rows)==10


def test_direct_lift_endpoint_accepts_stable_low_torque_hold():
    class Arm:
        def __init__(self):self.index=0
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            result={'opening_mm':9.2,'effort_nm':.04,'enabled':True,
                    'status_code':64,'timestamp_s':100+self.index*.05}
            self.index+=1;return result
        def wait(self,*args):pass
    c={**config(),'close_mode':'direct','close_instant_force_limit_nm':.35,
       'close_force_trip_samples':3,'closed_feedback_mm':-.6}
    width,rows=task.stable_grip(Arm(),np.zeros(6),9.2,c)
    assert width==pytest.approx(9.2) and len(rows)==10


def test_direct_lift_endpoint_allows_soft_strap_compression_toward_calibrated_zero():
    class Arm:
        def __init__(self):self.index=0
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            result={'opening_mm':.5,'effort_nm':-.053,'enabled':True,
                    'status_code':64,'timestamp_s':100+self.index*.05}
            self.index+=1;return result
        def wait(self,*args):pass
    c={**config(),'close_mode':'direct','close_instant_force_limit_nm':.35,
       'close_force_trip_samples':3,'closed_feedback_mm':-.6}
    width,rows=task.stable_grip(Arm(),np.zeros(6),1.6,c)
    assert width==pytest.approx(.5) and len(rows)==10


def test_incremental_relift_chains_two_verified_motion_windows(monkeypatch,tmp_path):
    mask=np.ones((4,4),bool);path=tmp_path/'masks.npz';np.savez(path,bag=mask)
    network={'objects':[{'id':'1','category':'takeout_bag','mask_score':.9,
        'mask_key':'bag','parts':[],'frame_complete':False}],'masks_path':str(path)}
    monkeypatch.setattr(task.gbag.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(task.gbag,'masked_cloud',lambda *args:(np.ones((100,3)),None,.8))
    monkeypatch.setattr(task.gbag,'coherent_body',lambda points:(points,1.))
    monkeypatch.setattr(task.gbag,'matched_body_lift',lambda *args:{
        'matched_points':99,'median_displacement_m':[0,0,.01357],
        'median_error_m':.00543,'p90_error_m':.00637})
    _,_,evidence=task.verify_incremental_relift(network,{'joint_deg':[0]*6},{},mask,
        {'table':{'normal':[0,0,1]}},{'lift_depth_valid_fraction':.5,
        'maximum_sag_m':.015},[0,0,.01569],{'bag_rise_m':.01588})
    assert evidence['status']=='bag_lift_observed'
    assert evidence['bag_rise_m']==pytest.approx(.02945)
    assert evidence['predicted_min_clearance_m']==pytest.approx(.01445)
    assert evidence['same_body_features']['matched_points']==99


@pytest.mark.parametrize('joint,opening,effort',[(.4,5.9,.15),(0,7.,.15),(0,5.9,.23)])
def test_lift_endpoint_rejects_changed_state(joint,opening,effort):
    class Arm:
        def state(self):return {'joints_mdeg':[joint*1000]*6}
        def grip(self):return {'opening_mm':opening,'effort_nm':effort,'enabled':True,
                               'status_code':64,'timestamp_s':100.}
        def wait(self,*args):pass
    with pytest.raises(RuntimeError):task.stable_grip(Arm(),np.zeros(6),5.9,config())


def test_completed_open_loop_lift_can_resume_without_repeating_lift(monkeypatch,tmp_path):
    resume=tmp_path/'resume';resume.mkdir()
    (resume/'ERROR.json').write_text(json.dumps({'error':task.OPEN_LOOP_LIFT_FAILURE}))
    (resume/'stop_hold.json').write_text(json.dumps({
        'arm_hold_sent':True,'gripper_hold_sent':True}))
    (resume/'contact.json').write_text(json.dumps({
        'status':'direct_close_settled','opening_feedback_mm':1.6}))
    np.savez(resume/'resume_before.npz',joint_deg=np.zeros(6))
    np.savez(resume/'error_frame.npz',color=np.zeros((1,1,3),np.uint8))
    target=[.035,0,0,0,0,0];actual=[.0334,0,0,0,0,0]
    state={'error_code':0,'motors':[{'enabled':True,'fault':False} for _ in range(6)]}
    (resume/'joint_motion.jsonl').write_text(json.dumps({
        'target_mdeg':(np.asarray(target)*1000).tolist(),
        'actual_mdeg':(np.asarray(actual)*1000).tolist(),'state':state})+'\n')
    (resume/'lift_check_failure.json').write_text(json.dumps({
        'status':'open_loop_lift_motion_rejected','vertical_error_m':.0016,
        'tolerance_m':.0015}))
    def pose(q,*args):
        result=np.eye(4);result[2,3]=np.asarray(q,float)[0];return result
    monkeypatch.setattr(task.gbag,'model_pose',pose)
    paths=[]
    class Scene:
        def __init__(self,*args):pass
        def swept(self,**kwargs):return self
        def path(self,a,b,*args,**kwargs):paths.append(np.asarray(b).tolist())
    monkeypatch.setattr(task.gbag,'BagScene',Scene)
    plan={'lift_deg':[target],'lift_contact_constrained_ik':[{'contact_lift_m':.035}],
          'transfer_waypoints_deg':[[.04,0,0,0,0,0]],
          'place_deg':[.05,0,0,0,0,0],
          'release_tilt':{'waypoints_deg':[[.06,0,0,0,0,0]]}}
    c={'tcp_m':[0,0,.12],'handle_insert_m':.006,
       'open_loop_lift_vertical_tolerance_m':.002}
    _,lifted,evidence,mask,_,relift,geometry=task.saved_open_loop_lift_evidence(
        resume,c,plan,{})
    assert lifted['joint_deg'].tolist()==actual
    assert evidence['status']=='open_loop_lift_completed'
    assert evidence['resumed_from_tolerance_stop'] is True
    assert mask is None and relift is None
    assert paths==[[.04,0,0,0,0,0],[.05,0,0,0,0,0],[.06,0,0,0,0,0]]
    assert geometry['grasp_j1_deg']==0.
