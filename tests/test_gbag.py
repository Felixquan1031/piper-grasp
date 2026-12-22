"""Bag-specific failure gates. All tests are offline; no camera/CAN connections."""
import copy
import json
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import gbag

@pytest.fixture
def config():return gbag.load_config(gbag.CONFIG)

def test_config_is_separate_and_limits_force(config,tmp_path):
    import json
    assert gbag.CONFIG.name=='gbag_config.json'
    assert config['transfer_joint_rad']==[-2.618,1.115,-1.877,0,0,0] and config['lift_m']==.02
    assert [config[k] for k in ('observe_speed_percent','approach_speed_percent','lift_speed_percent',
            'transfer_speed_percent','release_speed_percent')]==[20]*5
    for key,value in [('force_limit_nm',.65),('close_effort_mNm',620),
                      ('lift_m',float('nan')),('target_recheck_capture_attempts',0),
                      ('close_free_stage_step_mm',5),
                      ('open_loop_lift_vertical_tolerance_m',.001)]:
        c={**config,key:value};p=tmp_path/'bad.json';p.write_text(json.dumps(c))
        with pytest.raises(ValueError):gbag.load_config(p)

def test_selector_rejects_wrong_object_multiple_bags_and_bad_pixel():
    bag={'category':'takeout_bag','bbox':[5,5,95,95],'mask_score':.9}
    assert gbag.select_bag([bag],None,(100,100))==bag
    for objects,pixel in [([],None),([bag,bag],None),([bag],[100,40]),([dict(bag,category='bottle')],None)]:
        with pytest.raises((ValueError,RuntimeError)):gbag.select_bag(objects,pixel,(100,100))

def test_handle_mask_rejects_bag_body_and_crop():
    bag=np.ones((100,100),bool);handle=np.zeros_like(bag);handle[10:50,40:48]=True
    part={'mask_key':'h','kind':'handle_material','mask_score':.9,'score':.8,'bbox':[40,10,48,50]}
    assert gbag.material_mask(part,{'h':handle},bag).sum()==320
    with pytest.raises(RuntimeError):gbag.material_mask(part,{'h':bag},bag)
    handle[:10,40:48]=True
    with pytest.raises(RuntimeError,match='裁切'):gbag.material_mask(part,{'h':handle},bag)


def test_complete_low_resolution_handle_may_be_close_to_frame_edge():
    bag=np.ones((100,100),bool);handle=np.zeros_like(bag);handle[3:50,40:48]=True
    part={'mask_key':'h','kind':'handle_material','mask_score':.9,'score':.8,'bbox':[40,2,48,50]}
    assert gbag.material_mask(part,{'h':handle},bag).sum()==376


def test_selector_rejects_a_bag_whose_sam_mask_reaches_frame_edge():
    bag={'category':'takeout_bag','bbox':[0,5,95,95],'mask_score':.9,'frame_complete':False}
    with pytest.raises(RuntimeError,match='0 个'):
        gbag.select_bag([bag],None,(100,100))


def test_lift_selector_accepts_one_cropped_bag_but_keeps_uniqueness_and_quality():
    cropped={'category':'takeout_bag','bbox':[0,0,95,95],'mask_score':.9,'frame_complete':False}
    assert gbag.select_lift_bag([cropped])==cropped
    with pytest.raises(RuntimeError,match='抬升复核'):
        gbag.select_lift_bag([])
    with pytest.raises(RuntimeError,match='分割质量'):
        gbag.select_lift_bag([{**cropped,'mask_score':.69}])


def test_lift_selector_associates_whole_bag_before_sam_when_box_is_false_bag(monkeypatch):
    masks={'bag':np.ones((2,2),bool),'box':np.zeros((2,2),bool)}
    objects=[{'category':'takeout_bag','mask_score':.9,'mask_key':'bag','id':'bag'},
             {'category':'takeout_bag','mask_score':.9,'mask_key':'box','id':'box'}]
    bag_points=np.tile([.4,0,.2],(120,1));box_points=np.empty((0,3))
    monkeypatch.setattr(gbag.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(gbag,'masked_cloud',lambda frame,mask,T:
        (bag_points,None,.6) if mask[0,0] else (box_points,None,0.))
    selected=gbag.select_lift_bag(objects,masks,{'joint_deg':[0]*6},
        {'body_lower_m':[.3,-.1,.1],'body_upper_m':[.5,.1,.3],'handle_points_m':[]})
    assert selected['id']=='bag'
    assert selected['lift_association']['envelope_fraction']==1.


def test_close_pose_reference_receives_current_geometry_and_config(monkeypatch,tmp_path):
    frame={'joint_deg':np.zeros(6),'depth':np.ones((2,2)),'color':np.zeros((2,2,3),np.uint8)}
    geometry={'body_lower_m':[0,0,0],'body_upper_m':[1,1,1]}
    config={'lift_depth_valid_fraction':.5}
    class Arm:
        run=tmp_path
        def capture(self):return frame,np.zeros(6)
        def state(self,**kwargs):assert kwargs=={'holding':5.9}
    class Client:
        def analyze(self,*args):return {'objects':[],'masks_path':'unused'}
    seen={}
    def mask(network,current,g,shift):
        seen.update(g=g,shift=np.asarray(shift).tolist())
        return {'id':'bag','mask_score':.9},np.ones((2,2),bool)
    monkeypatch.setattr(gbag,'save_frame',lambda *args:None)
    monkeypatch.setattr(gbag,'lift_body_mask',mask)
    monkeypatch.setattr(gbag,'masked_cloud',lambda *args:(np.ones((100,3)),None,.6))
    monkeypatch.setattr(gbag.guard,'camera',lambda q:np.eye(4))
    result=gbag.capture_lift_reference(Arm(),Client(),geometry,config,5.9)
    assert result[2].tolist()==[0.]*6
    assert seen=={'g':geometry,'shift':[0.,0.,0.]}
    report=json.loads((tmp_path/'before_lift_reference.json').read_text())
    assert report['minimum_depth_valid_fraction']==.5


def test_lift_candidates_require_unique_same_surface_motion(monkeypatch,tmp_path):
    masks={}
    objects=[]
    for index,size in enumerate((9,6,3),1):
        mask=np.zeros((4,4),bool);mask.flat[:size]=True
        key=f'bag_{index}';masks[key]=mask
        objects.append({'id':str(index),'category':'takeout_bag','mask_score':.9,
                        'mask_key':key,'parts':[],'frame_complete':False})
    path=tmp_path/'masks.npz';np.savez(path,**masks)
    network={'objects':objects,'masks_path':str(path)}
    monkeypatch.setattr(gbag.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(gbag,'masked_cloud',lambda frame,mask,T:(np.ones((100,3)),None,.8))
    monkeypatch.setattr(gbag,'coherent_body',lambda points:(points,1.))
    def match(reference,frame,reference_mask,fresh_mask,g,displacement):
        if fresh_mask.sum()!=9:raise RuntimeError('duplicate mask')
        return {'median_displacement_m':[0,0,.02]}
    monkeypatch.setattr(gbag,'matched_body_lift',match)
    monkeypatch.setattr(gbag,'lift_motion_verdict',lambda *args:{'status':'bag_lift_observed'})
    bag,mask,evidence=gbag.verify_lift_candidates(network,{'joint_deg':[0]*6},
        {},np.ones((1,1),bool),{}, {'lift_depth_valid_fraction':.5},[0,0,.02],False)
    assert bag['id']=='1' and mask.sum()==9
    assert evidence['candidate_selection']['passed_bag_ids']==['1']
    assert len(evidence['candidate_selection']['rejected'])==2
    assert all(row['rejected_stage']=='same_body_motion'
               for row in evidence['candidate_selection']['rejected'])


def test_lift_candidate_failure_preserves_rejection_evidence(monkeypatch,tmp_path):
    mask=np.ones((4,4),bool);path=tmp_path/'masks.npz';np.savez(path,bag=mask)
    network={'objects':[{'id':'1','category':'takeout_bag','mask_score':.9,
        'mask_key':'bag','parts':[],'frame_complete':False}],'masks_path':str(path)}
    monkeypatch.setattr(gbag.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(gbag,'masked_cloud',lambda *args:(np.ones((100,3)),None,.8))
    monkeypatch.setattr(gbag,'coherent_body',lambda points:(points,1.))
    monkeypatch.setattr(gbag,'matched_body_lift',lambda *args:{
        'matched_points':75,'median_displacement_m':[0,0,.0158],
        'median_error_m':.0052,'p90_error_m':.0055})
    with pytest.raises(RuntimeError,match='0 个通过') as caught:
        gbag.verify_lift_candidates(network,{'joint_deg':[0]*6},{},mask,
            {'table':{'normal':[0,0,1]}},
            {'lift_depth_valid_fraction':.5,'maximum_sag_m':.015},[0,0,.0192],False)
    rejected=caught.value.vision_evidence['candidate_selection']['rejected']
    assert rejected[0]['rejected_stage']=='lift_verdict'
    assert rejected[0]['same_body_features']['matched_points']==75
    assert '净空不足' in rejected[0]['error']


def test_cropped_lift_requires_same_body_motion_and_sag_clearance(config):
    g={'table':{'normal':[0,0,1]}}
    match={'median_displacement_m':[0,0,.020]}
    result=gbag.lift_motion_verdict(match,[0,0,.020],g,config)
    assert result['status']=='bag_lift_observed'
    assert result['predicted_min_clearance_m']==pytest.approx(.005)
    with pytest.raises(RuntimeError,match='随夹爪'):
        gbag.lift_motion_verdict({'median_displacement_m':[0,0,0]},[0,0,.020],g,config)
    with pytest.raises(RuntimeError,match='净空'):
        gbag.lift_motion_verdict({'median_displacement_m':[0,0,.012]},[0,0,.012],g,config)

def samples(width=12.,effort=.12):
    return [dict(opening_mm=width,effort_nm=effort,timestamp_s=100+i*.051,enabled=True,status_code=64) for i in range(10)]

def test_contact_requires_fresh_loaded_stall_above_mechanical_stop(config):
    assert gbag.contact_evidence(samples(),11.5,config)
    for rows,target in [(samples(-.5),-1),(samples(effort=.02),11.5),(samples(effort=.3),11.5),(samples(),12.)]:
        assert not gbag.contact_evidence(rows,target,config)
    for field,value in [('timestamp_s',100),('enabled',False),('opening_mm',float('nan')),('status_code',1)]:
        rows=samples()
        for row in rows:row[field]=value
        assert not gbag.contact_evidence(rows,11.5,config)

def test_empty_pinch_cannot_pass_visual_lift(config):
    points=np.array([[.4+x,.01+y,z] for x in [-.02,.02] for y in [-.02,.02] for z in [0,.1]])
    g={'table':{'normal':[0,0,1],'offset':0},'body_bottom_height_m':0,'body_center_m':np.median(points,axis=0).tolist()}
    with pytest.raises(RuntimeError,match='随动'):gbag.lift_verdict(g,points,[0,0,.04],config)
    result=gbag.lift_verdict(g,points+[0,0,.04],[0,0,.04],config)
    assert result['status']=='bag_lift_observed'
    with pytest.raises(RuntimeError):gbag.lift_verdict(g,points+[.1,0,.04],[0,0,.04],config)
    with pytest.raises(RuntimeError,match='净空'):gbag.lift_verdict(g,points+[0,0,.02],[0,0,.025],config)

def test_voxel_geometry_keeps_handle_hole_open():
    import fcl
    points=np.array([[.2,.1,.3],[.2,-.1,.3]])
    mesh=gbag.handle_mesh(points)
    obstacle=fcl.CollisionObject(mesh,fcl.Transform())
    body=fcl.CollisionObject(fcl.Sphere(.01),fcl.Transform([.2,0,.3]))
    assert fcl.distance(body,obstacle)>.07

def test_offline_execution_is_rejected_before_context(monkeypatch):
    monkeypatch.setattr(sys,'argv',['gbag','--replay','unused.npz','--execute'])
    monkeypatch.setattr(gbag,'context',lambda *args:pytest.fail('created hardware context'))
    with pytest.raises(SystemExit):gbag.main()

@pytest.mark.parametrize('failure',['contact','lift','transfer','tilt','tilt_missed','none','skip'])
def test_transfer_and_release_require_contact_and_visual_lift(monkeypatch,tmp_path,config,failure):
    config={**config,'visual_lift_verification':failure!='skip'}
    calls=[]
    class Arm:
        run=tmp_path;pose_guard=None;require_open=False;motion='smooth';speed=3
        def __init__(self):self.q=np.zeros(6)
        def capture(self):return {},self.q.copy()
        def state(self,**kw):return {'joints_mdeg':(self.q*1000).tolist()}
        def cancel_check(self):pass
        def open_empty(self,*args,**kw):
            assert kw['effort_mNm']==150
            calls.append('open');return 85.4
        def event(self,*args,**kw):pass
        def grip(self):return {'opening_mm':85.4}
    class Scene:
        def __init__(self,*a):pass
        def check(self,*a,**kw):pass
        def path(self,*a,**kw):pass
        def swept(self,**kwargs):return self
    monkeypatch.setattr(gbag,'BagScene',Scene)
    monkeypatch.setattr(gbag,'recheck_bag_target',lambda *a:{})
    monkeypatch.setattr(gbag,'save_frame',lambda *a:None)
    def pose(q,*args):
        result=np.eye(4);result[2,3]=q[1]*.020
        if q[3]:
            from scipy.spatial.transform import Rotation
            result[:3,:3]=Rotation.from_euler('y',120,degrees=True).as_matrix()
        return result
    monkeypatch.setattr(gbag,'model_pose',pose)
    monkeypatch.setattr(gbag,'publish',lambda *a,**kw:None)
    def move(arm,scene,target,*a,**kw):
        arm.q=np.array(target);calls.append('move')
        assert arm.motion=='smooth'
        if np.allclose(target,np.zeros(6)):assert arm.speed==config['approach_speed_percent']
        if target[0]==0 and target[1]>0:assert arm.speed==config['lift_speed_percent']
        if target[0]==-150 and not target[3]:assert arm.speed==config['transfer_speed_percent']
        if target[3]:assert arm.speed==config.get('release_speed_percent',1)
        if target[0]==-150 and not target[3] and failure=='transfer':arm.q[2]+=1
        if target[3] and failure=='tilt_missed':arm.q[5]+=1
        if target[3] and failure=='tilt':raise RuntimeError('tilt failure')
    monkeypatch.setattr(gbag,'move_checked',move)
    def close(*a):
        calls.append('contact')
        if failure=='contact':raise RuntimeError('no contact')
        return 12.
    def lift(*a):
        calls.append('lift_verdict')
        if failure=='lift':raise RuntimeError('no physical lift')
        return {'status':'bag_lift_observed'}
    monkeypatch.setattr(gbag,'close_handle',close);monkeypatch.setattr(gbag,'close_handle_direct',close)
    monkeypatch.setattr(gbag,'verify_lift',lift)
    g={'source_joint_deg':[0]*6};plan={'T_base_grasp_flange':np.eye(4).tolist(),'pregrasp_deg':[0]*6,
       'grasp_deg':[0]*6,'lift_deg':[[0,.25,0,0,0,0],[0,.5,0,0,0,0],[0,1,0,0,0,0]],'place_deg':[-150,1,0,0,0,0],'j1_delta_deg':-150,
       'release_tilt':{'target_deg':[-150,1,0,1,0,0],'pitch_deg':30}}
    arm=Arm()
    if failure in ('none','skip'):
        gbag.execute(arm,{},None,g,plan,config,None,'grasp')
        assert calls==(['open','move','move','contact','move','lift_verdict','move','move','open'] if failure=='none'
                       else ['open','move','move','contact','move','move','move','open'])
        assert (tmp_path/'result.json').exists()
        if failure=='skip':
            lift=json.loads((tmp_path/'result.json').read_text())['lift']
            assert lift['status']=='open_loop_lift_completed'
            assert 'actual_bag_pickup_verified' not in lift
            assert 'source_failure' not in lift
    else:
        with pytest.raises(RuntimeError):gbag.execute(arm,{},None,g,plan,config,None,'grasp')
        assert calls.count('open')==1
        assert calls.count('move')=={'contact':2,'lift':3,'transfer':4,'tilt':5,'tilt_missed':5}[failure]
        assert not (tmp_path/'result.json').exists()


def test_open_loop_lift_uses_held_pad_contact_not_rotating_flange():
    c=gbag.load_config(Path(gbag.__file__).with_name('gbag3_config.json'))
    # Recorded 20260918_183843 feedback: the arm reached both joint targets.
    # Wrist adjustment made the flange drift 2.06 mm, while the physical pad
    # contact rose 34.26 mm with only 0.41 mm horizontal drift.
    grasp=np.array([-149.263,146.059,-153.739,-34.511,34.356,-29.906])
    lifted=np.array([-149.263,142.643,-153.739,-33.925,36.073,-32.107])
    plan={'grasp_pad_x_offset_m':0.,'handle_insert_m':.006,
          'lift_contact_constrained_ik':[{'contact_lift_m':.035}]}
    start_pose=gbag.model_pose(grasp,gbag.guard.CAL['robot_model'])
    lifted_pose=gbag.model_pose(lifted,gbag.guard.CAL['robot_model'])
    evidence=gbag.open_loop_lift_evidence(start_pose,lifted_pose,plan,c)
    assert evidence['status']=='open_loop_lift_completed'
    assert evidence['horizontal_drift_m']<.0015
    assert evidence['vertical_error_m']<.0015
    assert np.linalg.norm(np.asarray(evidence['flange_displacement_m'])[:2])>.0015


def test_open_loop_lift_still_rejects_insufficient_contact_clearance(config):
    start=np.eye(4);lifted=np.eye(4);lifted[2,3]=.030
    with pytest.raises(RuntimeError,match='夹持点抬升') as caught:
        gbag.open_loop_lift_evidence(start,lifted,
            {'lift_contact_constrained_ik':[{'contact_lift_m':.035}]},config)
    assert caught.value.lift_evidence['status']=='open_loop_lift_motion_rejected'
    assert caught.value.lift_evidence['vertical_error_m']==pytest.approx(.005)


def test_open_loop_lift_uses_separate_measured_vertical_tolerance():
    c=gbag.load_config(Path(gbag.__file__).with_name('gbag3_config.json'))
    grasp=np.array([-142.424,136.616,-121.917,-66.563,13.06,-71.007])
    lifted=np.array([-142.424,132.963,-122.270,-61.643,14.820,-77.352])
    plan={'grasp_pad_x_offset_m':0.,'handle_insert_m':.006,
          'lift_contact_constrained_ik':[{'contact_lift_m':.035}]}
    start_pose=gbag.model_pose(grasp,gbag.guard.CAL['robot_model'])
    lifted_pose=gbag.model_pose(lifted,gbag.guard.CAL['robot_model'])
    evidence=gbag.open_loop_lift_evidence(start_pose,lifted_pose,plan,c)
    assert evidence['vertical_error_m']==pytest.approx(.0016167553)
    assert evidence['vertical_tolerance_m']==.002
    assert evidence['horizontal_tolerance_m']==.0015
    with pytest.raises(RuntimeError,match='夹持点抬升'):
        gbag.open_loop_lift_evidence(start_pose,lifted_pose,plan,
            {key:value for key,value in c.items()
             if key!='open_loop_lift_vertical_tolerance_m'})


def test_disconnected_robot_foreground_is_not_the_bag():
    rng=np.random.default_rng(10)
    bag=rng.uniform([.45,-.04,.1],[.49,.04,.2],(5000,3))
    robot=rng.uniform([.20,-.01,.1],[.21,.01,.12],(500,3))
    result,fraction=gbag.coherent_body(np.r_[bag,robot])
    assert fraction>.9 and result[:,0].min()>.4


def test_handle_pixels_missed_by_sam_are_not_used_as_body_top():
    rng=np.random.default_rng(19)
    body=rng.uniform([.30,-.05,.10],[.45,.05,.20],(2000,3))
    body_uv=np.c_[rng.uniform(5,25,len(body)),rng.uniform(100,300,len(body))]
    mouth=np.c_[rng.uniform(.34,.40,200),rng.uniform(-.02,.02,200),
                rng.uniform(.198,.207,200)]
    mouth_uv=np.c_[rng.uniform(45,55,len(mouth)),rng.uniform(70,90,len(mouth))]
    missed_handle=np.c_[rng.uniform(.35,.39,120),rng.uniform(-.015,.015,120),
                        rng.uniform(.24,.30,120)]
    handle_uv=np.c_[rng.uniform(45,55,len(missed_handle)),rng.uniform(30,65,len(missed_handle))]
    points=np.r_[body,mouth,missed_handle]
    uv=np.r_[body_uv,mouth_uv,handle_uv]
    kept,residual,report=gbag.separate_handle_residuals(points,uv,[{
        'bbox':[40,20,60,100]}])
    assert len(residual)==len(missed_handle)
    assert kept[:,2].max()<.208
    assert residual[:,2].min()>.23
    assert report['reclassified_handle_points']==len(missed_handle)
    assert report['mouth_tolerance_m']==.008


def test_handle_body_separation_requires_independent_body_pixels():
    points=np.c_[np.zeros(120),np.zeros(120),np.linspace(.1,.2,120)]
    uv=np.full((120,2),50.)
    with pytest.raises(RuntimeError,match='提手区域外'):
        gbag.separate_handle_residuals(points,uv,[{'bbox':[40,40,60,60]}])


def test_actual_camera_rotation_cannot_stand_in_for_lift(config):
    frame={'color':np.zeros((120,160,3),np.uint8)}
    with pytest.raises(RuntimeError,match='纹理'):
        gbag.matched_body_lift(frame,frame,np.ones((120,160),bool),np.ones((120,160),bool),{},[0,0,.04])


def test_pad_contact_region_follows_real_distal_finger_sweep():
    pose=np.eye(4)
    points=np.array([[.015,.0027,.120],[0,.0027,.070],[.08,.0027,.120],[0,.080,.120],[0,.0027,.170]])
    assert gbag.pad_contact_material(points,pose).tolist()==[True,False,False,False,False]
    angle=.7;pose[:3,:3]=[[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]]
    pose[:3,3]=[.4,-.2,.3]
    moved=points@pose[:3,:3].T+pose[:3,3]
    assert gbag.pad_contact_material(moved,pose).tolist()==[True,False,False,False,False]


def test_close_force_limit_records_trigger_and_never_commands(monkeypatch,tmp_path,config):
    clock=[0.]
    monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    class Arm:
        run=tmp_path
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):return {'opening_mm':23.,'effort_nm':.23,'timestamp_s':100.+clock[0],'enabled':True,'status_code':64}
        def wait(self,seconds):clock[0]+=seconds
        @property
        def robot(self):pytest.fail('must not send another command after force limit')
    arm=Arm()
    with pytest.raises(RuntimeError,match='0.230'):
        gbag.close_handle(arm,np.zeros(6),{'visible_strap_width_m':.017},config)
    import json
    failure=json.loads((tmp_path/'gripper_close_failure.json').read_text())
    assert failure['last_feedback']['effort_nm']==.23 and not failure['lift_started']
    rows=[json.loads(line) for line in (tmp_path/'gripper_close.jsonl').read_text().splitlines()]
    assert len(rows)==3 and rows[-1]['effort_nm']==.23


def test_direct_close_uses_one_target_without_torque_window(monkeypatch,tmp_path,config):
    clock=[0.];commands=[]
    monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    class Arm:
        run=tmp_path;touched_grip=False
        @property
        def robot(self):return self
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):return dict(opening_mm=21.,effort_nm=.02,timestamp_s=100+clock[0],enabled=True,status_code=64)
        def GripperCtrl(self,*args):commands.append(args)
        def event(self,*args,**kw):pass
        def wait(self,seconds):clock[0]+=seconds
    width=gbag.close_handle_direct(Arm(),np.zeros(6),{'visible_strap_width_m':.020},config)
    assert width==21 and commands==[(round(config['grasp_target_feedback_mm']*1000),config['close_effort_mNm'],1,0)]
    import json
    record=json.loads((tmp_path/'contact.json').read_text())
    assert record['torque_window_required'] is False and record['grasp_verified'] is False
    class Stalled(Arm):
        def grip(self):return dict(opening_mm=84.2,effort_nm=.1,timestamp_s=100+clock[0],enabled=True,status_code=64)
    with pytest.raises(RuntimeError,match='未稳定'):
        gbag.close_handle_direct(Stalled(),np.zeros(6),{'visible_strap_width_m':.020},config)
    commands.clear();start=clock[0]
    class Starting(Arm):
        def grip(self):
            return dict(opening_mm=84.2 if clock[0]-start<.04 else .9,
                        effort_nm=.1,timestamp_s=100+clock[0],enabled=True,status_code=64)
    gbag.close_handle_direct(Starting(),np.zeros(6),{'visible_strap_width_m':.020},config)
    goal=round(config['grasp_target_feedback_mm']*1000)
    assert commands==[(goal,150,1,0),(goal,100,1,0)]


def test_direct_close_ignores_one_transient_but_stops_sustained_overforce(monkeypatch,tmp_path,config):
    clock=[0.];commands=[]
    monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    config={**config,'close_instant_force_limit_nm':.35,'close_force_trip_samples':3}
    class Arm:
        run=tmp_path;touched_grip=False
        @property
        def robot(self):return self
        def state(self):return {'joints_mdeg':[0]*6}
        def GripperCtrl(self,*args):commands.append(args)
        def event(self,*args,**kw):pass
        def wait(self,seconds):clock[0]+=seconds
        def grip(self):
            # One recorded-style transient while closing, followed by a stable
            # opening, must not be mistaken for a sustained mechanical stall.
            effort=-.251 if .49<=clock[0]<.54 else -.10
            opening=84. if clock[0]<.05 else 10.
            return dict(opening_mm=opening,effort_nm=effort,
                        timestamp_s=100+clock[0],enabled=True,status_code=64)
    assert gbag.close_handle_direct(Arm(),np.zeros(6),
        {'visible_strap_width_m':.020},config)==10.

    clock[0]=0.;commands.clear()
    class Sustained(Arm):
        def grip(self):
            effort=-.23 if clock[0]>=.10 else -.10
            return dict(opening_mm=10.,effort_nm=effort,
                        timestamp_s=100+clock[0],enabled=True,status_code=64)
    with pytest.raises(RuntimeError,match='持续上限 0.220'):
        gbag.close_handle_direct(Sustained(),np.zeros(6),
            {'visible_strap_width_m':.020},config)
    failure=json.loads((tmp_path/'gripper_close_failure.json').read_text())
    assert len(failure['recent_overforce_samples'])==3
    assert failure['instant_force_limit_nm']==.35


def test_direct_close_upper_limit_stops_after_three_new_samples(monkeypatch,tmp_path,config):
    clock=[0.]
    monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    config={**config,'close_instant_force_limit_nm':.35,'close_force_trip_samples':3}
    class Arm:
        run=tmp_path;touched_grip=False
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):return dict(opening_mm=10.,effort_nm=-.351,
            timestamp_s=100+clock[0],enabled=True,status_code=64)
        def wait(self,seconds):clock[0]+=seconds
        @property
        def robot(self):pytest.fail('instant limit must stop before commanding')
    with pytest.raises(RuntimeError,match='较高阈值 0.350'):
        gbag.close_handle_direct(Arm(),np.zeros(6),
            {'visible_strap_width_m':.020},config)
    assert clock[0]==pytest.approx(.1)


def test_direct_close_stages_free_stroke_before_final_pinch(monkeypatch,tmp_path,config):
    clock=[0.];commands=[];events=[]
    monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    config={**config,'close_effort_mNm':150,'close_start_effort_mNm':150,
            'close_free_stage_step_mm':20.,'close_free_stage_margin_mm':5.,
            'close_free_stage_effort_mNm':100,
            'close_instant_force_limit_nm':.35,'close_force_trip_samples':3}
    class Arm:
        run=tmp_path;touched_grip=False;opening=85.4
        @property
        def robot(self):return self
        def state(self):return {'joints_mdeg':[0]*6}
        def grip(self):
            return dict(opening_mm=self.opening,effort_nm=-.1,
                timestamp_s=100+clock[0],enabled=True,status_code=64)
        def GripperCtrl(self,target,effort,*args):
            commands.append((target/1000,effort));self.opening=target/1000
        def event(self,*args,**kwargs):events.append((args,kwargs))
        def wait(self,seconds):clock[0]+=seconds
    width=gbag.close_handle_direct(Arm(),np.zeros(6),
        {'visible_strap_width_m':.020},config)
    limit=config['closed_feedback_mm']+(.020+config['opening_margin_m']) \
        /config['actual_max_opening_m']*(config['open_feedback_mm']-config['closed_feedback_mm'])
    assert np.allclose([row[0] for row in commands],
        [65.4,45.4,limit+5.,config['grasp_target_feedback_mm']],atol=.001)
    assert [row[1] for row in commands]==[100,100,100,150]
    assert width==pytest.approx(config['grasp_target_feedback_mm'])
    assert sum(args[0]=='direct_close_stage' for args,_ in events)==3
    contact=json.loads((tmp_path/'contact.json').read_text())
    assert contact['staged_free_close'] is True
    assert contact['free_stage_step_mm']==20.


def test_direct_hold_allows_calibrated_closed_encoder_tolerance(monkeypatch,tmp_path,config):
    import threading
    from common import NoCamera,Controller
    arm=gbag.BagController(NoCamera(),threading.Event(),tmp_path,3,config=config)
    monkeypatch.setattr(Controller,'state',lambda *args,**kwargs:{'joints_mdeg':[0]*6})
    value={'opening_mm':-1.2,'effort_nm':-.07,'enabled':True,'timestamp_s':100.}
    monkeypatch.setattr(arm,'grip',lambda:value)
    arm.state(holding=-.6)
    value['opening_mm']=-3.
    for stamp in (100.02,100.04):
        value['timestamp_s']=stamp;arm.state(holding=-.6)
    value['timestamp_s']=100.06
    with pytest.raises(RuntimeError,match='反馈越界'):arm.state(holding=-.6)


def test_feedback_resynchronization_waits_for_new_can_before_motion(monkeypatch,tmp_path):
    clock=[0.];calls=[]
    monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    class Arm:
        run=tmp_path
        def cancel_check(self):pass
        def wait(self,seconds):clock[0]+=seconds
        def state(self,holding=None):
            calls.append((clock[0],holding))
            if len(calls)<3:raise ValueError('反馈未更新或已过期，请检查 CAN')
            return {'timestamps':[100.1,100.2,100.3],'joints_mdeg':[0]*6}
    state=gbag.BagController.require_fresh_feedback_after_pause(Arm(),holding=.7)
    assert state['timestamps']==[100.1,100.2,100.3]
    assert len(calls)==3 and clock[0]==pytest.approx(.04)
    report=json.loads((tmp_path/'can_feedback_refresh.json').read_text())
    assert report['status']=='fresh' and report['attempts']==3
    assert report['motion_commanded'] is False


def test_feedback_resynchronization_times_out_without_weakening_gate(monkeypatch,tmp_path):
    clock=[0.]
    monkeypatch.setattr(gbag.time,'monotonic',lambda:clock[0])
    class Arm:
        run=tmp_path
        def cancel_check(self):pass
        def wait(self,seconds):clock[0]+=seconds
        def state(self,holding=None):raise ValueError('反馈未更新或已过期，请检查 CAN')
    with pytest.raises(RuntimeError,match='未在 0.3 秒内收到新的 CAN'):
        gbag.BagController.require_fresh_feedback_after_pause(Arm(),timeout_s=.3)
    report=json.loads((tmp_path/'can_feedback_refresh.json').read_text())
    assert report['status']=='timeout' and report['maximum_feedback_age_s']==.3
    assert report['motion_commanded'] is False


def test_feedback_resynchronization_does_not_retry_other_faults(monkeypatch,tmp_path):
    class Arm:
        run=tmp_path
        def cancel_check(self):pass
        def state(self,holding=None):raise ValueError('主控制器报告异常，停止调整并检查状态')
    with pytest.raises(ValueError,match='主控制器报告异常'):
        gbag.BagController.require_fresh_feedback_after_pause(Arm())
    assert not (tmp_path/'can_feedback_refresh.json').exists()


@pytest.mark.parametrize('continuous',[False,True])
def test_every_bag_motion_resynchronizes_feedback_before_trajectory(monkeypatch,tmp_path,config,continuous):
    import threading
    import gbag_motion
    from common import NoCamera,Controller
    arm=gbag.BagController(NoCamera(),threading.Event(),tmp_path,20,
                          config={**config,'smooth_motion_transitions':continuous})
    order=[]
    monkeypatch.setattr(arm,'require_fresh_feedback_after_pause',
        lambda holding=None:order.append(('refresh',holding)))
    monkeypatch.setattr(gbag_motion,'stream_to_landmark',
        lambda controller,target,holding=None:order.append(('stream',holding)))
    monkeypatch.setattr(Controller,'go',
        lambda controller,target,holding=None:order.append(('endpoint',holding)))
    import motion_transitions
    monkeypatch.setattr(motion_transitions,'execute_route',
        lambda controller,targets,holding=None,**kw:order.append(('route',holding)))
    arm.go(np.zeros(6),holding=.7)
    assert order==([('refresh',.7),('route',.7)] if continuous else
                   [('refresh',.7),('stream',.7),('endpoint',.7)])


def test_open_motion_accepts_recorded_fully_open_feedback_dip(monkeypatch,tmp_path,config):
    import json
    import threading
    from common import NoCamera,Controller
    arm=gbag.BagController(NoCamera(),threading.Event(),tmp_path,20,config=config)
    arm.require_open=True
    def base_state(self,open_required=False,holding=None):
        assert open_required is False
        return {'joints_mdeg':[0]*6}
    monkeypatch.setattr(Controller,'state',base_state)
    feedback={'opening_mm':83.7,'effort_nm':.03,'enabled':True,'status_code':64,'timestamp_s':100.}
    monkeypatch.setattr(arm,'grip',lambda:feedback)
    arm.state()
    feedback['opening_mm']=82.9
    for stamp in (100.02,100.04):
        feedback['timestamp_s']=stamp;arm.state()
    feedback['timestamp_s']=100.06
    with pytest.raises(RuntimeError,match='83.0–86.0'):
        arm.state()
    failure=json.loads((tmp_path/'gripper_open_motion_failure.json').read_text())
    assert failure['feedback']['opening_mm']==82.9


def test_carry_ignores_effort_spikes_but_requires_closed_healthy_gripper(monkeypatch,tmp_path,config):
    import json
    import threading
    from common import NoCamera,Controller
    assert config['force_limit_nm']==.22
    assert config['carry_force_limit_nm']==.30
    arm=gbag.BagController(NoCamera(),threading.Event(),tmp_path,3,config=config)
    monkeypatch.setattr(Controller,'state',lambda *args,**kwargs:{'joints_mdeg':[0]*6})
    feedback={'opening_mm':2.8,'effort_nm':-.6,'enabled':True,
              'status_code':64,'timestamp_s':100.}
    monkeypatch.setattr(arm,'grip',lambda:dict(feedback))
    for _ in range(5):arm.state(holding=2.8)
    feedback['opening_mm']=4.0
    for stamp in (100.02,100.04):
        feedback['timestamp_s']=stamp;arm.state(holding=2.8)
    for _ in range(5):arm.state(holding=2.8)
    feedback['timestamp_s']=100.06
    with pytest.raises(RuntimeError,match='开口反馈越界'):arm.state(holding=2.8)
    failure=json.loads((tmp_path/'gripper_hold_failure.json').read_text())
    assert failure['maximum_feedback_mm']==3.8
    assert failure['torque_trip_enabled'] is False


def test_carry_still_stops_on_gripper_driver_fault(monkeypatch,tmp_path,config):
    import threading
    from common import NoCamera,Controller
    arm=gbag.BagController(NoCamera(),threading.Event(),tmp_path,3,config=config)
    monkeypatch.setattr(Controller,'state',lambda *args,**kwargs:{'joints_mdeg':[0]*6})
    monkeypatch.setattr(arm,'grip',lambda:{'opening_mm':2.8,'effort_nm':-.1,
        'enabled':True,'status_code':65,'timestamp_s':100.})
    with pytest.raises(RuntimeError,match='驱动故障'):
        arm.state(holding=2.8)


def test_screenshot_radians_become_exact_controller_targets(config):
    first,second=gbag.configured_waypoints(config)
    assert first.tolist()==[-149.,63.885,-107.544,0.,0.,0.]
    assert second.tolist()==[-149.,89.840,-46.753,-16.329,-6.016,0.]
    assert config['fixed_j1_allowed_error_deg']==1.5
    with pytest.raises(ValueError):
        gbag.configured_waypoints({**config,'transfer_joint_rad':[-3,0,0,0,0,0]})
    with pytest.raises(ValueError,match='超过'):
        gbag.configured_waypoints({**config,'fixed_j1_command_deg':-148.})


def test_gbag_requires_smooth_motion_before_hardware(tmp_path,config):
    import threading
    from common import NoCamera
    arm=gbag.BagController(NoCamera(),threading.Event(),tmp_path,config=config)
    assert arm.motion=='smooth'
    with pytest.raises(ValueError,match='连续运动'):
        gbag.BagController(NoCamera(),threading.Event(),tmp_path,config=config,motion='step')


def test_table_collision_still_blocks_before_connection(monkeypatch,config):
    assert gbag.waypoint_report(config)['status']=='endpoints_clear'
    # The same low release pose above the front tabletop must still fail.
    config=copy.deepcopy(config)
    config['transfer_joint_rad'][0]=config['release_joint_rad'][0]=0.
    config['fixed_j1_command_deg']=0.
    report=gbag.waypoint_report(config)
    assert report['status']=='blocked'
    assert 'table:link7' in report['waypoints'][1]['problems']
    assert 'table:link8' in report['waypoints'][1]['problems']
    with pytest.raises(gbag.BagPlanningFailure,match='图二'):
        gbag.require_waypoints_clear(config)
    monkeypatch.setattr(gbag,'load_config',lambda *a:config)
    monkeypatch.setattr(sys,'argv',['gbag','--execute','--auto-observe'])
    monkeypatch.setattr(gbag,'context',lambda *a:pytest.fail('created runtime before fixed target rejection'))
    monkeypatch.setattr(gbag,'CameraSource',lambda *a:pytest.fail('opened camera'))
    assert gbag.main()==2


def test_fixed_release_never_substitutes_another_pose(config):
    calls=[]
    class Scene:
        def swept(self,**kw):return self
        def path(self,a,b,*args,**kw):calls.append((a,b))
    first,second=gbag.configured_waypoints(config)
    release=gbag.plan_fixed_release(first,Scene(),config)
    assert release['target_deg']==second.tolist()
    assert np.array_equal(calls[0][0],first) and np.array_equal(calls[0][1],second)
    assert release['release_order']==['image_1','image_2','open']


def test_recorded_upper_strap_is_measured_locally_instead_of_across_whole_loop():
    with np.load(ROOT/'tests/fixtures/gbag_strap_section.npz') as f:
        candidate={'pixel':f['pixel'].tolist(),'contact_surface_m':f['center'].tolist(),'T_base_contact':f['pose'].tolist()}
        pose=gbag.strap_contact_frame(f,f['mask'],f['T'],candidate)
        band=gbag.local_strap_band(f['points'],f['center'],pose)
        width=np.ptp(np.percentile(band[:,1],[2,98]))
        assert .010<width<.020
        assert f['center'][2]>.35
        assert np.allclose(pose[:3,2],f['pose'][:3,2])
        assert np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3))
        assert np.linalg.det(pose[:3,:3])==pytest.approx(1.)


def test_cross_section_excludes_opposite_leg_but_keeps_real_wide_material():
    close=np.c_[np.zeros(50),np.linspace(-.01,.01,50),np.zeros(50)]
    distant=close+[0,.1,0]
    band=gbag.local_strap_band(np.r_[close,distant],np.zeros(3),np.eye(4))
    assert np.ptp(band[:,1])==pytest.approx(.02)
    continuous=np.c_[np.zeros(100),np.linspace(-.04,.04,100),np.zeros(100)]
    assert np.ptp(gbag.local_strap_band(continuous,np.zeros(3),np.eye(4))[:,1])>.07


def test_pad_sweep_includes_outer_finger_thickness_but_not_proximal_shaft():
    points=np.array([[0,.053,.12],[0,-.05,.12],[0,0,.07],[0,.08,.12]])
    assert gbag.pad_contact_material(points,np.eye(4)).tolist()==[True,True,False,False]


def test_approach_tilt_preserves_material_point_and_closing_axis():
    pose=np.eye(4);pose[:3,:3]=gbag.Rotation.from_euler('xyz',[12,75,-15],degrees=True).as_matrix()
    pose[:3,3]=[.47,-.07,.35];candidate={'T_base_contact':pose.tolist()}
    for tilt in (0,-20,20,-35,35):
        result=gbag.handle_approach_pose(candidate,tilt)
        assert np.allclose(result[:3,3],pose[:3,3])
        assert np.allclose(result[:3,1],pose[:3,1])
        assert np.degrees(np.arccos(np.clip(result[:3,2]@pose[:3,2],-1,1)))==pytest.approx(abs(tilt),abs=1e-6)
    assert candidate['T_base_contact']==pose.tolist()
    assert np.allclose(gbag.handle_approach_pose(candidate,60)[:3,3],pose[:3,3])
    with pytest.raises(ValueError):gbag.handle_approach_pose(candidate,81)


def test_approach_yaw_adds_bounded_in_plane_ik_alternatives():
    pose=np.eye(4);pose[:3,3]=[.47,-.07,.35]
    candidate={'T_base_contact':pose.tolist()}
    result=gbag.handle_approach_pose(candidate,20,False,-15)
    assert np.allclose(result[:3,3],pose[:3,3])
    assert np.linalg.det(result[:3,:3])==pytest.approx(1.)
    assert np.linalg.det(gbag.handle_approach_pose(candidate,78,False,-58)[:3,:3])==pytest.approx(1.)
    with pytest.raises(ValueError,match='偏转'):gbag.handle_approach_pose(candidate,0,False,61)


def test_extended_orientations_are_opt_in_and_keep_normal_search_first(config):
    assert len(gbag.configured_approach_orientations(config))==30
    expanded={**config,'extended_approach_orientations_deg':[[78,-58],[78,58]]}
    variants=gbag.configured_approach_orientations(expanded)
    assert len(variants)==34
    assert all(row[3]=='local_strap_frame' for row in variants[:30])
    assert variants[30:]==[(78.,-58.,False,'reach_boundary_fallback'),
                           (78.,-58.,True,'reach_boundary_fallback'),
                           (78.,58.,False,'reach_boundary_fallback'),
                           (78.,58.,True,'reach_boundary_fallback')]


def test_diagonal_handle_opening_accounts_for_yaw_projection(config):
    candidate={'visible_strap_width_m':.029}
    assert gbag.require_diagonal_handle_opening(candidate,-58,config)==pytest.approx(
        .029/np.cos(np.radians(58)))
    with pytest.raises(RuntimeError,match='投影带宽'):
        gbag.require_diagonal_handle_opening({'visible_strap_width_m':.031},-60,config)


def test_base_frame_fallback_is_bounded_by_current_strap_measurement():
    measured=np.eye(4);candidate={'T_base_contact':measured.tolist()}
    rotation=gbag.Rotation.from_euler('zy',[45,60],degrees=True).as_matrix()
    pose,tilt,yaw=gbag.base_frame_approach_pose(candidate,rotation)
    assert np.allclose(pose[:3,3],0.)
    assert tilt==pytest.approx(60.) and yaw==pytest.approx(45.)
    bad=gbag.Rotation.from_euler('y',81,degrees=True).as_matrix()
    with pytest.raises(RuntimeError,match='与本轮提手不一致'):
        gbag.base_frame_approach_pose(candidate,bad)


def test_base_frame_rotation_config_requires_a_right_handed_rotation(config):
    assert gbag.configured_base_approach_rotations(config)==[]
    rotation=gbag.Rotation.from_euler('xyz',[10,20,30],degrees=True).as_matrix()
    result=gbag.configured_base_approach_rotations({
        **config,'base_frame_approach_rotations':[rotation.tolist()]})
    assert len(result)==1 and np.allclose(result[0],rotation)
    with pytest.raises(ValueError,match='正交右手'):
        gbag.configured_base_approach_rotations({
            **config,'base_frame_approach_rotations':[np.diag([1,1,-1]).tolist()]})


def test_base_frame_clearance_adjustments_stay_on_real_distal_pad(config):
    pose=np.eye(4);candidate={'contact_surface_m':[0.,0.,0.]}
    nominal=gbag.position_grasp_flange(pose,config['tcp_m'],0.,.006)
    shifted=gbag.position_grasp_flange(pose,config['tcp_m'],.008,.004)
    assert gbag.require_detected_contact_on_pad(candidate,nominal).tolist()==pytest.approx(
        [0.,.0027,.114])
    assert gbag.require_detected_contact_on_pad(candidate,shifted).tolist()==pytest.approx(
        [-.008,.0027,.116])
    outside=gbag.position_grasp_flange(pose,config['tcp_m'],.020,.004)
    with pytest.raises(RuntimeError,match='夹爪末端夹持垫'):
        gbag.require_detected_contact_on_pad(candidate,outside)


def test_base_frame_clearance_adjustment_config_is_tightly_bounded(config):
    assert gbag.configured_base_grasp_adjustments(config)==[(0.,.006,'nominal_contact_center')]
    adjusted={**config,'base_frame_grasp_adjustments_m':[[.008,.004],[-.008,.002]]}
    assert gbag.configured_base_grasp_adjustments(adjusted)==[
        (0.,.006,'nominal_contact_center'),(.008,.004,'configured_palm_clearance'),
        (-.008,.002,'configured_palm_clearance')]
    for rows in ([[.009,.004]],[[0,.001]],[[float('nan'),.004]],'bad'):
        with pytest.raises(ValueError,match='基座系夹持微调'):
            gbag.configured_base_grasp_adjustments({
                **config,'base_frame_grasp_adjustments_m':rows})


def test_planning_candidates_keep_first_and_cover_handle_span():
    rows=[{'pixel':[index,0],'contact_surface_m':[index*.001,0.,0.]}
          for index in range(17)]
    selected=gbag.select_planning_candidates(rows,4)
    assert selected[0] is rows[0]
    assert [row['pixel'][0] for row in selected]==[0,16,8,4]


def test_contact_constrained_ik_is_searched_before_fixed_and_generic_grid():
    c=gbag.load_config(Path(gbag.__file__).with_name('gbag3_config.json'))
    candidates=[{'pixel':[1,1],'contact_surface_m':[0,0,0],
                 'T_base_contact':np.eye(4).tolist()},
                {'pixel':[2,2],'contact_surface_m':[.01,0,0],
                 'T_base_contact':np.eye(4).tolist()}]
    variants=gbag.ordered_grasp_variants(candidates,c)
    seeds_per_candidate=1+len(c['contact_ik_seed_joint_deg'])
    contact_count=len(candidates)*seeds_per_candidate
    base_count=(len(c['base_frame_approach_rotations'])
                *len(gbag.configured_base_grasp_adjustments(c))*2*len(candidates))
    orientations=gbag.configured_approach_orientations(c)
    fallback_count=(min(30,c.get('planning_local_orientation_fallbacks',30))
                    +min(len(orientations)-30,
                         c.get('planning_extended_orientation_fallbacks',16)))
    expected_per_candidate=(len(c['base_frame_approach_rotations'])
                            *len(gbag.configured_base_grasp_adjustments(c))*2
                            +fallback_count+seeds_per_candidate)
    assert len(variants)==expected_per_candidate*len(candidates)
    assert all(row[5]=='contact_constrained_ik' for row in variants[:contact_count])
    assert variants[0][0] is candidates[0]
    assert variants[1][0] is candidates[0]
    assert variants[0][10:]==(0,None)
    assert variants[1][10]==1
    assert np.allclose(variants[1][11],c['contact_ik_seed_joint_deg'][0])
    assert variants[2][0] is candidates[1]
    assert all(row[5]=='base_frame_reach_fallback'
               for row in variants[contact_count:contact_count+base_count])
    first_relative=contact_count+base_count
    assert variants[first_relative][0] is candidates[0]
    assert variants[first_relative+1][0] is candidates[1]
    assert variants[first_relative][2:4]==(-20,-15)
    assert variants[first_relative+1][2:4]==(-20,-15)


def test_contact_constrained_ik_preserves_measured_pad_contact(config):
    q=np.array([-120.,80.,-90.,20.,-30.,15.])
    pose=gbag.model_pose(q,gbag.guard.CAL['robot_model'])
    local=np.asarray(config['tcp_m'])-np.array([0.,0.,config['handle_insert_m']])
    contact=pose[:3,3]+pose[:3,:3]@local
    candidate={'contact_surface_m':contact.tolist(),
               'T_base_contact':np.r_[np.c_[pose[:3,:3],contact],[[0,0,0,1]]].tolist()}
    solved,actual,report=gbag.solve_handle_contact_ik(candidate,q,config)
    predicted=actual[:3,3]+actual[:3,:3]@local
    assert predicted.tolist()==pytest.approx(contact.tolist(),abs=.0005)
    assert report['position_error_mm']<=.5
    assert report['closing_axis_error_deg']<=60.
    assert np.all(solved>np.asarray(gbag.LIMITS_MDEG)[:,0]/1000+.5)
    assert np.all(solved<np.asarray(gbag.LIMITS_MDEG)[:,1]/1000-.5)


def test_preferred_transfer_detour_is_checked_first():
    start=np.zeros(6);target=np.array([-10.,20.,-30.,10.,10.,-10.])
    preferred=start.copy();preferred[[1,3]]=target[[1,3]]
    class Scene:
        def check(self,*args,**kwargs):pass
        def path(self,a,b,*args,**kwargs):
            a,b=np.asarray(a),np.asarray(b)
            if np.allclose(a,start) and np.allclose(b,target):
                raise RuntimeError('direct blocked')
            if np.allclose(a,start) and not np.allclose(b,preferred):
                raise RuntimeError('wrong detour')
    waypoints,report=gbag.plan_transfer_path(
        Scene(),start,target,preferred_joint_sets=[(2,4)],max_detour_candidates=1)
    assert np.allclose(waypoints,[preferred])
    assert report['detour_candidates_tested']==1
    assert report['staged_joint_indices']==[2,4]


@pytest.mark.parametrize('key,value',[
    ('planning_max_grasp_candidates',0),
    ('planning_max_grasp_candidates',True),
    ('contact_ik_seed_joint_deg',[[0,0,0]]),
    ('contact_ik_seed_joint_deg',[[-150,0,0,0,0,0]]),
    ('transfer_max_detour_candidates_per_grasp',63),
    ('transfer_preferred_staged_joint_sets',[[0]]),
    ('second_view_joint_offsets_deg',[[20,0,0,0,0,0]]),
    ('second_view_edge_margin_px',10),
    ('multiview_candidate_match_m',.050),
])
def test_planning_optimization_config_is_bounded(config,tmp_path,key,value):
    path=tmp_path/'bad.json';path.write_text(json.dumps({**config,key:value}))
    with pytest.raises(ValueError):gbag.load_config(path)


def test_adaptive_second_view_is_triggered_by_edge_or_early_reach(monkeypatch):
    frame={};geometry={'source_joint_deg':[0]*6,'handle_points_m':[[0,0,1]]*8,
                       'depth_valid_fraction':1.,'surface_rms_mm':.5}
    config={'adaptive_second_view':True,'second_view_edge_margin_px':50}
    monkeypatch.setattr(gbag,'projected_handle_metrics',lambda *args:{
        'edge_margin_px':20.,'visible_fraction':1.})
    assert gbag.adaptive_second_view_reasons(frame,geometry,config)==[
        '提手靠近第一视角画面边缘']
    monkeypatch.setattr(gbag,'projected_handle_metrics',lambda *args:{
        'edge_margin_px':80.,'visible_fraction':1.})
    error=gbag.BagPlanningFailure('x',{'candidate_rejection_details':[
        {'stage':'pregrasp_ik'},{'stage':'approach_joint_envelope'}]})
    assert gbag.adaptive_second_view_reasons(frame,geometry,config,error)==[
        '第一视角候选仅到达抓取逆解或关节包络阶段']


def test_complete_reliable_edge_view_is_planned_before_second_view(monkeypatch):
    frame={};geometry={'source_joint_deg':[0]*6,'handle_points_m':[[0,0,1]]*8,
                       'depth_valid_fraction':1.,'surface_rms_mm':.8}
    config={'adaptive_second_view':True,'second_view_edge_margin_px':50}
    metrics={'edge_margin_px':29.,'visible_fraction':1.}
    monkeypatch.setattr(gbag,'projected_handle_metrics',lambda *args:metrics)
    assert gbag.adaptive_second_view_reasons(frame,geometry,config)==[
        '提手靠近第一视角画面边缘']
    readiness=gbag.first_view_planning_readiness(frame,geometry,config)
    assert readiness['ready'] is True
    assert readiness['checks']['minimum_edge_margin_px']==12.

    metrics['visible_fraction']=.9
    assert gbag.first_view_planning_readiness(frame,geometry,config)['ready'] is False
    metrics.update(visible_fraction=1.,edge_margin_px=5.)
    assert gbag.first_view_planning_readiness(frame,geometry,config)['ready'] is False
    metrics['edge_margin_px']=29.;geometry['depth_valid_fraction']=.7
    assert gbag.first_view_planning_readiness(frame,geometry,config)['ready'] is False


def test_adaptive_second_view_selects_checked_information_gain(monkeypatch):
    geometry={'source_joint_deg':[0.]*6,'handle_points_m':[[0,0,1]]*8}
    config={'second_view_joint_offsets_deg':[[5,0,0,0,0,0],[10,0,0,0,0,0]],
            'second_view_edge_margin_px':50}
    monkeypatch.setattr(gbag,'projected_handle_metrics',lambda frame,q,points:{
        'edge_margin_px':float(q[0]*10+5),'visible_fraction':1.,
        'bounds_px':[[1,1],[2,2]],'center_px':[1.5,1.5]})
    monkeypatch.setattr(gbag.guard,'camera',lambda q:np.array([
        [1,0,0,float(q[0])/100],[0,1,0,0],[0,0,1,0],[0,0,0,1]],float))
    paths=[]
    class Scene:
        def __init__(self,*args):pass
        def path(self,a,b,*args):paths.append(np.asarray(b).tolist())
    monkeypatch.setattr(gbag,'BagScene',Scene)
    report=gbag.plan_adaptive_second_view({},geometry,config)
    assert report['selected']['target_deg']==[10.,0.,0.,0.,0.,0.]
    assert report['selected']['camera_baseline_m']==pytest.approx(.1)
    assert paths==[[5.,0.,0.,0.,0.,0.],[10.,0.,0.,0.,0.,0.]]
    assert report['motion_commanded'] is False


def test_multiview_geometry_matches_same_handle_and_keeps_union_envelope():
    points=np.c_[np.linspace(0,.07,20),np.zeros(20),np.ones(20)*.4]
    pose=np.eye(4);pose[:3,3]=points[5]
    candidate={'pixel':[10,10],'contact_surface_m':points[5].tolist(),
               'T_base_contact':pose.tolist(),'visible_strap_width_m':.02}
    first={'body_center_m':[0,0,.2],'body_lower_m':[-.1,-.1,0],
           'body_upper_m':[.1,.1,.4],'body_bottom_height_m':.001,
           'handle_points_m':points.tolist(),'grasp_candidates':[candidate],
           'source_joint_deg':[0]*6}
    shifted=points+np.array([.004,0,0]);pose2=pose.copy();pose2[:3,3]+=np.array([.004,0,0])
    candidate2={**candidate,'pixel':[20,20],'contact_surface_m':shifted[5].tolist(),
                'T_base_contact':pose2.tolist(),'mask_key':'handle_2'}
    second={**first,'body_center_m':[.004,0,.2],'body_lower_m':[-.08,-.12,.01],
            'body_upper_m':[.12,.08,.39],'body_bottom_height_m':.002,
            'handle_points_m':shifted.tolist(),'grasp_candidates':[candidate2],
            'source_joint_deg':[10,0,0,0,0,0]}
    fused,evidence=gbag.fuse_multiview_geometry(first,second,{
        'multiview_candidate_match_m':.025})
    assert evidence['status']=='same_handle_multiview_verified'
    assert evidence['matched_grasp_candidate_count']==1
    assert fused['contact_surface_m']==pytest.approx((points[5]+[.002,0,0]).tolist())
    assert fused['body_lower_m']==[-.1,-.12,0.]
    assert fused['body_upper_m']==[.12,.1,.4]
    wrong={**second,'body_center_m':[.2,0,.2]}
    with pytest.raises(RuntimeError,match='袋身中心不一致'):
        gbag.fuse_multiview_geometry(first,wrong,{'multiview_candidate_match_m':.025})


def test_planning_failure_reports_only_deepest_primary_blocker():
    labels={'pregrasp_ik':'预抓取IK','image_1_endpoint':'图一终点'}
    rows=[{'stage':'pregrasp_ik','error':'IK失败'} for _ in range(20)]
    rows += [{'stage':'image_1_endpoint','error':'袋身包络碰撞：link4'} for _ in range(3)]
    summary=gbag.planning_failure_summary(rows,labels)
    assert summary=='最深可达图一终点，主要阻塞：袋身包络碰撞：link4（3 个候选）'
    assert 'IK失败' not in summary


def test_planning_failure_does_not_report_orientation_when_pregrasp_was_reached():
    labels={'grasp_orientation':'斜向夹持开口','pregrasp_ik':'预抓取IK'}
    rows=[{'stage':'grasp_orientation','error':'备用方向不一致'} for _ in range(10)]
    rows += [{'stage':'pregrasp_ik','error':'IK失败'} for _ in range(92)]
    summary=gbag.planning_failure_summary(rows,labels)
    assert summary=='最深可达预抓取IK，主要阻塞：IK失败（92 个候选）'


def test_transfer_path_uses_fully_checked_joint_staging_detour():
    start=np.zeros(6);target=np.array([-10.,20.,-30.,10.,10.,-10.])
    expected=start.copy();expected[1:3]=target[1:3]

    class Scene:
        def __init__(self):self.paths=[];self.checks=[]
        def check(self,q,*args,**kwargs):self.checks.append(np.asarray(q).tolist())
        def path(self,a,b,*args,**kwargs):
            a,b=np.asarray(a),np.asarray(b);self.paths.append((a.tolist(),b.tolist()))
            if np.allclose(a,start) and np.allclose(b,target):
                raise RuntimeError('direct gripper_base collision')
            if np.allclose(a,start) and not np.allclose(b,expected):
                raise RuntimeError('candidate blocked')

    scene=Scene()
    waypoints,report=gbag.plan_transfer_path(scene,start,target)
    assert np.allclose(waypoints,[expected])
    assert report['method']=='one_bend_joint_staging'
    assert report['staged_joint_indices']==[2,3]
    assert report['direct_error']=='direct gripper_base collision'
    assert report['detour_candidates_tested']==9
    assert scene.paths[-2:]==[(start.tolist(),expected.tolist()),
                             (expected.tolist(),target.tolist())]
    assert expected.tolist() in scene.checks


def test_coarse_rejection_still_requires_every_fine_collision_sample():
    scene=gbag.BagScene.__new__(gbag.BagScene);seen=[]
    scene.check=lambda q,*a,**kw:seen.append(q[0])
    a=np.zeros(6);b=np.array([9.5,0,0,0,0,0])
    scene.path(a,b,.07,lambda:None)
    assert sorted(seen)==np.arange(0,10,.5).tolist()
    def check(q,*args,**kwargs):
        if q[0]==.5:raise RuntimeError('fine-only collision')
    scene.check=check
    with pytest.raises(RuntimeError,match='fine-only') as error:scene.path(a,b,.07,lambda:None)
    assert error.value.collision_joint_deg==[.5,0,0,0,0,0]


def test_handle_duplicate_is_not_a_second_bag_but_separate_bags_still_are():
    big=np.zeros((100,100),bool);big[10:95,10:95]=True
    handle=np.zeros_like(big);handle[10:30,40:55]=True
    masks={'big':big,'handle':handle,'small':handle.copy()}
    parent={'category':'takeout_bag','bbox':[10,10,95,95],'mask_score':1.,'mask_key':'big',
            'parts':[{'kind':'handle_material','mask_key':'handle'}]}
    duplicate={'category':'takeout_bag','bbox':[40,10,55,30],'mask_score':1.,'mask_key':'small','parts':[]}
    assert gbag.select_bag([parent,duplicate],None,(100,100),masks)==parent
    masks['small']=np.roll(handle,40,axis=0)
    with pytest.raises(RuntimeError,match='唯一完整'):gbag.select_bag([parent,duplicate],None,(100,100),masks)


def test_target_recheck_uses_fixed_reference_support_and_rejects_motion(monkeypatch):
    monkeypatch.setattr(gbag.guard,'camera',lambda q:np.eye(4))
    depth=np.full((80,100),.5)
    consensus=depth.copy();consensus[:,::2]=np.nan
    rng=np.random.default_rng(5)
    frame={'depth':depth,'depth_consensus_m':consensus,
           'color':rng.integers(0,255,(80,100,3),dtype=np.uint8),'joint_deg':np.zeros(6),
           'camera_matrix':np.array([[200.,0,50],[0,200,40],[0,0,1]]),'distortion':np.zeros(5)}
    mask=np.ones_like(depth,dtype=bool)
    g={'body_lower_m':[-.3,-.3,.45],'body_upper_m':[.3,.3,.55],'contact_surface_m':[0,0,.5]}
    fresh={**frame,'depth':depth+.02}
    result=gbag.recheck_bag_target(frame,fresh,mask,g)
    assert result['body']['reference_points']==4000
    assert result['selected_handle']['p90_depth_change_mm']==0
    assert result['selected_handle']['texture_required'] is False
    assert 'whole body RGB-D motion' in result['policy']
    # Agreement in the remaining pixels must never mask moved/missing support.
    moved={**fresh,'depth_consensus_m':consensus+.01}
    with pytest.raises(RuntimeError,match='深度变化'):
        gbag.recheck_bag_target(frame,moved,mask,g)
    missing=consensus.copy();missing[:,30:]=np.nan
    with pytest.raises(RuntimeError,match='新深度不足'):
        gbag.recheck_bag_target(frame,{**fresh,'depth_consensus_m':missing},mask,g)
    narrow=consensus.copy();narrow[:,:45]=np.nan;narrow[:,55:]=np.nan
    with pytest.raises(RuntimeError,match='覆盖不足'):
        gbag.recheck_bag_target({**frame,'depth_consensus_m':narrow},fresh,mask,g)


def test_textureless_handle_depth_support_still_rejects_real_depth_motion():
    reference={'depth':np.full((20,20),.5)}
    mask=np.zeros((20,20),bool);mask[5:15,5:15]=True
    stable={'depth':reference['depth'].copy()}
    evidence=gbag.check_depth_support_unchanged(reference,stable,mask)
    assert evidence['texture_required'] is False
    assert evidence['valid_depth_points']==100
    moved={'depth':stable['depth'].copy()};moved['depth'][mask]+=.01
    with pytest.raises(RuntimeError,match='深度变化'):
        gbag.check_depth_support_unchanged(reference,moved,mask)


def test_target_recheck_retries_only_transient_missing_depth_before_motion(monkeypatch,tmp_path):
    frames=[{'color':np.zeros((2,2,3),np.uint8),'depth':np.ones((2,2))}
            for _ in range(2)]
    events=[]
    class Arm:
        run=tmp_path
        def __init__(self):self.captures=0
        def cancel_check(self):pass
        def capture(self):
            frame=frames[self.captures];self.captures+=1
            return frame,np.zeros(6)
        def event(self,*args,**kwargs):events.append((args,kwargs))
    checks=[RuntimeError('目标的新深度不足，请重新识别'),{'stable':True}]
    checks[0].target_recheck_stage='selected_handle'
    checks[0].depth_evidence={'fresh_valid_depth_fraction':.62}
    def recheck(*args):
        result=checks.pop(0)
        if isinstance(result,Exception):raise result
        return result
    monkeypatch.setattr(gbag,'recheck_bag_target',recheck)
    monkeypatch.setattr(gbag,'save_frame',lambda *args:None)
    arm=Arm()
    _,_,evidence=gbag.capture_target_recheck(arm,{},np.ones((2,2),bool),
        {'source_joint_deg':[0]*6},{'target_recheck_capture_attempts':3})
    assert arm.captures==2 and len(events)==1
    assert evidence['capture_attempt']==2 and evidence['depth_thresholds_unchanged'] is True
    assert evidence['capture_attempts'][0]['depth_evidence']['fresh_valid_depth_fraction']==.62
    report=json.loads((tmp_path/'target_recheck_attempts.json').read_text())
    assert report['status']=='passed' and report['motion_commanded'] is False


def test_target_recheck_never_retries_changed_target_or_joints(monkeypatch,tmp_path):
    frame={'color':np.zeros((2,2,3),np.uint8),'depth':np.ones((2,2))}
    class Arm:
        run=tmp_path
        def __init__(self,q):self.q=np.asarray(q,float);self.captures=0
        def cancel_check(self):pass
        def capture(self):self.captures+=1;return frame,self.q
        def event(self,*args,**kwargs):pytest.fail('non-transient fault must not retry')
    monkeypatch.setattr(gbag,'save_frame',lambda *args:None)
    monkeypatch.setattr(gbag,'recheck_bag_target',
        lambda *args:(_ for _ in ()).throw(RuntimeError('识别后目标深度变化，请重新识别')))
    arm=Arm(np.zeros(6))
    with pytest.raises(RuntimeError,match='深度变化'):
        gbag.capture_target_recheck(arm,{},np.ones((2,2),bool),
            {'source_joint_deg':[0]*6},{'target_recheck_capture_attempts':3})
    assert arm.captures==1
    arm=Arm([.31,0,0,0,0,0])
    with pytest.raises(RuntimeError,match='起点已改变'):
        gbag.capture_target_recheck(arm,{},np.ones((2,2),bool),
            {'source_joint_deg':[0]*6},{'target_recheck_capture_attempts':3})
    assert arm.captures==1


def test_target_recheck_stops_after_bounded_missing_depth_retries(monkeypatch,tmp_path):
    frame={'color':np.zeros((2,2,3),np.uint8),'depth':np.ones((2,2))}
    class Arm:
        run=tmp_path
        def __init__(self):self.captures=0
        def cancel_check(self):pass
        def capture(self):self.captures+=1;return frame,np.zeros(6)
        def event(self,*args,**kwargs):pass
    monkeypatch.setattr(gbag,'save_frame',lambda *args:None)
    def fail(*args):
        error=RuntimeError('目标的新深度不足，请重新识别')
        error.target_recheck_stage='selected_handle';raise error
    monkeypatch.setattr(gbag,'recheck_bag_target',fail)
    arm=Arm()
    with pytest.raises(RuntimeError,match='新深度不足') as caught:
        gbag.capture_target_recheck(arm,{},np.ones((2,2),bool),
            {'source_joint_deg':[0]*6},{'target_recheck_capture_attempts':3})
    assert arm.captures==3
    assert caught.value.vision_evidence['maximum_attempts']==3
    assert caught.value.vision_evidence['motion_commanded'] is False


def test_failed_auto_patch_checks_nearby_material_but_explicit_pixel_is_strict(monkeypatch):
    monkeypatch.setattr(gbag,'handle_pixels',lambda *a:[[20,20]])
    tried=[]
    def measure(*args):
        xy=args[-1];tried.append(xy)
        if xy!=[24,16]:raise RuntimeError('mixed depth')
        return {'pixel':xy}
    monkeypatch.setattr(gbag,'surface_candidate',measure)
    mask=np.ones((50,50),bool)
    candidates,_=gbag.measured_handle_candidates({},mask,np.eye(4),.9)
    assert candidates==[{'pixel':[24,16]}]
    tried.clear()
    candidates,_=gbag.measured_handle_candidates({},mask,np.eye(4),.9,[20,20])
    assert candidates==[] and tried==[[20,20]]


def test_only_upper_bag_parts_can_remove_material_from_body_envelope():
    bag={'bbox':[100,20,500,500]}
    assert gbag.handle_part_in_upper_bag({'bbox':[200,30,300,220]},bag)
    assert not gbag.handle_part_in_upper_bag({'bbox':[200,380,300,490]},bag)


def test_flexible_handle_keeps_pickup_pose_then_centres_body_under_gravity():
    body=np.array([[.4,-.1,.0],[.6,.1,.3]])
    center=np.array([.5,0,.15]);anchor=np.array([.56,.03,.35])
    delta=np.array([.1,-.2,.02]);rot=np.eye(3)
    initial,settle=gbag.hanging_body(body,center,anchor,rot,delta,0.)
    assert settle==0 and np.allclose(initial,body+delta)
    carried,settle=gbag.hanging_body(body,center,anchor,rot,delta,np.radians(150))
    assert settle==1
    assert np.allclose((carried[0]+carried[1])[:2]/2,(anchor+delta)[:2])
    # Dimensions and vertical suspension length are preserved.
    assert np.allclose(np.ptp(carried,axis=0),np.ptp(body,axis=0))


def test_fixed_table_plane_uses_completed_demo_calibration():
    c=gbag.load_config(gbag.CONFIG)
    table=gbag.configured_table(c)
    normal=np.asarray(table['normal'])
    height=-(normal[0]*.48+table['offset'])/normal[2]
    assert table['live_fit'] is False
    assert table['depth_source']=='fixed_setup_calibration'
    assert .005 < height < .015


def test_gbag_controller_applies_boundary_tolerance_to_initial_feedback():
    arm=object.__new__(gbag.BagController)
    arm.check_feedback_targets([0,-1,1,0,-35978,0])
    for stamp in (100.,100.02):
        arm.last_feedback_state={'timestamps':[stamp]*3}
        arm.check_feedback_targets([0,-301,0,0,-35978,0])
    arm.last_feedback_state={'timestamps':[100.04]*3}
    with pytest.raises(ValueError,match='关节 2'):
        arm.check_feedback_targets([0,-301,0,0,-35978,0])


def test_soft_handle_contact_is_allowed_only_on_distal_fingers_during_grasp():
    assert gbag.soft_handle_finger_contact('link7',True)
    assert gbag.soft_handle_finger_contact('link8',True)
    assert not gbag.soft_handle_finger_contact('link8',False)
    assert not gbag.soft_handle_finger_contact('gripper_base',True)
    assert not gbag.soft_handle_finger_contact('link6',True)
