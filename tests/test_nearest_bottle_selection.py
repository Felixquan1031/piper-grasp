"""Multi-instance bottle choice from real calibrated depth; no device access."""
import contextlib
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'examples/piper_samples'))
import bottle_pick as pick
from bottle_target_selection import select_bottle_target,BottleSelectionError
import multiclass_vision_worker as vision


def scene():
    shape=(100,160)
    frame={'color':np.zeros((*shape,3),np.uint8),'depth':np.full(shape,.9),
           'camera_matrix':np.array([[160.,0.,80.],[0.,160.,50.],[0.,0.,1.]]),
           'distortion':np.zeros(8),'joint_deg':np.zeros(6),'timestamp_s':100.}
    objects=[];masks={}
    for index,(box,depth,score) in enumerate((([15,15,65,85],.65,.99),([95,30,120,70],.42,.35)),1):
        mask=np.zeros(shape,bool);mask[box[1]:box[3],box[0]:box[2]]=True
        key='bottle_'+str(index);masks[key]=mask;frame['depth'][mask]=depth
        objects.append({'id':str(index),'category':'bottle','bbox':box,'score':score,
                        'mask_key':key,'mask_score':.99})
    return frame,objects,masks


def test_nearest_camera_surface_beats_confidence_box_area_and_input_order():
    frame,objects,masks=scene()
    frame['depth'][~(masks['bottle_1']|masks['bottle_2'])]=.06
    for candidates in (objects,list(reversed(objects))):
        selected,mask,report=select_bottle_target(frame,candidates,masks)
        assert selected['id']=='2'
        np.testing.assert_array_equal(mask,masks['bottle_2'])
        assert report['selected_distance_m']==pytest.approx(.425,abs=.01)
        assert report['reference_frame']=='camera_optical'
        assert report['distance_metric']=='median_euclidean_surface_range_m'
        assert {row['id']:row['distance_rank'] for row in report['candidates']}=={'1':2,'2':1}


def test_three_dimensional_range_is_not_optical_z_only():
    frame,objects,masks=scene()
    frame['camera_matrix']=np.array([[40.,0.,107.],[0.,160.,50.],[0.,0.,1.]])
    frame['depth'][masks['bottle_1']]=.30
    frame['depth'][masks['bottle_2']]=.50
    selected,_,report=select_bottle_target(frame,objects,masks)
    assert selected['id']=='2'
    assert report['candidates'][0]['distance_m']>report['candidates'][1]['distance_m']


def test_range_does_not_depend_on_robot_base_pose():
    frame,objects,masks=scene()
    first=select_bottle_target(frame,objects,masks)[2]
    frame['joint_deg']=np.array([90.,60.,-75.,0.,30.,0.])
    second=select_bottle_target(frame,objects,masks)[2]
    assert first==second


def test_original_depth_range_and_robust_median_ignore_holes_and_sparse_outliers():
    frame,objects,masks=scene()
    y,x=np.where(masks['bottle_1'])
    frame['depth'][y[:12],x[:12]]=[np.nan,0.,.01,1.5,.06,.06,.06,.06,.06,.06,.06,.06]
    selected,_,report=select_bottle_target(frame,objects,masks)
    assert selected['id']=='2'
    assert report['candidates'][0]['valid_depth_pixels']==int(masks['bottle_1'].sum())-4


def test_all_missing_depth_has_selection_diagnostics():
    frame,objects,masks=scene();frame['depth'][:]=0.
    with pytest.raises(BottleSelectionError,match='均缺少有效实测深度') as error:
        select_bottle_target(frame,objects,masks)
    assert error.value.selection_report['selected_id'] is None
    assert all(row['unranked_reason']=='no_valid_measured_depth'
               for row in error.value.selection_report['candidates'])


def test_unmeasurable_instance_is_logged_without_inventing_a_distance():
    frame,objects,masks=scene();frame['depth'][masks['bottle_1']]=0.
    selected,_,report=select_bottle_target(frame,objects,masks)
    assert selected['id']=='2'
    assert report['candidates'][0]['distance_m'] is None
    assert report['candidates'][0]['valid_depth_pixels']==0


def test_nearest_low_quality_mask_is_not_silently_replaced_by_a_farther_target():
    frame,objects,masks=scene();objects[1]['mask_score']=.6
    assert select_bottle_target(frame,objects,masks)[0]['id']=='2'


def test_explicit_pixel_can_choose_the_farther_instance():
    frame,objects,masks=scene()
    selected,_,report=select_bottle_target(frame,objects,masks,pixel=[40,40])
    assert selected['id']=='1' and report['policy']=='pixel'


@pytest.mark.parametrize('pixel',[[0,0],[100,40]])
def test_pixel_still_requires_one_unambiguous_box(pixel):
    frame,objects,masks=scene()
    if pixel==[100,40]:objects[0]['bbox']=[0,0,150,90]
    with pytest.raises(BottleSelectionError):select_bottle_target(frame,objects,masks,pixel=pixel)


def test_single_mode_restores_original_multi_bottle_rejection():
    frame,objects,masks=scene()
    with pytest.raises(BottleSelectionError,match='检出 2 个'):select_bottle_target(frame,objects,masks,policy='single')
    assert select_bottle_target(frame,objects[:1],masks,policy='single')[0]['id']=='1'


def test_single_bottle_keeps_geometry_callers_without_new_depth_requirements():
    _,objects,masks=scene()
    selected,_,report=select_bottle_target({},objects[:1],masks)
    assert selected['id']=='1' and report['selected_distance_m'] is None
    with pytest.raises(BottleSelectionError,match='缺少本帧 RGB-D'):
        select_bottle_target({},objects,masks)


@pytest.mark.parametrize('arguments,policy',[([], 'nearest'),(['--bottle-target','single'], 'single')])
def test_terminal_target_policy_is_ephemeral_and_checked_before_device_start(monkeypatch,capsys,arguments,policy):
    config=pick.load_config(pick.CONFIG)
    monkeypatch.setattr(pick,'load_config',lambda path:config)
    monkeypatch.setattr(pick,'waypoint_report',lambda c:{'selection_policy':c['bottle_target_selection']})
    monkeypatch.setattr(pick,'CameraSource',lambda:pytest.fail('offline argument check started a camera'))
    monkeypatch.setattr(sys,'argv',['bottle_pick.py','--check-waypoints',*arguments])
    pick.main()
    assert json.loads(capsys.readouterr().out)['selection_policy']==policy


@pytest.mark.parametrize('failure',[None,'geometry','mask_quality'])
def test_recognition_keeps_each_attempt_across_consensus_and_skips_rejected_nearest(monkeypatch,tmp_path,failure):
    frame,objects,masks=scene()
    if failure=='mask_quality':objects[1]['mask_score']=.6
    mask_file=tmp_path/'masks.npz';np.savez(mask_file,**masks)
    client=SimpleNamespace(analyze=lambda *args:{'objects':objects,'masks_path':str(mask_file)})
    monkeypatch.setattr(pick,'save_frame',lambda *args:None)
    monkeypatch.setattr(pick,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(pick.guard,'camera',lambda q:np.eye(4))
    measured=[]
    def measure(observation,transform,detections,center,*,object_mask):
        measured.append(observation)
        obj=next(obj for obj in objects if obj['bbox']==detections[0]['bbox'])
        assert detections==[{'bbox':obj['bbox'],'confidence':obj['score']}]
        np.testing.assert_array_equal(object_mask,masks[obj['mask_key']])
        if failure=='geometry' and obj['id']=='2':
            return {'objects':[],'rejected':[{'reason':'fixture geometry failure'}]}
        return {'objects':[{'radius_m':.028,'axis':[0,0,1],
            'bottom_center_m':[.4,0,0],'height_m':.17}],'rejected':[]}
    monkeypatch.setattr(pick,'measure_scene',measure)
    selected=[]
    def finish(f,g,run,c,obj,mask,measurement):
        selected.append(obj)
        return g
    monkeypatch.setattr(pick,'finish_bottle_recognition',finish)
    extra=[{k:np.copy(v) for k,v in frame.items()} for _ in range(2)]
    pick.recognize(frame,tmp_path,client,{},None,threading.Event(),extra_frames=extra)
    chosen='1' if failure else '2'
    assert selected[0]['id']==chosen
    assert len(measured)==(6 if failure=='geometry' else 3)
    for observation in [frame,*extra]:
        np.testing.assert_array_equal(observation['bottle_target_mask'],masks['bottle_'+chosen])
    report=json.loads((tmp_path/'target_selection.json').read_text())
    assert report['selected_id']==chosen
    assert report['acceptance_policy']=='nearest_fully_feasible'
    if failure:assert report['attempts'][0]['status']=='rejected'


@pytest.mark.parametrize('recover_before_next',[False,True])
@pytest.mark.parametrize('fallback_code',[None,'fragments_spatially_inconsistent',
                                         'target_mask_not_single_object','geometry_unclassified'])
def test_recoverable_geometry_preserves_current_target_before_trying_farther_bottle(
        monkeypatch,tmp_path,recover_before_next,fallback_code):
    frame,objects,masks=scene()
    mask_file=tmp_path/'masks.npz';np.savez(mask_file,**masks)
    client=SimpleNamespace(analyze=lambda *args:{'objects':objects,'masks_path':str(mask_file)})
    monkeypatch.setattr(pick,'save_frame',lambda *a:None)
    monkeypatch.setattr(pick,'publish',lambda *a,**kw:None)
    monkeypatch.setattr(pick.guard,'camera',lambda q:np.eye(4))
    def measure(*args,**kwargs):
        if args[2][0]['bbox']==objects[1]['bbox']:
            rejected=[{'reason':'瓶身可见高度不足，不能估计宽度',
                       'reason_code':'body_coverage_insufficient','retryable':True}]
            if fallback_code is not None:
                rejected.append({'reason':'optional recovery failed: '+fallback_code,
                    'reason_code':fallback_code,'retryable':False,
                    'recovery_attempt':'same_mask_fragments'})
            return {'objects':[],'rejected':rejected}
        return {'objects':[{'radius_m':.028,'axis':[0,0,1],
                            'bottom_center_m':[.4,0,0],'height_m':.17}],'rejected':[]}
    monkeypatch.setattr(pick,'measure_scene',measure)
    monkeypatch.setattr(pick,'finish_bottle_recognition',lambda f,g,*a:g)
    search=pick.BottleTargetSearch()
    search.recover_geometry_before_next_target=recover_before_next
    if recover_before_next and fallback_code in (None,'fragments_spatially_inconsistent'):
        with pytest.raises(pick.BottleGeometryFailure) as caught:
            pick.recognize(frame,tmp_path,client,{},None,threading.Event(),target_search=search)
        assert caught.value.retryable and caught.value.selected['id']=='2'
        assert search.index==0
        if fallback_code is not None:
            assert 'optional recovery failed' in str(caught.value)
    else:
        pick.recognize(frame,tmp_path,client,{},None,threading.Event(),target_search=search)
        assert search.index==1


def test_nonrecoverable_component_reason_stays_nonrecoverable_after_frame_wrapper(monkeypatch,tmp_path):
    frame,objects,masks=scene()
    monkeypatch.setattr(pick.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(pick,'measure_scene',lambda *a,**kw:{'objects':[],'rejected':[
        {'reason':'瓶身不是可可靠拟合的直筒段','reason_code':'body_not_cylindrical','retryable':False}]})
    with pytest.raises(pick.BottleGeometryFailure) as caught:
        pick.measure_bottle_target(frame,tmp_path,{},objects[1],masks[objects[1]['mask_key']],
                                   [frame],lambda:None,{})
    assert caught.value.retryable is False


class Tensor:
    def __init__(self,data):self.data=np.asarray(data)
    def __getitem__(self,item):return Tensor(self.data[item])
    def cpu(self):return self
    def numpy(self):return self.data
    def argmax(self):return self.data.argmax()
    def clamp(self,a,b):return self.data.clip(a,b)


def run_detector(tmp_path,target_type,boxes,mask_boxes=None):
    from PIL import Image
    network=object.__new__(vision.Networks)
    network.device='cpu';network.torch=SimpleNamespace(inference_mode=contextlib.nullcontext)
    network.manifest={'models':{}}
    detections=[{'bbox':box,'score':.9-.03*i,'label':'a beverage bottle'} for i,box in enumerate(boxes)]
    network.detect=lambda image,prompt,*args:[] if prompt==vision.BAG_PROMPT else detections
    class Bundle(dict):
        def to(self,device):return self
    class Processor:
        def __init__(self):self.image_processor=self;self.box=None
        def __call__(self,image,input_boxes=None,**kwargs):
            if input_boxes:self.box=input_boxes[0][0]
            return Bundle(pixel_values=None,original_sizes=Tensor([image.size[::-1]]),
                          reshaped_input_sizes=Tensor([image.size[::-1]]))
        def post_process_masks(self,*args):
            masks=np.zeros((1,3,80,280),bool)
            a,b,c,d=self.box if mask_boxes is None else mask_boxes[tuple(self.box)]
            masks[:,:,b:d,a:c]=True
            return [Tensor(masks)]
    class Sam:
        def get_image_embeddings(self,*args):return None
        def __call__(self,**kwargs):return SimpleNamespace(iou_scores=Tensor([[[.99,.1,.1]]]),pred_masks=Tensor([]))
    network.sam_processor=Processor();network.sam=Sam()
    source=tmp_path/'frame.npz';np.savez(source,color=np.asarray(Image.new('RGB',(280,80))))
    return network.analyze(source,tmp_path/'network',target_type)


@pytest.mark.parametrize('target_type,count',[('bottle',10),(None,8)])
def test_bottle_detector_does_not_drop_near_instances_after_eight_confidence_results(tmp_path,target_type,count):
    boxes=[[10+25*i,15,26+25*i,55] for i in range(10)]
    result=run_detector(tmp_path,target_type,boxes)
    assert len(result['objects'])==count
    if target_type=='bottle':
        assert result['bottle_detection_limit'] is None
        frame={'depth':np.full((80,280),.65),
               'camera_matrix':np.array([[500.,0.,140.],[0.,500.,40.],[0.,0.,1.]]),
               'distortion':np.zeros(8)}
        a,b,c,d=boxes[-1];frame['depth'][b:d,a:c]=.3
        with np.load(result['masks_path']) as masks:
            chosen,_,_=select_bottle_target(frame,result['objects'],masks)
        assert chosen['id']=='10'


@pytest.mark.parametrize('mask_box,complete',[
    ((30,5,65,65),True),((30,1,65,65),True),((30,0,65,65),False),
    ((30,5,65,80),False),((0,5,65,65),False),((30,5,280,65),False),
    ((30,5,30,5),False)])
def test_edge_bottle_is_decided_by_actual_mask(tmp_path,mask_box,complete):
    result=run_detector(tmp_path,'bottle',[[29,4.06,66,66]],{(29,4,66,66):mask_box})
    assert result['bottle_edge_review'][0]['frame_complete'] is complete
    assert bool(result['objects']) is complete
    with np.load(result['masks_path']) as data:
        assert data.files==(['object_1'] if complete else [])


def test_edge_review_keeps_valid_bottles_distinct_and_removes_duplicates(tmp_path):
    boxes=[[30,0,70,64],[90,4,130,64],[91,3,130,64],[150,8,190,64]]
    result=run_detector(tmp_path,'bottle',boxes)
    assert [x['mask_key'] for x in result['objects']]==['object_1','object_2']
    with np.load(result['masks_path']) as masks:
        assert set(masks.files)=={'object_1','object_2'}
        assert masks['object_1'][30,160] and masks['object_2'][30,100]


def test_first_accepted_edge_bottle_keeps_resume_mask_key(tmp_path):
    result=run_detector(tmp_path,'bottle',[[30,0,70,64],[90,4,130,64]])
    assert [x['mask_key'] for x in result['objects']]==['object_1']
    assert result['objects'][0]['bbox']==[90,4,130,64]


def test_mixed_prompt_keeps_existing_border_rule(tmp_path):
    result=run_detector(tmp_path,None,[[29,4,66,66]])
    assert not result['objects'] and 'bottle_edge_review' not in result


def test_partial_bottle_is_only_available_for_near_refinement(tmp_path):
    boxes=[[30,0,70,64]]
    assert not run_detector(tmp_path,'bottle',boxes)['objects']
    near=run_detector(tmp_path,'bottle_near',boxes)
    assert near['target_type']=='bottle_near'
    assert near['objects'][0]['frame_complete'] is False
    with np.load(near['masks_path']) as data:
        assert data['object_1'][0,45]
    assert not run_detector(tmp_path,'bottle_near',boxes,{tuple(boxes[0]):(30,0,30,30)})['objects']
