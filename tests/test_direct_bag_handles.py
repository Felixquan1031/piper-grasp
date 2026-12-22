"""Direct strap detection, RGB-D selection, geometry and explicit rollback; no devices."""
import contextlib
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts')]
import bag_pick as bag
import bag_graspgenx_pick as optimized
import bag_handle_perception as perception
from multiclass_client import VisionClient
import multiclass_vision_worker as vision


def scene():
    shape=(100,220)
    frame={'color':np.zeros((*shape,3),np.uint8),'depth':np.full(shape,.95),
           'camera_matrix':np.array([[500.,0.,110.],[0.,500.,50.],[0.,0.,1.]]),
           'distortion':np.zeros(8),'joint_deg':np.zeros(6),'timestamp_s':1.}
    objects=[];masks={}
    for index,(x,depth,score) in enumerate(((30,.65,.99),(140,.35,.22)),1):
        mask=np.zeros(shape,bool);mask[10:80,x:x+10]=True
        key='handle_'+str(index);masks[key]=mask;frame['depth'][mask]=depth
        objects.append({'id':str(index),'category':'bag_handle','bbox':[x,10,x+10,80],
                        'mask_key':key,'mask_score':.99,'score':score,'parts':[]})
    return frame,objects,masks


def select(frame,objects,masks,pixel=None):
    report={}
    chosen,mask,refined=perception.select_handle(frame,objects,masks,pixel,report)
    return chosen,mask,refined,report


def test_nearest_measured_handle_wins_without_whole_bag_or_confidence_priority():
    frame,objects,masks=scene();original=copy.deepcopy(masks)
    for ordered in (objects,list(reversed(objects))):
        chosen,_,_,report=select(frame,ordered,masks)
        assert chosen['id']=='2' and not report['whole_bag_detection_used']
        assert report['selected_distance_m']==pytest.approx(.351,abs=.005)
        assert {row['id']:row['distance_rank'] for row in report['candidates']}=={'1':2,'2':1}
    for key in masks:np.testing.assert_array_equal(masks[key],original[key])


def test_range_accounts_for_lateral_distance_and_camera_distortion():
    frame,objects,masks=scene();frame['camera_matrix'][0]=[30.,0.,145.]
    frame['depth'][masks['handle_1']]=.25;frame['depth'][masks['handle_2']]=.45
    frame['distortion']=np.array([.1,-.01,0.,0.,0.])
    chosen,_,_,report=select(frame,objects,masks)
    assert chosen['id']=='2' and report['reference_frame']=='camera_optical'


def test_loop_and_leg_duplicate_is_associated_before_manual_selection():
    frame,objects,masks=scene();part=masks['handle_2'].copy();part[45:]=False
    masks['leg']=part
    duplicate={**objects[1],'id':'leg','bbox':[140,10,150,45],'mask_key':'leg'}
    chosen,_,_,report=select(frame,[duplicate,*objects],masks,[145,30])
    assert chosen['id']=='2' and report['redundant_handle_detections']==['leg']


def test_explicit_click_can_choose_farther_measured_handle():
    frame,objects,masks=scene()
    assert select(frame,objects,masks,[35,30])[0]['id']=='1'


@pytest.mark.parametrize('pixel',[[0,0],[-1,0],[220,20]])
def test_explicit_click_on_background_or_outside_frame_has_no_fallback(pixel):
    frame,objects,masks=scene()
    with pytest.raises((RuntimeError,ValueError)):
        select(frame,objects,masks,pixel)


def test_handle_hole_background_and_small_near_outliers_are_not_selected():
    frame,objects,masks=scene();obj=objects[0]
    raw=np.zeros(frame['depth'].shape,bool);raw[10:80,20:80]=True
    obj['bbox']=[20,10,80,80];frame['depth'][raw]=.9
    frame['depth'][10:80,30:40]=.38;frame['depth'][10:12,60:62]=.15
    frame['depth'][30:33,34]=np.nan;original=frame['depth'].copy()
    clean,report=perception.refine_handle_depth(frame,obj,raw)
    assert clean[20:70,30:40].all()
    assert not clean[15:70,50:75].any() and not clean[10:12,60:62].any()
    assert report['filled_depth_pixels']==0 and report['distance_m']<.4
    np.testing.assert_array_equal(frame['depth'],original)
    with pytest.raises(RuntimeError,match='孔洞或背景'):
        select(frame,[obj],{obj['mask_key']:raw},[55,35])


def test_all_missing_depth_rejects_with_selection_evidence():
    frame,objects,masks=scene();frame['depth'][:]=0.;report={}
    with pytest.raises(RuntimeError,match='有效实测深度'):
        perception.select_handle(frame,objects,masks,report=report)
    assert report['status']=='rejected' and len(report['candidates'])==2
    assert all('unranked_reason' in row for row in report['candidates'])


def test_cropped_handle_is_still_eligible_when_its_interior_has_depth():
    frame,objects,masks=scene();masks['handle_2'][:10,140:150]=True
    frame['depth'][:10,140:150]=.35;objects[1]['bbox'][1]=0
    assert select(frame,objects,masks)[0]['id']=='2'


def rgbd_handle_scene():
    frame,_,_=scene();frame['depth'][:]=.95
    body=np.zeros(frame['depth'].shape,bool);body[45:90,15:85]=True
    handle=np.zeros_like(body)
    handle[10:16,30:70]=True;handle[16:45,30:38]=True;handle[16:45,62:70]=True
    frame['depth'][body]=.46;frame['depth'][handle]=.38
    obj={'id':'1','category':'bag_handle','bbox':[30,10,70,45],
         'mask_key':'handle','mask_score':.99,'score':.9,'parts':[]}
    return frame,{'objects':[obj]}, {'handle':handle}


def test_direct_recognition_saves_measured_occupancy_and_never_requests_a_whole_bag(monkeypatch,tmp_path):
    frame,network,masks=rgbd_handle_scene()
    source=tmp_path/'raw.npz';np.savez(source,**masks);network['masks_path']=str(source)
    calls=[]
    class Client:
        def analyze_bag_handles(self,*args):calls.append('handles');return network
        def analyze_bag(self,*args):pytest.fail('whole-bag detection was requested')
        def analyze(self,*args):pytest.fail('mixed detection was requested')
    transform=np.diag([1.,-1.,-1.,1.]);transform[:3,3]=[.4,0.,.8]
    monkeypatch.setattr(bag.guard,'camera',lambda q:transform)
    monkeypatch.setattr(bag,'publish',lambda *args,**kwargs:None)
    g,mask=bag.recognize(frame,tmp_path,Client(),
        {**bag.load_config(bag.CONFIG),'bag_perception':'handles'},None,lambda:None)
    assert calls==['handles'] and g['bag_perception']=='handles'
    assert not g['whole_bag_detection_used'] and g['grasp_candidates']
    assert g['handle_body_separation']['method']=='local_depth_occupancy_below_handle'
    assert g['handle_body_separation']['contact_height_check_enabled'] is False
    assert mask[masks['handle']].all() and mask[60:80,20:80].all()
    with np.load(tmp_path/'network/depth_refined_masks.npz') as data:
        assert 'local_depth_occupancy' in data and not data['local_depth_occupancy'][masks['handle']].any()
    with np.load(source) as data:np.testing.assert_array_equal(data['handle'],masks['handle'])
    assert json.loads((tmp_path/'target_selection.json').read_text())['selected_id']=='1'
    assert json.loads((tmp_path/'geometry.json').read_text())['bag_perception']=='handles'


def test_missing_body_occupancy_is_not_filled_with_fake_bag_dimensions(monkeypatch):
    frame,network,masks=rgbd_handle_scene();frame['depth'][~masks['handle']]=0.
    transform=np.diag([1.,-1.,-1.,1.]);transform[:3,3]=[.4,0.,.8]
    monkeypatch.setattr(bag.guard,'camera',lambda q:transform)
    with pytest.raises(RuntimeError,match='局部场景深度不足'):
        bag.measure_direct_handle(frame,network,masks,None,bag.load_config(bag.CONFIG))


def test_low_quality_spurious_handle_mask_cannot_erase_the_local_body(monkeypatch):
    frame,network,masks=rgbd_handle_scene()
    network['objects'].append({**network['objects'][0],'id':'bad','mask_key':'bad',
                                'bbox':[0,0,219,99],'mask_score':.4})
    masks['bad']=np.ones(frame['depth'].shape,bool)
    transform=np.diag([1.,-1.,-1.,1.]);transform[:3,3]=[.4,0.,.8]
    monkeypatch.setattr(bag.guard,'camera',lambda q:transform)
    geometry,_=bag.measure_direct_handle(frame,network,masks,None,bag.load_config(bag.CONFIG))
    assert geometry['handle_id']=='1' and geometry['grasp_candidates']


def test_no_detected_handle_does_not_silently_run_whole_bag_pipeline(monkeypatch,tmp_path):
    frame,_,_=scene();source=tmp_path/'raw.npz';np.savez(source)
    class Client:
        def analyze_bag_handles(self,*args):return {'objects':[],'masks_path':str(source)}
        def analyze_bag(self,*args):pytest.fail('silent whole-bag fallback')
    monkeypatch.setattr(bag,'publish',lambda *args,**kwargs:None)
    with pytest.raises(RuntimeError,match='未识别到'):
        bag.recognize(frame,tmp_path,Client(),
            {**bag.load_config(bag.CONFIG),'bag_perception':'handles'},None,lambda:None)
    assert json.loads((tmp_path/'target_selection.json').read_text())['status']=='rejected'
    assert not (tmp_path/'plan.json').exists()


@pytest.mark.parametrize('mode',['handles','whole-bag'])
def test_cli_and_optimized_config_have_an_explicit_rollback_mode(monkeypatch,mode):
    config=bag.load_config(bag.CONFIG)
    assert config['bag_perception'] in ('handles','whole-bag')
    options=optimized.parser().parse_args(['--bag-perception',mode])
    assert optimized.configure(config,options)['bag_perception']==mode
    captured=[]
    monkeypatch.setattr(sys,'argv',['bag_pick','--check-waypoints','--bag-perception',mode])
    monkeypatch.setattr(bag,'waypoint_report',lambda c:captured.append(c['bag_perception']) or {'status':'valid'})
    assert bag.main()==0 and captured==[mode]


def test_direct_client_sends_a_distinct_mode_without_changing_old_requests(tmp_path):
    client=VisionClient();client.worker=object();requests=[]
    def request(payload,timeout,cancel):
        requests.append(payload);return {'id':payload['id'],'ok':True,'result':{'objects':[]}}
    client._request=request
    client.analyze_bag_handles(tmp_path/'f.npz',tmp_path/'handles')
    client.analyze_bag(tmp_path/'f.npz',tmp_path/'bag')
    client.analyze_bottle(tmp_path/'f.npz',tmp_path/'bottle')
    assert [row['target_type'] for row in requests]==['bag_handle','takeout_bag','bottle']


class Tensor:
    def __init__(self,data):self.data=np.asarray(data)
    def __getitem__(self,index):return Tensor(self.data[index])
    def __int__(self):return int(self.data)
    def __float__(self):return float(self.data)
    def argmax(self):return int(self.data.argmax())
    def clamp(self,low,high):return Tensor(self.data.clip(low,high))
    def cpu(self):return self
    def numpy(self):return self.data


def test_direct_worker_runs_only_full_frame_handle_detection_and_retains_all_six(tmp_path):
    frame,_,_=scene();frame_path=tmp_path/'frame.npz';np.savez(frame_path,**frame)
    net=object.__new__(vision.Networks);net.device='cpu';net.manifest={'models':{}}
    net.torch=SimpleNamespace(inference_mode=contextlib.nullcontext);calls=[]
    detections=[{'bbox':[10+30*i,10,20+30*i,80],'label':'a carrying strap','score':.9-.1*i}
                for i in range(6)]
    detections.append({'bbox':[0,0,219,99],'label':'vertical','score':.99})
    def detect(image,prompt,threshold):
        calls.append((image.size,prompt));return copy.deepcopy(detections)
    net.detect=detect
    class Bundle(dict):
        def to(self,*args):return self
    class Processor:
        def __init__(self):self.image_processor=self
        def __call__(self,image,input_boxes=None,**kwargs):
            if input_boxes:self.box=input_boxes[0][0]
            return Bundle(pixel_values=None,original_sizes=Tensor([image.size[::-1]]),
                          reshaped_input_sizes=Tensor([image.size[::-1]]))
        def post_process_masks(self,*args):
            mask=np.zeros((1,3,100,220),bool);x0,y0,x1,y1=self.box
            mask[:,:,y0:y1,x0:x1]=True
            return [Tensor(mask)]
    class Sam:
        def get_image_embeddings(self,*args):return None
        def __call__(self,**kwargs):
            return SimpleNamespace(iou_scores=Tensor([[[.99,.1,.1]]]),pred_masks=Tensor([]))
    net.sam_processor=Processor();net.sam=Sam()
    result=net.analyze(frame_path,tmp_path/'network','bag_handle')
    assert calls==[((220,100),vision.HANDLE_PROMPT)]
    assert len(result['objects'])==6 and result['handle_detection_limit'] is None
    assert not result['whole_bag_detection_used']
    assert {obj['category'] for obj in result['objects']}=={'bag_handle'}
