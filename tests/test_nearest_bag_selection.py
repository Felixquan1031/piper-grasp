"""Calibrated bag choice and dedicated detection, without cameras or CAN."""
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
import multiclass_client
import multiclass_vision_worker as vision


def scene():
    shape=(100,220)
    frame={'color':np.zeros((*shape,3),np.uint8),'depth':np.full(shape,.9),
           'camera_matrix':np.array([[220.,0.,110.],[0.,220.,50.],[0.,0.,1.]]),
           'distortion':np.zeros(8),'joint_deg':np.zeros(6),'timestamp_s':1.}
    objects=[];masks={}
    for index,(box,depth,score) in enumerate(
            (([15,10,95,90],.65,.99),([130,30,165,70],.42,.3)),1):
        mask=np.zeros(shape,bool);mask[box[1]:box[3],box[0]:box[2]]=True
        key='bag_'+str(index);masks[key]=mask;frame['depth'][mask]=depth
        objects.append({'id':str(index),'category':'takeout_bag','bbox':box,
                        'score':score,'mask_key':key,'mask_score':.99,'parts':[]})
    return frame,objects,masks


def select(frame,objects,masks,pixel=None):
    report={}
    chosen=bag.select_bag(objects,pixel,frame['depth'].shape,masks,
                          frame=frame,selection_report=report)
    return chosen,report


def test_nearest_camera_range_wins_over_confidence_area_and_input_order():
    frame,objects,masks=scene()
    frame['depth'][~(masks['bag_1']|masks['bag_2'])]=.06
    original=copy.deepcopy(masks)
    for ordered in (objects,list(reversed(objects))):
        chosen,report=select(frame,ordered,masks)
        assert chosen is objects[1]
        assert report['selected_id']=='2' and report['selected_mask_key']=='bag_2'
        assert report['selected_distance_m']==pytest.approx(.427,abs=.01)
        assert report['reference_frame']=='camera_optical'
        assert report['distance_metric']=='median_euclidean_surface_range_m'
        assert {row['id']:row['distance_rank'] for row in report['candidates']}=={'1':2,'2':1}
    for key in masks:np.testing.assert_array_equal(masks[key],original[key])


def test_euclidean_distance_uses_lateral_position_not_only_optical_depth():
    frame,objects,masks=scene()
    frame['camera_matrix'][0]=[40.,0.,147.]
    frame['depth'][masks['bag_1']]=.30
    frame['depth'][masks['bag_2']]=.50
    chosen,report=select(frame,objects,masks)
    assert chosen is objects[1]
    assert report['candidates'][0]['distance_m']>report['candidates'][1]['distance_m']


def test_distance_does_not_depend_on_base_pose_or_whole_bag_visibility():
    frame,objects,masks=scene()
    first=select(frame,objects,masks)[1]
    objects[1]['frame_complete']=False
    frame['joint_deg']=[90.,50.,-75.,0.,20.,0.]
    chosen,second=select(frame,objects,masks)
    assert chosen is objects[1] and first==second


def test_undistortion_is_used_for_camera_distance():
    frame,objects,masks=scene()
    frame['distortion']=np.array([.2,-.1,.01,.02,0.])
    _,report=select(frame,objects,masks)
    from multiclass_grasp import masked_cloud
    for obj,row in zip(objects,report['candidates']):
        points,_,_=masked_cloud(frame,masks[obj['mask_key']],np.eye(4))
        assert row['distance_m']==pytest.approx(np.median(np.linalg.norm(points,axis=1)))


def test_invalid_depth_and_sparse_outliers_do_not_change_the_median():
    frame,objects,masks=scene()
    yy,xx=np.where(masks['bag_1'])
    frame['depth'][yy[:8],xx[:8]]=[np.nan,np.inf,0.,.05,1.2,1.5,.06,.06]
    chosen,report=select(frame,objects,masks)
    assert chosen is objects[1]
    assert report['candidates'][0]['valid_depth_pixels']==int(masks['bag_1'].sum())-6


def test_depth_holes_are_reported_without_inventing_a_distance():
    frame,objects,masks=scene();frame['depth'][masks['bag_1']]=0.
    chosen,report=select(frame,objects,masks)
    assert chosen is objects[1]
    assert report['candidates'][0]['distance_m'] is None
    assert report['candidates'][0]['unranked_reason']=='no_valid_measured_depth'
    json.dumps(report,allow_nan=False)


def test_all_depth_missing_rejects_selection_with_diagnostics():
    frame,objects,masks=scene();frame['depth'][:]=0.;report={}
    with pytest.raises(RuntimeError,match='均缺少有效实测深度'):
        bag.select_bag(objects,None,frame['depth'].shape,masks,
                       frame=frame,selection_report=report)
    assert report['status']=='rejected' and report['selected_id'] is None
    assert len(report['candidates'])==2


def test_manual_pixel_keeps_the_farther_bag_and_ambiguity_still_rejects():
    frame,objects,masks=scene()
    chosen,report=select(frame,objects,masks,[40,40])
    assert chosen is objects[0] and report['policy']=='pixel'
    objects[1]['bbox']=objects[0]['bbox']
    with pytest.raises(RuntimeError,match='多只外卖袋'):
        select(frame,objects,masks,[40,40])


def test_low_quality_nearest_bag_still_has_to_pass_original_mask_gate():
    frame,objects,masks=scene();objects[1]['mask_score']=.6;report={}
    with pytest.raises(RuntimeError,match='袋体分割质量不足'):
        bag.select_bag(objects,None,frame['depth'].shape,masks,
                       frame=frame,selection_report=report)
    assert report['selected_id']=='2' and report['status']=='rejected'


def test_handle_mislabelled_as_an_extra_bag_is_removed_before_ranking():
    frame,objects,masks=scene()
    handle=np.zeros(frame['depth'].shape,bool);handle[10:22,30:38]=True
    masks['handle']=handle;frame['depth'][handle]=.2
    objects[0]['parts']=[{'kind':'handle_material','mask_key':'handle',
                          'bbox':[30,10,38,22]}]
    masks['duplicate']=handle.copy()
    duplicate={**objects[0],'id':'duplicate','mask_key':'duplicate',
               'bbox':[30,10,38,22],'parts':[]}
    chosen,report=select(frame,[duplicate,*objects],masks)
    assert chosen is objects[1]
    assert report['redundant_handle_detections']==['duplicate']
    assert {row['id'] for row in report['candidates']}=={'1','2'}


def upper_handle_duplicate_scene():
    frame,objects,masks=scene()
    upper=masks['bag_1'].copy();upper[45:]=False
    handle=np.zeros(upper.shape,bool);handle[10:45,30:38]=True
    masks.update(upper=upper,parent_handle=handle,duplicate_handle=handle.copy())
    frame['depth'][upper]=.20
    part={'kind':'handle_material','bbox':[30,10,38,45],
          'mask_key':'parent_handle','mask_score':.99}
    objects[0]['parts']=[part]
    duplicate={**objects[0],'id':'upper','mask_key':'upper','bbox':[15,10,95,45],
               'parts':[{**part,'mask_key':'duplicate_handle'}]}
    return frame,[duplicate,*objects],masks


@pytest.mark.parametrize('reverse',[False,True])
def test_upper_region_duplicate_is_removed_before_ranking_real_bags(reverse):
    frame,objects,masks=upper_handle_duplicate_scene()
    if reverse:objects.reverse()
    original=copy.deepcopy(masks)
    chosen,report=select(frame,objects,masks)
    assert chosen['id']=='2'  # the real bag at .42 m, not the .20 m duplicate
    assert report['redundant_handle_detections']==['upper']
    detail=report['redundant_detection_details'][0]
    assert detail['parent_id']=='1'
    assert detail['reason']=='upper_handle_region_labelled_as_bag'
    assert detail['mask_containment_fraction']==detail['shared_handle_iou']==1.
    assert {row['id'] for row in report['candidates']}=={'1','2'}
    for key in masks:np.testing.assert_array_equal(masks[key],original[key])


def test_overlapping_manual_click_resolves_to_whole_bag_after_deduplication():
    frame,objects,masks=upper_handle_duplicate_scene()
    chosen,report=select(frame,objects,masks,[35,20])
    assert chosen['id']=='1' and report['policy']=='pixel'


def test_nested_real_bag_with_its_own_handle_remains_the_nearest_target():
    frame,objects,masks=upper_handle_duplicate_scene()
    masks['duplicate_handle'][:]=False;masks['duplicate_handle'][12:40,80:88]=True
    objects[0]['parts'][0]['bbox']=[80,12,88,40]
    chosen,report=select(frame,objects,masks)
    assert chosen['id']=='upper'
    assert report['redundant_handle_detections']==[]
    assert len(report['candidates'])==3


def test_overlapping_boxes_and_shared_handle_without_mask_containment_keep_both():
    frame,objects,masks=upper_handle_duplicate_scene()
    masks['upper'][10:45,5:20]=True
    _,report=select(frame,objects,masks)
    assert report['redundant_handle_detections']==[]
    assert len(report['candidates'])==3


def test_nested_detection_with_a_lower_body_is_not_merged_by_shared_handle():
    frame,objects,masks=upper_handle_duplicate_scene()
    masks['upper'][60:66,15:95]=True;objects[0]['bbox'][3]=66
    _,report=select(frame,objects,masks)
    assert report['redundant_handle_detections']==[]
    assert len(report['candidates'])==3


def test_upper_region_is_not_discarded_without_a_reliable_larger_body():
    frame,objects,masks=upper_handle_duplicate_scene()
    objects[1]['mask_score']=.6
    chosen,report=select(frame,objects,masks)
    assert chosen['id']=='upper'
    assert report['redundant_handle_detections']==[]


def test_rear_surface_inside_a_handle_hole_is_removed_before_distance_ranking():
    frame,objects,masks=scene()
    objects[0]['parts']=[{'kind':'handle_material','mask_key':'handle',
                          'bbox':[30,10,80,65]}]
    masks['handle']=np.zeros(frame['depth'].shape,bool)
    masks['handle'][10:65,30:80]=True
    frame['depth'][masks['bag_1']]=.42
    frame['depth'][10:65,15:95]=.95
    frame['depth'][masks['bag_2']]=.65
    assert np.median(frame['depth'][masks['bag_1']])==.95
    chosen,report=select(frame,objects,masks)
    assert chosen is objects[0]
    assert report['candidates'][0]['depth_segmentation_status']=='refined'
    assert report['selected_distance_m']<.5


def test_equal_distance_uses_stable_detection_order():
    frame,objects,masks=scene()
    masks['bag_2']=masks['bag_1'].copy()
    chosen,report=select(frame,objects,masks)
    assert chosen is objects[0]
    assert report['candidates'][0]['distance_rank']==1


@pytest.mark.parametrize('key',['camera_matrix','distortion'])
def test_multiple_bags_require_this_frames_camera_calibration(key):
    frame,objects,masks=scene();frame.pop(key)
    with pytest.raises(RuntimeError,match='缺少本帧 RGB-D 或相机标定'):
        select(frame,objects,masks)


@pytest.mark.parametrize('pixel',[[-1,0],[220,50],[1,100]])
def test_out_of_image_manual_pixel_still_rejects(pixel):
    frame,objects,masks=scene()
    with pytest.raises(ValueError,match='超出本次图像范围'):
        select(frame,objects,masks,pixel)


def test_single_bag_keeps_callers_without_new_calibration_requirements():
    _,objects,masks=scene()
    assert bag.select_bag(objects[:1],None,(100,220),masks) is objects[0]


@pytest.mark.parametrize('artifact',['observed','observed_view2'])
def test_recognition_logs_the_selected_bag_even_when_handle_geometry_fails(
        monkeypatch,tmp_path,artifact):
    frame,objects,masks=scene()
    mask_file=tmp_path/'masks.npz';np.savez(mask_file,**masks)
    network={'objects':objects,'masks_path':str(mask_file)}
    calls=[]
    class Client:
        def analyze_bag(self,*args):calls.append('bag');return network
        def analyze(self,*args):pytest.fail('bag task must request the dedicated bag pass')
        def analyze_bottle(self,*args):pytest.fail('bag task must not request bottle detection')
    monkeypatch.setattr(bag,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(bag.guard,'camera',lambda q:np.eye(4))
    monkeypatch.setattr(bag,'draw_detection',lambda image,*args:image)
    with pytest.raises(RuntimeError,match='没有提手实体检测'):
        bag.recognize(frame,tmp_path,Client(),
                      {**bag.load_config(bag.CONFIG),'bag_perception':'whole-bag'},
                      None,lambda:None,artifact=artifact)
    name='target_selection.json' if artifact=='observed' else artifact+'_target_selection.json'
    report=json.loads((tmp_path/name).read_text())
    assert report['selected_id']=='2'
    assert calls==['bag'] and not (tmp_path/'plan.json').exists()
    with np.load(mask_file) as raw:
        np.testing.assert_array_equal(raw['bag_1'],masks['bag_1'])


def test_dedicated_bag_client_sends_target_type_without_changing_bottle_requests(tmp_path):
    client=multiclass_client.VisionClient();requests=[]
    def request(payload,timeout,cancel):
        requests.append(payload)
        return {'id':payload['id'],'ok':True,'result':{'objects':[]}}
    client.worker=object();client._request=request
    client.analyze_bag(tmp_path/'frame.npz',tmp_path/'bag')
    client.analyze_bottle(tmp_path/'frame.npz',tmp_path/'bottle')
    client.analyze(tmp_path/'frame.npz',tmp_path/'mixed')
    assert [row.get('target_type') for row in requests]==['takeout_bag','bottle',None]


@pytest.mark.parametrize('with_duplicate',[False,True])
def test_real_handle_measurement_and_saved_geometry_belong_to_nearest_bag(
        monkeypatch,tmp_path,with_duplicate):
    shape=(100,200);depth=np.full(shape,.95)
    objects=[];masks={}
    for index,(dx,body_depth,handle_depth) in enumerate(((0,.46,.38),(100,.66,.58)),1):
        body=np.zeros(shape,bool);body[45:90,15+dx:85+dx]=True
        handle=np.zeros(shape,bool)
        handle[10:16,30+dx:70+dx]=True
        handle[16:45,30+dx:38+dx]=True
        handle[16:45,62+dx:70+dx]=True
        masks['bag_'+str(index)]=body|handle;masks['handle_'+str(index)]=handle
        depth[body]=body_depth;depth[handle]=handle_depth
        objects.append({'id':str(index),'category':'takeout_bag',
                        'bbox':[15+dx,10,85+dx,89],'mask_key':'bag_'+str(index),
                        'mask_score':.99,'parts':[{
                            'kind':'handle_material','bbox':[30+dx,10,70+dx,45],
                            'mask_key':'handle_'+str(index),'mask_score':.99,'score':.99}]})
    expected_mask=masks['bag_1'].copy()
    if with_duplicate:
        # The whole-bag and upper-region SAM masks both include the handle
        # hole. The partial result is 44% of the parent, beyond the old
        # single-strap filter, and must never supply a separate body envelope.
        upper=np.zeros(shape,bool);upper[10:45,15:85]=True
        masks['bag_1']|=upper
        masks['duplicate']=upper;masks['duplicate_handle']=masks['handle_1'].copy()
        part={**objects[0]['parts'][0],'mask_key':'duplicate_handle'}
        objects.insert(0,{**objects[0],'id':'duplicate','bbox':[15,10,85,45],
                          'mask_key':'duplicate','parts':[part]})
    frame={'color':np.zeros((*shape,3),np.uint8),'depth':depth,
           'joint_deg':np.zeros(6),'timestamp_s':1.,
           'camera_matrix':np.array([[500.,0.,50.],[0.,500.,50.],[0.,0.,1.]]),
           'distortion':np.zeros(5)}
    raw=tmp_path/'masks.npz';np.savez(raw,**masks)
    client=SimpleNamespace(analyze_bag=lambda *args:{'objects':objects,'masks_path':str(raw)})
    transform=np.diag([1.,-1.,-1.,1.]);transform[:3,3]=[.4,0.,.8]
    monkeypatch.setattr(bag.guard,'camera',lambda q:transform)
    monkeypatch.setattr(bag,'publish',lambda *args,**kwargs:None)
    monkeypatch.setattr(bag,'draw_detection',lambda image,*args:image)
    geometry,mask=bag.recognize(frame,tmp_path,client,
        {**bag.load_config(bag.CONFIG),'bag_perception':'whole-bag'},None,lambda:None)
    assert geometry['bag_id']=='1' and geometry['body_mask_key']=='bag_1'
    assert geometry['grasp_candidates']
    assert geometry['target_selection']['selected_id']=='1'
    if with_duplicate:
        assert geometry['target_selection']['redundant_handle_detections']==['duplicate']
    np.testing.assert_array_equal(mask,expected_mask)
    saved=json.loads((tmp_path/'geometry.json').read_text())
    report=json.loads((tmp_path/'target_selection.json').read_text())
    assert saved['target_selection']==report
    assert saved['bag_id']==report['selected_id']=='1'


class Tensor:
    def __init__(self,data):self.data=np.asarray(data)
    def __getitem__(self,index):return Tensor(self.data[index])
    def __int__(self):return int(self.data)
    def __float__(self):return float(self.data)
    def cpu(self):return self
    def numpy(self):return self.data
    def argmax(self):return int(self.data.argmax())
    def clamp(self,lo,hi):return Tensor(self.data.clip(lo,hi))


@pytest.mark.parametrize('strap_depth,expected',[(.46,True),(.60,False),(0.,False)])
def test_partial_strap_overlap_requires_measured_attachment_to_the_bag(strap_depth,expected):
    bagmask=np.zeros((48,48),bool)
    bagmask[25:45,8:35]=True
    strap=np.zeros_like(bagmask)
    strap[7:34,14:20]=True
    depth=np.full(bagmask.shape,.46)
    depth[strap]=strap_depth
    assert (strap & bagmask).sum()/strap.sum()<.60

    recovered=vision.attached_handle_mask(strap,bagmask,depth,[8,5,34,44])

    if expected:
        np.testing.assert_array_equal(recovered,strap)
    else:
        assert recovered is None


@pytest.mark.parametrize('target_type,count',[('takeout_bag',6),(None,4)])
def test_dedicated_detector_retains_a_near_bag_below_old_confidence_cutoff(
        tmp_path,target_type,count):
    network=object.__new__(vision.Networks)
    network.device='cpu';network.torch=SimpleNamespace(inference_mode=contextlib.nullcontext)
    network.manifest={'models':{}}
    boxes=[[10+40*i,15,35+40*i,65] for i in range(6)]
    detections=[{'bbox':box,'score':.9-.05*i,'label':vision.BAG_PROMPT}
                for i,box in enumerate(boxes)]
    network.detect=lambda image,prompt,*args:copy.deepcopy(detections) if prompt==vision.BAG_PROMPT else []
    class Bundle(dict):
        def to(self,device):return self
    class Processor:
        def __init__(self):self.image_processor=self
        def __call__(self,image,input_boxes=None,**kwargs):
            if input_boxes:self.box=input_boxes[0][0]
            return Bundle(pixel_values=None,original_sizes=Tensor([image.size[::-1]]),
                          reshaped_input_sizes=Tensor([image.size[::-1]]))
        def post_process_masks(self,*args):
            mask=np.zeros((1,3,80,260),bool)
            a,b,c,d=self.box;mask[:,:,b:d,a:c]=True
            return [Tensor(mask)]
    class Sam:
        def get_image_embeddings(self,*args):return None
        def __call__(self,**kwargs):
            return SimpleNamespace(iou_scores=Tensor([[[.99,.1,.1]]]),pred_masks=Tensor([]))
    network.sam_processor=Processor();network.sam=Sam()
    frame={'color':np.zeros((80,260,3),np.uint8),'depth':np.full((80,260),.65),
           'camera_matrix':np.array([[500.,0.,130.],[0.,500.,40.],[0.,0.,1.]]),
           'distortion':np.zeros(8)}
    source=tmp_path/'frame.npz';np.savez(source,**frame)
    result=network.analyze(source,tmp_path/'network',target_type)
    assert len(result['objects'])==count
    if target_type=='takeout_bag':
        assert result['bag_detection_limit'] is None
        a,b,c,d=boxes[-1];frame['depth'][b:d,a:c]=.3
        with np.load(result['masks_path']) as masks:
            chosen,report=select(frame,result['objects'],masks)
        assert chosen['id']=='6' and report['selected_distance_m']<.35
