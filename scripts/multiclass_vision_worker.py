"""Persistent GPU inference worker. No robot imports, networking or motion API."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

GENERAL_PROMPTS='a water bottle. a drink can. a snack packet. a food pouch.'
BOTTLE_PROMPT='a beverage bottle.'
BAG_PROMPT='a brown kraft paper bag.'
HANDLE_PROMPT='a vertical paper strap. a carrying strap.'
HANDLE_ATTACHMENT_DEPTH_TOLERANCE_M=.030


def category(label):
    s=label.lower();found=[]
    if 'bottle' in s or 'can' in s:found.append('bottle')
    if 'takeout' in s or 'shopping' in s:found.append('takeout_bag')
    if any(x in s for x in ('snack','packet','pouch')):found.append('package')
    return found[0] if len(found)==1 else 'ambiguous'


def attached_handle_mask(raw, bagmask, depth, bag_bbox):
    """Keep SAM strap pixels when measured depth connects them to the bag surface."""
    import numpy as np

    if depth is None or depth.shape!=raw.shape:
        return None
    support=raw & bagmask
    pixels=int(raw.sum())
    if support.sum()<12 or pixels>.45*bagmask.sum():
        return None
    x0,y0,x1,y1=bag_bbox
    if raw[max(0,y0-2):y1+3,max(0,x0-2):x1+3].sum()<.95*pixels:
        return None
    valid=np.isfinite(depth) & (depth>.05) & (depth<1.2)
    body=bagmask & ~raw & valid
    depth=np.where(valid,depth,0.)
    attached=np.zeros_like(raw)
    near_body=np.pad(body,1)
    near_depth=np.pad(depth,1)
    height,width=raw.shape
    for y,x in ((0,1),(1,0),(1,2),(2,1)):
        neighbors=np.s_[y:y+height,x:x+width]
        attached |= near_body[neighbors] & (abs(depth-near_depth[neighbors])<=HANDLE_ATTACHMENT_DEPTH_TOLERANCE_M)
    return raw if (support & valid & attached).sum()>=12 else None


class Networks:
    def __init__(self):
        import torch
        from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection,SamModel,SamProcessor
        self.torch=torch;torch.set_num_threads(4)
        folder=ROOT/'assets/vision_models'
        manifest=json.loads((folder/'manifest.json').read_text())
        for name in ('grounding_dino','sam'):
            for file,digest in manifest['models'][name]['sha256'].items():
                if hashlib.sha256((folder/name/file).read_bytes()).hexdigest()!=digest:
                    raise RuntimeError('模型文件校验失败：'+file)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.processor=AutoProcessor.from_pretrained(folder/'grounding_dino',local_files_only=True)
        self.detector=AutoModelForZeroShotObjectDetection.from_pretrained(folder/'grounding_dino',local_files_only=True,use_safetensors=True).to(self.device).eval()
        self.detector.config.disable_custom_kernels=True
        self.sam_processor=SamProcessor.from_pretrained(folder/'sam',local_files_only=True)
        self.sam=SamModel.from_pretrained(folder/'sam',local_files_only=True,use_safetensors=True).to(self.device).eval()
        self.manifest=manifest

    def detect(self,image,text,threshold=.25):
        inputs=self.processor(images=image,text=text,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():outputs=self.detector(**inputs)
        result=self.processor.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=threshold,text_threshold=.20,target_sizes=[image.size[::-1]])[0]
        labels=result.get('text_labels',result.get('labels'))
        return [{'bbox':b.tolist(),'score':float(s),'label':str(label)} for b,s,label in zip(result['boxes'],result['scores'],labels)]

    def analyze(self,path,output,target_type=None):
        # A known pregrasp target often extends beyond the wrist camera.
        # Only this dedicated request may use a partial mask for refinement.
        close_up=target_type=='bottle_near'
        if close_up:target_type='bottle'
        if target_type not in (None,'bottle','takeout_bag','bag_handle'):
            raise ValueError('未知视觉检测目标类型')
        if target_type=='bag_handle':return self.analyze_handles(path,output)
        import numpy as np
        from PIL import Image
        with np.load(path,allow_pickle=False) as f:
            color=f['color'].copy()
            depth=f['depth'] if target_type!='bottle' and 'depth' in f else None
        image=Image.fromarray(color[:,:,::-1]);start=time.perf_counter()
        # Detect the complete bag independently.  Mixing bag, package and bottle
        # phrases in one DINO prompt made the low-resolution bag merge with the
        # cage/background and labelled its body as a packet.  The dedicated pass
        # gives the whole bag to SAM before any handle search is attempted.
        bag_detections=[] if target_type=='bottle' else self.detect(image,BAG_PROMPT,.20)
        detections=([] if target_type=='takeout_bag' else
                    self.detect(image,BOTTLE_PROMPT if target_type=='bottle' else GENERAL_PROMPTS))
        def iou(a,b):
            x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]))
            return x*y/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-x*y)
        def area(box):return max(0,box[2]-box[0])*max(0,box[3]-box[1])
        def contains(outer,inner):
            x=max(0,min(outer[2],inner[2])-max(outer[0],inner[0]));y=max(0,min(outer[3],inner[3])-max(outer[1],inner[1]))
            return x*y/max(1,area(inner))
        bags=[]
        for d in sorted(bag_detections,key=lambda x:-x['score']):
            a,b,c,e=d['bbox']
            if c-a<=12 or e-b<=12:continue
            # A low-confidence region containing a much tighter, stronger bag
            # is the surrounding cage/table, not a second bag.
            if any(contains(d['bbox'],p['bbox'])>.92 and area(d['bbox'])>2.2*area(p['bbox'])
                   and p['score']-d['score']>.10 for p in bags):continue
            if any(iou(p['bbox'],d['bbox'])>.65 for p in bags):continue
            d['category']='takeout_bag';d['detector_stage']='whole_bag'
            bags.append(d)
            # Bag tasks select by measured camera range after segmentation.
            # Keep every distinct detection, including lower-confidence near bags.
            if len(bags)>=4 and target_type!='takeout_bag':break
        selected=list(bags)
        edge_bottles=[];edge_review=[]
        for d in sorted(detections,key=lambda x:-x['score']):
            d['category']=category(d['label'])
            if target_type=='bottle' and d['category']!='bottle':continue
            if close_up:
                d['bbox']=[max(0,min(v,image.size[i%2]-1)) for i,v in enumerate(d['bbox'])]
            a,b,c,e=d['bbox']
            # The box includes background. A complete bottle can have a box
            # within 5 px of the frame. Segment it after regular candidates
            # so that a clipped box cannot suppress a good one before SAM.
            if a<5 or b<5 or c>image.width-5 or e>image.height-5:
                if (target_type=='bottle' and 0<=a and 0<=b and c<=image.width
                        and e<=image.height and c-a>12 and e-b>12):
                    d['detector_stage']='dedicated_bottle'
                    edge_bottles.append(d)
                continue
            overlap=next((p for p in selected if iou(p['bbox'],d['bbox'])>.65),None)
            if overlap:
                if overlap['category']!=d['category'] and overlap['score']-d['score']<.08:overlap['category']='ambiguous'
                continue
            if d['category']!='ambiguous' and d['bbox'][2]-d['bbox'][0]>12 and d['bbox'][3]-d['bbox'][1]>12:
                d['detector_stage']='dedicated_bottle' if target_type=='bottle' else 'general'
                selected.append(d)
            # Bottle tasks rank by measured distance after segmentation. A
            # confidence top-eight cutoff could discard the closest bottle.
            # Retain the established cap for the shared mixed-object task.
            if len(selected)>=8 and target_type!='bottle':break
        masks={};objects=[];sam_inputs=self.sam_processor(image,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():embedding=self.sam.get_image_embeddings(sam_inputs['pixel_values'])
        def segment(box,key):
            inputs=self.sam_processor(image,input_boxes=[[box]],return_tensors='pt').to(self.device)
            inputs.pop('pixel_values')
            with self.torch.inference_mode():pred=self.sam(image_embeddings=embedding,**inputs,multimask_output=True)
            index=int(pred.iou_scores[0,0].argmax());score=float(pred.iou_scores[0,0,index].clamp(0,1))
            mask=self.sam_processor.image_processor.post_process_masks(pred.pred_masks.cpu(),inputs['original_sizes'].cpu(),inputs['reshaped_input_sizes'].cpu())[0][0,index].numpy().astype(bool)
            masks[key]=mask
            return key,score
        for index,d in enumerate(selected+edge_bottles):
            # Keep object_1 for the first accepted bottle even if SAM rejects
            # an earlier candidate. Resume records refer to that mask by name.
            d['id']=str((len(objects) if target_type=='bottle' else index)+1)
            d['bbox']=[int(max(0,min(v,image.size[i%2]-1))) for i,v in enumerate(d['bbox'])]
            d['mask_key'],d['mask_score']=segment(d['bbox'],'object_'+d['id']);d['parts']=[]
            if index>=len(selected):
                ys,xs=np.nonzero(masks[d['mask_key']])
                bounds=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())] if len(xs) else None
                margin=(min(bounds[0],bounds[1],image.width-1-bounds[2],image.height-1-bounds[3])
                        if bounds else None)
                edge_review.append(dict(bbox=d['bbox'],score=d['score'],mask_bbox=bounds,
                                        margin_px=margin,frame_complete=margin is not None and margin>0))
                if margin is None or (margin<=0 and not close_up):
                    masks.pop(d['mask_key'])
                    continue
                d.update(frame_complete=margin>0,mask_bbox=bounds)
            duplicate=False
            for existing in objects:
                m1,m2=masks[d['mask_key']],masks[existing['mask_key']]
                overlap=float((m1&m2).sum()/max(1,(m1|m2).sum()))
                if overlap>.75 and existing['category']==d['category']:duplicate=True;break
            if duplicate:
                if target_type=='bottle':masks.pop(d['mask_key'])
                continue
            if d['category']=='takeout_bag':
                bagmask=masks[d['mask_key']]
                edge_pixels=max(int(bagmask[0].sum()),int(bagmask[-1].sum()),
                                int(bagmask[:,0].sum()),int(bagmask[:,-1].sum()))
                d['frame_complete']=edge_pixels<2
                ys,xs=np.where(bagmask)
                if len(xs):d['mask_bbox']=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
                a,b,c,e=d['bbox'];pad=12
                ca=max(0,a-pad);cb=max(0,b-pad);cc=min(image.width,c+pad);ce=min(image.height,e+pad)
                crop=image.crop((ca,cb,cc,ce))
                handles=self.detect(crop,HANDLE_PROMPT,.20)
                previous=[]
                full_bagmask=bagmask.copy()
                for h in sorted(handles,key=lambda x:-x['score']):
                    box=h['bbox'];box=[box[0]+ca,box[1]+cb,box[2]+ca,box[3]+cb]
                    if box[3]-box[1]>.85*(e-b) or any(iou(box,p)>.6 for p in previous):continue
                    key='handle_'+d['id']+'_'+str(len(previous)+1);key,score=segment(box,key)
                    raw=masks[key];associated=raw&bagmask
                    overlap=float(associated.sum()/max(1,raw.sum()))
                    association='bag_mask_overlap'
                    if associated.sum()<12 or associated.sum()>.45*bagmask.sum():
                        masks.pop(key);continue
                    if overlap<.60:
                        associated=attached_handle_mask(raw,bagmask,depth,d['bbox'])
                        if associated is None:
                            masks.pop(key);continue
                        full_bagmask |= associated
                        association='measured_depth_attachment'
                    masks[key]=associated;previous.append(box)
                    d['parts'].append({'kind':'handle_material','bbox':box,'score':h['score'],'mask_score':score,'mask_key':key,
                                       'detector_stage':'bag_roi','whole_bag_overlap':overlap,'mask_association':association})
                    if len(previous)>=2:break
                masks[d['mask_key']]=full_bagmask
            objects.append(d)
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(output/'masks.npz',**masks)
        result={'objects':objects,'device':self.device,'inference_s':time.perf_counter()-start,
                'networks':['Grounding DINO tiny','SAM ViT base'],'model_revisions':{k:v['revision'] for k,v in self.manifest['models'].items()},
                'masks_path':str(output/'masks.npz'),'zero_shot':True}
        if target_type=='bottle':
            if edge_review:result['bottle_edge_review']=edge_review
            result.update(target_type='bottle',bottle_prompt=BOTTLE_PROMPT,
                          bottle_pipeline='dedicated beverage-bottle DINO -> whole-object SAM',
                          bottle_detection_limit=None)
            if close_up:
                result.update(target_type='bottle_near',bottle_pipeline='DINO -> SAM visible bottle surface')
        else:
            result.update(bag_pipeline='dedicated whole-bag DINO -> whole-object SAM -> enlarged bag-ROI handle DINO -> handle SAM',
                          bag_prompt=BAG_PROMPT)
            if target_type=='takeout_bag':
                result.update(target_type='takeout_bag',bag_detection_limit=None)
        (output/'network.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        return result

    def analyze_handles(self,path,output):
        """Detect straps in the full image, with no whole-bag detector or SAM."""
        import numpy as np
        from PIL import Image
        with np.load(path,allow_pickle=False) as data:color=data['color'].copy()
        image=Image.fromarray(color[:,:,::-1]);started=time.perf_counter()
        detections=self.detect(image,HANDLE_PROMPT,.20)
        masks={};objects=[]
        sam_inputs=self.sam_processor(image,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            embedding=self.sam.get_image_embeddings(sam_inputs['pixel_values'])
        for detection in sorted(detections,key=lambda row:-row['score']):
            # DINO can emit a partial phrase such as "vertical" for the
            # robot/table. A strap/handle noun must actually be grounded.
            if not any(word in detection['label'].lower() for word in ('strap','handle')):continue
            box=[int(max(0,min(value,image.size[i%2]-1)))
                 for i,value in enumerate(detection['bbox'])]
            if min(box[2]-box[0],box[3]-box[1])<3 or max(box[2]-box[0],box[3]-box[1])<12:continue
            if any(np.max(abs(np.asarray(box)-obj['bbox']))<=3 for obj in objects):continue
            inputs=self.sam_processor(image,input_boxes=[[box]],return_tensors='pt').to(self.device)
            inputs.pop('pixel_values')
            with self.torch.inference_mode():
                prediction=self.sam(image_embeddings=embedding,**inputs,multimask_output=True)
            index=int(prediction.iou_scores[0,0].argmax())
            score=float(prediction.iou_scores[0,0,index].clamp(0,1))
            mask=self.sam_processor.image_processor.post_process_masks(
                prediction.pred_masks.cpu(),inputs['original_sizes'].cpu(),
                inputs['reshaped_input_sizes'].cpu())[0][0,index].numpy().astype(bool)
            key='direct_handle_'+str(len(objects)+1);masks[key]=mask
            objects.append({**detection,'id':str(len(objects)+1),'bbox':box,
                            'category':'bag_handle','kind':'handle_material',
                            'mask_key':key,'mask_score':score,'parts':[],
                            'detector_stage':'full_frame_handle'})
        directory=Path(output);directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/'masks.npz',**masks)
        result={'objects':objects,'target_type':'bag_handle','device':self.device,
                'inference_s':time.perf_counter()-started,
                'networks':['Grounding DINO tiny','SAM ViT base'],
                'model_revisions':{key:value['revision'] for key,value in self.manifest['models'].items()},
                'masks_path':str(directory/'masks.npz'),'zero_shot':True,
                'bag_pipeline':'full-frame handle DINO -> handle SAM -> measured RGB-D association',
                'handle_prompt':HANDLE_PROMPT,'whole_bag_detection_used':False,
                'handle_detection_limit':None}
        (directory/'network.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        return result


def main():
    networks=None
    for line in sys.stdin:
        request={}
        try:
            request=json.loads(line)
            started=time.monotonic();reused=networks is not None
            with contextlib.redirect_stdout(sys.stderr):
                if networks is None:networks=Networks()
                loaded=time.monotonic()
                result=networks.analyze(request['frame'],request['output'],request.get('target_type'))
                result.update(model_load_seconds=0. if reused else loaded-started,
                              worker_reused=reused,worker_total_seconds=time.monotonic()-started)
                (Path(request['output'])/'network.json').write_text(
                    json.dumps(result,ensure_ascii=False,indent=2)+'\n')
            response={'id':request['id'],'ok':True,'result':result}
        except Exception as error:response={'id':request.get('id'),'ok':False,'error':str(error)}
        print(json.dumps(response,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
