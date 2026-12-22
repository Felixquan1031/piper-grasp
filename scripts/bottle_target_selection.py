"""Choose one detected bottle from the captured, calibrated RGB-D frame."""
import numpy as np

from bottle_perception import cloud_from_frame


class BottleSelectionError(RuntimeError):
    def __init__(self,message,report):
        super().__init__(message)
        self.selection_report=report


def select_bottle_target(frame,bottles,masks,*,policy='nearest',pixel=None):
    """Rank instance surfaces by median Euclidean distance to the camera.

    Use the same undistortion and measured 0.05--1.2 m depth range as bottle
    geometry. Confidence, bounding-box area and base-frame distance do not
    determine proximity. This function proposes the nearest instance only;
    the bottle task checks geometry and paths and may try the next ranked
    instance in automatic mode. Pixel/single selection stays locked.
    """
    if policy not in ('nearest','single'):raise ValueError('未知瓶子选择方式：'+str(policy))
    report={'policy':'pixel' if pixel is not None else policy,
            'reference_frame':'camera_optical',
            'distance_metric':'median_euclidean_surface_range_m',
            'detected_bottle_count':len(bottles),'candidates':[],
            'selected_id':None,'selected_mask_key':None}
    eligible=[obj for obj in bottles if pixel is None or
              obj['bbox'][0]<=pixel[0]<=obj['bbox'][2] and obj['bbox'][1]<=pixel[1]<=obj['bbox'][3]]
    if not eligible or (len(eligible)!=1 and (pixel is not None or policy=='single')):
        raise BottleSelectionError(
            f'检出 {len(eligible)} 个可选完整瓶子；请只摆一瓶或用 --pixel X Y 选定，'
            '也可使用 --bottle-target nearest 自动选择最近瓶子',report)
    # Keep the single-bottle path compatible with recorded callers that only
    # supply geometry fixtures. Live CameraSource frames contain these fields.
    calibrated=all(key in frame for key in ('depth','camera_matrix','distortion'))
    if not calibrated and len(eligible)>1:
        raise BottleSelectionError('多瓶距离排序缺少本帧 RGB-D 或相机标定',report)
    if calibrated:
        points,uv=cloud_from_frame(frame,np.eye(4),stride=1)
        pixels=uv.astype(int)
        ranges=np.linalg.norm(points,axis=1)
    ranked=[]
    for index,obj in enumerate(eligible):
        mask=np.asarray(masks[obj['mask_key']],bool)
        row={'id':obj.get('id',str(index+1)),'mask_key':obj['mask_key'],
             'bbox':list(obj['bbox']),'score':obj.get('score'),
             'mask_score':obj.get('mask_score'),'distance_m':None,'valid_depth_pixels':0}
        if calibrated:
            if mask.shape!=frame['depth'].shape:raise ValueError('目标掩膜与深度尺寸不一致')
            inside=mask[pixels[:,1],pixels[:,0]]
            row['valid_depth_pixels']=int(inside.sum())
            if inside.any():
                row['distance_m']=float(np.median(ranges[inside]))
                row['median_surface_point_camera_m']=np.median(points[inside],axis=0).tolist()
                ranked.append((row['distance_m'],index,obj,mask))
            else:row['unranked_reason']='no_valid_measured_depth'
        report['candidates'].append(row)
    if len(eligible)==1:
        selected=eligible[0];mask=np.asarray(masks[selected['mask_key']],bool)
    elif ranked:
        ranked.sort(key=lambda item:(item[0],item[1]))
        _,_,selected,mask=ranked[0]
    else:
        raise BottleSelectionError('检出的瓶子均缺少有效实测深度，无法按相机距离选择',report)
    ordered=sorted(report['candidates'],key=lambda row:float('inf') if row['distance_m'] is None else row['distance_m'])
    for rank,row in enumerate(ordered,1):
        if row['distance_m'] is not None:row['distance_rank']=rank
    report.update(selected_id=next(row['id'] for row in report['candidates']
                                  if row['mask_key']==selected['mask_key']),
                  selected_mask_key=selected['mask_key'],selected_bbox=list(selected['bbox']),
                  selected_distance_m=next(row['distance_m'] for row in report['candidates']
                                           if row['mask_key']==selected['mask_key']))
    return selected,mask.copy(),report
