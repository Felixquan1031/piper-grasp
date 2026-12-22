"""Direct handle RGB-D association and local body occupancy; never opens devices."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from bottle_perception import cloud_from_frame


def metric_components(points,voxel_m=.004,link_m=.012):
    cells,inverse,counts=np.unique(np.floor(points/voxel_m).astype(int),axis=0,
                                   return_inverse=True,return_counts=True)
    centers=(cells+.5)*voxel_m
    tree=cKDTree(centers)
    graph=tree.sparse_distance_matrix(tree,link_m,output_type='coo_matrix')
    _,labels=connected_components(graph,directed=False)
    mass=np.bincount(labels,weights=counts)
    return labels[inverse],mass


def refine_handle_depth(frame,obj,raw_mask):
    """Keep a supported near material component, preserving genuine depth holes."""
    depth=np.asarray(frame['depth']);raw=np.asarray(raw_mask,bool)
    if raw.shape!=depth.shape:raise ValueError('提手掩膜与深度尺寸不一致')
    yy,xx=np.indices(raw.shape);x0,y0,x1,y1=obj['bbox']
    raw=raw&(xx>=x0-2)&(xx<=x1+2)&(yy>=y0-2)&(yy<=y1+2)
    points,uv=cloud_from_frame(frame,np.eye(4),stride=1)
    uv=uv.astype(int);inside=raw[uv[:,1],uv[:,0]]
    points=points[inside];pixels=uv[inside]
    if len(points)<30:raise RuntimeError('提手缺少足够的实测深度')
    labels,mass=metric_components(points)
    eligible=np.flatnonzero(mass>=max(30,.03*len(points)))
    if not len(eligible):raise RuntimeError('提手没有连续的实测带材')
    ranges=np.linalg.norm(points,axis=1)
    chosen=min(eligible,key=lambda label:float(np.median(ranges[labels==label])))
    material=labels==chosen
    mask=np.zeros(raw.shape,bool)
    mask[pixels[material,1],pixels[material,0]]=True
    # Unknown pixels inherit only a nearby foreground/background label. Their
    # depth remains unknown and still counts against the existing quality gate.
    known=np.zeros(raw.shape,bool);known[pixels[:,1],pixels[:,0]]=True
    distance,nearest=distance_transform_edt(~known,return_distances=True,return_indices=True)
    mask|=raw&~known&(distance<=3)&mask[tuple(nearest)]
    return mask,{'method':'near_supported_handle_component','raw_pixels':int(raw.sum()),
                 'retained_pixels':int(mask.sum()),'measured_pixels':int(material.sum()),
                 'component_count':len(mass),'component_fraction':float(mass[chosen]/len(points)),
                 'filled_depth_pixels':0,'distance_m':float(np.median(ranges[material]))}


def select_handle(frame,objects,masks,pixel=None,report=None):
    """Rank measured handle instances, never confidence-sort the final target."""
    report={} if report is None else report
    report.update(policy='pixel' if pixel is not None else 'nearest_handle',
                  reference_frame='camera_optical',
                  distance_metric='median_euclidean_surface_range_m',
                  whole_bag_detection_used=False,candidates=[],selected_id=None,
                  selected_mask_key=None,status='selecting',redundant_handle_detections=[])
    if pixel is not None and not (0<=pixel[0]<frame['depth'].shape[1]
                                 and 0<=pixel[1]<frame['depth'].shape[0]):
        raise ValueError('--pixel 超出本次图像范围')
    refined=dict(masks);eligible=[]
    for obj in objects:
        if obj.get('category')!='bag_handle':continue
        row={key:obj.get(key) for key in ('id','mask_key','bbox','score','mask_score')}
        row.update(distance_m=None,valid_depth_pixels=0)
        report['candidates'].append(row)
        try:
            if obj['mask_score']<.7:raise RuntimeError('提手分割质量不足')
            mask,details=refine_handle_depth(frame,obj,masks[obj['mask_key']])
            refined[obj['mask_key']]=mask
            fraction=details['measured_pixels']/max(1,details['retained_pixels'])
            row.update(distance_m=details['distance_m'],valid_depth_pixels=details['measured_pixels'],
                       depth_segmentation=details,depth_valid_fraction=fraction)
            if fraction<.65:raise RuntimeError('提手整体深度缺失')
            eligible.append((obj,mask,row))
        except RuntimeError as error:row['unranked_reason']=str(error)
    # A loop and one of its legs can be separately detected. Associate only
    # overlapping measured material at the same range; separate straps remain.
    kept=[]
    for obj,mask,row in sorted(eligible,key=lambda item:-int(item[1].sum())):
        parent=next((other for other in kept
                     if abs(row['distance_m']-other[2]['distance_m'])<.03
                     and (mask&other[1]).sum()/max(1,mask.sum())>=.95),None)
        if parent is not None:
            row['duplicate_of']=parent[0]['id']
            report['redundant_handle_detections'].append(obj['id'])
        else:kept.append((obj,mask,row))
    ranked=sorted(kept,key=lambda item:item[2]['distance_m'])
    for rank,(_,_,row) in enumerate(ranked,1):row['distance_rank']=rank
    if pixel is not None:
        matches=[item for item in ranked if item[1][pixel[1],pixel[0]]]
        if len(matches)!=1:
            report.update(status='rejected',error='指定像素未唯一命中提手实体，不能采用孔洞或背景')
            raise RuntimeError(report['error'])
        selected=matches[0]
    elif ranked:selected=ranked[0]
    else:
        reason='未识别到具有有效实测深度的提手实体'
        report.update(status='rejected',error=reason)
        raise RuntimeError(reason)
    obj,mask,row=selected
    report.update(status='selected',selected_id=obj['id'],selected_mask_key=obj['mask_key'],
                  selected_bbox=obj['bbox'],selected_distance_m=row['distance_m'])
    return obj,mask,refined


def local_body_occupancy(frame,handle_mask,other_handle_masks,transform,table):
    """Associate measured occupancy below the strap, without whole-bag semantics.

    The result is an approximate visible-material envelope, not a reconstructed
    bag. Hidden lower extent uses the existing calibrated support-plane policy.
    """
    camera_points,uv=cloud_from_frame(frame,np.eye(4),stride=1)
    pixels=uv.astype(int)
    points=camera_points@transform[:3,:3].T+transform[:3,3]
    selected=handle_mask[pixels[:,1],pixels[:,0]]
    handles=points[selected]
    if len(handles)<30:raise RuntimeError('提手实体点云不足，无法关联局部场景')
    normal=np.asarray(table['normal'],float);normal/=np.linalg.norm(normal)
    heights=handles@normal+table['offset']
    base=handles[heights<=np.percentile(heights,20)]
    anchor=np.median(base,axis=0)
    delta=points-anchor
    horizontal=delta-(delta@normal)[:,None]*normal
    occupied_height=points@normal+table['offset']
    # These are search bounds, not invented bag dimensions. The final bounds
    # come only from observed connected foreground material within this region.
    allowed=((np.linalg.norm(horizontal,axis=1)<=.25)&(occupied_height>.008)
             &(occupied_height<=np.percentile(heights,20)+.025)
             &(camera_points[:,2]<=np.median(camera_points[selected,2])+.30))
    for mask in other_handle_masks:
        allowed&=~np.asarray(mask,bool)[pixels[:,1],pixels[:,0]]
    candidates=points[allowed];candidate_pixels=pixels[allowed]
    if len(candidates)<100:raise RuntimeError('提手下方局部场景深度不足，无法构建实测袋身包络')
    labels,mass=metric_components(candidates,voxel_m=.005,link_m=.020)
    eligible=np.flatnonzero(mass>=100)
    associations=[]
    for label in eligible:
        cloud=candidates[labels==label]
        distance=float(cKDTree(cloud).query(base)[0].min())
        associations.append((distance,-int(mass[label]),label))
    if not associations:raise RuntimeError('提手下方没有连续的实测场景材料')
    distance,_,chosen=min(associations)
    if distance>.12:raise RuntimeError('提手与下方场景距离过大，无法关联实测袋身包络')
    body=candidates[labels==chosen];body_pixels=candidate_pixels[labels==chosen]
    bodymask=np.zeros(frame['depth'].shape,bool)
    bodymask[body_pixels[:,1],body_pixels[:,0]]=True
    report={'method':'local_depth_occupancy_below_handle','whole_bag_detection_used':False,
            'semantic_bag_mask_used':False,'hidden_geometry_reconstructed':False,
            'search_radius_m':.25,'maximum_attachment_distance_m':.12,
            'measured_attachment_distance_m':distance,'measured_body_points':len(body),
            'selected_component_fraction':float(len(body)/len(candidates)),
            'candidate_components':len(associations)}
    return body,bodymask,handles,report
