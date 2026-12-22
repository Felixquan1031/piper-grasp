"""Rank measured grasp candidates near the object's middle before visibility."""
import numpy as np


def rank_middle_candidates(candidates,geometry,config):
    if not all(key in geometry for key in ('bottom_center_m','axis','height_m')):
        return candidates,{'status':'unavailable','reason':'缺少物体高度或轴线'}
    bottom=np.asarray(geometry['bottom_center_m'],float)
    axis=np.asarray(geometry['axis'],float);height=float(geometry['height_m'])
    if (bottom.shape!=(3,) or axis.shape!=(3,) or not np.isfinite(bottom).all()
            or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-9
            or not np.isfinite(height) or height<=0):
        raise ValueError('中部夹持排序需要有效物体轴线和高度')
    axis=axis/np.linalg.norm(axis)
    absolute=config.get('grasp_height_range_m') is not None
    if absolute:
        allowed_m=np.asarray(config['grasp_height_range_m'],float)
        if (allowed_m.shape!=(2,) or not np.isfinite(allowed_m).all()
                or not .030<=allowed_m[0]<allowed_m[1]<=.300):
            raise ValueError('绝对夹持高度必须是桌面以上 30–300 mm 内递增的两个数')
        preferred_m=float(config.get('preferred_grasp_height_m',np.mean(allowed_m)))
        if not allowed_m[0]<=preferred_m<=allowed_m[1]:
            raise ValueError('首选绝对夹持高度必须在允许范围内')
        preferred_band_m=(max(float(allowed_m[0]),preferred_m-.005),
                          min(float(allowed_m[1]),preferred_m+.005))
        allowed_range=allowed_m/height;preferred=preferred_m/height
    else:
        allowed_range=np.asarray(config.get('grasp_height_fraction',[.70,.85]),float)
        if (allowed_range.shape!=(2,) or not np.isfinite(allowed_range).all()
                or not 0<=allowed_range[0]<allowed_range[1]<=1):
            raise ValueError('夹持高度比例必须是 0–1 内递增的两个数')
        preferred=float(config.get('preferred_grasp_height_fraction',np.mean(allowed_range)))
        if not allowed_range[0]<=preferred<=allowed_range[1]:
            raise ValueError('首选夹持高度必须位于允许瓶身高度范围内')
        preferred_band=(max(float(allowed_range[0]),preferred-.025),
                        min(float(allowed_range[1]),preferred+.025))
    ranked=[]
    for index,candidate in enumerate(candidates):
        pose=np.asarray(candidate['T_base_flange'])
        # Rank the actual TCP after the configured standoff, not its nominal
        # pre-offset center or world Z (the object may lean).
        tcp=pose[:3,3]+pose[:3,:3]@np.asarray(config['tcp_m'])
        tcp-=config.get('grasp_standoff_m',.012)*pose[:3,2]
        along=float((tcp-bottom)@axis);fraction=along/height
        offset=abs(along-preferred*height)
        middle=bool(preferred_band_m[0]-1e-9<=along<=preferred_band_m[1]+1e-9) if absolute else bool(preferred_band[0]-1e-9<=fraction<=preferred_band[1]+1e-9)
        allowed=bool(allowed_m[0]-1e-9<=along<=allowed_m[1]+1e-9) if absolute else bool(allowed_range[0]-1e-9<=fraction<=allowed_range[1]+1e-9)
        preference={'height_fraction':fraction,'distance_from_middle_mm':offset*1000,
                    'height_m':along,'in_middle_band':middle,'in_allowed_body_band':allowed,'tcp_m':tcp.tolist()}
        # Keep the earlier visibility order within each 5 mm height band.
        key=(not middle,int(np.floor(offset/.005+1e-9)),index)
        ranked.append((key,{**candidate,'grasp_location':preference}))
    ranked.sort(key=lambda row:row[0])
    report={'status':'enabled','height_mode':'absolute_m' if absolute else 'fraction',
            'middle_band_fraction':(np.asarray(preferred_band_m)/height).tolist() if absolute else list(preferred_band),
            'preferred_fraction':preferred,'preferred_height_m':preferred*height,
            'allowed_body_band_fraction':allowed_range.tolist(),
            'allowed_body_band_m':allowed_m.tolist() if absolute else (allowed_range*height).tolist(),
            'height_group_mm':5.,'middle_candidates':sum(row[1]['grasp_location']['in_middle_band'] for row in ranked),
            'candidate_count':len(ranked),
            'policy':'先检查瓶身中部，优先靠近半高；同一 5 mm 高度组内保留视野排序；不可行才考虑其他高度'}
    return [row[1] for row in ranked],report
