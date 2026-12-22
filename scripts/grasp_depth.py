"""Temporal evidence for static RGB-D samples; rejected depth stays unknown."""
import numpy as np


def depth_support(frames,tolerance_m=.003):
    samples=np.asarray([f['depth'] for f in frames],dtype=float)
    if samples.ndim!=3 or samples.shape[0]!=5:raise ValueError('深度一致性需要五张独立帧')
    valid=np.isfinite(samples)&(samples>.05)&(samples<1.2)
    ordered=np.sort(np.where(valid,samples,np.inf),axis=0)
    count=valid.sum(axis=0)
    index=np.minimum(count//2,4)[None]
    center=np.take_along_axis(ordered,index,axis=0)[0]
    center=np.where(count>0,center,0.)
    support=(valid&(abs(samples-center)<=tolerance_m)).sum(axis=0).astype(np.uint8)
    return {'depth_consensus_m':np.where(support>=4,center,0.).astype(np.float32),
            'depth_support_count':support}
