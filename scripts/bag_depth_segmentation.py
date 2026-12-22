"""Separate a selected bag from rear surfaces using its existing RGB-D frame.

This only subtracts measured background pixels from SAM masks. It does not
capture another image, fill depth, create handle pixels, or control the robot.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt


DEPTH_LAYER_GAP_M = .030


def refine_bag_depth(depth, bag, masks):
    """Keep the bag's depth layer and nearer handle material, removing the rear.

    The bag body outside expanded handle boxes supplies the depth association.
    Split the measured depths at empty 30 mm intervals, and select the layer
    containing most body-reference pixels. Only layers *behind* that layer are
    removed, so a handle nearer the camera survives even when missing depth at
    its attachment separates it from the body. For missing-depth pixels, the
    nearest measured mask pixel supplies only a foreground/background label;
    depth itself stays missing and the existing depth-quality checks apply.
    """
    depth = np.asarray(depth)
    bagmask = np.asarray(masks[bag['mask_key']], bool)
    parts = [part for part in bag.get('parts', [])
             if part.get('kind') == 'handle_material'
             and part['bbox'][1] <= bag['bbox'][1]+.55*(bag['bbox'][3]-bag['bbox'][1])]
    keys = list(dict.fromkeys([bag['mask_key'], *[p['mask_key'] for p in parts]]))
    refined = dict(masks)
    report = {'method': 'body_anchored_depth_layers', 'status': 'unchanged',
              'depth_layer_gap_m': DEPTH_LAYER_GAP_M, 'bag_id': bag['id'],
              'depth_source': 'existing_rgbd_frame', 'filled_pixels': 0,
              'unknown_depth_policy': 'nearest measured mask label; do not synthesize depth',
              'masks': {}}
    if not parts:
        report['reason'] = 'no handle parts'
        return refined, report
    valid = np.isfinite(depth) & (depth > .05) & (depth < 1.2)
    reference = bagmask.copy()
    yy, xx = np.ogrid[:depth.shape[0], :depth.shape[1]]
    for part in parts:
        x0, y0, x1, y1 = map(float, part['bbox'])
        margin = max(8., np.ceil(.20*(x1-x0)))
        reference &= ~((xx >= x0-margin) & (xx <= x1+margin)
                       & (yy >= y0-margin) & (yy <= y1+margin))
    reference &= valid
    depths = np.sort(depth[bagmask & valid])
    if not len(depths) or not reference.any():
        report['reason'] = 'no body-reference depth; keep SAM masks'
        return refined, report
    gaps = np.flatnonzero(np.diff(depths) > DEPTH_LAYER_GAP_M)
    cuts = (depths[gaps].astype(float)+depths[gaps+1])/2
    reference_layers = np.searchsorted(cuts, depth[reference])
    counts = np.bincount(reference_layers, minlength=len(cuts)+1)
    chosen = int(np.argmax(counts))
    edges = np.r_[0, gaps+1, len(depths)]
    report.update(selected_body_layer=chosen, body_reference_pixels=int(reference.sum()),
                  layers=[{'minimum_m': float(depths[a]),
                           'maximum_m': float(depths[b-1]), 'pixels': int(b-a),
                           'body_reference_pixels': int(counts[i])}
                          for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))])
    cutoff = float(cuts[chosen]) if chosen < len(cuts) else None
    report['rear_depth_cutoff_m'] = cutoff
    rear = np.isfinite(depth) & (depth > cutoff) if cutoff is not None else np.zeros(depth.shape, bool)
    unknown_rear = np.zeros(depth.shape, bool)
    if rear.any():
        support = np.logical_or.reduce([np.asarray(masks[key], bool) for key in keys])
        known = support & valid
        nearest = distance_transform_edt(~known, return_distances=False, return_indices=True)
        unknown_rear = support & ~valid & rear[tuple(nearest)]
    removed = 0
    for key in keys:
        raw = np.asarray(masks[key], bool)
        mask = raw & ~rear & ~unknown_rear
        refined[key] = mask
        count = int((raw & rear).sum())
        removed += count
        report['masks'][key] = {'raw_pixels': int(raw.sum()),
                                'retained_pixels': int(mask.sum()),
                                'removed_rear_pixels': count,
                                'removed_unknown_rear_pixels': int((raw & unknown_rear & ~rear).sum()),
                                'unknown_depth_pixels_retained': int((mask & ~valid).sum())}
        removed += int((raw & unknown_rear & ~rear).sum())
    report['status'] = 'refined' if removed else 'unchanged'
    return refined, report
