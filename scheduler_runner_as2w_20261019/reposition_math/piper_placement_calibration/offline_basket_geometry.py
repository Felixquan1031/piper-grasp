"""Operator-confirmed basket axes for independent offline placement only."""
from dataclasses import replace
import hashlib
import json
import math

import numpy as np
from limit_aware_placement import FOLDER, TargetSelector, load_offline_selector


def load_oriented_bottle_selector(policy=None):
    """Return a new selector; leave the saved bottle model/profile untouched."""
    base = load_offline_selector(policy)
    context = json.loads((FOLDER/'basket-orientation-context.json').read_text(encoding='utf-8'))
    if context.get('operator_confirmed_planar_alignment') is not True:
        raise ValueError('The basket/LiDAR alignment has not been confirmed')
    evidence = context['source_evidence']
    raw = (FOLDER/evidence['file']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != evidence['sha256']:
        raise ValueError('The frozen basket-axis reference changed')
    reference = json.loads(raw)
    if reference['base_frame'] != 'as2w_base_link':
        raise ValueError('The basket-axis reference uses a different base frame')
    matrix = np.array(reference['T_base_lidar'], float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            not np.allclose(matrix[:3,:3].T@matrix[:3,:3], np.eye(3), atol=1e-8) or
            not np.isclose(np.linalg.det(matrix[:3,:3]), 1., atol=1e-8) or
            not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)):
        raise ValueError('Invalid frozen external LiDAR mounting transform')
    short = matrix[:2,0]
    if np.linalg.norm(short) < 1e-6:
        raise ValueError('LiDAR forward has no horizontal projection')
    short = short/np.linalg.norm(short)
    long = np.array([-short[1], short[0]])
    yaw = math.degrees(math.atan2(long[1], long[0]))
    if not np.allclose(short, context['short_axis_in_base_xy'], atol=1e-10):
        raise ValueError('Basket short axis and recorded sensor projection disagree')
    if not np.allclose(long, context['long_axis_in_base_xy'], atol=1e-10):
        raise ValueError('Basket long axis and recorded sensor projection disagree')
    if not math.isclose(yaw, context['long_axis_in_base_yaw_deg'], abs_tol=1e-8):
        raise ValueError('The recorded basket angle disagrees with the frozen reference')
    p = replace(base.policy, inner_length_m=context['inner_long_edge_m'],
        inner_width_m=context['inner_short_edge_m'], basket_long_axis_in_robot_deg=yaw)
    if not np.allclose([p.inner_length_m, p.inner_width_m], base.model['basket_inner_dimensions_m']):
        raise ValueError('Basket dimensions differ from the taught reference context')
    selector = TargetSelector(base.model, p, base.limits.copy(), base.ik, base.fk)
    return selector, context
