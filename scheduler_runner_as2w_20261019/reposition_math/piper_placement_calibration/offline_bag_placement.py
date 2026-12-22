"""Offline bag release IK: bottle reference plus 0.25 m along spatial up.

This only reads saved calibration and frozen numerical FK/IK. It never connects
to a robot, CAN, WebSocket, camera or service. No action or release interface.
"""
import argparse
import copy
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

from limit_aware_placement import FOLDER, TargetSelector
from offline_basket_geometry import load_oriented_bottle_selector
from offline_planar_calibration import predict


@dataclass(frozen=True)
class BagParameters:
    height_offset_m: float = .25
    # Includes bag, gripper, deformation and swing. None means not measured.
    bag_envelope_radius_m: object = None
    bag_envelope_measurement_confirmed: bool = False

    def __post_init__(self):
        values = [self.height_offset_m]
        if self.bag_envelope_radius_m is not None:
            values.append(self.bag_envelope_radius_m)
        for value in values:
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError('Height and any supplied bag envelope must be positive finite numbers')
        if type(self.bag_envelope_measurement_confirmed) is not bool:
            raise ValueError('Bag envelope measurement status must be boolean')
        if self.bag_envelope_measurement_confirmed and self.bag_envelope_radius_m is None:
            raise ValueError('A measured bag envelope requires its radius')


class BagTargetSelector(TargetSelector):
    def __init__(self, bottle_selector, parameters=None):
        self.parameters = parameters or BagParameters()
        self.bottle_model = copy.deepcopy(bottle_selector.model)
        if not self.bottle_model.get('assumptions', {}).get('map_and_arm_horizontal_planes_are_parallel'):
            raise ValueError('Spatial +Z requires the existing parallel-horizontal-plane assumption')
        height = self.bottle_model['nominal_tcp_height_in_arm_base_m']
        if not math.isfinite(height):
            raise ValueError('Invalid calibrated bottle reference height')
        model = copy.deepcopy(self.bottle_model)
        # Premultiply the target by a base-frame translation. Do not translate
        # along the downward-facing tool Z or add 25 cm to joint coordinates.
        model['nominal_tcp_height_in_arm_base_m'] = height + self.parameters.height_offset_m
        policy = replace(bottle_selector.policy, envelope_measurement_confirmed=False)
        if self.parameters.bag_envelope_radius_m is not None:
            policy = replace(policy,
                envelope_radius_m=self.parameters.bag_envelope_radius_m,
                envelope_measurement_confirmed=self.parameters.bag_envelope_measurement_confirmed)
        super().__init__(model, policy, bottle_selector.limits.copy(), bottle_selector.ik, bottle_selector.fk)

    @staticmethod
    def _public_target(target):
        if target is None:
            return None
        result = dict(target)
        result['release_tcp_in_arm_base_m'] = result.pop('bottle_tcp_in_arm_base_m')
        result['preview_envelope_edge_clearance_m'] = result.pop('nominal_edge_clearance_m')
        result['bag_to_rim_clearance_validated'] = False
        return result

    def plan(self, robot_xy, robot_yaw, current_joint_deg=None):
        reference = predict(self.bottle_model, robot_xy, robot_yaw)
        result = super().plan(robot_xy, robot_yaw, current_joint_deg)
        result['kind'] = 'offline_bag_release_above_bottle_reference'
        result['bag_center_release_tcp_in_arm_base_m'] = result.pop('basket_center_tcp_in_arm_base_m')
        result['bottle_center_reference_tcp_in_arm_base_m'] = reference['bottle_tcp_in_arm_base_m']
        result['center_solution'] = self._public_target(result['center_solution'])
        result['selected'] = self._public_target(result['selected'])
        result['height_offset_m'] = self.parameters.height_offset_m
        result['translation_in_arm_base_m'] = [0., 0., self.parameters.height_offset_m]
        result['height_reference'] = 'Release TCP relative to bottle release TCP; not bag bottom or basket floor'
        result['spatial_up_assumption'] = 'Arm-base +Z; map and arm horizontal planes parallel'
        result['taught_orientation_retained'] = True
        result['height_reduced_to_find_solution'] = False
        result['assumed_bag_envelope_radius_m'] = self.parameters.bag_envelope_radius_m
        result['envelope_scope'] = ('bag_and_gripper_envelope' if self.parameters.bag_envelope_radius_m is not None
            else 'nominal_gripper_only_bag_dimensions_unknown')
        result['bag_envelope_measurement_confirmed'] = self.parameters.bag_envelope_measurement_confirmed
        result['bag_bottom_to_rim_clearance_m'] = None
        result['bag_deformation_and_swing_validated'] = False
        result['bag_to_rim_clearance_validated'] = False
        result['automatic_release_enabled'] = False
        if hasattr(self, 'basket_geometry'):
            result['basket_geometry'] = self.basket_geometry
        result['joint_warning_remains'] = (result['selected'] is not None and
            result['selected']['minimum_joint_margin_deg'] < self.policy.near_limit_warning_deg)
        if result['selected'] is not None:
            result['selected_height_difference_from_bottle_m'] = (
                result['selected']['release_tcp_in_arm_base_m'][2] - reference['bottle_tcp_in_arm_base_m'][2])
        return result


def load_bag_selector(parameters=None, policy=None):
    profile = json.loads((FOLDER/'bag-placement-policy.json').read_text(encoding='utf-8'))
    sources = profile['sources']
    for name in ('bottle_model', 'frozen_bag_config'):
        data = (FOLDER/sources[name+'_file']).read_bytes()
        if hashlib.sha256(data).hexdigest() != sources[name+'_sha256']:
            raise ValueError('Saved bag calculation source changed: '+name)
    bag_config = json.loads((FOLDER/sources['frozen_bag_config_file']).read_text(encoding='utf-8'))
    base, geometry = load_oriented_bottle_selector(policy)
    if (bag_config['tcp_m'] != base.model['bottle_tcp_offset_in_flange_m'] or
            bag_config['tcp_m'] != sources['tcp_offset_in_flange_m']):
        raise ValueError('Bag and bottle tool TCP conventions differ; separate tool calibration is needed')
    selector = BagTargetSelector(base, parameters or BagParameters(**profile['parameters']))
    selector.provenance = copy.deepcopy(sources)
    selector.basket_geometry = copy.deepcopy(geometry)
    return selector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--yaw-deg', type=float, required=True)
    parser.add_argument('--height-offset-cm', type=float, help='Default is the saved 25 cm spatial +Z offset')
    parser.add_argument('--bag-envelope-radius-cm', type=float,
        help='Optional assumed full bag/gripper envelope, including swing; not automatically marked measured')
    parser.add_argument('--joints', type=float, nargs=6, help='Optional recorded feedback, no hardware read')
    parser.add_argument('--output', type=Path, help='New JSON file within previews/bag only')
    args = parser.parse_args()
    try:
        params = BagParameters(**json.loads((FOLDER/'bag-placement-policy.json').read_text(encoding='utf-8'))['parameters'])
        if args.height_offset_cm is not None:
            params = replace(params, height_offset_m=args.height_offset_cm/100)
        if args.bag_envelope_radius_cm is not None:
            params = replace(params, bag_envelope_radius_m=args.bag_envelope_radius_cm/100,
                bag_envelope_measurement_confirmed=False)
        selector = load_bag_selector(params)
        result = selector.plan([args.x, args.y], math.radians(args.yaw_deg), args.joints)
        result['source_files'] = selector.provenance
    except ValueError as exc:
        result = {'status': 'unsupported_input_or_configuration', 'error': str(exc),
            'can_execute': False, 'automatic_release_enabled': False,
            'websocket_integration_enabled': False, 'motion_commands_sent': False}
    if args.output:
        directory = (FOLDER/'previews'/'bag').resolve()
        output = (args.output if args.output.is_absolute() else FOLDER/args.output).resolve()
        if directory not in output.parents:
            raise ValueError('Output must be within piper_placement_calibration/previews/bag')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False))
    return 2 if result['status'] in ('unsupported_input_or_configuration', 'no_feasible_candidate') else 0


if __name__ == '__main__':
    raise SystemExit(main())
