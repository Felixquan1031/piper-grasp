#!/usr/bin/env python3
"""Open generated scene in Isaac Sim, render it and check placeholder dynamics."""
import argparse
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--assets', type=Path, required=True)
args = parser.parse_args()
args.assets = args.assets.resolve()
sys.argv = sys.argv[:1]

from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': 848, 'height': 530,
                     'anti_aliasing': 0, 'renderer': 'RaytracedLighting'})

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, UsdPhysics, Gf
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.camera import Camera

try:
    parameters = json.loads((args.assets/'scene_parameters.json').read_text())
    context = omni.usd.get_context()
    context.open_stage(str(args.assets/'scene_dynamic_PLACEHOLDERS.usda'))
    for _ in range(20):
        app.update()
    stage = context.get_stage()
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.
    assert UsdGeom.GetStageUpAxis(stage) == 'Z'
    checks = []
    for obj in parameters['objects']:
        prim = stage.GetPrimAtPath('/World/'+obj['id'])
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default']).ComputeWorldBound(prim).ComputeAlignedRange()
        size = np.array(bounds.GetMax())-np.array(bounds.GetMin())
        assert abs(size[2]-obj['height_m']) < .00001, (obj['id'], size, obj['height_m'])
        checks.append({'id': obj['id'], 'usd_dimensions_m': size.tolist(), 'height_matches_parameters': True})
    world = World(stage_units_in_meters=1., physics_dt=1/120., rendering_dt=1/30.,
                  physics_prim_path='/World/PhysicsScene', set_defaults=False)
    world.reset()
    camera = Camera(prim_path='/World/MeasuredCamera', frequency=30, resolution=(848, 530))
    camera.initialize()
    pose = np.array(parameters['T_table_camera'])
    quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
    camera.set_world_pose(position=pose[:3, 3], orientation=np.r_[quat[3], quat[:3]], camera_axes='ros')
    K = np.array(parameters['camera']['K'])
    camera.set_focal_length(.0012304)
    camera.set_horizontal_aperture(.0012304*848/K[0, 0])
    camera.set_vertical_aperture(.0012304*530/K[1, 1])
    camera.set_lens_aperture(0.)
    camera.set_clipping_range(.03, 20.)
    camera.set_opencv_pinhole_properties(cx=K[0, 2], cy=K[1, 2], fx=K[0, 0], fy=K[1, 1], pinhole=[0.]*8)
    for _ in range(30):
        world.step(render=True)
    rgb = camera.get_rgba()
    assert rgb is not None and rgb.shape[:2] == (530, 848), str(np.shape(rgb))
    Image.fromarray(rgb[:, :, :3].astype(np.uint8)).save(args.assets/'isaac_render.png')
    for _ in range(210):
        world.step(render=False)
    cache = UsdGeom.XformCache()
    for item, obj in zip(checks, parameters['objects']):
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/'+obj['id']))
        pos = np.array(matrix.ExtractTranslation())
        up = np.array(matrix.TransformDir(Gf.Vec3d(0, 0, 1)))
        angle = float(np.degrees(np.arccos(np.clip(up[2]/np.linalg.norm(up), -1, 1))))
        drift = float(np.linalg.norm(pos[:2]-np.array(obj['bottom_center_table_m'][:2])))
        passed = bool(abs(pos[2]) < .004 and angle < 2 and drift < .006)
        item.update(final_bottom_position_m=pos.tolist(), tilt_deg=angle,
                    horizontal_drift_m=drift, placeholder_settling_passed=passed)
    result = {'isaac_sim_version': '5.1.0', 'usd_load_passed': True,
              'render_passed': True, 'simulation_time_s': 2.,
              'placeholder_dynamics_only': True, 'real_physics_parameters_validated': False,
              'objects': checks, 'all_settling_checks_passed': all(x['placeholder_settling_passed'] for x in checks)}
    (args.assets/'isaac_validation.json').write_text(json.dumps(result, indent=2))
    print('VALIDATION_RESULT '+json.dumps(result), flush=True)
except Exception as exc:
    import traceback
    traceback.print_exc()
    (args.assets/'isaac_validation_failure.json').write_text(json.dumps({'error': str(exc)}, indent=2))
    print('VALIDATION_FAILED '+str(exc), flush=True)
finally:
    app.close()
