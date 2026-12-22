"""Gemini 305g collision geometry. Does not start a camera or controller."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'examples/piper_samples'),str(ROOT/'scripts'),str(ROOT/'src')]
import bottle_pick as bp
import curobo_model
import gemini305g_geometry as housing


def test_box_covers_official_collision_mesh_bounds_with_padding():
    # Optical frame millimetres, including the FAKRA fitting.
    lo=np.array([-11.994,-21.001,-52.070])
    hi=np.array([30.010,21.002,4.250])
    vertices=np.array(housing.OPTICAL_CORNERS)*1000
    assert np.all(lo-vertices.min(0)>=3.)
    assert np.all(vertices.max(0)-hi>=3.)
    assert np.max(np.abs(vertices.min(0)-(lo-3)))<.06
    assert np.max(np.abs(vertices.max(0)-(hi+3)))<.06
    assert np.allclose(np.array(housing.BOX_CORNERS)+housing.CENTER_M,vertices/1000)


def test_fcl_curobo_and_optical_transforms_agree(tmp_path):
    from plan_bottle_approach import Scene
    cal=bp.guard.CAL
    handeye=np.array(cal['T_gripper_camera'])
    cfg=bp.load_config(bp.CONFIG)
    scene=Scene(cal,[10.,10.,.01])
    spec=curobo_model.make_robot_description(cal,cfg,tmp_path)
    joint=ET.parse(spec['urdf']).find("./joint[@name='fixed_wrist_camera']")
    urdf=curobo_model.urdf_origin(joint)
    np.testing.assert_allclose(spec['camera_dimensions_m'],scene.camera_dimensions_m)
    for q in (np.zeros(6),np.array([-85.457,70.158,-65.503,-1.728,-34.983,-6.833])):
        scene._check_camera(q)
        expected=bp.model_pose(q,cal['robot_model'])@urdf
        np.testing.assert_allclose(scene.camera_object.getTranslation(),expected[:3,3],atol=1e-9)
        np.testing.assert_allclose(scene.camera_object.getRotation(),expected[:3,:3],atol=1e-9)
        optical=bp.guard.camera(q)
        np.testing.assert_allclose(optical,bp.model_pose(q,cal['robot_model'])@handeye,atol=1e-10)
        assert np.linalg.norm(optical[:3,3]-expected[:3,3])>.024


@pytest.mark.parametrize('gap,message',[(-1.,'相交'),(0.,'接触'),(.0011,'1.100 mm')])
def test_camera_reason_distinguishes_clearance_from_contact(gap,message):
    with pytest.raises(RuntimeError,match=message):
        bp.common.require_clear_path(dict(problems=['camera:can'],camera_can_clearance_m=gap))
