"""Offline broad-phase equivalence tests, without camera or controller access."""
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import fcl
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples/piper_samples'))
from high_table_distances import ClearancePairs


SIZE = np.array([.1, .0625, .25])
VERTICES = np.array(list(product([-.5, .5], repeat=3))) * SIZE


def box(x):
    return fcl.CollisionObject(fcl.Box(*SIZE), fcl.Transform(np.array([x, 0., 0.])))


def scene():
    links = dict(base_link=box(.6), gripper_base=box(.02), link7=box(.35), link8=box(-.35))
    return SimpleNamespace(objects=links, vertices={k: VERTICES for k in links},
                           camera_object=box(0.), camera_dimensions_m=SIZE)


def reference(s, patches):
    arm = min(fcl.distance(o, s.camera_object) for k, o in s.objects.items() if k != 'gripper_base')
    gap = min((fcl.distance(o, p) for p in patches
               for o in [*s.objects.values(), s.camera_object]), default=np.inf)
    return arm, gap


def test_moving_rotated_objects_agree_with_exhaustive_distances():
    rng = np.random.default_rng(27)
    s = scene()
    patches = [box(0.) for _ in range(6)]
    pairs = ClearancePairs([VERTICES] * len(patches))
    for _ in range(40):
        for obj in [*s.objects.values(), s.camera_object, *patches]:
            rotation = Rotation.random(random_state=rng).as_matrix()
            obj.setTransform(fcl.Transform(rotation, rng.uniform(-.45, .45, 3)))
        assert pairs.minimums(s, patches) == pytest.approx(reference(s, patches), abs=1.e-12, rel=0)


@pytest.mark.parametrize('x', [0., .119, .125, .25, .6, -.24])
def test_camera_mount_and_base_still_count_against_patches(x):
    s, patches = scene(), [box(x)]
    gaps = ClearancePairs([VERTICES]).minimums(s, patches)
    assert gaps == reference(s, patches)
    assert gaps[0] > 0  # mount touching the camera is expected


def test_zero_contact_does_not_hide_an_overlap():
    s = scene()
    s.objects['gripper_base'] = box(1.5)
    patches = [box(.1), box(0.)]
    assert fcl.distance(s.camera_object, patches[0]) == 0.
    assert ClearancePairs([VERTICES] * 2).minimums(s, patches)[1] == -1.
    s.objects['link7'] = box(.01)
    assert ClearancePairs([]).minimums(s, []) == (-1., np.inf)


def test_far_pairs_are_pruned(monkeypatch):
    s, patches = scene(), [box(.8), box(2.), box(3.)]
    expected = reference(s, patches)
    distance = fcl.distance
    calls = []
    monkeypatch.setattr(fcl, 'distance', lambda a, b: calls.append((a, b)) or distance(a, b))
    assert ClearancePairs([VERTICES] * 3).minimums(s, patches) == expected
    assert calls and all(b not in patches[1:] for _, b in calls)


def test_invalid_inputs_and_nonfinite_distances_fail_closed(monkeypatch):
    s = scene()
    with pytest.raises(RuntimeError):
        ClearancePairs([VERTICES * np.nan])
    with pytest.raises(RuntimeError):
        ClearancePairs([]).minimums(s, [box(1.)])
    s.camera_dimensions_m = np.zeros(3)
    with pytest.raises(RuntimeError):
        ClearancePairs([]).minimums(s, [])
    monkeypatch.setattr(fcl, 'distance', lambda a, b: np.nan)
    with pytest.raises(RuntimeError):
        ClearancePairs([]).minimums(scene(), [])
