"""Offline candidate-envelope checks; no camera, CAN, or robot imports."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from bottle_perception import fit_table


POLICY = 'tilted_plane_envelope'


def plane_points(*, tilt_deg=6., offset=0., y_width=.30, count=900):
    """A distant, broad tabletop whose accepted tilt puts it below base Z=-40 mm."""
    rng = np.random.default_rng(20260922)
    xy = rng.uniform([.55, .10], [.85, .10 + y_width], (count, 2))
    angle = np.radians(tilt_deg)
    normal = np.array([np.sin(angle), 0., np.cos(angle)])
    z = -(xy @ normal[:2] + offset) / normal[2]
    return np.c_[xy, z], normal


def test_envelope_recovers_supported_tilted_table_excluded_by_base_z_strip():
    points, expected_normal = plane_points()
    assert np.all(points[:, 2] < -.04)
    assert -.08 < np.median(points[:, 2]) < -.06
    with pytest.raises(RuntimeError):
        fit_table(points)

    result = fit_table(points, candidate_policy=POLICY)

    np.testing.assert_allclose(result['normal'], expected_normal, atol=1e-10)
    assert abs(result['offset']) < 1e-10
    assert result['points'] == len(points)
    assert result['inlier_fraction'] >= .30
    assert result['rms_mm'] <= 2.
    assert result['support_spans_m'][0] >= .04
    assert result['support_spans_m'][1] >= .10


@pytest.mark.parametrize('offset', [-.075, .075])
def test_envelope_candidates_still_reject_excessive_final_plane_offset(offset):
    points, _ = plane_points(tilt_deg=0., offset=offset)
    # These points are admitted by the broader candidate envelope; the final
    # plane-height check must still reject their 75 mm displacement.
    angle = np.radians(12)
    bound = (.060 + np.sin(angle) * np.hypot(points[:, 0], points[:, 1])) / np.cos(angle)
    assert np.all(abs(points[:, 2]) < bound)
    with pytest.raises(RuntimeError, match='倾角、高度或残差'):
        fit_table(points, candidate_policy=POLICY)


def test_envelope_does_not_accept_a_plane_tilted_more_than_twelve_degrees():
    points, _ = plane_points(tilt_deg=14.)
    with pytest.raises(RuntimeError):
        fit_table(points, candidate_policy=POLICY)


def test_envelope_does_not_accept_a_thin_supported_strip():
    points, _ = plane_points(y_width=.015)
    with pytest.raises(RuntimeError, match='有效覆盖不足'):
        fit_table(points, candidate_policy=POLICY)


def test_envelope_still_requires_at_least_one_hundred_points():
    points, _ = plane_points(count=99)
    with pytest.raises(RuntimeError):
        fit_table(points, candidate_policy=POLICY)


def test_envelope_still_requires_thirty_percent_plane_support():
    table, _ = plane_points(count=400)
    rng = np.random.default_rng(23)
    clutter = rng.uniform([.55, .10, -.15], [.85, .40, .15], (1400, 3))
    with pytest.raises(RuntimeError, match='占比30%'):
        fit_table(np.r_[table, clutter], candidate_policy=POLICY)


def test_omitted_policy_preserves_the_base_z_strip_result():
    points, _ = plane_points(tilt_deg=0., offset=-.02)
    assert fit_table(points) == fit_table(points, candidate_policy='base_z_strip')


def test_base_z_strip_can_still_be_selected_explicitly():
    points, _ = plane_points()
    with pytest.raises(RuntimeError):
        fit_table(points, candidate_policy='base_z_strip')


def test_unknown_candidate_policy_fails_closed():
    points, _ = plane_points(tilt_deg=0.)
    with pytest.raises(ValueError):
        fit_table(points, candidate_policy='unbounded_table_search')
