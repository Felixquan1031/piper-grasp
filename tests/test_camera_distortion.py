from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from eye_in_hand_toolkit.hardware import HardwareUnavailable, orbbec_distortion_to_opencv


def test_rational_distortion_preserves_denominator_and_tangential_terms():
    # Nonzero denominator terms are essential for this camera's calibration.
    d = SimpleNamespace(k1=-1.00485, k2=.39353, k3=.000108,
                        k4=-.98404, k5=.36433, k6=.01160,
                        p1=-.000120, p2=-.000185)
    coefficients = orbbec_distortion_to_opencv(d)
    points = np.array([[.2, -.3, 1], [-.5, .25, 1]], dtype=float)
    projected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), np.eye(3), coefficients)
    x, y = points[:, 0], points[:, 1]
    r2 = x*x+y*y
    scale = (1+d.k1*r2+d.k2*r2**2+d.k3*r2**3)/(1+d.k4*r2+d.k5*r2**2+d.k6*r2**3)
    expected = np.c_[x*scale+2*d.p1*x*y+d.p2*(r2+2*x*x),
                     y*scale+d.p1*(r2+2*y*y)+2*d.p2*x*y]
    assert np.allclose(projected.reshape(-1, 2), expected, atol=1e-12)
    truncated, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), np.eye(3), coefficients[:5])
    assert np.max(abs(truncated.reshape(-1, 2)-expected)) > .05


def test_invalid_factory_distortion_fails_explicitly():
    d = SimpleNamespace(**{k: 0. for k in ('k1','k2','k3','k4','k5','k6','p1','p2')})
    d.k6 = float('nan')
    with pytest.raises(HardwareUnavailable):
        orbbec_distortion_to_opencv(d)
