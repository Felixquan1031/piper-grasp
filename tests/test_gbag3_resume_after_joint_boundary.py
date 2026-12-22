import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples/piper_samples'))
import gbag3_resume_after_joint_boundary as task


def test_accepts_recorded_two_mdeg_j1_low_quantisation():
    start = np.array([-150.002, 65., -100., 0., 0., 0.])
    target = np.array([-149.3, 65., -100., 0., 0., 0.])
    assert np.allclose(task.require_inward_recovery(start, target), target)


def test_accepts_feedback_that_dithers_one_count_back_inside_limit():
    start = np.array([-149.999, 65., -100., 0., 0., 0.])
    target = np.array([-149.3, 65., -100., 0., 0., 0.])
    assert np.allclose(task.require_inward_recovery(start, target), target)


@pytest.mark.parametrize('start,target', [
    ([-150.301, 65., -100., 0., 0., 0.], [-149.3, 65., -100., 0., 0., 0.]),
    ([-150.002, 65., -100., 0., 0., 0.], [-150., 65.4, -100., 0., 0., 0.]),
    ([-149.6, 65., -100., 0., 0., 0.], [-149.3, 65., -100., 0., 0., 0.]),
    ([-150.002, 65., -100., 0., 0., 0.], [-150.1, 65., -100., 0., 0., 0.]),
])
def test_rejects_unbounded_non_j1_or_non_inward_recovery(start, target):
    with pytest.raises((ValueError, RuntimeError)):
        task.require_inward_recovery(start, target)
