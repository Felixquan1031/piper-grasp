"""The reported visual verdict must use the active grasp-stage thresholds."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_pick as pick


@pytest.mark.parametrize('median_error,p90_error,limits,passed',[
    (2.7486716756985783,3.4831070763443015,(2.5,8),False),
    (2.,3.,(2.5,8),True),
    (2.1,3.,(2,5),False),
    (1.4,3.1,(1.5,3),False),
    (2.5,8.,(2.5,8),True),
])
def test_verdict_matches_current_stage(monkeypatch,median_error,p90_error,limits,passed):
    original={'matched_points':73,'median_error_mm':median_error,'p90_error_mm':p90_error,
              'feature_bounds_px':[10,10,20,20],'passed':True}
    monkeypatch.setattr(pick.guard,'vision_check',lambda *a,**kw:dict(original))
    geometry={'reference_roi':[0,0,30,30]};after={'depth':np.ones((40,40))}
    if passed:
        report=pick.verify_object({},after,np.zeros(6),geometry,median=limits[0],p90=limits[1])
        assert report['passed'] is True
    else:
        with pytest.raises(pick.ObjectConsistencyError) as error:
            pick.verify_object({},after,np.zeros(6),geometry,median=limits[0],p90=limits[1])
        report=error.value.vision_evidence
        assert report['passed'] is False and '上限' in str(error.value)
        assert geometry['reference_roi']==[0,0,30,30] and 'can_mask' not in after
    assert report['base_check_passed'] is True
    assert report['limits_mm']=={'median':limits[0],'p90':limits[1]}
