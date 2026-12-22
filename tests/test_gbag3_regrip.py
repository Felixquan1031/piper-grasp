import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import gbag3_regrip as module


@pytest.mark.parametrize('fault', ['none', 'force', 'joint', 'opening'])
def test_regrip_is_bounded_and_never_moves_arm(monkeypatch,tmp_path,fault):
    now=[0.];calls=[]
    monkeypatch.setattr(module.time,'monotonic',lambda:now[0])
    monkeypatch.setattr(module.time,'time',lambda:10.+now[0])
    class Robot:
        def GripperCtrl(self,*args):calls.append(args)
    class Arm:
        run=tmp_path;robot=Robot();touched_grip=False
        def grip(self):
            active=bool(calls)
            return {'enabled':True,'status_code':64,'timestamp_s':now[0]+10,
                    'opening_mm':(24 if fault=='opening' else 18) if active else 23,
                    'effort_nm':(.23 if fault=='force' else .15) if active else .1}
        def state(self):
            return {'joints_mdeg':[500 if calls and fault=='joint' else 0]*6}
        def wait(self,seconds):now[0]+=seconds
        def cancel_check(self):pass
        def event(self,*args):pass
    c={'grasp_target_feedback_mm':.7,'force_limit_nm':.22,
       'contact_min_nm':.09,'contact_max_nm':.18}
    if fault=='none':
        result=module.tighten(Arm(),np.zeros(6),c)
        assert result['final_feedback_mm']==18
        assert result['grasp_verified'] is False
        assert result['lift_started'] is False
    else:
        with pytest.raises(RuntimeError):module.tighten(Arm(),np.zeros(6),c)
    assert calls==[(700,150,1,0)]
