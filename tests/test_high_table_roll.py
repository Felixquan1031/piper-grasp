"""Regression for the five historical attitude stops. No DDS or hardware."""
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples/piper_samples'))
import bottle_base_state as power


@pytest.mark.parametrize('angle',[.502,.504,.50152756,.501314,.5007969])
def test_old_angle_stop_is_not_an_input(angle):
    power.check_report(dict(stamp=1.,soc=94,delta_deg=angle,tilt_delta_deg=angle,
                            yaw_10s_deg=angle,valid=False),1.1)


def test_lowstate_consumer_only_requires_battery(tmp_path,monkeypatch):
    import json
    class Channel:
        def __init__(self,name,kind): assert name=='rt/lowstate'
        def Init(self,receive,queue): receive(SimpleNamespace(bms_state=SimpleNamespace(soc=81)))
        def Close(self): pass
    monkeypatch.setitem(sys.modules,'unitree_sdk2py.core.channel',
        SimpleNamespace(ChannelFactoryInitialize=lambda *a:None,ChannelSubscriber=Channel))
    monkeypatch.setitem(sys.modules,'unitree_sdk2py.idl.unitree_go.msg.dds_',SimpleNamespace(LowState_=object))
    monkeypatch.setattr(power,'time',SimpleNamespace(monotonic=lambda:10.,
        sleep=lambda _: (tmp_path/'monitor.done').touch()))
    monkeypatch.setattr(power,'os',SimpleNamespace(getppid=lambda:123))
    power.observe(tmp_path)
    assert json.loads((tmp_path/'battery.json').read_text())==dict(stamp=10.,soc=81)
    assert not (tmp_path/'imu.json').exists()
